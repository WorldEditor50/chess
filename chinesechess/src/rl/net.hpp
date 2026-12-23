#ifndef NET_HPP
#define NET_HPP
#include <memory>
#include <fstream>
#include <sstream>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <system_error>
#include <functional>
#include "tensor.hpp"
#include "tensor_codec.hpp"   /* rlcore 的 codec::parseLine/isMetaMarkerLine/decodeFailedRef */
#include "ilayer.h"
#include "weightio.hpp"
#include "optimize.h"   /* GradClipMode (Net::RMSPropMode; 见 rl/optimize.h 顶部) */

namespace RL {

/*
 * ============================================================================
 *  validateEncodedCountLine —— 权重文件"单行预校验"（v1 的 `Tensor_::validateEncodedCount`
 *  在 T4 把 tensor 实现迁进 rlcore 时随之消失，这里按 rlcore 的 codec 复刻一份）
 * ============================================================================
 *
 *  为什么还要这一份：`Net::load` 的第一步是**只读一遍文件、不分配任何大缓冲**地
 *  算出总元素数并与 `paramCount()` 比对 —— 这一步必须先于真载入发生，否则"维度不同"
 *  的文件要在解完 146 MB 之后才被发现。语义与原实现逐字相同：
 *    * 解析唯一入口是 rlcore 的 `codec::parseLine`（形状串与 `b64:<crc>:` 头只有一份解析）；
 *    * v2 行（base64 + CRC32）：流式解一遍算长度/合法性/校验和，不落缓冲；
 *    * v1 行（十进制）：元素个数 = 逗号数 + 1，必须等于形状乘积。
 *  元素宽度取 `sizeof(float)`：本工程与 rlcore 的张量都只有 F32。
 * ============================================================================
 */
inline bool validateEncodedCountLine(const char *s, std::size_t sLen, long long &elements)
{
    elements = 0;
    codec::LineView li;
    if (!codec::parseLine(s, sLen, li)) {
        return false;
    }
    elements = li.shapeProduct;
    if (li.v2) {
        /* 流式校验: 不分配任何大缓冲, 一趟算完"长度 + 合法性 + 校验和" */
        const bool ok = codec::base64DecodeInto(
            codec::v2Payload(li), codec::v2PayloadLen(li), nullptr,
            (std::size_t)(li.shapeProduct * (long long)sizeof(float)), li.crcWant);
        if (!ok) {
            elements = 0;
        }
        return ok;
    }
    /* v1 (十进制文本): 值的个数 = 逗号数 + 1 */
    if ((long long)li.valueCount != li.shapeProduct) {
        elements = 0;
        return false;
    }
    return true;
}

/*
 * ---- 两个"内存当流"的小工具 (2026-10 对弈期间不落盘, 见 weightio.hpp) ----
 *
 * StringOutBuf: 把写进 ostream 的字节**追加**到 std::string 上 (不拷贝第二遍;
 *   std::ostringstream 要先攒在它自己的缓冲里再 str() 拷一次, 146 MB 的权重上很明显)。
 * ConstMemBuf : 把一块已有的内存当成只读 istream 的数据源 (**零拷贝**)。
 *   为什么不用 std::istringstream(buffer): 它的构造函数会**拷贝整块** buffer, 而权重
 *   文件到 146 MB —— 那份拷贝没有意义 (buffer 本来就已经在内存里了)。
 * 两者都只服务权重序列化这一条路径, 所以放在这里而不是单开一个头文件。
 */
class StringOutBuf : public std::streambuf
{
public:
    explicit StringOutBuf(std::string &out) : m_out(out) {}
protected:
    std::streamsize xsputn(const char *s, std::streamsize n) override
    {
        m_out.append(s, (std::size_t)n);
        return n;
    }
    int overflow(int c) override
    {
        if (c != EOF) {
            m_out.push_back((char)c);
        }
        return (c == EOF) ? EOF : c;
    }
private:
    std::string &m_out;
};

class ConstMemBuf : public std::streambuf
{
public:
    ConstMemBuf(const char *data, std::size_t size)
    {
        char *p = const_cast<char *>(data);
        setg(p, p, p + size);
    }
};

class Net
{
public:
    using FnLoss = std::function<Tensor(const Tensor&, const Tensor&)>;
    using Layers = std::vector<iLayer::sptr>;
    float alpha_;
    float beta_;
    /* ∂L/∂x of the most recent backward(). Exposed so callers that need to
       propagate through the network input (e.g. VAE's decoder) can read it
       instead of having to re-run a layer backward after its cache was cleared. */
    Tensor inputGrad;
protected:
    Layers layers;
public:
    Net():alpha_(1),beta_(1){}
    virtual ~Net(){}
    template<typename ...TLayer>
    explicit Net(TLayer&&...layer)
        :alpha_(1),beta_(1),layers({layer...}){}
    explicit Net(const Layers &layers_)
        :alpha_(1),beta_(1),layers(layers_){}
    /*
       ================================================================
        [2026-11 O9b] 拷贝构造 / 拷贝赋值 **delete**
       ================================================================
       原来是 `Net(const Net &r) : layers(r.layers) {}` —— `layers` 是
       `std::vector<std::shared_ptr<iLayer>>`, 所以那是**浅拷贝**: 拷贝出来的
       "另一张网"与本体共用同一组层对象 ⇒
         * `b.forward()` 写的是同一批 `layers[i]->o` (再次前向后互相覆盖);
         * `b.backward()` 累加进同一批 `g` (两份梯度叠在一起);
         * "备份 → 训练 → 回滚"里的备份跟着本体一起变 ⇒ 回滚是**空操作**。
       这个坑在本工程里**已经踩过两次**, 两处注释都写着同一句话:
         * `src/evagent.cpp` 的回滚路径 ("`RL::Net backup = valueNet;` 与本体共用
           同一组层, 回滚会变成空操作" ⇒ 现在改成"按同样结构新建 + copyTo");
         * `src/dqnabagent.h` 的备份路径 ("`RL::Net bak = m_trunk;` 只是给同一个主干
           起了个别名")。
       两处存活下来的代码都已经绕开了它, 于是这个构造器唯一的作用就是"让错误写法编得
       过去" ⇒ 直接 delete。要复制一张网请用 `copyTo()` / `softUpdateTo()`
       (那两处对形状的检查是 O9a 的事)。
       注: `Net x = makeNet();` 这类**右值是 prvalue** 的写法仍然合法 ——
       C++17 的保证省略在初始化时根本不构造临时对象, 所以用不到拷贝构造
       (`test/test_weights_main.cpp` 里那些 `Net net = makeNet();` 属于这一类)。
       ================================================================
    */
    Net(const Net &) = delete;
    Net &operator=(const Net &) = delete;
    /*
       [2026-11 O9b-2] 移动语义**必须保留**, 而且必须显式 `= default`。

       为什么: 全工程有十几处 `targetNet = Net(Layer<...>::_(...), ...)` 这种
       "把一个**临时网**赋给成员" 的写法 (dqn.cpp / ddpg.cpp / drpg.cpp / convdqn.cpp /
       convpg.cpp / qlstm.cpp / ppo.cpp 的 target 网都是这么建的)。一旦把拷贝赋值
       delete 掉、又不声明移动赋值, 这些赋值会回退到(已删除的)拷贝赋值 ⇒ 直接编译失败。
       而**移动**是安全的: `layers` 是 vector<shared_ptr<iLayer>>, 移动是"把那个向量
       搬走", 临时对象随即析构, 不存在"两张网共用同一批层"的问题 —— 那个问题只发生在
       **左值拷贝**上 (正是上面被 delete 的那两个)。
       语义与改动前一致: 原来这些语句走的是(浅)拷贝赋值, 效果同样是把临时对象的层向量
       交给成员; 移动版只是省掉了 shared_ptr 的引用计数加减。
    */
    Net(Net &&) = default;
    Net &operator=(Net &&) = default;
    /*
       [2026-11 O9b-3] **显式别名**: 让本网与 `r` 共用同一批层对象。

       这是原来那个浅拷贝构造/赋值的**唯一合法用途**, 现在只剩一个调用点:
       `test/test_evab_main.cpp` 的 `acceptNet` 对局闸门 —— 它要让"被训练的网络"与
       "当前采用的配置"在**同一份权重**上对局, 只有 blend 不同。那里明确写着
       "Net 的拷贝是浅拷贝, 正好符合这里的用途"。
       名字里带 `share` 是刻意的: 调用点必须一眼看出"改一个, 另一个也变"。
       除了这个用途, 想复制一张网请用 `copyTo()`。
    */
    void shareLayersFrom(const Net &r) { layers = r.layers; }

    inline Tensor& output() {return layers.back()->o;}

    inline iLayer* operator[](std::size_t i) {return layers.at(i).get();}

    inline std::size_t size() const {return layers.size();}

    /* 参数量 (只读诊断): 各层 paramCount 之和。见 iLayer::paramCount */
    long long paramCount() const
    {
        long long total = 0;
        for (std::size_t i = 0; i < layers.size(); i++) {
            total += layers[i]->paramCount();
        }
        return total;
    }
    /* [2026-11 Q3] 优化器状态的 L1 规模 (Σ|v|+Σ|m|) —— 用来证明冻结期间状态没动 */
    double momentL1() const
    {
        double s = 0.0;
        for (std::size_t i = 0; i < layers.size(); i++) {
            s += layers[i]->momentL1();
        }
        return s;
    }

    Tensor &forward(const Tensor &x, bool inference=false)
    {
        layers[0]->forward(x, inference);
        for (std::size_t i = 1; i < layers.size(); i++) {
            Tensor &out = layers[i - 1]->o;
            if ((layers[i - 1]->type == iLayer::LAYER_CONV2D ||
                 layers[i - 1]->type == iLayer::LAYER_MAXPOOLING ||
                 layers[i - 1]->type == iLayer::LAYER_AVGPOOLING)&&
                    layers[i]->type == iLayer::LAYER_FC) {
                layers[i]->forward(RL::flatten(out), inference);
            } else {
                layers[i]->forward(out, inference);
            }
        }
        return layers.back()->o;
    }

    /* 层 i 的输出喂给层 i+1 时需不需要先压平 (conv/pool -> FC 才需要) */
    bool needsFlatten(std::size_t preIndex) const
    {
        if (preIndex + 1 >= layers.size()) {
            return false;
        }
        const int pre = layers[preIndex]->type;
        return (pre == iLayer::LAYER_CONV2D ||
                pre == iLayer::LAYER_MAXPOOLING ||
                pre == iLayer::LAYER_AVGPOOLING) &&
               layers[preIndex + 1]->type == iLayer::LAYER_FC;
    }

    /*
        ============================================================
         R1 (2026-09): 部分前向 + 稀疏输出头
        ============================================================
        forwardTrunk 跑到**倒数第二层为止**并返回它的输出 —— 也就是"输出头将要吃到的
        那个张量" (actor 里就是 Tanh(h) 那 64 维)。配合 sparseLogits 就得到
        "只算合法列"的推理路径 (语义等价的推导见 iLayer::sparseLogits)。

        注意: 它**不写**最后一层的输出, 所以调用之后 output()/layers.back()->o 里
        是上一次全量前向的残留值 —— 不要读它。
    */
    Tensor &forwardTrunk(const Tensor &x, bool inference=false)
    {
        layers[0]->forward(x, inference);
        for (std::size_t i = 1; i + 1 < layers.size(); i++) {
            Tensor &out = layers[i - 1]->o;
            if (needsFlatten(i - 1)) {
                layers[i]->forward(RL::flatten(out), inference);
            } else {
                layers[i]->forward(out, inference);
            }
        }
        return (layers.size() >= 2) ? layers[layers.size() - 2]->o
                                    : layers.back()->o;
    }

    /*
        R1: 只算最后一层在 idx 上的 logits (激活前)。

        `h` 必须是 forwardTrunk() 的返回值 (倒数第二层的输出); conv/pool -> FC 的
        压平规则与 forward() 里一致, 所以两种写法喂给输出头的张量相同。
        返回 false 表示"这个网络/这次调用走不了稀疏路径"。
    */
    bool sparseLogits(const Tensor &h, const std::vector<int> &idx,
                      std::vector<float> &out) const
    {
        if (layers.empty()) {
            return false;
        }
        if (layers.size() >= 2 && needsFlatten(layers.size() - 2)) {
            Tensor flat = RL::flatten(h);
            return layers.back()->sparseLogits(flat, idx, out);
        }
        return layers.back()->sparseLogits(h, idx, out);
    }

    /*
        输出头能不能走"稀疏列 + 子集重新归一"这条捷径。
        两个条件缺一不可: 头支持 sparseLogits, 且它的激活是整向量 softmax 型
        (只有 softmax 才有"子集归一 = 全量后归一"这条性质)。
    */
    bool sparseOutputSupported() const
    {
        if (layers.empty()) {
            return false;
        }
        return layers.back()->supportsSparseLogits() &&
               layers.back()->subsetSoftmax();
    }

    void backward(const Tensor &x, const Tensor &loss)
    {
        layers[layers.size() - 1]->e = loss;
        backwardFrom(layers.size() - 1, x);
        return;
    }

    /*
       ============================================================
        从第 startIndex 层往回传到第 0 层 (R2, 2026-09)
       ============================================================
       `startIndex` 那一层的 `e` 必须由调用方先设好 —— 用途是"输出头自己用稀疏路径算完
       了梯度"的情形: R2 里训练前向只在**合法列**上做 softmax, 头的权重梯度与往下传的
       梯度都是稀疏算出来的 (见 PPO::accumulateGradSparse), 于是反向从**倒数第二层**
       开始, 头那一层不再走通用的 backward。

       语义与 backward() 完全一致 (backward 现在就是它的薄封装), 所以非稀疏路径一行
       都没变。
    */
    void backwardFrom(std::size_t startIndex, const Tensor &x)
    {
        for (int i = (int)startIndex; i > 0; i--) {
            iLayer::sptr layer = layers[i];
            iLayer::sptr preLayer = layers[i - 1];
            if ((preLayer->type == iLayer::LAYER_CONV2D ||
                 preLayer->type == iLayer::LAYER_MAXPOOLING ||
                 preLayer->type == iLayer::LAYER_AVGPOOLING)&&
                    layer->type == iLayer::LAYER_FC) {
                /* ⚠ backward 是累加语义（内部 matmulTnAcc）⇒ 出参必须先清零（v1 零填充，v2 不清零） */
                Tensor e(preLayer->e.numel(), 1);
                if (e.numel() > 0) { e.fill(0.0f); }
                layer->backward(RL::flatten(preLayer->o), e);
                /* [2026-10 P3 / C1] 原写法是 `preLayer->e.val = e.val;` —— 直接赋值缓冲
                   (会把长度也一起换掉)。C1 把 `val` 私有化之后走语义明确的入口:
                   只拷值、长度必须一致 (`copyValuesFrom` 内部就是 memcpy + 长度校验)。
                   这里 `e` 是按 `preLayer->e.numel()` 建的, 所以长度天然一致。 */
                RL::copyValuesFrom(preLayer->e, e);
            } else if (preLayer->type == iLayer::LAYER_LSTM) {
                /* LSTM uses BPTT via cacheError/cacheX cache */
                /* ⚠ 同上：backward 累加 ⇒ 出参先清零 */
                Tensor e(preLayer->o.numel(), 1);
                if (e.numel() > 0) { e.fill(0.0f); }
                layer->backward(preLayer->o, e);
                preLayer->cacheError(e);
            } else if (preLayer->type == iLayer::LAYER_SSM) {
                /* SSM uses the same BPTT pattern as LSTM */
                /* ⚠ 同上：backward 累加 ⇒ 出参先清零 */
                Tensor e(preLayer->o.numel(), 1);
                if (e.numel() > 0) { e.fill(0.0f); }
                layer->backward(preLayer->o, e);
                preLayer->cacheError(e);
            } else if (preLayer->type == iLayer::LAYER_MAMBA) {
                /* MambaLayer uses the same BPTT pattern as SSM/LSTM */
                /* ⚠ 同上：backward 累加 ⇒ 出参先清零 */
                Tensor e(preLayer->o.numel(), 1);
                if (e.numel() > 0) { e.fill(0.0f); }
                layer->backward(preLayer->o, e);
                preLayer->cacheError(e);
            }
            /*
               [2026-10] 这里原来还有一条
                 `(type == LAYER_ATTENTION || LAYER_MHA || LAYER_SCALEDCONCAT || LAYER_MOE)
                  && layer->type == LAYER_FC`
               的分支 —— 但它的函数体与下面的 `else` **一字不差**, 是"看起来有特殊处理、
               实际什么都没做"的死分支 (看代码的人会以为这几层走了别的路, 而 LAYER_ATTENTION
               那条线本身是死代码, 见 ilayer.h 的 `requireWired` 与
               chinesechess/docs/tb_expert_training_2026_10.md §9.3)。删掉它不改变任何行为。
            */
            else {
                /*
                   ⚠ [2026-12 迁移修正] `layer->backward(preLayer->o, preLayer->e)` 的第三个
                   参数是**累加出参**（层内部一律走 `matmulTnAcc` / `simdops::add`），所以
                   `preLayer->e` 必须先清零。v1 的 Tensor 构造是零填充，于是"层自己在上一次
                   反向末尾把 e 清零"这条协议之外**还有一层兜底**；v2 不清零 ⇒ 第一次反向
                   就把堆垃圾累加进去。
                   实测：`test_grad` 的 B 节（生产配置 MOE<TB>）`moe.wg@805` 解析 +0.028730
                   而中心差分 −0.0113（且随 eps 稳定），以及 `test_bc` 的
                   "克隆前一致、克隆后跨运行跳变"。
                */
                if (preLayer->e.valid() && preLayer->e.numel() > 0) {
                    preLayer->e.fill(0.0f);
                }
                layer->backward(preLayer->o, preLayer->e);
            }
        }
        /* Also backprop through layer[0] so compound layers
           (TransformerBlock, MHA, etc.) execute their internal
           backward logic, compute LN/MHA gradients, and clear caches.
           The buffer copies the SHAPE OF THE NETWORK INPUT x, not a flat
           (totalSize, 1):
             * sizing it by layer[0]'s OUTPUT made the kikj() inside
               Layer<Fn>::backward index w out of bounds whenever
               inputDim != outputDim;
             * sizing it flat broke conv-first networks entirely — Conv2d::
               backward indexes ei.shape()[1] and ei.shape()[2], and a 2-D {N,1}
               shape has no index 2, so every training step of ConvPG/ConvDQN
               read past the end of the shape vector (AddressSanitizer:
               heap-buffer-overflow at conv2d.hpp:223).
           The result is kept in inputGrad rather than discarded. */
        /* ⚠ backward 是累加语义 ⇒ inputGrad 必须先清零（v1 的 Tensor(shape) 零填充，v2 不清零） */
        inputGrad = Tensor::zeros(x.shape());
        layers[0]->backward(x, inputGrad);
        return;
    }

    /*
       clipGrad 以前是**写死 true** 的, 外面没法关。而 Optimize::RMSProp 里的
       clipGrad 做的是 `dw /= dw.norm2()` —— 对每个张量各做一次全量范数 + 全量除法。
       两点代价:
         * 性能: 每步对全部参数多做一遍读 + 一遍读写 (实测占了一步 trainStep 的大头)
         * 语义: 按范数归一化会把每层的梯度**缩成单位长度**, 梯度的大小信息被抹掉 ——
           而 RMSProp 本身已经在做逐参数的尺度归一, 再叠一层全局归一之后, 每层的
           有效步长恒等于 lr, 与真实梯度大小无关。
       默认仍是 true (保持既有行为不变), 想关掉/做对比实验的调用方可以显式传 false。
    */
    void RMSProp(float lr, float rho=0.9, float decay=0, bool clipGrad=true)
    {
        for (std::size_t i = 0; i < layers.size(); i++) {
            layers[i]->RMSProp(lr, rho, decay, clipGrad);
        }
        return;
    }

    /*
       ============================================================
        [2026-10] 按"裁剪口径"跑一次 RMSProp (见 rl/optimize.h 的 GradClipMode)
       ============================================================
       三种模式的语义差别、以及"为什么它对 RMSProp 几乎是空操作"都在 `GradClipMode`
       的注释里; 这里只说实现:
         * `PerTensorUnitNorm` → 直接走上面那个老函数 (逐位不变, 不额外遍历);
         * `GlobalNorm`        → 先 `gradNorm2()` 求和, 超限时 `scaleGrad(m/n)` **就地**
                                 缩小每层梯度, 再走 `clipGrad=false` 的 RMSProp;
         * `None`              → 直接 `clipGrad=false`。
       为什么"缩放就地把梯度改掉"可以接受: 梯度缓冲本来就是**每一步用完即清**
       (各层的 RMSProp 末尾都 `g.zero()`), 所以缩放不会污染下一步; 而且它省掉了
       "再开一批全尺寸临时张量"的内存 (TB 骨干下这是 GB 级的差别)。
       `maxNorm <= 0` 视为不裁剪, 免得调用方误传 0 把梯度清成 0。
    */
    void RMSPropMode(float lr, float rho, float decay, int mode, float maxNorm)
    {
        if (mode == GRAD_CLIP_PER_TENSOR_UNIT_NORM) {
            RMSProp(lr, rho, decay, true);
            return;
        }
        if (mode == GRAD_CLIP_GLOBAL_NORM && maxNorm > 0.0f) {
            const double n2 = gradNorm2();
            if (n2 > 0.0) {
                const double n = std::sqrt(n2);
                if (n > (double)maxNorm) {
                    scaleGrad((float)((double)maxNorm / n));
                }
            }
        }
        RMSProp(lr, rho, decay, false);
    }

    /*
       ================================================================
       [2026-11 M1] `AdamMode`: 与 `RMSPropMode` **同形状**的 Adam 更新入口
       ================================================================
       为什么需要一个 Mode 版本而不是直接用 `Adam()`:
       `applyGradients` 走的是带裁剪口径的 `RMSPropMode(lr, rho, decay, mode, maxNorm)`,
       若 Adam 只有不带口径的 `Adam(lr, alpha, beta, decay)`, 那么"A/B 两个优化器"就会
       悄悄**同时差了一个裁剪口径** —— 那是本工程最恨的那类混淆。所以这里让两者
       接受完全相同的 `(mode, maxNorm)`, 裁剪口径的代码路径也逐行对齐。

       ⚠ 参数语义 (与 rl/optimize.h 的 `Optimize::Adam` 一致, 与论文的命名相反, 别记反):
         * `alpha` = **一阶矩**的衰减系数 (论文里的 β1, 常取 0.9);
         * `beta`  = **二阶矩**的衰减系数 (论文里的 β2, 常取 0.999)。
         本工程 `Net::Adam` 的默认是 `alpha=0.99, beta=0.9` —— 即"长动量 + 短方差记忆",
         对非平稳**方差侧友好、动量侧危险**。M1 的调用方显式传 0.9 / 0.95。
       `alpha_ / beta_` 是偏置修正的幂 (从 1 开始, 每次 ×alpha / ×beta), 属于**本网络实例**
       的状态 ⇒ 新建 clone 会从 t=1 重来 (这一条在 M1 的文档里要写明)。
       ================================================================
    */
    void AdamMode(float lr, float alpha, float beta, float decay, int mode, float maxNorm,
                  bool clipGrad = true)
    {
        if (mode == GRAD_CLIP_PER_TENSOR_UNIT_NORM) {
            Adam(lr, alpha, beta, decay);
            return;
        }
        if (mode == GRAD_CLIP_GLOBAL_NORM && maxNorm > 0.0f) {
            const double n2 = gradNorm2();
            if (n2 > 0.0) {
                const double n = std::sqrt(n2);
                if (n > (double)maxNorm) {
                    scaleGrad((float)((double)maxNorm / n));
                }
            }
        }
        /* `Adam(lr, alpha, beta, decay)` 走的是 `Net::Adam` 的 clipGrad=true 硬编码路径;
           Adam 自己已经逐坐标归一, 再叠一层逐张量单位范数会把"梯度大小"再次抹掉
           (与 RMSProp 那条注释同一条理由)。所以这里用 alpha_/beta_ 直接调层。 */
        (void)clipGrad;
        alpha_ *= alpha;
        beta_ *= beta;
        for (std::size_t i = 0; i < layers.size(); i++) {
            layers[i]->Adam(lr, alpha, beta, alpha_, beta_, decay, false);
        }
    }

    /*
       全网梯度范数² (只统计实现了 `gradNorm2()` 的层; 见 ilayer.h 的说明)。
       用途: ① `GlobalNorm` 裁剪; ② 面板/报告里的"这一步的信号有多大"读数 ——
       本工程此前**没有**这个数, 于是"学习率要不要跟"只能靠试。
    */
    double gradNorm2() const
    {
        double s = 0.0;
        for (std::size_t i = 0; i < layers.size(); i++) {
            s += layers[i]->gradNorm2();
        }
        return s;
    }
    double gradNorm() const { return std::sqrt(gradNorm2()); }

    /* 把全网所有层的梯度张量乘 s (全局裁剪用; 未实现的层原样不动) */
    void scaleGrad(float s)
    {
        for (std::size_t i = 0; i < layers.size(); i++) {
            layers[i]->scaleGrad(s);
        }
    }

    /* 逐层梯度范数 (只读诊断): 输出 "层号:范数" 的文本, 给报告/面板用 */
    std::string gradNormReport() const
    {
        std::ostringstream os;
        for (std::size_t i = 0; i < layers.size(); i++) {
            const double n2 = layers[i]->gradNorm2();
            os << (i == 0 ? "" : " ") << i << ":" << std::sqrt(n2);
        }
        return os.str();
    }

    void Adam(float lr, float alpha=0.99, float beta=0.9, float decay=0)
    {
        alpha_ *= alpha;
        beta_ *= beta;
        for (std::size_t i = 0; i < layers.size(); i++) {
            layers[i]->Adam(lr, alpha, beta, alpha_, beta_, decay, true);
        }
        return;
    }

    void clamp(float c0, float cn)
    {
        for (std::size_t i = 0; i < layers.size(); i++) {
            layers[i]->clamp(c0, cn);
        }
        return;
    }

    void copyTo(Net& dstNet)
    {
        for (std::size_t i = 0; i < layers.size(); i++) {
            layers[i]->copyTo(dstNet.layers[i].get());
        }
        return;
    }
    void softUpdateTo(Net& dstNet, float alpha)
    {
        for (std::size_t i = 0; i < layers.size(); i++) {
            layers[i]->softUpdateTo(dstNet.layers[i].get(), alpha);
        }
        return;
    }

    /*
       ============================================================
        权重文件: 带校验头的原子写入 (v2)
       ============================================================

       格式:
           CHWGT2 <层数> <类型指纹>
           <第 0 层的一行/若干行张量>
           ...
       头一行是**自描述**的: 载入时先比层数与"每层的 layer type 序列"算出来的
       FNV-1a 指纹, 不匹配就直接失败 —— 以前把某个 agent 的权重喂给另一个结构
       不同的 agent 时, 没有任何检查, 结果是一堆形状错乱的张量被静默载入, 直到
       某次前向才崩 (或者更糟: 不崩但输出全是垃圾)。

       写入是**原子**的: 先写 `<path>.tmp`, 成功后用 std::filesystem::rename 覆盖
       原文件。这样"存到一半崩了/被 kill 了"不会把上一次训练好的模型毁掉 ——
       后台训练每轮都在存盘, 而关窗时正好可能打断它。

       张量本身用 Tensor::toString 的 v2 编码 (base64 原始数据, 无损, 见 tensor.hpp)。
       载入时同时兼容 v1 的纯文本格式 (没有 CHWGT2 头), 所以旧权重文件照样能读。
       ============================================================
    */
    static constexpr const char *kWeightMagic = "CHWGT2";
    static constexpr const char *kWeightTmpSuffix = ".tmp";

    /*
       ================================================================
        [2026-12-24 M8] **调用方语义标签** —— 头里的第 5 个可选字段
       ================================================================
       要解决的洞: 权重文件记了**形状** (层数 / 两个结构指纹 / 元素总数), 但不记
       **这个网络的输入是怎么编码出来的**。于是"把状态编码改了 (1440 → 1710 那种)
       而元素总数恰好没变"的两种情况(例如把某个平面换成语义不同、但仍是同样宽度的
       另一个量), 载入会**静默成功**, 网络照旧前向 —— 输出的全是垃圾, 一句报错都没有。
       本工程对"交叉载入"的承诺 (README / test_match) 只覆盖结构, 没覆盖**语义**。

       做法: 调用方 (游戏侧, 因为它才知道编码的事 —— 规则 9: rlcore 不许知道
       状态编码) 在 save/load 前把这个 `semanticTag` 设成一个自由格式的短标签,
       例如 `xiangqi/planes19/state1710/v1`。它被写进头里, 载入时:
         * 文件有标签 && 本次期望的标签非空 && 两者不同 ⇒ **拒绝载入** (响亮报错);
         * 文件没有标签 (改动前的存量权重)             ⇒ **照旧接受** 并计数 ——
           否则 `weights/` 下所有文件会一次改动集体失效 (C14 那个坑);
         * 本次期望的标签为空 (没人关心)                ⇒ 忽略文件里的标签。
       `tagMissingOnLoad_` 是"还有多少存量文件没有标签"的唯一读数。
       ⚠ 标签里**不许有空格** (它是 `>>` 分隔的字段), 有空格时 save/load 会拒绝。
       ================================================================
    */
    std::string semanticTag;
    static long long tagMissingOnLoad() { return tagMissingOnLoad_; }
    static long long tagMismatchRejects() { return tagMismatchRejects_; }
    /* 读数: 载入到"没有标签的存量文件"多少次 / 因标签不符被拒多少次 */
    inline static long long tagMissingOnLoad_ = 0;
    inline static long long tagMismatchRejects_ = 0;

    /*
       ================================================================
        结构指纹 —— [2026-11 O9a] 保留 v1，**另加**一个带形状的 v2
       ================================================================
       原来只哈希"层类型序列"(`for i: h ^= type`), 维度靠下游的
       "文件元素总数 == paramCount()" 兜底。那个兜底挡不住一整类真实错配:
       把两个隐层从 (64, 128) 换成 (128, 64), 且第一层输入 == 最后一层输出时 ——
         * 层类型序列不变   ⇒ v1 指纹不变;
         * 元素总数不变     ⇒ paramCount 兜底也过 (实测 13016 == 13016,
            见 test_weights 的 [O9a] 两条断言);
         ⇒ 载入被放行, 然后 `iFcLayer::read` 里的 `w = tensorFromString(ws)`
            把张量整块换成文件里的形状。轻则下一次前向 `contractFailMm` abort,
            重则形状碰巧能乘、输出全是垃圾 —— 而"交叉载入会被结构指纹当场拒绝"
            是本工程的明确承诺 (README / test_match [2.14])。

       ⚠ **为什么不直接把 v1 换掉**: 那样等于让 `weights/` 下**所有已有文件**在
       一次改动后集体失效 —— 本工程吃过这个亏 (C14: 权重集体失效之后所有"续训"
       都静默从随机权重开始)。所以改成"两个指纹并存":
         * v1 (`structureFingerprint`)   —— 旧公式, 仍然写在文件头里, 旧文件照旧可读;
         * v2 (`structureFingerprintV2`) —— 带每层 `paramCount()` 与权重形状,
                                            新文件才写; 读到时**必须**匹配。
       于是: 老文件的行为与改动前**一字不差**; 新文件获得形状级保护;
       而"用新文件去喂另一张同类型不同形状的网"会当场被拒 (v2 对不上)。
       ================================================================
    */
    std::uint64_t structureFingerprint() const
    {
        std::uint64_t h = 1469598103934665603ULL;   /* FNV-1a offset basis */
        for (std::size_t i = 0; i < layers.size(); i++) {
            const std::uint64_t t = (std::uint64_t)(int)layers[i]->type;
            h ^= t;
            h *= 1099511628211ULL;
        }
        return h;
    }

    /*
       v2 指纹: v1 的全部内容 **加上** 每层的参数量与(若有)二维权重形状。
       混入顺序固定 (层序 → 类型 → 参数量 → 形状), 所以同一结构任何时候都得到同一个数。
       两者都只读, 不碰数值。
    */
    std::uint64_t structureFingerprintV2() const
    {
        std::uint64_t h = 1469598103934665603ULL;   /* 同一套 FNV-1a 参数 */
        const std::uint64_t prime = 1099511628211ULL;
        auto mix = [&h, prime](std::uint64_t v) {
            h ^= v;
            h *= prime;
        };
        for (std::size_t i = 0; i < layers.size(); i++) {
            mix((std::uint64_t)(int)layers[i]->type);
            mix((std::uint64_t)layers[i]->paramCount());
            int rows = 0, cols = 0;
            if (layers[i]->paramShape(rows, cols)) {
                mix((std::uint64_t)(std::uint32_t)rows);
                mix((std::uint64_t)(std::uint32_t)cols);
            } else {
                mix(0ULL);          /* 与"有形状"区分开, 免得 (0,0) 与"无形状"同码 */
            }
        }
        return h;
    }

    /*
       ---- payload 的写出: 磁盘与内存**共用这一份** (2026-10) ----
       两份实现迟早漂移, 而漂移的表现是"内存版与磁盘版写出的字节不同" —— 那是那种
       查起来最贵的 bug (同一个网络, 两条路读回来的东西不一样)。所以格式只写在这里,
       `save()` 只负责"把这一串字节送到哪儿去"。
    */
    void writePayload(std::ostream &os) const { writePayloadWith(os, semanticTag); }

    /*
       [2026-12-24 M8] 带显式标签的写出: `save()` 是 const 成员函数, 而
       `RL::PPO::save` 要在**不改成员**的前提下把调用方的标签写进去 ⇒ 需要这个入口。
       (Net 的拷贝构造是 delete 的 (O9b), 所以不能"拷一份、给它设标签"那条路。)
    */
    void writePayloadWith(std::ostream &os, const std::string &tag) const
    {
        /*
           [2026-11 O9a] 头里现在有**两个**指纹:
             CHWGT2 <层数> <v1 类型序列指纹> <v2 形状指纹> [<语义标签>]
           旧文件只有前三个字段 (没有 v2) —— 读侧按"可选第 4 个字段"处理, 所以
           旧权重照旧能读, 行为与改动前一字不差 (见 structureFingerprintV2 的说明)。
           [2026-12-24 M8] 第 5 个字段 = 调用方的语义标签 (默认不写 ⇒ 字节与改动前相同)。
        */
        os << kWeightMagic << " " << layers.size() << " "
           << structureFingerprint() << " "
           << structureFingerprintV2();
        if (!tag.empty()) {
            os << " " << tag;
        }
        os << "\n";
        for (std::size_t i = 0; i < layers.size(); i++) {
            layers[i]->write(os);
        }
    }

    int save(const std::string &fileName) const { return saveWith(fileName, semanticTag); }

    int saveWith(const std::string &fileName, const std::string &tag) const
    {
        /*
           [2026-12-24 M8] 标签是 `>>` 分隔的字段 ⇒ 带空格会写进文件却读不回来
           (读侧只取第一个 token)。宁可在这里**响亮拒绝**, 也不要留下一个
           "存得下、载不回"的文件。
        */
        if (!tag.empty() && tag.find_first_of(" \t\r\n") != std::string::npos) {
            std::cerr << "[weights] " << fileName
                      << ": 语义标签里有空白字符 (\"" << tag
                      << "\") —— 头是空格分隔的, 这样写出去读不回来, 拒绝保存"
                      << std::endl;
            return -1;
        }
        /*
           [2026-10 用户口径 "对弈期间不更新保存模型权重"] 临时权重路径在对弈期间**改走
           内存** (见 weightio.hpp): 写出的字节与磁盘版逐字节相同, 只是不落盘 ——
           后台训练那一轮的往返因此照常跑完, 而 weights/ 目录里一个临时文件都不多。
           返回 true = 已经接管, 这里**故意不碰磁盘** (读侧用的是同一个判据)。
        */
        if (WeightIO::shouldDivert(fileName)) {
            std::string payload;
            {
                StringOutBuf buf(payload);
                std::ostream os(&buf);
                writePayloadWith(os, tag);
                os.flush();
                if (!os.good()) {
                    return -1;
                }
            }
            return WeightIO::divertWrite(fileName, std::move(payload)) ? 0 : -1;
        }

        const std::string tmp = fileName + kWeightTmpSuffix;
        {
            std::ofstream file(tmp, std::ios::binary | std::ios::trunc);
            if (!file.is_open()) {
                return -1;
            }
            writePayloadWith(file, tag);
            file.flush();
            if (!file.good()) {
                /* 磁盘满 / 权限问题: 删掉半截的临时文件, 保留原文件 */
                file.close();
                std::remove(tmp.c_str());
                return -1;
            }
        }
        /* 原子替换。rename 在 Windows 上也允许覆盖已存在的目标 (MOVEFILE_REPLACE_EXISTING) */
        std::error_code ec;
        std::filesystem::rename(tmp, fileName, ec);
        if (ec) {
            /* 跨设备等罕见情况下退化成"拷贝 + 删除" */
            std::filesystem::copy_file(tmp, fileName,
                                       std::filesystem::copy_options::overwrite_existing, ec);
            std::remove(tmp.c_str());
            if (ec) {
                return -1;
            }
        }
        return 0;
    }

    int load(const std::string &fileName)
    {
        /*
           ---- 取字节: **内存优先, 磁盘回落** (2026-10 对弈期间的临时权重不落盘) ----
           内存里有这一份 = 它是对弈期间写出来的临时权重 (见上面 save 的说明); 没有就按
           原来的方式读磁盘 —— "改道关着"时这条路径与改动前逐字节相同。
        */
        std::string buffer;
        const bool fromMemory = WeightIO::divertLookup(fileName, buffer);
        if (!fromMemory) {
            std::ifstream in(fileName, std::ios::binary | std::ios::ate);
            if (!in.is_open()) {
                std::cerr << "[weights] " << fileName << ": 打不开" << std::endl;
                return -1;
            }
            const std::streamoff size = in.tellg();
            if (size <= 0) {
                std::cerr << "[weights] " << fileName << ": 空文件" << std::endl;
                return -1;
            }
            in.seekg(0, std::ios::beg);
            buffer.resize((std::size_t)size);
            in.read(&buffer[0], size);
            if (!in.good() && !in.eof()) {
                std::cerr << "[weights] " << fileName << ": 读入失败" << std::endl;
                return -1;
            }
        }
        if (buffer.empty()) {
            std::cerr << "[weights] " << fileName << ": 空文件" << std::endl;
            return -1;
        }

        /*
           第一行 (v2 的头, 或者 v1 的第一个张量) 从 **buffer 上切** —— 不再从 ifstream
           上 getline。这样"内存"与"磁盘"两个来源走的是同一段解析代码, 不会因为两条来源
           各自的实现而漂移。
        */
        const std::size_t firstEol = buffer.find('\n');
        const std::size_t firstLen =
            (firstEol == std::string::npos) ? buffer.size() : firstEol;
        const std::string firstLine = buffer.substr(0, firstLen);

        /*
           先看第一行是不是 v2 的头。不是的话 (老文件, 第一行就是第一个张量) 要从
           **开头**按 v1 逐层读 —— 这样老权重文件不需要任何转换。
        */
        const std::size_t magicLen = std::strlen(kWeightMagic);
        const bool isV2 = (firstLine.compare(0, magicLen, kWeightMagic) == 0);
        std::size_t payloadStart = 0;
        if (isV2) {
            std::istringstream hs(firstLine);
            std::string magic;
            std::size_t count = 0;
            std::uint64_t fp = 0;
            hs >> magic >> count >> fp;
            if (count != layers.size()) {
                std::cerr << "[weights] " << fileName << ": 层数不匹配 (文件 "
                          << count << ", 当前网络 " << layers.size() << ")" << std::endl;
                return -1;
            }
            if (fp != structureFingerprint()) {
                std::cerr << "[weights] " << fileName << ": 结构指纹不匹配 (文件 "
                          << fp << ", 当前网络 " << structureFingerprint()
                          << ") —— 这个权重文件不是给这个网络的" << std::endl;
                return -1;
            }
            /*
               [2026-11 O9a] **可选的第 4 个字段 = 带形状的 v2 指纹**。
               有就一定要对上 (那是新文件, 形状级保护已生效); 没有就是改动前的旧文件,
               行为与原来一字不差 —— 于是这次改动**不会**让 `weights/` 下的存量文件
               集体失效 (本工程在 C14 吃过一次那个亏)。
               两个指纹分开报错是刻意的: "v1 过、v2 不过" 的唯一解释是
               **层类型序列相同而形状不同** —— 那正是这条新字段要抓的那一类,
               也是原来看不见的那一类。
            */
            std::uint64_t fp2 = 0;
            if (hs >> fp2) {
                if (fp2 != structureFingerprintV2()) {
                    std::cerr << "[weights] " << fileName
                              << ": 形状指纹不匹配 (文件 " << fp2
                              << ", 当前网络 " << structureFingerprintV2()
                              << ") —— 层类型序列相同但**参数形状不同** "
                                 "(例如两个隐层的宽度互换), 拒绝载入"
                              << std::endl;
                    return -1;
                }
            }
            /*
               [2026-12-24 M8] 第 5 个可选字段 = 调用方语义标签 (见 semanticTag 的注释)。
               三条判据: 有标签且期望非空 ⇒ 必须相等; 文件没标签 ⇒ 照旧接受 (存量不失效);
               期望为空 ⇒ 忽略。**在改动网络之前**判定, 仍守"载入失败时网络不变"。
            */
            {
                std::string fileTag;
                const bool hasTag = static_cast<bool>(hs >> fileTag);
                if (!semanticTag.empty()) {
                    if (!hasTag) {
                        tagMissingOnLoad_++;
                    } else if (fileTag != semanticTag) {
                        tagMismatchRejects_++;
                        std::cerr << "[weights] " << fileName
                                  << ": 语义标签不匹配 (文件 \"" << fileTag
                                  << "\", 当前期望 \"" << semanticTag
                                  << "\") —— 这份权重是**另一种状态编码**训练出来的,"
                                     " 载入它会静默算出垃圾, 拒绝载入" << std::endl;
                        return -1;
                    }
                }
            }
            payloadStart = (firstEol == std::string::npos) ? buffer.size() : firstEol + 1;
        }

        /*
           ============================================================
            第一步: 预校验 payload 的**每一行**(但不改动网络)
           ============================================================
           为什么值得多校验一遍: 载入失败时**绝不能**把网络改成半成品。各 agent 的
           loadModel() 在失败时只返回 false (调用方看一眼就接着用), 如果这时某些
           张量已经被写成了空张量 (解码失败时 fromString 返回的就是空张量), 下一次
           前向就是越界读 —— 一个坏文件能把"载入失败"升级成段错误。

           每一行的编码都是自校验的: 形状要能解析、base64 长度要等于形状的乘积 ×
           sizeof(T)、CRC32 要对得上。所以"所有行都能解码"等价于"这个文件完整"。

           **在内存里扫**: 权重文件一个可以到 146 MB, 实测
             整块读进来           1075 MB/s
             ifstream + getline 逐行 143 MB/s      <- 慢 7 倍, 而且下面"真正载入"那一遍
                                                      还要再来一次
           所以字节块要么来自**内存** (对弈期间改道的临时权重, 见本函数开头),
           要么整块读进内存 (几十毫秒), 预校验直接在内存上用 memchr 切行 ——
           省掉一次磁盘读和一整轮逐行流式读取。稀疏 MoE 那 3 个 146 MB 的文件因此从
           ~15 秒降到 ~6 秒 (启动 19 s -> 10 s 量级)。
        */
        std::size_t lineNo = 0;
        /*
           v2 文件的第一行是头 (CHWGT2 <层数> <指纹>), 它不是张量, 跳过;
           老格式 (v1) 的第一行就是第一个张量, 所以从 0 开始 ——
           这两件事已经在上面算成了 payloadStart (内存/磁盘两个来源走**同一段**代码)。
           (第一版忘了跳过头, 于是每个文件都在"第 1 个张量校验失败" —— 而这个
            错误又恰好被"载入失败不影响网络"那条保证掩盖住了: 网络是好的,
            只是什么都没载入。test_weights 立刻抓到了。)
        */
        std::size_t scan = payloadStart;
        /*
           **元素总数校验** (维度守卫)。
           为什么必须有: v2 的"结构指纹"只哈希**层的类型序列**, 不含任何维度 ——
           于是"同一套层结构、但输入维度不同"的文件指纹完全一样, 载入会被放行, 而
           `Layer::read` 是 `w = tensorFromString(...)` (整块替换), 网络的张量就被
           **静默换成文件里的形状**, 直到某次前向才崩 (或者更糟: 不崩但输出全是垃圾)。
           这正是 CHWGT2 想防的那类失效, 只是漏掉了维度这一维。
           这里的判据是"文件里所有张量的元素总数 == 当前网络的 paramCount()":
           任何维度变化 (输入维、隐层宽、专家数…只要总参数变了) 都会被拦下,
           而且**在改动网络之前** (仍守"载入失败时网络保持不变"的保证)。
           场景来源: 给某个 agent 的状态编码加平面 (1440 -> 1710) 之后, 旧权重文件必须
           是"被明确拒绝", 而不是"被静默读成另一个形状"。
        */
        long long fileElements = 0;
        while (scan < buffer.size()) {
            const std::size_t lineStart = scan;
            const std::size_t eol = buffer.find('\n', scan);
            std::size_t len = 0;
            if (eol == std::string::npos) {
                len = buffer.size() - lineStart;
                scan = buffer.size();
            } else {
                len = eol - lineStart;
                scan = eol + 1;
            }
            if (len == 0) {
                continue;   /* 末尾多一个换行是正常的 */
            }
            /*
               [2026-10] **非张量的自描述标记行**要跳过, 且**不计入**元素总数。
               目前唯一的生产者 = 序列专家的位置编码 (`POS2D` / `POSROPE`; 见
               `codec::isMetaMarkerLine` 的说明: 不跳它就会出现"存得下去、载不回来" ——
               实测 `第 5 个张量校验失败`)。白名单是精确匹配, 不是"首字符是字母就放行",
               所以"文件被截断成半行"这类真损坏仍然会被拦下。
            */
            if (codec::isMetaMarkerLine(buffer.data() + lineStart, len)) {
                continue;
            }
            lineNo++;
            long long lineElements = 0;
            if (!validateEncodedCountLine(buffer.data() + lineStart, len, lineElements)) {
                std::cerr << "[weights] " << fileName << ": 第 " << lineNo
                          << " 个张量校验失败 (文件被截断/损坏? ), "
                             "已放弃这次载入, 网络保持不变" << std::endl;
                return -1;
            }
            fileElements += lineElements;
        }
        if (lineNo == 0) {
            std::cerr << "[weights] " << fileName << ": 没有张量数据" << std::endl;
            return -1;
        }
        if (fileElements != paramCount()) {
            std::cerr << "[weights] " << fileName << ": 参数量不匹配 (文件 "
                      << fileElements << " 个元素, 当前网络 " << paramCount()
                      << " 个) —— 层类型一样但**维度不同**, 典型的来源是状态编码改了"
                         " (例如加了规则上下文平面)。拒绝载入, 网络保持不变。"
                      << std::endl;
            return -1;
        }

        /*
           第二步: 真正载入 (从 payload 开头重新读一遍)。
           数据源是**内存里的 buffer** (零拷贝的 ConstMemBuf), 不再是 ifstream ——
           这样"内存里那份临时权重"与"磁盘上的文件"走的是同一条载入代码, 不会出现
           "其中一种来源能载入、另一种不行"的分叉。
        */
        ConstMemBuf payloadBuf(buffer.data() + payloadStart,
                               buffer.size() - payloadStart);
        std::istream payload(&payloadBuf);
        codec::decodeFailedRef() = false;
        for (std::size_t i = 0; i < layers.size(); i++) {
            layers[i]->read(payload);
        }
        /*
           payload.fail() 用来抓"在行边界上被截断"的文件: 这种情况下每一行都是完整的
           (预校验会通过), 但行数不够, 最后几层的 getline 会失败。
        */
        if (payload.fail() || codec::decodeFailedRef()) {
            std::cerr << "[weights] " << fileName
                      << ": 张量数量不足 (文件被截断?), 这次载入不可信" << std::endl;
            return -1;
        }
        return 0;
    }
};

}
#endif // NET_HPP
