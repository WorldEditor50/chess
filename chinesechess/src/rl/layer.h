#ifndef LAYER_H
#define LAYER_H
#include <memory>
#include <iostream>
#include <fstream>
#include "util.hpp"
#include "optimize.h"
#include "activate.h"
#include "ilayer.h"
/* [2026-12 D1] 权重行的编解码：v1 的 `Tensor::toString/fromString` 现在在
   rlcore 的 data/tensor_io.h（`codec::encodeTensorLine` / `decodeTensorLine`），
   存量权重文件格式与解码失败旗标语义都不变。 */
#include "data/tensor_io.h"
/* [2026-12 D1] v1 的 `linalg::matmulAcc/kikj/ikjk` 现在就是 rlcore 的
   linalg::gemvAcc / matmulTnAcc / matmulNtAcc（取头的注释写明"≡ 旧 MM::xxx"，
   累加语义与 k 升序口径也一致 ⇒ 逐位不变）。 */
#include "linalg/gemm.h"

namespace RL {

class iFcLayer : public iLayer
{
public:
    class FcGrad
    {
    public:
        Tensor w;
        Tensor b;
    public:
        FcGrad(){}
        FcGrad(std::size_t outputDim, std::size_t inputDim)
        {
            w = Tensor::zeros(Shape({(int)outputDim, (int)inputDim}));
            b = Tensor::zeros(Shape({(int)outputDim, 1}));
        }
        explicit FcGrad(const FcGrad &r)
            /* ⚠ v1 是深拷贝；新 Tensor 的拷贝只共享 Storage ⇒ 显式 clone() */
            /* ⚠ 空张量（withGrad=false 时 g/v/m 根本没分配）不能 clone ——
               rlcore 的 `Tensor::clone` 对空张量是**响亮失败**（throw），
               而"按值拷贝一个未分配梯度的层"在构造期就会命中（实测：
               SeqTransformerExpert 构造时抛 `Tensor::clone: 空张量`）。 */
            :w(r.w.valid() ? r.w.clone() : Tensor()),
             b(r.b.valid() ? r.b.clone() : Tensor()){}
        void zero()
        {
            w.fill(0.0f);   /* v1: .zero() */
            b.fill(0.0f);   /* v1: .zero() */
            return;
        }
    };
public:
    std::size_t inputDim;
    std::size_t outputDim;
    bool bias;
    Tensor w;
    Tensor b;
    FcGrad g;
    FcGrad v;
    FcGrad m;
public:
    /* 参数量 = 权重 + 偏置 (iFcLayer 的全部可训练标量) */
    long long paramCount() const override
    {
        return (long long)w.numel() + (long long)b.numel();
    }
    /* [2026-11 Q3] 优化器状态的规模: RMSProp 用 v, Adam 用 v+m (两者都算, 与开哪个无关) */
    double momentL1() const override
    {
        double s = 0.0;
        for (std::size_t i = 0; i < v.w.numel(); i++) { s += std::fabs((double)v.w[i]); }
        for (std::size_t i = 0; i < v.b.numel(); i++) { s += std::fabs((double)v.b[i]); }
        for (std::size_t i = 0; i < m.w.numel(); i++) { s += std::fabs((double)m.w[i]); }
        for (std::size_t i = 0; i < m.b.numel(); i++) { s += std::fabs((double)m.b[i]); }
        return s;
    }

    /*
       [2026-11 O9a] 报告权重形状 (rows = outputDim, cols = inputDim)。
       `Net::structureFingerprint()` 把它混进指纹 ⇒ "交换两个隐层宽度" 这类
       **类型序列与元素总数都不变**的错配会被拒。见 ilayer.h 里这个接口的说明。
    */
    bool paramShape(int &rows, int &cols) const override
    {
        rows = (int)outputDim;
        cols = (int)inputDim;
        return true;
    }

    /* R1: 全连接层的输出是逐行独立的, 所以"只算 idx 那几行"永远可行 */
    bool supportsSparseLogits() const override { return true; }

    iFcLayer(){}
    iFcLayer(std::size_t inputDim_, std::size_t outputDim_, bool bias_, bool withGrad)
        :inputDim(inputDim_), outputDim(outputDim_), bias(bias_)
    {
        type = iLayer::LAYER_FC;
        w = Tensor::zeros(Shape({(int)outputDim, (int)inputDim}));
        b = Tensor::zeros(Shape({(int)outputDim, 1}));
        o = Tensor::zeros(Shape({(int)outputDim, 1}));
        e = Tensor::zeros(Shape({(int)outputDim, 1}));
        if (withGrad) {
            g = FcGrad(outputDim, inputDim);
            v = FcGrad(outputDim, inputDim);
            m = FcGrad(outputDim, inputDim);
        }
        Random::uniform(w, -1, 1);
        Random::uniform(b, -1, 1);
    }
    /*
       拷贝构造必须把**参数**也复制过来。
       原来它只复制 inputDim/outputDim, 于是 w/b/o/e/g/v/m 全部退化空张量 ——
       任何"按值返回 / 拷贝一个 Layer"的写法都会**静默丢掉所有权重**, 之后
       前向就是空张量上的越界读, 结果是垃圾值/NaN (实测: 稀疏 MoE 的专家用
       工厂按值返回时命中, 见 chinesechess/docs/rl_sync.md §1.2)。
       Net 的拷贝语义不受影响: Net 复制的是 shared_ptr 容器 (浅拷贝, 有意为之),
       真正的深拷贝仍然走 Net::copyTo()。
    */
    explicit iFcLayer(const iFcLayer &r)
        /* ⚠ v1 拷贝是深拷贝；新 Tensor 只共享 Storage ⇒ 每个成员 clone()，
           否则"按值返回一个 Layer"会和原层共用同一份权重缓冲。 */
        :iLayer(r), inputDim(r.inputDim), outputDim(r.outputDim), bias(r.bias),
         w(r.w.valid() ? r.w.clone() : Tensor()),
         b(r.b.valid() ? r.b.clone() : Tensor()),
         g(r.g), v(r.v), m(r.m){}
    virtual ~iFcLayer(){}
    virtual void initParams() override
    {
        Random::uniform(w, -1, 1);
        Random::uniform(b, -1, 1);
        return;
    }
    virtual Tensor& forward(const Tensor& x, bool inference=false) override
    {
        /* linalg::matmulAcc ACCUMULATES into o; o must be cleared first, otherwise a
           second forward without an intervening backward sums onto the stale
           output (forward() no longer relies on backward() to zero o). */
        o.fill(0.0f);   /* v1: .zero() */
        if (!forwardQ8Acc(o, x) && !forwardHalfAcc(o, x)) { linalg::gemvAcc(o, w, x); }
        if (bias) {
            simdops::add(o.data(), o.data(), b.data(), (std::size_t)o.numel());   /* v1: o += b */
        }
        return o;
    }

    /*
        R1: 稀疏输出前向 —— 只对 idx 里的输出下标做 Σ_k w[a][k]·x[k] + b[a]。

        这是 R1 的**全部收益来源**: 策略头 w 是 (8100, 64) 的 2.07 MB, 而全量 forward
        每个模拟都要把它整块读一遍 (访存带宽是 P7 实测的瓶颈); 这里只读 idx 那几行
        (中局 ~40 个合法着法 = 10 KB), 其余 8060 行**一个字节都不碰**。

        **不加激活函数**: 激活要按"整向量口径"来定, 由调用方负责 (见 iLayer 的说明)。

        关于数值: 全量路径走的是 SIMD 内核 `gemv_ikkj` (k 升序累加), 这里是标量
        k 升序累加, 只有加法结合顺序的舍入差别 (同样的乘积加到同一个元素上)。
        等价的逐元素断言见 test_ppomcts 的 R1 一节 (容差 1e-6)。

        返回 false = 这次调用走不了稀疏路径, 调用方**必须**回退全量 forward。
        目前的判据是"x 是单样本列向量 + idx 全部落在输出范围内" ——
        推理路径 (搜索展开/叶子估值) 全是这个形态。
    */
    virtual bool sparseLogits(const Tensor &x, const std::vector<int> &idx,
                              std::vector<float> &out) const override
    {
        if (x.shape().rank() != 2 || x.shape()[1] != 1) {
            return false;                       /* 只支持单样本列向量 */
        }
        if ((std::size_t)x.shape()[0] != inputDim || x.stride()[0] != 1) {
            return false;                       /* 输入维数对不上 / 非连续视图 */
        }
        if (w.shape().rank() != 2 || (std::size_t)w.shape()[1] != inputDim ||
            (std::size_t)w.shape()[0] != outputDim) {
            return false;
        }
        for (std::size_t t = 0; t < idx.size(); t++) {
            if (idx[t] < 0 || (std::size_t)idx[t] >= outputDim) {
                return false;                   /* 越界下标: 交给全量路径去定义行为 */
            }
        }

        out.resize(idx.size());
        if (idx.empty()) {
            return true;
        }

        const float *xd = x.data();
        const float *wd = w.data();
        const float *bd = b.data();
        const std::size_t wRowStride = (std::size_t)w.stride()[0];
        const std::size_t wColStride = (std::size_t)w.stride()[1];
        const std::size_t xRowStride = (std::size_t)x.stride()[0];   /* [2026-10 A10] 提到循环外 */
        const std::size_t kdim = inputDim;
        const bool denseRow = (wColStride == 1) && (xRowStride == 1);
        for (std::size_t t = 0; t < idx.size(); t++) {
            const std::size_t a = (std::size_t)idx[t];
            const float *wrow = wd + a * wRowStride;
            float s = (bias && a < b.numel()) ? bd[a] : 0.0f;
            if (denseRow) {
                for (std::size_t k = 0; k < kdim; k++) {
                    s += wrow[k] * xd[k];
                }
            } else {
                for (std::size_t k = 0; k < kdim; k++) {
                    s += wrow[k * wColStride] * xd[k * xRowStride];
                }
            }
            out[t] = s;
        }
        return true;
    }

    virtual void backward(const Tensor& x, Tensor &ei) override
    {
        linalg::matmulTnAcc(ei, w, e);
        /* gradient*/
        linalg::matmulNtAcc(g.w, e, x);
        if (bias) {
            simdops::add(g.b.data(), g.b.data(), e.data(), (std::size_t)g.b.numel());   /* v1: g.b += e */
        }
        e.fill(0.0f);   /* v1: .zero() */
        o.fill(0.0f);   /* v1: .zero() */
        return;
    }
    virtual void SGD(float lr) override
    {
        /* Optimize::SGD(w, dw, lr, gamma, clipGrad): the 4th argument is gamma
           (weight decay), not clipGrad. Passing `true` set gamma=1, which zeroed
           the weights (w = (1-1)*w - lr*dw) on every step. */
        Optimize::SGD(w, g.w, lr);
        if (bias) {
            Optimize::SGD(b, g.b, lr);
        }
        g.zero();
        return;
    }

    virtual void RMSProp(float lr, float rho, float decay, bool clipGrad) override
    {
        Optimize::RMSProp(w, v.w, g.w, lr, rho, decay, clipGrad);
        if (bias) {
            Optimize::RMSProp(b, v.b, g.b, lr, rho, decay, clipGrad);
        }
        g.zero();
        return;
    }

    /* 梯度范数² / 梯度缩放 (全局裁剪; 见 ilayer.h 的同名虚函数) */
    virtual double gradNorm2() const override
    {
        double s = gradNorm2Of(g.w);
        if (bias) { s += gradNorm2Of(g.b); }
        return s;
    }
    virtual void scaleGrad(float s) override
    {
        scaleTensorGrad(g.w, s);
        if (bias) { scaleTensorGrad(g.b, s); }
    }

    virtual void Adam(float lr, float alpha, float beta,
                      float alpha_, float beta_,
                      float decay, bool clipGrad) override
    {
        Optimize::Adam(w, v.w, m.w, g.w,
                       alpha_, beta_, lr,
                       alpha, beta, decay, clipGrad);
        if (bias) {
            Optimize::Adam(b, v.b, m.b, g.b,
                           alpha_, beta_, lr,
                           alpha, beta, decay, clipGrad);
        }
        g.zero();
        return;
    }
    virtual void clamp(float c0, float cn) override
    {
        Optimize::clamp(w, c0, cn);
        if (bias) {
            Optimize::clamp(b, c0, cn);
        }
        return;
    }
    virtual void copyTo(iLayer* layer) override
    {
        iFcLayer *pLayer = static_cast<iFcLayer*>(layer);
        linalg::copyTo(pLayer->w, w);   /* v1: pLayer->w = w（值拷贝，非别名） */
        if (bias) {
            linalg::copyTo(pLayer->b, b);
        }
        return;
    }
    virtual void softUpdateTo(iLayer* layer, float alpha) override
    {
        iFcLayer *pLayer = static_cast<iFcLayer*>(layer);
        lerp(pLayer->w, w, alpha);
        if (bias) {
            lerp(pLayer->b, b, alpha);
        }
        return;
    }

    /* ------------------------------------------------------------------
       [2026-12 R1.10] fp16 常驻权重（可选，默认关闭）

       为什么要有它: Part 13 的 profile 显示每模拟 ~85% 是**一次前向**，而那次前向
       纯带宽（49.4 MB ÷ 4.54 ms ≈ 10.8 GB/s）。只把权重存成 fp16、载入再转 float
       **不会更快**（内存里仍是 fp32）；要拿到收益必须让权重**以 fp16 常驻**、
       前向直接用 gemvHalf 读（vcvtph2ps）。

       开关: RL::setFp16Resident(true) 或环境变量 CHESS_FP16=1。
       **默认关 ⇒ 与改动前逐位相同**（存量 golden 指纹不动）。
       数值: 权重被舍入到 fp16；parity 见 chinesechess/docs/llm_asm_borrow_plan_2026_12.md Part 14
       （真实权重: max|dp|=5.4e-5、40/40 局面 argmax 与选点不变、200 局对打 50.2%±1.8%）。
       ------------------------------------------------------------------ */
    std::vector<std::uint16_t> wHalf;

    /* [2026-12 R1.13] INT8/Q8_0 常驻: Wq + 每 32 字节一个 float scale（Kpad = ceil(K/32)*32） */
    std::vector<unsigned char> wQ8;     /* 行内布局: [Kpad int8][nb float]，行跨距 64B 对齐 */
    std::size_t wQ8stride = 0;
    std::size_t wQ8k = 0;                  /* = Kpad */
    /* 每层的激活量化暂存（避免每次前向重新分配） */
    std::vector<float> xPad;
    std::vector<std::int8_t> xQ8;
    std::vector<float> xQ8s;

    /* 把 fp32 权重 w 量化成 Q8_0（行内布局: [Kpad int8][nb float scale]，行跨距 64B 对齐） */
    void buildQ8()
    {
        wQ8.clear(); wQ8k = 0; wQ8stride = 0;
        if (!RL::Random::q8Resident()) { return; }
        if (!simdops::q8KernelAvailable()) { return; }
        if (w.shape().rank() != 2) { return; }
        const std::size_t rows = (std::size_t)outputDim;
        const std::size_t k = (std::size_t)inputDim;
        const std::size_t kpad = (k + 31) / 32 * 32;
        if (rows == 0 || kpad < 32) { return; }
        const std::size_t stride = simdops::q8RowStride(kpad);
        if (stride == 0) { return; }
        wQ8k = kpad;
        wQ8stride = stride;
        wQ8.assign(rows * stride, 0);
        xPad.assign(kpad, 0.0f);
        xQ8.assign(kpad, 0);
        xQ8s.assign(kpad / 32, 0.0f);
        for (std::size_t r = 0; r < rows; r++) {
            std::fill(xPad.begin(), xPad.end(), 0.0f);
            std::memcpy(xPad.data(), w.data() + r * k, k * sizeof(float));
            if (!simdops::quantizeQ8(xPad.data(), kpad, xQ8.data(), xQ8s.data())) {
                wQ8.clear(); wQ8k = 0; wQ8stride = 0; return;
            }
            unsigned char *dst = wQ8.data() + r * stride;
            std::memcpy(dst, xQ8.data(), kpad);
            std::memcpy(dst + kpad, xQ8s.data(), (kpad / 32) * sizeof(float));
        }
        xPad.clear(); xQ8.clear(); xQ8s.clear();
        return;
    }

    /* o += W·x 的 Q8 版本；返回 false = 这次用不了（调用方回退） */
    bool forwardQ8Acc(Tensor &o, const Tensor &x)
    {
        if (wQ8.empty() || wQ8k == 0) { return false; }
        if (x.shape().rank() != 2 || x.shape()[1] != 1 || x.stride()[0] != 1) { return false; }
        if ((std::size_t)x.shape()[0] != (std::size_t)inputDim) { return false; }
        if (o.shape().rank() != 2 || o.shape()[1] != 1 || o.stride()[0] != 1) { return false; }
        xPad.assign(wQ8k, 0.0f);
        std::memcpy(xPad.data(), x.data(), (std::size_t)inputDim * sizeof(float));
        xQ8.assign(wQ8k, 0);
        xQ8s.assign(wQ8k / 32, 0.0f);
        if (!simdops::quantizeQ8(xPad.data(), wQ8k, xQ8.data(), xQ8s.data())) { return false; }
        return simdops::gemv_q8(o.data(), (std::size_t)outputDim, wQ8.data(),
                                wQ8k, xQ8.data(), xQ8s.data());
    }

    /* read() 之后按开关构建 fp16 副本；不支持的构建里直接不建（wHalf 保持空） */
    void buildHalf()
    {
        wHalf.clear();
        if (!RL::Random::fp16Resident()) { return; }
        if (w.shape().rank() != 2) { return; }
        const std::size_t n = w.numel();
        if (n == 0) { return; }
        wHalf.resize(n);
        if (!simdops::toHalf(w.data(), wHalf.data(), n)) { wHalf.clear(); }
        return;
    }

    /* o += W·x 的 fp16 版本；返回 false = 这次用不了（调用方回退 linalg::matmulAcc）。
       累加语义、输入形状要求与 gemv_ikkj 完全一致。 */
    bool forwardHalfAcc(Tensor &o, const Tensor &x) const
    {
        if (wHalf.empty()) { return false; }
        if (x.shape().rank() != 2 || x.shape()[1] != 1 || x.stride()[0] != 1) { return false; }
        if ((std::size_t)x.shape()[0] != (std::size_t)inputDim) { return false; }
        if (o.shape().rank() != 2 || o.shape()[1] != 1 || o.stride()[0] != 1) { return false; }
        return simdops::gemv_half(o.data(), (std::size_t)outputDim, wHalf.data(),
                                  (std::size_t)inputDim, x.data());
    }
    virtual void write(std::ostream &file) override
    {
        /* w */
        file<<codec::encodeTensorLine(w)<<std::endl;
        /* b */
        file<<codec::encodeTensorLine(b)<<std::endl;
        return;
    }

    virtual void read(std::istream &file) override
    {
        /* w */
        std::string ws;
        std::getline(file, ws);
        /* v1: `w = tensorFromString(ws);` —— 解码失败由 codec 的错误旗标记录
           (Net::load 汇总它会不变) */
        codec::decodeTensorLine(ws.c_str(), ws.size(), w);
        /* b */
        std::string bs;
        std::getline(file, bs);
        codec::decodeTensorLine(bs.c_str(), bs.size(), b);
        /* [2026-12 R1.10/R1.13] 常驻副本（开关默认关 ⇒ 这一步是空操作） */
        buildQ8();
        buildHalf();
        return;
    }
};

template<typename Fn>
class Layer : public iFcLayer
{
public:
    using Type = Layer<Fn>;
public:
    Layer(){}
    virtual ~Layer(){}
    static std::shared_ptr<Layer> _(std::size_t inputDim,
                                    std::size_t outputDim,
                                    bool bias,
                                    bool withGrad)
    {
        return std::make_shared<Layer>(inputDim, outputDim, bias, withGrad);
    }

    Layer(std::size_t inputDim, std::size_t outputDim, bool bias_, bool withGrad_)
        :iFcLayer(inputDim, outputDim, bias_, withGrad_){}

    Tensor& forward(const Tensor& x, bool inference=false) override
    {
        o.fill(0.0f);   /* v1: .zero() */
        if (!forwardQ8Acc(o, x) && !forwardHalfAcc(o, x)) { linalg::gemvAcc(o, w, x); }
        if (bias) {
            simdops::add(o.data(), o.data(), b.data(), (std::size_t)o.numel());   /* v1: o += b */
        }
        for (std::size_t i = 0; i < o.numel(); i++) {
            o[i] = Fn::f(o[i]);
        }
        return o;
    }

    void backward(const Tensor& x, Tensor &ei) override
    {
        for (std::size_t i = 0; i < e.numel(); i++) {
            e[i] = Fn::df(o[i]) * e[i];
        }
        linalg::matmulTnAcc(ei, w, e);

        linalg::matmulNtAcc(g.w, e, x);
        if (bias) {
            simdops::add(g.b.data(), g.b.data(), e.data(), (std::size_t)g.b.numel());   /* v1: g.b += e */
        }
        e.fill(0.0f);   /* v1: .zero() */
        o.fill(0.0f);   /* v1: .zero() */
        return;
    }

};

template<>
class Layer<Softmax> : public iFcLayer
{
public:
    Layer() {}
    ~Layer(){}
    explicit Layer(std::size_t inputDim, std::size_t outputDim, bool bias_, bool withGrad_)
        :iFcLayer(inputDim, outputDim, bias_, withGrad_)
    {

    }

    static std::shared_ptr<Layer> _(std::size_t inputDim,
                                    std::size_t outputDim,
                                    bool bias,
                                    bool withGrad)
    {
        return std::make_shared<Layer>(inputDim, outputDim, bias, withGrad);
    }
    Tensor& forward(const RL::Tensor &x, bool inference=false) override
    {
        o.fill(0.0f);   /* v1: .zero() */
        if (!forwardQ8Acc(o, x) && !forwardHalfAcc(o, x)) { linalg::gemvAcc(o, w, x); }
        if (bias) {
            simdops::add(o.data(), o.data(), b.data(), (std::size_t)o.numel());   /* v1: o += b */
        }
        return softmax(o);
    }

    /*
        R1: 策略头就是这一层。softmax 是"整向量"激活, 但它的输出在**子集上重新
        归一化**之后与"全量 softmax 后取子集"逐元素相等:
            exp(z_a - m) / Σ_all exp(z_j - m)  再除以 Σ_legal p
              = exp(z_a) / Σ_legal exp(z_j)     (公共因子 exp(-m) 约掉)
        所以 sparseLogits + 子集 softmax 的推理语义与全量前向完全一致 (这条是
        "R1 不需要重训、不动权重格式"的全部依据; 逐元素断言见 test_ppomcts)。
    */
    bool subsetSoftmax() const override { return true; }

    void backward(const Tensor& x, Tensor &ei) override
    {
        Tensor dy = Tensor::zeros(Shape({(int)outputDim, 1}));   /* v1 构造是零填充 */
        Softmax::jacobian_transpose_mul(o, e, dy);
        linalg::matmulTnAcc(ei, w, dy);
        /* gradient */
        linalg::matmulNtAcc(g.w, dy, x);
        if (bias) {
            simdops::add(g.b.data(), g.b.data(), dy.data(), (std::size_t)g.b.numel());  /* v1: g.b += dy */
        }
        e.fill(0.0f);   /* v1: .zero() */
        o.fill(0.0f);   /* v1: .zero() */
        return;
    }

};

template<>
class Layer<Gelu> : public iFcLayer
{
public:
    Tensor op;
public:
    Layer(){}
    ~Layer(){}
    explicit Layer(std::size_t inputDim, std::size_t outputDim, bool bias_, bool withGrad_)
        :iFcLayer(inputDim, outputDim, bias_, withGrad_),op(Tensor::zeros(Shape({(int)outputDim, 1}))){}

    static std::shared_ptr<Layer> _(std::size_t inputDim,
                                    std::size_t outputDim,
                                    bool bias,
                                    bool withGrad)
    {
        return std::make_shared<Layer>(inputDim, outputDim, bias, withGrad);
    }
    Tensor& forward(const RL::Tensor &x, bool inference=false) override
    {
        op.fill(0.0f);   /* v1: .zero() */
        if (!forwardQ8Acc(op, x) && !forwardHalfAcc(op, x)) { linalg::gemvAcc(op, w, x); }
        if (bias) {
            simdops::add(op.data(), op.data(), b.data(), (std::size_t)op.numel());   /* v1: op += b */
        }
        for (std::size_t i = 0; i < o.numel(); i++) {
            o[i] = Gelu::f(op[i]);
        }
        return o;
    }

    void backward(const RL::Tensor &x, Tensor &ei) override
    {
        for (std::size_t i = 0; i < e.numel(); i++) {
            e[i] = Gelu::df(op[i]) * e[i];
        }
        linalg::matmulTnAcc(ei, w, e);
        /* gradient */
        linalg::matmulNtAcc(g.w, e, x);
        if (bias) {
            simdops::add(g.b.data(), g.b.data(), e.data(), (std::size_t)g.b.numel());   /* v1: g.b += e */
        }
        e.fill(0.0f);   /* v1: .zero() */
        o.fill(0.0f);   /* v1: .zero() */
        return;
    }

};

template<>
class Layer<Swish> : public iFcLayer
{
public:
    Tensor op;
public:
    Layer(){}
    ~Layer(){}
    explicit Layer(std::size_t inputDim, std::size_t outputDim, bool bias_, bool withGrad_)
        :iFcLayer(inputDim, outputDim, bias_, withGrad_),op(Tensor::zeros(Shape({(int)outputDim, 1}))){}

    static std::shared_ptr<Layer> _(std::size_t inputDim,
                                    std::size_t outputDim,
                                    bool bias,
                                    bool withGrad)
    {
        return std::make_shared<Layer>(inputDim, outputDim, bias, withGrad);
    }
    Tensor& forward(const RL::Tensor &x, bool inference=false) override
    {
        op.fill(0.0f);   /* v1: .zero() */
        if (!forwardQ8Acc(op, x) && !forwardHalfAcc(op, x)) { linalg::gemvAcc(op, w, x); }
        if (bias) {
            simdops::add(op.data(), op.data(), b.data(), (std::size_t)op.numel());   /* v1: op += b */
        }
        for (std::size_t i = 0; i < o.numel(); i++) {
            o[i] = Swish::f(op[i]);
        }
        return o;
    }

    void backward(const Tensor& x, Tensor &ei) override
    {
        for (std::size_t i = 0; i < e.numel(); i++) {
            e[i] = Swish::df(op[i]) * e[i];
        }
        linalg::matmulTnAcc(ei, w, e);
        /* gradient */
        linalg::matmulNtAcc(g.w, e, x);
        if (bias) {
            simdops::add(g.b.data(), g.b.data(), e.data(), (std::size_t)g.b.numel());   /* v1: g.b += e */
        }
        e.fill(0.0f);   /* v1: .zero() */
        o.fill(0.0f);   /* v1: .zero() */
        return;
    }

};

template<>
class Layer<Mish> : public iFcLayer
{
public:
    Tensor op;
public:
    Layer(){}
    ~Layer(){}
    explicit Layer(std::size_t inputDim, std::size_t outputDim, bool bias_, bool withGrad_)
        :iFcLayer(inputDim, outputDim, bias_, withGrad_),op(Tensor::zeros(Shape({(int)outputDim, 1}))){}

    static std::shared_ptr<Layer> _(std::size_t inputDim,
                                    std::size_t outputDim,
                                    bool bias,
                                    bool withGrad)
    {
        return std::make_shared<Layer>(inputDim, outputDim, bias, withGrad);
    }
    Tensor& forward(const RL::Tensor &x, bool inference=false) override
    {
        op.fill(0.0f);   /* v1: .zero() */
        if (!forwardQ8Acc(op, x) && !forwardHalfAcc(op, x)) { linalg::gemvAcc(op, w, x); }
        if (bias) {
            simdops::add(op.data(), op.data(), b.data(), (std::size_t)op.numel());   /* v1: op += b */
        }
        for (std::size_t i = 0; i < o.numel(); i++) {
            o[i] = Mish::f(op[i]);
        }
        return o;
    }

    void backward(const Tensor& x, Tensor &ei) override
    {
        for (std::size_t i = 0; i < e.numel(); i++) {
            e[i] = Mish::df(op[i]) * e[i];
        }
        linalg::matmulTnAcc(ei, w, e);
        /* gradient */
        linalg::matmulNtAcc(g.w, e, x);
        if (bias) {
            simdops::add(g.b.data(), g.b.data(), e.data(), (std::size_t)g.b.numel());   /* v1: g.b += e */
        }
        e.fill(0.0f);   /* v1: .zero() */
        o.fill(0.0f);   /* v1: .zero() */
        return;
    }


};

template<typename Fn>
class Dropout : public Layer<Fn>
{
public:
    bool withGrad;
    float p;
    Tensor mask;
public:
    Dropout(){}
    ~Dropout(){}
    explicit Dropout(std::size_t inputDim, std::size_t outputDim, bool bias_,
                          bool withGrad_, float p_)
        :Layer<Fn>(inputDim, outputDim, bias_, withGrad_),
          withGrad(withGrad_), p(p_), mask(Tensor::zeros(Shape({(int)outputDim, 1}))){}

    static std::shared_ptr<Dropout> _(std::size_t inputDim,
                                      std::size_t outputDim,
                                      bool bias,
                                      bool withGrad, float p)
    {
        return std::make_shared<Dropout>(inputDim, outputDim, bias, withGrad, p);
    }
    Tensor& forward(const Tensor &x, bool inference=false) override
    {
        /*
           ⚠ 死代码守卫 (2026-10, 见 ilayer.h 的 `requireWired`): 这一层**从未被任何
           生产路径实例化** (`Dropout<` 全仓只出现在它自己的定义处)。而且它自己有两处
           语义问题, 谁要用先修:
             1. `mask[i] = bernoulli(p)/(1−p)`: `std::bernoulli_distribution(p)` 以概率 p
                为真 ⇒ 这里其实是"**保留概率 p**", 却按"丢弃概率 p"的 1/(1−p) 去缩放
                (倒置式 dropout 应当是"保留 1−p、乘 1/(1−p)") ⇒ p 越接近 1 越离谱;
             2. 开关用的是 `withGrad` 而不是 `inference` ⇒ 带梯度的网在**推理**时照样丢。
           序列专家里的 dropout 是另写的 (见 `seq_transformer.hpp` 的 `setDropout`),
           三条纪律都对齐了: 默认 0 (不消耗随机数) / 只认 `inference` / mask 存缓存供
           反向复用 (前后向同一张, 由冻 mask 的有限差分钉住)。
        */
        requireWired("Dropout");
        Layer<Fn>::forward(x);
        if (withGrad == true) {
            std::bernoulli_distribution bernoulli(p);
            for (std::size_t i = 0; i < Layer<Fn>::o.numel(); i++) {
                mask[i] = bernoulli(Random::engine) / (1 - p);
            }
            simdops::mul(Layer<Fn>::o.data(), Layer<Fn>::o.data(),
                         mask.data(), (std::size_t)Layer<Fn>::o.numel());   /* v1: Layer<Fn>::o *= mask */
        }
        return Layer<Fn>::o;
    }

    void backward(const Tensor &x, Tensor& ei) override
    {
        if (withGrad == true) {
            simdops::mul(Layer<Fn>::e.data(), Layer<Fn>::e.data(),
                         mask.data(), (std::size_t)Layer<Fn>::e.numel());   /* v1: Layer<Fn>::e *= mask */
        }
        Layer<Fn>::backward(ei);
        return;
    }
};

namespace LN {
struct Def{};
struct Pre{};
struct Post{};
};
template<typename Fn, typename Type=LN::Def>
class LayerNorm{};

template<typename Fn>
class LayerNorm<Fn, LN::Def> : public iFcLayer
{
public:
    float gamma;
    float u;
    Tensor op;
public:
    LayerNorm(){}
    ~LayerNorm(){}
    explicit LayerNorm(std::size_t inputDim, std::size_t outputDim, bool bias_, bool withGrad_)
        :iFcLayer(inputDim, outputDim, bias_, withGrad_), gamma(1)
    {
        op = Tensor::zeros(Shape({(int)outputDim, 1}));
    }

    static std::shared_ptr<LayerNorm> _(std::size_t inputDim,
                                        std::size_t outputDim,
                                        bool bias,
                                        bool withGrad)
    {
        return std::make_shared<LayerNorm>(inputDim, outputDim, bias, withGrad);
    }
    Tensor& forward(const RL::Tensor &x, bool inference=false) override
    {
        op.fill(0.0f);   /* v1: .zero() */
        if (!forwardQ8Acc(op, x) && !forwardHalfAcc(op, x)) { linalg::gemvAcc(op, w, x); }
        u = linalg::mean(op);
        float sigma = simdops::variance(op.data(), u, (std::size_t)op.numel());   /* v1: op.variance(u) */
        gamma = 1.0/std::sqrt(sigma + 1e-9);
        if (bias) {
            for (std::size_t i = 0; i < o.numel(); i++) {
                o[i] = Fn::f((op[i] - u)*gamma + b[i]);
            }
        } else {
            for (std::size_t i = 0; i < o.numel(); i++) {
                o[i] = Fn::f((op[i] - u)*gamma);
            }
        }
        return o;
    }

    void backward(const Tensor& x, Tensor &ei) override
    {
        /* Forward: o = Fn(gamma·(op - u) + b)
           backward: dy = gamma · (I - 1/n·1·1^T) · (Fn'(o) · e)
        */
        Tensor dy = Tensor::zeros(Shape({(int)outputDim, 1}));   /* v1 构造是零填充 */
        for (std::size_t i = 0; i < e.numel(); i++) {
            dy[i] = Fn::df(o[i]) * e[i];          // activation derivative => dz
        }
        float u = linalg::mean(dy);
        for (std::size_t i = 0; i < e.numel(); i++) {
            e[i] = gamma * (dy[i] - u);     // LN centering => dL/dop
        }
        linalg::matmulTnAcc(ei, w, dy);

        /* gradient() independently computes activation derivative */
        if (bias) {
            simdops::add(g.b.data(), g.b.data(), dy.data(), (std::size_t)g.b.numel());  /* v1: g.b += dy */                     // dL/db = Fn'(o)·e (NOT LN-centered)
        }
        /* Recompute LN-centered dy for weight gradient */
        linalg::matmulNtAcc(g.w, e, x);
        e.fill(0.0f);   /* v1: .zero() */
        op.fill(0.0f);   /* v1: .zero() */
        return;
    }

};

template<typename Fn>
class LayerNorm<Fn, LN::Pre> : public iFcLayer
{
public:
    float gamma;
    float u;
    Tensor x_;
    Tensor op;
public:
    LayerNorm(){}
    explicit LayerNorm(std::size_t inputDim, std::size_t outputDim, bool bias_, bool withGrad_)
        :iFcLayer(inputDim, outputDim, bias_, withGrad_), gamma(1)
    {
        x_ = Tensor::zeros(Shape({(int)inputDim, 1}));
        op = Tensor::zeros(Shape({(int)outputDim, 1}));
    }

    static std::shared_ptr<LayerNorm> _(std::size_t inputDim,
                                        std::size_t outputDim,
                                        bool bias,
                                        bool withGrad)
    {
        return std::make_shared<LayerNorm>(inputDim, outputDim, bias, withGrad);
    }
    Tensor& forward(const RL::Tensor &x, bool inference=false) override
    {
        u = linalg::mean(x);
        float sigma = simdops::variance(x.data(), u, (std::size_t)x.numel());   /* v1: x.variance(u) */
        gamma = 1.0/std::sqrt(sigma + 1e-9);
        for (std::size_t i = 0; i < x.numel(); i++) {
            x_[i] = (x[i] - u)*gamma;
        }
        op.fill(0.0f);   /* v1: .zero() */
        if (!forwardQ8Acc(op, x_) && !forwardHalfAcc(op, x_)) { linalg::gemvAcc(op, w, x_); }
        if (bias) {
            for (std::size_t i = 0; i < o.numel(); i++) {
                o[i] = Fn::f(op[i] + b[i]);
            }
        } else {
            for (std::size_t i = 0; i < o.numel(); i++) {
                o[i] = Fn::f(op[i]);
            }
        }
        return o;
    }

    void backward(const Tensor& x, Tensor &ei) override
    {
        /* Forward is: x -> zscore -> w·x_ + b -> Fn::f */
        Tensor dy = Tensor::zeros(Shape({(int)outputDim, 1}));   /* v1 构造是零填充 */
        for (std::size_t i = 0; i < e.numel(); i++) {
            dy[i] = Fn::df(o[i]) * e[i];           // dy = Fn'(o)·e
        }
        /* Propagate through w: dL/dx_ = w^T · dy
           ⚠ [2026-10-10 修] 这里原来是 `Tensor dL(outputDim, 1);` —— **错的两处**:
             * `linalg::matmulTnAcc(z, w, dy)` 的 z 必须是 **(inputDim, 1)** (z = wᵀ·dy, w 是
               (outputDim, inputDim)); 按 outputDim 分配 ⇒ 输入梯度**只写了前
               outputDim 个坐标**, 剩下的留在旧值/零上 (梯度被静默截断)。
             * 下面那句 `for (i < ei.numel())` 按 **inputDim** 读 `dL[i]` ⇒ 当
               inputDim > outputDim 时是**越界读** (读到的"dL"是缓冲区外的字节),
               再写进 ei —— 整个 DPG agent 的输入梯度都是这么算出来的。
             而且均值那一步本来就应该在**输入向量**上做 (x_ 是 z-score 之后的输入,
             长度 = inputDim), 按 outputDim 取均值连数学口径都是错的。
           这条被 `Tensor::MM` 的常驻形状契约检查抓到 (2026-10 的 P1 改动):
             实际形状 z[64,1] x1[64,90] x2[64,1] (DPG: stateDim=90 -> hiddenDim=64,
             见 dpg.cpp:43)。Release 下 `NDEBUG` 把断言关掉, 所以它**静默跑了很久**:
             证据 = `test_pretrain` 在加守卫后当场 abort。
           对 inputDim == outputDim 的既有用法 (ddpg.cpp:11/15) 这是一次**逐位不变**的改动。 */
        Tensor dL = Tensor::zeros(Shape({(int)inputDim, 1}));    /* v1 构造是零填充 */
        linalg::matmulTnAcc(dL, w, dy);
        /* Propagate through zscore: dL/dx = gamma · (I - 1/n·1·1^T) · dq */
        float u = linalg::mean(dL);
        for (std::size_t i = 0; i < ei.numel(); i++) {
            ei[i] = gamma * (dL[i] - u);
        }

        /* gradient() uses x_ (z-scored input) but recomputes dy independently */
        linalg::matmulNtAcc(g.w, dy, x_);
        if (bias) {
            simdops::add(g.b.data(), g.b.data(), dy.data(), (std::size_t)g.b.numel());  /* v1: g.b += dy */
        }
        e.fill(0.0f);   /* v1: .zero() */
        op.fill(0.0f);   /* v1: .zero() */
        return;
    }
};

template<typename Fn>
class LayerNorm<Fn, LN::Post> : public iFcLayer
{
public:
    float gamma;
    float u;
    Tensor o1;
    Tensor o2;
public:
    LayerNorm(){}
    ~LayerNorm(){}
    explicit LayerNorm(std::size_t inputDim, std::size_t outputDim, bool bias_, bool withGrad_)
        :iFcLayer(inputDim, outputDim, bias_, withGrad_), gamma(1)
    {
        o1 = Tensor::zeros(Shape({(int)outputDim, 1}));
        o2 = Tensor::zeros(Shape({(int)outputDim, 1}));
    }

    static std::shared_ptr<LayerNorm> _(std::size_t inputDim,
                                        std::size_t outputDim,
                                        bool bias,
                                        bool withGrad)
    {
        return std::make_shared<LayerNorm>(inputDim, outputDim, bias, withGrad);
    }
    Tensor& forward(const RL::Tensor &x, bool inference=false) override
    {
        o1.fill(0.0f);   /* v1: .zero() */
        if (!forwardQ8Acc(o1, x) && !forwardHalfAcc(o1, x)) { linalg::gemvAcc(o1, w, x); }
        if (bias) {
            for (std::size_t i = 0; i < o.numel(); i++) {
                o2[i] = Fn::f(o1[i] + b[i]);
            }
        } else {
            for (std::size_t i = 0; i < o.numel(); i++) {
                o2[i] = Fn::f(o1[i]);
            }
        }
        u = linalg::mean(o2);
        float sigma = simdops::variance(o2.data(), u, (std::size_t)o2.numel());   /* v1: o2.variance(u) */
        gamma = 1.0/std::sqrt(sigma + 1e-9);
        for (std::size_t i = 0; i < o.numel(); i++) {
            o[i] = (o2[i] - u)*gamma;
        }
        return o;
    }

    void backward(const Tensor& x, Tensor &ei) override
    {
        /* Forward: o1 = w·x + b → o2 = Fn(o1) → o = gamma·(o2 - u) */
        Tensor dy = Tensor::zeros(Shape({(int)outputDim, 1}));   /* v1 构造是零填充 */
        float u = linalg::mean(e);
        for (std::size_t i = 0; i < e.numel(); i++) {
            dy[i] = gamma * (e[i] - u) * Fn::df(o2[i]);           // activation derivative
        }
        linalg::matmulTnAcc(ei, w, dy);                  // linear backward

        linalg::matmulNtAcc(g.w, dy, x);
        if (bias) {
            for (std::size_t i = 0; i < e.numel(); i++) {
                g.b[i] += Fn::df(o2[i]) * dy[i];      // dL/db = Fn'(o2)·e (pre-LN)
            }
        }

        e.fill(0.0f);   /* v1: .zero() */
        o1.fill(0.0f);   /* v1: .zero() */
        return;
    }

};


template<typename Fn>
class RMSNorm : public iFcLayer
{
public:
    float gamma;
    Tensor op;
public:
    RMSNorm(){}
    ~RMSNorm(){}
    explicit RMSNorm(std::size_t inputDim, std::size_t outputDim, bool bias_, bool withGrad_)
        :iFcLayer(inputDim, outputDim, bias_, withGrad_), gamma(1)
    {
        op = Tensor::zeros(Shape({(int)outputDim, 1}));
    }

    static std::shared_ptr<RMSNorm> _(std::size_t inputDim,
                                      std::size_t outputDim,
                                      bool bias,
                                      bool withGrad)
    {
        return std::make_shared<RMSNorm>(inputDim, outputDim, bias, withGrad);
    }
    Tensor& forward(const RL::Tensor &x, bool inference=false) override
    {
        op.fill(0.0f);   /* v1: .zero() */
        if (!forwardQ8Acc(op, x) && !forwardHalfAcc(op, x)) { linalg::gemvAcc(op, w, x); }
        float sigma = simdops::variance(op.data(), 0.0f, (std::size_t)op.numel());   /* v1: op.variance(0) */
        gamma = 1.0/std::sqrt(sigma + 1e-9);
        if (bias) {
            for (std::size_t i = 0; i < o.numel(); i++) {
                o[i] = Fn::f(gamma*op[i] + b[i]);
            }
        } else {
            for (std::size_t i = 0; i < o.numel(); i++) {
                o[i] = Fn::f(gamma*op[i]);
            }
        }
        return o;
    }

    void backward(const RL::Tensor &x, Tensor &ei) override
    {
        /* Forward: o = Fn(gamma·op + b) */
        Tensor dy = Tensor::zeros(Shape({(int)outputDim, 1}));   /* v1 构造是零填充 */
        for (std::size_t i = 0; i < e.numel(); i++) {
            dy[i] = gamma * Fn::df(o[i]) * e[i];     // dy = gamma · Fn'(o) · e
        }
        linalg::matmulTnAcc(ei, w, dy);

        if (bias) {
            for (std::size_t i = 0; i < e.numel(); i++) {
                g.b[i] += Fn::df(o[i]) * e[i];      // dL/db = Fn'(o)·e (not gamma-scaled)
            }
        }
        /* Recompute gamma-scaled dy for weight gradient */
        linalg::matmulNtAcc(g.w, dy, x);
        e.fill(0.0f);   /* v1: .zero() */
        op.fill(0.0f);   /* v1: .zero() */
        return;
    }

};


template<typename Fn>
class TanhNorm : public iFcLayer
{
public:
    float r;
    Tensor o1;
    Tensor o2;
public:
    TanhNorm(){}
    explicit TanhNorm(std::size_t inputDim, std::size_t outputDim, bool bias_, bool withGrad_)
        :iFcLayer(inputDim, outputDim, bias_, withGrad_)
    {
        o1 = Tensor::zeros(Shape({(int)outputDim, 1}));
        o2 = Tensor::zeros(Shape({(int)outputDim, 1}));
        r = 1.0 - 1.0/float(outputDim);
    }

    static std::shared_ptr<TanhNorm> _(std::size_t inputDim,
                                       std::size_t outputDim,
                                       bool bias,
                                       bool withGrad)
    {
        return std::make_shared<TanhNorm>(inputDim, outputDim, bias, withGrad);
    }

    Tensor& forward(const RL::Tensor &x, bool inference=false) override
    {
        o1.fill(0.0f);   /* v1: .zero() */
        if (!forwardQ8Acc(o1, x) && !forwardHalfAcc(o1, x)) { linalg::gemvAcc(o1, w, x); }
        simdops::mul(o1.data(), o1.data(), r, (std::size_t)o1.numel());   /* v1: o1 *= r */
        /* v1: `o2 = RL::tanh(o1)` —— 就地版先把 o1 自身变成 tanh(o1)，再返回它的
           **深拷贝**。新 Tensor 的赋值只共享 Storage，所以这里把两步显式写开。 */
        RL::tanh(o1);
        o2 = o1.clone();
        if (bias) {
            for (std::size_t i = 0; i < o.numel(); i++) {
                o[i] = Fn::f(o2[i] + b[i]);
            }
        } else {
            for (std::size_t i = 0; i < o.numel(); i++) {
                o[i] = Fn::f(o2[i]);
            }
        }
        return o;
    }

    void backward(const Tensor &x, Tensor &ei) override
    {
        /*
            Forward chain:
                o1 = w · x
                o2 = tanh(o1 * r)
                o  = Fn::f(o2 + b)

            dy = dL/do1 = r · (1 - tanh²(o2)) · Fn'(o) · e

            Save original e (dL/do) for bias gradient computation.
        */
        Tensor dL = Tensor::zeros(Shape({(int)outputDim, 1}));   /* v1 构造是零填充 */
        Tensor dy = Tensor::zeros(Shape({(int)outputDim, 1}));   /* v1 构造是零填充 */
        for (std::size_t i = 0; i < e.numel(); i++) {
            float d1 = Fn::df(o[i]) * e[i];       // Fn'(o) · e
            float d2 = o2[i];
            dL[i] = r * (1 - d2 * d2) * d1;         // tanh'(o2) · r · d1 = dL/do1
            dy[i] = d1;
        }
        linalg::matmulTnAcc(ei, w, dL);

        /*
         * e[i] = dL/do1 = r * tanh'(o2[i]) * Fn'(o[i]) * dL/do
         * We use e for weight gradient: g.w += e · x^T = dL/do1 · x^T
         * For bias gradient, we need Fn'(o[i]) * dL/do from saved e0:
         *   g.b[i] += Fn::df(o[i]) * e0[i]
         * where e0 = dL/do (original gradient before backward modified it).
         */
        linalg::matmulNtAcc(g.w, dL, x);
        if (bias) {
            simdops::add(g.b.data(), g.b.data(), dy.data(), (std::size_t)g.b.numel());  /* v1: g.b += dy */
        }
        e.fill(0.0f);   /* v1: .zero() */
        o1.fill(0.0f);   /* v1: .zero() */
        return;
    }

};

}
#endif // LAYER_H
