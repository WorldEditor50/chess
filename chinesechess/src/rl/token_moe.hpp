#ifndef RL_TOKEN_MOE_HPP
#define RL_TOKEN_MOE_HPP

/*
 * token_moe.hpp — **token 级 MoE**（每个 token/格子各自选专家）的 FFN 替换件
 * ============================================================================
 *
 * 设计文档: rlcore/docs/token_moe_design.md（读之前先读那一份的 §2/§3/§5）。
 *
 * 一句话: 把序列 Transformer 每个 block 里共享的 `ffnUp(D->dff) + ffnDown(dff->D)`
 * 换成“按 token 路由的 E 个小 FFN”:
 *
 *   g_t  = softmax(Wg·h_t + bg)                 (E 维)
 *   S_t  = top-k(g_t + bias)                    (bias = 无辅助损失均衡, 只进选择)
 *   y_t  = Σ_{i∈S_t} g_t[i] · Expert_i(h_t)      (Expert_i: D -> dff -> D, GELU)
 *
 * 说明 (与文档的一处差异): 文档 §4.1 用 `template<int E,int K>`，这里用**运行时 E/K**。
 * 理由: 本类不依赖专家类型 (所有专家都是同一种小 FFN)，稀疏性只取决于“只算 top-k”
 * 这一件事; 运行时 E/K 让 `SeqTransformerExpert::enableTokenMoE(E,K,...)` 不需要为每种
 * 组合实例化一个模板, 也不必给 seq 类加模板参数 (那会把所有既有实例化点都改一遍)。
 * 计算量仍与 k 成正比、与 E 无关。
 *
 * 与 `SparseMoE` 的差别 (为什么不能直接复用):
 *   * `SparseMoE` 的契约是**单样本向量进出**、门控一次；这里输入是 (T×D) 的**矩阵**，
 *     每行 (token) 各自路由；
 *   * 专家是 token 内的小 FFN（不是整块向量的 MlpExpert / 整段序列的 SeqTransformer）；
 *   * 负载统计按 **token** 计（T×batch 条），无辅助损失偏置/辅助损失公式相同。
 *
 * 默认关闭: 只有 `SeqTransformerExpert::enableTokenMoE()` 被调用时才会构造本类;
 * 因此既有骨干的参数量/权重/读数**逐位不变**。
 */

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <istream>
#include <ostream>
#include <string>
#include <vector>

#include "activate.h"
#include "expert.hpp"   /* scaleFcInit */
#include "ilayer.h"
#include "moe_route_probe.hpp"   /* [2026-10 第五轮] 呼吸灯 (与棋盘级 MoE 同一份实现) */
#include "optimize.h"
#include "simd_ops.hpp"          /* [2026-10 第五轮 · 性能之三] 批量 GEMM 内核 */
#include "tensor.hpp"
#include "util.hpp"

namespace RL {

/* U(-1,1) 已由 Random::uniform 给出; 这里按 1/sqrt(fanIn) 缩 (与 expert.hpp 的
   scaleFcInit 同一口径, 只是作用对象是裸 Tensor 而不是 iFcLayer) */
inline void scaleTensorFanIn(Tensor &t, int fanIn)
{
    const float s = 1.0f / std::sqrt((float)(fanIn > 1 ? fanIn : 1));
    for (std::size_t k = 0; k < t.numel(); k++) { t[k] *= s; }
}

class TokenMoEFFN
{
public:
    int D;        /* token 宽度 (= tokDim) */
    int dff;      /* 专家 FFN 宽度 (= 3*D, 与共享 FFN 同口径) */
    int T;        /* token 数 (= SeqLen) */
    int E;        /* 专家数 */
    int K;        /* top-k (k<=E) */
    bool withGradFlag;
    bool biasEnabled = true;
    float biasRate = 0.01f;
    float auxCoef = 0.0f;   /* 辅助损失系数（0 = 只走 loss-free 偏置） */

    /* ---- 参数 (Tensor: 让 write/read/优化器复用既有实现) ---- */
    Tensor Wg;              /* (E, D) */
    Tensor bg;              /* (E, 1) */
    std::vector<Tensor> W1, b1, W2, b2;   /* 每专家: (dff,D) / (dff,1) / (D,dff) / (D,1) */

    /* ---- 梯度 / 优化器状态 (withGrad=false 时不分配) ---- */
    Tensor gWg, gbg;
    std::vector<Tensor> gW1, gb1, gW2, gb2;
    Tensor vWg, mWg, vbg, mbg;
    std::vector<Tensor> vW1, vb1, vW2, vb2, mW1, mb1, mW2, mb2;

    /* ---- 前向缓存 (向后需要) ---- */
    std::vector<float> gate;   /* (T, E) 门控概率 */
    std::vector<int>   sel;    /* (T, K) 选中的专家下标 */
    /*
       [2026-10 第五轮 · 性能之三] **gather 布局的缓存** —— 按专家分组之后，同一专家
       的那些 (token, 槽位) 在内存里是**连续的一段行**（行号 = order 里的下表 k），
       于是前向/反向的每一段都可以直接喂给 `simdops::mm_*`（批量 GEMM），而不是
       逐 token 做 axpy。
       为什么这比之前的 axpy 快：axpy 版对**每个** token 都要把该专家的 W1ᵀ (48 KB)
       整个读一遍（22 个 token ⇒ 读 22 遍）；GEMM 版对 (m×D)·(D×dff) 只读一遍权重，
       而且内层是连续的、可以吃满 AVX2。见 chinesechess/docs/token_moe_agent_2026_10.md §5.3。
       下标约定：`xxxG[k * 行宽 + ...]`，k ∈ [0, T*K)，与 orderT/orderS 同序；
       槽位布局的 `out` 仍然保留（测试/诊断按 (t,s) 读专家输出，见 §[1] 的不变量 B）。
    */
    std::vector<float> preG;   /* (T*K, dff) W1·h + b1 (gather 序) */
    std::vector<float> actG;   /* (T*K, dff) GELU(pre)     (gather 序) */
    std::vector<float> outG;   /* (T*K, D)   专家输出 (未乘 g, gather 序) */
    std::vector<float> out;    /* (T, K, D)  同上, 槽位序 (对外缓存) */
    std::vector<float> Xg;     /* (T*K, D)   gather 的 token 输入 (反向的 dW1 要用) */
    std::vector<float> dOutG;  /* (T*K, D)   g·dF (反向) */
    std::vector<float> dactG;  /* (T*K, dff) 反向中间量 */
    std::vector<float> dpreG;  /* (T*K, dff) 反向中间量 */
    std::vector<float> dHg;    /* (T*K, D)   每行的 dH, 再 scatter 回 token 行 */
    std::vector<int>   taken;  /* 选择时的临时标记 (E) */
    /*
       A/B 开关: `false` = 强制走**逐 token axpy** 那条老路 (与 2026-10 第五轮之前的
       数值逐位相同)。存在的理由不是怀旧 —— 批量 GEMM 的求和顺序与 axpy 不同, 所以
       "换内核没换语义"这件事必须能被**同一进程内**测量: `test_token_moe` 的 [9] 节
       用同一个对象、同一批输入跑两条路, 断言相对差 <= 1e-5 且梯度也一致。
    */
    bool batchKernel = true;
    /*
       [2026-10 第五轮 · 性能之三] **诊断计数**: 前向里每个"有 token 的专家"各记一次 ——
       `gemmFwdCount` = 走了批量 GEMM, `scalarFwdCount` = 退回了逐 token axpy。
       存在的理由: "小尺寸配置永远走兜底"这件事在读数上完全看不见 (结果一样对), 于是
       批量内核的真实覆盖面只能靠这两个数断言 (test_token_moe 的 [9] 节)。
    */
    long long gemmFwdCount = 0;
    long long scalarFwdCount = 0;
    /*
       [2026-10 第五轮 · 性能] "按专家分组"的 token 走法 (设计文档 §4.1 的那一条):
       把 (t, s) 这对"第 t 个 token 的第 s 个被选槽位"按专家归类 —— 前向/反向都以
       **专家为外层**, 于是同一个专家的权重只被读一遍 (而不是每个 token 一遍)。
       [性能之三] 之后这个分组多了一个身份: 它就是 **gather 的行序** (行号 k ∈ [0,T*K)
       与 orderT/orderS 同序), 所以 (T*K × dff)/(T*K × D) 的缓存全按这个序排布, 每个
       专家那一段是连续的 (m×dff), 可以直接喂 `simdops::mm_*`。
       第一轮改成"专家外层"时实测降了约 11% (546 ms/步那一档); 第三轮的批量 GEMM 才是
       把每模拟 1.9x 压到 1.15x 的那一步 (chinesechess/docs/token_moe_agent_2026_10.md §5.3)。
    */
    std::vector<int> orderT, orderS;    /* (T*K) 按专家分组的 (t, s) 列表 */
    std::vector<int> orderStart;        /* (E+1) 每个专家的区间 [start, next) */
    std::vector<int> orderCursor;       /* (E) 填充时的游标 (避免每次都分配) */
    /* 逐调用复用的小缓冲 (原来每次前向/反向都要 new 五个 vector: 每次 ~0.5 us,
       一千次/步 ⇒ 可测; 现在一次分配, 永不重分配) */
    std::vector<float> logitBuf;        /* (E) */
    std::vector<float> dlogitBuf;       /* (E) */
    std::vector<float> gateTmpBuf;      /* (T, E) 反向时逐 token 的门控偏导 dG */
    /*
       [2026-10 第五轮 · 性能之二/之三] **转置权重缓存**: `W1T (D×dff)` 与 `W2T (dff×D)`。
       它们现在是批量 GEMM 的 `x2` 操作数 (矩阵乘要求"行 = 输出维, 列 = 收缩维"):
         * `pre   = gather(X) · W1ᵀ`   ⇒ x2 必须是 (D×dff) = W1T;
         * `out   = act · W2ᵀ`         ⇒ x2 必须是 (dff×D) = W2T。
       反向**不需要**转置缓存: `dact = W2ᵀ·dOut` 吃原生 W2 (D×dff), `dH = W1ᵀ·dpre`
       吃原生 W1 (dff×D), 两条正好都是"行 = 输出维"。
       缓存只在"权重变了"之后重建一次 (优化器 / copyTo / read / clamp / softUpdateTo
       各自置脏)。⚠ **直接写 `W1`/`W2` 张量的人必须自己调 `invalidateCaches()`** ——
       这个坑被 FD 测试当场抓到过 (漏置脏时数值梯度整片为 0)。
    */
    std::vector<std::vector<float> > W1T, W2T;   /* 每专家一份 (D×dff) / (dff×D) */
    bool cacheDirty = true;

    /* ---- 批统计 / 均衡 ---- */
    std::vector<float>     bias;        /* (E) 无辅助损失偏置（非参数） */    std::vector<long long> usageBatch;  /* (E) 本批该专家被选中的 token 次数 */
    std::vector<long long> usageTotal;  /* (E) 生命周期累计 */
    /*
       [2026-10 第五轮 · 诊断] **每格 × 每专家**的累计选中计数，长度 T*E，下标 `t*E+i`。
       为什么需要它 (设计文档 §6.10 一直欠着的那张图): 只有"每专家总计数"时,
       "4 个专家各 25%"与"专家真的按格子分工"在读数上完全一样。有了这张表才能问:
         * 某几格是否**总是**走同一个专家 (分工), 还是每格都在随机漂 (噪声);
         * 分工是按棋盘位置 (边兵/中路/九宫) 出现的, 还是按"token 序号"出现的
           (后者说明学到的是位置偏置, 不是棋理)。
       它是**只读诊断**: 不进参数/梯度/权重, 也不影响任何数值。生命周期累计 (不清零),
       复位接口单列 (`resetCellUsage`), 与每批统计的复位互不干扰。
    */
    std::vector<long long> cellUsage;   /* (T, E) 每格每专家选中计数 */
    std::vector<double>    probSumBatch;/* (E) 本批门控概率和 */
    std::vector<float>     xSum;        /* (D) 本批 token 输入和 (辅助损失的平均场) */
    long long batchForwardCount = 0;    /* 本批前向的 token 数 */
    /*
       [2026-11 O3] **top-k 选不满的次数** (生命周期累计)。

       为什么要有这个读数: top-k 的内层比较是 `v > bestV`, 在"门控全 NaN"或"全 -inf"
       时一个都不成立, 于是 best 保持 -1。原实现随后直接 `taken[(size_t)best] = 1`
       (下标 SIZE_MAX, 越界写) 与 `sel[...] = best` (把 -1 当专家下标去索引
       W1T/W2T/b1/b2)。现在补了守卫 (留 0 号专家占位), 但"守卫生效"必须能被看见 ——
       否则这条路径会变成另一种静默: 门控已经坏了, 而训练照样跑。
       计数为 0 是正常状态; 一旦 > 0, 说明门控输入已经不有限 (NaN/inf), 应当立刻查上游。
    */
    long long topKShortCount = 0;
    /* 只读访问器 (测试/面板用; 与其它诊断口径一致: 只读、不改数值) */
    long long topKShort() const noexcept { return topKShortCount; }
    /*
       [2026-10 第五轮] **界面呼吸灯的无锁探针** (与棋盘级 `SparseMoE` 共用同一份
       `rl/moe_route_probe.hpp`)。为什么它必须在**这里**而不是在上层: 路由发生在每个 token
       的 FFN 里, 只有本类知道"这一帧哪些专家被选中、各分到多少门控质量"。
       发布口径 (与棋盘级 MoE 的一处**语义差别**, 界面据此区分):
         * `experts` = E;
         * 每次前向发布 **本帧实际被用到的那些专家** (share > 0), 按 share 降序,
           `w[k]` = 该专家分到的门控质量占比 (Σ_t g_t[i] / (T·K)) —— 棋盘级 MoE 的 `w`
           是那次 top-k 的门控概率, 这里是"整帧的负载份额", 两者量纲不同;
         * 因此当 E 个专家全都被用到时, 呼吸灯会**同时亮起多根柱子**, 这是正确表现
           (token 级路由本来就是每格各选, 不是每帧只挑一个)。
       探针**不进**参数量/权重/梯度, 所以默认路径的数值与字节都不受影响。
    */
    MoERouteProbe probe;

public:
    TokenMoEFFN(int D_, int dff_, int T_, int E_, int K_, bool withGrad)
        : D(D_), dff(dff_), T(T_), E(E_), K(K_), withGradFlag(withGrad)
    {
        if (D <= 0 || dff <= 0 || T <= 0 || E <= 0 || K <= 0 || K > E) {
            std::fprintf(stderr,
                         "[TokenMoEFFN] 非法配置 D=%d dff=%d T=%d E=%d K=%d "
                         "(要求 E>0, 1<=K<=E)\n", D, dff, T, E, K);
            std::fflush(stderr);
            std::abort();
        }
        Wg = Tensor((std::size_t)E, (std::size_t)D);
        bg = Tensor((std::size_t)E, 1);
        Random::uniform(Wg, -0.1f, 0.1f);
        bg.fill(0.0f);
        for (int i = 0; i < E; i++) {
            W1.push_back(Tensor((std::size_t)dff, (std::size_t)D));
            b1.push_back(Tensor((std::size_t)dff, 1));
            W2.push_back(Tensor((std::size_t)D, (std::size_t)dff));
            b2.push_back(Tensor((std::size_t)D, 1));
            /*
               初始化: 与 expert.hpp 的 scaleFcInit 同一口径 (U(-1,1)/sqrt(fan_in))。
               注意 b 也缩 (与 scaleFcInit 一致): 否则 bias 的初始量级会盖过权重。
               scaleFcInit 只接受 iFcLayer, 这里的参数是裸 Tensor, 所以就地缩一遍。
            */
            Random::uniform(W1[(std::size_t)i], -1.0f, 1.0f);
            Random::uniform(b1[(std::size_t)i], -1.0f, 1.0f);
            Random::uniform(W2[(std::size_t)i], -1.0f, 1.0f);
            Random::uniform(b2[(std::size_t)i], -1.0f, 1.0f);
            scaleTensorFanIn(W1[(std::size_t)i], D);
            scaleTensorFanIn(b1[(std::size_t)i], D);
            scaleTensorFanIn(W2[(std::size_t)i], dff);
            scaleTensorFanIn(b2[(std::size_t)i], dff);
        }
        if (withGrad) {
            gWg = Tensor((std::size_t)E, (std::size_t)D); gWg.fill(0.0f);
            gbg = Tensor((std::size_t)E, 1); gbg.fill(0.0f);
            vWg = Tensor((std::size_t)E, (std::size_t)D); vWg.fill(0.0f);
            mWg = Tensor((std::size_t)E, (std::size_t)D); mWg.fill(0.0f);
            vbg = Tensor((std::size_t)E, 1); vbg.fill(0.0f);
            mbg = Tensor((std::size_t)E, 1); mbg.fill(0.0f);
            for (int i = 0; i < E; i++) {
                gW1.push_back(Tensor((std::size_t)dff, (std::size_t)D));
                gb1.push_back(Tensor((std::size_t)dff, 1));
                gW2.push_back(Tensor((std::size_t)D, (std::size_t)dff));
                gb2.push_back(Tensor((std::size_t)D, 1));
                vW1.push_back(Tensor((std::size_t)dff, (std::size_t)D));
                vb1.push_back(Tensor((std::size_t)dff, 1));
                vW2.push_back(Tensor((std::size_t)D, (std::size_t)dff));
                vb2.push_back(Tensor((std::size_t)D, 1));
                mW1.push_back(Tensor((std::size_t)dff, (std::size_t)D));
                mb1.push_back(Tensor((std::size_t)dff, 1));
                mW2.push_back(Tensor((std::size_t)D, (std::size_t)dff));
                mb2.push_back(Tensor((std::size_t)D, 1));
                /*
                   ⚠ v1 的 `Tensor(rows, cols)` 零填充；rlcore 的不填充（迁移陷阱 A，台账 G13）。
                   每个专家的梯度 + 两份动量状态都是**累加**目标（反向 `+=`、RMSProp/Adam
                   就地更新）⇒ 初值必须是 0。上面门控那 6 个张量已经置零了，这 12 个漏了。
                */
                gW1.back().fill(0.0f);  gb1.back().fill(0.0f);
                gW2.back().fill(0.0f);  gb2.back().fill(0.0f);
                vW1.back().fill(0.0f);  vb1.back().fill(0.0f);
                vW2.back().fill(0.0f);  vb2.back().fill(0.0f);
                mW1.back().fill(0.0f);  mb1.back().fill(0.0f);
                mW2.back().fill(0.0f);  mb2.back().fill(0.0f);
            }
        }
        gate.assign((std::size_t)T * E, 0.0f);
        sel.assign((std::size_t)T * K, 0);
        preG.assign((std::size_t)T * K * dff, 0.0f);
        actG.assign((std::size_t)T * K * dff, 0.0f);
        outG.assign((std::size_t)T * K * D, 0.0f);
        out.assign((std::size_t)T * K * D, 0.0f);
        Xg.assign((std::size_t)T * K * D, 0.0f);
        dOutG.assign((std::size_t)T * K * D, 0.0f);
        dactG.assign((std::size_t)T * K * dff, 0.0f);
        dpreG.assign((std::size_t)T * K * dff, 0.0f);
        dHg.assign((std::size_t)T * K * D, 0.0f);
        taken.assign((std::size_t)E, 0);
        bias.assign((std::size_t)E, 0.0f);
        usageBatch.assign((std::size_t)E, 0);
        usageTotal.assign((std::size_t)E, 0);
        cellUsage.assign((std::size_t)T * E, 0);
        probSumBatch.assign((std::size_t)E, 0.0);
        xSum.assign((std::size_t)D, 0.0f);
        /* [性能] 按专家分组的索引与逐调用复用缓冲 (只分配一次) */
        orderT.assign((std::size_t)T * K, 0);
        orderS.assign((std::size_t)T * K, 0);
        orderStart.assign((std::size_t)E + 1, 0);
        orderCursor.assign((std::size_t)E, 0);
        logitBuf.assign((std::size_t)E, 0.0f);
        dlogitBuf.assign((std::size_t)E, 0.0f);
        gateTmpBuf.assign((std::size_t)T * E, 0.0f);
        /* [性能] 转置权重缓存 (首次前向时填充; 之后只在权重变了才重建) */
        W1T.assign((std::size_t)E, std::vector<float>((std::size_t)D * dff, 0.0f));
        W2T.assign((std::size_t)E, std::vector<float>((std::size_t)dff * D, 0.0f));
        cacheDirty = true;
        probe.setExperts(E);   /* 呼吸灯: 让读侧知道有几个专家 */
    }

    /*
       把原生布局的 W1 (dff×D) / W2 (D×dff) 转成批量 GEMM 需要的 (D×dff) / (dff×D)
       (矩阵乘的 x2 必须"行 = 输出维", 见上面 W1T/W2T 的说明)。
       ⚠ **直接改 `W1`/`W2` 张量的人必须调 `invalidateCaches()`**: 优化器 / `copyTo` /
       `read` / `clamp` / `softUpdateTo` 都已各自置脏, 但那几条是"本类自己的写路径" ——
       外部直接写张量 (测试里的有限差分、将来的加载器) 不会被自动感知。
       这个坑是真实踩过的: 缓存漏置脏时 forward 会用旧权重, FD 的数值梯度整片为 0。
    */
    void invalidateCaches() { cacheDirty = true; }
    void syncCaches()
    {
        if (!cacheDirty) { return; }
        for (int i = 0; i < E; i++) {
            const float *w1 = W1[(std::size_t)i].data();
            float *t1 = W1T[(std::size_t)i].data();
            for (int j = 0; j < dff; j++) {
                const float *row = w1 + (std::size_t)j * D;
                for (int d = 0; d < D; d++) { t1[(std::size_t)d * dff + (std::size_t)j] = row[d]; }
            }
            const float *w2 = W2[(std::size_t)i].data();
            float *t2 = W2T[(std::size_t)i].data();
            for (int c = 0; c < D; c++) {
                const float *row = w2 + (std::size_t)c * dff;
                for (int j = 0; j < dff; j++) { t2[(std::size_t)j * D + (std::size_t)c] = row[j]; }
            }
        }
        cacheDirty = false;
    }

    bool withGrad() const { return withGradFlag; }
    int expertCount() const { return E; }
    int topK() const { return (K < E) ? K : E; }

    long long paramCount() const
    {
        long long total = (long long)Wg.numel() + (long long)bg.numel();
        for (int i = 0; i < E; i++) {
            total += (long long)W1[(std::size_t)i].numel()
                   + (long long)b1[(std::size_t)i].numel()
                   + (long long)W2[(std::size_t)i].numel()
                   + (long long)b2[(std::size_t)i].numel();
        }
        return total;
    }

    void setAuxCoef(float c) { auxCoef = (c > 0.0f) ? c : 0.0f; }
    void setLossFreeBias(bool on, float rate)
    {
        biasEnabled = on;
        biasRate = (rate > 0.0f) ? rate : 0.0f;
    }

    /*
       [2026-11] 把**非参数**的 loss-free 偏置与批统计复位成初值
       (见 `iLayer::tokenMoeResetBias` 的说明: 它是控制回路状态, 不进权重文件,
        也不被 copyTo 复制 ⇒ 载入同一份权重并不保证同一个行为)。
    */
    void resetLossFreeBias()
    {
        bias.assign((std::size_t)E, 0.0f);
        usageBatch.assign((std::size_t)E, 0LL);
    }

    /* ============================================================
     *  前向: h (T×D) -> F (T×D)
     * ============================================================ */
    void forward(const std::vector<float>& h, std::vector<float>& F, bool inference = false)
    {
        (void)inference;   /* dropout 在调用方 (seq 的 maskF) 上做 */
        std::vector<float> &logit = logitBuf;
        const float *hd = h.data();
        float *Fd = F.data();

        /* ---- 第一趟: 每个 token 自己的门控 + top-k (与专家无关, 只碰 (T,E) 的小表) ---- */
        for (int t = 0; t < T; t++) {
            const float *ht = hd + (std::size_t)t * D;
            for (int i = 0; i < E; i++) {
                const float *wrow = Wg.data() + (std::size_t)i * D;
                float s = bg[(std::size_t)i];
                for (int d = 0; d < D; d++) { s += wrow[d] * ht[d]; }
                logit[(std::size_t)i] = s;
            }
            float m = logit[0];
            for (int i = 1; i < E; i++) { if (logit[(std::size_t)i] > m) { m = logit[(std::size_t)i]; } }
            float sum = 0.0f;
            for (int i = 0; i < E; i++) {
                const float v = std::exp(logit[(std::size_t)i] - m);
                gate[(std::size_t)t * E + (std::size_t)i] = v;
                sum += v;
            }
            const float inv = 1.0f / sum;
            for (int i = 0; i < E; i++) { gate[(std::size_t)t * E + (std::size_t)i] *= inv; }

            /* top-k: 比较项 = gate + bias (bias 只在选择里, 输出加权仍用 gate) */
            for (int i = 0; i < E; i++) { taken[(std::size_t)i] = 0; }
            for (int s = 0; s < K; s++) {
                int best = -1;
                float bestV = -1e30f;
                for (int i = 0; i < E; i++) {
                    if (taken[(std::size_t)i]) { continue; }
                    const float v = gate[(std::size_t)t * E + (std::size_t)i]
                                    + (biasEnabled ? bias[(std::size_t)i] : 0.0f);
                    if (v > bestV) { bestV = v; best = i; }
                }
                /*
                   [2026-11 O3] `best < 0` 的守卫 —— 与 sparse_moe.hpp 同一条口径。
                   `v > bestV` 在两种输入下会一个都不成立: ① 全 NaN (exp 溢出 / 上游
                   梯度爆掉), ② 全 -inf (bias 被压到 -inf)。此时 best 保持 -1, 而下面
                   两行会 `taken[(size_t)(-1)] = 1` (越界写, 下标是 SIZE_MAX) 和
                   `sel[...] = -1` (之后被当成专家下标去索引 W1T/W2T/b1/b2 —— 又是一次
                   越界)。原来的静默表现是"训练跑着跑着结果变成垃圾", 没有任何读数。
                   现在: **不选** (留 0 号专家占位, 与本类的"未启用专家"约定一致),
                   并通过 `topKShortCount` 计数暴露出来 —— 让"门控坏了"有读数, 而不是
                   在数组越界里随机崩。
                */
                if (best < 0) {
                    best = 0;
                    topKShortCount++;
                }
                taken[(std::size_t)best] = 1;
                sel[(std::size_t)t * K + (std::size_t)s] = best;
            }
            for (int c = 0; c < D; c++) { Fd[(std::size_t)t * D + (std::size_t)c] = 0.0f; }
            for (int i = 0; i < E; i++) {
                probSumBatch[(std::size_t)i] += (double)gate[(std::size_t)t * E + (std::size_t)i];
            }
            for (int d = 0; d < D; d++) { xSum[(std::size_t)d] += ht[d]; }
        }
        batchForwardCount += T;

        /* ---- 按专家分组 ---- */
        buildOrder();

        /*
           ---- 第二趟: 专家外层, **每个专家一次批量 GEMM** ----
           2026-10 第五轮之前的写法是"专家外层 / token 内层"的 axpy: 对每个 token 都
           把该专家的 W1ᵀ (D×dff = 48 KB) 完整读一遍。现在先把该专家的 m 个 token
           **gather** 成连续的一段 (m×D), 再一次性算 (m×D)·(D×dff) —— 权重只读一遍,
           而且内层是连续 192 个 float 的批量乘加, 直接吃 SIMD。
           规模不够 (m < 一个向量宽, 或内核以其它理由拒接) 时**逐 token 退回 axpy 兜底**,
           兜底路径的算术顺序与改动前逐位相同 (小尺寸测试因此一位都不变)。
        */
        syncCaches();
        const std::size_t st = simdops::step<float>();
        const bool batchAllowed = batchKernel && simdops::hasKernel<float>();
        for (int i = 0; i < E; i++) {
            const int lo = orderStart[(std::size_t)i];
            const int hi = orderStart[(std::size_t)i + 1];
            if (hi <= lo) { continue; }
            const int m = hi - lo;
            const std::size_t zlo = (std::size_t)lo;
            float *preBase = preG.data() + zlo * dff;
            float *actBase = actG.data() + zlo * dff;
            float *outBase = outG.data() + zlo * D;
            float *Xbase = Xg.data() + zlo * D;
            const float *W1Ti = W1T[(std::size_t)i].data();   /* (D×dff) */
            const float *W2Ti = W2T[(std::size_t)i].data();   /* (dff×D) */
            const float *b1i = b1[(std::size_t)i].data();
            const float *b2i = b2[(std::size_t)i].data();
            usageBatch[(std::size_t)i] += m;
            usageTotal[(std::size_t)i] += m;

            /* 1) gather 该专家的 m 个 token 输入 (反向的 dW1 也要用它) */
            for (int k = lo; k < hi; k++) {
                const int t = orderT[(std::size_t)k];
                std::memcpy(Xbase + (std::size_t)(k - lo) * D, hd + (std::size_t)t * D,
                            (std::size_t)D * sizeof(float));
            }

            /* 2) pre = gather(X)·W1ᵀ + b1 */
            const bool gemmable = batchAllowed && m >= (int)st;
            if (gemmable) {
                for (int r = 0; r < m; r++) {
                    float *row = preBase + (std::size_t)r * dff;
                    for (int j = 0; j < dff; j++) { row[j] = b1i[j]; }
                }
            }
            const bool okPre = gemmable
                && simdops::mm_ikkj(preBase, (std::size_t)m, (std::size_t)dff,
                                    Xbase, (std::size_t)m, (std::size_t)D,
                                    W1Ti, (std::size_t)D, (std::size_t)dff);
            if (!okPre) {
                for (int k = lo; k < hi; k++) {
                    const int t = orderT[(std::size_t)k];
                    const float *ht = hd + (std::size_t)t * D;
                    float *preS = preG.data() + (std::size_t)k * dff;
                    for (int j = 0; j < dff; j++) { preS[j] = b1i[j]; }
                    for (int d = 0; d < D; d++) {
                        const float xv = ht[d];
                        const float *wd = W1Ti + (std::size_t)d * dff;
                        for (int j = 0; j < dff; j++) { preS[j] += xv * wd[j]; }
                    }
                }
            }

            /* 3) GELU */
            for (std::size_t n = 0; n < (std::size_t)m * dff; n++) {
                actBase[n] = Gelu::f(preBase[n]);
            }

            /* 4) out = GELU(pre)·W2ᵀ + b2 */
            if (gemmable) {
                for (int r = 0; r < m; r++) {
                    float *row = outBase + (std::size_t)r * D;
                    for (int c = 0; c < D; c++) { row[c] = b2i[c]; }
                }
            }
            const bool okOut = gemmable
                && simdops::mm_ikkj(outBase, (std::size_t)m, (std::size_t)D,
                                    actBase, (std::size_t)m, (std::size_t)dff,
                                    W2Ti, (std::size_t)dff, (std::size_t)D);
            if (!okOut) {
                for (int k = lo; k < hi; k++) {
                    float *outS = outG.data() + (std::size_t)k * D;
                    const float *actS = actG.data() + (std::size_t)k * dff;
                    for (int c = 0; c < D; c++) { outS[c] = b2i[c]; }
                    for (int j = 0; j < dff; j++) {
                        const float av = actS[j];
                        const float *wj = W2Ti + (std::size_t)j * D;
                        for (int c = 0; c < D; c++) { outS[c] += av * wj[c]; }
                    }
                }
            }
            if (okPre && okOut) { gemmFwdCount++; } else { scalarFwdCount++; }

            /* 5) 门控加权累加进 F; 同时把专家输出镜像到槽位序的 out (对外缓存) */
            for (int k = lo; k < hi; k++) {
                const int t = orderT[(std::size_t)k];
                const int s = orderS[(std::size_t)k];
                const float gi = gate[(std::size_t)t * E + (std::size_t)i];
                const float *oz = outG.data() + (std::size_t)k * D;
                float *y = Fd + (std::size_t)t * D;
                float *mirror = out.data() + ((std::size_t)t * K + (std::size_t)s) * D;
                for (int c = 0; c < D; c++) {
                    y[c] += gi * oz[c];
                    mirror[c] = oz[c];
                }
                cellUsage[(std::size_t)t * E + (std::size_t)i]++;
            }
        }

        /* ---- 界面呼吸灯: 发布本帧的**负载份额** (见 probe 成员的注释) ---- */
        publishProbe();
    }

    /*
       把本帧每个专家分到的门控质量占比发布给探针 (只被 forward 调用一次)。
       ⚠ 口径: `w[k]` 是**整帧份额** (Σ_t g_t[i] / (T·K)), 不是棋盘级 MoE 那种"一次
       top-k 的门控概率"。E 个专家通常全都被用到 ⇒ 呼吸灯会同时亮多根柱子, 这是
       token 级路由的正确表现 (每格各选, 不是每帧只挑一个)。
    */
    void publishProbe()
    {
        const float inv = (T * K > 0) ? (1.0f / (float)(T * K)) : 0.0f;
        int idx[MoERouteProbe::kMaxPicked];
        float w[MoERouteProbe::kMaxPicked];
        int n = 0;
        for (int i = 0; i < E && n < MoERouteProbe::kMaxPicked; i++) {
            double share = 0.0;
            for (int t = 0; t < T; t++) {
                share += (double)gate[(std::size_t)t * E + (std::size_t)i];
            }
            const float s = (float)(share * (double)inv);
            if (!(s > 0.0f)) { continue; }          /* 本帧没被用到的专家不进快照 */
            idx[n] = i;
            w[n] = s;
            n++;
        }
        /* 按份额降序 (插入排序: n <= 32, 且这里不是热路径) */
        for (int a = 1; a < n; a++) {
            const int ki = idx[a];
            const float kw = w[a];
            int b = a - 1;
            while (b >= 0 && w[b] < kw) {
                idx[b + 1] = idx[b];
                w[b + 1] = w[b];
                b--;
            }
            idx[b + 1] = ki;
            w[b + 1] = kw;
        }
        probe.publish(idx, w, n, K >= E);
    }

    /* 把 (t,s) 对按专家分桶 (前缀和 + 填充)。只依赖 sel, 所以前向/反向都调它。 */
    void buildOrder()
    {
        for (int i = 0; i <= E; i++) { orderStart[(std::size_t)i] = 0; }
        for (int k = 0; k < T * K; k++) { orderStart[(std::size_t)sel[(std::size_t)k] + 1]++; }
        for (int i = 0; i < E; i++) { orderStart[(std::size_t)i + 1] += orderStart[(std::size_t)i]; }
        /* 填充时用 orderCursor 当游标 (成员, 不分配) */
        for (int i = 0; i < E; i++) { orderCursor[(std::size_t)i] = orderStart[(std::size_t)i]; }
        for (int t = 0; t < T; t++) {
            for (int s = 0; s < K; s++) {
                const int i = sel[(std::size_t)t * K + (std::size_t)s];
                const int idx = orderCursor[(std::size_t)i]++;
                orderT[(std::size_t)idx] = t;
                orderS[(std::size_t)idx] = s;
            }
        }
    }

    /* ============================================================
     *  反向: 对 h 的梯度累加进 dH (T×D; 由调用方清零)
     * ============================================================ */
    void backward(const std::vector<float>& h, const std::vector<float>& dF,
                  std::vector<float>& dH)
    {
        if (!withGradFlag) {
            return;
        }
        std::vector<float> &dlogit = dlogitBuf;
        const float *hd = h.data();
        const float *dFd = dF.data();
        float *dHd = dH.data();

        /*
           ⚠ 顺序: 先把 dG (门控对输出的偏导) 与专家梯度都算完, 再回头算门控 logits
           的梯度 —— 因为 dG_t 要跨该 token 的所有被选槽位累加。这里仍然按**专家外层**
           走 (与 forward 同一份 order), 但 dG 是逐 token 的, 所以按 token 索引写到
           dGateBuf (T×E) 里, 最后一趟再统一做 softmax 的 jacobian。
        */
        std::vector<float> &dGateT = gateTmpBuf;      /* (T, E) */
        for (std::size_t k = 0; k < dGateT.size(); k++) { dGateT[k] = 0.0f; }

        buildOrder();
        const std::size_t st = simdops::step<float>();
        const bool batchAllowed = batchKernel && simdops::hasKernel<float>();
        for (int i = 0; i < E; i++) {
            const int lo = orderStart[(std::size_t)i];
            const int hi = orderStart[(std::size_t)i + 1];
            if (hi <= lo) { continue; }
            const int m = hi - lo;
            const std::size_t zlo = (std::size_t)lo;
            float *gW1i = gW1[(std::size_t)i].data();
            float *gb1i = gb1[(std::size_t)i].data();
            float *gW2i = gW2[(std::size_t)i].data();
            float *gb2i = gb2[(std::size_t)i].data();
            const float *W1i = W1[(std::size_t)i].data();     /* (dff×D) */
            const float *W2i = W2[(std::size_t)i].data();     /* (D×dff) */
            float *dOutBase = dOutG.data() + zlo * D;
            const float *actBase = actG.data() + zlo * dff;
            const float *preBase = preG.data() + zlo * dff;
            const float *outBase = outG.data() + zlo * D;
            const float *Xbase = Xg.data() + zlo * D;
            float *dactBase = dactG.data() + zlo * dff;
            float *dpreBase = dpreG.data() + zlo * dff;
            float *dHbase = dHg.data() + zlo * D;
            const bool gemmable = batchAllowed && m >= (int)st;

            /*
               1) dOut = g·dF, 同时把门控对输出的偏导 dF·out 累加进 dGateT[t][i]。
                  dOut 是 (m×D) 的**连续一段**, 后面三条 GEMM 都直接吃它。
            */
            for (int k = lo; k < hi; k++) {
                const int t = orderT[(std::size_t)k];
                const float *dFt = dFd + (std::size_t)t * D;
                const float *outS = outBase + (std::size_t)(k - lo) * D;
                float *dOutS = dOutBase + (std::size_t)(k - lo) * D;
                const float gi = gate[(std::size_t)t * E + (std::size_t)i];
                float *dGt = dGateT.data() + (std::size_t)t * E;
                for (int c = 0; c < D; c++) { dOutS[c] = gi * dFt[c]; }
                dGt[i] += (float)simdops::dot(dFt, outS, (std::size_t)D);
            }

            /* 2) dW2 += dOutᵀ·act ; db2 += Σ dOut (列和) */
            for (int r = 0; r < m; r++) {
                const float *dOutS = dOutBase + (std::size_t)r * D;
                for (int c = 0; c < D; c++) { gb2i[c] += dOutS[c]; }
            }
            const bool okGW2 = gemmable
                && simdops::mm_kikj(gW2i, (std::size_t)D, (std::size_t)dff,
                                    dOutBase, (std::size_t)m, (std::size_t)D,
                                    actBase, (std::size_t)m, (std::size_t)dff);
            if (!okGW2) {
                for (int r = 0; r < m; r++) {
                    const float *dOutS = dOutBase + (std::size_t)r * D;
                    const float *actS = actBase + (std::size_t)r * dff;
                    for (int c = 0; c < D; c++) {
                        const float d = dOutS[c];
                        float *grow = gW2i + (std::size_t)c * dff;
                        for (int j = 0; j < dff; j++) { grow[j] += d * actS[j]; }
                    }
                }
            }

            /* 3) dact = W2ᵀ·dOut, 然后 dpre = dact ⊙ GELU'(pre) */
            for (std::size_t n = 0; n < (std::size_t)m * dff; n++) { dactBase[n] = 0.0f; }
            const bool okDAct = gemmable
                && simdops::mm_ikkj(dactBase, (std::size_t)m, (std::size_t)dff,
                                    dOutBase, (std::size_t)m, (std::size_t)D,
                                    W2i, (std::size_t)D, (std::size_t)dff);
            if (!okDAct) {
                for (int r = 0; r < m; r++) {
                    const float *dOutS = dOutBase + (std::size_t)r * D;
                    float *dactS = dactBase + (std::size_t)r * dff;
                    for (int c = 0; c < D; c++) {
                        const float d = dOutS[c];
                        if (d == 0.0f) { continue; }
                        const float *row = W2i + (std::size_t)c * dff;
                        for (int j = 0; j < dff; j++) { dactS[j] += d * row[j]; }
                    }
                }
            }
            for (std::size_t n = 0; n < (std::size_t)m * dff; n++) {
                dpreBase[n] = dactBase[n] * Gelu::df(preBase[n]);
            }

            /* 4) dW1 += dpreᵀ·X ; db1 += Σ dpre */
            for (int r = 0; r < m; r++) {
                const float *dpreS = dpreBase + (std::size_t)r * dff;
                for (int j = 0; j < dff; j++) { gb1i[j] += dpreS[j]; }
            }
            const bool okGW1 = gemmable
                && simdops::mm_kikj(gW1i, (std::size_t)dff, (std::size_t)D,
                                    dpreBase, (std::size_t)m, (std::size_t)dff,
                                    Xbase, (std::size_t)m, (std::size_t)D);
            if (!okGW1) {
                for (int r = 0; r < m; r++) {
                    const float *dpreS = dpreBase + (std::size_t)r * dff;
                    const float *xr = Xbase + (std::size_t)r * D;
                    for (int j = 0; j < dff; j++) {
                        const float d = dpreS[j];
                        if (d == 0.0f) { continue; }
                        float *grow = gW1i + (std::size_t)j * D;
                        for (int dd = 0; dd < D; dd++) { grow[dd] += d * xr[dd]; }
                    }
                }
            }

            /* 5) dH += W1ᵀ·dpre (先在 gather 段里算, 再 scatter 回 token 行) */
            for (std::size_t n = 0; n < (std::size_t)m * D; n++) { dHbase[n] = 0.0f; }
            const bool okDH = gemmable
                && simdops::mm_ikkj(dHbase, (std::size_t)m, (std::size_t)D,
                                    dpreBase, (std::size_t)m, (std::size_t)dff,
                                    W1i, (std::size_t)dff, (std::size_t)D);
            if (!okDH) {
                for (int r = 0; r < m; r++) {
                    const float *dpreS = dpreBase + (std::size_t)r * dff;
                    float *dHr = dHbase + (std::size_t)r * D;
                    for (int j = 0; j < dff; j++) {
                        const float d = dpreS[j];
                        if (d == 0.0f) { continue; }
                        const float *row = W1i + (std::size_t)j * D;
                        for (int dd = 0; dd < D; dd++) { dHr[dd] += d * row[dd]; }
                    }
                }
            }
            for (int k = lo; k < hi; k++) {
                const int t = orderT[(std::size_t)k];
                const float *dHr = dHbase + (std::size_t)(k - lo) * D;
                float *dHt = dHd + (std::size_t)t * D;
                for (int c = 0; c < D; c++) { dHt[c] += dHr[c]; }
            }
        }

        /* ---- 门控: 逐 token 做 softmax 的 jacobian ----
           dz_i = g_i·(dG_i − Σ_j dG_j·g_j)  (被选中的槽位之外 dG=0, 这是 top-k 的
           straight-through 口径; 选择本身不可导) */
        for (int t = 0; t < T; t++) {
            const float *ht = hd + (std::size_t)t * D;
            float *dHt = dHd + (std::size_t)t * D;
            const float *dGt = dGateT.data() + (std::size_t)t * E;
            const float *gt = gate.data() + (std::size_t)t * E;
            float sumDG = 0.0f;
            for (int i = 0; i < E; i++) { sumDG += dGt[i] * gt[i]; }
            for (int i = 0; i < E; i++) {
                dlogit[(std::size_t)i] = gt[i] * (dGt[i] - sumDG);
            }
            for (int i = 0; i < E; i++) {
                const float dz = dlogit[(std::size_t)i];
                if (dz == 0.0f) { continue; }
                gbg[(std::size_t)i] += dz;
                float *grow = gWg.data() + (std::size_t)i * D;
                const float *wrow = Wg.data() + (std::size_t)i * D;
                for (int dd = 0; dd < D; dd++) {
                    grow[dd] += dz * ht[dd];
                    dHt[dd] += dz * wrow[dd];
                }
            }
        }
    }

    /* ============================================================
     *  批统计 / 均衡 / 读数
     * ============================================================ */
    void resetBatchStats()
    {
        for (int i = 0; i < E; i++) {
            usageBatch[(std::size_t)i] = 0;
            probSumBatch[(std::size_t)i] = 0.0;
        }
        for (int d = 0; d < D; d++) { xSum[(std::size_t)d] = 0.0f; }
        batchForwardCount = 0;
    }

    /* Loss-Free Balancing: e_i = mean_load − load_i; b_i += rate·sign(e_i) */
    void updateLossFreeBias()
    {
        if (!biasEnabled || biasRate <= 0.0f || batchForwardCount <= 0) {
            return;
        }
        const double total = (double)(batchForwardCount * (long long)topK());
        const double meanLoad = total / (double)E;
        for (int i = 0; i < E; i++) {
            const double e = meanLoad - (double)usageBatch[(std::size_t)i];
            const float s = (e > 0.0) ? 1.0f : ((e < 0.0) ? -1.0f : 0.0f);
            bias[(std::size_t)i] += biasRate * s;
        }
    }

    /* Switch 形式的辅助负载损失: L_aux = coef·E·Σ_i f_i·P_i (f 视为常数) */
    void addAuxGradient(float coef)
    {
        if (!withGradFlag || batchForwardCount <= 0 || coef <= 0.0f) {
            resetBatchStats();
            return;
        }
        const double total = (double)(batchForwardCount * (long long)topK());
        if (total <= 0.0) { resetBatchStats(); return; }
        const float invCount = 1.0f / (float)batchForwardCount;
        std::vector<float> pBar((std::size_t)E, 0.0f);
        std::vector<float> xBar((std::size_t)D, 0.0f);
        for (int i = 0; i < E; i++) {
            pBar[(std::size_t)i] = (float)(probSumBatch[(std::size_t)i] * (double)invCount);
        }
        for (int d = 0; d < D; d++) { xBar[(std::size_t)d] = xSum[(std::size_t)d] * invCount; }
        double sumDP = 0.0;
        std::vector<float> dP((std::size_t)E, 0.0f);
        for (int i = 0; i < E; i++) {
            const double f = (double)usageBatch[(std::size_t)i] / total;
            dP[(std::size_t)i] = coef * (float)E * (float)f;
            sumDP += (double)dP[(std::size_t)i] * (double)pBar[(std::size_t)i];
        }
        std::vector<float> dz((std::size_t)E, 0.0f);
        for (int i = 0; i < E; i++) {
            dz[(std::size_t)i] = pBar[(std::size_t)i] * (dP[(std::size_t)i] - (float)sumDP);
        }
        for (int i = 0; i < E; i++) {
            gbg[(std::size_t)i] += dz[(std::size_t)i];
            const std::size_t base = (std::size_t)i * D;
            for (int d = 0; d < D; d++) {
                gWg[base + (std::size_t)d] += dz[(std::size_t)i] * xBar[(std::size_t)d];
            }
        }
        resetBatchStats();
    }

    /* 批边界: 先偏置回路 (用本批统计), 再辅助梯度 (会复位统计) / 或直接复位 */
    void finalizeBatch()
    {
        updateLossFreeBias();
        if (auxCoef > 0.0f) {
            addAuxGradient(auxCoef);
        } else {
            resetBatchStats();
        }
    }

    void usageSnapshot(std::vector<long long> &out) const
    {
        out.resize((std::size_t)E);
        for (int i = 0; i < E; i++) { out[(std::size_t)i] = usageTotal[(std::size_t)i]; }
    }
    /* [诊断] 每格 × 每专家 的累计选中计数 (T*E, 行主序 t*E+i) */
    void cellUsageSnapshot(std::vector<long long> &out) const { out = cellUsage; }
    void resetCellUsage() { cellUsage.assign((std::size_t)T * E, 0); }

    /*
       [诊断] **路由纯度** = 每格"主导专家份额"的平均 (0..1)。
       随机路由的基线是 1/E (E=4 时 0.25), 所以读数要跟它比, 而不是跟 1.0 比。
       返回 -1 表示还没有任何计数 (面板据此说"还没有前向")。
       口径: 份额 = max_i count[t][i] / Σ_i count[t][i]; K>1 时每格有 K 票, 归一后同义。
    */
    float routePurity() const
    {
        if (T <= 0 || E <= 0) { return -1.0f; }
        double sum = 0.0;
        long long cells = 0;
        for (int t = 0; t < T; t++) {
            long long tot = 0;
            long long best = 0;
            for (int i = 0; i < E; i++) {
                const long long c = cellUsage[(std::size_t)t * E + (std::size_t)i];
                tot += c;
                if (c > best) { best = c; }
            }
            if (tot <= 0) { continue; }
            sum += (double)best / (double)tot;
            cells++;
        }
        return (cells > 0) ? (float)(sum / (double)cells) : -1.0f;
    }
    /* [诊断] 某格的主导专家下标 (计数为 0 时返回 -1); `share` 回填该专家的份额 */
    int dominantExpertAt(int t, float &share) const
    {
        share = 0.0f;
        if (t < 0 || t >= T) { return -1; }
        long long tot = 0, best = 0;
        int bi = -1;
        for (int i = 0; i < E; i++) {
            const long long c = cellUsage[(std::size_t)t * E + (std::size_t)i];
            tot += c;
            if (c > best) { best = c; bi = i; }
        }
        if (tot <= 0) { return -1; }
        share = (float)((double)best / (double)tot);
        return bi;
    }
    void biasSnapshot(std::vector<float> &out) const
    {
        out.resize((std::size_t)E);
        for (int i = 0; i < E; i++) { out[(std::size_t)i] = bias[(std::size_t)i]; }
    }

    /* ============================================================
     *  优化器 / 梯度 / 权重读写 (与 iFcLayer 同一套口径)
     * ============================================================ */
    double gradNorm2() const
    {
        if (!withGradFlag) { return 0.0; }
        double s = gradNorm2Of(gWg) + gradNorm2Of(gbg);
        for (int i = 0; i < E; i++) {
            s += gradNorm2Of(gW1[(std::size_t)i]) + gradNorm2Of(gb1[(std::size_t)i])
               + gradNorm2Of(gW2[(std::size_t)i]) + gradNorm2Of(gb2[(std::size_t)i]);
        }
        return s;
    }
    void scaleGrad(float s)
    {
        if (!withGradFlag) { return; }
        scaleTensorGrad(gWg, s); scaleTensorGrad(gbg, s);
        for (int i = 0; i < E; i++) {
            scaleTensorGrad(gW1[(std::size_t)i], s);
            scaleTensorGrad(gb1[(std::size_t)i], s);
            scaleTensorGrad(gW2[(std::size_t)i], s);
            scaleTensorGrad(gb2[(std::size_t)i], s);
        }
    }
    void SGDClear()
    {
        if (!withGradFlag) { return; }
        gWg.fill(0.0f); gbg.fill(0.0f);
        for (int i = 0; i < E; i++) {
            gW1[(std::size_t)i].fill(0.0f); gb1[(std::size_t)i].fill(0.0f);
            gW2[(std::size_t)i].fill(0.0f); gb2[(std::size_t)i].fill(0.0f);
        }
    }

    void SGD(float lr)
    {
        if (!withGradFlag) { return; }
        Optimize::SGD(Wg, gWg, lr); Optimize::SGD(bg, gbg, lr);
        for (int i = 0; i < E; i++) {
            Optimize::SGD(W1[(std::size_t)i], gW1[(std::size_t)i], lr);
            Optimize::SGD(b1[(std::size_t)i], gb1[(std::size_t)i], lr);
            Optimize::SGD(W2[(std::size_t)i], gW2[(std::size_t)i], lr);
            Optimize::SGD(b2[(std::size_t)i], gb2[(std::size_t)i], lr);
        }
        cacheDirty = true;   /* 权重变了 ⇒ 转置缓存失效 (下次前向重建) */
        SGDClear();
    }
    void RMSProp(float lr, float rho, float decay, bool clipGrad)
    {
        if (!withGradFlag) { return; }
        Optimize::RMSProp(Wg, vWg, gWg, lr, rho, decay, clipGrad);
        Optimize::RMSProp(bg, vbg, gbg, lr, rho, decay, clipGrad);
        for (int i = 0; i < E; i++) {
            Optimize::RMSProp(W1[(std::size_t)i], vW1[(std::size_t)i], gW1[(std::size_t)i], lr, rho, decay, clipGrad);
            Optimize::RMSProp(b1[(std::size_t)i], vb1[(std::size_t)i], gb1[(std::size_t)i], lr, rho, decay, clipGrad);
            Optimize::RMSProp(W2[(std::size_t)i], vW2[(std::size_t)i], gW2[(std::size_t)i], lr, rho, decay, clipGrad);
            Optimize::RMSProp(b2[(std::size_t)i], vb2[(std::size_t)i], gb2[(std::size_t)i], lr, rho, decay, clipGrad);
        }
        cacheDirty = true;
        SGDClear();
    }
    void Adam(float lr, float alpha, float beta, float alpha_, float beta_,
              float decay, bool clipGrad)
    {
        if (!withGradFlag) { return; }
        Optimize::Adam(Wg, vWg, mWg, gWg, alpha_, beta_, lr, alpha, beta, decay, clipGrad);
        Optimize::Adam(bg, vbg, mbg, gbg, alpha_, beta_, lr, alpha, beta, decay, clipGrad);
        for (int i = 0; i < E; i++) {
            Optimize::Adam(W1[(std::size_t)i], vW1[(std::size_t)i], mW1[(std::size_t)i], gW1[(std::size_t)i], alpha_, beta_, lr, alpha, beta, decay, clipGrad);
            Optimize::Adam(b1[(std::size_t)i], vb1[(std::size_t)i], mb1[(std::size_t)i], gb1[(std::size_t)i], alpha_, beta_, lr, alpha, beta, decay, clipGrad);
            Optimize::Adam(W2[(std::size_t)i], vW2[(std::size_t)i], mW2[(std::size_t)i], gW2[(std::size_t)i], alpha_, beta_, lr, alpha, beta, decay, clipGrad);
            Optimize::Adam(b2[(std::size_t)i], vb2[(std::size_t)i], mb2[(std::size_t)i], gb2[(std::size_t)i], alpha_, beta_, lr, alpha, beta, decay, clipGrad);
        }
        cacheDirty = true;
        SGDClear();
    }
    void clamp(float c0, float cn)
    {
        Optimize::clamp(Wg, c0, cn); Optimize::clamp(bg, c0, cn);
        for (int i = 0; i < E; i++) {
            Optimize::clamp(W1[(std::size_t)i], c0, cn);
            Optimize::clamp(b1[(std::size_t)i], c0, cn);
            Optimize::clamp(W2[(std::size_t)i], c0, cn);
            Optimize::clamp(b2[(std::size_t)i], c0, cn);
        }
        cacheDirty = true;
    }

    void copyTo(TokenMoEFFN *p) const
    {
        if (p == nullptr || p->E != E || p->D != D || p->dff != dff) { return; }
        linalg::copyTo(p->Wg, Wg); linalg::copyTo(p->bg, bg);   /* v1 值拷贝; v2 的赋值只共享 Storage */
        for (int i = 0; i < E; i++) {
            p->W1[(std::size_t)i] = W1[(std::size_t)i];
            p->b1[(std::size_t)i] = b1[(std::size_t)i];
            p->W2[(std::size_t)i] = W2[(std::size_t)i];
            p->b2[(std::size_t)i] = b2[(std::size_t)i];
        }
        p->cacheDirty = true;
    }
    void softUpdateTo(TokenMoEFFN *p, float alpha) const
    {
        if (p == nullptr || p->E != E || p->D != D || p->dff != dff) { return; }
        lerp(p->Wg, Wg, alpha); lerp(p->bg, bg, alpha);
        for (int i = 0; i < E; i++) {
            lerp(p->W1[(std::size_t)i], W1[(std::size_t)i], alpha);
            lerp(p->b1[(std::size_t)i], b1[(std::size_t)i], alpha);
            lerp(p->W2[(std::size_t)i], W2[(std::size_t)i], alpha);
            lerp(p->b2[(std::size_t)i], b2[(std::size_t)i], alpha);
        }
        p->cacheDirty = true;
    }

    void write(std::ostream &file) const
    {
        file << tensorToString(Wg) << std::endl;
        file << tensorToString(bg) << std::endl;
        for (int i = 0; i < E; i++) {
            file << tensorToString(W1[(std::size_t)i]) << std::endl;
            file << tensorToString(b1[(std::size_t)i]) << std::endl;
            file << tensorToString(W2[(std::size_t)i]) << std::endl;
            file << tensorToString(b2[(std::size_t)i]) << std::endl;
        }
    }
    void read(std::istream &file)
    {
        std::string s;
        std::getline(file, s); Wg = tensorFromString(s);
        std::getline(file, s); bg = tensorFromString(s);
        for (int i = 0; i < E; i++) {
            std::getline(file, s); W1[(std::size_t)i] = tensorFromString(s);
            std::getline(file, s); b1[(std::size_t)i] = tensorFromString(s);
            std::getline(file, s); W2[(std::size_t)i] = tensorFromString(s);
            std::getline(file, s); b2[(std::size_t)i] = tensorFromString(s);
        }
        cacheDirty = true;   /* 读进来的权重变了 ⇒ 转置缓存重建 */
    }
};

} /* namespace RL */

#endif // RL_TOKEN_MOE_HPP
