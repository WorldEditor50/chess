#ifndef RL_TOKEN_MOE_HPP
#define RL_TOKEN_MOE_HPP

/*
 * token_moe.hpp — **token 级 MoE**（每个 token/格子各自选专家）的 FFN 替换件
 * ============================================================================
 *
 * 设计文档: docs/token_moe_design.md（读之前先读那一份的 §2/§3/§5）。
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
#include <istream>
#include <ostream>
#include <string>
#include <vector>

#include "activate.h"
#include "expert.hpp"   /* scaleFcInit */
#include "ilayer.h"
#include "moe_route_probe.hpp"   /* [2026-10 第五轮] 呼吸灯 (与棋盘级 MoE 同一份实现) */
#include "optimize.h"
#include "tensor.hpp"
#include "util.hpp"

namespace RL {

/* U(-1,1) 已由 Random::uniform 给出; 这里按 1/sqrt(fanIn) 缩 (与 expert.hpp 的
   scaleFcInit 同一口径, 只是作用对象是裸 Tensor 而不是 iFcLayer) */
inline void scaleTensorFanIn(Tensor &t, int fanIn)
{
    const float s = 1.0f / std::sqrt((float)(fanIn > 1 ? fanIn : 1));
    for (std::size_t k = 0; k < t.size(); k++) { t[k] *= s; }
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
    std::vector<float> pre;    /* (T, K, dff) W1·h + b1 */
    std::vector<float> act;    /* (T, K, dff) GELU(pre) */
    std::vector<float> out;    /* (T, K, D)   专家输出 (未乘 g) */
    std::vector<int>   taken;  /* 选择时的临时标记 (E) */
    /*
       [2026-10 第五轮 · 性能] "按专家分组"的 token 走法 (设计文档 §4.1 的那一条):
       把 (t, s) 这对"第 t 个 token 的第 s 个被选槽位"按专家归类, 前向/反向都以
       **专家为外层、属于它的 token 为内层** 循环。收益是实测出来的, 不是审美:
       原来是 token 外层 —— 每个 token 都要换一套 W1/W2 (192x64 的矩阵), 4 个专家的权重
       在 L1/L2 里来回抖动; 换序之后同一个专家的权重被它那 ~T/E 个 token 反复命中,
       而且内层只剩 float 累加 (原来是 double)。同一台机器实测把这一层的代价降了 ~2x
       (整模拟 546 ms -> 见 docs/token_moe_agent_2026_10.md §5 的表)。
    */
    std::vector<int> orderT, orderS;    /* (T*K) 按专家分组的 (t, s) 列表 */
    std::vector<int> orderStart;        /* (E+1) 每个专家的区间 [start, next) */
    std::vector<int> orderCursor;       /* (E) 填充时的游标 (避免每次都分配) */
    /* 逐调用复用的小缓冲 (原来每次前向/反向都要 new 五个 vector: 每次 ~0.5 us,
       一千次/步 ⇒ 可测; 现在一次分配, 永不重分配) */
    std::vector<float> logitBuf;        /* (E) */
    std::vector<float> dlogitBuf;       /* (E) */
    std::vector<float> dGBuf;           /* (E) */
    std::vector<float> dOutBuf;         /* (D) */
    std::vector<float> dpreBuf;         /* (dff) */
    std::vector<float> dactBuf;         /* (dff) */
    std::vector<float> gateTmpBuf;      /* (T, E) 反向时逐 token 的门控偏导 dG */
    /*
       [2026-10 第五轮 · 性能之二] **转置权重缓存**: `W1T (D×dff)` 与 `W2T (dff×D)`。
       为什么需要它 (这是 2.2x -> ~1.1x 的关键): 前向的 `pre = W1·h` 在原生布局
       (dff×D) 下只能写成"逐元素点积" —— 累加器在循环里, 编译器对**归约**的向量化很保守;
       而把 `W1ᵀ` 按 (d-major, j 连续) 存好之后, 同一件事写成 axpy 形式:

           for d:  xv = h[d];  for j:  pre[j] += xv * W1T[d*dff + j];

       内层是对**连续 192 个 float** 的乘加, 可以吃满 SIMD。`W2` 的转置同理用于 `out`。
       反向**不需要**转置缓存 (`dH`、`gW1`、`dact` 三条在原生布局下本来就是 axpy)。
       缓存只在"权重变了"之后重建一次 (优化器 / copyTo / read / clamp), 不是每次前向。
    */
    std::vector<std::vector<float> > W1T, W2T;   /* 每专家一份 (D×dff) / (dff×D) */
    bool cacheDirty = true;

    /* ---- 批统计 / 均衡 ---- */
    std::vector<float>     bias;        /* (E) 无辅助损失偏置（非参数） */    std::vector<long long> usageBatch;  /* (E) 本批该专家被选中的 token 次数 */
    std::vector<long long> usageTotal;  /* (E) 生命周期累计 */
    std::vector<double>    probSumBatch;/* (E) 本批门控概率和 */
    std::vector<float>     xSum;        /* (D) 本批 token 输入和 (辅助损失的平均场) */
    long long batchForwardCount = 0;    /* 本批前向的 token 数 */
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
        bg.zero();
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
            gWg = Tensor((std::size_t)E, (std::size_t)D); gWg.zero();
            gbg = Tensor((std::size_t)E, 1); gbg.zero();
            vWg = Tensor((std::size_t)E, (std::size_t)D); vWg.zero();
            mWg = Tensor((std::size_t)E, (std::size_t)D); mWg.zero();
            vbg = Tensor((std::size_t)E, 1); vbg.zero();
            mbg = Tensor((std::size_t)E, 1); mbg.zero();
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
            }
        }
        gate.assign((std::size_t)T * E, 0.0f);
        sel.assign((std::size_t)T * K, 0);
        pre.assign((std::size_t)T * K * dff, 0.0f);
        act.assign((std::size_t)T * K * dff, 0.0f);
        out.assign((std::size_t)T * K * D, 0.0f);
        taken.assign((std::size_t)E, 0);
        bias.assign((std::size_t)E, 0.0f);
        usageBatch.assign((std::size_t)E, 0);
        usageTotal.assign((std::size_t)E, 0);
        probSumBatch.assign((std::size_t)E, 0.0);
        xSum.assign((std::size_t)D, 0.0f);
        /* [性能] 按专家分组的索引与逐调用复用缓冲 (只分配一次) */
        orderT.assign((std::size_t)T * K, 0);
        orderS.assign((std::size_t)T * K, 0);
        orderStart.assign((std::size_t)E + 1, 0);
        orderCursor.assign((std::size_t)E, 0);
        logitBuf.assign((std::size_t)E, 0.0f);
        dlogitBuf.assign((std::size_t)E, 0.0f);
        dGBuf.assign((std::size_t)E, 0.0f);
        dOutBuf.assign((std::size_t)D, 0.0f);
        dpreBuf.assign((std::size_t)dff, 0.0f);
        dactBuf.assign((std::size_t)dff, 0.0f);
        gateTmpBuf.assign((std::size_t)T * E, 0.0f);
        /* [性能] 转置权重缓存 (首次前向时填充; 之后只在权重变了才重建) */
        W1T.assign((std::size_t)E, std::vector<float>((std::size_t)D * dff, 0.0f));
        W2T.assign((std::size_t)E, std::vector<float>((std::size_t)dff * D, 0.0f));
        cacheDirty = true;
        probe.setExperts(E);   /* 呼吸灯: 让读侧知道有几个专家 */
    }

    /*
       把原生布局的 W1 (dff×D) / W2 (D×dff) 转成 axpy 需要的 (D×dff) / (dff×D)。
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
        long long total = (long long)Wg.size() + (long long)bg.size();
        for (int i = 0; i < E; i++) {
            total += (long long)W1[(std::size_t)i].size()
                   + (long long)b1[(std::size_t)i].size()
                   + (long long)W2[(std::size_t)i].size()
                   + (long long)b2[(std::size_t)i].size();
        }
        return total;
    }

    void setAuxCoef(float c) { auxCoef = (c > 0.0f) ? c : 0.0f; }
    void setLossFreeBias(bool on, float rate)
    {
        biasEnabled = on;
        biasRate = (rate > 0.0f) ? rate : 0.0f;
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

        /* ---- 第二趟: 专家外层, 属于它的 token 内层 (同一份 W1/W2 反复命中) ---- */
        syncCaches();
        for (int i = 0; i < E; i++) {
            const int lo = orderStart[(std::size_t)i];
            const int hi = orderStart[(std::size_t)i + 1];
            if (hi <= lo) { continue; }
            const float *W1Ti = W1T[(std::size_t)i].data();   /* (D×dff) */
            const float *W2Ti = W2T[(std::size_t)i].data();   /* (dff×D) */
            const float *b1i = b1[(std::size_t)i].data();
            const float *b2i = b2[(std::size_t)i].data();
            usageBatch[(std::size_t)i] += (hi - lo);
            usageTotal[(std::size_t)i] += (hi - lo);
            for (int k = lo; k < hi; k++) {
                const int t = orderT[(std::size_t)k];
                const int s = orderS[(std::size_t)k];
                const float *ht = hd + (std::size_t)t * D;
                const std::size_t slot = (std::size_t)t * K + (std::size_t)s;
                float *preS = pre.data() + slot * dff;
                float *actS = act.data() + slot * dff;
                float *outS = out.data() + slot * D;
                const float gi = gate[(std::size_t)t * E + (std::size_t)i];
                /*
                   pre = W1_i·h + b1_i  —— **axpy 形式**: 外层 d, 内层 j (连续 192 个 float)。
                   这是本文件里最热的一段 (90 个 token x 12288 MAC)。试过再按 4 个 token
                   分块复用同一条 W1T[d] (想省权重流量), 实测**没有收益** (1.51x -> 1.57x,
                   噪声内), 所以保留这个更简单的版本。
                */
                for (int j = 0; j < dff; j++) { preS[j] = b1i[j]; }
                for (int d = 0; d < D; d++) {
                    const float xv = ht[d];
                    const float *wd = W1Ti + (std::size_t)d * dff;
                    for (int j = 0; j < dff; j++) { preS[j] += xv * wd[j]; }
                }
                for (int j = 0; j < dff; j++) { actS[j] = Gelu::f(preS[j]); }
                /* out = W2_i·act + b2_i  (同样 axpy: 外层 j, 内层 c 连续) */
                for (int c = 0; c < D; c++) { outS[c] = b2i[c]; }
                for (int j = 0; j < dff; j++) {
                    const float av = actS[j];
                    const float *wj = W2Ti + (std::size_t)j * D;
                    for (int c = 0; c < D; c++) { outS[c] += av * wj[c]; }
                }
                float *y = Fd + (std::size_t)t * D;
                for (int c = 0; c < D; c++) { y[c] += gi * outS[c]; }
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
        std::vector<float> &dpre = dpreBuf;
        std::vector<float> &dOut = dOutBuf;
        std::vector<float> &dact = dactBuf;
        std::vector<float> &dG = dGBuf;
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
        for (int i = 0; i < E; i++) {
            const int lo = orderStart[(std::size_t)i];
            const int hi = orderStart[(std::size_t)i + 1];
            if (hi <= lo) { continue; }
            float *gW1i = gW1[(std::size_t)i].data();
            float *gb1i = gb1[(std::size_t)i].data();
            float *gW2i = gW2[(std::size_t)i].data();
            float *gb2i = gb2[(std::size_t)i].data();
            const float *W1i = W1[(std::size_t)i].data();
            const float *W2i = W2[(std::size_t)i].data();
            for (int k = lo; k < hi; k++) {
                const int t = orderT[(std::size_t)k];
                const int s = orderS[(std::size_t)k];
                const std::size_t slot = (std::size_t)t * K + (std::size_t)s;
                const float *ht = hd + (std::size_t)t * D;
                const float *dFt = dFd + (std::size_t)t * D;
                float *dHt = dHd + (std::size_t)t * D;
                const float *preS = pre.data() + slot * dff;
                const float *actS = act.data() + slot * dff;
                const float *outS = out.data() + slot * D;
                const float gi = gate[(std::size_t)t * E + (std::size_t)i];
                /* dOut = g·dF ; 门控对输出的梯度 = dF·out (按 index 累加到 dGateT) */
                float *dGt = dGateT.data() + (std::size_t)t * E;
                for (int c = 0; c < D; c++) {
                    dOut[(std::size_t)c] = gi * dFt[c];
                    dGt[i] += dFt[c] * outS[c];
                }
                /*
                   下面四条全部写成 axpy 形式 (内层是对连续 dff / D 个 float 的乘加) ——
                   在原生布局下这已经是逐元素最省的那一种, 不需要转置缓存:
                     gW2 (D×dff) 行 c 连续 over j  ✓
                     dact (dff) 用 W2 行 c 连续 over j ✓
                     gW1 (dff×D) 行 j 连续 over d ✓
                     dH (D) 用 W1 行 j 连续 over d ✓
                */
                /* dW2 += dOut ⊗ act ; db2 += dOut */
                for (int c = 0; c < D; c++) {
                    const float d = dOut[(std::size_t)c];
                    gb2i[c] += d;
                    const std::size_t base = (std::size_t)c * dff;
                    float *grow = gW2i + base;
                    for (int j = 0; j < dff; j++) { grow[j] += d * actS[j]; }
                }
                /* dact = W2ᵀ·dOut ; dpre = dact ⊙ GELU'(pre) */
                for (int j = 0; j < dff; j++) { dact[(std::size_t)j] = 0.0f; }
                for (int c = 0; c < D; c++) {
                    const float d = dOut[(std::size_t)c];
                    if (d == 0.0f) { continue; }
                    const float *row = W2i + (std::size_t)c * dff;
                    for (int j = 0; j < dff; j++) { dact[(std::size_t)j] += d * row[j]; }
                }
                for (int j = 0; j < dff; j++) { dpre[(std::size_t)j] = dact[(std::size_t)j] * Gelu::df(preS[j]); }
                /* dW1 += dpre ⊗ h ; db1 += dpre ; dH += W1ᵀ·dpre */
                for (int j = 0; j < dff; j++) {
                    const float d = dpre[(std::size_t)j];
                    gb1i[j] += d;
                    if (d == 0.0f) { continue; }
                    float *grow = gW1i + (std::size_t)j * D;
                    for (int dd = 0; dd < D; dd++) { grow[dd] += d * ht[dd]; }
                    const float *row = W1i + (std::size_t)j * D;
                    for (int dd = 0; dd < D; dd++) { dHt[dd] += d * row[dd]; }
                }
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
        gWg.zero(); gbg.zero();
        for (int i = 0; i < E; i++) {
            gW1[(std::size_t)i].zero(); gb1[(std::size_t)i].zero();
            gW2[(std::size_t)i].zero(); gb2[(std::size_t)i].zero();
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
        p->Wg = Wg; p->bg = bg;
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
        file << Wg.toString() << std::endl;
        file << bg.toString() << std::endl;
        for (int i = 0; i < E; i++) {
            file << W1[(std::size_t)i].toString() << std::endl;
            file << b1[(std::size_t)i].toString() << std::endl;
            file << W2[(std::size_t)i].toString() << std::endl;
            file << b2[(std::size_t)i].toString() << std::endl;
        }
    }
    void read(std::istream &file)
    {
        std::string s;
        std::getline(file, s); Wg = Tensor::fromString(s);
        std::getline(file, s); bg = Tensor::fromString(s);
        for (int i = 0; i < E; i++) {
            std::getline(file, s); W1[(std::size_t)i] = Tensor::fromString(s);
            std::getline(file, s); b1[(std::size_t)i] = Tensor::fromString(s);
            std::getline(file, s); W2[(std::size_t)i] = Tensor::fromString(s);
            std::getline(file, s); b2[(std::size_t)i] = Tensor::fromString(s);
        }
        cacheDirty = true;   /* 读进来的权重变了 ⇒ 转置缓存重建 */
    }
};

} /* namespace RL */

#endif // RL_TOKEN_MOE_HPP
