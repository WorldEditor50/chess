#ifndef RL_SEQ_ADAPTER_HPP
#define RL_SEQ_ADAPTER_HPP

/*
 * seq_adapter.hpp — "序列 Transformer → MoE" 的全局摘要适配层 (2026-10 第五轮)
 * ============================================================================
 *
 * 用户问题（整理后的口径）: **MoE 的 router 输入 "token 隐表示 + 少量全局摘要"
 * 是否更好？** 以及 "实现全新的 Transformer 适配方案"。
 *
 * 这一层就是把那件事**不破坏 `Net` 单进单出契约**的落地形状:
 *
 *   state(1710 = 19 平面 x 90 格)
 *     │  序列 Transformer 提特征 (PPOSeqExpert)
 *     ▼
 *   逐格 19 维特征 x (每格一个 token)
 *     │  ← 本层: 先算**少量全局摘要** s (每个平面的均值 / 最大值, 共 2*19 = 38 维),
 *     │          用一个小投影 (38 -> 19) 得到**逐平面偏置** shift,
 *     │          再把 shift **广播**回该平面的 90 个格子:  x' = x + shift
 *     ▼
 *   x' (1710) → SparseMoE<MlpExpert, 8, 2> (router 与专家都吃到"token 特征 + 摘要")
 *
 * 为什么是这个形状 (而不是"真正的 token 级 MoE"):
 *   * `iLayer` 是单进单出, `Net` 的链式假设是"第 i 层的输入 == 第 i-1 层的输出"。
 *     要让 router 看到 trunk **内部** 64 维的 token 隐状态, 必须给 MoE 加侧输入
 *     (新虚函数/复合层) —— 而本仓库的纪律是**避免复合层** (conv 那一轮: 复合层最容易
 *     在 backward 链式那一步出错, 所以 ConvThenSeq 用"链里放两个已验证的层"代替)。
 *     本层把摘要**混进 token 特征本身**, 于是链里仍然是"一层进、一层出"。
 *   * 摘要只花 2*19 = 38 个统计量, 投影只有 19*38 + 19 = 741 个参数 —— 前向/反向
 *     都是 O(dIn) 量级, 与 9.67 M MAC 的 seq trunk 相比可忽略。
 *   * 语义: "token 特征" 是 x (每格 19 维逐格输出); "少量全局摘要" 是 s。
 *     x' 里每个格子都带同一份额外的全局信息, 于是 router 可以按"开局/中局/残局"
 *     这类**全局状态**分桶, 专家也拿到同样的条件 —— 这正是上一轮讨论里
 *     "per-board MoE 的 router 信息冗余" 的唯一可兑现形式 (真实的新信息只有
 *     trunk 内部的 64 维隐状态; 本层退一步用 trunk 输出的逐平面统计近似它)。
 *
 * 数学:
 *   mean_p = (1/90) Σ_c x[p, c]
 *   max_p  = max_c x[p, c]
 *   s      = [mean_0..mean_P-1 ; max_0..max_P-1]          (2P 维, P = 19)
 *   shift  = Wp·s + bp                                    (P 维, Wp: P x 2P)
 *   x'[p, c] = x[p, c] + shift_p
 *
 * 反向 (与 `Backward` 的"累加进 ei"约定一致; dL/dx' = e):
 *   dshift_p = Σ_c e[p, c]
 *   ds       = Wpᵀ·dshift                                 (2P 维)
 *   dmean_p  = ds_p          dmax_p = ds_{P+p}
 *   dx[p, c] = e[p, c] + dmean_p / 90 + (c == argmax_p ? dmax_p : 0)
 *
 * ⚠ 边界 (写完就得记住的三条):
 *   1. **dIn 必须是 90 的整数倍** (按格子切平面)。不满足时构造期**响亮 abort**
 *      (与 SeqTransformerExpert 的 D11 同一条纪律: 结构常量错必须当场失败,
 *       不能静默 clamp)。PPO 的 1710 = 19 x 90 ✓。
 *   2. **max 的次梯度在并列时取第一个 argmax**; 并列是真实存在的 (空平面的
 *      max 恒为 0), 但那里 dmax 通常为 0 (空平面不承重), 有限差分测试会钉住。
 *   3. 与其它层一样**不能在同一个实例上并发前向** (中间量缓存在成员上)。
 *
 * 默认状态: 本层**不参与**任何既有骨干 —— 只有 `Backbone::SeqThenMlpExperts`
 * 会把它放进链里。所以其它 agent 的权重/读数/参数量逐位不变。
 */

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <istream>
#include <ostream>
#include <string>
#include <vector>

#include "expert.hpp"          /* scaleFcInit (与专家同一套 1/sqrt(fan_in) 口径) */
#include "ilayer.h"
#include "layer.h"
#include "tensor.hpp"

namespace RL {

class SeqSummaryAdapter : public iLayer
{
public:
    /* 与 ChessState::CELLS 对齐: 状态是"平面优先"的 state[plane*90 + cell] */
    static constexpr int CELLS = 90;

    int dIn;        /* 输入/输出维度 (= planes * 90) */
    int planes;     /* dIn / 90 */
    int sumDim;     /* 2 * planes (均值 + 最大值) */
    bool withGradFlag;

    /* 摘要 -> 逐平面偏置 (38 -> 19)。用 Layer<Linear> 是为了免费拿到 g/v/m、
       三个优化器、clamp、gradNorm2/scaleGrad、write/read、copyTo/softUpdateTo。 */
    Layer<Linear> proj;

    Tensor stat;              /* (sumDim, 1): 前 planes 个是均值, 后 planes 个是最大值 */
    Tensor shift;             /* (planes, 1): 最近一次前向的逐平面偏置 */
    std::vector<int> argmax;  /* (planes): 每个平面最大值所在的格子 (反向用) */

    static int checkedPlanes(int dIn_)
    {
        if (dIn_ <= 0 || (dIn_ % CELLS) != 0) {
            std::fprintf(stderr,
                         "[SeqSummaryAdapter] dIn=%d 不是 %d 的整数倍 —— 摘要按格子切平面\n"
                         "  (state[plane*%d + cell]); 这是结构常量错, 直接 abort, 不静默降级\n",
                         dIn_, CELLS, CELLS);
            std::fflush(stderr);
            std::abort();
        }
        return dIn_ / CELLS;
    }

    explicit SeqSummaryAdapter(int dIn_, bool withGrad)
        : dIn(dIn_),
          planes(checkedPlanes(dIn_)),
          sumDim(2 * planes),
          withGradFlag(withGrad),
          proj((std::size_t)sumDim, (std::size_t)planes, true, withGrad)
    {
        type = LAYER_SEQADAPTER;
        o = Tensor((std::size_t)dIn, 1);
        e = Tensor((std::size_t)dIn, 1);
        stat = Tensor((std::size_t)sumDim, 1);
        shift = Tensor((std::size_t)planes, 1);
        argmax.assign((std::size_t)planes, 0);
        /*
           初始化: 与其它 FC 同一套 1/sqrt(fan_in) 口径 (fan_in = sumDim = 38)。
           ⚠ 这里必须**自己**缩: `PPO::scaleLayerInit` 只处理 `iFcLayer`
           (dynamic_cast 得到 nullptr), 与本层不是 iFcLayer 的事实一致。
        */
        scaleFcInit(proj);
    }

    int planeCount() const { return planes; }
    int summaryDim() const { return sumDim; }

    long long paramCount() const override { return proj.paramCount(); }

    Tensor& forward(const Tensor& x, bool inference=false) override
    {
        const float inv = 1.0f / (float)CELLS;
        for (int p = 0; p < planes; p++) {
            const std::size_t base = (std::size_t)p * CELLS;
            float sum = 0.0f;
            float mx = -1e30f;
            int arg = 0;
            for (int c = 0; c < CELLS; c++) {
                const float v = x[base + (std::size_t)c];
                sum += v;
                if (v > mx) { mx = v; arg = c; }
            }
            stat[(std::size_t)p] = sum * inv;
            stat[(std::size_t)(planes + p)] = mx;
            argmax[(std::size_t)p] = arg;
        }
        Tensor &sh = proj.forward(stat, inference);
        for (int p = 0; p < planes; p++) {
            shift[(std::size_t)p] = sh[(std::size_t)p];
        }
        for (int p = 0; p < planes; p++) {
            const std::size_t base = (std::size_t)p * CELLS;
            const float s = shift[(std::size_t)p];
            for (int c = 0; c < CELLS; c++) {
                o[base + (std::size_t)c] = x[base + (std::size_t)c] + s;
            }
        }
        return o;
    }

    void backward(const Tensor& x, Tensor &ei) override
    {
        (void)x;   /* 反向只读缓存 (stat/argmax) 与输出梯度 e; 输入 x 与缓存同源 */
        const float inv = 1.0f / (float)CELLS;

        /* dshift_p = Σ_c e[p, c] */
        Tensor dshift((std::size_t)planes, 1);
        dshift.fill(0.0f);
        for (int p = 0; p < planes; p++) {
            const std::size_t base = (std::size_t)p * CELLS;
            float acc = 0.0f;
            for (int c = 0; c < CELLS; c++) {
                acc += e[base + (std::size_t)c];
            }
            dshift[(std::size_t)p] = acc;
        }

        /* proj 的反向: 帧内梯度 + 参数梯度 (w/b), 输入梯度写到 ds */
        proj.e = dshift;
        Tensor ds((std::size_t)sumDim, 1);
        ds.fill(0.0f);
        proj.backward(stat, ds);

        /* dx = e (恒等路) + dmean/90 (均值路) + dmax[argmax] (最大值路) */
        for (int p = 0; p < planes; p++) {
            const std::size_t base = (std::size_t)p * CELLS;
            const float dm = ds[(std::size_t)p] * inv;
            for (int c = 0; c < CELLS; c++) {
                ei[base + (std::size_t)c] += e[base + (std::size_t)c] + dm;
            }
            const int arg = argmax[(std::size_t)p];
            if (arg >= 0 && arg < CELLS) {
                ei[base + (std::size_t)arg] += ds[(std::size_t)(planes + p)];
            }
        }

        o.fill(0.0f);
        e.fill(0.0f);
    }

    void SGD(float lr) override { proj.SGD(lr); }
    void RMSProp(float lr, float rho, float decay, bool clipGrad) override
    {
        proj.RMSProp(lr, rho, decay, clipGrad);
    }
    void Adam(float lr, float alpha, float beta, float alpha_, float beta_,
              float decay, bool clipGrad) override
    {
        proj.Adam(lr, alpha, beta, alpha_, beta_, decay, clipGrad);
    }
    void clamp(float c0, float cn) override { proj.clamp(c0, cn); }

    double gradNorm2() const override { return proj.gradNorm2(); }
    void scaleGrad(float s) override { proj.scaleGrad(s); }

    void copyTo(iLayer* layer) override
    {
        SeqSummaryAdapter *p = dynamic_cast<SeqSummaryAdapter*>(layer);
        if (p == nullptr) {
            return;
        }
        proj.copyTo(&p->proj);
    }

    void softUpdateTo(iLayer* layer, float alpha) override
    {
        SeqSummaryAdapter *p = dynamic_cast<SeqSummaryAdapter*>(layer);
        if (p == nullptr) {
            return;
        }
        proj.softUpdateTo(&p->proj, alpha);
    }

    void write(std::ostream &file) override
    {
        proj.write(file);
    }

    void read(std::istream &file) override
    {
        proj.read(file);
    }
};

} /* namespace RL */

#endif // RL_SEQ_ADAPTER_HPP
