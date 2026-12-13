#ifndef TRANSFORMER_HPP
#define TRANSFORMER_HPP
#include "attention.hpp"
#include "layer.h"
#include "ilayer.h"

namespace RL {

/*
    TransformerBlock<NumHeads, d_ff> — Standard Pre-LN Transformer Block

    Architecture (Pre-LN):
        x_norm1 = LayerNorm(x)
        attn_out = MultiHeadAttention<NumHeads>(x_norm1)
        x_res1 = x + attn_out                      # Residual 1

        x_norm2 = LayerNorm(x_res1)
        ffn_hidden = GeLU(W_up · x_norm2 + b_up)  # FFN Up (d_model → d_ff)
        ffn_out = W_down · ffn_hidden + b_down     # FFN Down (d_ff → d_model)
        o = x_res1 + ffn_out                        # Residual 2

    Key design points:
        - Pre-LayerNorm (more stable than Post-LN)
        - GeLU activation in FFN
        - Standard output projection Wo in MHA
        - All operations are element-wise residual connections

    Type registration: LAYER_TRANSFORMERBLOCK

    [2026-09 dev-sacmoetb] 第三个模板参数 `HonorHeads` 直接透给 MultiHeadAttention:
    false (默认) = 老的"从 NumHeads 往下找最大整除因子"口径; true = 按请求的 head 数
    切分 (允许头没铺满 d_model)。为什么 SACAZAgent 的 TB 专家必须开它, 见 attention.hpp
    里 MultiHeadAttention 的类头注释 (d_model=1263=3x421 把 15 头静默降成 3 头, 贵 3 倍
    且 80% 的 head 张量是死的)。
*/
template<int NumHeads, int d_ff = 0, bool HonorHeads = false>
class TransformerBlock : public iLayer
{
public:
    struct NormGrad {
        Tensor gamma;
        Tensor beta;
        NormGrad(){}
        void zero() { gamma.fill(0.0f); beta.fill(0.0f); }
    };

    int d_model;             // model dimension
    int d_ff_;               // FFN hidden dimension (defaults to 4*d_model)

    /* LayerNorm 1 (pre-attention) parameters */
    Tensor gamma1;           // scale (d_model × 1)
    Tensor beta1;            // shift (d_model × 1)
    NormGrad g1, v1, m1;

    /* Multi-Head Attention */
    MultiHeadAttention<NumHeads, HonorHeads> attn;

    /* LayerNorm 2 (pre-FFN) parameters */
    Tensor gamma2;           // scale (d_model × 1)
    Tensor beta2;            // shift (d_model × 1)
    NormGrad g2, v2, m2;

    /* FFN layers */
    Layer<Gelu> ffn_up;      // d_model → d_ff
    Layer<Linear> ffn_down;  // d_ff → d_model

    /* Cached intermediate values for backward */
    //Tensor x_orig;           // original input x
    Tensor x_norm1;          // normalized x (pre-attention norm)
    float mu1, sig1;         // mean + std for norm1
    Tensor x_res1;           // after residual 1: x + attn_out
    Tensor x_norm2;          // normalized x_res1 (pre-FFN norm)
    float mu2, sig2;         // mean + std for norm2
    Tensor ffn_hidden;       // GeLU activation output of ffn_up

public:
    TransformerBlock() {}
    virtual ~TransformerBlock() {}

    static std::shared_ptr<TransformerBlock> _(
        int d_model_, bool withGrad)
    {
        return std::make_shared<TransformerBlock>(d_model_, withGrad);
    }

    explicit TransformerBlock(int d_model_, bool withGrad)
        : d_model(d_model_)
    {
        type = LAYER_TRANSFORMERBLOCK;
        d_ff_ = (d_ff > 0) ? d_ff : 4 * d_model;

        /* LayerNorm parameters */
        gamma1 = Tensor(d_model, 1);
        beta1  = Tensor(d_model, 1);
        Random::uniform(gamma1, 0.9, 1.1);
        Random::uniform(beta1, -0.1, 0.1);

        gamma2 = Tensor(d_model, 1);
        beta2  = Tensor(d_model, 1);
        Random::uniform(gamma2, 0.9, 1.1);
        Random::uniform(beta2, -0.1, 0.1);

        /* Multi-Head Attention */
        attn = MultiHeadAttention<NumHeads, HonorHeads>(d_model, d_model, withGrad);

        /* FFN layers */
        ffn_up   = Layer<Gelu>(d_model, d_ff_, true, withGrad);
        ffn_down = Layer<Linear>(d_ff_, d_model, true, withGrad);

        /* Output and error */
        o = Tensor(d_model, 1);
        e = Tensor(d_model, 1);

        /* Cached intermediates */
        //x_orig    = Tensor(d_model, 1);
        x_norm1   = Tensor(d_model, 1);
        x_res1    = Tensor(d_model, 1);
        x_norm2   = Tensor(d_model, 1);
        ffn_hidden = Tensor(d_ff_, 1);

        /* Gradient tensors */
        if (withGrad) {
            g1.gamma = Tensor(d_model, 1);
            g1.beta  = Tensor(d_model, 1);
            v1.gamma = Tensor(d_model, 1);
            v1.beta  = Tensor(d_model, 1);
            m1.gamma = Tensor(d_model, 1);
            m1.beta  = Tensor(d_model, 1);

            g2.gamma = Tensor(d_model, 1);
            g2.beta  = Tensor(d_model, 1);
            v2.gamma = Tensor(d_model, 1);
            v2.beta  = Tensor(d_model, 1);
            m2.gamma = Tensor(d_model, 1);
            m2.beta  = Tensor(d_model, 1);

            /* ⚠ 同 moe.hpp 的说明：这 6 份是**累加**目标（`g2.gamma[i] +=`、
               `g1.gamma[i] +=`，以及 RMSProp/Adam 的就地更新），v1 的 `Tensor(n,1)`
               零填充保证了初值 0，rlcore 的 `Tensor(shape)` 不填充（陷阱 A）。 */
            g1.zero(); v1.zero(); m1.zero();
            g2.zero(); v2.zero(); m2.zero();
        }
    }

    /* ==================== Forward ==================== */

    /*
        参数量 (只读诊断): 注意力 + 两处 LayerNorm 的 gamma/beta + FFN。
        实现它是为了让 `MOE::paramCount()` 这类上层统计不再少算一大块 ——
        以前默认返回 0, 于是 `Net::paramCount()` 对 MOE/TransformerBlock 主干报 0。
    */
    long long paramCount() const override
    {
        return attn.paramCount()
             + (long long)gamma1.numel() + (long long)beta1.numel()
             + (long long)gamma2.numel() + (long long)beta2.numel()
             + ffn_up.paramCount() + ffn_down.paramCount();
    }

    /*
       参数三分法 (见 ilayer.h 的 paramBreakdown)。实测 d_model=1710/d_ff=360:
         注意力 (3·d² qkv + d² wo) = 11,696,400  → 90.4%
         FFN    (2·d·d_ff + bias)   =  1,233,270  →  9.5%
         LN     (4·d)               =      6,840  →  0.05%
       三个数加起来 == paramCount() (由 test_ppomcts 的断言钉住, 免得以后加层忘了改这里)。
    */
    void paramBreakdown(long long &attnOut, long long &ffnOut, long long &lnOut) const override
    {
        const long long d = (long long)d_model;
        attnOut = 4 * d * d;   /* 与头数无关: 无论怎么切 d_k, 3 份 qkv + 1 份 wo 都是 4d² */
        ffnOut  = ffn_up.paramCount() + ffn_down.paramCount();
        lnOut   = (long long)gamma1.numel() + (long long)beta1.numel()
                + (long long)gamma2.numel() + (long long)beta2.numel();
    }

    /* iLayer 的通用自检读数: 往下委派给 MHA (见 ilayer.h) */
    int attnHeadsRequested() const override { return attn.attnHeadsRequested(); }
    int attnHeadsUsed() const override { return attn.attnHeadsUsed(); }
    int attnHeadDim() const override { return attn.attnHeadDim(); }
    int attnHeadsAllocated() const override { return attn.attnHeadsAllocated(); }
    long long attnElements() const override { return attn.attnElements(); }

    Tensor& forward(const Tensor& x, bool inference=false) override
    {
        /* Save original input for backward */
        //x_orig = x;

        /* LayerNorm 1: x_norm1 = gamma1 * (x - mu1) / sig1 + beta1 */
        mu1 = linalg::mean(x);
        float var1 = simdops::variance(x.data(), mu1, (std::size_t)x.numel());
        sig1 = std::sqrt(var1 + 1e-9f);
        for (int i = 0; i < d_model; i++) {
            x_norm1[i] = gamma1[i] * (x[i] - mu1) / sig1 + beta1[i];
        }

        /* Multi-Head Attention */
        Tensor &attn_out = attn.forward(x_norm1, inference);

        /* Residual 1: x_res1 = x + attn_out */
        for (int i = 0; i < d_model; i++) {
            x_res1[i] = x[i] + attn_out[i];
        }

        /* LayerNorm 2: x_norm2 = gamma2 * (x_res1 - mu2) / sig2 + beta2 */
        mu2 = linalg::mean(x_res1);
        float var2 = simdops::variance(x_res1.data(), mu2, (std::size_t)x_res1.numel());
        sig2 = std::sqrt(var2 + 1e-9f);
        for (int i = 0; i < d_model; i++) {
            x_norm2[i] = gamma2[i] * (x_res1[i] - mu2) / sig2 + beta2[i];
        }

        /* FFN Up: ffn_hidden = GeLU(W_up · x_norm2 + b_up) */
        ffn_up.forward(x_norm2, inference);
        ffn_hidden = ffn_up.o;  // cache the GeLU output

        /* FFN Down: ffn_out = W_down · ffn_hidden + b_down */
        ffn_down.forward(ffn_hidden, inference);
        Tensor &ffn_out = ffn_down.o;

        /* Residual 2: o = x_res1 + ffn_out */
        for (int i = 0; i < d_model; i++) {
            o[i] = x_res1[i] + ffn_out[i];
        }

        return o;
    }

    /* ==================== Backward ==================== */

    /*
        Unified backward pass for TransformerBlock.

        Gradient flow (Pre-LN Transformer):

            o = x_res1 + ffn_out                            (Residual 2)
            ffn_out = W_down · GeLU(W_up · x_norm2 + b_up) + b_down   (FFN)
            x_norm2 = LayerNorm(x_res1, gamma2, beta2)      (LN 2)
            x_res1 = x_orig + attn_out                      (Residual 1)
            attn_out = Wo · concat(heads(x_norm1))          (MHA)
            x_norm1 = LayerNorm(x_orig, gamma1, beta1)      (LN 1)

        Given e = ∂L/∂o:
          Step 1: Residual 2: d_x_res1 = e
          Step 2: FFN backward via Layer::backward (computes param grads + d_x_norm2)
          Step 3: LN2 backward: accumulates d_x_res1
          Step 4: MHA backward via MultiHeadAttention::backward (computes param grads + d_x_norm1)
          Step 5: LN1 backward: accumulates into ei
    */
    void backward(const Tensor& x, Tensor &ei) override
    {
        float inv_N = 1.0f / d_model;

        /* === Step 1: Residual 2 — dL/d_x_res1 starts as e === */
        Tensor d_x_res1 = e.clone();  /* ⚠ 原注释写的就是 shallow copy —— v1 的拷贝构造是深拷贝，v2 只共享 Storage（陷阱 B） */

        /* === Step 2: FFN backward (via Layer::backward for param grads) === */
        /* ffn_down (Layer<Linear>): d_ffn_hidden = W_down^T · e */
        Tensor d_hidden(d_ff_, 1);
        d_hidden.fill(0.0f);
        ffn_down.e = e;
        ffn_down.backward(ffn_hidden, d_hidden);
        /* d_hidden now = W_down^T · e (Linear, no activation derivative) */

        /* ffn_up (Layer<Gelu>): applies Gelu derivative internally */
        Tensor d_x_norm2(d_model, 1);
        d_x_norm2.fill(0.0f);
        ffn_up.e = d_hidden;
        ffn_up.backward(x_norm2, d_x_norm2);
        /* d_x_norm2 now = W_up^T · [Gelu'(pre_act) · W_down^T · e] */

        /* === Step 3: LayerNorm 2 backward (accumulates into d_x_res1) === */
        {
            float inv_sig2 = 1.0f / sig2;
            float sum_dy = 0, sum_dy_dx = 0;
            for (int i = 0; i < d_model; i++) {
                float x_hat = (x_res1[i] - mu2) * inv_sig2;
                sum_dy    += d_x_norm2[i];
                sum_dy_dx += d_x_norm2[i] * x_hat;
            }
            float mean_dy     = sum_dy * inv_N;
            float mean_dy_dx  = sum_dy_dx * inv_N;
            for (int i = 0; i < d_model; i++) {
                float x_hat = (x_res1[i] - mu2) * inv_sig2;
                d_x_res1[i] += gamma2[i] * inv_sig2
                               * (d_x_norm2[i] - mean_dy - x_hat * mean_dy_dx);
            }

            /* Gamma2, Beta2 parameter gradients */
            for (int i = 0; i < d_model; i++) {
                float x_hat = (x_res1[i] - mu2) * inv_sig2;
                g2.gamma[i] += d_x_norm2[i] * x_hat;
                g2.beta[i]  += d_x_norm2[i];
            }
        }

        /* === Step 4: MHA backward (delegate to MultiHeadAttention::backward) === */
        /*
            x_res1 = x_orig + attn_out, so dL/d_attn_out = d_x_res1.
            attn.backward correctly uses e (which we set to d_x_res1) to:
              - Compute da = Wo^T · d_x_res1 and distribute to heads
              - Backprop each head's ScaledDotProduct into d_x_norm1
              - Compute g.wo += d_x_res1 · a^T
        */
        Tensor d_x_norm1(d_model, 1);
        d_x_norm1.fill(0.0f);
        /*
           ⚠ 必须 clone: `MultiHeadAttention::backward` 末尾会 `e.fill(0.0f)`
           （它按"用完即清"的协议写）。v1 的 `attn.e = d_x_res1` 是**深拷贝**，
           v2 的赋值只共享 Storage ⇒ MHA 反向一结束 `d_x_res1` 就被清零，
           Step 5 里 `ei[i] += d_x_res1[i]` 这条**残差恒等路**于是恒为 0 ——
           TransformerBlock 传给上一层的梯度丢了一整项。
           实测（台账 G20）：`test_grad` B 节（MOE<16,16>+TB）的门控梯度
           与中心差分相对误差最大 **1.7**（16 个专家 8%~166%，符号也翻），
           而同一份代码在 `bench_gate_moe`（MLP 专家、top-2）里只差 1e-3
           —— 差别正是"专家是 TB（有残差、会把 e 清零）"。
        */
        attn.e = d_x_res1.clone();   // ∂L/∂attn_out = d_x_res1
        attn.backward(x_norm1, d_x_norm1);
        attn.a.fill(0.0f);        // clear cached head outputs

        /* === Step 5: LayerNorm 1 backward + accumulate to ei === */
        /*
            d_x_res1 also contains the residual path gradient.
            LN1 backward computes: dL/d_x_orig += gamma1/sig1 · (d_x_norm1 - mean - x_hat·mean_dx)
            Total: ei += d_x_res1 (residual) + LN1(d_x_norm1)
        */
        {
            float inv_sig1 = 1.0f / sig1;
            float sum_dy = 0, sum_dy_dx = 0;
            for (int i = 0; i < d_model; i++) {
                float x_hat = (x[i] - mu1) * inv_sig1;
                sum_dy    += d_x_norm1[i];
                sum_dy_dx += d_x_norm1[i] * x_hat;
            }
            float mean_dy    = sum_dy * inv_N;
            float mean_dy_dx = sum_dy_dx * inv_N;
            for (int i = 0; i < d_model; i++) {
                float x_hat = (x[i] - mu1) * inv_sig1;
                ei[i] += d_x_res1[i];  // residual path
                ei[i] += gamma1[i] * inv_sig1
                         * (d_x_norm1[i] - mean_dy - x_hat * mean_dy_dx);  // LN path
            }

            /* Gamma1, Beta1 parameter gradients */
            for (int i = 0; i < d_model; i++) {
                float x_hat = (x[i] - mu1) * inv_sig1;
                g1.gamma[i] += d_x_norm1[i] * x_hat;
                g1.beta[i]  += d_x_norm1[i];
            }
        }

        /* Reset all cached intermediate values */
        o.fill(0.0f);
        e.fill(0.0f);
        x_norm1.fill(0.0f);
        x_res1.fill(0.0f);
        x_norm2.fill(0.0f);
        ffn_hidden.fill(0.0f);
        return;
    }

    /* ==================== Optimizers ==================== */

    void SGD(float lr) override
    {
        Optimize::SGD(gamma1, g1.gamma, lr);
        Optimize::SGD(beta1,  g1.beta,  lr);
        Optimize::SGD(gamma2, g2.gamma, lr);
        Optimize::SGD(beta2,  g2.beta,  lr);
        attn.SGD(lr);
        ffn_up.SGD(lr);
        ffn_down.SGD(lr);
        g1.zero(); g2.zero();
        return;
    }

    void RMSProp(float lr, float rho, float decay, bool clipGrad) override
    {
        Optimize::RMSProp(gamma1, v1.gamma, g1.gamma, lr, rho, decay, clipGrad);
        Optimize::RMSProp(beta1,  v1.beta,  g1.beta,  lr, rho, decay, clipGrad);
        Optimize::RMSProp(gamma2, v2.gamma, g2.gamma, lr, rho, decay, clipGrad);
        Optimize::RMSProp(beta2,  v2.beta,  g2.beta,  lr, rho, decay, clipGrad);
        attn.RMSProp(lr, rho, decay, clipGrad);
        ffn_up.RMSProp(lr, rho, decay, clipGrad);
        ffn_down.RMSProp(lr, rho, decay, clipGrad);
        g1.zero(); g2.zero();
        return;
    }

    /*
       梯度范数² / 梯度缩放 (全局裁剪; 见 ilayer.h 的同名虚函数)。
       注意它把**两条相差 3 个数量级**的支路一起报出来 (实测 d_model=1710:
       `ffn_up≈3.5` vs `wq≈7e-4`) —— 这正是"按范数归一化会把最重要的信息抹掉"
       那件事的读数来源 (见 rl/optimize.h 的 GradClipMode)。
    */
    /*
       [2026-12] 延迟权重梯度：转发给本块的 MHA（`deferDWGrad()` 打开时才有内容）。
       见 `attention.hpp` 顶部那段说明与 `rlcore/docs/gemm_n1_fastpath_2026_12.md` §3.2e。
    */
    void flushDeferredGrad() override { attn.flushDeferredGrad(); }

    double gradNorm2() const override
    {
        return gradNorm2Of(g1.gamma) + gradNorm2Of(g1.beta)
             + gradNorm2Of(g2.gamma) + gradNorm2Of(g2.beta)
             + attn.gradNorm2()
             + ffn_up.gradNorm2() + ffn_down.gradNorm2();
    }
    void scaleGrad(float s) override
    {
        scaleTensorGrad(g1.gamma, s);
        scaleTensorGrad(g1.beta, s);
        scaleTensorGrad(g2.gamma, s);
        scaleTensorGrad(g2.beta, s);
        attn.scaleGrad(s);
        ffn_up.scaleGrad(s);
        ffn_down.scaleGrad(s);
    }

    void Adam(float lr, float alpha, float beta,
              float alpha_, float beta_,
              float decay, bool clipGrad) override
    {
        Optimize::Adam(gamma1, v1.gamma, m1.gamma, g1.gamma,
                       alpha_, beta_, lr, alpha, beta, decay, clipGrad);
        Optimize::Adam(beta1,  v1.beta,  m1.beta,  g1.beta,
                       alpha_, beta_, lr, alpha, beta, decay, clipGrad);
        Optimize::Adam(gamma2, v2.gamma, m2.gamma, g2.gamma,
                       alpha_, beta_, lr, alpha, beta, decay, clipGrad);
        Optimize::Adam(beta2,  v2.beta,  m2.beta,  g2.beta,
                       alpha_, beta_, lr, alpha, beta, decay, clipGrad);
        attn.Adam(lr, alpha, beta, alpha_, beta_, decay, clipGrad);
        ffn_up.Adam(lr, alpha, beta, alpha_, beta_, decay, clipGrad);
        ffn_down.Adam(lr, alpha, beta, alpha_, beta_, decay, clipGrad);
        g1.zero(); g2.zero();
        return;
    }

    void clamp(float c0, float cn) override
    {
        Optimize::clamp(gamma1, c0, cn);
        Optimize::clamp(beta1,  c0, cn);
        Optimize::clamp(gamma2, c0, cn);
        Optimize::clamp(beta2,  c0, cn);
        attn.clamp(c0, cn);
        ffn_up.clamp(c0, cn);
        ffn_down.clamp(c0, cn);
        return;
    }

    void copyTo(iLayer* layer) override
    {
        TransformerBlock *p = static_cast<TransformerBlock*>(layer);
        linalg::copyTo(p->gamma1, gamma1);  linalg::copyTo(p->beta1, beta1);
        linalg::copyTo(p->gamma2, gamma2);  linalg::copyTo(p->beta2, beta2);
        attn.copyTo(&p->attn);
        ffn_up.copyTo(&p->ffn_up);
        ffn_down.copyTo(&p->ffn_down);
        return;
    }

    void softUpdateTo(iLayer* layer, float alpha) override
    {
        TransformerBlock *p = static_cast<TransformerBlock*>(layer);
        lerp(p->gamma1, gamma1, alpha);
        lerp(p->beta1,  beta1,  alpha);
        lerp(p->gamma2, gamma2, alpha);
        lerp(p->beta2,  beta2,  alpha);
        attn.softUpdateTo(&p->attn, alpha);
        ffn_up.softUpdateTo(&p->ffn_up, alpha);
        ffn_down.softUpdateTo(&p->ffn_down, alpha);
        return;
    }

    void write(std::ostream &file) override
    {
        file << tensorToString(gamma1) << std::endl;
        file << tensorToString(beta1)  << std::endl;
        file << tensorToString(gamma2) << std::endl;
        file << tensorToString(beta2)  << std::endl;
        attn.write(file);
        ffn_up.write(file);
        ffn_down.write(file);
        return;
    }

    void read(std::istream &file) override
    {
        std::string s;
        std::getline(file, s); gamma1 = tensorFromString(s);
        std::getline(file, s); beta1  = tensorFromString(s);
        std::getline(file, s); gamma2 = tensorFromString(s);
        std::getline(file, s); beta2  = tensorFromString(s);
        attn.read(file);
        ffn_up.read(file);
        ffn_down.read(file);
        return;
    }
};

}
#endif // TRANSFORMER_HPP
