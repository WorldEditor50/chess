#include "lstm.h"
#include "linalg/gemm.h"   /* matmulAcc/matmulNtAcc/matmulTnAcc (v1 的 Tensor::MM::*) */
#include <fstream>

RL::LSTM::LSTM(std::size_t inputDim_,
               std::size_t hiddenDim_,
               std::size_t outputDim_,
               bool trainFlag)
    :inputDim(inputDim_), hiddenDim(hiddenDim_), outputDim(outputDim_)
{
    type = iLayer::LAYER_LSTM;
    wi = Tensor(hiddenDim, inputDim);
    wg = Tensor(hiddenDim, inputDim);
    wf = Tensor(hiddenDim, inputDim);
    wo = Tensor(hiddenDim, inputDim);

    ui = Tensor(hiddenDim, hiddenDim);
    ug = Tensor(hiddenDim, hiddenDim);
    uf = Tensor(hiddenDim, hiddenDim);
    uo = Tensor(hiddenDim, hiddenDim);

    bi = Tensor(hiddenDim, 1);
    bg = Tensor(hiddenDim, 1);
    bf = Tensor(hiddenDim, 1);
    bo = Tensor(hiddenDim, 1);

    w = Tensor(outputDim, hiddenDim);
    b = Tensor(outputDim, 1);

    std::vector<Tensor*> weights = {&wi, &wg, &wf, &wo,
                                 &ui, &ug, &uf, &uo,
                                 &bi, &bg, &bf, &bo,
                                 &w, &b};
    for (std::size_t i = 0; i < weights.size(); i++) {
        RL::uniformRand(*weights[i], -1, 1);
    }
    if (trainFlag == true) {
        g = LSTMParam(inputDim_, hiddenDim_, outputDim_);
        v = LSTMParam(inputDim_, hiddenDim_, outputDim_);
        s = LSTMParam(inputDim_, hiddenDim_, outputDim_);
    }
    h = Tensor(hiddenDim, 1);
    c = Tensor(hiddenDim, 1);
    o = Tensor(outputDim, 1);
}

void RL::LSTM::reset()
{
    h.fill(0.0f);
    c.fill(0.0f);
    cacheX.clear();
    cacheE.clear();
    states.clear();
    return;
}

RL::LSTM::State RL::LSTM::feedForward(const RL::Tensor &x, const RL::Tensor &_h, const RL::Tensor &_c)
{
    /*
                                                         y
                                                         |
                                                        h(t)
                                      c(t)               |
        c(t-1) -->--x-----------------+----------------------->-- c(t)
                    |                 |             |    |
                    |                 |            tanh  |
                    |                 |             |    |
                    |          -------x      -------x-----
                 f  |        i |      | g    | o    |
                    |          |      |      |      |
                 sigmoid    sigmoid  tanh  sigmoid  |
                    |          |      |      |      |
        h(t-1) -->----------------------------      --------->--- h(t)
                    |
                    x(t)

        ft = sigmoid(Wf*xt + Uf*ht-1 + bf);
        it = sigmoid(Wi*xt + Ui*ht-1 + bi);
        gt = tanh(Wg*xt + Ug*ht-1 + bg);
        ot = sigmoid(Wo*xt + Uo*ht-1 + bo);
        ct = ft ⊙ ct-1 + it ⊙ gt
        ht = ot ⊙ tanh(ct)
        yt = linear(W*ht + b)
    */
    State state(hiddenDim, outputDim);
    for (int i = 0; i < wi.shape()[0]; i++) {
        for (int j = 0; j < wi.shape()[1]; j++) {
            state.f[i] += wf.at(i, j) * x[j];
            state.i[i] += wi.at(i, j) * x[j];
            state.g[i] += wg.at(i, j) * x[j];
            state.o[i] += wo.at(i, j) * x[j];
        }
    }
    for (int i = 0; i < ui.shape()[0]; i++) {
        for (int j = 0; j < ui.shape()[1]; j++) {
            state.f[i] += uf.at(i, j) * _h[j];
            state.i[i] += ui.at(i, j) * _h[j];
            state.g[i] += ug.at(i, j) * _h[j];
            state.o[i] += uo.at(i, j) * _h[j];
        }
    }
    for (std::size_t i = 0; i < state.f.numel(); i++) {
        state.f[i] = Sigmoid::f(state.f[i] + bf[i]);
        state.i[i] = Sigmoid::f(state.i[i] + bi[i]);
        state.g[i] =    Tanh::f(state.g[i] + bg[i]);
        state.o[i] = Sigmoid::f(state.o[i] + bo[i]);
        state.c[i] = state.f[i] * _c[i] + state.i[i]*state.g[i];
        state.h[i] = state.o[i] * Tanh::f(state.c[i]);
    }

    for (int i = 0; i < w.shape()[0]; i++) {
        for (int j = 0; j < w.shape()[1]; j++) {
            state.y[i] += w.at(i, j) * state.h[j];
        }
        state.y[i] = Tanh::f(state.y[i] + b[i]);
    }
    return state;
}

RL::Tensor &RL::LSTM::forward(const RL::Tensor &x, bool inference)
{
    State state = feedForward(x, h, c);
    h = state.h;
    c = state.c;
    o = state.y;
    if (inference == false) {
        cacheX.push_back(x);
        states.push_back(state);
    }
    return o;
}

void RL::LSTM::backwardAtTime(int t,
                         const RL::Tensor &x,
                         const RL::Tensor &E,
                         State &delta_)
{
    State delta(hiddenDim, outputDim);
    /* ∂L/∂z_y = E ⊙ tanh'(y): loss gradient w.r.t. pre-activation output */
    Tensor outputError(outputDim, 1);
    for (std::size_t i = 0; i < outputError.numel(); i++) {
        outputError[i] = E[i] * Tanh::df(states[t].y[i]);
    }
    /*
       δh(此处) += Wᵀ·δy 与 += Uᵀ·δ{i,f,g,o} —— 形状是"矩阵ᵀ × 列向量", 也就是 **kikj**。

       这里原来写的是 `kijk` (z += x1ᵀ·x2ᵀ, 收缩维是 x1.shape()[0], 第二操作数按 (j,k)
       取址)。它对**列向量**输入恰好退化成同一个式子 (x2 只有一列时 x2(j,k) 与 x2(k,j)
       都落到 x2[k]), 所以结果一直是对的 —— 但那其实是**越约**用法: kijk 自己的形状
       契约 (x1.shape()[0] == x2.shape()[1]) 在这里不成立 (tensor.hpp 的 Debug 断言会直接
       拒绝这次调用), 而且一旦把输入改成多列 (批量化), kijk 那条会把 x2 当成扁平数组、
       索引越界。改成 kikj 后: 列向量下结果逐位相同 (同一个下标代数), 多列下也是对的;
       顺带走上新加的反向 GEMV 分支 (见 tensor.hpp), 实测这一处比原来快一个量级。
    */
    linalg::matmulTnAcc(delta.h, w, outputError);

    linalg::matmulTnAcc(delta.h, ui, delta_.i);
    linalg::matmulTnAcc(delta.h, uf, delta_.f);
    linalg::matmulTnAcc(delta.h, ug, delta_.g);
    linalg::matmulTnAcc(delta.h, uo, delta_.o);

    /*
        δht = E + δht+1
        δct = δht ⊙ ot ⊙ dtanh(ct) + δct+1 ⊙ ft+1
        δot = δht ⊙ tanh(ct) ⊙ dsigmoid(ot)
        δgt = δct ⊙ it ⊙ dtanh(gt)
        δit = δct ⊙ gt ⊙ dsigmoid(it)
        δft = δct ⊙ ct-1 ⊙ dsigmoid(ft)
    */
    Tensor f_ = t < states.size() - 1 ? states[t + 1].f : Tensor(hiddenDim, 1);
    Tensor _c = t > 0 ? states[t - 1].c : Tensor(hiddenDim, 1);
    for (std::size_t i = 0; i < delta.o.numel(); i++) {
        delta.c[i] = delta.h[i] * states[t].o[i] * Tanh::df(Tanh::f(states[t].c[i])) + delta_.c[i] * f_[i];
        delta.o[i] = delta.h[i] * Tanh::f(states[t].c[i]) * Sigmoid::df(states[t].o[i]);
        delta.g[i] = delta.c[i] * states[t].i[i] * Tanh::df(states[t].g[i]);
        delta.i[i] = delta.c[i] * states[t].g[i] * Sigmoid::df(states[t].i[i]);
        delta.f[i] = delta.c[i] * _c[i] * Sigmoid::df(states[t].f[i]);
    }
    /* gradient */
    for (int i = 0; i < w.shape()[0]; i++) {
        for (int j = 0; j < w.shape()[1]; j++) {
            g.w.at(i, j) += outputError[i] * states[t].h[j];
        }
        g.b[i] += outputError[i];
    }

    linalg::matmulNtAcc(g.wi, delta.i, x);
    linalg::matmulNtAcc(g.wf, delta.f, x);
    linalg::matmulNtAcc(g.wg, delta.g, x);
    linalg::matmulNtAcc(g.wo, delta.o, x);
    Tensor _h = t > 0 ? states[t - 1].h : Tensor(hiddenDim, 1);
    linalg::matmulNtAcc(g.ui, delta.i, _h);
    linalg::matmulNtAcc(g.uf, delta.f, _h);
    linalg::matmulNtAcc(g.ug, delta.g, _h);
    linalg::matmulNtAcc(g.uo, delta.o, _h);

    simdops::add(g.bi.data(), g.bi.data(), delta.i.data(), (std::size_t)g.bi.numel());   /* v1: g.bi += delta.i */
    simdops::add(g.bf.data(), g.bf.data(), delta.f.data(), (std::size_t)g.bf.numel());   /* v1: g.bf += delta.f */
    simdops::add(g.bg.data(), g.bg.data(), delta.g.data(), (std::size_t)g.bg.numel());   /* v1: g.bg += delta.g */
    simdops::add(g.bo.data(), g.bo.data(), delta.o.data(), (std::size_t)g.bo.numel());   /* v1: g.bo += delta.o */
    /* next */
    delta_ = delta;
    return;
}

void RL::LSTM::backward(const std::vector<RL::Tensor> &x, const std::vector<RL::Tensor> &E)
{
    State delta_(hiddenDim, outputDim);
    /* backward through time */
    for (int t = states.size() - 1; t >= 0; t--) {
        backwardAtTime(t, x[t], E[t], delta_);
    }
    states.clear();
    return;
}

void RL::LSTM::cacheError(const RL::Tensor &e)
{
    cacheE.push_back(e);
    return;
}

void RL::LSTM::SGD(float lr)
{   
    backward(cacheX, cacheE);
    cacheX.clear();
    cacheE.clear();

    Optimize::SGD(w, g.w, lr);
    Optimize::SGD(b, g.b, lr);

    Optimize::SGD(wi, g.wi, lr);
    Optimize::SGD(wg, g.wg, lr);
    Optimize::SGD(wf, g.wf, lr);
    Optimize::SGD(wo, g.wo, lr);

    Optimize::SGD(ui, g.ui, lr);
    Optimize::SGD(ug, g.ug, lr);
    Optimize::SGD(uf, g.uf, lr);
    Optimize::SGD(uo, g.uo, lr);

    Optimize::SGD(bi, g.bi, lr);
    Optimize::SGD(bg, g.bg, lr);
    Optimize::SGD(bf, g.bf, lr);
    Optimize::SGD(bo, g.bo, lr);
    g.zero();
    return;
}

void RL::LSTM::RMSProp(float lr, float rho, float decay, bool clipGrad)
{
    backward(cacheX, cacheE);
    cacheX.clear();
    cacheE.clear();
    Optimize::RMSProp(w, s.w, g.w, lr, rho, decay, clipGrad);
    Optimize::RMSProp(b, s.b, g.b, lr, rho, decay, clipGrad);

    Optimize::RMSProp(wi, s.wi, g.wi, lr, rho, decay, clipGrad);
    Optimize::RMSProp(wg, s.wg, g.wg, lr, rho, decay, clipGrad);
    Optimize::RMSProp(wf, s.wf, g.wf, lr, rho, decay, clipGrad);
    Optimize::RMSProp(wo, s.wo, g.wo, lr, rho, decay, clipGrad);

    Optimize::RMSProp(ui, s.ui, g.ui, lr, rho, decay, clipGrad);
    Optimize::RMSProp(ug, s.ug, g.ug, lr, rho, decay, clipGrad);
    Optimize::RMSProp(uf, s.uf, g.uf, lr, rho, decay, clipGrad);
    Optimize::RMSProp(uo, s.uo, g.uo, lr, rho, decay, clipGrad);

    Optimize::RMSProp(bi, s.bi, g.bi, lr, rho, decay, clipGrad);
    Optimize::RMSProp(bg, s.bg, g.bg, lr, rho, decay, clipGrad);
    Optimize::RMSProp(bf, s.bf, g.bf, lr, rho, decay, clipGrad);
    Optimize::RMSProp(bo, s.bo, g.bo, lr, rho, decay, clipGrad);

    g.zero();
    return;
}

void RL::LSTM::Adam(float lr, float alpha, float beta,
                    float alpha_, float beta_,
                    float decay, bool clipGrad)
{
    backward(cacheX, cacheE);
    cacheX.clear();
    cacheE.clear();

    Optimize::Adam(w, s.w, v.w, g.w, alpha_, beta_, lr, alpha, beta, decay);
    Optimize::Adam(b, s.b, v.b, g.b, alpha_, beta_, lr, alpha, beta, decay);

    Optimize::Adam(wi, s.wi, v.wi, g.wi, alpha_, beta_, lr, alpha, beta, decay);
    Optimize::Adam(wg, s.wg, v.wg, g.wg, alpha_, beta_, lr, alpha, beta, decay);
    Optimize::Adam(wf, s.wf, v.wf, g.wf, alpha_, beta_, lr, alpha, beta, decay);
    Optimize::Adam(wo, s.wo, v.wo, g.wo, alpha_, beta_, lr, alpha, beta, decay);

    Optimize::Adam(ui, s.ui, v.ui, g.ui, alpha_, beta_, lr, alpha, beta, decay);
    Optimize::Adam(ug, s.ug, v.ug, g.ug, alpha_, beta_, lr, alpha, beta, decay);
    Optimize::Adam(uf, s.uf, v.uf, g.uf, alpha_, beta_, lr, alpha, beta, decay);
    Optimize::Adam(uo, s.uo, v.uo, g.uo, alpha_, beta_, lr, alpha, beta, decay);

    Optimize::Adam(bi, s.bi, v.bi, g.bi, alpha_, beta_, lr, alpha, beta, decay);
    Optimize::Adam(bg, s.bg, v.bg, g.bg, alpha_, beta_, lr, alpha, beta, decay);
    Optimize::Adam(bf, s.bf, v.bf, g.bf, alpha_, beta_, lr, alpha, beta, decay);
    Optimize::Adam(bo, s.bo, v.bo, g.bo, alpha_, beta_, lr, alpha, beta, decay);
    g.zero();
    return;
}

void RL::LSTM::clamp(float c0, float cn)
{
    Optimize::clamp(w, c0, cn);
    Optimize::clamp(b, c0, cn);

    Optimize::clamp(wi, c0, cn);
    Optimize::clamp(wg, c0, cn);
    Optimize::clamp(wf, c0, cn);
    Optimize::clamp(wo, c0, cn);

    Optimize::clamp(ui, c0, cn);
    Optimize::clamp(ug, c0, cn);
    Optimize::clamp(uf, c0, cn);
    Optimize::clamp(uo, c0, cn);

    Optimize::clamp(bi, c0, cn);
    Optimize::clamp(bg, c0, cn);
    Optimize::clamp(bf, c0, cn);
    Optimize::clamp(bo, c0, cn);
    return;
}

void RL::LSTM::copyTo(iLayer *layer)
{
    LSTM &dst = *static_cast<LSTM*>(layer);
    dst.wi = wi;
    dst.wg = wg;
    dst.wf = wf;
    dst.wo = wo;

    dst.ui = ui;
    dst.ug = ug;
    dst.uf = uf;
    dst.uo = uo;

    dst.bi = bi;
    dst.bg = bg;
    dst.bf = bf;
    dst.bo = bo;

    dst.w = w;
    dst.b = b;
    return;
}

void RL::LSTM::softUpdateTo(iLayer *layer, float rho)
{
    LSTM &dst = *static_cast<LSTM*>(layer);
    RL::lerp(dst.wi, wi, rho);
    RL::lerp(dst.wg, wg, rho);
    RL::lerp(dst.wf, wf, rho);
    RL::lerp(dst.wo, wo, rho);
    RL::lerp(dst.ui, ui, rho);
    RL::lerp(dst.ug, ug, rho);
    RL::lerp(dst.uf, uf, rho);
    RL::lerp(dst.uo, uo, rho);
    RL::lerp(dst.bi, bi, rho);
    RL::lerp(dst.bg, bg, rho);
    RL::lerp(dst.bf, bf, rho);
    RL::lerp(dst.bo, bo, rho);
    RL::lerp(dst.w, w, rho);
    RL::lerp(dst.b, b, rho);
    return;
}

void RL::LSTM::write(std::ostream &file)
{
    /* input gate */
    file<<tensorToString(wi)<<std::endl;
    file<<tensorToString(ui)<<std::endl;
    file<<tensorToString(bi)<<std::endl;
    /* generate */
    file<<tensorToString(wg)<<std::endl;
    file<<tensorToString(ug)<<std::endl;
    file<<tensorToString(bg)<<std::endl;
    /* forget gate */
    file<<tensorToString(wf)<<std::endl;
    file<<tensorToString(uf)<<std::endl;
    file<<tensorToString(bf)<<std::endl;
    /* output gate */
    file<<tensorToString(wo)<<std::endl;
    file<<tensorToString(uo)<<std::endl;
    file<<tensorToString(bo)<<std::endl;
    /* predict */
    file<<tensorToString(w)<<std::endl;
    file<<tensorToString(b)<<std::endl;
    return;
}

void RL::LSTM::read(std::istream &file)
{
    auto parse = [](std::istream &file, Tensor &w, Tensor &u, Tensor &b)->void
    {
        std::string ws;
        std::getline(file, ws);
        w = tensorFromString(ws);
        std::string us;
        std::getline(file, us);
        u = tensorFromString(us);
        std::string bs;
        std::getline(file, bs);
        b = tensorFromString(bs);
    };
    /* input gate */
    parse(file, wi, ui, bi);
    /* generate */
    parse(file, wg, ug, bg);
    /* forget gate */
    parse(file, wf, uf, bf);
    /* output gate */
    parse(file, wo, uo, bo);
    /* predict */
    {
        std::string ws;
        std::getline(file, ws);
        w = tensorFromString(ws);
        std::string bs;
        std::getline(file, bs);
        b = tensorFromString(bs);
    }
    return;
}

void RL::LSTM::test()
{
    LSTM lstm(2, 8, 1, true);
    auto zeta = [](float x, float y) -> float {
        return std::sin(x*x + y*y);
    };
    std::uniform_real_distribution<float> uniform(-1, 1);
    std::vector<Tensor> data;
    std::vector<Tensor> target;
    for (int i = 0; i < 200; i++) {
        for (int j = 0; j < 200; j++) {
            Tensor p(2, 1);
            float z = zeta(i, j);
            p[0] = i;
            p[1] = j;
            Tensor q(1, 1);
            q[0] = z;
            data.push_back(p);
            target.push_back(q);
        }
    }
    std::uniform_int_distribution<int> selectIndex(0, data.size() - 1);
    for (int i = 0; i < 1000; i++) {
        lstm.reset();
        for (int j = 0; j < 16; j++) {
            int k = selectIndex(Random::engine);
            Tensor& out = lstm.forward(data[k]);
            lstm.cacheError(Loss::MSE::df(out, target[k]));
        }
        lstm.RMSProp(0.9, 1e-3, 0, true);
    }
    lstm.reset();
    for (int i = 0; i < 10; i++) {
        for (int j = 0; j < 10; j++) {
            Tensor p(2, 1);
            float z = zeta(i, j);
            p[0] = i;
            p[1] = j;
            auto s = lstm.forward(p);
            std::cout<<"x = "<<i<<" y = "<<j<<" z = "<<z<<"  predict: "
                    <<s[0]<<" error:"<<s[0] - z<<std::endl;
        }
    }
    return;
}
