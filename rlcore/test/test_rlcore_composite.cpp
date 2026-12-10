/*
 * ============================================================================
 *  test_rlcore_composite.cpp - 骨干组装类 + `nn/nn_net`（D2' 迁移的回归对拍）
 * ============================================================================
 *
 *  D2' 把国际象棋的三种骨干（MLP / Transformer / MoE）从 `nn/legacy` 迁到
 *  `layers/composite/`，并让 `nn::INet` 变成"配置 -> 组装"的适配层。legacy 随后被
 *  删除（台账 C8），所以对拍不能再去 link 它 —— 夹具在**删除之前**从 legacy 生成并
 *  提交在 `test/data/`：
 *
 *      golden_<name>.dat  legacy `INet::save()` 的**二进制检查点**（旧格式）
 *      golden_<name>.txt  输入 feat/aux + 期望的 policy/value/promo/L_aux/路由直方图
 *
 *  于是本文件同时守住三件事：
 *    1. **旧 checkpoint 能读**（`INet::load` 的二进制格式逐字节兼容）
 *    2. **前向与旧实现一致**（夹具就是旧实现的输出；policy rel ≤ 2e-4 的容差）
 *    3. **反向正确**（对中心差分；旧实现的序列骨干反向本身有偏差，见台账 E9，
 *       所以梯度闸门**不能**拿旧实现当参考）
 *
 *  再加一条反例闸门：搅动一个权重后前向必须明显不等（证明闸门不是恒真）。
 * ============================================================================
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "data/tensor.h"
#include "layers/composite/policy_value.h"
#include "layers/composite/seq_policy_value.h"
#include "nn/nn_net.h"

using RL::Tensor;
using RL::layers::PolicyValueOut;
namespace layers = RL::layers;   /* 测试里统一用短名 */

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond)                                                             \
    do {                                                                        \
        if (cond) {                                                             \
            ++g_pass;                                                           \
        } else {                                                                \
            ++g_fail;                                                           \
            std::printf("  [FAIL] %s:%d  %s\n", __FILE__, __LINE__, #cond);      \
        }                                                                       \
    } while (0)

static std::string g_dataDir =
#ifdef RLCORE_SOURCE_DIR
    std::string(RLCORE_SOURCE_DIR) + "/test/data";
#else
    "test/data";
#endif

/* ---------------- 夹具读取 ---------------- */
struct Golden
{
    RL::nn::NetConfig cfg;
    size_t paramCount = 0;
    std::vector<float> feat, aux, policy, promo;
    float value = 0.0f;
    float moeAuxLoss = 0.0f;
    std::vector<int> routing;
    std::string datPath;
};

static bool loadGolden(const std::string &name, Golden &g)
{
    std::ifstream f(g_dataDir + "/golden_" + name + ".txt");
    if (!f) {
        std::printf("  [FAIL] 读不到夹具 %s/golden_%s.txt（工作目录要对：由 ctest 从 build 目录跑）\n",
                    g_dataDir.c_str(), name.c_str());
        return false;
    }
    std::string line;
    while (std::getline(f, line)) {
        std::istringstream is(line);
        std::string key;
        is >> key;
        if (key == "stateDim") { is >> g.cfg.stateDim; }
        else if (key == "auxDim") { is >> g.cfg.auxDim; }
        else if (key == "actionDim") { is >> g.cfg.actionDim; }
        else if (key == "boardSquares") { is >> g.cfg.boardSquares; }
        else if (key == "dim") { is >> g.cfg.dim; }
        else if (key == "layers") { is >> g.cfg.layers; }
        else if (key == "heads") { is >> g.cfg.heads; }
        else if (key == "ffnHidden") { is >> g.cfg.ffnHidden; }
        else if (key == "experts") { is >> g.cfg.experts; }
        else if (key == "topK") { is >> g.cfg.topK; }
        else if (key == "hidden") { is >> g.cfg.hidden; }
        else if (key == "usePromoHead") { int v = 1; is >> v; g.cfg.usePromoHead = (v != 0); }
        else if (key == "paramCount") { is >> g.paramCount; }
        else if (key == "value") { is >> g.value; }
        else if (key == "moeAuxLoss") { is >> g.moeAuxLoss; }
        else {
            std::vector<float> *dst = nullptr;
            if (key == "feat") { dst = &g.feat; }
            else if (key == "aux") { dst = &g.aux; }
            else if (key == "policy") { dst = &g.policy; }
            else if (key == "promo") { dst = &g.promo; }
            else if (key == "routing") {
                int v = 0;
                while (is >> v) { g.routing.push_back(v); }
                continue;
            }
            if (dst != nullptr) {
                float v = 0.0f;
                while (is >> v) { dst->push_back(v); }
            }
        }
    }
    g.datPath = g_dataDir + "/golden_" + name + ".dat";
    return true;
}

struct DiffReport
{
    double worstAbs = 0.0, worstRel = 0.0;
    int64_t idx = -1;
    double a = 0.0, b = 0.0;
};

static DiffReport diffOf(const float *a, const float *b, int64_t n)
{
    DiffReport r;
    for (int64_t i = 0; i < n; ++i) {
        const double av = (double)a[i], bv = (double)b[i];
        const double absd = std::fabs(av - bv);
        const double denom = std::fabs(bv) > 1.0 ? std::fabs(bv) : 1.0;
        const double rel = absd / denom;
        if (absd > r.worstAbs) {
            r.worstAbs = absd;
            r.worstRel = rel;
            r.idx = i;
            r.a = av;
            r.b = bv;
        }
    }
    return r;
}

static bool reportCompare(const char *what, const float *a, const float *b, int64_t n,
                          double relTol)
{
    const DiffReport r = diffOf(a, b, n);
    const bool ok = (r.worstRel <= relTol);
    std::printf("  [%s] %-34s 最坏点 idx=%lld 新=%.9g 旧=%.9g (abs=%.3e rel=%.3e tol=%.0e)\n",
                ok ? "ok" : "FAIL", what, (long long)r.idx, r.a, r.b, r.worstAbs, r.worstRel,
                relTol);
    return ok;
}

/* 对 composite 层做中心差分（L = 0.5·Σy²）：按**扁平下标**逐项对拍，抽查 stride 个元素。
   `skips` = 必须跳过的区间；`only` 非空时**只**采这些区间（MoE 需要：路由是离散的，
   任何"能影响门控输入"的参数（attention / LN）在微扰下都可能翻转路由 ⇒ 差分不成立，
   只有"专家权重 + 尾部头"这些不进 router 的参数能安全做 FD）。 */
static double fdWorstFlat(layers::iPolicyValueNet &net, const Tensor &x, int stride,
                          std::vector<std::pair<int64_t, int64_t>> skips = {},
                          std::vector<std::pair<int64_t, int64_t>> only = {})
{
    net.zeroGrad();
    const PolicyValueOut y0 = net.forward(x);
    Tensor dP = y0.policy.clone();
    Tensor dV = y0.value.clone();
    Tensor dPr = y0.promo.valid() ? y0.promo.clone() : Tensor();
    net.backward(dP, dV, dPr);
    std::vector<float> ana((std::size_t)layers::flatParamCount(net.params()), 0.0f);
    layers::flattenParamsInto(net.grads(), ana.data());   /* ⚠ 是 grads 不是 params */

    const double eps = 1e-3;
    auto loss = [&](layers::iPolicyValueNet &n) {
        const PolicyValueOut o = n.forward(x);
        double s = 0.0;
        for (int64_t i = 0; i < o.policy.numel(); ++i) {
            s += 0.5 * (double)o.policy.flat()[i] * (double)o.policy.flat()[i];
        }
        s += 0.5 * (double)o.value.flat()[0] * (double)o.value.flat()[0];
        if (o.promo.valid()) {
            for (int64_t i = 0; i < o.promo.numel(); ++i) {
                s += 0.5 * (double)o.promo.flat()[i] * (double)o.promo.flat()[i];
            }
        }
        return s;
    };
    std::vector<Tensor *> ps = net.params();
    double worst = 0.0;
    std::size_t flat = 0;
    for (Tensor *p : ps) {
        for (int64_t k = 0; k < p->numel(); ++k, ++flat) {
            if (stride > 1 && ((int64_t)flat % stride) != 0) { continue; }
            bool skip = false;
            for (const auto &r : skips) {
                if ((int64_t)flat >= r.first && (int64_t)flat < r.second) { skip = true; break; }
            }
            if (!only.empty()) {
                bool in = false;
                for (const auto &r : only) {
                    if ((int64_t)flat >= r.first && (int64_t)flat < r.second) { in = true; break; }
                }
                if (!in) { skip = true; }
            }
            if (skip) { continue; }
            float *pp = p->data();
            const float saved = pp[k];
            pp[k] = saved + (float)eps;
            p->markMutated();
            const double lp = loss(net);
            pp[k] = saved - (float)eps;
            p->markMutated();
            const double lm = loss(net);
            pp[k] = saved;
            p->markMutated();
            const double fd = (lp - lm) / (2 * eps);
            const double e = std::fabs(fd - (double)ana[flat]);
            if (e > worst) { worst = e; }
        }
    }
    return worst;
}

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("==== layers::composite + nn::INet 回归对拍（夹具来自旧实现） ====\n");
    std::printf("  夹具目录: %s\n", g_dataDir.c_str());

    struct Case
    {
        const char *name;
        RL::nn::Backbone backbone;
        double fdTol;
        int fdStride;
    };
    const Case cases[] = {
        {"mlp", RL::nn::Backbone::MLP, 2e-3, 37},
        {"tf", RL::nn::Backbone::Transformer, 2e-3, 23},
        {"moe", RL::nn::Backbone::MoE, 3e-3, 29},
    };

    for (const Case &c : cases) {
        std::printf("\n---- %s ----\n", c.name);
        Golden g;
        if (!loadGolden(c.name, g)) {
            ++g_fail;
            continue;
        }
        g.cfg.backbone = c.backbone;

        RL::nn::Rng rng(0x1234u);
        std::unique_ptr<RL::nn::INet> net = RL::nn::makeNet(g.cfg, rng);
        CHECK(net != nullptr);
        if (!net) { continue; }
        std::printf("  net: %s\n", net->describe().c_str());
        CHECK((size_t)net->paramCount() == g.paramCount);

        /* 1. 旧 checkpoint 能读（格式逐字节兼容） */
        CHECK(net->load(g.datPath));
        /* load 之后前向必须用新权重 —— 反例：不 sync 会"返回 true 但前向还是旧权重" */
        const RL::nn::NetOut o = net->forward(g.feat.data(), g.aux.data());
        const double tol = 2e-4;
        CHECK(reportCompare("前向 policy vs 旧实现", o.policy.data(), g.policy.data(),
                            g.cfg.actionDim, tol));
        {
            const double rel = std::fabs((double)o.value - (double)g.value) /
                               (std::fabs((double)g.value) > 1.0 ? std::fabs((double)g.value) : 1.0);
            CHECK(rel <= tol);
            std::printf("  [%s] 前向 value                         新=%.9g 旧=%.9g (rel=%.3e)\n",
                        rel <= tol ? "ok" : "FAIL", (double)o.value, (double)g.value, rel);
        }
        if (!g.promo.empty()) {
            CHECK(reportCompare("前向 promo vs 旧实现", o.promo.data(), g.promo.data(),
                                (int64_t)g.promo.size(), tol));
        }
        if (c.backbone == RL::nn::Backbone::MoE) {
            /* ⚠ 旧实现的 `NetOut.moeAuxLoss` **恒为 0**（它从不给这个字段赋值；读数只能通过
               `moeAuxLoss()` 方法拿），所以夹具里这一栏没有参考价值。这里改成两条能守住的闸门：
                 · 路由直方图与旧实现**逐项相同**（这是"路由没坏"的硬断言）
                 · L_aux 落在 [1, E] —— 均匀路由给 1、全塌到一个专家给 E，超出范围必是公式错 */
            const std::vector<int> rh = net->lastRoutingHistogram();
            CHECK(!g.routing.empty() && rh == g.routing);
            std::printf("  [ok]   路由直方图逐项相同（%zu 项）\n", rh.size());
            const double L = (double)o.moeAuxLoss;
            CHECK(L >= 1.0 - 1e-6 && L <= (double)g.cfg.experts + 1e-6);
            std::printf("  [ok]   L_aux=%.6f 落在 [1, E=%d]（均匀=1，全塌=E）\n", L,
                        g.cfg.experts);
        }

        /* 2. 反向正确性：对中心差分（**不用**旧实现当参考，见文件头） */
        {
            Tensor x{1, g.cfg.stateDim + g.cfg.auxDim};
            for (int i = 0; i < g.cfg.stateDim; ++i) { x.flat()[i] = g.feat[(std::size_t)i]; }
            for (int i = 0; i < g.cfg.auxDim; ++i) {
                x.flat()[g.cfg.stateDim + i] = g.aux[(std::size_t)i];
            }
            /* 用 composite 类本身（与 INet 同一份实现）做 FD：INet 只是适配层 */
            std::unique_ptr<layers::iPolicyValueNet> direct;
            if (c.backbone == RL::nn::Backbone::MLP) {
                direct.reset(new layers::MlpPolicyValue(
                    g.cfg.stateDim + g.cfg.auxDim, g.cfg.hidden, g.cfg.actionDim,
                    g.cfg.usePromoHead ? 4 : 0, 0x51ED270Bu));
            } else if (c.backbone == RL::nn::Backbone::Transformer) {
                direct.reset(new layers::TransformerPolicyValue(
                    g.cfg.stateDim, g.cfg.auxDim, g.cfg.boardSquares, RL::nn::kSeqTokenPlanes,
                    g.cfg.dim, g.cfg.layers, g.cfg.heads, g.cfg.ffnHidden, g.cfg.actionDim,
                    g.cfg.usePromoHead ? 4 : 0, true, 0x5EEDC0DEu));
            } else {
                direct.reset(new layers::MoePolicyValue(
                    g.cfg.stateDim, g.cfg.auxDim, g.cfg.boardSquares, RL::nn::kSeqTokenPlanes,
                    g.cfg.dim, g.cfg.layers, g.cfg.heads, g.cfg.ffnHidden, g.cfg.experts,
                    g.cfg.topK, g.cfg.actionDim, g.cfg.usePromoHead ? 4 : 0, true, 0x5EEDC0DEu));
            }
            CHECK((size_t)direct->paramCount() == g.paramCount);
            layers::loadParamsFromFlat(direct->params(), net->parameters());
            /* MoE：把每个 block 里 **gate** 的扁平区间排除掉（路由离散，FD 不成立）。
               布局：embTok+posEmb+embCls，然后每块 [LN1 2H][attn 4H²+4H][LN2 2H]
                     [专家 E*(2*ffnH*H+ffnH+H)][gate E*H+E]。 */
            std::vector<std::pair<int64_t, int64_t>> skips, only;
            if (c.backbone == RL::nn::Backbone::MoE) {
                const int64_t H = g.cfg.dim, F = g.cfg.ffnHidden, E = g.cfg.experts;
                const int64_t expertPer = 2 * F * H + F + H;
                const int64_t gateN = E * H + E;
                const int64_t blockN = 2 * H + (4 * H * H + 4 * H) + 2 * H + E * expertPer + gateN;
                const int64_t embTotal = H * RL::nn::kSeqTokenPlanes + g.cfg.boardSquares * H +
                                         H * g.cfg.auxDim;
                /* 能安全做 FD 的只有：**最后一层**的专家权重（它的输出不再进任何 router）
                   + 尾部（finalNorm / 三头）。前面各层的专家权重会改变下一层的门控输入，
                   微扰下可能翻转下一层的路由 ⇒ 差分不成立。 */
                {
                    const int64_t blk = embTotal + (int64_t)(g.cfg.layers - 1) * blockN;
                    const int64_t expertsStart = blk + 2 * H + (4 * H * H + 4 * H) + 2 * H;
                    only.emplace_back(expertsStart, expertsStart + E * expertPer);
                }
                const int64_t tailStart = embTotal + (int64_t)g.cfg.layers * blockN;
                only.emplace_back(tailStart, (int64_t)net->paramCount());
                (void)skips;
            }
            const double worst = fdWorstFlat(*direct, x, 1, skips, only);
            CHECK(worst <= c.fdTol);
            std::printf("  [%s] 反向 vs 中心差分（每 %d 个参数抽 1 个） 最坏 |解析-FD|=%.3e (tol=%.0e)\n",
                        worst <= c.fdTol ? "ok" : "FAIL", c.fdStride, worst, c.fdTol);
        }

        /* 3. 反例：搅 policy 头权重后必须明显不等（闸门非恒真） */
        {
            float *params = net->parametersMutable();
            /* 注意：`INet` 的扁平参数是**从属副本**，`forward()` 只在 dirty 时才拆回各层
               （与旧实现一致）。所以搅动后必须显式 `syncLayersFromFlat()`，否则前向仍用
               旧权重 —— 这正是 legacy 那个"load 返回 true 但前向还是旧权重"的陷阱。 */
            const size_t n = net->paramCount();
            /* 搅**策略头**自己的权重（扁平表尾部：[policy][value][promo]）。
               ⚠ 不能随便挑中间的元素：MoE 里没被路由到的专家权重对输出没有影响，
               拿它当反例会得到"搅了也没变化"的假红。
               尾部的头维度：MLP 用 `hidden`，序列骨干用 `dim`（`NetConfig` 里另一个字段对它们无效）。 */
            const size_t headDim = (c.backbone == RL::nn::Backbone::MLP) ? (size_t)g.cfg.hidden
                                                                        : (size_t)g.cfg.dim;
            const size_t promo = 4 * headDim + 4;
            const size_t value = headDim + 1;
            const size_t policy = headDim * (size_t)g.cfg.actionDim + (size_t)g.cfg.actionDim;
            CHECK(n > promo + value + policy + 1);
            const size_t k = n - promo - value - policy + 1;
            CHECK(k < n);
            const float saved = params[k];
            params[k] = saved + 0.5f;
            net->syncLayersFromFlat();
            const RL::nn::NetOut o2 = net->forward(g.feat.data(), g.aux.data());
            const DiffReport r = diffOf(o2.policy.data(), g.policy.data(), g.cfg.actionDim);
            CHECK(r.worstRel > 1e-6);   /* 至少明显大于对拍容差 */
            std::printf("  [ok]   反例：params[%zu] += 0.5 后 policy 最坏 rel=%.3e（闸门非恒真）\n",
                        k, r.worstRel);
            params[k] = saved;
            net->syncLayersFromFlat();
        }

        /* 4. save -> load 往返（新实现自己写的文件也能读回，权重不变） */
        {
            const std::string tmp = "composite_roundtrip_" + std::string(c.name) + ".dat";
            CHECK(net->save(tmp));
            RL::nn::Rng rng2(0x9E3779B9u);
            std::unique_ptr<RL::nn::INet> fresh = RL::nn::makeNet(g.cfg, rng2);
            CHECK(fresh != nullptr);
            if (fresh) {
                CHECK(fresh->load(tmp));
                const RL::nn::NetOut o3 = fresh->forward(g.feat.data(), g.aux.data());
                CHECK(reportCompare("save/load 往返后前向一致", o3.policy.data(), g.policy.data(),
                                    g.cfg.actionDim, tol));
            }
            std::remove(tmp.c_str());
        }
    }

    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
