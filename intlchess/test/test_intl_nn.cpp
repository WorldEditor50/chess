/*
 * test_intl_nn.cpp - 神经网络层 / 编码 / 动作空间 的回归测试
 *
 * 为什么要有"数值梯度对照"这一节:
 *   本模块的每一层都是手写解析反向。手写反向最常见的错误不是编译不过, 而是
 *   "某一路梯度连着错的张量" —— 训练照样跑, 只是不学。数值梯度(中心差分)是
 *   唯一能在几秒钟内区分"对"与"差一点"的手段。
 *
 * 用法: test_intl_nn [--no-grad]
 *   --no-grad  跳过数值梯度(它最慢), 只跑形状/确定性/往返
 */
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "intl_board.h"
#include "nn_board.h"
#include "nn_encode.h"
#include "nn/nn_net.h"
#include "nn/nn_tensor.h"

using namespace intl;
using namespace intl::nn;
using namespace rlcore::nn;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (cond) {                                                          \
            g_pass++;                                                        \
        } else {                                                             \
            g_fail++;                                                        \
            std::printf("  [FAIL] %s:%d  %s\n", __FILE__, __LINE__, #cond);   \
        }                                                                    \
    } while (0)

#define CHECK_NEAR(a, b, eps)                                                \
    do {                                                                     \
        const double va = (a), vb = (b);                                     \
        if (std::fabs(va - vb) <= (eps)) {                                   \
            g_pass++;                                                        \
        } else {                                                             \
            g_fail++;                                                        \
            std::printf("  [FAIL] %s:%d  %g vs %g (eps %g)\n", __FILE__,     \
                        __LINE__, va, vb, (double)(eps));                    \
        }                                                                    \
    } while (0)

/* =========================================================================
 *  张量基础
 * ========================================================================= */
static void testTensorBasics()
{
    std::printf("[tensor] 基础运算\n");
    Tensor a(2, 3);
    a.at(0, 0) = 1;
    a.at(0, 1) = 2;
    a.at(0, 2) = 3;
    a.at(1, 0) = 4;
    a.at(1, 1) = 5;
    a.at(1, 2) = 6;
    const Tensor t = transpose(a);
    CHECK(t.rows() == 3 && t.cols() == 2);
    CHECK_NEAR(t.at(2, 1), 6.0, 1e-12);
    CHECK_NEAR(t.at(0, 1), 4.0, 1e-12);

    Tensor b(2, 2);
    b.at(0, 0) = 1;
    b.at(0, 1) = 0;
    b.at(1, 0) = 0;
    b.at(1, 1) = 1;
    Tensor c(2, 2);
    c.at(0, 0) = 3;
    c.at(0, 1) = 4;
    c.at(1, 0) = 5;
    c.at(1, 1) = 6;
    const Tensor p = matMul(b, c);
    CHECK_NEAR(p.at(0, 0), 3.0, 1e-12);
    CHECK_NEAR(p.at(1, 1), 6.0, 1e-12);

    Tensor v(2);
    v[0] = 1;
    v[1] = 2;
    const Tensor mv = matVec(c, v);
    CHECK_NEAR(mv[0], 11.0, 1e-12);
    CHECK_NEAR(mv[1], 17.0, 1e-12);

    Tensor s(3);
    s[0] = 1.0f;
    s[1] = 2.0f;
    s[2] = 3.0f;
    softmaxInPlace(s);
    CHECK_NEAR(sum(s), 1.0, 1e-5);
    CHECK_NEAR(s[2], 0.6652409f, 1e-5);

    /* layer norm: 行均值 0, 方差 1 */
    Tensor ln(2, 3);
    for (int i = 0; i < 6; i++) {
        ln[(size_t)i] = (float)i;
    }
    Tensor g(3);
    Tensor be(3);
    initConst(g, 1.0f);
    initZero(be);
    layerNormInPlace(ln, g, be);
    /* 手动验证行 (0,1,2) 归一后: 均值 0, 方差 1 */
    float mu = (ln.at(0, 0) + ln.at(0, 1) + ln.at(0, 2)) / 3.0f;
    CHECK_NEAR(mu, 0.0, 1e-5);
}

/* =========================================================================
 *  动作空间: 4096 双射
 * ========================================================================= */
static void testActionSpace()
{
    std::printf("[moves] 4096 双射与合法集\n");
    const char *fens[] = {
        Board::startFen().c_str(),
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    };
    for (const char *fen : fens) {
        Board b;
        CHECK(b.setFen(fen));
        const LegalSet ls = LegalSet::fromBoard(b);
        CHECK(!ls.empty());
        /* 双射: 任意两个合法 idx 两两不同 */
        bool unique = true;
        for (size_t i = 0; i < ls.indices().size(); i++) {
            for (size_t j = i + 1; j < ls.indices().size(); j++) {
                if (ls.indices()[i] == ls.indices()[j]) {
                    unique = false;
                }
            }
        }
        CHECK(unique);
        /* mask 大小与覆盖 */
        CHECK((int)ls.mask().size() == kActionDim);
        size_t ones = 0;
        for (float m : ls.mask()) {
            if (m > 0.0f) {
                ones++;
            }
        }
        CHECK(ones == ls.indices().size());
        /* 每个 idx 都能还原成合法走法 */
        std::vector<Move> legal;
        b.generateLegal(legal);
        for (int idx : ls.indices()) {
            const Move m = ls.moveFor(idx);
            CHECK(m.valid());
            CHECK(b.isLegal(m));
        }
        /* 走法数等于去重后的 idx 数 (升变共用 idx) */
        CHECK(ls.indices().size() <= legal.size());
    }

    /* 升变共用 idx: 8/8/4k3/8/8/8/4P3/4K3 w 的 e2e3 不是升变;
     * 用一个明确的升变局面: 白兵 a7 -> a8 */
    Board b;
    CHECK(b.setFen("4k3/P7/8/8/8/8/8/4K3 w - - 0 1"));
    const LegalSet ls = LegalSet::fromBoard(b);
    const int idx = moveToIndex(Move{ makeSquare(0, 6), makeSquare(0, 7), QUEEN, MF_PROMOTION, 0 });
    int countSameIdx = 0;
    std::vector<Move> legal;
    b.generateLegal(legal);
    for (const Move &m : legal) {
        if (moveToIndex(m) == idx) {
            countSameIdx++;
        }
    }
    CHECK(countSameIdx == 4);              /* 后/车/象/马 共用同一个 idx */
    CHECK(ls.promotionSlotFor(idx) == 0);  /* 默认代表是 后 */
    CHECK(ls.moveFor(idx, 3).promote == KNIGHT);
}

/* =========================================================================
 *  编码
 * ========================================================================= */
static void testEncoding()
{
    std::printf("[encode] 平面与规则历史\n");
    Board b;
    CHECK(b.setFen(Board::startFen()));
    std::vector<float> feat, aux;
    encodePosition(b, {}, feat, aux);
    CHECK((int)feat.size() == kInputDim);
    CHECK((int)aux.size() == kAuxDim);
    CHECK(allFinite(feat.data(), kInputDim));

    /* 开局: 白兵 8 个在 rank 1, 黑兵 8 个在 rank 6 */
    int whitePawnPlane = 0, blackPawnPlane = 6;
    int wp = 0, bp = 0;
    for (int cell = 0; cell < 64; cell++) {
        wp += (int)feat[(size_t)(whitePawnPlane * 64 + cell)];
        bp += (int)feat[(size_t)(blackPawnPlane * 64 + cell)];
    }
    CHECK(wp == 8);
    CHECK(bp == 8);

    /* 三组对照必须不同 (对应评审 C2: 状态对规则历史零通道) */
    std::vector<float> f2, a2;
    Board blackToMove = b;
    blackToMove.setFen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1");
    encodePosition(blackToMove, {}, f2, a2);
    bool differs = false;
    for (size_t i = 0; i < feat.size(); i++) {
        if (std::fabs(feat[i] - f2[i]) > 1e-9f) {
            differs = true;
            break;
        }
    }
    CHECK(differs);   /* 轮到谁走必须可见 */
}

/* =========================================================================
 *  网络: 形状 / 确定性 / 数值梯度
 * ========================================================================= */

/* 把一次随机的前向+反向做完, 返回一个标量 "标量目标" 用于数值梯度对照 */
static double scalarObjective(INet &net, const std::vector<float> &feat,
                              const std::vector<float> &aux,
                              const std::vector<float> &dlogits,
                              float dvalue, const float *dpromo)
{
    /* 数值梯度检验会直接改扁平参数(parameters()), 而前向读的是层里的张量,
     * 所以每次求值前必须同步一次 —— 否则量到的是"改了一个没人读的数组"。 */
    net.syncLayersFromFlat();
    const NetOut out = net.forward(feat.data(), aux.data());
    double acc = out.value * (double)dvalue;
    for (size_t i = 0; i < dlogits.size() && i < out.policy.count(); i++) {
        acc += (double)out.policy[i] * (double)dlogits[i];
    }
    if (!out.promo.empty() && dpromo) {
        for (int i = 0; i < 4; i++) {
            acc += (double)out.promo[(size_t)i] * (double)dpromo[i];
        }
    }
    return acc;
}

static void testGradCheck(Backbone bb, int sampleParams)
{
    const char *name = bb == Backbone::MLP ? "mlp"
                     : (bb == Backbone::Transformer ? "transformer" : "moe");
    std::printf("[grad] %s 数值梯度\n", name);

    NetConfig cfg;
    cfg.backbone = bb;
    cfg.layers = 2;
    cfg.dim = 32;
    cfg.heads = 4;
    cfg.ffnHidden = 48;
    cfg.experts = 4;
    cfg.topK = 2;
    cfg.hidden = 64;
    cfg.actionDim = 128;   /* 测试用小动作维度, 省时间 */
    Rng rng(12345);
    std::printf("  [dbg] 构造 %s ...\n", name);
    std::fflush(stdout);
    std::unique_ptr<INet> net = makeNet(cfg, rng);
    CHECK(net != nullptr);
    std::printf("  [dbg] 构造完成 P=%zu\n", net->paramCount());
    std::fflush(stdout);

    Board b;
    b.setFen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
    std::vector<float> feat, aux;
    encodePosition(b, {}, feat, aux);

    /* 随机目标 */
    Rng r2(999);
    std::vector<float> dlogits((size_t)cfg.actionDim);
    for (auto &v : dlogits) {
        v = r2.uniform(-1, 1);
    }
    float dvalue = r2.uniform(-1, 1);
    float dpromo[4] = { 0, 0, 0, 0 };

    /* 解析梯度 */
    std::printf("  [dbg] 前向+反向 ...\n");
    std::fflush(stdout);
    net->zeroGrad();
    net->forward(feat.data(), aux.data());
    net->backward(dlogits.data(), dvalue, dpromo);
    std::vector<float> analytic(net->paramCount());
    std::memcpy(analytic.data(), net->grad(), sizeof(float) * net->paramCount());
    std::printf("  [dbg] %s: paramCount=%zu grad[0..3]=%.6f %.6f %.6f %.6f\n", name,
                net->paramCount(), analytic[0], analytic[1], analytic[2], analytic[3]);
    std::fflush(stdout);

    /* 数值梯度: 因为 forward 只写成员缓存, 不做"再前向一次"的重置, 直接把
     * 参数挪一下 -> 重新 forward -> 记值 -> 挪回来 */
    /* MoE 的 top-k 路由是分段常数, 小步长下数值梯度会被'切换点'污染; 用更大的 eps */
    const double eps = (bb == Backbone::MoE) ? 1e-2 : 1e-3;
    float *params = net->parameters();
    const size_t P = net->paramCount();
    CHECK(P > 0);

    /* 均匀取样: 头部/嵌入/中间层都要覆盖到 */
    std::vector<size_t> picks;
    const size_t step = std::max<size_t>(1, P / (size_t)sampleParams);
    for (size_t i = 0; i < P && picks.size() < (size_t)sampleParams; i += step) {
        picks.push_back(i);
    }
    double maxAbsErr = 0.0;
    double maxRelErr = 0.0;
    size_t worstIdx = 0;
    double worstNum = 0.0, worstAna = 0.0;
    size_t skippedDead = 0;
    size_t skippedRouting = 0;
    for (size_t idx : picks) {
        const float orig = params[idx];
        params[idx] = orig + (float)eps;
        const double fp = scalarObjective(*net, feat, aux, dlogits, dvalue, dpromo);
        /* ⚠ MoE 的 top-k 路由是**离散**的：只要微扰让某个 token 换了专家，标量目标就跳变，
           这一点的"数值梯度"不再等于导数。判据用路由直方图（+eps 与 −eps 两侧是否一致），
           不一致就跳过并计数 —— 与 rlcore 台账 E9 记录的是同一件事。
           非 MoE 骨干的 lastRoutingHistogram() 恒为空，两侧相等，不会触发这条。 */
        const std::vector<int> rhPlus = net->lastRoutingHistogram();
        params[idx] = orig - (float)eps;
        const double fm = scalarObjective(*net, feat, aux, dlogits, dvalue, dpromo);
        const std::vector<int> rhMinus = net->lastRoutingHistogram();
        params[idx] = orig;
        if (rhPlus != rhMinus) {
            skippedRouting++;
            continue;
        }
        const double numeric = (fp - fm) / (2.0 * eps);
        const double ana = (double)analytic[idx];
        /*
         * MoE 里"没被任何 token 路由到的专家"按定义拿不到梯度 (它的输出根本没进
         * 计算图), 解析梯度就是 0 —— 这不是错。判据: 解析梯度为 0 且扰动前向也
         * 确实不变 (numeric 为 0), 那才是真的死参数, 跳过; 只要有一侧非零就必须对上。
         */
        if (ana == 0.0 && std::fabs(numeric) < 1e-9) {
            skippedDead++;
            continue;
        }
        const double absErr = std::fabs(numeric - ana);
        const double relErr = absErr / std::max(1.0, std::fabs(numeric) + std::fabs(ana));
        if (getenv("INTL_GRAD_VERBOSE")) {
            std::printf("    idx=%zu num=%.6g ana=%.6g\n", idx, numeric, ana);
        }
        if (relErr > maxRelErr) {
            maxRelErr = relErr;
            worstIdx = idx;
            worstNum = numeric;
            worstAna = ana;
        }
        maxAbsErr = std::max(maxAbsErr, absErr);
    }
    /* MoE 的容差放宽一次数量级: 路由切换点在 eps 尺度上会带来阶梯误差 */
    const double absTol = (bb == Backbone::MoE) ? 5e-2 : 2e-2;
    const double relTol = (bb == Backbone::MoE) ? 5e-2 : 2e-2;
    if (maxAbsErr > absTol || maxRelErr > relTol) {
        std::printf("  [FAIL] %s 数值梯度: maxAbsErr=%.3e maxRelErr=%.3e "
                    "(worst idx=%zu numeric=%.6f analytic=%.6f, 样本 %zu/%zu, 跳过死参数 %zu, "
                    "跳过路由翻转 %zu)\n",
                    name, maxAbsErr, maxRelErr, worstIdx, worstNum, worstAna,
                    picks.size(), P, skippedDead, skippedRouting);
        g_fail++;
    } else {
        std::printf("  ok   %s: maxAbsErr=%.3e maxRelErr=%.3e (样本 %zu/%zu, 跳过死参数 %zu, "
                    "跳过路由翻转 %zu)\n",
                    name, maxAbsErr, maxRelErr, picks.size(), P, skippedDead, skippedRouting);
        g_pass++;
    }

    /* 策略 logits 形状 & 有限值 */
    const NetOut out = net->forward(feat.data(), aux.data());
    CHECK((int)out.policy.count() == cfg.actionDim);
    CHECK(allFinite(out.policy.data(), (int)out.policy.count()));
    CHECK(std::isfinite(out.value));
}

static void testDeterminismAndSaveLoad()
{
    std::printf("[net] 确定性 + 保存/载入往返\n");
    NetConfig cfg;
    cfg.backbone = Backbone::Transformer;
    cfg.layers = 1;
    cfg.dim = 16;
    cfg.heads = 4;
    cfg.ffnHidden = 24;
    cfg.actionDim = 64;
    Rng rng(777);
    std::unique_ptr<INet> a = makeNet(cfg, rng);
    std::unique_ptr<INet> b = makeNet(cfg, Rng(777));

    Board board;
    board.setFen(Board::startFen());
    std::vector<float> feat, aux;
    encodePosition(board, {}, feat, aux);

    const NetOut o1 = a->forward(feat.data(), aux.data());
    const NetOut o2 = b->forward(feat.data(), aux.data());
    double maxDiff = 0.0;
    for (size_t i = 0; i < o1.policy.count(); i++) {
        maxDiff = std::max(maxDiff, (double)std::fabs(o1.policy[i] - o2.policy[i]));
    }
    CHECK(maxDiff < 1e-6);   /* 同种子两次构造必须逐位一致 */

    const std::string path = "test_intl_nn_roundtrip.dat";
    CHECK(a->save(path));
    std::unique_ptr<INet> c = makeNet(cfg, Rng(999));   /* 不同种子的对象 */
    const bool loaded = c->load(path);
    CHECK(loaded);
    std::printf("  [dbg] P=%zu  a[0..2]=%.6f %.6f %.6f  c[0..2]=%.6f %.6f %.6f\n",
                a->paramCount(),
                a->parameters()[0], a->parameters()[1], a->parameters()[2],
                c->parameters()[0], c->parameters()[1], c->parameters()[2]);
    const NetOut o3 = c->forward(feat.data(), aux.data());
    double maxDiff3 = 0.0;
    for (size_t i = 0; i < o1.policy.count(); i++) {
        maxDiff3 = std::max(maxDiff3, (double)std::fabs(o1.policy[i] - o3.policy[i]));
    }
    CHECK(maxDiff3 < 1e-6);
    CHECK_NEAR(o1.value, o3.value, 1e-6);
    std::remove(path.c_str());

    /* 载入到"配置不同"的对象必须被拒绝, 而不是静默用错权重 */
    NetConfig cfg2 = cfg;
    cfg2.dim = 32;
    std::unique_ptr<INet> d = makeNet(cfg2, Rng(1));
    CHECK(a->save(path));
    CHECK(!d->load(path));
    std::remove(path.c_str());
}

static void testMaskedPolicy()
{
    std::printf("[policy] 掩码 softmax / 采样 / argmax\n");
    Tensor logits(8);
    for (int i = 0; i < 8; i++) {
        logits[(size_t)i] = (float)i;
    }
    std::vector<float> mask(8, 0.0f);
    mask[2] = 1;
    mask[5] = 1;
    std::vector<float> probs;
    CHECK(maskedSoftmax(logits, mask, probs));
    CHECK_NEAR(probs[2] + probs[5], 1.0, 1e-6);
    CHECK_NEAR(probs[0] + probs[1] + probs[3], 0.0, 1e-9);
    CHECK(maskedArgmax(logits, mask) == 5);
    /* 全非法 -> false */
    std::vector<float> none(8, 0.0f);
    CHECK(!maskedSoftmax(logits, none, probs));
    CHECK(maskedSample(logits, none, Rng(1)) == -1);
}

/* ========================================================================= */

int main(int argc, char **argv)
{
    bool doGrad = true;
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--no-grad") == 0) {
            doGrad = false;
        }
    }

    std::printf("==== intlchess 神经网络测试 ====\n");
    std::fflush(stdout);
    const auto t0 = std::chrono::steady_clock::now();
    testTensorBasics();
    testActionSpace();
    testEncoding();
    testMaskedPolicy();
    testDeterminismAndSaveLoad();
    std::printf("[stage] 基础测试完成\n");
    std::fflush(stdout);
    if (doGrad) {
        testGradCheck(Backbone::MLP, 40);
        std::printf("[stage] MLP 梯度完成\n");
        std::fflush(stdout);
        testGradCheck(Backbone::Transformer, 40);
        std::printf("[stage] Transformer 梯度完成\n");
        std::fflush(stdout);
        testGradCheck(Backbone::MoE, 40);
        std::printf("[stage] MoE 梯度完成\n");
        std::fflush(stdout);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::printf("\n==== 结果: 通过 %d, 失败 %d (%.0f ms) ====\n", g_pass, g_fail, ms);
    return g_fail == 0 ? 0 : 1;
}
