/*
 * ============================================================================
 *  test_rlcore_layer_graph.cpp - 装配 (S2: LayerGraph + 骨干工厂)
 * ============================================================================
 *
 *  闸门 (见 rlcore/docs/c1_c2_evaluate_loss_policies_plan_2026_12.md §3 S2):
 *    [A] paramCount() 与**手工装配**逐项相等 (逐层 + 逐参数张量的元素数);
 *        工厂 makeMlp / makeTransformerStack 的参数量与手写公式相等;
 *    [B] 前后向与手工逐层调用 1e-6 对拍 (失败打印最坏点: 位置 + 两侧的值);
 *    [C] **反例闸门**: 直接读 nn/layer_graph.{h,cpp} 的源码串, 断言不含
 *        4096 / 1280 / 64 / 8100 这些游戏常量 (规则 9: 维度由调用方注入);
 *    [D] 生成执行计划: 串行图 + 显式连边(多输入) + 空图/非法连边的响亮失败;
 *    [E] 序列骨干: (B,T,D) 形状的 Transformer 栈 -- build 的形状推导与手写前向对拍。
 *
 *  参考通道 (规则 5 要求写清来源): "手工装配"就是**测试里自己 new 出来的一组
 *  layers::* 对象**, 与图层用的是同一批构造参数(含种子) ⇒ 权重逐位相同,
 *  于是前向/反向的任何差别都只可能来自"装配"这一层。
 * ============================================================================
 */
#include <cmath>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "data/tensor.h"
#include "evaluate/eval_plan.h"
#include "layers/activation.h"
#include "layers/layer.h"
#include "layers/linear.h"
#include "layers/sequential.h"
#include "layers/transformer.h"
#include "nn/layer_graph.h"

using RL::Shape;
using RL::Tensor;
using RL::layers::ActKind;
using RL::layers::iLayer;
using RL::layers::Linear;
using RL::nn::LayerGraph;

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

#define CHECK_THROWS(expr, ExT)                                                 \
    do {                                                                        \
        bool thrown = false;                                                    \
        try {                                                                   \
            (void)(expr);                                                       \
        } catch (const ExT &) {                                                 \
            thrown = true;                                                      \
        } catch (...) {                                                         \
        }                                                                       \
        if (thrown) {                                                           \
            ++g_pass;                                                           \
        } else {                                                                \
            ++g_fail;                                                           \
            std::printf("  [FAIL] %s:%d  未抛 %s\n", __FILE__, __LINE__, #ExT);  \
        }                                                                       \
    } while (0)

static void fillDeterministic(Tensor &t, unsigned seed, float amp = 0.5f)
{
    float *p = t.flat();
    unsigned s = seed ? seed : 1u;
    for (int64_t i = 0; i < t.numel(); ++i) {
        s = s * 1664525u + 1013904223u;
        p[i] = ((float)((s >> 8) & 0xFFFF) / 65536.0f * 2.0f - 1.0f) * amp;
    }
}

static std::string shapeStr(const Shape &s)
{
    std::string out = "(";
    for (int i = 0; i < s.rank(); ++i) {
        if (i) { out += ","; }
        out += std::to_string(s[i]);
    }
    out += ")";
    return out;
}

/* 逐元素比较: 打印最坏点 (规则 4: 坐标 + 两侧的值) */
static double worstDiff(const char *tag, const Tensor &a, const Tensor &b)
{
    if (a.numel() != b.numel()) {
        std::printf("    [%s] 元素数不同: %lld vs %lld\n", tag, (long long)a.numel(),
                    (long long)b.numel());
        return 1e30;
    }
    const float *pa = a.flat();
    const float *pb = b.flat();
    double worst = 0.0;
    int64_t worstIdx = -1;
    for (int64_t i = 0; i < a.numel(); ++i) {
        const double d = std::fabs((double)pa[i] - (double)pb[i]);
        if (worstIdx < 0 || d > worst) {
            worst = d;
            worstIdx = i;
        }
    }
    std::printf("    [%s] max|Δ| = %.3e, 最坏点 i=%lld: 图层 %.9g vs 手工 %.9g\n", tag, worst,
                (long long)worstIdx, (double)pa[worstIdx], (double)pb[worstIdx]);
    return worst;
}

/* ---------------- [A] paramCount ---------------- */
static void testParamCount()
{
    std::printf("\n[A] paramCount() 与手工装配逐项相等\n");
    Linear m1(16, 32, true, 0x101u);
    Linear m2(32, 8, true, 0x202u);
    const int64_t manual = m1.paramCount() + m2.paramCount();

    LayerGraph g(16);
    const int a = g.add(std::unique_ptr<iLayer>(new Linear(16, 32, true, 0x101u)));
    const int b = g.add(std::unique_ptr<iLayer>(RL::layers::makeActivation(ActKind::Gelu)));
    const int c = g.add(std::unique_ptr<iLayer>(new Linear(32, 8, true, 0x202u)));
    std::printf("    图层下标: %d,%d,%d; 图层 paramCount=%lld, 手工=%lld\n", a, b, c,
                (long long)g.paramCount(), (long long)manual);
    CHECK(a == 0 && b == 1 && c == 2);
    CHECK(g.layerCount() == 3);
    CHECK(g.paramCount() == manual);
    CHECK(g.layers()[0]->paramCount() == m1.paramCount());
    CHECK(g.layers()[1]->paramCount() == 0);
    CHECK(g.layers()[2]->paramCount() == m2.paramCount());

    /* 参数摊平: 顺序 = 层登记顺序 × 层内顺序, 逐个元素数相等 */
    std::vector<Tensor *> gp = g.params();
    std::vector<Tensor *> mp{&m1.weight(), &m1.bias(), &m2.weight(), &m2.bias()};
    CHECK(gp.size() == mp.size());
    bool sameShapes = (gp.size() == mp.size());
    for (std::size_t i = 0; i < gp.size() && i < mp.size(); ++i) {
        if (gp[i]->numel() != mp[i]->numel()) { sameShapes = false; }
    }
    CHECK(sameShapes);
    int64_t gpSum = 0;
    for (Tensor *p : gp) { gpSum += p->numel(); }
    std::printf("    params() 摊平 %zu 个张量, 元素数之和=%lld (手工 %lld)\n", gp.size(),
                (long long)gpSum, (long long)manual);
    CHECK(gpSum == manual);

    /* 工厂: makeMlp 的参数量必须等于手写公式 */
    const std::unique_ptr<iLayer> mlp = RL::nn::makeMlp(16, 32, 8, ActKind::Gelu, 0x300u);
    const int64_t mlpManual = (int64_t)(16 * 32 + 32) + (int64_t)(32 * 8 + 8);
    std::printf("    makeMlp(16,32,8): paramCount=%lld, 公式=%lld, name=%s\n",
                (long long)mlp->paramCount(), (long long)mlpManual, mlp->name());
    CHECK(mlp->paramCount() == mlpManual);
    CHECK(std::strcmp(mlp->name(), "Sequential") == 0);

    /* hidden<=0 退化成一个 Linear */
    const std::unique_ptr<iLayer> flat = RL::nn::makeMlp(16, 0, 8);
    CHECK(flat->paramCount() == (int64_t)(16 * 8 + 8));

    /* 工厂: makeTransformerStack 的参数量必须等于逐块手写之和 */
    const int dim = 8, heads = 2, blocks = 2, ffn = 16;
    const std::unique_ptr<iLayer> stack =
        RL::nn::makeTransformerStack(dim, heads, blocks, ActKind::Gelu, ffn, true, 1e-5f, 0x400u);
    int64_t stackManual = 0;
    for (int i = 0; i < blocks; ++i) {
        stackManual += RL::layers::Transformer(dim, heads, ffn, ActKind::Gelu, true, 1e-5f,
                                              0x400u + (unsigned)i)
                           .paramCount();
    }
    std::printf("    makeTransformerStack(%d,%d,%d): paramCount=%lld, 手写=%lld\n", dim, heads,
                blocks, (long long)stack->paramCount(), (long long)stackManual);
    CHECK(stack->paramCount() == stackManual);
    CHECK_THROWS(RL::nn::makeTransformerStack(8, 2, 0), std::invalid_argument);
}

/* ---------------- [B] 前后向对拍 ---------------- */
static void testForwardBackward()
{
    std::printf("\n[B] 前后向与手工逐层调用 1e-6 对拍 (2 层 MLP, (4,16)) \n");
    const int B = 4, in = 16, hidden = 32, out = 8;

    LayerGraph g(in);
    g.add(std::unique_ptr<iLayer>(new Linear(in, hidden, true, 0x101u)));
    g.add(std::unique_ptr<iLayer>(RL::layers::makeActivation(ActKind::Gelu)));
    g.add(std::unique_ptr<iLayer>(new Linear(hidden, out, true, 0x202u)), true);

    /* 手工通道: 同一批构造参数(含种子)的另一组对象 */
    std::vector<std::unique_ptr<iLayer>> manual;
    manual.emplace_back(new Linear(in, hidden, true, 0x101u));
    manual.emplace_back(RL::layers::makeActivation(ActKind::Gelu));
    manual.emplace_back(new Linear(hidden, out, true, 0x202u));

    Tensor x{Shape{B, in}};
    fillDeterministic(x, 0xABCDu);
    Tensor dY{Shape{B, out}};
    fillDeterministic(dY, 0x5EEDu);

    /* 待测通道: 按图层的登记顺序前向, 逆序反向 */
    Tensor y = x;
    for (iLayer *l : g.layers()) { y = l->forward(y); }
    Tensor d = dY;
    for (std::size_t i = g.layers().size(); i > 0; --i) { d = g.layers()[i - 1]->backward(d); }

    /* 手工通道 */
    Tensor ym = x;
    for (std::size_t i = 0; i < manual.size(); ++i) { ym = manual[i]->forward(ym); }
    Tensor dm = dY;
    for (std::size_t i = manual.size(); i > 0; --i) { dm = manual[i - 1]->backward(dm); }

    CHECK(worstDiff("forward", y, ym) <= 1e-6);
    CHECK(worstDiff("dX", d, dm) <= 1e-6);

    /* 参数与梯度逐项对拍 (顺序: 层 -> 层内 params) */
    std::vector<Tensor *> gp = g.params();
    std::vector<Tensor *> mp;
    for (std::size_t i = 0; i < manual.size(); ++i) {
        for (Tensor *p : manual[i]->params()) { mp.push_back(p); }
    }
    CHECK(gp.size() == mp.size());
    double paramWorst = 0.0;
    for (std::size_t i = 0; i < gp.size() && i < mp.size(); ++i) {
        const std::string tag = "param[" + std::to_string(i) + "]";
        const double dv = worstDiff(tag.c_str(), *gp[i], *mp[i]);
        if (dv > paramWorst) { paramWorst = dv; }
    }
    CHECK(paramWorst == 0.0);   /* 同一批种子 ⇒ 权重应逐位相同 */

    int gradIdx = 0;
    double gradWorst = 0.0;
    for (std::size_t li = 0; li < g.layers().size(); ++li) {
        const std::vector<Tensor *> &g1 = g.layers()[li]->grads();
        const std::vector<Tensor *> &g2 = manual[li]->grads();
        CHECK(g1.size() == g2.size());
        for (std::size_t k = 0; k < g1.size() && k < g2.size(); ++k) {
            const std::string tag = "grad[层" + std::to_string(li) + "." + std::to_string(k) + "]";
            const double dv = worstDiff(tag.c_str(), *g1[k], *g2[k]);
            if (dv > gradWorst) { gradWorst = dv; }
            ++gradIdx;
        }
    }
    std::printf("    对拍参数张量 %d 个, 梯度最坏 max|Δ| = %.3e\n", gradIdx, gradWorst);
    CHECK(gradIdx == 4);            /* 2 个 Linear, 各有 W/b -> 4 个; 激活 0 个 */
    CHECK(gradWorst <= 1e-6);
}

/* ---------------- [C] 反例闸门 ---------------- */
static std::string sourcePath(const char *relative)
{
    std::string f(__FILE__);
    for (std::size_t i = 0; i < f.size(); ++i) {
        if (f[i] == '\\') { f[i] = '/'; }
    }
    const std::string needle = "/test/";
    const std::size_t pos = f.rfind(needle);
    if (pos == std::string::npos) { return std::string(relative); }
    return f.substr(0, pos + 1) + relative;
}

static bool isIdentChar(char c)
{
    return std::isalnum((unsigned char)c) != 0 || c == '_';
}

/* 扫一个文件里的"独立十进制整数", 命中禁用清单就打印行号与原文 (quiet=true 只计数) */
static int scanForBanned(const std::string &path, const std::vector<std::string> &banned,
                         bool quiet = false)
{
    std::ifstream in(path.c_str(), std::ios::binary);
    if (!in) {
        std::printf("    [反例闸门] 打不开源文件: %s\n", path.c_str());
        ++g_fail;
        return -1;
    }
    std::string line;
    int lineNo = 0;
    int hits = 0;
    while (std::getline(in, line)) {
        ++lineNo;
        for (std::size_t b = 0; b < banned.size(); ++b) {
            const std::string &tok = banned[b];
            std::size_t pos = line.find(tok);
            while (pos != std::string::npos) {
                const bool before = (pos == 0) || (!isIdentChar(line[pos - 1]) && line[pos - 1] != '.');
                const std::size_t end = pos + tok.size();
                const bool after = (end >= line.size()) || (!isIdentChar(line[end]) && line[end] != '.');
                if (before && after) {
                    ++hits;
                    if (!quiet) {
                        std::printf("    [反例闸门] %s:%d 出现禁用常量 %s: %s\n", path.c_str(),
                                    lineNo, tok.c_str(), line.c_str());
                    }
                }
                pos = line.find(tok, end);
            }
        }
    }
    return hits;
}

static void testNoGameConstants()
{
    std::printf("\n[C] 反例闸门: LayerGraph 源码里不含游戏维度常量\n");
    const std::vector<std::string> banned{"4096", "1280", "64", "8100"};
    const std::string h = sourcePath("src/nn/layer_graph.h");
    const std::string c = sourcePath("src/nn/layer_graph.cpp");
    std::printf("    待扫: %s\n           %s\n", h.c_str(), c.c_str());
    std::printf("    禁用清单: 4096 / 1280 / 64 / 8100 (独立十进制整数)\n");
    const int hitsH = scanForBanned(h, banned);
    const int hitsC = scanForBanned(c, banned);
    std::printf("    命中数: %d + %d\n", hitsH, hitsC);
    CHECK(hitsH == 0);
    CHECK(hitsC == 0);

    /* 反例闸门自身要能抓到东西 (否则"扫了但永远 0"就是假绿) */
    const int selfHits = scanForBanned(sourcePath("src/nn/layer_graph.h"),
                                       std::vector<std::string>{"include", "LayerGraph"}, true);
    std::printf("    自检(应 >0): 用必然出现的词扫同一文件 -> 命中 %d\n", selfHits);
    CHECK(selfHits > 0);
}

/* ---------------- [D] 生成执行计划 ---------------- */
static void testPlanGeneration()
{
    std::printf("\n[D] 生成执行计划 (串行 + 显式连边) + 非法输入\n");
    /* 两条分支都吃图输入, 第三层显式吃两条分支 */
    LayerGraph g(16);
    g.add(std::unique_ptr<iLayer>(new Linear(16, 8, true, 0x11u)));
    g.add(std::unique_ptr<iLayer>(new Linear(16, 8, true, 0x22u)));
    g.connect(-1, 1);              /* 第 1 层改吃图输入 (替换默认串行边) */
    g.add(std::unique_ptr<iLayer>(new Linear(8, 5, true, 0x33u)), true);
    g.connect(0, 2);               /* 第 2 层显式吃第 0 层 */
    g.connect(1, 2);               /* 再追加一条: 多输入 */

    RL::evaluate::EvalPlan plan;
    const bool ok = g.build(plan);
    std::printf("    build=%d, 层数=%zu, 计划步数=%zu, outputShape=%s\n", (int)ok,
                g.layerCount(), plan.stepCount(), shapeStr(g.outputShape()).c_str());
    if (!ok) { std::printf("    error: %s\n", g.error().c_str()); }
    CHECK(ok);
    CHECK(plan.stepCount() == g.layerCount());
    CHECK(g.outputShape().numel() == 5);
    CHECK(g.layerOutElems(0) == 8);
    CHECK(g.layerOutElems(1) == 8);
    CHECK(g.layerOutElems(2) == 5);
    CHECK(plan.steps()[2].inputs.size() == 2);
    std::printf("    peakBytes=%zu naiveBytes=%zu bufferCount=%zu allocationCount=%zu\n",
                plan.peakBytes(), plan.naiveBytes(), plan.bufferCount(), plan.allocationCount());
    CHECK(plan.peakBytes() <= plan.naiveBytes());

    /* 同图再 build 一次: 缓冲原地重用, 分配次数不增长 */
    const std::size_t alloc0 = plan.allocationCount();
    const std::size_t buf0 = plan.bufferCount();
    CHECK(g.build(plan));
    CHECK(plan.allocationCount() == alloc0);
    CHECK(plan.bufferCount() == buf0);

    /* 空图: 响亮失败 (不返回一个"空计划"冒充成功) */
    LayerGraph empty(4);
    CHECK(!empty.build(plan));
    std::printf("    空图 error: %s\n", empty.error().c_str());

    /* 连边越界/倒序: 构造期抛异常 */
    LayerGraph small(4);
    small.add(std::unique_ptr<iLayer>(new Linear(4, 4, true, 0x44u)));
    CHECK_THROWS(small.connect(0, 0), std::invalid_argument);
    CHECK_THROWS(small.connect(-2, 0), std::invalid_argument);
    CHECK_THROWS(small.connect(0, 5), std::invalid_argument);

    /* 形状推不出来 (喂了列数不对的输入) -> build 失败并给出原因 */
    LayerGraph bad(3);
    bad.add(std::unique_ptr<iLayer>(new Linear(16, 8, true, 0x55u)));
    CHECK(!bad.build(plan));
    std::printf("    形状不符 error: %s\n", bad.error().c_str());
    CHECK(!bad.error().empty());
}

/* ---------------- [E] 序列骨干 (B,T,D) ---------------- */
static void testTransformerStack()
{
    std::printf("\n[E] 序列骨干: Transformer 栈 (B,T,D) 的形状推导与前向对拍\n");
    const int B = 2, T = 3, dim = 8, heads = 2, blocks = 2, ffn = 16;
    const unsigned seed = 0x400u;

    LayerGraph g(Shape{B, T, dim});
    g.add(RL::nn::makeTransformerStack(dim, heads, blocks, ActKind::Gelu, ffn, true, 1e-5f, seed),
          true);

    /* 手工通道: 逐块自己 new (同一个种子方案: 第 i 块 seed+i) */
    std::vector<std::unique_ptr<iLayer>> manual;
    for (int i = 0; i < blocks; ++i) {
        manual.emplace_back(new RL::layers::Transformer(dim, heads, ffn, ActKind::Gelu, true,
                                                        1e-5f, seed + (unsigned)i));
    }

    RL::evaluate::EvalPlan plan;
    const bool ok = g.build(plan);
    std::printf("    build=%d, outputShape=%s, 计划步数=%zu\n", (int)ok,
                shapeStr(g.outputShape()).c_str(), plan.stepCount());
    if (!ok) { std::printf("    error: %s\n", g.error().c_str()); }
    CHECK(ok);
    CHECK(g.outputShape() == Shape({B, T, dim}));
    CHECK(plan.stepCount() == 1);   /* 一个 Sequential 就是一层 */

    Tensor x{Shape{B, T, dim}};
    fillDeterministic(x, 0x7777u);

    Tensor y = x;
    for (iLayer *l : g.layers()) { y = l->forward(y); }
    Tensor ym = x;
    for (std::size_t i = 0; i < manual.size(); ++i) { ym = manual[i]->forward(ym); }
    CHECK(worstDiff("stack forward", y, ym) <= 1e-6);

    Tensor dY{Shape{B, T, dim}};
    fillDeterministic(dY, 0x8888u);
    Tensor d = dY;
    for (std::size_t i = g.layers().size(); i > 0; --i) { d = g.layers()[i - 1]->backward(d); }
    Tensor dm = dY;
    for (std::size_t i = manual.size(); i > 0; --i) { dm = manual[i - 1]->backward(dm); }
    CHECK(worstDiff("stack backward dX", d, dm) <= 1e-6);

    /* 参数量: 图的栈 vs 逐块手写 */
    int64_t manualCount = 0;
    for (std::size_t i = 0; i < manual.size(); ++i) { manualCount += manual[i]->paramCount(); }
    std::printf("    paramCount: 图=%lld 手写=%lld\n", (long long)g.paramCount(),
                (long long)manualCount);
    CHECK(g.paramCount() == manualCount);
}

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("==== RL::nn 装配 LayerGraph [S2] ====\n");
    testParamCount();
    testForwardBackward();
    testNoGameConstants();
    testPlanGeneration();
    testTransformerStack();
    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
