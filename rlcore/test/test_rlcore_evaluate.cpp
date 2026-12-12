/*
 * ============================================================================
 *  test_rlcore_evaluate.cpp - 执行计划 (S1: 引用计数 + 槽复用)
 * ============================================================================
 *
 *  闸门 (见 rlcore/docs/c1_c2_evaluate_loss_policies_plan_2026_12.md §3 S1):
 *    ① 线性链 8 层: 打印 peakBytes/naiveBytes 与 bufferCount (槽复用真的发生了);
 *    ② 计划执行 vs 手工逐层执行: 逐步 1e-6 对拍, 失败打印**最坏点**(下标 + 两侧的值);
 *    ③ 同一 plan 跑 100 次: bufferCount() 与 allocationCount() 都不增长, 且结果不变;
 *    ④ 非法计划 (消费尚未产出的句柄) 必须响亮失败, 不静默算错。
 *
 *  "手工执行"= 直接调 8 个 layers::Linear 的 forward (参考通道);
 *  "计划执行"= 只按 plan.steps() 给的顺序与 plan 给的缓冲跑同一批层 (待测通道)。
 *  两者用的是**同一批层对象**(同一份权重), 所以差别只能来自缓冲/编排。
 * ============================================================================
 */
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#include "data/tensor.h"
#include "evaluate/eval_plan.h"
#include "layers/linear.h"

using RL::Shape;
using RL::Tensor;
using RL::evaluate::EvalPlan;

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

/* 线性链形状: (batch, dim) -> (batch, dim), 每层输出 elems 个 float */
static const int kBatch = 8;
static const int kDim = 16;
static const int kLayers = 8;
static const std::size_t kOutElems = (std::size_t)kBatch * (std::size_t)kDim;   /* 128 */

static void fillDeterministic(std::vector<float> &v, unsigned seed, float amp = 0.5f)
{
    unsigned s = seed ? seed : 1u;
    for (std::size_t i = 0; i < v.size(); ++i) {
        s = s * 1664525u + 1013904223u;
        v[i] = ((float)((s >> 8) & 0xFFFF) / 65536.0f * 2.0f - 1.0f) * amp;
    }
}

/* 建一份 8 层线性链的计划; 最后一层的输出 keep=true (网络输出) */
static EvalPlan buildChainPlan()
{
    EvalPlan plan((std::int64_t)kOutElems);
    int prev = plan.inputHandle();
    for (int i = 0; i < kLayers; ++i) {
        prev = plan.addLayer(i, {prev}, kOutElems, i == kLayers - 1);
    }
    return plan;
}

/* 只按计划跑一遍 (buffers 由计划自己给); 顺带把每步输出记下来用于对拍 */
static void runPlan(EvalPlan &plan, const std::vector<float> &hostIn,
                    const std::vector<std::unique_ptr<RL::layers::Linear>> &ls,
                    std::vector<std::vector<float>> &perStep)
{
    perStep.assign(plan.stepCount(), std::vector<float>());
    for (std::size_t si = 0; si < plan.stepCount(); ++si) {
        const EvalPlan::Step &st = plan.steps()[si];
        /* 输入缓冲: 外部句柄没有槽 (缓冲在 hostIn 里), 其余都在计划槽里 */
        float *inPtr = (st.inputs[0] == plan.inputHandle()) ? const_cast<float *>(hostIn.data())
                                                            : plan.handleData(st.inputs[0]);
        Tensor xin = Tensor::fromHost(inPtr, Shape{kBatch, kDim});
        const Tensor y = ls[(std::size_t)st.layer]->forward(xin);
        const int oh = st.outputs[0];
        float *op = plan.handleData(oh);
        std::memcpy(op, y.flat(), kOutElems * sizeof(float));
        perStep[si].assign(op, op + kOutElems);
    }
}

/* ---------------- ① 计划读数 ---------------- */
static EvalPlan testPlanReadings()
{
    std::printf("\n[A] 线性链 %d 层 (每层输出 %zu 个 float), 计划读数\n", kLayers, kOutElems);
    EvalPlan plan = buildChainPlan();
    CHECK(plan.finalize());
    CHECK(plan.stepCount() == (std::size_t)kLayers);

    const double ratio = (plan.naiveBytes() > 0)
                             ? (double)plan.peakBytes() / (double)plan.naiveBytes()
                             : 0.0;
    std::printf("    peakBytes  = %zu\n", plan.peakBytes());
    std::printf("    naiveBytes = %zu\n", plan.naiveBytes());
    std::printf("    peak/naive = %.4f\n", ratio);
    std::printf("    bufferCount = %zu   allocationCount = %zu\n", plan.bufferCount(),
                plan.allocationCount());
    for (std::size_t i = 0; i < plan.slots().size(); ++i) {
        std::printf("    slot[%zu]: %zu bytes (arena ringIndex=%zu)\n", i, plan.slots()[i].bytes,
                    plan.slots()[i].ringIndex);
    }
    /* 复用必须真的发生: 8 层同形中间量最多占 2 个槽 (当前层 + 上一层的输入) */
    CHECK(plan.peakBytes() < plan.naiveBytes());
    CHECK(plan.peakBytes() * 4 <= plan.naiveBytes());
    CHECK(plan.bufferCount() <= 3);
    CHECK(plan.outputHandle() == (int)kLayers);   /* 句柄 0 是输入, 之后每层一个 */
    CHECK(plan.handles()[(std::size_t)plan.outputHandle()].keep);
    return plan;
}

/* ---------------- ② 计划执行 vs 手工逐层执行 ---------------- */
static void testPlanMatchesManual()
{
    std::printf("\n[B] 计划执行 vs 手工逐层执行 (1e-6)\n");
    std::vector<std::unique_ptr<RL::layers::Linear>> ls;
    for (int i = 0; i < kLayers; ++i) {
        ls.emplace_back(new RL::layers::Linear(kDim, kDim, true, 0x1000u + (unsigned)i));
    }

    std::vector<float> hostIn(kOutElems);
    fillDeterministic(hostIn, 0xBEEFu);

    /* 手工通道: 直接串起来调 forward */
    std::vector<std::vector<float>> manual(kLayers);
    Tensor x = Tensor::fromHost(hostIn.data(), Shape{kBatch, kDim});
    for (int i = 0; i < kLayers; ++i) {
        const Tensor y = ls[(std::size_t)i]->forward(x);
        manual[(std::size_t)i].assign(y.flat(), y.flat() + kOutElems);
        x = Tensor::fromHost(manual[(std::size_t)i].data(), Shape{kBatch, kDim});
    }

    /* 待测通道: 只按计划跑 */
    EvalPlan plan = buildChainPlan();
    CHECK(plan.finalize());
    std::vector<std::vector<float>> viaPlan;
    runPlan(plan, hostIn, ls, viaPlan);
    CHECK(viaPlan.size() == (std::size_t)kLayers);

    double worst = 0.0;
    long worstStep = -1;
    long worstIdx = -1;
    float worstPlanValue = 0.0f;
    float worstManualValue = 0.0f;
    for (std::size_t si = 0; si < viaPlan.size(); ++si) {
        for (std::size_t i = 0; i < kOutElems; ++i) {
            const double d = std::fabs((double)viaPlan[si][i] - (double)manual[si][i]);
            /* 规则 4: 最坏点必须打印坐标与两侧的值 —— 差为 0 时也要打印一个真实坐标 */
            if (worstStep < 0 || d > worst) {
                worst = d;
                worstStep = (long)si;
                worstIdx = (long)i;
                worstPlanValue = viaPlan[si][i];
                worstManualValue = manual[si][i];
            }
        }
    }
    std::printf("    max|Δ| = %.3e  最坏点: step %ld / 元素 %ld  (计划 %.9g vs 手工 %.9g)\n",
                worst, worstStep, worstIdx, (double)worstPlanValue, (double)worstManualValue);
    CHECK(worst <= 1e-6);
    /* 同一批层、同一份权重、同样的累加顺序 ⇒ 期望逐位相同 */
    CHECK(worst == 0.0);
}

/* ---------------- ③ 同一 plan 跑 100 次 ---------------- */
static void testRerunDoesNotGrow()
{
    std::printf("\n[C] 同一 plan 复跑 100 次 (bufferCount / allocationCount 不增长)\n");
    std::vector<std::unique_ptr<RL::layers::Linear>> ls;
    for (int i = 0; i < kLayers; ++i) {
        ls.emplace_back(new RL::layers::Linear(kDim, kDim, true, 0x1000u + (unsigned)i));
    }
    std::vector<float> hostIn(kOutElems);
    fillDeterministic(hostIn, 0xBEEFu);

    EvalPlan plan = buildChainPlan();
    CHECK(plan.finalize());
    std::vector<std::vector<float>> first;
    runPlan(plan, hostIn, ls, first);

    const std::size_t bc0 = plan.bufferCount();
    const std::size_t ac0 = plan.allocationCount();
    const std::size_t peak0 = plan.peakBytes();
    bool stable = true;
    bool sameOut = true;
    for (int it = 0; it < 100; ++it) {
        if (!plan.finalize()) { stable = false; break; }
        std::vector<std::vector<float>> again;
        runPlan(plan, hostIn, ls, again);
        if (plan.bufferCount() != bc0 || plan.allocationCount() != ac0 ||
            plan.peakBytes() != peak0) {
            stable = false;
        }
        for (std::size_t si = 0; si < again.size(); ++si) {
            if (std::memcmp(again[si].data(), first[si].data(), kOutElems * sizeof(float)) != 0) {
                sameOut = false;
            }
        }
    }
    std::printf("    首轮: bufferCount=%zu allocationCount=%zu peakBytes=%zu;\n", bc0, ac0, peak0);
    std::printf("    100 轮后: bufferCount=%zu allocationCount=%zu peakBytes=%zu\n",
                plan.bufferCount(), plan.allocationCount(), plan.peakBytes());
    CHECK(stable);
    CHECK(sameOut);
}

/* ---------------- ④ 非法计划必须响亮失败 ---------------- */
static void testInvalidPlan()
{
    std::printf("\n[D] 非法计划 (消费尚未产出的句柄)\n");
    EvalPlan plan((std::int64_t)kOutElems);
    const int h = plan.addLayer(0, {0}, kOutElems, false);
    /* 第 1 层消费第 2 层的输出: 违反拓扑序 */
    const int h2 = plan.addLayer(1, {h}, kOutElems, false);
    plan.addLayer(2, {h2 + 1}, kOutElems, false);
    CHECK(!plan.finalize());
    std::printf("    error: %s\n", plan.error().c_str());
    CHECK(!plan.error().empty());

    /* 额外的外部输入句柄: 不分配槽, 但能被消费 */
    EvalPlan p2((std::int64_t)kOutElems);
    const int a = p2.addInput((std::int64_t)kOutElems);   /* 句柄 1 */
    CHECK(a == 1);
    const int o = p2.addLayer(0, {0, a}, kOutElems, true);
    CHECK(p2.finalize());
    CHECK(p2.handleData(0) == nullptr);    /* 外部输入不占槽 */
    CHECK(p2.handleData(a) == nullptr);
    CHECK(p2.handleData(o) != nullptr);
    CHECK(p2.bufferCount() == 1);
}

/* ---------------- ⑤ 分支图: 与"理论下界"比较（A5/C7 的结项读数） ----------------
 *
 * 台账 A5/C7 的原文是"`EvalPlan` 只到槽级复用 … 再压需偏移打包或显式建分支合并"。
 * 这条要用**下界**来判：一个计划的任何分配方案都不可能低于
 *      bound = max_step Σ_{本步处于生命周期内的中间量} 对齐字节数
 * （同一步里，层要读输入同时写输出 ⇒ 这两块必须同时存在）。
 * 于是 `peakBytes / bound == 1` 就说明"偏移打包没有空间可挖"——不必再实现它。
 *
 * 本节的图刻意做成 **两分支 + 合并**（两条支路的输出都被合并步消费）：
 *      h0 → A → hA ┐
 *      h0 → B → hB ┴→ M → hM(keep)
 * 生命周期: hA=[0,2] hB=[1,2] hM=[2,2..]，所以 step 2 上三者同时活着 ⇒ 下界 = 3 块。
 */
static std::size_t liveLowerBound(const EvalPlan &plan)
{
    const std::vector<EvalPlan::Handle> &hs = plan.handles();
    const std::vector<EvalPlan::Step> &steps = plan.steps();
    std::vector<std::int64_t> producedAt(hs.size(), -1);
    for (std::size_t si = 0; si < steps.size(); ++si) {
        for (int h : steps[si].outputs) { producedAt[(std::size_t)h] = (std::int64_t)si; }
    }
    std::size_t bound = 0;
    for (std::size_t si = 0; si < steps.size(); ++si) {
        std::size_t live = 0;
        for (std::size_t h = 0; h < hs.size(); ++h) {
            if (hs[h].external) { continue; }
            const std::int64_t p = producedAt[h];
            if (p < 0 || p > (std::int64_t)si) { continue; }
            const std::int64_t last = hs[h].lastUse < 0 ? p : hs[h].lastUse;
            if ((std::int64_t)si > last) { continue; }
            const std::size_t elems = (std::size_t)((hs[h].elems + 15) / 16 * 16);
            live += elems * sizeof(float);
        }
        if (live > bound) { bound = live; }
    }
    return bound;
}

static void testBranchGraphBound()
{
    std::printf("\n[E] 分支图 (两分支 + 合并): peakBytes vs 理论下界\n");
    EvalPlan plan((std::int64_t)kOutElems);
    const int hA = plan.addLayer(0, {plan.inputHandle()}, kOutElems, false);
    const int hB = plan.addLayer(1, {plan.inputHandle()}, kOutElems, false);
    const int hM = plan.addLayer(2, {hA, hB}, kOutElems, true);
    CHECK(plan.finalize());
    CHECK(hM == (int)plan.outputHandle());

    const std::size_t bound = liveLowerBound(plan);
    const double ratio = bound > 0 ? (double)plan.peakBytes() / (double)bound : 0.0;
    std::printf("    peakBytes = %zu, 理论下界 = %zu, peak/bound = %.4f\n",
                plan.peakBytes(), bound, ratio);
    std::printf("    naiveBytes = %zu, bufferCount = %zu\n", plan.naiveBytes(),
                plan.bufferCount());
    CHECK(plan.peakBytes() >= bound);            /* 不可能低于下界 */
    CHECK(ratio <= 1.05);                        /* 已经贴着下界 ⇒ 偏移打包无可挖空间 */
    /* naive 对照: 三块中间量各占一块 = 3 块 ⇒ 这一档本来就没有"复用"可言 */
    CHECK(plan.peakBytes() == plan.naiveBytes());

    /* 另造一个**尺寸递减**的链（大 → 中 → 小），看 best-fit 复用有没有浪费 */
    {
        EvalPlan p3((std::int64_t)kOutElems);
        const int a1 = p3.addLayer(0, {p3.inputHandle()}, (std::size_t)kOutElems, false);
        const int a2 = p3.addLayer(1, {a1}, (std::size_t)kOutElems / 2, false);
        const int a3 = p3.addLayer(2, {a2}, (std::size_t)kOutElems / 4, true);
        CHECK(p3.finalize());
        const std::size_t b3 = liveLowerBound(p3);
        const double r3 = b3 > 0 ? (double)p3.peakBytes() / (double)b3 : 0.0;
        std::printf("    递减链 (1x → 1/2x → 1/4x): peak %zu / bound %zu = %.4f"
                    " (naive %zu, buffers %zu)\n",
                    p3.peakBytes(), b3, r3, p3.naiveBytes(), p3.bufferCount());
        CHECK(p3.peakBytes() >= b3);
        CHECK(r3 <= 1.05);
        (void)a3;
    }
}

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("==== RL::evaluate 执行计划 [S1] ====\n");
    testPlanReadings();
    testPlanMatchesManual();
    testRerunDoesNotGrow();
    testInvalidPlan();
    testBranchGraphBound();
    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
