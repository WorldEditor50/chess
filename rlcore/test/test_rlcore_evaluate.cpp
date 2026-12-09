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

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("==== RL::evaluate 执行计划 [S1] ====\n");
    testPlanReadings();
    testPlanMatchesManual();
    testRerunDoesNotGrow();
    testInvalidPlan();
    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
