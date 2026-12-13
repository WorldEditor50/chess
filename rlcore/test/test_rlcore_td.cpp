/*
 * ============================================================================
 *  test_rlcore_td.cpp - T2: Batch 的 gamma + terminal/truncated 语义 + TD 目标
 * ============================================================================
 *
 *  规格: rlcore/docs/c3_alg_replication_plan_2026_12.md 的 A2 前置项 T2。
 *  待测实现: `alg::Batch`（gamma 注入 + 逐行 truncated 记录）与 `alg::td` 的
 *  `classifyRowEnd` / `makeTdTarget`。
 *
 *  参考通道（规则 4/5: 必须写清"是谁的实现"）:
 *    `refTarget()` 是**本文件自带的一行标量参考实现**（只吃 6 个标量的纯函数，
 *    不碰 Batch、不碰 td.h），表达式与生产实现**分别写**一遍（不是复制粘贴同一行）。
 *    对拍是**逐位**的（max|Δ| 必须严格 0），并打印最坏点下标 + 两侧的值 + 判据 + 比值。
 *
 *  闸门:
 *    [A] terminal 行目标**严格 = r**；truncated 行目标 = r + γ·V(s')
 *        —— 与 `refTarget()` 逐位比（含 6 行覆盖全部分类的人造批 + 随机批）
 *    [B] `hasNextStates == false` 的行必须当 terminal: 专门构造 v_next = 12345 / 999
 *        的行，断言目标**严格等于 r**（若哪天有人"顺手"用 v_next，这一条立刻红）
 *    [C] γ 的两个边界: γ=0 ⇒ truncated 行目标 = r；γ=1 ⇒ 目标 = r + V(s')
 *    [D] 与"把 same 逻辑写进测试的参考实现"逐项比 + 统计计数（BatchStats 与
 *        TdTargetStats）自洽（三类相加 == samples）
 *    [E] 响亮失败 + 出参覆盖写（规则 6）+ gamma 从 Batch 注入（默认 0.99 可改）
 *    [F] 反例闸门: `src/alg/td.h` 里不含 0.99 这类折扣字面量（gamma 只能注入）
 * ============================================================================
 */
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "fixtures/alg/batch.h"
#include "fixtures/alg/sample.h"
#include "fixtures/alg/td.h"
#include "data/tensor.h"

using RL::Shape;
using RL::Tensor;
using RL::alg::Batch;
using RL::alg::Sample;
using RL::alg::TdTargetStats;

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

/* ============================================================================
 *  工具
 * ============================================================================ */
static const int kIn = 3;
static const int kAct = 4;

static void fillDeterministic(Tensor &t, unsigned seed, float lo, float hi)
{
    float *p = t.flat();
    unsigned s = seed ? seed : 1u;
    for (int64_t i = 0; i < t.numel(); ++i) {
        s = s * 1664525u + 1013904223u;
        const float u = (float)((s >> 8) & 0xFFFF) / 65536.0f;
        p[i] = lo + u * (hi - lo);
    }
}

/* 造一条样本 (target = action 0 的 one-hot; 掩码不给 ⇒ Batch 按"全合法"处理) */
static Sample makeSample(unsigned seed, float reward, float nextValue, bool done, bool truncated,
                         bool withNext)
{
    Sample s;
    Tensor x(Shape{kIn});
    fillDeterministic(x, seed, -1.0f, 1.0f);
    s.setState(x);
    if (withNext) {
        Tensor nx(Shape{kIn});
        fillDeterministic(nx, seed ^ 0x5A5Au, -1.0f, 1.0f);
        s.setNextState(nx);
    }
    s.reward = reward;
    s.nextValue = nextValue;
    s.done = done;
    s.truncated = truncated;
    s.setTargetAction(0);
    return s;
}

/*
 *  独立参考实现: 一行标量 → 目标。**不**读 Batch, 表达式单独写一遍:
 *      terminal  ⇐ (done && !truncated) || !hasNext
 *      y = terminal ? r : (float)((double)r + (double)γ·(double)v_next)
 */
static float refTarget(float r, float vNext, float gamma, bool done, bool truncated, bool hasNext)
{
    if (!hasNext) { return r; }              /* 没有 s' ⇒ 只能按终局 */
    if (done && !truncated) { return r; }    /* 真终局 */
    return (float)((double)r + (double)gamma * (double)vNext);
}

/*
 *  逐位对拍: 打印最坏点下标 + 两侧的值 + |D| + 判据 + 比值 (规则 4)。
 *  判据是 0（逐位相同）, 所以比值只有 0 或 inf。
 */
static bool cmpTargets(const char *what, const std::vector<float> &got,
                       const std::vector<float> &ref)
{
    if (got.size() != ref.size()) {
        std::printf("  [FAIL] %s: 长度 %zu vs %zu\n", what, got.size(), ref.size());
        ++g_fail;
        return false;
    }
    double worst = -1.0;
    std::size_t wi = 0;
    int bad = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = std::fabs((double)got[i] - (double)ref[i]);
        if (d > 0.0) { ++bad; }
        if (d > worst) {
            worst = d;
            wi = i;
        }
    }
    const bool ok = (bad == 0);
    std::printf("  [%s] %-30s n=%-3zu worst@%zu: 实现=%.9g 参考=%.9g |D|=%.3g 判据=0 比值=%s\n",
                ok ? " OK " : "FAIL", what, got.size(), wi, ok ? (double)ref[wi] : (double)got[wi],
                (double)ref[wi], ok ? 0.0 : worst, ok ? "0.00" : "inf");
    if (ok) { ++g_pass; } else { ++g_fail; }
    return ok;
}

/* ============================================================================
 *  [A] 六行覆盖全部分类的人造批: terminal 严格 = r, truncated = r + γ·v
 * ============================================================================ */
struct RowSpec
{
    float r;
    float vNext;
    bool done;
    bool truncated;
    bool withNext;
    const char *kind;   /* 读数里打印的分类标签 */
};

static const RowSpec kRows[6] = {
    {1.0f, 2.0f, false, false, true, "续行(有 s')"},
    {-1.0f, 55.0f, true, false, false, "真终局(无 s')"},
    {0.5f, 3.0f, true, true, true, "截断+done(有 s')"},
    {2.0f, 12345.0f, false, true, false, "截断(无 s') ⇒ 强制终局"},
    {-0.25f, 999.0f, false, false, false, "续行(无 s') ⇒ 强制终局"},
    {0.75f, 7.0f, true, false, true, "真终局(带 s' 也不 bootstrap)"},
};

static void buildRowBatch(Batch &b)
{
    for (int i = 0; i < 6; ++i) {
        const RowSpec &s = kRows[i];
        const int64_t row = b.add(makeSample(0x11u + (unsigned)i * 7u, s.r, s.vNext, s.done,
                                             s.truncated, s.withNext));
        if (row < 0) { std::printf("  [FAIL] 第 %d 行被拒收\n", i); ++g_fail; }
    }
}

static void testTerminalVsTruncated(void)
{
    std::printf("\n==== [A] terminal 目标严格 = r; truncated 目标 = r + γ·V(s') ====\n");
    Batch b(kIn, kAct);
    buildRowBatch(b);
    CHECK(b.size() == 6);

    const float gamma = b.gamma();
    std::printf("  读数: batch.gamma() = %.9g (构造参数默认值), size=%lld\n", (double)gamma,
                (long long)b.size());

    std::vector<float> got;
    const TdTargetStats st = RL::alg::makeTdTarget(got, b);

    /* 参考: 逐行标量表达式 (独立写一遍) */
    std::vector<float> ref;
    for (int i = 0; i < 6; ++i) {
        ref.push_back(refTarget(kRows[i].r, kRows[i].vNext, gamma, kRows[i].done,
                                kRows[i].truncated, kRows[i].withNext));
    }
    cmpTargets("TD 目标(人造批 6 行)", got, ref);

    std::printf("  读数: 逐行 目标=[");
    for (int i = 0; i < 6; ++i) {
        std::printf("%.7g%s", (double)got[(std::size_t)i], (i + 1 == 6) ? "]\n" : " ");
    }
    for (int i = 0; i < 6; ++i) {
        std::printf("       行 %d %-28s r=%-8.6g v_next=%-10.6g ⇒ 目标=%.6g\n", i, kRows[i].kind,
                    (double)kRows[i].r, (double)kRows[i].vNext, (double)got[(std::size_t)i]);
    }

    /* 逐行的硬断言 (不依赖参考通道) */
    CHECK(got[0] == (float)((double)1.0 + (double)gamma * 2.0));  /* 续行: bootstrap */
    CHECK(got[1] == -1.0f);                                        /* 终局: 严格 = r, 不看 55.0 */
    CHECK(got[2] == (float)((double)0.5 + (double)gamma * 3.0));   /* 截断: 必须 bootstrap */
    CHECK(got[3] == 2.0f);                                         /* 缺 s' ⇒ 严格 = r (不是 r+γ·12345) */
    CHECK(got[4] == -0.25f);                                       /* 缺 s' ⇒ 严格 = r (不是 r+γ·999) */
    CHECK(got[5] == 0.75f);                                        /* 真终局带 s' 也不 bootstrap */

    /* 统计计数自洽 */
    std::printf("  读数: TdTargetStats rows=%lld terminal=%lld bootstrapped=%lld truncated=%lld "
                "forcedTerminal=%lld conflicting=%lld\n",
                (long long)st.rows, (long long)st.terminal, (long long)st.bootstrapped,
                (long long)st.truncated, (long long)st.forcedTerminal,
                (long long)st.conflictingFlags);
    CHECK(st.rows == 6);
    CHECK(st.terminal == 4);          /* 行 1,3,4,5 */
    CHECK(st.bootstrapped == 2);      /* 行 0,2 */
    CHECK(st.terminal + st.bootstrapped == st.rows);
    CHECK(st.truncated == 2);         /* 行 2,3 */
    CHECK(st.forcedTerminal == 2);    /* 行 3,4 */
    CHECK(st.conflictingFlags == 1);  /* 行 2 (done && truncated) */

    /* Batch 侧的输入分类计数: 三类相加 == samples */
    const RL::alg::BatchStats &bs = b.stats();
    std::printf("  读数: BatchStats samples=%lld terminal=%lld truncated=%lld continuing=%lld "
                "truncatedNoNext=%lld doneAndTruncated=%lld\n",
                (long long)bs.samples, (long long)bs.terminal, (long long)bs.truncated,
                (long long)bs.continuing, (long long)bs.truncatedNoNext,
                (long long)bs.doneAndTruncated);
    CHECK(bs.terminal + bs.truncated + bs.continuing == bs.samples);
    CHECK(bs.truncatedNoNext == 1);   /* 只有行 3 是"截断且无 s'" */
    CHECK(bs.doneAndTruncated == 1);

    /* classifyRowEnd 与 makeTdTarget 的口径一致 (同一个判定点) */
    for (int64_t r = 0; r < b.size(); ++r) {
        const RL::alg::RowEndInfo info = RL::alg::classifyRowEnd(b, r);
        const bool expectTerminal =
            !kRows[r].withNext || (kRows[r].done && !kRows[r].truncated);
        CHECK(info.terminal == expectTerminal);
    }
}

/* ============================================================================
 *  [B] hasNext == false ⇒ 必须当 terminal（不能拿 0/v_next bootstrap）
 * ============================================================================ */
static void testMissingNextState(void)
{
    std::printf("\n==== [B] hasNextStates==false ⇒ 强制 terminal（v_next 必须被忽略） ====\n");
    Batch b(kIn, kAct);
    /* 两行的 v_next 都是"要么大得离谱、要么就是 0"，照公式都会跑偏 */
    CHECK(b.add(makeSample(0x21u, 4.0f, 12345.0f, false, true, false)) == 0);   /* 截断 + 无 s' */
    CHECK(b.add(makeSample(0x22u, -2.5f, 0.0f, false, false, false)) == 1);     /* 续行 + 无 s' */
    CHECK(b.add(makeSample(0x23u, 1.5f, 0.0f, true, false, false)) == 2);       /* 真终局 + 无 s' */
    CHECK(b.hasNextStates()[0] == 0 && b.hasNextStates()[1] == 0 && b.hasNextStates()[2] == 0);

    std::vector<float> got;
    const TdTargetStats st = RL::alg::makeTdTarget(got, b, 0.99f);
    std::printf("  读数: 目标=[%.6g %.6g %.6g] (r=[4 -2.5 1.5]; 若误用 v_next ⇒ 行0 会是 %.6g)\n",
                (double)got[0], (double)got[1], (double)got[2], (double)(4.0f + 0.99f * 12345.0f));
    CHECK(got[0] == 4.0f);      /* 不是 4 + 0.99·12345 = 12225.55 */
    CHECK(got[1] == -2.5f);
    CHECK(got[2] == 1.5f);
    /* 行 1 的 v_next 恰好是 0 —— "r + γ·0 == r" 这种巧合正是静默错的伪装:
       所以还要查 forcedTerminal 计数, 而不是只看数值对不对 */
    CHECK(st.forcedTerminal == 2);   /* 行 0,1 (想要 bootstrap 却没 s') */
    CHECK(st.terminal == 3);
    CHECK(st.bootstrapped == 0);

    /* 与参考实现逐位比 */
    std::vector<float> ref{refTarget(4.0f, 12345.0f, 0.99f, false, true, false),
                          refTarget(-2.5f, 0.0f, 0.99f, false, false, false),
                          refTarget(1.5f, 0.0f, 0.99f, true, false, false)};
    cmpTargets("缺 s' 批 3 行", got, ref);

    /* nextStates() 那一行确实是 0（说明"数值巧合"的通道真的存在） */
    const Tensor ns = b.nextStates();
    bool allZero = true;
    for (int64_t r = 0; r < b.size(); ++r) {
        for (int64_t c = 0; c < kIn; ++c) {
            if (ns.at((int)r, (int)c) != 0.0f) { allZero = false; }
        }
    }
    std::printf("  读数: 缺 s' 的行在批里的 nextStates 全 0 = %d (所以\"看起来正常\"的风险是真的)\n",
                allZero ? 1 : 0);
    CHECK(allZero);
}

/* ============================================================================
 *  [C] γ 的两个边界 (0 与 1)
 * ============================================================================ */
static void testGammaBoundaries(void)
{
    std::printf("\n==== [C] γ=0 与 γ=1 两个边界 ====\n");
    Batch b(kIn, kAct);
    CHECK(b.add(makeSample(0x31u, 1.25f, 8.5f, false, false, true)) == 0);   /* 续行 */
    CHECK(b.add(makeSample(0x32u, -3.0f, 2.0f, true, true, true)) == 1);     /* 截断 + done */
    CHECK(b.add(makeSample(0x33u, 0.5f, -1.5f, true, false, false)) == 2);   /* 真终局 */

    std::vector<float> g0, g1;
    RL::alg::makeTdTarget(g0, b, 0.0f);
    RL::alg::makeTdTarget(g1, b, 1.0f);
    std::printf("  读数: γ=0 ⇒ [%.6g %.6g %.6g];  γ=1 ⇒ [%.6g %.6g %.6g]\n", (double)g0[0],
                (double)g0[1], (double)g0[2], (double)g1[0], (double)g1[1], (double)g1[2]);

    /* γ=0: bootstrap 项整项消失 ⇒ 所有行目标 = r */
    CHECK(g0[0] == 1.25f);
    CHECK(g0[1] == -3.0f);
    CHECK(g0[2] == 0.5f);
    /* γ=1: bootstrap 行 = r + v_next（终局行仍然只 = r） */
    CHECK(g1[0] == (float)((double)1.25 + 8.5));
    CHECK(g1[1] == (float)((double)-3.0 + 2.0));
    CHECK(g1[2] == 0.5f);

    /* 与参考实现逐位比 */
    std::vector<float> r0, r1;
    for (int i = 0; i < 3; ++i) {
        const float rw = (i == 0) ? 1.25f : (i == 1 ? -3.0f : 0.5f);
        const float vn = (i == 0) ? 8.5f : (i == 1 ? 2.0f : -1.5f);
        const bool d = (i != 0), t = (i == 1), hn = (i != 2);
        r0.push_back(refTarget(rw, vn, 0.0f, d, t, hn));
        r1.push_back(refTarget(rw, vn, 1.0f, d, t, hn));
    }
    cmpTargets("γ=0 逐行", g0, r0);
    cmpTargets("γ=1 逐行", g1, r1);

    /* setGamma 走同一条路: 与构造参数注入等价 */
    Batch b2(kIn, kAct, 0, 0.0f);
    CHECK(b2.gamma() == 0.0f);
    b2.setGamma(1.0f);
    CHECK(b2.gamma() == 1.0f);
}

/* ============================================================================
 *  [D] 与"写进测试的参考实现"逐项比 + 随机批 + 三类计数自洽
 * ============================================================================ */
static void testAgainstReference(void)
{
    std::printf("\n==== [D] 随机批: 与测试自带的参考实现逐项比 + 计数自洽 ====\n");
    const int N = 40;
    Batch b(kIn, kAct, 0, 0.97f);
    std::vector<float> rs, vs;
    std::vector<char> ds, ts, hs;
    unsigned s = 0x9E3779B9u;
    for (int i = 0; i < N; ++i) {
        s = s * 1664525u + 1013904223u;
        const float u = (float)((s >> 8) & 0xFFFF) / 65536.0f;
        s = s * 1664525u + 1013904223u;
        const float w = (float)((s >> 8) & 0xFFFF) / 65536.0f;
        const int kind = i % 4;               /* 0=续行 1=终局 2=截断 3=截断+done */
        const bool done = (kind == 1 || kind == 3);
        const bool trunc = (kind == 2 || kind == 3);
        const bool withNext = (i % 5 != 0);   /* 每 5 条漏一个 nextState */
        const float reward = (u - 0.5f) * 4.0f;
        const float vNext = (w - 0.5f) * 10.0f;
        CHECK(b.add(makeSample(0x100u + (unsigned)i, reward, vNext, done, trunc, withNext)) == i);
        rs.push_back(reward);
        vs.push_back(vNext);
        ds.push_back(done ? 1 : 0);
        ts.push_back(trunc ? 1 : 0);
        hs.push_back(withNext ? 1 : 0);
    }
    CHECK(b.size() == N);

    std::vector<float> got;
    const TdTargetStats st = RL::alg::makeTdTarget(got, b);   /* 用 batch.gamma() = 0.97 */
    std::vector<float> ref;
    for (int i = 0; i < N; ++i) {
        ref.push_back(refTarget(rs[(std::size_t)i], vs[(std::size_t)i], 0.97f,
                                ds[(std::size_t)i] != 0, ts[(std::size_t)i] != 0,
                                hs[(std::size_t)i] != 0));
    }
    cmpTargets("随机批 40 行 (γ=0.97)", got, ref);

    /* 手工按输入数一遍三类, 与 TdTargetStats 对齐 */
    int64_t expTerminal = 0, expBoot = 0, expTrunc = 0, expForced = 0, expConflict = 0;
    for (int i = 0; i < N; ++i) {
        const bool d = ds[(std::size_t)i] != 0, t = ts[(std::size_t)i] != 0,
                   hn = hs[(std::size_t)i] != 0;
        if (t) { ++expTrunc; }
        if (d && t) { ++expConflict; }
        if (!hn || (d && !t)) {
            ++expTerminal;
            if (!hn && !(d && !t)) { ++expForced; }
        } else {
            ++expBoot;
        }
    }
    std::printf("  读数: 手工数 terminal=%lld bootstrapped=%lld truncated=%lld forced=%lld "
                "conflict=%lld\n",
                (long long)expTerminal, (long long)expBoot, (long long)expTrunc,
                (long long)expForced, (long long)expConflict);
    std::printf("        TdTargetStats terminal=%lld bootstrapped=%lld truncated=%lld forced=%lld "
                "conflict=%lld\n",
                (long long)st.terminal, (long long)st.bootstrapped, (long long)st.truncated,
                (long long)st.forcedTerminal, (long long)st.conflictingFlags);
    CHECK(st.terminal == expTerminal);
    CHECK(st.bootstrapped == expBoot);
    CHECK(st.truncated == expTrunc);
    CHECK(st.forcedTerminal == expForced);
    CHECK(st.conflictingFlags == expConflict);
    CHECK(st.terminal + st.bootstrapped == N);

    /* 终局行的目标必须**逐位等于** reward (不看 v_next) */
    int64_t checked = 0;
    for (int i = 0; i < N; ++i) {
        const RL::alg::RowEndInfo info = RL::alg::classifyRowEnd(b, i);
        if (info.terminal) {
            CHECK(got[(std::size_t)i] == rs[(std::size_t)i]);
            ++checked;
        }
    }
    std::printf("  读数: 逐位核对 terminal 行 %lld 条 (目标 == reward)\n", (long long)checked);
    CHECK(checked == expTerminal);
}

/* ============================================================================
 *  [E] 响亮失败 + 出参覆盖写 + gamma 注入
 * ============================================================================ */
static void testErrorsAndApi(void)
{
    std::printf("\n==== [E] 响亮失败 / 出参覆盖写(规则 6) / gamma 注入 ====\n");
    Batch b(kIn, kAct);
    CHECK(b.add(makeSample(0x41u, 1.0f, 2.0f, false, false, true)) == 0);

    /* gamma 校验 */
    std::vector<float> out;
    CHECK_THROWS(RL::alg::makeTdTarget(out, b, -0.1f), std::invalid_argument);
    CHECK_THROWS(RL::alg::makeTdTarget(out, b, 1.5f), std::invalid_argument);
    CHECK_THROWS(RL::alg::makeTdTarget(out, b, std::numeric_limits<float>::quiet_NaN()),
                 std::invalid_argument);
    CHECK_THROWS(Batch(kIn, kAct, 0, -0.5f), std::invalid_argument);
    CHECK_THROWS(Batch(kIn, kAct, 0, 2.0f), std::invalid_argument);
    {
        Batch bt(kIn, kAct);
        CHECK_THROWS(bt.setGamma(std::numeric_limits<float>::quiet_NaN()), std::invalid_argument);
        CHECK_THROWS(bt.setGamma(-1.0f), std::invalid_argument);
        CHECK(bt.gamma() == 0.99f);   /* 失败不改旧值 */
    }
    CHECK_THROWS(RL::alg::classifyRowEnd(b, 1), std::out_of_range);
    CHECK_THROWS(RL::alg::classifyRowEnd(b, -1), std::out_of_range);

    /* 出参是**覆盖写**: 传一个更长的旧向量也不许 append（规则 6） */
    {
        std::vector<float> dirty(7, 1234.0f);
        RL::alg::makeTdTarget(dirty, b, 0.5f);
        std::printf("  读数: 出参 size %zu (期望 1, 说明是覆盖写而不是 append)\n", dirty.size());
        CHECK(dirty.size() == 1);
        CHECK(dirty[0] == (float)((double)1.0 + 0.5 * 2.0));
        /* 同一个出参连调两次（换 gamma）: 值必须跟着换，不残留上一次 */
        RL::alg::makeTdTarget(dirty, b, 1.0f);
        CHECK(dirty.size() == 1);
        CHECK(dirty[0] == (float)((double)1.0 + 1.0 * 2.0));
    }

    /* 空批: 目标为空、不抛异常 */
    {
        Batch empty(kIn, kAct);
        std::vector<float> e;
        const TdTargetStats st = RL::alg::makeTdTarget(e, empty, 0.9f);
        CHECK(e.empty());
        CHECK(st.rows == 0);
    }

    /* gamma 从 Batch 注入: 默认 0.99, 构造参数可改, makeTdTarget(out, b) 跟随 */
    {
        Batch d(kIn, kAct);
        CHECK(d.gamma() == 0.99f);
        Batch e(kIn, kAct, 0, 0.5f);
        CHECK(e.gamma() == 0.5f);
        CHECK(e.add(makeSample(0x51u, 2.0f, 4.0f, false, false, true)) == 0);
        std::vector<float> o1, o2;
        RL::alg::makeTdTarget(o1, e);                 /* 用 e.gamma() = 0.5 */
        RL::alg::makeTdTarget(o2, e, 0.25f);          /* 显式覆盖 */
        std::printf("  读数: 用 batch.gamma()=%.6g ⇒ %.6g;  显式 γ=0.25 ⇒ %.6g\n",
                    (double)e.gamma(), (double)o1[0], (double)o2[0]);
        CHECK(o1[0] == (float)((double)2.0 + 0.5 * 4.0));
        CHECK(o2[0] == (float)((double)2.0 + 0.25 * 4.0));
        e.setGamma(1.0f);
        std::vector<float> o3;
        RL::alg::makeTdTarget(o3, e);
        CHECK(o3[0] == (float)((double)2.0 + 1.0 * 4.0));
    }

    /* Sample 的 truncated 走深拷贝: 改原样本不影响批 */
    {
        Batch bd(kIn, kAct);
        Sample s = makeSample(0x61u, 3.0f, 1.0f, false, true, true);
        CHECK(s.isTerminal() == false);
        CHECK(bd.add(s) == 0);
        s.truncated = false;
        s.done = true;
        CHECK(bd.truncateds()[0] == 1);   /* 批里仍是截断 */
        std::vector<float> o;
        RL::alg::makeTdTarget(o, bd, 0.9f);
        CHECK(o[0] == (float)((double)3.0 + 0.9 * 1.0));
        CHECK(Sample().isTerminal() == false);
        Sample t2;
        t2.done = true;
        CHECK(t2.isTerminal() == true);
        t2.truncated = true;
        CHECK(t2.isTerminal() == false);
    }
}

/* ============================================================================
 *  [F] 反例闸门: src/alg/td.h 里不许有折扣字面量
 * ============================================================================ */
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

static bool isIdentChar(char c) { return std::isalnum((unsigned char)c) != 0 || c == '_'; }

static int scanForBanned(const std::string &path, const std::vector<std::string> &banned,
                         bool quiet)
{
    std::ifstream in(path, std::ios::binary);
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
                        std::printf("    [反例闸门] %s:%d 出现禁用字面量 %s: %s\n", path.c_str(),
                                    lineNo, tok.c_str(), line.c_str());
                    }
                }
                pos = line.find(tok, end);
            }
        }
    }
    return hits;
}

static void testNoHardcodedGamma(void)
{
    /* [C12 执行后] 这两个文件已从 src/alg 搬到 test/fixtures/alg（零生产消费者 ⇒ 契约样本） */
    std::printf("\n==== [F] 反例闸门: test/fixtures/alg/td.h 里没有折扣字面量 ====\n");
    const std::string tdPath = sourcePath("test/fixtures/alg/td.h");
    const std::string batchPath = sourcePath("test/fixtures/alg/batch.h");
    std::printf("    待扫: %s (必须 0 命中)\n", tdPath.c_str());
    std::printf("    对照: %s (默认值 0.99 只允许出现在这里的构造参数上)\n", batchPath.c_str());

    /* td.h 是算法侧的唯一判定点: 折扣只能由调用方注入, 不许自带默认值 */
    const std::vector<std::string> banned{"0.99", "0.9f", "0.95"};
    const int tdHits = scanForBanned(tdPath, banned, false);
    std::printf("    读数: td.h 命中 %d (必须 0)\n", tdHits);
    CHECK(tdHits == 0);

    /* 对照: batch.h 里**恰好**有一处 0.99 (默认参数), 证明扫描器真的会命中 */
    const int batchHits = scanForBanned(batchPath, std::vector<std::string>{"0.99"}, true);
    std::printf("    读数: batch.h 命中 0.99 共 %d (期望 >=1: 默认值就该在这里)\n", batchHits);
    CHECK(batchHits >= 1);

    /* 扫描器自检: 用一个必然出现的词扫 td.h, 必须 >0 */
    const int selfHits = scanForBanned(tdPath, std::vector<std::string>{"gamma"}, true);
    std::printf("    自检(应 >0): 用 gamma 扫 td.h -> 命中 %d\n", selfHits);
    CHECK(selfHits > 0);
}

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("==== RL::alg TD 目标: gamma + terminal/truncated 语义 [T2] ====\n");
    testTerminalVsTruncated();
    testMissingNextState();
    testGammaBoundaries();
    testAgainstReference();
    testErrorsAndApi();
    testNoHardcodedGamma();
    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
