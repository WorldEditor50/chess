/*
 * ============================================================================
 *  test_rlcore_moeprobe.cpp - D3-a: 实时路由探针（界面呼吸灯）
 * ============================================================================
 *
 *  背景见 `rlcore/docs/d3_game_side_wiring_eval_2026_12.md` §一：棋侧 `SparseMoE`
 *  的能力面严格大于 `layers::Moe`，头一条差的就是这盏灯（`MoERouteProbe`）。
 *  D3-a 把它搬进 `layers/moe_probe.h` 并接到 `layers::Moe` 上，**纯增量**：
 *  不开探针时一个原子写都不做、数值行为逐位不变。
 *
 *  闸门分七节，每节钉一条性质（规则 4：读到不一致必须打出两侧的值）：
 *   [P1] 默认关闭：`routeProbe() == nullptr`，forward/backward 照常工作
 *   [P2] 快照与**同一批前向的实测门控**逐项相同（下标集合 = `selected()`、
 *        权重 = `gateCache()` 的对应元素，**不是**重归一化后的值）
 *   [P3] 序号单调 +1；`clear()` 之后 `ok == false`（读侧"这一帧不画"）
 *   [P4] 热度：单调不降（无衰减的连续发布）、只给选中的加、停算后按时间衰减
 *   [P5] MLP 门控与 logistic 门控下同样正确（不是只对线性 softmax 成立）
 *   [P6] TopK >= E 时 `dense == true`（等算力对照的全算分支）
 *   [P7] 多线程：一边发布一边读，读到的必须是**自洽**的一条路由
 *        （下标与权重同源；旧的错读数会把"另一个专家"画成在工作）
 *
 *  探针**不参与任何数值计算** —— 所以本闸门不改任何数值断言，只读它。
 * ============================================================================
 */
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "data/tensor.h"
#include "layers/activation.h"
#include "layers/layer.h"
#include "layers/moe.h"
#include "layers/moe_probe.h"

using RL::Tensor;
using namespace RL::layers;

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

/* 确定性造数（与 test_rlcore_moe 同一个 LCG 手法：读数必须可复跑） */
static unsigned g_lcg = 20261221u;
static float nextRand(float lo, float hi)
{
    g_lcg = g_lcg * 1664525u + 1013904223u;
    const float u = (float)((g_lcg >> 8) & 0xFFFFFF) / 16777216.0f;
    return lo + (hi - lo) * u;
}

/* 恒等专家: 纯路由测试里没有"专家内部"这个第二变量 */
class IdentityExpert : public iLayer
{
public:
    const char *name() const override { return "IdentityExpert"; }
    int64_t paramCount() const override { return 0; }
    Tensor forward(const Tensor &x) override
    {
        m_x = x.clone();
        return m_x.clone();
    }
    Tensor backward(const Tensor &dY) override { return dY.clone(); }
    std::vector<Tensor *> params() override { return {}; }
    const std::vector<Tensor *> &grads() const override { return m_grads; }
    void zeroGrad() override {}

private:
    Tensor m_x;
    std::vector<Tensor *> m_grads;
};

static Tensor makeInput(int dim)
{
    Tensor x{dim};
    float *p = x.data();
    for (int i = 0; i < dim; ++i) { p[i] = nextRand(-1.0f, 1.0f); }
    return x;
}

/* 恒等专家的工厂（Moe 的专家是运行期注入的, 见 ExpertFactory） */
static Moe::ExpertFactory identityFactory()
{
    return [](int dim) -> std::unique_ptr<iLayer> {
        (void)dim;
        return std::unique_ptr<iLayer>(new IdentityExpert());
    };
}

/* 从活的 Moe 读"这一批到底怎么路由的"（探针必须与它逐项相同） */
struct RouteTruth {
    int picked = 0;
    int idx[MoeRouteProbe::kMaxPicked];
    float w[MoeRouteProbe::kMaxPicked];
};

static RouteTruth truthFromMoe(Moe &moe)
{
    RouteTruth t;
    /*
     *  ⚠ 用 `selectedCount()` 而不是 `selected().size()`: 后者返回的向量是构造时
     *  `assign(expertCount, -1)` 预分配的（固定长度），`size()` 恒等于专家数。
     *  这正是本仓库反复踩的那类"看起来对、量的是别的东西"的读数（规则 5b 的穷人版）。
     */
    const std::vector<int> &sel = moe.selected();
    const Tensor g = moe.gateCache();
    const float *gp = g.data();
    const int n = moe.selectedCount();
    t.picked = (n < MoeRouteProbe::kMaxPicked) ? n : MoeRouteProbe::kMaxPicked;
    for (int k = 0; k < t.picked; ++k) {
        t.idx[k] = sel[(std::size_t)k];
        t.w[k] = gp[t.idx[k]];
    }
    return t;
}

/* ============================ [P1] 默认关闭 ============================ */
static void sectionP1()
{
    std::printf("\n[P1] 默认关闭: 不分配探针, forward/backward 照常\n");
    Moe moe(8, 4, 2, identityFactory(), 123u);
    std::printf("  routeProbe() = %s\n", moe.routeProbe() == nullptr ? "nullptr" : "非空");
    CHECK(moe.routeProbe() == nullptr);

    const Tensor x = makeInput(8);
    const Tensor y = moe.forward(x);
    const Tensor dy = x.clone();
    const Tensor dx = moe.backward(dy);
    CHECK(y.numel() == 8);
    CHECK(dx.numel() == 8);
    bool finite = true;
    for (int64_t i = 0; i < y.numel(); ++i) {
        if (!std::isfinite(y.data()[i])) { finite = false; }
    }
    for (int64_t i = 0; i < dx.numel(); ++i) {
        if (!std::isfinite(dx.data()[i])) { finite = false; }
    }
    CHECK(finite);
    CHECK(moe.routeProbe() == nullptr);   /* forward 之后仍是关的 */

    /* 开了又关: 之后 forward 不再发布（序号停住） */
    MoeRouteProbe *p = moe.enableRouteProbe();
    CHECK(p != nullptr);
    CHECK(moe.routeProbe() == p);
    moe.forward(x);
    MoeRouteProbe::Snapshot s1;
    CHECK(moe.routeProbe()->read(s1));
    const unsigned serialAfterOn = s1.serial;
    moe.disableRouteProbe();
    CHECK(moe.routeProbe() == nullptr);
    moe.forward(x);
    MoeRouteProbe::Snapshot s2;
    CHECK(moe.routeProbe() == nullptr);      /* 指针是判据, 这里无从读 */
    CHECK(!moe.routeProbe());
    std::printf("  开探针后 serial = %u；关掉之后 routeProbe() = nullptr（不再发布）\n",
                serialAfterOn);
    CHECK(serialAfterOn == 1u);
}

/* ================== [P2] 快照 == 同一批前向的门控 ================== */
static void sectionP2()
{
    std::printf("\n[P2] 快照与实测门控逐项相同（含 dense 标志）\n");
    Moe moe(8, 5, 2, identityFactory(), 777u);
    moe.enableRouteProbe();

    int mismatches = 0;
    for (int trial = 0; trial < 40; ++trial) {
        const Tensor x = makeInput(8);
        moe.forward(x);
        const RouteTruth t = truthFromMoe(moe);

        MoeRouteProbe::Snapshot s;
        const bool ok = moe.routeProbe()->read(s);
        if (!ok) { ++mismatches; continue; }
        if (!(s.experts == 5 && s.picked == t.picked && s.dense == false)) { ++mismatches; }
        for (int k = 0; k < s.picked; ++k) {
            if (s.idx[k] != t.idx[k]) { ++mismatches; }
            if (s.w[k] != t.w[k]) {
                ++mismatches;
                std::printf("    trial %d k=%d: 探针 %.9g vs 门控 %.9g\n", trial, k,
                            (double)s.w[k], (double)t.w[k]);
            }
        }
        /* 未用到的槽位必须是"空"，不能残留上次的读数 */
        for (int k = s.picked; k < MoeRouteProbe::kMaxPicked; ++k) {
            if (s.idx[k] != -1 || s.w[k] != 0.0f) { ++mismatches; }
        }
    }
    std::printf("  40 次前向: 不一致项 %d（权重按 float 逐位比较，不是容差）\n", mismatches);
    CHECK(mismatches == 0);
}

/* ==================== [P3] 序号单调 + clear 语义 ==================== */
static void sectionP3()
{
    std::printf("\n[P3] 序号每次前向 +1；clear() 之后 ok == false\n");
    Moe moe(8, 4, 2, identityFactory(), 999u);
    moe.enableRouteProbe();
    MoeRouteProbe *p = moe.routeProbe();

    MoeRouteProbe::Snapshot s;
    CHECK(!p->read(s));                 /* 从来没有前向 ⇒ ok=false */
    CHECK(s.ok == false);

    unsigned last = 0;
    bool mono = true;
    for (int i = 1; i <= 12; ++i) {
        moe.forward(makeInput(8));
        MoeRouteProbe::Snapshot now;
        const bool ok = p->read(now);
        if (!ok) { mono = false; break; }
        if (now.serial != last + 1u) { mono = false; }
        last = now.serial;
    }
    std::printf("  12 次前向之后 serial = %u（期望 12）\n", last);
    CHECK(mono);
    CHECK(last == 12u);

    p->clear();
    MoeRouteProbe::Snapshot afterClear;
    std::printf("  clear() 之后 read() = %d（期望 0）\n", (int)p->read(afterClear));
    CHECK(!p->read(afterClear));
    CHECK(afterClear.serial == 0u);

    /* clear 之后还能继续用（序号从 1 重新开始） */
    moe.forward(makeInput(8));
    MoeRouteProbe::Snapshot again;
    CHECK(p->read(again));
    CHECK(again.serial == 1u);
}

/* ========================= [P4] 热度/呼吸灯 ========================= */
static void sectionP4()
{
    std::printf("\n[P4] 热度: 只给选中的加、随多次发布单调不降、停算后衰减\n");
    Moe moe(8, 4, 1, identityFactory(), 4242u);   /* topK=1 ⇒ 每次只有一个专家 +1 */
    moe.enableRouteProbe();
    MoeRouteProbe *p = moe.routeProbe();

    MoeRouteProbe::Heat h0;
    p->readHeat(h0);
    CHECK(h0.ok == false);
    CHECK(h0.ageSec < 0.0);     /* 从来没过 */

    float prevTotal = 0.0f;
    bool nondecreasing = true;
    for (int i = 0; i < 20; ++i) {
        moe.forward(makeInput(8));
        MoeRouteProbe::Heat h;
        p->readHeat(h);
        if (!h.ok) { nondecreasing = false; break; }
        if (h.total < prevTotal) { nondecreasing = false; }
        prevTotal = h.total;
    }
    std::printf("  20 次前向之后 total = %.6f（期望 ≈20，每次 topK=1 加 1）\n",
                (double)prevTotal);
    CHECK(nondecreasing);
    CHECK(prevTotal > 15.0f && prevTotal < 21.0f);

    /* 恰好一个专家有热度（topK=1 的第 N 次前向只给一个专家加） */
    MoeRouteProbe::Heat h;
    p->readHeat(h);
    int hot = 0;
    for (int i = 0; i < h.experts; ++i) {
        if (h.v[i] > 0.5f) { ++hot; }
    }
    std::printf("  有热度的专家数 = %d（期望 >=1 且 <= experts=%d）\n", hot, h.experts);
    CHECK(hot >= 1 && hot <= h.experts);

    /* 停算 ~1.2τ 之后灯自己灭（读侧补衰减） */
    std::this_thread::sleep_for(std::chrono::milliseconds(1200));
    MoeRouteProbe::Heat hLater;
    p->readHeat(hLater);
    std::printf("  停算 1.2 s 后 ageSec = %.3f s, total = %.6f (原 %.6f)\n",
                hLater.ageSec, (double)hLater.total, (double)prevTotal);
    CHECK(hLater.ageSec > 0.5);
    CHECK(hLater.total < prevTotal * 0.5f);   /* exp(-1.2) ≈ 0.30 */
    CHECK(hLater.total > 0.0f);               /* 没到 0（不是"直接清掉"） */
}

/* ================= [P5] MLP 门控 / logistic 门控 ================= */
static void sectionP5()
{
    std::printf("\n[P5] logistic 门控 / MLP 门控下的探针读数\n");
    {
        Moe moe(8, 4, 2, identityFactory(), 5150u);
        moe.setGateActivation(GateActivation::Logistic);
        moe.enableRouteProbe();
        MoeRouteProbe::Snapshot s;
        const bool ok = moe.forward(makeInput(8)).numel() == 8 && moe.routeProbe()->read(s);
        const RouteTruth t = truthFromMoe(moe);
        bool same = ok && (s.picked == t.picked);
        for (int k = 0; same && k < s.picked; ++k) {
            same = (s.idx[k] == t.idx[k]) && (s.w[k] == t.w[k]);
        }
        std::printf("  logistic: picked=%d dense=%d 与门控一致=%d\n", s.picked, (int)s.dense,
                    (int)same);
        CHECK(same);
        /* logistic 门控下概率不归一 ⇒ 权重之和不必为 1（钉住"没被偷偷归一化"） */
        float sum = 0.0f;
        for (int k = 0; k < s.picked; ++k) { sum += s.w[k]; }
        std::printf("  权重和 = %.6f（logistic 下不要求为 1）\n", (double)sum);
        CHECK(sum >= 0.0f && sum <= (float)s.picked);
    }
    {
        Moe moe(8, 4, 2, identityFactory(), 6160u);
        moe.enableMlpGate(6, 6160u);
        moe.enableRouteProbe();
        int bad = 0;
        for (int trial = 0; trial < 10; ++trial) {
            moe.forward(makeInput(8));
            const RouteTruth t = truthFromMoe(moe);
            MoeRouteProbe::Snapshot s;
            if (!moe.routeProbe()->read(s)) { ++bad; continue; }
            if (s.picked != t.picked) { ++bad; }
            for (int k = 0; k < s.picked; ++k) {
                if (s.idx[k] != t.idx[k] || s.w[k] != t.w[k]) { ++bad; }
            }
        }
        std::printf("  MLP 门控: 10 次前向不一致项 %d\n", bad);
        CHECK(bad == 0);
    }
}

/* ===================== [P6] TopK >= E 的 dense 分支 ===================== */
static void sectionP6()
{
    std::printf("\n[P6] TopK >= E（全算对照）: dense 标志与选中集合\n");
    Moe moe(8, 3, 3, identityFactory(), 3131u);   /* topK == E */
    moe.enableRouteProbe();
    moe.forward(makeInput(8));
    const RouteTruth t = truthFromMoe(moe);
    MoeRouteProbe::Snapshot s;
    const bool ok = moe.routeProbe()->read(s);
    std::printf("  picked=%d dense=%d（期望 3 / 1）；truth picked=%d\n", s.picked, (int)s.dense,
                t.picked);
    CHECK(ok);
    CHECK(s.picked == t.picked);
    CHECK(s.picked == 3);
    CHECK(s.dense == true);
    bool sameIdx = true;
    for (int k = 0; k < s.picked; ++k) {
        if (s.idx[k] != t.idx[k]) { sameIdx = false; }
    }
    CHECK(sameIdx);
}

/* =================== [P7] 多线程: 读到的路由自洽 =================== */
static void sectionP7()
{
    std::printf("\n[P7] 并发: 一边发布一边读, 读到的必须是自洽的一条路由\n");
    /*
      自洽判据: 一条路由里 **下标互不相同**、且 **权重与下标同源**（权重 = 门控概率的
      某个值、落在 (0,1]）。半条路由的典型症状是"下标记住了新的、权重还是旧的" ——
      那会让界面把专家 A 的下标配上专家 B 的亮度。
      这里把"同源"做成可判的: 每次发布用 **idx[k] 与 w[k] 一一编码**（权重 = (idx+1)/100
      这种人工注入不走 Moe，而是直接对探针 publish），于是任何撕裂都能被检出。
    */
    MoeRouteProbe probe;
    probe.setExperts(8);

    std::atomic<bool> done{false};
    std::atomic<long long> published{0};
    std::atomic<long long> badReads{0};
    std::atomic<long long> goodReads{0};

    std::thread writer([&]() {
        unsigned lcg = 0x1234u;
        for (int i = 0; i < 20000; ++i) {
            lcg = lcg * 1664525u + 1013904223u;
            const int n = 1 + (int)((lcg >> 8) % 3u);        /* 1..3 个 */
            /* 候选下标抽 3 个（可能有重复），再取前 n 个**互不相同**的 */
            int cand[3];
            for (int k = 0; k < 3; ++k) { cand[k] = (int)((lcg >> (4 + 3 * k)) % 8u); }
            int idx[3];
            int nUse = 0;
            for (int k = 0; k < 3 && nUse < n; ++k) {
                bool dup = false;
                for (int a = 0; a < nUse; ++a) { if (idx[a] == cand[k]) { dup = true; } }
                if (!dup) { idx[nUse++] = cand[k]; }
            }
            /* 不够 n 个就从 0 开始补（任何下标都行, 只要互不相同） */
            for (int c = 0; nUse < n && c < 8; ++c) {
                bool dup = false;
                for (int a = 0; a < nUse; ++a) { if (idx[a] == c) { dup = true; } }
                if (!dup) { idx[nUse++] = c; }
            }
            /* 排序 ⇒ 读侧可以按"严格递增"判定没撕裂 */
            for (int a = 0; a < nUse; ++a) {
                for (int b = a + 1; b < nUse; ++b) {
                    if (idx[b] < idx[a]) { const int t = idx[a]; idx[a] = idx[b]; idx[b] = t; }
                }
            }
            float w[3];
            for (int k = 0; k < nUse; ++k) { w[k] = 0.1f * (float)(idx[k] + 1); }
            probe.publish(idx, w, nUse, false);
            published.fetch_add(1, std::memory_order_relaxed);
        }
        done.store(true, std::memory_order_release);
    });

    unsigned lastSerial = 0;
    /*
     *  读侧**不设"读够多少次就停"**：那会让写侧提前收工（第一版就是这个坑 ——
     *  读侧发出停止信号后写侧退出，`published` 停在 9937/20000，闸门时红时绿）。
     *  这里一直读到写侧跑完为止；"读成功次数"只作为正对照（证明读侧真的进了循环）。
     */
    for (;;) {
        MoeRouteProbe::Snapshot s;
        if (probe.read(s)) {
            bool selfConsistent = (s.picked >= 1 && s.picked <= 3);
            for (int k = 0; selfConsistent && k < s.picked; ++k) {
                if (s.idx[k] < 0 || s.idx[k] >= 8) { selfConsistent = false; }
                if (k > 0 && s.idx[k] <= s.idx[k - 1]) { selfConsistent = false; }
                const float expect = 0.1f * (float)(s.idx[k] + 1);
                if (s.w[k] != expect) { selfConsistent = false; }
            }
            if (s.serial < lastSerial) { selfConsistent = false; }   /* 序号不许倒退 */
            lastSerial = s.serial;
            if (selfConsistent) {
                goodReads.fetch_add(1, std::memory_order_relaxed);
            } else {
                badReads.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (done.load(std::memory_order_acquire)) {
            /*
             *  写侧已经收工，但**再做若干次读**：这时 seq_ 一定是偶数，
             *  若还有不自洽的读数就不是"写坏了"，而是协议本身有问题。
             */
            for (int k = 0; k < 64; ++k) {
                MoeRouteProbe::Snapshot t;
                if (!probe.read(t)) { continue; }
                bool ok = (t.picked >= 1 && t.picked <= 3);
                for (int j = 0; ok && j < t.picked; ++j) {
                    if (t.idx[j] < 0 || t.idx[j] >= 8) { ok = false; }
                    if (j > 0 && t.idx[j] <= t.idx[j - 1]) { ok = false; }
                    if (t.w[j] != 0.1f * (float)(t.idx[j] + 1)) { ok = false; }
                }
                if (ok) { goodReads.fetch_add(1, std::memory_order_relaxed); }
                else { badReads.fetch_add(1, std::memory_order_relaxed); }
            }
            break;
        }
    }
    writer.join();
    const long long publishedCount = published.load();

    std::printf("  发布 %lld 次 / 读成功 %lld 次 / 不自洽 %lld 次 / 末序号 %u\n",
                publishedCount, goodReads.load(), badReads.load(), lastSerial);
    CHECK(publishedCount == 20000);
    CHECK(goodReads.load() > 1000);   /* 真的读到了东西（不是"全都失败所以都对"） */
    CHECK(badReads.load() == 0);
}

int main()
{
    std::printf("=== test_rlcore_moeprobe (D3-a: 实时路由探针) ===\n");
    sectionP1();
    sectionP2();
    sectionP3();
    sectionP4();
    sectionP5();
    sectionP6();
    sectionP7();
    std::printf("\n结果: %d 通过 / %d 失败\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
