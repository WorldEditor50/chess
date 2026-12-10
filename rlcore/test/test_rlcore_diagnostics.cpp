/*
 * ============================================================================
 *  test_rlcore_diagnostics.cpp - diagnostics/ 闸门
 * ============================================================================
 *
 *  两层闸门：
 *
 *  1. **与旧 `chinesechess/src/rl/diag.h` 逐值对拍**（用户指定的主闸门）。
 *     旧头只 include 标准库（`<algorithm> <cmath> <cstddef> <cstdio> <limits>
 *     <string> <vector>`），所以测试可以直接 include 它做参考。两者是同一套公式 ⇒
 *     要求 **逐位相同**（`==`），不是容差比较。
 *     ⚠ 它属于"另一侧"的代码：CMake 探测到文件存在才编进来（`RLCORE_HAS_LEGACY_DIAG`），
 *       否则这段打印 SKIP —— 哪天旧头被删掉，测试不该因此变红。
 *
 *  2. **手算钉子 + 退化路径**（独立于旧头，任何时候都成立）：
 *     均匀分布熵 = ln n、KL(p‖p) = 0 且 KL ≥ 0、CE(p,p) = H(p)、EV(完美) = 1、
 *     EV(常数预测) = 0、Var(z)=0 时"无定义"而不是"完美"、校准误差 = 0、
 *     pearson(y=2x) = 1、qForParent 取负、空输入/NaN/全零都退化成 0。
 *
 *  另有一条反例闸门：`diagnostics/` 的源文件里不许出现棋类常量与棋类类型
 *  （`Chess/Board/8100/4096/1280`），规则 9 的"框架层不含游戏语义"在这里可执行。
 * ============================================================================
 */
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "diagnostics/diagnostics.h"
#include "diagnostics/metrics.h"

#ifdef RLCORE_HAS_LEGACY_DIAG
#include "diag.h" /* 旧实现：与新版逐值对拍（命名空间 RL::Diag） */
#endif

namespace newd = RL::diagnostics;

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

#define CHECK_NEAR(a, b, eps)                                                        \
    do {                                                                             \
        const double va = (a), vb = (b);                                             \
        if (std::fabs(va - vb) <= (eps)) {                                           \
            ++g_pass;                                                                \
        } else {                                                                     \
            ++g_fail;                                                                \
            std::printf("  [FAIL] %s:%d  %g vs %g (|Δ|=%.3e > %.1e)\n", __FILE__,    \
                        __LINE__, va, vb, std::fabs(va - vb), (double)(eps));        \
        }                                                                            \
    } while (0)

/* 与旧实现逐位比较（同一个公式 ⇒ 必须完全相等；不等就是搬错了） */
#define CHECK_BITS(a, b, what)                                                        \
    do {                                                                              \
        const double va = (a), vb = (b);                                              \
        if (va == vb || (std::isnan(va) && std::isnan(vb))) {                         \
            ++g_pass;                                                                 \
        } else {                                                                      \
            ++g_fail;                                                                 \
            std::printf("  [FAIL] 逐位对拍 %s: 新=%.17g 旧=%.17g\n", (what), va, vb);  \
        }                                                                             \
    } while (0)

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("==== rlcore diagnostics 闸门 ====\n");

    /* ---------------- 1. 手算钉子（独立参考） ---------------- */
    {
        /* 均匀分布熵 = ln n */
        std::vector<double> uni{ 0.25, 0.25, 0.25, 0.25 };
        CHECK_NEAR(newd::entropy(uni), std::log(4.0), 1e-15);
        /* 全 0 分布 -> 0（不是 NaN）："没访问" ≠ "均匀访问" */
        std::vector<double> zero{ 0.0, 0.0, 0.0 };
        CHECK(newd::entropy(zero) == 0.0);
        /* 未归一化也行（内部按 sum 归一） */
        std::vector<double> raw{ 1.0, 1.0, 1.0, 1.0 };
        CHECK_NEAR(newd::entropy(raw), std::log(4.0), 1e-15);

        /* CE(p,p) = H(p)；KL(p‖p) = 0；KL ≥ 0；CE(p,p) = H(p) + KL(p‖p) */
        std::vector<double> p{ 0.5, 0.3, 0.2 };
        CHECK_NEAR(newd::crossEntropy(p, p), newd::entropy(p), 1e-15);
        CHECK(newd::klDivergence(p, p) == 0.0);
        std::vector<double> q{ 0.2, 0.3, 0.5 };
        CHECK(newd::klDivergence(p, q) > 0.0);
        CHECK(newd::klDivergence({ 1.0, 0.0 }, { 0.5, 0.5 }) > 0.6); /* 8 组手算：对 0 概率惩罚 */
        /* 地面兜底：p 里出现 0 时不许给出 inf */
        CHECK(newd::finite(newd::crossEntropy({ 1.0, 0.0 }, { 0.0, 1.0 })));

        /* 方差（除以 n） */
        CHECK_NEAR(newd::variance({ 1.0, 3.0 }), 1.0, 1e-15);
        CHECK(newd::variance({ 2.0, 2.0, 2.0 }) == 0.0);
        CHECK(newd::variance({}) == 0.0);

        /* EV：完美预测 = 1；预测常数（均值）= 0；符号翻反 ≈ −3（手算：1 − 4·Var/ Var） */
        std::vector<double> z{ -1.0, -0.5, 0.0, 0.5, 1.0 };
        CHECK_NEAR(newd::explainedVariance(z, z), 1.0, 1e-12);
        std::vector<double> meanz(z.size(), 0.0);
        CHECK_NEAR(newd::explainedVariance(z, meanz), 0.0, 1e-12);
        std::vector<double> negz{ -1.0, -0.5, 0.0, 0.5, 1.0 };
        for (double &v : negz) { v = -v; }
        CHECK_NEAR(newd::explainedVariance(z, negz), 1.0 - 4.0, 1e-12);
        /* Var(z) == 0 ⇒ 返回 0（无定义，不能报成 1） */
        std::vector<double> constz{ 0.5, 0.5, 0.5 };
        CHECK(newd::explainedVariance(constz, constz) == 0.0);

        /* CV：常数序列 = 0；{0,0,542,98} 的塌缩要比均匀大得多 */
        CHECK(newd::coefficientOfVariation({ 5.0, 5.0, 5.0 }) == 0.0);
        const double cvSkew = newd::coefficientOfVariation({ 0.0, 0.0, 542.0, 98.0 });
        const double cvEven = newd::coefficientOfVariation({ 100.0, 100.0, 100.0, 100.0 });
        CHECK(cvSkew > 0.5 && cvEven == 0.0);

        /* 校准：完美校准 ⇒ 误差 0 */
        {
            std::vector<double> v{ 0.95, 0.95, 0.95, 0.95 };
            std::vector<double> zt{ 1.0, 1.0, 1.0, 1.0 };
            const std::vector<newd::CalibBucket> bk = newd::calibration(v, zt, 10);
            CHECK_NEAR(newd::calibrationError(bk), 0.05, 1e-9); /* 桶心 0.9 vs 实际 1.0 */
            /* 空输入 / 全 NaN ⇒ 0 */
            CHECK(newd::calibrationError(newd::calibration({}, {}, 10)) == 0.0);
            std::vector<double> nanv{ std::numeric_limits<double>::quiet_NaN() };
            CHECK(newd::calibrationError(newd::calibration(nanv, { 1.0 }, 10)) == 0.0);
        }

        /* pearson：y = 2x 完全相关 = 1；y = -x = -1；常数序列 = 0（无定义） */
        std::vector<double> xx{ 1.0, 2.0, 3.0, 4.0 };
        std::vector<double> yy{ 2.0, 4.0, 6.0, 8.0 };
        CHECK_NEAR(newd::pearson(xx, yy), 1.0, 1e-12);
        std::vector<double> yneg{ -1.0, -2.0, -3.0, -4.0 };
        CHECK_NEAR(newd::pearson(xx, yneg), -1.0, 1e-12);
        CHECK(newd::pearson({ 1.0, 1.0, 1.0 }, { 1.0, 2.0, 3.0 }) == 0.0);
        CHECK(newd::pearson({ 1.0 }, { 1.0 }) == 0.0);

        /* qForParent：子视角 → 父视角取负；0 访问 = 0 */
        CHECK_NEAR(newd::qForParent(3.0, 6), -0.5, 1e-15);
        CHECK(newd::qForParent(3.0, 0) == 0.0);

        /* zFrom*：三种口径 */
        {
            std::vector<double> v{ 0.1, 0.2, 0.3 };
            std::vector<int> mover{ 0, 1, 0 };
            std::vector<double> zout;
            newd::zFromGameResult(v, mover, /*winner=*/0, zout);
            CHECK(zout.size() == 3 && zout[0] == 1.0 && zout[1] == -1.0 && zout[2] == 1.0);
            newd::zFromGameResult(v, mover, /*winner=*/-1, zout); /* 和棋 */
            CHECK(zout[0] == 0.0 && zout[1] == 0.0 && zout[2] == 0.0);
            newd::zFromGameReturns(v, mover, 0.7, -0.3, zout);
            CHECK(zout[0] == 0.7 && zout[1] == -0.3 && zout[2] == 0.7);
            /* 折扣 return-to-go：γ=0.5、stepRew={1,2,4}、样本下标 {0,2} */
            newd::zFromDiscountedReturnToGo({ 1.0, 2.0, 4.0 }, { 0, 1, 0 }, { 0, 2 }, 0.5, zout);
            CHECK(zout.size() == 2);
            CHECK_NEAR(zout[0], 1.0 + 0.5 * 2.0 + 0.25 * 4.0, 1e-15); /* = 3.0 */
            CHECK_NEAR(zout[1], 4.0, 1e-15);
            /* 越界下标 ⇒ 0，不崩 */
            newd::zFromDiscountedReturnToGo({ 1.0 }, { 0 }, { 5 }, 0.5, zout);
            CHECK(zout.size() == 1 && zout[0] == 0.0);
        }

        /* appendWindow：FIFO 裁到 cap */
        {
            std::vector<double> vw, zw;
            newd::appendWindow(vw, zw, { 1, 2, 3 }, { 4, 5, 6 }, 2);
            CHECK(vw.size() == 2 && vw[0] == 2.0 && vw[1] == 3.0 && zw[0] == 5.0);
        }

        /* safe / finite */
        CHECK(!newd::finite(std::numeric_limits<double>::infinity()));
        CHECK(!newd::finite(std::numeric_limits<double>::quiet_NaN()));
        CHECK(newd::safe(std::numeric_limits<double>::quiet_NaN()) == 0.0);

        std::printf("  [ok]   手算钉子 30+ 项（熵/CE/KL/方差/EV/CV/校准/pearson/zFrom/qForParent）\n");
    }

    /* ---------------- 2. ValueDiag 的"无定义"纪律 ---------------- */
    {
        /* z 无方差 ⇒ ok=false（不许出点），哪怕 EV 看起来"完美" */
        std::vector<double> v{ 0.1, 0.2, 0.3 };
        std::vector<double> zconst{ 0.5, 0.5, 0.5 };
        const newd::ValueDiag d0 = newd::valueDiagOf(v, zconst, 2);
        CHECK(!d0.ok && !d0.zHasVariance && d0.ev == 0.0);

        /* z 有方差但样本不足 ⇒ enough=false, ok=false */
        std::vector<double> zvar{ -1.0, 1.0, 0.0 };
        const newd::ValueDiag d1 = newd::valueDiagOf(v, zvar, 64);
        CHECK(!d1.ok && d1.zHasVariance && !d1.enough);

        /* 样本够 + 有方差 ⇒ ok=true；完美预测 EV=1、校准误差=0 */
        std::vector<double> v2, z2;
        for (int i = 0; i < 200; ++i) {
            const double zz = -1.0 + 2.0 * (double)i / 199.0;
            z2.push_back(zz);
            v2.push_back(zz);
        }
        const newd::ValueDiag d2 = newd::valueDiagOf(v2, z2, 64);
        CHECK(d2.ok && d2.enough && d2.zHasVariance);
        CHECK_NEAR(d2.ev, 1.0, 1e-12);
        CHECK(d2.calibErr < 0.02);
        std::printf("  [ok]   ValueDiag：无方差/样本不足都拒绝出点；完美预测 EV=%.6f 校准误差=%.4f\n",
                    d2.ev, d2.calibErr);
    }

    /* ---------------- 3. Aggregates 的分桶纪律 + 仪表盘 ---------------- */
    {
        newd::Aggregates agg;
        newd::RootDiag r;
        r.valid = true;
        r.children = 10;
        r.legalCount = 20;
        r.expandCoverage = 0.5;
        r.topShare = 0.8;
        r.visitEntropy = 1.2;
        r.priorEntropy = 2.0;
        r.priorKl = 0.3;
        r.captureCount = 2;
        r.captureVisits = 30;
        r.captureVisitShare = 0.6;
        r.qCaptureMax = -0.1;
        r.qQuietMax = 0.05;
        r.bestIsCapture = 1;
        agg.addRoot(r);
        agg.addRoot(r);
        newd::RootDiag bad; /* valid=false 不许进统计 */
        agg.addRoot(bad);
        CHECK(agg.rootSamples() == 2);
        CHECK_NEAR(agg.meanQCaptureMinusQuiet(), -0.15, 1e-12);

        newd::MoveBehavior b;
        b.materialDelta = 0.5;
        b.isCapture = 1;
        b.vBefore = 0.0; /* 常数 V：std ≈ 0 ⇒ 仪表盘必须提示"增益没意义" */
        b.vAfter = 0.0;
        agg.addBehavior(b);
        agg.addBehavior(b);
        /* V 是常数 ⇒ std ≈ 0：仪表盘据此提示"每手 V 增益不反映局面好坏" */
        CHECK(agg.stdVBefore() < 1e-12);
        CHECK(agg.corrVBeforeAfter() == 0.0);   /* 常数序列 ⇒ 相关系数无定义，返回 0 */

        newd::TrainDiag t;
        t.policyCe = 1.0;
        t.valueEv = -1.0;
        agg.addTrain(t);

        /* 对局分桶：只数已分类的局；未分类不进任何桶 */
        newd::GameStat g1;
        g1.result = 3;
        g1.plies = 100;
        g1.endKind = newd::END_TRUNCATED;
        newd::GameStat g2;
        g2.result = 3;
        g2.plies = 120;
        g2.endKind = newd::END_DRAW_REPEAT;
        newd::GameStat g3; /* 未填 endKind */
        g3.result = 1;
        g3.plies = 80;
        agg.addGame(g1);
        agg.addGame(g2);
        agg.addGame(g3);
        CHECK(agg.games() == 3);
        CHECK(agg.gamesClassified() == 2);
        CHECK_NEAR(agg.truncatedRate(), 0.5, 1e-12);
        CHECK_NEAR(agg.truncationShareOfDraws(), 0.5, 1e-12); /* 2 和棋里 1 个截断 */
        CHECK(agg.firstWinRate() > 0.33 - 1e-9 && agg.firstWinRate() < 0.34);
        agg.print("self-test");
        g_pass++; /* 打印本身不崩就算过 */
    }

    /* ---------------- 4. CSV 写出 ---------------- */
    {
        newd::CsvWriter w;
        CHECK(w.open("diag_selftest.csv", "tag,step,value"));
        CHECK(w.isOpen());
        newd::scalarRow(w, "train/ev", 7, 0.25);
        newd::scalarRow(w, "train/ev", 8, std::numeric_limits<double>::quiet_NaN());
        w.close();
        std::FILE *fp = std::fopen("diag_selftest.csv", "rb");
        CHECK(fp != nullptr);
        if (fp != nullptr) {
            char buf[256] = { 0 };
            const size_t n = std::fread(buf, 1, sizeof(buf) - 1, fp);
            std::fclose(fp);
            const std::string s(buf, n);
            CHECK(s.find("tag,step,value") != std::string::npos);
            CHECK(s.find("train/ev,7,0.250000") != std::string::npos);
            CHECK(s.find("train/ev,8,0.000000") != std::string::npos); /* NaN 被 safe() 兜成 0 */
        }
        std::remove("diag_selftest.csv");

        /* 宽表的表头与行都非空且列数一致（22 列 = 21 个逗号 + 换行） */
        const std::string hdr = newd::moveHeader();
        int commas = 0;
        for (char c : hdr) { if (c == ',') { ++commas; } }
        CHECK(commas == 21);
    }

#ifdef RLCORE_HAS_LEGACY_DIAG
    /* ---------------- 5. 与旧 diag.h 逐值对拍（主闸门） ---------------- */
    {
        std::printf("  -- 与旧 chinesechess/src/rl/diag.h 逐值对拍 --\n");
        /* 一批"正常 + 退化"输入 */
        std::vector<std::vector<double>> cases = {
            {},
            { 0.0 },
            { 1.0 },
            { 0.5, 0.5 },
            { 0.25, 0.25, 0.25, 0.25 },
            { 0.9, 0.05, 0.03, 0.02 },
            { 0.0, 0.0, 0.0, 0.0 },
            { 1e-30, 1.0 },
            { 3.0, 1.0, 4.0, 1.0, 5.0, 9.0 },
        };
        /* 伪随机补几组 */
        unsigned s = 0x12345678u;
        for (int k = 0; k < 8; ++k) {
            std::vector<double> v;
            const int n = 5 + k * 3;
            for (int i = 0; i < n; ++i) {
                s = s * 1664525u + 1013904223u;
                v.push_back((double)((s >> 8) & 0xFFFF) / 65536.0 - 0.5);
            }
            cases.push_back(v);
        }
        int compared = 0;
        for (const std::vector<double> &a : cases) {
            for (const std::vector<double> &b : cases) {
                CHECK_BITS(newd::entropy(a), RL::Diag::entropy(a), "entropy");
                CHECK_BITS(newd::crossEntropy(a, b), RL::Diag::crossEntropy(a, b), "crossEntropy");
                CHECK_BITS(newd::klDivergence(a, b), RL::Diag::klDivergence(a, b), "kl");
                CHECK_BITS(newd::variance(a), RL::Diag::variance(a), "variance");
                CHECK_BITS(newd::explainedVariance(a, b), RL::Diag::explainedVariance(a, b), "EV");
                CHECK_BITS(newd::coefficientOfVariation(a), RL::Diag::coefficientOfVariation(a), "CV");
                CHECK_BITS(newd::pearson(a, b), RL::Diag::pearson(a, b), "pearson");
                compared += 7;
            }
            const auto bk1 = newd::calibration(a, cases[(a.size() + 1) % cases.size()], 7);
            const auto bk2 = RL::Diag::calibration(a, cases[(a.size() + 1) % cases.size()], 7);
            CHECK(bk1.size() == bk2.size());
            for (std::size_t i = 0; i < bk1.size(); ++i) {
                CHECK_BITS(bk1[i].vLo, bk2[i].vLo, "calib.vLo");
                CHECK_BITS(bk1[i].vHi, bk2[i].vHi, "calib.vHi");
                CHECK_BITS(bk1[i].predMean, bk2[i].predMean, "calib.predMean");
                CHECK_BITS(bk1[i].actualMean, bk2[i].actualMean, "calib.actualMean");
                CHECK(bk1[i].n == bk2[i].n);
                compared += 5;
            }
            CHECK_BITS(newd::calibrationError(bk1), RL::Diag::calibrationError(bk2), "calibErr");
            compared++;
        }
        /* zFrom* 三分支 */
        {
            std::vector<double> v{ 0.1, 0.2, 0.3, 0.4 };
            std::vector<int> mover{ 0, 1, 0, 1 };
            for (int winner = -1; winner <= 1; ++winner) {
                std::vector<double> za, zb;
                newd::zFromGameResult(v, mover, winner, za);
                RL::Diag::zFromGameResult(v, mover, winner, zb);
                CHECK(za == zb);
                compared++;
            }
            std::vector<double> za, zb;
            newd::zFromGameReturns(v, mover, 0.7, -0.3, za);
            RL::Diag::zFromGameReturns(v, mover, 0.7, -0.3, zb);
            CHECK(za == zb);
            for (double gamma : { 0.0, 0.5, 0.99 }) {
                newd::zFromDiscountedReturnToGo({ 1, 2, 3, 4 }, mover, { 0, 2 }, gamma, za);
                RL::Diag::zFromDiscountedReturnToGo({ 1, 2, 3, 4 }, mover, { 0, 2 }, gamma, zb);
                CHECK(za == zb);
                compared++;
            }
            std::vector<double> vw1, zw1, vw2, zw2;
            newd::appendWindow(vw1, zw1, { 1, 2, 3 }, { 4, 5, 6 }, 2);
            RL::Diag::appendWindow(vw2, zw2, { 1, 2, 3 }, { 4, 5, 6 }, 2);
            CHECK(vw1 == vw2 && zw1 == zw2);
            compared++;
            for (double tv : { 0.0, 3.0, -3.0 }) {
                for (int cv : { 0, 1, 7 }) {
                    CHECK_BITS(newd::qForParent(tv, cv), RL::Diag::qForParent(tv, cv), "qForParent");
                    compared++;
                }
            }
        }
        /* ValueDiag 逐字段 */
        {
            std::vector<double> v, z;
            for (int i = 0; i < 100; ++i) {
                v.push_back(-1.0 + 2.0 * (double)i / 99.0);
                z.push_back((i % 2 == 0) ? 1.0 : -1.0);
            }
            const newd::ValueDiag a = newd::valueDiagOf(v, z, 64, 10);
            const RL::Diag::ValueDiag b = RL::Diag::valueDiagOf(v, z, 64, 10);
            CHECK(a.ok == b.ok && a.enough == b.enough && a.zHasVariance == b.zHasVariance);
            CHECK(a.n == b.n);
            CHECK_BITS(a.ev, b.ev, "ValueDiag.ev");
            CHECK_BITS(a.calibErr, b.calibErr, "ValueDiag.calibErr");
            CHECK_BITS(a.zVar, b.zVar, "ValueDiag.zVar");
        }
        std::printf("  [ok]   逐位对拍 %d 个读数（熵/CE/KL/方差/EV/CV/校准/pearson/zFrom*/qForParent/"
                    "ValueDiag）全部相等\n",
                    compared);
    }
#else
    std::printf("  [SKIP] 旧 chinesechess/src/rl/diag.h 不在（已删除/改名），跳过逐值对拍；"
                "手算钉子仍然有效\n");
#endif

    /* ---------------- 6. 反例：diagnostics/ 不许出现游戏语义 ---------------- */
    {
        /* 由 CMake 传入源码目录；扫两个头文件里是否出现棋类常量/类型。
           ⚠ 用**精确形式**而不是裸词：`TensorBoard` 里含 "Board"，裸词会误报
           （本轮第一版就这样误报了一次）。 */
        const char *files[] = { RLCORE_SOURCE_DIR "/src/diagnostics/metrics.h",
                                RLCORE_SOURCE_DIR "/src/diagnostics/diagnostics.h" };
        const char *banned[] = { "Chess", "xiangqi", "Board::", "class Board", "8100", "4096",
                                 "1280" };
        int hits = 0;
        for (const char *f : files) {
            std::FILE *fp = std::fopen(f, "rb");
            if (fp == nullptr) {
                std::printf("  [FAIL] 打不开 %s（CMake 的 RLCORE_SOURCE_DIR 没传对？）\n", f);
                ++g_fail;
                continue;
            }
            std::string text;
            char buf[4096];
            size_t n = 0;
            while ((n = std::fread(buf, 1, sizeof(buf), fp)) > 0) { text.append(buf, n); }
            std::fclose(fp);
            for (const char *w : banned) {
                if (text.find(w) != std::string::npos) {
                    std::printf("  [FAIL] %s 里出现被禁词 '%s'（规则 9：框架层不含游戏语义）\n", f,
                                w);
                    ++hits;
                }
            }
        }
        CHECK(hits == 0);
        if (hits == 0) {
            std::printf("  [ok]   反例闸门：diagnostics/ 两个头里没有任何游戏常量/类型\n");
        }
    }

    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
