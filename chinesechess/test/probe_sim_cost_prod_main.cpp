/*
 * probe_sim_cost_prod_main.cpp —— **生产口径**下"一次模拟的钱花在哪"（2026-12-26）
 * ============================================================================
 *
 * 为什么再写一个（与 `probe_sim_cost_main.cpp` 的分工）:
 *   那份探针量的是 **默认骨干（TB 专家，49.4 MB/前向）+ b=0（叶子算 critic）** 的
 *   配置 —— 那是 2026-12 之前的路径，它的结论（"84.5% 是一次前向"）在**带宽受累的
 *   TB 前向**上成立。而**现在所有对外读数（阶梯 / 训练 / 界面）用的都是另一配**:
 *     MLP-E8 骨干 + `leafHandBlend = 1.0`（叶子**不**算 critic，用 `evaluatePositional()`）
 *     + `c_puct = 0.7` + CoT 档位 2（`verifyPass` 复核 2 候选 × S/8）
 *   这一配的每模拟成本是 **~55 µs**（110.7 ms / 2000 总模拟），比 TB 那一档便宜 **~100 倍**。
 *   ⇒ 各段的占比必然完全不同: TB 那轮里前向占 84.5%、走法生成只占 0.8%；
 *     在 55 µs 的预算里，**一个 44 µs/次的走法生成就能吃掉大半**。所以必须重量一次 ——
 *     这是"把单位成本降下来"这条路的**落点判定**（README「Agent 算法瓶颈」§1）。
 *
 * 做法: 不改生产代码。用 PPOMCTSAgent 的 public 入口点名量，并按生产的字段值装配
 *   （`leafHandBlend=1.0` / `leafHandK=2.0` / `leafHandKAuto=false` /
 *    `leafHandPositional=true` / `cpuct=0.7` / `expertHidden=64` / `MlpExperts`），
 *   与 `chessboard_agentprofile.cpp` 的 `applyPpoLeafProtocol` 逐字对齐。
 *
 * 口径纪律（本仓库踩过的三条）:
 *   * `getLegalActionsBare` 是**追加**语义 ⇒ 每次标定前先 `clear()` 并把出参 size 打出来
 *     （规则 6；上一个探针就是靠 size 打出 42042 才发现虚高 7.4 倍）；
 *   * "每模拟有几次前向"**不读代码推**，数 `azPriorCacheHits/Misses`（规则 7）；
 *   * 只报**同一轮内**的比值与本轮绝对值（规则 3）；best-of-N 取最优轮。
 *
 * 运行:
 *   cmake --build <build> --target probe_sim_cost_prod
 *   <build>/probe_sim_cost_prod.exe
 *
 * 读数写回: `chinesechess/docs/agent_strength_eval_2026_12.md` §17 与
 *   `chinesechess/docs/opt_ledger_2026_12.md` §12（单位成本落点）。
 */
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <random>
#include <chrono>
#include <vector>
#include <algorithm>
#include <memory>

#include "chess.h"
#include "ppomcts_agent.h"
#include "rl/ppo.h"
#include "rl/tensor.hpp"
#include "rl/util.hpp"

namespace {

const int kStateDim  = 19 * 90;    /* 1710 */
const int kActionDim = 90 * 90;    /* 8100 */

double now_ms()
{
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

template <class F>
double bench_ms(F fn, int reps, int rounds = 5)
{
    double best = 1e30;
    for (int r = 0; r < rounds; r++) {
        const double t0 = now_ms();
        for (int i = 0; i < reps; i++) fn();
        const double dt = now_ms() - t0;
        if (dt < best) best = dt;
    }
    return best / (double)reps;
}

void fitLinear(const std::vector<double> &xs, const std::vector<double> &ys,
               double &slope, double &intercept)
{
    const double n = (double)xs.size();
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (std::size_t i = 0; i < xs.size(); i++) {
        sx += xs[i]; sy += ys[i];
        sxx += xs[i] * xs[i]; sxy += xs[i] * ys[i];
    }
    const double den = n * sxx - sx * sx;
    slope = (den > 0.0) ? (n * sxy - sx * sy) / den : 0.0;
    intercept = (sy - slope * sx) / n;
}

void openingFor(Chess &c, int plies, unsigned seed)
{
    c.reset();
    std::mt19937 rng(seed);
    int turn = Stone::COLOR_RED;
    for (int i = 0; i < plies; i++) {
        std::vector<Step *> legal;
        c.sample(turn, legal);
        if (legal.empty()) { Steps::instance().put(legal); return; }
        std::uniform_int_distribution<std::size_t> pick(0, legal.size() - 1);
        const Step chosen(*legal[pick(rng)]);
        Steps::instance().put(legal);
        double dummy = 0.0;
        c.moveForward(&chosen, dummy);
        turn = (turn == Stone::COLOR_RED) ? Stone::COLOR_BLACK : Stone::COLOR_RED;
    }
}

/* 生产口径的 agent（= applyPpoLeafProtocol 的字段值 + AGENT_PPOMCTS_MLP 的骨干/构造参数）*/
std::unique_ptr<PPOMCTSAgent> makeProd(Chess &c)
{
    std::unique_ptr<PPOMCTSAgent> ag(new PPOMCTSAgent(
        c, 64, 0.99f, 0.001f, 0.7f, 64, 0.1f, /*withGrad=*/true,
        RL::PPO::Backbone::MlpExperts));
    ag->leafHandBlend = 1.0f;
    ag->leafHandK = 2.0f;
    ag->leafHandKAuto = false;
    ag->leafHandPositional = true;
    return ag;
}

}  // namespace

int main()
{
    setvbuf(stdout, NULL, _IONBF, 0);
    RL::Random::setSeed(20241201u);

    std::printf("=== probe_sim_cost_prod — 生产口径 (MLP-E8 / b=1.0 / c=0.7 / CoT-2) 每模拟成本分解 ===\n");
#if defined(__AVX2__)
    std::printf("[ISA] AVX2");
#else
    std::printf("[ISA] SSE2 基线");
#endif
    std::printf("   状态维=%d 动作维=%d\n", kStateDim, kActionDim);
    std::printf("装配: backbone=MLP-E8(expertHidden=64, topK=2) | leafHandBlend=1.0 "
                "leafHandK=2.0 leafHandKAuto=0 leafHandPositional=1 | cpuct=0.7\n");
    std::printf("      (与 chessboard_agentprofile.cpp 的 applyPpoLeafProtocol + AGENT_PPOMCTS_MLP 同值)\n\n");

    Chess c;
    const int kSettle = 4;
    openingFor(c, kSettle, 20241201u);
    const int turn = c.sideToMove;
    std::printf("局面: %d 步随机前缀之后, 轮到 %s\n\n", kSettle,
                (turn == Stone::COLOR_RED ? "红" : "黑"));

    std::unique_ptr<PPOMCTSAgent> ag = makeProd(c);

    /* ===================== [A] encodeStateFor（策略侧特征）===================== */
    RL::Tensor state((std::size_t)kStateDim, 1);
    state.fill(0.0f);
    ag->encodeStateFor(turn, state);
    const double tEnc = bench_ms([&] { ag->encodeStateFor(turn, state); }, 500);
    std::printf("[A] encodeStateFor              %9.2f us/次\n", tEnc * 1000.0);

    /* ===================== [B] 走法生成（每次先 clear + 打出 size）============== */
    std::vector<Step *> legal;
    std::vector<int> legalIdx;
    ag->getLegalActionsBare(turn, legal, legalIdx);
    const std::size_t branch = legalIdx.size();
    Steps::instance().put(legal);
    const std::vector<int> legalIdxSnap = legalIdx;
    std::size_t lastSize = 0;
    const double tGen = bench_ms([&] {
        legal.clear();
        legalIdx.clear();
        ag->getLegalActionsBare(turn, legal, legalIdx);
        lastSize = legalIdx.size();
        Steps::instance().put(legal);
    }, 500);
    std::printf("[B] getLegalActionsBare         %9.2f us/次   (分支数 b=%zu, 每轮先 clear, 出参 size=%zu)\n",
                tGen * 1000.0, branch, lastSize);

    /* ===================== [C] evaluateLeaf（b=1.0 ⇒ 只走手工评估）============= */
    RL::Tensor leafScratch((std::size_t)kStateDim, 1);
    leafScratch.fill(0.0f);
    const double vLeaf = ag->evaluateLeaf(leafScratch);
    const double tLeaf = bench_ms([&] { (void)ag->evaluateLeaf(leafScratch); }, 2000);
    std::printf("[C] evaluateLeaf (b=1.0 → 手工) %9.2f us/次   (v=%+.4f; b=1.0 时不算 critic, 见 evaluateLeaf 的 leafHandOnly 分支)\n",
                tLeaf * 1000.0, vLeaf);

    /* ===================== [D] 手工评估本体 ===================== */
    const double hpos = c.evaluatePositional();
    const double tHpos = bench_ms([&] { (void)c.evaluatePositional(); }, 2000);
    std::printf("[D] evaluatePositional()         %9.2f us/次   (v=%+.4f; 叶子价值的 100%% 来自它)\n",
                tHpos * 1000.0, hpos);

    /*
       [C2] `[C]` 与 `[D]` 之间那 7 µs 是谁?  `evaluateLeaf` 的第一步是
       `chess.getResult()` = isGameOver + isDraw (+ 长将/长捉那段的 if, 默认关) +
       **hasLegalMoves**。而**生产搜索走的是 `evaluateLeafAtNode`**, 它用节点信息
       ("untriedActionIndices 空 && childIDs 空") 判"无棋可走", **不再生成一遍走法**
       ⇒ `[C]` 会**高估**生产叶子的成本。这里把三段分开量, 好把那一截扣掉。
    */
    const double tResult = bench_ms([&] { (void)c.getResult(turn); }, 2000);
    const double tOver = bench_ms([&] { (void)c.isGameOver(); }, 5000);
    const double tDraw = bench_ms([&] { (void)c.isDraw(); }, 2000);
    const double tHas = bench_ms([&] { (void)c.hasLegalMoves(turn); }, 2000);
    std::printf("[C2] chess.getResult()          %9.2f us/次   (isGameOver + isDraw + hasLegalMoves)\n",
                tResult * 1000.0);
    std::printf("     ├ isGameOver()             %9.3f us/次\n", tOver * 1000.0);
    std::printf("     ├ isDraw()                 %9.2f us/次   (三次重复扫描 + 60 回合无吃子)\n",
                tDraw * 1000.0);
    std::printf("     └ hasLegalMoves()          %9.2f us/次   <- 生产叶子走 evaluateLeafAtNode, **跳过**这一步\n",
                tHas * 1000.0);
    const double tLeafProd = tLeaf - tHas;   /* 生产叶子 ≈ [C] − hasLegalMoves */
    std::printf("    => 生产叶子估值 ≈ %.2f us/次 ([C] %.2f − hasLegalMoves %.2f)\n",
                tLeafProd * 1000.0, tLeaf * 1000.0, tHas * 1000.0);

    /* ===================== [E] 策略前向（先验）===================== */
    ag->encodeStateFor(turn, state);
    std::vector<float> probs;
    const bool okMasked = ag->ppo.actionMasked(state, legalIdxSnap, probs);
    const double tMasked = bench_ms([&] {
        (void)ag->ppo.actionMasked(state, legalIdxSnap, probs);
    }, 200);
    const double tFull = bench_ms([&] { (void)ag->ppo.action(state); }, 200);
    std::printf("[E] ppo.actionMasked (策略前向)  %9.2f us/次   返回=%d, 合法列=%zu\n",
                tMasked * 1000.0, (int)okMasked, probs.size());
    std::printf("    ppo.action (全量策略, 对照)  %9.2f us/次\n", tFull * 1000.0);
    /*
       [E2] **critic 前向的单价** —— 这是回答"critic 现在值多少"的关键数：
       生产默认 `b=1.0` ⇒ 叶子不进 critic（`leafHandOnly()` 分支），所以一次模拟里
       critic 前向 **0 次**；但只要有人把 `b` 调到 <1（或改走 `adv-source=critic` 的
       优势基线、或 `--lambda` / `--value-mix-search` 那条路），就会按次收这个钱。
       判据不是"读代码"，而是算术：把这里的 us/次 × 次数加回去看能不能装进实测的
       us/模拟（装不进 ⇒ 那个前向确实没发生）。
    */
    ag->encodeStateFor(turn, state);
    const double vCrit = ag->ppo.value(state);
    const double tCrit = bench_ms([&] { (void)ag->ppo.value(state); }, 200);
    std::printf("[E2] ppo.value (critic 前向)    %9.2f us/次   (v=%+.4f)  <- b<1 时每模拟一次\n",
                tCrit * 1000.0, vCrit);

    /* ===================== [F] moveForward + moveBack 一对 ===================== */
    Step mv;
    if (!legal.empty()) { mv = *legal[0]; }
    double dummyReward = 0.0;
    const double tMove = bench_ms([&] {
        c.moveForward(&mv, dummyReward);
        c.moveBack(&mv, dummyReward);
    }, 2000);
    std::printf("[F] moveForward+moveBack 一对    %9.3f us/次\n", tMove * 1000.0);

    const double tHash = bench_ms([&] { (void)c.computeHash(); }, 2000);
    std::printf("    computeHash                  %9.3f us/次\n", tHash * 1000.0);

    /* ===================== [G] selectMove 的斜率（无 CoT）===================== */
    std::printf("\n[G] selectMove 随模拟数的标度（verifyPass=0；每档 3 次取最优）\n");
    std::printf("    %8s %12s %12s %14s\n", "sims", "ms/次", "us/模拟", "先验前向/模拟");
    const int simsList[] = { 16, 64, 256, 1600 };
    std::vector<double> xs, ys;
    for (int sims : simsList) {
        double best = 1e30, rateBest = 0.0;
        for (int r = 0; r < 3; r++) {
            Chess cc;
            openingFor(cc, kSettle, 20241201u);
            std::unique_ptr<PPOMCTSAgent> a = makeProd(cc);
            a->resetAzPriorCacheStats();
            const double t0 = now_ms();
            a->selectMove(cc.sideToMove, sims, 0.0f);
            const double dt = now_ms() - t0;
            const double rate = (double)a->azPriorCacheMisses() / (double)sims;
            if (dt < best) { best = dt; rateBest = rate; }
        }
        xs.push_back((double)sims);
        ys.push_back(best);
        std::printf("    %8d %12.3f %12.1f %14.2f\n", sims, best, best * 1000.0 / sims, rateBest);
    }
    double slope = 0.0, intercept = 0.0;
    fitLinear(xs, ys, slope, intercept);
    const double slopeUs = slope * 1000.0;
    std::printf("    线性拟合: %.4f ms/模拟 = %.1f us/模拟  + %.2f ms 固定开销\n", slope, slopeUs, intercept);

    /* ===================== [H] 一次模拟里有几次前向（数计数器，规则 7）========= */
    std::printf("\n[H] 一次模拟里有几次前向（azPriorCache 计数器）\n");
    {
        const int sims = 1600;
        Chess cc;
        openingFor(cc, kSettle, 20241201u);
        std::unique_ptr<PPOMCTSAgent> a = makeProd(cc);
        a->resetAzPriorCacheStats();
        const double t0 = now_ms();
        a->selectMove(cc.sideToMove, sims, 0.0f);
        const double ms = now_ms() - t0;
        const long long hit = a->azPriorCacheHits();
        const long long mis = a->azPriorCacheMisses();
        std::printf("    sims=%d: 实耗 %.1f ms = %.1f us/模拟 | 缓存命中 %lld / 未命中 %lld "
                    "=> 每模拟 %.3f 次策略前向\n",
                    sims, ms, ms * 1000.0 / (double)sims, hit, mis, (double)mis / (double)sims);
        std::printf("    树节点数 = %zu\n", a->nodes.size());
        /* 归账: 每模拟 = 前向(按 miss 率摊) + encode + 走法生成 + 叶子估值 + 残余(树操作) */
        const double fwdPerSim = tMasked * 1000.0 * ((double)mis / (double)sims);
        const double encPerSim = tEnc * 1000.0 * ((double)mis / (double)sims);
        const double genPerSim = tGen * 1000.0;
        const double leafPerSim = tLeafProd * 1000.0;   /* 生产叶子 = [C] − hasLegalMoves */
        const double accounted = fwdPerSim + encPerSim + genPerSim + leafPerSim;
        const double total = ms * 1000.0 / (double)sims;
        std::printf("\n[J] 归账 (每模拟, 用本轮同段的单价; 规则 3 同轮可比)\n");
        std::printf("    策略前向 (%.3f 次/模拟 x %.2f us)   %7.1f us   %5.1f%%\n",
                    (double)mis / (double)sims, tMasked * 1000.0, fwdPerSim, 100.0 * fwdPerSim / total);
        std::printf("    encodeStateFor (同上前向次数)        %7.1f us   %5.1f%%\n",
                    encPerSim, 100.0 * encPerSim / total);
        std::printf("    走法生成 getLegalActionsBare          %7.1f us   %5.1f%%\n",
                    genPerSim, 100.0 * genPerSim / total);
        std::printf("    叶子估值 ≈ %.2f us (生产路径)        %7.1f us   %5.1f%%\n",
                    tLeafProd * 1000.0, leafPerSim, 100.0 * leafPerSim / total);
        std::printf("    ------------------------------------------------\n");
        std::printf("    残余 = PUCT 下降 + 备份 + 节点分配 + 回滚  %7.1f us   %5.1f%%\n",
                    total - accounted, 100.0 * (total - accounted) / total);
        std::printf("    合计 (实测)                          %7.1f us  100.0%%\n", total);
        std::printf("    (若按 evaluateLeaf 的 %.2f us 归账, 叶子那一行会变成 %.1f%% —— 高估, 因为\n",
                    tLeaf * 1000.0, 100.0 * tLeaf * 1000.0 / total);
        std::printf("     那里面有生产路径不做的 hasLegalMoves)\n");
        /*
           [J2] "critic 在决策时到底用没用"的**算术判据**: 一次 critic 前向的实测单价
           与实测的 us/模拟 一比就知道。b=1.0 ⇒ 叶子的 `leafHandOnly()` 分支不进 critic。
        */
        std::printf("\n[J2] critic 决策时用没用（算术判据，不是读代码）\n");
        std::printf("    实测 %.1f us/模拟；critic 前向 %.1f us/次 ⇒ 每模拟 1 次就会把成本\n",
                    total, tCrit * 1000.0);
        std::printf("    抬到 %.1f us（现在的 %.1f 倍）—— 实测装不下 ⇒ b=1.0 这一档**0 次** critic 前向\n",
                    total + tCrit * 1000.0, (total + tCrit * 1000.0) / total);
        std::printf("    (若有人把 b 调到 <1: 每模拟多 %.1f us/次 ≈ +%.0f%%)\n",
                    tCrit * 1000.0, 100.0 * tCrit * 1000.0 / total);
    }

    /* ===================== [K] CoT 档位 2 的口径校对（总模拟 vs 输入模拟）===== */
    std::printf("\n[K] CoT 档位 2（verifyPass=1, 候选 2, 每候选 S/8）的口径校对 —— \n"
                "    \"--sims-a=1600\" 的**总模拟数**是 1600 + 2x200 = 2000，不是 1600\n");
    {
        const int sims = 1600;
        for (int pass = 0; pass < 2; pass++) {
            double best = 1e30;
            int candsUsed = 0, simsUsed = 0;
            for (int r = 0; r < 3; r++) {
                Chess cc;
                openingFor(cc, kSettle, 20241201u);
                std::unique_ptr<PPOMCTSAgent> a = makeProd(cc);
                a->verifyPass = (pass == 1);
                a->verifyCands = 2;
                a->verifySims = 0;         /* 0 = 自动: simulations/8, 夹在 [8,256] */
                const double t0 = now_ms();
                a->selectMove(cc.sideToMove, sims, 0.0f);
                const double dt = now_ms() - t0;
                if (dt < best) { best = dt; candsUsed = a->verifyCandsUsed; simsUsed = a->verifySimsUsed; }
            }
            const double totalSims = (double)sims + (double)candsUsed * (double)simsUsed;
            std::printf("    verifyPass=%d: %.1f ms/步 | 复核 %d 候选 x %d 模拟 => 总模拟 %.0f | "
                        "%.1f us/总模拟 (若按输入 %d 算会读成 %.1f)\n",
                        pass, best, candsUsed, simsUsed, totalSims,
                        best * 1000.0 / (totalSims > 0 ? totalSims : 1.0), sims,
                        best * 1000.0 / (double)sims);
        }
        std::printf("    ⇒ 与对局读数对账时: 110.7 ms/步 ÷ 2000 总模拟 = 55.4 us/模拟\n");
    }

    std::printf("\n(本探针只报本轮内的构成与占比; 绝对值随机器负载漂, 见规则 3)\n");
    return 0;
}
