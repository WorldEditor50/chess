/*
 * bench_eval_fit_main.cpp - 把**手工评估**的 14 个权重拟合到 ab-4 的搜索分（最小二乘）
 * ============================================================================
 *
 * 为什么是它（2026-12-19，docs/tjong_style_training_2026_12.md §11.8 的结论）：
 *   * 叶子用的就是手工评估 `evaluatePositional()`（`leafHandBlend=1.0`）⇒ **通道是通的**;
 *   * critic 那条路已被否掉：蒸馏到 R²=0.78 但 ρ(V, 搜索 Q) 只有 0.18~0.22，
 *     放进叶子 b<1 直接灾难（b=0.5 → 6.2%，b=0.0 → 2.1%/0.0%）;
 *   * 手工评估是**14 个特征的线性组合**（材质 6 + PST + 被将 + 攻将 + 悬子 + 士象 +
 *     车炮机动 + 马机动 + 空间），但系数是手写的 ⇒ 低维、泛化好、可以最小二乘。
 *
 * 口径：
 *   * 特征 = `Chess::evalFeatureVector()`（黑方视角，与 evaluatePositional() 同一套几何）;
 *   * 目标 = ABAgent 深度 D 的**根分值**（黑方视角，与特征同向）;
 *   * 无截距（评估必须对称：红黑互换 ⇒ 分数变号）;
 *   * 训练/留出按 `--holdout` 每 K 个取 1 个，报告两边的 MSE 与 R²;
 *   * 打印"当前权重"与"拟合权重"的对照表，以及一行可直接设进
 *     `CHESS_EVAL_WEIGHTS` 的字符串（逗号分隔 14 个数）。
 *
 * ⚠ 拟合出来的权重**只是候选**：判棋力必须用 40 局配对口径（基线 84.2% vs MCTS-800）
 *   或 ≥120 局头对头。`R² 更高` 不等于 `棋力更强`（docs §7.10 的教训）。
 *
 * 用法：
 *   bench_eval_fit [--positions=2000] [--depth=4] [--opening=8] [--holdout=5]
 *                  [--seed=20261218] [--csv=out.csv] [--verbose]
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "abagent.h"
#include "chess.h"
#include "rl/util.hpp"

namespace {

struct Cfg
{
    int positions = 2000;
    int depth = 4;
    int opening = 8;
    int holdout = 5;
    unsigned seed = 20261218u;
    std::string csv;
    bool verbose = false;
    /*
       [2026-12-19 §T38] **对局结果目标**（Texel 式）：静态分那条目标已被证伪 ——
       拟合到 ab-4 静态分让 R² 从 0.351 涨到 0.460，但 120 局对局**变差**
       （ab-4 14.2%→10.8%、ab-3 42.9%→34.6%）。所以换目标：标签 = 对局最终结果
       （走子方视角：胜 1 / 和 0.5 / 负 0），模型 = sigmoid(走子方视角的评估 / K)，
       用**逻辑回归**（凸）拟合。`--from-games=N` 时才走这条路；默认仍走静态分拟合。
    */
    int fromGames = 0;          /* >0 = 用 N 局对局的结果当目标 */
    int gamePlies = 100;        /* 对局手数上限 */
    int gameDepths = 34;        /* 两位棋手的深度（默认 3 vs 4） */
    float gameK = 2.0f;         /* sigmoid 的尺度（与 leafHandK 同口径） */
    /*
       [§T38] 正则：把拟合权重**拉向手写权重**（不是拉向 0）。
       为什么必须拉向手写：14 个特征严重共线（例如"马材质"与"马机动"、"士象计数"与
       "士象完整度"几乎同向），30 局那次拟合把 `mat_ma` 拟成 **−1.85**、
       `mob_ma` 拟成 0.408（**204 倍**）—— 那是过拟合，不是知识。
       惩罚项 = (lambda/2)·‖w' − w'_def‖²（标准化坐标里），lambda 相对于样本数。
    */
    float gameRidge = 0.05f;
    int gameHoldoutEvery = 5;   /* 每 K 局留出 1 局（按**局**留出, 不是按局面） */
};
Cfg g;

constexpr int K = Chess::kEvalFeatureCount;

double nowSec()
{
    using clock = std::chrono::steady_clock;
    return (double)std::chrono::duration_cast<std::chrono::milliseconds>(
               clock::now().time_since_epoch()).count() / 1000.0;
}

/* 默认权重（与 chess.cpp 里的常数一一对应 —— test_reward_diag 的 (a2) 段钉住这条等价） */
void defaultWeights(double *w)
{
    w[0] = Stone::value_che; w[1] = Stone::value_ma; w[2] = Stone::value_pao;
    w[3] = Stone::value_bing; w[4] = Stone::value_shi; w[5] = Stone::value_xiang;
    w[6] = 1.0;    /* pst */
    w[7] = 0.50;   /* in_check */
    w[8] = 0.09;   /* attackers_on_king */
    w[9] = 0.25;   /* hanging_value */
    w[10] = 0.04;  /* guards */
    w[11] = 0.004; /* mob_che_pao */
    w[12] = 0.002; /* mob_ma */
    w[13] = 0.006; /* space_che_pao */
}

/* 正定对称线性方程组 A x = b 的高斯消元（带部分选主元）。A 是 K×K。 */
bool solveLinear(double A[K][K], double b[K], double x[K])
{
    double M[K][K + 1];
    for (int i = 0; i < K; i++) {
        for (int j = 0; j < K; j++) { M[i][j] = A[i][j]; }
        M[i][K] = b[i];
    }
    for (int c = 0; c < K; c++) {
        int piv = c;
        for (int r = c + 1; r < K; r++) {
            if (std::fabs(M[r][c]) > std::fabs(M[piv][c])) { piv = r; }
        }
        if (std::fabs(M[piv][c]) < 1e-14) { return false; }
        if (piv != c) {
            for (int j = c; j <= K; j++) { std::swap(M[c][j], M[piv][j]); }
        }
        for (int r = c + 1; r < K; r++) {
            const double f = M[r][c] / M[c][c];
            for (int j = c; j <= K; j++) { M[r][j] -= f * M[c][j]; }
        }
    }
    for (int i = K - 1; i >= 0; i--) {
        double s = M[i][K];
        for (int j = i + 1; j < K; j++) { s -= M[i][j] * x[j]; }
        x[i] = s / M[i][i];
    }
    return true;
}

/* 随机开局造局面（只用棋规，不用 agent 的选点 ⇒ 局面集与权重无关、可复现） */
void makePosition(int index, int plies, unsigned seed, Chess &out)
{
    out.reset();
    std::mt19937_64 rng(seed + (unsigned long long)index * 1315423911ull);
    for (int k = 0; k < plies; k++) {
        if (out.getResult(out.sideToMove) != Chess::RESULT_ONGOING) { break; }
        std::vector<Step *> legal;
        out.sample(out.sideToMove, legal);
        if (legal.empty()) { Steps::instance().put(legal); break; }
        std::uniform_int_distribution<std::size_t> pick(0, legal.size() - 1);
        const Step applied = *legal[pick(rng)];
        Steps::instance().put(legal);
        double dummy = 0.0;
        out.moveForward(&applied, dummy);
    }
}

} // namespace

/*
   ---- [2026-12-19 §T38] 目标 = **对局结果**（Texel 式逻辑回归）----
   为什么换目标：静态分那条被证伪（docs §11.10：R² 0.351→0.460 但 120 局对局变差）。
   这里用 N 局 ABAgent 对 ABAgent（深度 `--game-depths=34` = 3 对 4）的对局，把每个
   局面（走子方）的**最终得分**（胜 1 / 和 0.5 / 负 0）当标签，模型
       p = sigmoid( sign(走子方) · Σ w·f / K )
   用**逻辑回归**（凸、14 维、牛顿法 20 步）拟合。K 默认 2.0（与 leafHandK 同口径）。
   ⚠ 判据仍然只能是**对局**（120 局 ab-3），不是这里的对数损失。
*/
namespace {

struct GameFit
{
    std::vector<double> feat;    /* n × K, 黑方视角 */
    std::vector<double> z;       /* 走子方视角的最终得分 [0,1] */
    std::vector<double> sign;    /* +1 = 黑走 / −1 = 红走 */
    std::vector<int> hold;       /* 1 = 留出（按局留出） */
    int games = 0, decisive = 0, draws = 0, truncated = 0;
};

} // namespace

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        const std::size_t eq = a.find('=');
        const std::string k = (eq == std::string::npos) ? a : a.substr(0, eq);
        const std::string v = (eq == std::string::npos) ? std::string() : a.substr(eq + 1);
        if (k == "--positions") { g.positions = std::atoi(v.c_str()); }
        else if (k == "--depth") { g.depth = std::atoi(v.c_str()); }
        else if (k == "--opening") { g.opening = std::atoi(v.c_str()); }
        else if (k == "--holdout") { g.holdout = std::atoi(v.c_str()); }
        else if (k == "--seed") { g.seed = (unsigned)std::strtoul(v.c_str(), nullptr, 10); }
        else if (k == "--csv") { g.csv = v; }
        else if (k == "--from-games") { g.fromGames = std::atoi(v.c_str()); }
        else if (k == "--game-plies") { g.gamePlies = std::atoi(v.c_str()); }
        else if (k == "--game-depths") { g.gameDepths = std::atoi(v.c_str()); }
        else if (k == "--game-k") { g.gameK = (float)std::atof(v.c_str()); }
        else if (k == "--ridge") { g.gameRidge = (float)std::atof(v.c_str()); }
        else if (k == "--holdout-games") { g.gameHoldoutEvery = std::atoi(v.c_str()); }
        else if (k == "--verbose") { g.verbose = true; }
        else { std::fprintf(stderr, "未知参数: %s\n", a.c_str()); return 2; }
    }

    RL::Random::setSeed(g.seed);
    RL::Random::setLegacySeed(g.seed);

    std::printf("=== 手工评估权重拟合 (最小二乘 -> ab-4 搜索分) ===\n");
    std::printf("局面   : %d 个 (随机开局 %d 手, seed=%u) | 目标: AB 深度 %d 根分值 (黑方视角)\n",
                g.positions, g.opening, g.seed, g.depth);
    std::printf("特征   : %d 维 (Chess::evalFeatureVector) | 留出: 每 %d 个取 1 个\n",
                K, g.holdout);

    Chess envAb;
    envAb.reset();
    ABAgent ab(envAb, g.depth);

    /* ================= [§T38] 对局结果模式 ================= */
    if (g.fromGames > 0) {
        const int dRed = (g.gameDepths / 10) > 0 ? (g.gameDepths / 10) : 3;
        const int dBlack = (g.gameDepths % 10) > 0 ? (g.gameDepths % 10) : 4;
        std::printf("模式   : **对局结果目标** (逻辑回归) | %d 局, 手数上限 %d, 红深度 %d / 黑深度 %d, K=%.2f\n",
                    g.fromGames, g.gamePlies, dRed, dBlack, (double)g.gameK);
        GameFit gf;
        gf.feat.reserve((std::size_t)g.fromGames * 40 * K);
        gf.z.reserve((std::size_t)g.fromGames * 40);
        gf.sign.reserve((std::size_t)g.fromGames * 40);
        const double tg0 = nowSec();
        Chess board;
        for (int gi = 0; gi < g.fromGames; gi++) {
            makePosition(gi, 4, g.seed, board);      /* 随机开局 4 手, 让对局各不相同 */
            std::vector<std::vector<double>> localFeat;
            std::vector<double> localSign;
            int plies = 0;
            bool truncated = false;
            while (true) {
                if (board.getResult(board.sideToMove) != Chess::RESULT_ONGOING) { break; }
                if (plies >= g.gamePlies) { truncated = true; break; }
                const int color = board.sideToMove;
                double f[K];
                board.evalFeatureVector(f);
                localFeat.emplace_back(f, f + K);
                localSign.push_back((color == Stone::COLOR_BLACK) ? 1.0 : -1.0);
                envAb = board;
                const Step m = ab.getBestMove(color, (color == Stone::COLOR_RED) ? dRed : dBlack);
                if (!m.valid) { truncated = true; break; }
                double dummy = 0.0;
                board.moveForward(&m, dummy);
                plies++;
            }
            if (truncated) { gf.truncated++; continue; }   /* 截断局没有终局结果 ⇒ 不给标签 */
            const int res = board.getResult(board.sideToMove);
            const int winner = (res == Chess::RESULT_RED_WIN) ? Stone::COLOR_RED
                             : (res == Chess::RESULT_BLACK_WIN) ? Stone::COLOR_BLACK
                             : Stone::COLOR_NONE;
            if (winner == Stone::COLOR_NONE) { gf.draws++; } else { gf.decisive++; }
            gf.games++;
            const bool isHold = (g.gameHoldoutEvery > 1 && (gi % g.gameHoldoutEvery) == 0);
            for (std::size_t t = 0; t < localFeat.size(); t++) {
                const int mover = (localSign[t] > 0.0) ? Stone::COLOR_BLACK : Stone::COLOR_RED;
                const double z = (winner == Stone::COLOR_NONE) ? 0.5 : ((mover == winner) ? 1.0 : 0.0);
                for (int j = 0; j < K; j++) { gf.feat.push_back(localFeat[t][(std::size_t)j]); }
                gf.z.push_back(z);
                gf.sign.push_back(localSign[t]);
                gf.hold.push_back(isHold ? 1 : 0);
            }
        }
        const int n = (int)gf.z.size();
        std::printf("[1] 对局完成: %d 局 (分胜负 %d / 和棋 %d / 截断丢弃 %d) => %d 个带标签局面, %.1f s\n",
                    gf.games, gf.decisive, gf.draws, gf.truncated, n, nowSec() - tg0);
        if (n < 200) { std::printf("[错误] 带标签局面太少 (%d)\n", n); return 2; }

        /* 列 RMS（标准化） */
        double colRms[K];
        for (int j = 0; j < K; j++) {
            double s2 = 0.0;
            for (int i = 0; i < n; i++) {
                const double x = gf.feat[(std::size_t)i * K + j];
                s2 += x * x;
            }
            colRms[j] = std::sqrt(s2 / (double)n);
            if (colRms[j] < 1e-12) { colRms[j] = 1.0; }
        }
        auto logLoss = [&](const double *w, double &acc, int &cnt, int which) {
            /* which: 0 = 全部, 1 = 训练, 2 = 留出 */
            double L = 0.0;
            acc = 0.0; cnt = 0;
            int m = 0;
            for (int i = 0; i < n; i++) {
                if (which == 1 && gf.hold[(std::size_t)i]) { continue; }
                if (which == 2 && !gf.hold[(std::size_t)i]) { continue; }
                double e = 0.0;
                for (int j = 0; j < K; j++) { e += w[j] * gf.feat[(std::size_t)i * K + j]; }
                const double u = gf.sign[(std::size_t)i] * e / (double)g.gameK;
                double p;
                if (u >= 0.0) { p = 1.0 / (1.0 + std::exp(-u)); }
                else          { const double ex = std::exp(u); p = ex / (1.0 + ex); }
                const double z = gf.z[(std::size_t)i];
                const double pc = std::min(1.0 - 1e-9, std::max(1e-9, p));
                L += -(z * std::log(pc) + (1.0 - z) * std::log(1.0 - pc));
                m++;
                if (std::fabs(z - 0.5) > 0.25) {
                    const bool agree = ((p > 0.5) == (z > 0.5));
                    if (agree) { acc += 1.0; }
                    cnt++;
                }
            }
            return (m > 0) ? (L / (double)m) : 0.0;
        };
        double wDef[K];
        defaultWeights(wDef);
        double accDef = 0.0, accDefH = 0.0; int cntDef = 0, cntDefH = 0;
        const double lossDef = logLoss(wDef, accDef, cntDef, 0);
        const double lossDefH = logLoss(wDef, accDefH, cntDefH, 2);
        std::printf("[2] 默认权重: 对数损失 %.5f (留出 %.5f) | 胜负方向正确率 %.1f%% (留出 %.1f%%)\n",
                    lossDef, lossDefH,
                    100.0 * accDef / (double)std::max(1, cntDef),
                    100.0 * accDefH / (double)std::max(1, cntDefH));

        /* 牛顿法逻辑回归（标准化坐标），岭把解**拉向手写权重** */
        double wp[K];
        double wpDef[K];
        for (int j = 0; j < K; j++) {
            wpDef[j] = wDef[j] * colRms[j];
            wp[j] = wpDef[j];
        }
        int nTrainG = 0;
        for (int i = 0; i < n; i++) { if (!gf.hold[(std::size_t)i]) { nTrainG++; } }
        const double lam = (double)g.gameRidge * (double)std::max(1, nTrainG);
        for (int it = 0; it < 40; it++) {
            double grad[K];
            double H[K][K];
            for (int a = 0; a < K; a++) {
                grad[a] = 0.0;
                for (int c = 0; c < K; c++) { H[a][c] = 0.0; }
            }
            for (int i = 0; i < n; i++) {
                if (gf.hold[(std::size_t)i]) { continue; }   /* 留出的不参与拟合 */
                double v = 0.0;
                for (int j = 0; j < K; j++) {
                    v += wp[j] * (gf.feat[(std::size_t)i * K + j] / colRms[j]);
                }
                const double sg = gf.sign[(std::size_t)i];
                const double u = sg * v / (double)g.gameK;
                double p;
                if (u >= 0.0) { p = 1.0 / (1.0 + std::exp(-u)); }
                else          { const double ex = std::exp(u); p = ex / (1.0 + ex); }
                const double gr = (p - gf.z[(std::size_t)i]) * sg / (double)g.gameK;
                const double wgt = p * (1.0 - p) / ((double)g.gameK * (double)g.gameK);
                double x[K];
                for (int j = 0; j < K; j++) {
                    x[j] = gf.feat[(std::size_t)i * K + j] / colRms[j];
                }
                for (int a = 0; a < K; a++) {
                    grad[a] += gr * x[a];
                    for (int c = 0; c < K; c++) { H[a][c] += wgt * x[a] * x[c]; }
                }
            }
            /* 岭：grad += lambda (wp − wpDef), H += lambda I */
            for (int j = 0; j < K; j++) {
                grad[j] += lam * (wp[j] - wpDef[j]);
                H[j][j] += lam;
            }
            double step[K];
            if (!solveLinear(H, grad, step)) { break; }
            double maxStep = 0.0;
            for (int j = 0; j < K; j++) {
                wp[j] -= step[j];
                maxStep = std::max(maxStep, std::fabs(step[j]));
            }
            if (maxStep < 1e-8) { break; }
        }
        double wFit[K];
        for (int j = 0; j < K; j++) { wFit[j] = wp[j] / colRms[j]; }
        double accFit = 0.0, accFitH = 0.0; int cntFit = 0, cntFitH = 0;
        const double lossFit = logLoss(wFit, accFit, cntFit, 0);
        const double lossFitH = logLoss(wFit, accFitH, cntFitH, 2);
        std::printf("[3] 拟合权重: 对数损失 %.5f (留出 %.5f) | 胜负方向正确率 %.1f%% (留出 %.1f%%)\n",
                    lossFit, lossFitH,
                    100.0 * accFit / (double)std::max(1, cntFit),
                    100.0 * accFitH / (double)std::max(1, cntFitH));
        std::printf("    岭 = %.3f x n_train (拉向手写权重), 训练样本 %d / 留出 %d\n",
                    (double)g.gameRidge, nTrainG, n - nTrainG);
        std::printf("    对照: 常数预测(全 0.5) 的对数损失 = %.5f\n", 0.6931472);
        std::printf("[4] 权重对照:\n     %-18s %12s %12s %8s\n", "feature", "default", "fitted", "ratio");
        for (int i = 0; i < K; i++) {
            std::printf("     %-18s %12.6f %12.6f %8.2f\n", Chess::evalFeatureName(i),
                        wDef[i], wFit[i], (std::fabs(wDef[i]) > 1e-12) ? wFit[i] / wDef[i] : 0.0);
        }
        std::printf("\n  CHESS_EVAL_WEIGHTS=");
        for (int i = 0; i < K; i++) { std::printf("%s%.6f", (i == 0) ? "" : ",", wFit[i]); }
        std::printf("\n");
        return 0;
    }
    std::vector<double> Feat;      /* positions × K */
    std::vector<double> Target;
    std::vector<int> Holdout;      /* 1 = 留出 */
    Feat.reserve((std::size_t)g.positions * K);
    Target.reserve((std::size_t)g.positions);
    Holdout.reserve((std::size_t)g.positions);
    int skipped = 0;
    const double t0 = nowSec();
    Chess pos;
    for (int i = 0; i < g.positions; i++) {
        makePosition(i, g.opening, g.seed, pos);
        if (pos.getResult(pos.sideToMove) != Chess::RESULT_ONGOING) { skipped++; continue; }
        envAb = pos;
        ab.getBestMove(pos.sideToMove, g.depth);
        if (!ab.getScoreValid()) { skipped++; continue; }
        double f[K];
        pos.evalFeatureVector(f);
        for (int j = 0; j < K; j++) { Feat.push_back(f[j]); }
        Target.push_back(ab.getLastScore());   /* 黑方视角 */
        Holdout.push_back((g.holdout > 1 && (i % g.holdout) == 0) ? 1 : 0);
    }
    const int n = (int)Target.size();
    std::printf("[1] 采样完成: %d 个样本 (跳过 %d), %.1f s (%.1f ms/局面)\n",
                n, skipped, nowSec() - t0, 1000.0 * (nowSec() - t0) / std::max(1, n));
    if (n < 50) { std::printf("[错误] 样本太少\n"); return 2; }

    /* ---- 2. 基线: 当前权重 ---- */
    double wDef[K];
    defaultWeights(wDef);
    double mseDefAll = 0.0, mseDefTrain = 0.0, mseDefHold = 0.0;
    double varAll = 0.0, meanT = 0.0;
    int nHold = 0, nTrain = 0;
    for (int i = 0; i < n; i++) { meanT += Target[i]; }
    meanT /= (double)n;
    for (int i = 0; i < n; i++) {
        double s = 0.0;
        for (int j = 0; j < K; j++) { s += wDef[j] * Feat[(std::size_t)i * K + j]; }
        const double e = s - Target[i];
        mseDefAll += e * e;
        varAll += (Target[i] - meanT) * (Target[i] - meanT);
        if (Holdout[i]) { mseDefHold += e * e; nHold++; }
        else            { mseDefTrain += e * e; nTrain++; }
    }
    mseDefAll /= (double)n;
    if (nHold > 0) { mseDefHold /= (double)nHold; }
    mseDefTrain /= (double)std::max(1, nTrain);
    varAll /= (double)n;
    std::printf("[2] 当前手工权重: 全部 MSE %.6f (R2 %.4f) | 训练 %.6f | 留出 %.6f (n=%d)\n",
                mseDefAll, 1.0 - mseDefAll / std::max(1e-12, varAll),
                mseDefTrain, mseDefHold, nHold);

    /* ---- 3. 最小二乘（只用训练集）----
       ⚠ 必须**先标准化再解法方程**: 这批特征里 `guards` **恰好等于**
       `mat_shi + mat_xiang`（都是"士象个数差"）⇒ 设计阵有**精确的零方向**，
       不标准化的直接解法方程条件数 ~1e9，解出来是垃圾（实测：拟合后 MSE 0.043
       **比"直接预测均值"的 0.039 还差** —— 一个数学上不可能的结果，就是它抓出来的）。
       标准化 + 很小的岭（标准化尺度上的 1e-4）把零方向压到最小范数，预测值稳定。
    */
    double colRms[K];
    for (int j = 0; j < K; j++) {
        double s2 = 0.0;
        for (int i = 0; i < n; i++) {
            if (Holdout[i]) { continue; }
            const double x = Feat[(std::size_t)i * K + j];
            s2 += x * x;
        }
        colRms[j] = std::sqrt(s2 / (double)std::max(1, nTrain));
        if (colRms[j] < 1e-12) { colRms[j] = 1.0; }   /* 恒为 0 的列（如将的材质）不缩放 */
    }
    double A[K][K];
    double b[K];
    for (int i = 0; i < K; i++) {
        b[i] = 0.0;
        for (int j = 0; j < K; j++) { A[i][j] = 0.0; }
    }
    for (int i = 0; i < n; i++) {
        if (Holdout[i]) { continue; }
        const double *f = &Feat[(std::size_t)i * K];
        double z[K];
        for (int a = 0; a < K; a++) { z[a] = f[a] / colRms[a]; }
        for (int a = 0; a < K; a++) {
            b[a] += z[a] * Target[i];
            for (int c = 0; c < K; c++) { A[a][c] += z[a] * z[c]; }
        }
    }
    for (int i = 0; i < K; i++) { A[i][i] += 1e-4 * (double)std::max(1, nTrain); }
    double wScaled[K];
    if (!solveLinear(A, b, wScaled)) {
        std::printf("[错误] 法方程奇异 —— 标准化之后仍然奇异（检查是否有重复特征）\n");
        return 2;
    }
    double wFit[K];
    for (int j = 0; j < K; j++) { wFit[j] = wScaled[j] / colRms[j]; }
    std::printf("[2b] 特征列 RMS (标准化用): ");
    for (int j = 0; j < K; j++) { std::printf("%s%.3f", (j ? " " : ""), colRms[j]); }
    std::printf("\n");
    double mseFitTrain = 0.0, mseFitHold = 0.0, mseFitAll = 0.0;
    for (int i = 0; i < n; i++) {
        double s = 0.0;
        for (int j = 0; j < K; j++) { s += wFit[j] * Feat[(std::size_t)i * K + j]; }
        const double e = s - Target[i];
        mseFitAll += e * e;
        if (Holdout[i]) { mseFitHold += e * e; }
        else            { mseFitTrain += e * e; }
    }
    mseFitAll /= (double)n;
    mseFitTrain /= (double)std::max(1, nTrain);
    if (nHold > 0) { mseFitHold /= (double)nHold; }
    std::printf("[3] 拟合权重:     全部 MSE %.6f (R2 %.4f) | 训练 %.6f | 留出 %.6f\n",
                mseFitAll, 1.0 - mseFitAll / std::max(1e-12, varAll), mseFitTrain, mseFitHold);
    std::printf("    留出 MSE 变化: %.6f -> %.6f (%.2fx)\n", mseDefHold, mseFitHold,
                (mseFitHold > 1e-12) ? mseDefHold / mseFitHold : 0.0);

    /* ---- 4. 权重对照表 ---- */
    std::printf("[4] 权重对照:\n     %-18s %12s %12s %8s\n", "feature", "default", "fitted", "ratio");
    for (int i = 0; i < K; i++) {
        std::printf("     %-18s %12.6f %12.6f %8.2f\n", Chess::evalFeatureName(i),
                    wDef[i], wFit[i], (std::fabs(wDef[i]) > 1e-12) ? wFit[i] / wDef[i] : 0.0);
    }
    std::printf("\n  CHESS_EVAL_WEIGHTS=");
    for (int i = 0; i < K; i++) { std::printf("%s%.6f", (i == 0) ? "" : ",", wFit[i]); }
    std::printf("\n");
    std::printf("  ⚠ 拟合只保证「更像 ab-4 的静态分」; 棋力必须用 40 局配对口径判"
                "（基线 84.2%% vs MCTS-800 / 16.7%% vs ab-4）。\n");

    if (!g.csv.empty()) {
        std::FILE *f = std::fopen(g.csv.c_str(), "wb");
        if (f != nullptr) {
            std::fprintf(f, "row,target,holdout,evalDefault,evalFitted\n");
            for (int i = 0; i < n; i++) {
                double s0 = 0.0, s1 = 0.0;
                for (int j = 0; j < K; j++) {
                    const double x = Feat[(std::size_t)i * K + j];
                    s0 += wDef[j] * x;
                    s1 += wFit[j] * x;
                }
                std::fprintf(f, "%d,%.6f,%d,%.6f,%.6f\n", i, Target[i], Holdout[i], s0, s1);
            }
            std::fclose(f);
            std::printf("[5] 逐样本 CSV: %s\n", g.csv.c_str());
        }
    }
    return 0;
}
