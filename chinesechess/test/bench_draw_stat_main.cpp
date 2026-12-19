/*
 * bench_draw_stat_main.cpp - 决胜率 / 和棋分桶 / 平均手数 的运行级读数 (不进 ctest)
 * ============================================================================
 *
 * 回答的是 `chinesechess/docs/opt_plan_from_rl_rgsc_2026_12.md` 的 P0.1 与 P0.2:
 *
 *   * P0.1 的"监控四件套"里，**决胜率**与**平均手数**这两项在训练侧还没有工具读数；
 *   * P0.2 的"手数上限与'截断算不算和棋'的语义"必须先有读数才谈得上决策 ——
 *     V12 (`sparse_reward_optimization_plan_2026_11.md` §9) 已经量过: 训练台架 60 ply
 *     上限下 **19/20 局是截断、规则判和 0 局** ⇒ 和棋惩罚/和棋口径在当前配置上**空转**。
 *
 * 所以本工具只做一件事: **用一份给定权重自对弈 N 局，把"结束方式"分桶数出来**:
 *
 *   将杀/困毙 (决定性) | 三次重复 (规则和) | 自然限着 (规则和) | 手数上限截断 (不是规则和)
 *
 * 以及三个聚合量: 决胜率、平均手数、**和棋中"子力优势 ≥ 阈值"的占比** (该赢没赢)。
 *
 * 三条口径必须写清楚 (否则读数会被读错):
 *   1. **截断 ≠ 和棋**: 工程纪律是 `END_TRUNCATED != DRAW` (见 rl/diag.h)。本工具把截断
 *      单列一桶, 并且**不**把它算进"规则判和" —— 这正是 P0.2 要决策的那件事。
 *   2. **子力差用 agent 自己的 `materialOfColor`** (非将子力, 与奖励口径同一个刻度,
 *      一方满盘 3.5)。它读的是 agent 的棋盘, 而 agent 与调用方**共用同一个 Chess**。
 *   3. **温度 0**: 选点确定性 + 开局由局号决定 ⇒ 同 seed 两次运行逐局可复现。
 *
 * 用法:
 *   bench_draw_stat [--games=20] [--plies=60] [--sims=200] [--opening=4]
 *                   [--seed=20260101] [--load=weights/ppomcts_seq_agent.dat]
 *                   [--backbone=seq|mlp|tb] [--pos=2d|1d|rope] [--mat-thresh=1.5]
 *                   [--csv=PATH] [--verbose]
 *
 * 典型跑法 (P0.2: 同一个 seed 下只改手数上限, 看规则判和是否真的出现):
 *   bench_draw_stat --games=20 --plies=60  --sims=200 --backbone=mlp
 *   bench_draw_stat --games=20 --plies=120 --sims=200 --backbone=mlp
 *   bench_draw_stat --games=20 --plies=200 --sims=200 --backbone=mlp
 */
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "chess.h"
#include "chessstate.h"
#include "ppomcts_agent.h"
#include "rl/util.hpp"

namespace {

struct Cfg {
    int  games      = 20;
    int  maxPlies   = 60;
    int  sims       = 200;
    int  openingPlies = 4;
    unsigned seed   = 20260101u;
    std::string loadPrefix = "weights/ppomcts_seq_agent.dat";
    std::string backbone   = "seq";
    std::string posKey;
    double matThresh = 1.5;    /* 和棋里"该赢没赢"的子力差阈值 (一方满盘 3.5) */
    std::string csv;
    bool verbose    = false;
};

Cfg g_cfg;

void parseArgs(int argc, char **argv)
{
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        auto val = [&](const char *key) -> const char* {
            const std::size_t n = std::strlen(key);
            if (std::strncmp(a, key, n) == 0 && a[n] == '=') { return a + n + 1; }
            return nullptr;
        };
        if (const char *v = val("--games"))     { g_cfg.games = std::atoi(v); }
        else if (const char *v = val("--plies"))  { g_cfg.maxPlies = std::atoi(v); }
        else if (const char *v = val("--sims"))   { g_cfg.sims = std::atoi(v); }
        else if (const char *v = val("--opening")){ g_cfg.openingPlies = std::atoi(v); }
        else if (const char *v = val("--seed"))   { g_cfg.seed = (unsigned)std::atoi(v); }
        else if (const char *v = val("--load"))   { g_cfg.loadPrefix = v; }
        else if (const char *v = val("--backbone")) { g_cfg.backbone = v; }
        else if (const char *v = val("--pos"))    { g_cfg.posKey = v; }
        else if (const char *v = val("--mat-thresh")) { g_cfg.matThresh = std::atof(v); }
        else if (const char *v = val("--csv"))    { g_cfg.csv = v; }
        else if (std::strcmp(a, "--verbose") == 0) { g_cfg.verbose = true; }
        else if (std::strcmp(a, "--help") == 0 || std::strcmp(a, "-h") == 0) {
            std::printf(
                "用法: bench_draw_stat [--games=20] [--plies=60] [--sims=200] [--opening=4]\n"
                "                     [--seed=N] [--load=PREFIX] [--backbone=seq|mlp|tb]\n"
                "                     [--pos=1d|2d|rope] [--mat-thresh=1.5] [--csv=PATH] [--verbose]\n"
                "口径: 自对弈 N 局后按结束方式分桶 (将杀 | 三次重复 | 自然限着 | 截断),\n"
                "      截断**不算和棋**; 同 seed 只改 --plies 即 P0.2 的单变量对照。\n"
                "      seq 权重必须 --pos=2d (否则被参数量指纹拒绝)。\n");
            std::exit(0);
        }
        else { std::fprintf(stderr, "未知参数: %s (--help 看用法)\n", a); std::exit(2); }
    }
    if (g_cfg.games < 1) { g_cfg.games = 1; }
    if (g_cfg.maxPlies < 2) { g_cfg.maxPlies = 2; }
    if (g_cfg.sims < 1) { g_cfg.sims = 1; }
    if (g_cfg.openingPlies < 0) { g_cfg.openingPlies = 0; }
    if (g_cfg.matThresh < 0.0) { g_cfg.matThresh = 1.5; }
}

/*
 *  随机开局: 由局号决定 (与 bench_value_rank / bench_ppo_sims 同一纪律) ——
 *  同一个 seed + 同一个 --opening 下, 不同 --plies 的运行打的是**同一批**开局,
 *  于是"手数上限"是唯一变量 (P0.2 要的正是这个单变量对照)。
 */
void openingFor(int gameIndex, Chess &c)
{
    c.reset();
    std::mt19937 rng((unsigned)(g_cfg.seed + (unsigned)gameIndex * 7919u));
    int turn = Stone::COLOR_RED;
    for (int i = 0; i < g_cfg.openingPlies; i++) {
        std::vector<Step *> legal;
        c.sample(turn, legal);
        if (legal.empty()) { Steps::instance().put(legal); return; }
        std::uniform_int_distribution<std::size_t> pick(0, legal.size() - 1);
        const Step chosen(*legal[pick(rng)]);
        Steps::instance().put(legal);
        double dummy = 0.0;
        const int saved = c.sideToMove;
        c.sideToMove = turn;
        c.moveForward(&chosen, dummy);
        c.sideToMove = saved;
        turn = (turn == Stone::COLOR_RED) ? Stone::COLOR_BLACK : Stone::COLOR_RED;
    }
}

/* 结束方式的分桶 —— 与 rl/diag.h 的 END_* 同一个口径: 截断**不是**和棋 */
enum EndKind { END_MATE = 0, END_REPEAT, END_NATURAL, END_TRUNCATED, END_BROKEN, END_KINDS };

const char *endName(int k)
{
    switch (k) {
    case END_MATE:      return "将杀/困毙";
    case END_REPEAT:    return "三次重复 (规则和)";
    case END_NATURAL:   return "自然限着 (规则和)";
    case END_TRUNCATED: return "手数上限截断 (不是和棋)";
    default:            return "非法走法 (中止)";
    }
}

} // namespace

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    parseArgs(argc, argv);

    /*
       [2026-12-20 R17] 骨干名统一走 `RL::PPO::parseBackbone()`（与 `backboneKey()` 互逆，
       大小写不敏感、含别名）—— 原来这里手写 `== "mlp"` / `== "tb"`，于是 8 个 bench
       工具各自维护了一份名字表，`conv` 到底是 ConvExperts 还是 ConvDense 就各写各的
       （`train_awr` 至今把 `conv` 映成 ConvDense，见那一处的说明）。
       本工具的历史默认仍是 SeqExperts（`--backbone` 不传时），只换解析口。
    */
    RL::PPO::Backbone bb = RL::PPO::Backbone::SeqExperts;
    if (!g_cfg.backbone.empty()) {
        if (!RL::PPO::parseBackbone(g_cfg.backbone.c_str(), bb)) {
            std::fprintf(stderr, "未知骨干: %s (可用名见 RL::PPO::backboneKey: "
                                 "seq|mlp|tb|conv|conv-dense|...)\n", g_cfg.backbone.c_str());
            return 2;
        }
    }

    Chess c;
    c.reset();

    RL::Random::setSeed(g_cfg.seed);
    PPOMCTSAgent ag(c, 64, 0.99f, 0.001f, 1.414f, 64, 0.1f, false /*withGrad*/, bb);
    ag.replayBatchSize = 0;

    if (!g_cfg.posKey.empty()) {
        if (!ag.setExpertPosMode(g_cfg.posKey)) {
            std::printf("**位置编码设置失败: --pos=%s (只对 seq 骨干, 键 1d|2d|rope)**\n",
                        g_cfg.posKey.c_str());
            return 2;
        }
    }
    const bool ok = ag.loadModel(g_cfg.loadPrefix);

    std::printf("=== 决胜率 / 和棋分桶 / 平均手数 (P0.1 + P0.2) ===\n");
    std::printf("权重   : %s (%s)  骨干=%s\n", g_cfg.loadPrefix.c_str(),
                ok ? "载入成功" : "**失败 —— 读数是随机权重**",
                RL::PPO::backboneName(bb));
    std::printf("口径   : 自对弈 %d 局, 每步 %d 次模拟, 每局最多 %d ply, 随机开局 %d 步"
                " (局号决定), 温度 0, seed=%u\n",
                g_cfg.games, g_cfg.sims, g_cfg.maxPlies, g_cfg.openingPlies, g_cfg.seed);
    std::printf("         截断**不**算和棋 (与 rl/diag.h 的 END_TRUNCATED 同口径);"
                " 子力差阈值 ±%.2f\n\n", g_cfg.matThresh);

    int kindCount[END_KINDS] = { 0, 0, 0, 0, 0 };
    int pliesTotal = 0;
    /* 和棋里"子力优势 ≥ 阈值"的局 (该赢没赢) */
    int drawWithAdvantage = 0, drawsTotal = 0;
    double advSum = 0.0;

    FILE *csv = nullptr;
    if (!g_cfg.csv.empty()) {
        csv = std::fopen(g_cfg.csv.c_str(), "wb");
        if (csv) {
            std::fprintf(csv, "game,plies,end_kind,material_diff,result\n");
        }
    }

    for (int g = 0; g < g_cfg.games; g++) {
        openingFor(g, c);
        int turn = (g_cfg.openingPlies % 2 == 0) ? Stone::COLOR_RED : Stone::COLOR_BLACK;
        int plies = 0;
        int endKind = END_TRUNCATED;
        int result = Chess::RESULT_ONGOING;
        bool broken = false;

        while (plies < g_cfg.maxPlies) {
            const int res = c.getResult(turn);
            if (res != Chess::RESULT_ONGOING) { result = res; break; }
            const Step s = ag.selectMove(turn, g_cfg.sims, 0.0f);
            if (!s.valid) { broken = true; break; }
            double dummy = 0.0;
            c.moveForward(&s, dummy);
            turn = (turn == Stone::COLOR_RED) ? Stone::COLOR_BLACK : Stone::COLOR_RED;
            plies++;
        }

        /*
           结束方式的分桶。判据顺序与 rl/diag.h 同源: **截断不算和棋**。
           这里**再判一次** getResult: 最后一手可能正好是将杀, 而循环退出时
           result 还停在 ONGOING —— 不重判就会把"将杀"错记成"截断"。
        */
        if (broken) {
            endKind = END_BROKEN;
        } else {
            result = c.getResult(turn);
            if (result == Chess::RESULT_ONGOING) {
                /* 到上限仍未终局: 若此刻已三次重复, 按规则它仍是"规则判和" */
                if (ChessState::repetitionCount(c) >= 3) {
                    endKind = END_REPEAT;
                    result = Chess::RESULT_DRAW;
                } else {
                    endKind = END_TRUNCATED;
                }
            } else if (result == Chess::RESULT_DRAW) {
                endKind = (ChessState::repetitionCount(c) >= 3) ? END_REPEAT : END_NATURAL;
            } else {
                endKind = END_MATE;
            }
        }

        /* 子力差 (红视角): 只用非将子力, 与奖励口径同一刻度 */
        const double matRed = ag.materialOfColor(Stone::COLOR_RED);
        const double matBlack = ag.materialOfColor(Stone::COLOR_BLACK);
        const double matDiff = matRed - matBlack;

        kindCount[endKind] = kindCount[endKind] + 1;
        pliesTotal += plies;
        if (result == Chess::RESULT_DRAW) {
            drawsTotal++;
            advSum += matDiff;
            if (std::fabs(matDiff) >= g_cfg.matThresh) { drawWithAdvantage++; }
        }

        if (g_cfg.verbose) {
            std::printf("  game %2d: %3d ply  %-24s 子力差 %+.2f\n", g + 1, plies,
                        endName(endKind), matDiff);
        }
        if (csv) {
            std::fprintf(csv, "%d,%d,%d,%.4f,%d\n", g, plies, endKind, matDiff, result);
        }
    }
    if (csv) { std::fclose(csv); }

    const int decisive = kindCount[END_MATE];
    const int ruleDraws = kindCount[END_REPEAT] + kindCount[END_NATURAL];
    const double n = (double)g_cfg.games;

    std::printf("=== 结果 (%d 局) ===\n", g_cfg.games);
    std::printf("  决胜率         : %.1f%%  (将杀/困毙 %d 局)\n", 100.0 * decisive / n, decisive);
    std::printf("  规则判和       : %d 局 (三次重复 %d / 自然限着 %d)\n",
                ruleDraws, kindCount[END_REPEAT], kindCount[END_NATURAL]);
    std::printf("  截断           : %d 局 (%.1f%%, **不是和棋**)\n",
                kindCount[END_TRUNCATED], 100.0 * kindCount[END_TRUNCATED] / n);
    if (kindCount[END_BROKEN] > 0) {
        std::printf("  中止           : %d 局 (非法走法)\n", kindCount[END_BROKEN]);
    }
    std::printf("  平均手数       : %.1f ply\n", (double)pliesTotal / n);
    std::printf("  和棋中子力差均值 : %+.2f (红视角, 非将子力, 一方满盘 3.5)\n",
                (drawsTotal > 0) ? advSum / (double)drawsTotal : 0.0);
    std::printf("  该赢没赢       : %d/%d 局 (和棋中 |子力差| ≥ %.2f)\n",
                drawWithAdvantage, drawsTotal, g_cfg.matThresh);

    /*
        P0.2 的判读: 60 ply 上限下规则判和能不能出现 —— 这是"和棋惩罚/和棋口径是否空转"
        (V12) 的直接判据。出现 0 局 = 空转, 与 V12 一致; 出现非零 = 口径可以开始起作用。
    */
    std::printf("\n=== 判读 (P0.2) ===\n");
    if (ruleDraws == 0) {
        std::printf("  规则判和 **0 局** ⇒ 当前 --plies=%d 下和棋口径**空转** (与 V12 的 19/20 截断一致)。\n",
                    g_cfg.maxPlies);
        std::printf("  要让它真起作用, 必须提高 --plies 直到规则判和出现, 或者决定"
                    "\"截断算不算和棋\" (设计问题)。\n");
    } else {
        std::printf("  规则判和 **%d 局** ⇒ 该口径在 --plies=%d 下真的会触发, 可以开始谈奖励/语义。\n",
                    ruleDraws, g_cfg.maxPlies);
    }
    std::printf("  决胜率 %.1f%% 的参考值: `rl_rgsc.opt` 建议的目标是 >10%%;"
                " <1%% 视为自对弈闭环塌了。\n", 100.0 * decisive / n);
    if (!ok) {
        std::printf("  **权重没载入**: 上面是随机权重的读数, 不能当结论。\n");
    }
    return 0;
}
