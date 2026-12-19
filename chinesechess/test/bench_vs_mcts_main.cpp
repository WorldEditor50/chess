/*
 * bench_vs_mcts_main.cpp - 对**固定锚点 MCTS-N** 的配对评测 + "对它训练后重测" (不进 ctest)
 * ============================================================================
 *
 * 为什么单独一个工具 (而不是复用 bench_dense_reward / bench_agent_arena):
 *
 * 1. **上一轮实测的零分布** (chinesechess/docs/sparse_reward_optimization_plan_2026_11.md §9.6):
 *    两臂同口径、只换训练 seed, 在 400 局预算下配对得分率摆到 **30.8% ~ 68.6%**
 *    (反向对照证明不是工具偏差)。机制是**自对弈的 co-adaptation divergence**:
 *    两臂各自对着自己演化, 起点微小差异被复合放大。
 *    ⇒ **自对弈训练 + 互打**这个协议本身不能用来判定配置优劣。
 *
 * 2. 本工具走的是那条结论推荐的替代协议: **对着固定对手训练, 对着固定锚点评测**。
 *    MCTS 用的是手工评估 + 随机 rollout, **不学习** ⇒ 它不随 agent 成长,
 *    两臂之间不再有 co-adaptation 通道。而且评测给的是**绝对读数**
 *    ("对 MCTS-800 的得分率"), 不是相对读数, 便于跨会话比较。
 *
 * 3. `bench_agent_arena` 的 `--sims` 是 **A/B 共用**的 (等预算), 而本工程的
 *    "MCTS-800 锚点"是 **PPO@1600 vs MCTS@800** 的固定口径 (见
 *    chinesechess/docs/agent_optimization_plan_2026_11.md §9.3 的 59.5% 读数)。
 *    这里把两边的预算**分开给** (`--ppo-sims` / `--mcts-sims`), 与那个历史口径对齐。
 *
 * 它做什么:
 *   ① **基线**: PPO agent (可选载入权重) 对 MCTS-N 打 `2*pairs` 局配对局
 *      (同开局集、换先后手、到上限按子力裁定) → 得分率 + Wilson CI + 子力差 + 和棋数;
 *   ② **优化**: `--train=K` 时先让它对着**这个固定 MCTS-N** 训练 K 局
 *      (`enableMixedOpponentTraining(1.0f, N, 0)` ⇒ 池子里只有 MCTS-N), 再**重测同一批局**。
 *      两行读数直接给出"对它训练到底有没有用"。
 *
 * 用法:
 *   cmake --build <build> --target bench_vs_mcts
 *   # 基线 (12 局, 约 10 分钟: MCTS-800 是 ~0.8 s/步)
 *   <build>/bench_vs_mcts --load=weights/ppomcts_mlp_kill_agent.dat --pairs=6
 *   # 对 MCTS-800 训练 20 局后重测
 *   <build>/bench_vs_mcts --load=... --pairs=6 --train=20
 *   # 省钱冒烟 (MCTS-64; 只验接线, 读数不可比)
 *   <build>/bench_vs_mcts --load=... --pairs=2 --mcts-sims=64 --ppo-sims=64 --moves=40
 *
 * ⚠ 成本与统计口径 (照抄工程纪律, 别读错):
 *   * MCTS-800 ≈ **0.8 s/步** ⇒ 60 手一局 ≈ **48 s**; 配对 6 对 (12 局) ≈ **10 分钟**。
 *   * 要"敢下结论"的历史口径是 **n≥100 分胜负局** (agent_optimization_plan §8),
 *     即 n=200 局 ≈ **2.7 小时**。本工具的默认规模只能当**方向**。
 *   * 到上限按**子力裁定** —— 工程实测过"80 手上限 + MCTS-800 ⇒ 16 局全和, 判别力 0"
 *     (chinesechess/docs/dqnmcts_moe_mcts800_2026_09.md §5)。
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

#include "chess.h"
#include "chessboard.h"     /* 只为读界面口径 (greedyKillValuesOf) —— 单一来源 */
#include "mcts.h"
#include "ppomcts_agent.h"
#include "rl/util.hpp"

namespace {

struct Cfg {
    std::string load = "weights/ppomcts_mlp_kill_agent.dat";
    int   pairs = 6;          /* 配对数: 每对两局 (换先后手) => 2*pairs 局 */
    int   moves = 120;        /* 手数上限 (与界面一致) */
    int   mctsSims = 800;     /* 锚点: MCTS-800 */
    int   ppoSims = 1600;     /* 界面上 PPO 那一支的预算 (与 MCTS-800 锚点口径一致) */
    int   train = 0;          /* >0 = 先对着这个 MCTS-N 训练这么多局, 再重测 */
    int   trainSims = 800;    /* 训练时对手(=MCTS)每手预算; 默认与锚点一致 */
    int   trainMoves = 60;    /* 训练局手数上限 (与界面训练同档) */
    unsigned seed = 20241123u;
    bool  dense = true;       /* 是否套用界面的"贪婪/稠密"口径 (读 ChessBoard 元数据) */
    /*
       [2026-12-19 §T35] `--hand-blend=<b>`：叶子手工评估的权重（**类默认 0 = 纯 critic**）。
       ⚠ 本工具以前**没有**这个开关 ⇒ 它一直用类默认 b=0（critic 叶子）在测，而**界面**
       那一支是 b=1.0（手工评估叶子）。所以"本工具量的就是界面上那一支"那句注释只在
       贪婪/稠密那一层成立，**叶子估值这一层不成立**（2026-12-19 才发现，见 docs §11.9）。
       默认 0 ⇒ 既有读数逐位不变。
    */
    float handBlend = 0.0f;
    bool  verbose = false;
};

Cfg g_cfg;

void wilson(double wins, double n, double &lo, double &hi)
{
    if (n <= 0.0) { lo = 0.0; hi = 1.0; return; }
    const double z = 1.959963984540054;
    const double p = wins / n;
    const double z2 = z * z;
    const double denom = 1.0 + z2 / n;
    const double center = (p + z2 / (2.0 * n)) / denom;
    const double half = (z * std::sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))) / denom;
    lo = std::max(0.0, center - half);
    hi = std::min(1.0, center + half);
}

double materialOf(const Chess &c, int color)
{
    double sum = 0.0;
    for (int i = 0; i < 32; i++) {
        const Stone *s = c.stones[i];
        if (s == nullptr || !s->alive || s->color != color) { continue; }
        if (s->type == Stone::TYPE_JIANG) { continue; }
        sum += s->value;
    }
    return sum;
}

struct EvalResult {
    int games = 0, wins = 0, losses = 0, draws = 0, broken = 0;
    double materialSum = 0.0;      /* agent 视角的子力差累计 */
    double secs = 0.0;
};

/*
 * 配对评测: 同一批随机开局, 每个开局两局 (agent 先红再黑)。
 * 温度 0 + 关根噪声 = 确定性; 到上限按子力裁定 (连续 + 离散两个判据都报)。
 */
EvalResult evalVsMcts(PPOMCTSAgent &ag, int mctsSims, int pairs, int maxPlies, unsigned seed,
                      bool verbose)
{
    EvalResult r;
    auto t0 = std::chrono::steady_clock::now();
    /*
       [2026-12-19] **每个阶段都从同一颗种子重播随机流。**
       以前 ①②③ 三段是连续跑的: ①之后训练消耗掉一截 `RL::Random`、②之后又消耗一截,
       于是"训练前 / 训练后 / 重新载回原权重"三段看到的根本不是同一条随机流 ——
       三段之`间`的差里混着"换了一批随机数", 只有拿 ③ 当噪声尺才勉强能看
       (实测 ③ 与 ① 本应相同, 却差出 15pp: 90.0% vs 75.0%)。
       修后: ①与③(重载原权重) **必须逐位相同** —— 工具在 ④ 里自己断言这一条,
       它同时是"随机流真的钉住了"的自检。见 docs/tjong_style_training_2026_12.md §10.7。
    */
    RL::Random::setSeed(seed);
    RL::Random::setLegacySeed(seed);
    for (int p = 0; p < pairs; p++) {
        for (int swap = 0; swap < 2; swap++) {
            Chess c;
            c.reset();
            /* MCTS 绑的是**这一局的棋盘** (它持有 Chess&), 所以每局重建 */
            MCTS mcts(c);
            /* 固定开局: 用 (seed, p) 确定性生成 —— 两局起点完全相同 */
            std::mt19937_64 advOpen(seed + (unsigned long long)p);
            for (int k = 0; k < 6; k++) {
                std::vector<Step *> legal;
                c.sample(c.sideToMove, legal);
                if (legal.empty()) { Steps::instance().put(legal); break; }
                std::uniform_int_distribution<std::size_t> pick(0, legal.size() - 1);
                Step applied = *legal[pick(advOpen)];
                Steps::instance().put(legal);
                double dummy = 0.0;
                c.moveForward(&applied, dummy);
            }

            const int agColor = (swap == 0) ? Stone::COLOR_RED : Stone::COLOR_BLACK;
            int plies = 0;
            bool bad = false;
            while (true) {
                if (c.getResult(c.sideToMove) != Chess::RESULT_ONGOING) { break; }
                if (plies >= maxPlies) { break; }
                const bool agTurn = (c.sideToMove == agColor);
                Step m;
                if (agTurn) {
                    ag.chess = c;      /* selectMove 用 agent 自己的棋盘 */
                    m = ag.selectMove(c.sideToMove, g_cfg.ppoSims, 0.0f);
                } else {
                    m = mcts.findBestMove(c.sideToMove, mctsSims);
                }
                if (!m.valid) { bad = true; break; }
                double dummy = 0.0;
                c.moveForward(&m, dummy);
                plies++;
            }
            r.games++;
            if (bad) {
                r.broken++;
                if (verbose) { std::printf("  [%d/%d] **非法走法**\n", p, swap); }
                continue;
            }

            const int oppColor = (agColor == Stone::COLOR_RED) ? Stone::COLOR_BLACK
                                                               : Stone::COLOR_RED;
            const double diff = materialOf(c, agColor) - materialOf(c, oppColor);
            r.materialSum += diff;

            const int res = c.getResult(c.sideToMove);
            double score = 0.0;   /* agent 视角 */
            if (res == Chess::RESULT_ONGOING) {
                score = (diff > 1e-9) ? 1.0 : (diff < -1e-9 ? -1.0 : 0.0);
            } else {
                const int winner = winnerOfResult(res);
                score = (winner == Stone::COLOR_NONE) ? 0.0 : ((winner == agColor) ? 1.0 : -1.0);
            }
            if (score > 0.0)      { r.wins++; }
            else if (score < 0.0) { r.losses++; }
            else                  { r.draws++; }
            if (verbose) {
                std::printf("  [%d/%d] agent 执%s %3d 手 -> %s (子力差 %+.2f)\n", p, swap,
                            (agColor == Stone::COLOR_RED) ? "红" : "黑", plies,
                            (score > 0.0) ? "胜" : (score < 0.0 ? "负" : "和"), diff);
            }
        }
    }
    r.secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return r;
}

void printResult(const char *tag, const EvalResult &r, int mctsSims)
{
    const double decided = (double)(r.wins + r.losses);
    const double scoreAll = (r.games > 0)
                                ? (double)(r.wins * 2 + r.draws) / (2.0 * (double)r.games)
                                : 0.0;
    const double scoreDec = (decided > 0.0) ? (double)r.wins / decided : 0.5;
    double lo = 0.0, hi = 0.0;
    wilson((double)r.wins, decided, lo, hi);
    const double elo = (scoreDec > 0.0 && scoreDec < 1.0)
                           ? (-400.0 * std::log10(1.0 / scoreDec - 1.0)) : 0.0;
    std::printf("\n--- %s: 对 MCTS-%d ---\n", tag, mctsSims);
    std::printf("  %d 局: %d 胜 / %d 和 / %d 负 / 非法 %d (%.1f s, %.1f s/局)\n",
                r.games, r.wins, r.draws, r.losses, r.broken, r.secs,
                r.secs / std::max(1, r.games));
    std::printf("  得分率 (全部局)        = %.1f%%\n", 100.0 * scoreAll);
    std::printf("  得分率 (只算分胜负局)  = %.1f%%  Wilson 95%% CI [%.1f%%, %.1f%%]  Elo %+.0f\n",
                100.0 * scoreDec, 100.0 * lo, 100.0 * hi, elo);
    std::printf("  子力差 (agent 视角): 合计 %+.2f / 每局 %+.3f\n",
                r.materialSum, r.materialSum / std::max(1, r.games));
    if (decided < 30.0) {
        std::printf("  ⚠ 分胜负局只有 %d 局 < 30: 这条读数**只能当方向**"
                    " (工程口径: n>=100 才值得看一眼)\n", (int)decided);
    }
}

} // namespace

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    for (int i = 1; i < argc; i++) {
        const char *s = argv[i];
        if (std::strncmp(s, "--load=", 7) == 0)        { g_cfg.load = s + 7; }
        else if (std::strncmp(s, "--pairs=", 8) == 0)  { g_cfg.pairs = std::atoi(s + 8); }
        else if (std::strncmp(s, "--moves=", 8) == 0)  { g_cfg.moves = std::atoi(s + 8); }
        else if (std::strncmp(s, "--mcts-sims=", 12) == 0) { g_cfg.mctsSims = std::atoi(s + 12); }
        else if (std::strncmp(s, "--ppo-sims=", 11) == 0)  { g_cfg.ppoSims = std::atoi(s + 11); }
        else if (std::strncmp(s, "--train=", 8) == 0)  { g_cfg.train = std::atoi(s + 8); }
        else if (std::strncmp(s, "--train-sims=", 13) == 0) { g_cfg.trainSims = std::atoi(s + 13); }
        else if (std::strncmp(s, "--train-moves=", 14) == 0) { g_cfg.trainMoves = std::atoi(s + 14); }
        else if (std::strncmp(s, "--seed=", 7) == 0)   { g_cfg.seed = (unsigned)std::strtoul(s + 7, nullptr, 10); }
        else if (std::strcmp(s, "--no-dense") == 0)    { g_cfg.dense = false; }
        else if (std::strncmp(s, "--hand-blend=", 13) == 0) {
            g_cfg.handBlend = (float)std::atof(s + 13);
        }
        else if (std::strcmp(s, "--verbose") == 0)     { g_cfg.verbose = true; }
        else {
            std::printf("[错误] 未知参数 %s\n"
                        "  可选: --load= --pairs= --moves= --mcts-sims= --ppo-sims= "
                        "--train= --train-sims= --train-moves= --seed= --no-dense --verbose\n", s);
            return 2;
        }
    }
    if (g_cfg.pairs <= 0 || g_cfg.mctsSims <= 0 || g_cfg.ppoSims <= 0) {
        std::printf("[错误] --pairs/--mcts-sims/--ppo-sims 都必须 > 0\n");
        return 2;
    }

    std::printf("=== bench_vs_mcts: 对固定锚点 MCTS-%d 的配对评测 ===\n", g_cfg.mctsSims);
    std::printf("权重: %s | PPO 预算=%d/步 | 锚点预算=%d/步 | 手数上限=%d\n",
                g_cfg.load.c_str(), g_cfg.ppoSims, g_cfg.mctsSims, g_cfg.moves);
    std::printf("配对: %d 对 = %d 局 (同开局集, 换先后手, 到上限按子力裁定)\n",
                g_cfg.pairs, g_cfg.pairs * 2);
    std::printf("预算: 预计 %.1f 分钟 (MCTS-%.0f 约 0.8 s/步)\n\n",
                (double)(g_cfg.pairs * 2) * (double)g_cfg.moves * 0.8 / 60.0 * 0.6,
                (double)g_cfg.mctsSims);

    Chess env;
    env.reset();
    RL::Random::setSeed(g_cfg.seed);
    /* [2026-12-19] 锚点 MCTS 的 EXPANSION/模拟与随机开局走 std::rand() ⇒ 也必须由
       --seed 派生，否则同一个检查点两次运行读数不同 (docs §10.7 的实测)。 */
    RL::Random::setLegacySeed(g_cfg.seed);
    PPOMCTSAgent ag(env, 64, 0.99f, 0.001f, 1.414f, 64, 0.1f, /*withGrad=*/true,
                    RL::PPO::Backbone::MlpExperts);
    /*
       口径: 默认套用界面的"贪婪/稠密"那一套 (从 ChessBoard 元数据取, 单一来源),
       这样本工具量的就是**界面上那一支**。`--no-dense` = 只用默认口径做对照。
    */
    if (g_cfg.dense) {
        bool on = false;
        float mc = 0.0f, cb = 0.0f, ts = 1.0f, pw = 1.0f, sa = 1.0f;
        ChessBoard::greedyKillValuesOf(ChessBoard::AGENT_PPOMCTS_MLP_KILL,
                                       &on, &mc, &cb, &ts, &pw, &sa);
        int decayEp = 0;
        float alphaTo = 1.0f, drawFrac = 0.0f;
        ChessBoard::antiHackValuesOf(ChessBoard::AGENT_PPOMCTS_MLP_KILL,
                                     &decayEp, &alphaTo, &drawFrac);
        ag.greedyKill = on;
        ag.greedyMaterialCoef = mc;
        ag.greedyCaptureBonus = cb;
        ag.greedyTerminalScale = ts;
        ag.greedyPosWeight = pw;
        ag.greedyShapingAlpha = sa;
        ag.shapingAlpha = sa;
        ag.shapingDecayEpisodes = decayEp;
        ag.shapingAlphaTo = alphaTo;
        ag.drawRewardFraction = drawFrac;
        std::printf("口径: 贪婪/稠密 (材质 %.2f 每子 %.2f 终局 %.2f 位置 %.2f α %.2f | "
                    "衰减 %d 局 | 和棋 %.3f)\n",
                    (double)mc, (double)cb, (double)ts, (double)pw, (double)sa,
                    decayEp, (double)drawFrac);
    } else {
        std::printf("口径: 默认 (未套用贪婪/稠密)\n");
    }
    /* [2026-12-19 §T35] 叶子估值口径：--hand-blend (默认 0 = 类默认 = 纯 critic) */
    ag.leafHandBlend = g_cfg.handBlend;
    std::printf("叶子估值: leafHandBlend=%.2f (%s)\n", (double)ag.leafHandBlend,
                (ag.leafHandBlend >= 1.0f) ? "纯手工评估 evaluatePositional()"
                : (ag.leafHandBlend <= 0.0f ? "纯 critic (类默认)" : "手工/critic 混合"));
    /*
       [2026-12-18 §T2/§T3] 训练口径的环境变量旋钮（AWR β / 和棋稠密化 / fan backward）。
       本工具也是**直接** `PPOMCTSAgent ag(...)` 构造（不走界面工厂），所以必须自己调；
       环境变量全空 ⇒ 一个字节都不改（与改动前逐位相同）。
    */
    applyTjongTrainingEnv(&ag);

    if (!g_cfg.load.empty()) {
        if (!ag.loadModel(g_cfg.load)) {
            std::printf("[错误] 载入 %s 失败 (与 MlpExperts 结构不符?)\n", g_cfg.load.c_str());
            return 1;
        }
        std::printf("已载入权重\n");
    } else {
        std::printf("⚠ 未载入权重 = 随机初始化, 这一场只有接线意义\n");
    }

    /* 评测口径: 关根噪声、温度 0 (与 bench_agent_arena 同一纪律) */
    ag.rootNoise = false;
    ag.evalRootNoise = false;
    ag.replayBatchSize = 0;

    /* ---- ① 基线 ---- */
    const EvalResult before = evalVsMcts(ag, g_cfg.mctsSims, g_cfg.pairs, g_cfg.moves,
                                         g_cfg.seed, g_cfg.verbose);
    printResult("① 训练前", before, g_cfg.mctsSims);

    if (g_cfg.train <= 0) {
        std::printf("\n(未给 --train: 只做基线评测。要对它训练后重测请加 --train=K)\n");
        return (before.broken > 0) ? 1 : 0;
    }

    /* ---- ② 对着**这个固定 MCTS** 训练 ---- */
    /*
       `enableMixedOpponentTraining(1.0, N, 0)` ⇒ 池子里**只有** MCTS(N), 没有任何 AB,
       也没有"过去的自己"。这是本工具的核心: 去掉自对弈的 co-adaptation 通道
       (上一轮实测它能让同口径零分布摆到 ±19pp, 见文档 §9.6)。
    */
    ag.enableMixedOpponentTraining(1.0f, g_cfg.mctsSims, /*abMaxDepth=*/0);
    ag.openingPlies = 6;
    ag.openingSeed = (unsigned long long)g_cfg.seed;
    ag.replayBatchSize = 32;
    std::printf("\n[训练] 池子: %s | 每局对手预算 %d | %d 局 x %d 手上限 (PPO 侧 %d 模拟/步)\n",
                "MCTS only", g_cfg.mctsSims, g_cfg.train, g_cfg.trainMoves, g_cfg.ppoSims);
    auto tT = std::chrono::steady_clock::now();
    RL::Random::setSeed(g_cfg.seed);
    RL::Random::setLegacySeed(g_cfg.seed);
    ag.trainSelfPlay(g_cfg.train, g_cfg.ppoSims, g_cfg.trainMoves, false, 1.0f, 0.1f);
    const double secT = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - tT).count();
    std::printf("[训练] 完成: %.1f s, 更新 %d 次, critic MSE=%.6f\n",
                secT, ag.learnSteps, (double)ag.getLastTrainLoss());
    /*
       [2026-12-19 §T24] AWR 批读数 (判据见 train_ppo 的同名打印 / docs §10.9):
       critic MSE=nan 不是数值爆炸 —— `lastLoss` 初值就是 NaN, 而 critic 冻结时没人写它
       (CHESS_PPO_AWR_CRITIC=0 的对照臂就该是 nan)。真正要读的是 w 的区间与 |G−V|。
    */
    if (ag.ppo.awrLastCount > 0) {
        std::printf("  AWR 权重: 最近一批 N=%lld | w 区间 [%.4f, %.4f] 均值 %.4f | "
                    "|G−V| 均值 %.4f (G 均值 %.4f, V 均值 %.4f)\n",
                    ag.ppo.awrLastCount, ag.ppo.awrLastWMin, ag.ppo.awrLastWMax,
                    ag.ppo.awrLastWMean, ag.ppo.awrLastAdvAbsMean,
                    ag.ppo.awrLastGMean, ag.ppo.awrLastVMean);
    }

    /* ---- ③ 同一批局重测 ---- */
    ag.disableMixedOpponentTraining();
    ag.replayBatchSize = 0;
    const EvalResult after = evalVsMcts(ag, g_cfg.mctsSims, g_cfg.pairs, g_cfg.moves,
                                        g_cfg.seed, g_cfg.verbose);
    printResult("② 训练后", after, g_cfg.mctsSims);

    /* ---- ③b 分离混淆: 重新载回**原权重**再测一次 ---- */
    /*
       为什么要这一步 (本工程记过很多次的坑): 训练不只改**参数**, 还会改**非参数状态**
       —— 置换表 (跨 ply 复用)、loss-free 均衡偏置、先验缓存。这些东西**不进权重文件**,
       所以"训练后变弱"可能是:
         (a) 参数真的被训坏了 (真结论), 或
         (b) 只是非参数状态脏了, 而评测继承了它 (假结论)。
       把原权重重新灌回去 (loadModel 覆盖全部参数) 但**不复位**非参数状态:
         * 若成绩**回到**训练前 ⇒ 参数是被训坏的 ⇒ 训练真的有害;
         * 若成绩**停在**训练后 ⇒ 是状态污染 ⇒ 之前的"变弱"是评测口径的坑。
       这一步不花钱买结论, 只是让上面那个 Δ 能被解释。见 chessboard.cpp 的
       `resetAgentNonParamState` 那一段的同一套论证。
    */
    EvalResult reloaded;
    bool reloadOk = false;
    if (!g_cfg.load.empty()) {
        reloadOk = ag.loadModel(g_cfg.load);
        if (reloadOk) {
            ag.replayBatchSize = 0;
            reloaded = evalVsMcts(ag, g_cfg.mctsSims, g_cfg.pairs, g_cfg.moves,
                                  g_cfg.seed, g_cfg.verbose);
            printResult("③ 训练后**重新载回原权重**", reloaded, g_cfg.mctsSims);
        } else {
            std::printf("\n⚠ 重新载回原权重失败, 无法分离 (a)/(b)\n");
        }
    }

    /* ---- ④ 前后对比 ---- */
    const double decB = (double)(before.wins + before.losses);
    const double decA = (double)(after.wins + after.losses);
    const double sB = (decB > 0.0) ? (double)before.wins / decB : 0.5;
    const double sA = (decA > 0.0) ? (double)after.wins / decA : 0.5;
    std::printf("\n=== 优化效果 (对同一个 MCTS-%d, 同一批开局) ===\n", g_cfg.mctsSims);
    std::printf("  训练前 %.1f%% -> 训练后 %.1f%%  (Δ = %+.1f pp)\n",
                100.0 * sB, 100.0 * sA, 100.0 * (sA - sB));
    std::printf("  和棋: %d -> %d | 子力差/局: %+.3f -> %+.3f\n",
                before.draws, after.draws,
                before.materialSum / std::max(1, before.games),
                after.materialSum / std::max(1, after.games));
    if (reloadOk) {
        const double decR = (double)(reloaded.wins + reloaded.losses);
        const double sR = (decR > 0.0) ? (double)reloaded.wins / decR : 0.5;
        const double backGain = sR - sA;   /* 重新载回后恢复了多少 */
        std::printf("  训练后重新载回原权重: %.1f%%  (相对训练后 %+.1f pp)\n",
                    100.0 * sR, 100.0 * backGain);
        if (std::fabs(sR - sB) < std::fabs(sA - sB) * 0.5
            && std::fabs(sR - sA) < 0.15) {
            std::printf("  ⇒ 成绩**没有**回到训练前 ⇒ 这次变弱**很可能来自非参数状态**"
                        " (置换表/偏置/先验缓存), 不是参数被训坏 → 评测前必须先复位, 见 "
                        "ChessBoard::resetAgentNonParamState\n");
        } else if (std::fabs(sR - sB) <= 0.15) {
            std::printf("  ⇒ 成绩**回到**训练前 ⇒ 参数确实被这轮训练改变了\n");
        } else {
            std::printf("  ⇒ 两边都不像 ⇒ n 太小或有其它混淆, 不要下结论\n");
        }
        /*
           [2026-12-19] **随机流自检**: ①②③ 现在都从同一颗种子重播 (见 evalVsMcts 开头),
           所以"重新载回原权重"必须与"训练前"**逐位相同**。不同 ⇒ 要么随机流没钉住
           (锚点/开局/施工不一致), 要么训练污染了**非参数状态**(置换表/偏置/先验缓存)。
           这一条是**闸门**: 它不过, 上面的 Δ 一个都不能读。
        */
        const bool sameRec = (before.wins == reloaded.wins) && (before.losses == reloaded.losses)
                          && (before.draws == reloaded.draws)
                          && (std::fabs(before.materialSum - reloaded.materialSum) < 1e-9);
        std::printf("  [自检] ③ 与 ① 逐位相同: %s  (%d/%d/%d 材料 %+.2f  vs  %d/%d/%d 材料 %+.2f)\n",
                    sameRec ? "是 ⇒ 随机流钉住了, 上面的 Δ 可读" : "**否 ⇒ 这条读数不能用**",
                    reloaded.wins, reloaded.losses, reloaded.draws, reloaded.materialSum,
                    before.wins, before.losses, before.draws, before.materialSum);
        if (!sameRec) {
            std::printf("  ⇒ 两者不同意味: (a) 随机流仍未钉住 (锚点 MCTS 走 std::rand, 随机开局"
                        " 走 RL::Random), 或 (b) 训练把**非参数状态**弄脏了; 先查 (a) 再查 (b)\n");
        }
    }
    std::printf("  ⚠ 这是**绝对读数** (对固定锚点), 不受配对实验的 seed 零带影响;"
                " 但 n=%d 局的分胜负局仍远小于 n>=100 的判据口径 ⇒ 只当方向\n",
                (int)std::min(decB, decA));
    if (before.broken > 0 || after.broken > 0) {
        std::printf("  ⚠ 出现非法走法 (%d/%d) —— 整场作废\n", before.broken, after.broken);
        return 1;
    }
    return 0;
}
