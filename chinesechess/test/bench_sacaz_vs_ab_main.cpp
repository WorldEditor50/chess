/*
 * bench_sacaz_vs_ab_main.cpp - 带 **TB 专家** 的 SAC agent 对 ABAgent 的静默对弈验证
 * ============================================================================
 *
 * 这是 GUI 里 "SAC+AZ-MoE" 那个 agent (`ChessBoard::AGENT_SACAZ_MOE`, 骨干 =
 * `SACAZAgent::Backbone::SparseMoeTb`, 16 次模拟/步, AB 深度 4) 的无界面对应物:
 * 不创建窗口、不弹对话框、不写权重文件 (除非显式 --save=)。
 *
 * 它回答两个不同的问题, 别混在一起:
 *
 *   1. **机制对不对 (这是它可以断言的部分)**
 *      * 每一手都必须**合法** (`Chess::isLegalMove` 逐手校验, 不是"看起来能跑");
 *      * 任何一方都不许返回无效走法 (返回了就是缺陷, 显式记成 ABORTED 并让退出码
 *        非 0 —— 不许悄悄当和棋);
 *      * 每局必须在手数上限内结束 (将被杀/困毙/重复/限着), 不许卡住;
 *      * 对局之后策略与 Q 必须全部是有限值 (TB 专家的 LN/注意力一旦写错, 这里会出
 *        NaN, 而且往往先表现为"走法变得毫无道理");
 *      * 稀疏 MoE 的门控真的被前向过, 并报告**专家使用分布** (top-1 路由最容易坍缩)。
 *
 *   2. **棋力 (它**不能**断言, 只能量)**
 *      默认不载入任何权重, 所以 SAC+AZ 是**随机初始化**的网络。这时比分既不代表
 *      这个骨干的上限也不代表下限, 只代表"从随机权重出发、和固定深度的 alpha-beta
 *      下几盘会怎样"。要谈棋力必须先有训练量, 而那件事 (自对弈几千局量级 +
 *      预训=0 的对照) 到现在还没做 —— 见 chinesechess/docs/issues_review.md 五、P2 第 9 条。
 *      想验"训练之后的它": --load=<prefix> 或 --warmup-games=K。
 *
 * 公平性 (缺一条比较就没有意义, 与 bench_ppo_vs_ab 同一套):
 *   1. **交换先后手**: 局数强制偶数 (中国象棋先手优势大, 固定谁执红等于在测"谁执红");
 *   2. **随机开局**: 每局先随机走 openingPlies 步合法棋, 否则同权重 + temp=0 会把每局
 *      下成同一盘棋, 比分只有 0/1 两个取值;
 *   3. **等时间 (可选 --budget=MS)**: 先标定 SAC+AZ 的 ms/模拟, 再按预算反推每步模拟
 *      次数。TB 专家的单价是 MLP 骨干的两个数量级, "固定 16 次模拟 vs AB 深度 4"
 *      只在后者恰好是同一时间预算时才公平 —— 报告里会把双方实测 ms/步打出来。
 *
 * 退出码 (静默验证靠它):
 *   0 = 机制全部成立;  1 = 有非法走法 / 无效走法 / 未结束的对局 / NaN。
 *   **比分不影响退出码** —— 随机权重输棋是预期内的, 那不是缺陷。
 *
 * 用法:
 *   bench_sacaz_vs_ab.exe [--games=6] [--plies=100] [--sims=16] [--depth=4]
 *                         [--opening=4] [--budget=0] [--min-sims=2] [--max-sims=64]
 *                         [--backbone=tb|dense-tb|moe-mlp|mlp]
 *                         [--trunk=shared|separate] [--tb-heads=honor|legacy]
 *                         [--warmup-games=0] [--warmup-sims=16]
 *                         [--load=PREFIX] [--save=PREFIX] [--seed=N]
 *                         [--verbose] [--quiet]
 *
 * ---- [2026-09 dev-sacmoetb] 两个新开关: `--trunk` 与 `--tb-heads` ----
 * 它们是本轮两个结构改动的 A/B 旋钮, 默认值与 GUI 一致 (shared / honor):
 *   --trunk=separate : 五张网各背一套骨干 (改动前的口径)
 *   --trunk=shared   : 一份骨干 + 三个头 (默认; 也是 GUI 的 AGENT_SACAZ_MOE 口径)
 *   --tb-heads=legacy: TB 专家按"最大整除因子"切头 (d_model=1263 -> 3 个头, 改动前)
 *   --tb-heads=honor : 按请求头数切 (15 个头, 默认)
 * 两两组合都能跑, 因为它们**正交**: 一个改"骨干存几份", 一个改"专家内部怎么切头"。
 * 复现本轮的读数:
 *   bench_sacaz_vs_ab --trunk=separate --tb-heads=legacy --budget=175   (改动前)
 *   bench_sacaz_vs_ab --trunk=shared   --tb-heads=honor  --budget=175   (改动后)
 */
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "chess.h"
#include "abagent.h"
#include "sacaz_variants.h"
#include "rl/util.hpp"

/*
   刻意**不**写 `using namespace RL;` —— `RL::Step`(一条经验) 与 `::Step`(象棋的一步)
   同名, 把 RL 整个拉进全局作用域会让每个 `Step` 变成歧义符号。
*/

namespace {

/* ============================================================
 *  配置 (默认值 = GUI 里 SAC+AZ-MoE 那一档)
 * ============================================================ */
struct Cfg {
    int games = 6;              /* 对局数 (强制偶数, 便于交换先后手) */
    int maxPlies = 100;         /* 每局手数上限 (到上限判和) */
    int sims = 16;              /* SAC+AZ 每步模拟次数 (GUI 的 SACAZ_MOE_SIMS) */
    int depth = 4;              /* ABAgent 搜索深度 (GUI 的 AB_DEPTH) */
    int openingPlies = 4;       /* 随机开局步数 */
    double msBudget = 0.0;      /* >0: 按"等时间"反推 SAC+AZ 的模拟次数 */
    int minSims = 2;
    int maxSims = 64;
    int warmupGames = 0;        /* 赛前自对弈训练局数 (0 = 不热身) */
    int warmupSims = 16;
    std::string backbone = "tb";
    std::string trunk = "shared";     /* shared | separate (见文件头) */
    std::string tbHeads = "honor";    /* honor | legacy   (见文件头) */
    std::string loadPrefix;
    std::string savePrefix;
    /*
       [2026-10 门控实验] 无辅助损失的偏置均衡 (报告"建议 1")。
       加在这里的理由同上: 这是唯一同时支持四个骨干变体的工具, 所以"MoE-MLP 那一支
       要不要开偏置均衡"的 A/B 必须走它 (TB 的对应实验由 bench_sacmoetb_train 做,
       那边已加同名同义的开关)。默认关 = 改动前的行为。
    */
    bool  lossFreeBias = false;
    float lossFreeBiasRate = 0.001f;
    /*
       [2026-09 动态奖励分配] 四个奖励旋钮 (默认 = 出厂口径)。为什么加在这里:
       这是唯一同时支持**四个骨干变体** + 赛前自对弈 (`--warmup-games`) + 存盘的工具,
       所以"奖励 A/B"要覆盖 MoE-MLP 那一支就得走它 (TB 的对应实验由
       bench_sacmoetb_train 做)。旋钮语义与那个工具**逐字相同**。
    */
    /*
       [2026-09 强度对照] 评测/对弈期间是否继续"从自己的搜索学一次"。
       默认 1 = 与界面同一口径 (界面对话里的 SAC 会在对局中继续学)。
       做**棋力对照**时应当传 0: 那种实验要量的是"训练完之后这一版权重有多强",
       对局中再学就把"对手也在改权重"混进来了 —— bench_sacmoetb_train 就是关着的。
    */
    bool learnFromSearch = true;
    int rewardShape = 0;
    int mateScoreMode = 0;
    float matRewardBoost = 0.5f;
    float mateRewardBoost = 0.5f;
    unsigned seed = 20240901;
    bool verbose = false;       /* 打印每一手 */
    bool quiet = false;         /* 只打最终一行结论 (静默验证) */
};

Cfg g_cfg;

static double nowMs()
{
    using clock = std::chrono::steady_clock;
    return (double)std::chrono::duration_cast<std::chrono::nanoseconds>(
               clock::now().time_since_epoch()).count() / 1e6;
}

/*
   [2026-09 独立类拆分] 这里原来有一个 `parseBackbone` (命令行 -> `SACAZAgent::Backbone`)。
   现在命令行 -> 骨干的映射只有一处: `test/sacaz_variants.h` 的 `sacazx::parseVariant`,
   四个取值 (mlp / moe-mlp / tb / dense-tb) 的拼写与拆分前**逐字相同**。
*/

/* ============================================================
 *  一局的统计
 * ============================================================ */
struct GameStat {
    int winner;                /* Chess::RESULT_* (棋盘视角: 红胜 / 黑胜 / 和) */
    int plies;
    bool sacWasRed;
    int simsUsed;
    int sacMoves, abMoves;
    double sacMs, abMs;        /* 每步平均耗时 */
    bool sacIllegal;           /* SAC 走了非法走法 (致命, 要退出码非 0) */
    bool abInvalid;            /* AB 返回了无效走法 */
    bool sacNoMove;            /* SAC 在有合法走法时返回了无效走法 */
    const char *endReason;
    double redMaterial, blackMaterial;

    GameStat()
        : winner(Chess::RESULT_ONGOING), plies(0), sacWasRed(false), simsUsed(0),
          sacMoves(0), abMoves(0), sacMs(0.0), abMs(0.0), sacIllegal(false),
          abInvalid(false), sacNoMove(false), endReason(""),
          redMaterial(0.0), blackMaterial(0.0) {}
};

/* 棋盘视角 -> SAC 视角: +1 SAC 胜, -1 SAC 负, 0 和 */
static int sacScore(const GameStat &g)
{
    if (g.winner == Chess::RESULT_DRAW) return 0;
    const bool redWon = (g.winner == Chess::RESULT_RED_WIN);
    return (redWon == g.sacWasRed) ? 1 : -1;
}

static void materialOf(Chess &c, double &red, double &black)
{
    red = 0.0;
    black = 0.0;
    for (int i = 0; i < 32; i++) {
        Stone *s = c.stones[i];
        if (s == nullptr || !s->alive) { continue; }
        if (s->color == Stone::COLOR_RED) { red += s->value; } else { black += s->value; }
    }
}

/* 随机开局: 双方都不参与, 只为把每局的起始局面岔开 */
static void randomOpening(Chess &c, int &turn, int plies)
{
    for (int i = 0; i < plies; i++) {
        if (c.getResult(turn) != Chess::RESULT_ONGOING) { return; }
        std::vector<Step*> legal;
        c.sample(turn, legal);
        if (legal.empty()) {
            Steps::instance().put(legal);
            return;
        }
        std::uniform_int_distribution<int> pick(0, (int)legal.size() - 1);
        const Step chosen = *legal[(std::size_t)pick(RL::Random::engine)];
        Steps::instance().put(legal);

        double dummy = 0.0;
        c.moveForward(&chosen, dummy);
        turn = (turn == Stone::COLOR_RED) ? Stone::COLOR_BLACK : Stone::COLOR_RED;
    }
}

/* ============================================================
 *  打一局 (逐手校验合法性 —— 这是这个基准唯一的"断言")
 * ============================================================ */
template <class A>
static GameStat playGame(Chess &c, A &sac, ABAgent &ab,
                         bool sacIsRed, int simsForSac)
{
    GameStat g;
    g.sacWasRed = sacIsRed;
    g.simsUsed = simsForSac;

    c.reset();
    int turn = Stone::COLOR_RED;
    randomOpening(c, turn, g_cfg.openingPlies);

    double sacMs = 0.0, abMs = 0.0;

    while (g.plies < g_cfg.maxPlies) {
        const int res = c.getResult(turn);
        if (res != Chess::RESULT_ONGOING) {
            g.winner = res;
            g.endReason = (res == Chess::RESULT_DRAW) ? "repetition/60-move rule" : "mate";
            break;
        }

        const bool sacTurn = (turn == Stone::COLOR_RED) == sacIsRed;
        const double t0 = nowMs();
        const Step s = sacTurn ? sac.selectMove(turn, simsForSac, 0.0f)
                               : ab.getBestMove(turn);
        const double ms = nowMs() - t0;
        if (sacTurn) { sacMs += ms; g.sacMoves++; } else { abMs += ms; g.abMoves++; }

        /*
           **合法性校验 (逐手)**。放在 moveForward **之前**: 一旦 Board 吃了非法走法,
           后面所有断言都失去意义 (棋盘已经被污染)。
        */
        std::vector<Step*> legal;
        c.sample(turn, legal);
        const bool anyLegal = !legal.empty();
        bool legalMove = false;
        if (anyLegal && s.valid) {
            legalMove = c.isLegalMove(turn, &s);
        }
        Steps::instance().put(legal);

        if (!s.valid || !legalMove) {
            /*
               两种情况要分开记:
                 * 有合法走法却返回无效/非法走法 -> 这是**缺陷** (sacNoMove / sacIllegal);
                 * 对方也一样 (abInvalid)。
               注意: "没有合法走法"时 getResult 已经在上面把对局判结束了, 走不到这里。
            */
            if (sacTurn) {
                if (!s.valid) { g.sacNoMove = true; } else { g.sacIllegal = true; }
            } else {
                g.abInvalid = true;
            }
            g.endReason = sacTurn
                              ? (s.valid ? "SAC+AZ played an ILLEGAL move"
                                         : "SAC+AZ returned an invalid move")
                              : "AB returned an invalid move";
            break;
        }

        if (g_cfg.verbose) {
            std::printf("      ply %3d %-4s (%d,%d)->(%d,%d)  %7.1f ms%s\n",
                        g.plies + 1, (turn == Stone::COLOR_RED) ? "RED" : "BLACK",
                        s.pos.x, s.pos.y, s.nextPos.x, s.nextPos.y, ms,
                        sacTurn ? "  [SAC+AZ]" : "  [AB]");
        }

        double dummy = 0.0;
        c.moveForward(&s, dummy);
        turn = (turn == Stone::COLOR_RED) ? Stone::COLOR_BLACK : Stone::COLOR_RED;
        g.plies++;
    }

    if (g.winner == Chess::RESULT_ONGOING && !g.sacNoMove &&
        !g.sacIllegal && !g.abInvalid) {
        g.winner = Chess::RESULT_DRAW;
        g.endReason = "ply limit";
    }

    materialOf(c, g.redMaterial, g.blackMaterial);
    g.sacMs = (g.sacMoves > 0) ? sacMs / (double)g.sacMoves : 0.0;
    g.abMs  = (g.abMoves  > 0) ? abMs  / (double)g.abMoves  : 0.0;
    return g;
}

/* SAC+AZ 的 ms/模拟 (等时间模式的标定) */
template <class A>
static double calibrateMsPerSim(Chess &c, A &sac)
{
    const int probeSims = 4;
    double total = 0.0;
    int samples = 0;

    c.reset();
    for (int i = 0; i < 3; i++) {
        const double t0 = nowMs();
        const Step s = sac.selectMove(Stone::COLOR_RED, probeSims, 0.0f);
        const double ms = nowMs() - t0;
        if (!s.valid) { break; }
        double dummy = 0.0;
        c.moveForward(&s, dummy);
        total += ms;
        samples++;
    }
    c.reset();

    if (samples == 0) { return 0.0; }
    return total / (double)samples / (double)probeSims;
}

/*
 * 数值健康: 在**固定局面 (初始局面)** 上跑一次策略与 Q, 全部必须是有限值,
 * 而且掩码口径必须成立 (合法集上 Σπ ≡ 1)。
 *
 * 两处刻意的讲究:
 *   * **先 c.reset()**: 这个函数原本直接拿"上一局结束时的棋盘"来查 —— 而那是终局
 *     (被将杀/困毙), `getLegalActions` 给出的掩码里一个合法动作都没有, 于是
 *     `maskedSoftmax` 走的是它那条"无合法动作 -> 保持全 0"的分支, Σπ = 0,
 *     报出来就是"Σπ 偏差 = 1.00" —— 一个看着像缺陷、其实是量错位置的数字
 *     (实测踩到过)。初始局面永远有 44 个合法走法, 是稳定的参照点。
 *   * 棋盘被 reset 不影响 agent (它们只在调用期间持有 Chess&, 不缓存局面)。
 */
template <class A>
static bool numericHealth(Chess &c, A &sac, double &qmax, double &piDev)
{
    c.reset();
    RL::Tensor state(A::STATE_DIM, 1);
    std::vector<Step*> legal;
    std::vector<int> idx;
    RL::Tensor mask(A::ACTION_DIM, 1);
    sac.getLegalActions(Stone::COLOR_RED, legal, idx, mask);
    Steps::instance().put(legal);
    sac.encodeStateFor(Stone::COLOR_RED, state);

    if (idx.empty()) {
        /* 防御: 真出现这种局面就把这次检查标成"跳过" (偏差记 0), 而不是报假缺陷 */
        qmax = 0.0;
        piDev = 0.0;
        return true;
    }

    RL::Tensor pi(A::ACTION_DIM, 1);
    RL::Tensor q1(A::ACTION_DIM, 1);
    RL::Tensor q2(A::ACTION_DIM, 1);
    sac.policy(state, mask, pi);
    sac.qValues(state, q1, q2);

    bool finite = true;
    qmax = 0.0;
    double piSum = 0.0;
    for (int a = 0; a < A::ACTION_DIM; a++) {
        if (!std::isfinite(pi[a]) || !std::isfinite(q1[a]) || !std::isfinite(q2[a])) {
            finite = false;
        }
        qmax = std::fmax(qmax, std::fmax(std::fabs((double)q1[a]),
                                         std::fabs((double)q2[a])));
        if (mask[a] > 0.5f) { piSum += (double)pi[a]; }
    }
    piDev = std::fabs(piSum - 1.0);
    return finite;
}

static void parseArgs(int argc, char **argv)
{
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        auto val = [&](const char *key) -> const char* {
            const std::size_t n = std::strlen(key);
            if (std::strncmp(a, key, n) == 0 && a[n] == '=') { return a + n + 1; }
            return nullptr;
        };
        if (const char *v = val("--games"))        { g_cfg.games = std::atoi(v); }
        else if (const char *v = val("--plies"))   { g_cfg.maxPlies = std::atoi(v); }
        else if (const char *v = val("--sims"))    { g_cfg.sims = std::atoi(v); }
        else if (const char *v = val("--depth"))   { g_cfg.depth = std::atoi(v); }
        else if (const char *v = val("--opening")) { g_cfg.openingPlies = std::atoi(v); }
        else if (const char *v = val("--budget"))  { g_cfg.msBudget = std::atof(v); }
        else if (const char *v = val("--min-sims")){ g_cfg.minSims = std::atoi(v); }
        else if (const char *v = val("--max-sims")){ g_cfg.maxSims = std::atoi(v); }
        else if (const char *v = val("--warmup-games")) { g_cfg.warmupGames = std::atoi(v); }
        else if (const char *v = val("--warmup-sims"))  { g_cfg.warmupSims = std::atoi(v); }
        else if (const char *v = val("--lossfree-bias")) { g_cfg.lossFreeBias = (std::atoi(v) != 0); }
        else if (const char *v = val("--lossfree-bias-rate")) { g_cfg.lossFreeBiasRate = (float)std::atof(v); }
        else if (const char *v = val("--backbone")){ g_cfg.backbone = v; }
        else if (const char *v = val("--trunk"))   { g_cfg.trunk = v; }
        else if (const char *v = val("--learn-from-search")){ g_cfg.learnFromSearch = (std::atoi(v) != 0); }
        else if (const char *v = val("--reward-shape")){ g_cfg.rewardShape = std::atoi(v); }
        else if (const char *v = val("--pos-score-mode")){ g_cfg.mateScoreMode = std::atoi(v); }
        else if (const char *v = val("--pos-mat-boost")){ g_cfg.matRewardBoost = (float)std::atof(v); }
        else if (const char *v = val("--pos-mate-boost")){ g_cfg.mateRewardBoost = (float)std::atof(v); }
        else if (const char *v = val("--tb-heads")){ g_cfg.tbHeads = v; }
        else if (const char *v = val("--load"))    { g_cfg.loadPrefix = v; }
        else if (const char *v = val("--save"))    { g_cfg.savePrefix = v; }
        else if (const char *v = val("--seed"))    { g_cfg.seed = (unsigned)std::atoi(v); }
        else if (std::strcmp(a, "--verbose") == 0) { g_cfg.verbose = true; }
        else if (std::strcmp(a, "--quiet") == 0)   { g_cfg.quiet = true; }
    }

    if (g_cfg.games < 2)    { g_cfg.games = 2; }
    if (g_cfg.games % 2 != 0) { g_cfg.games++; }
    if (g_cfg.maxPlies < 2) { g_cfg.maxPlies = 2; }
    if (g_cfg.sims < 1)     { g_cfg.sims = 1; }
    if (g_cfg.depth < 1)    { g_cfg.depth = 1; }
    if (g_cfg.minSims < 1)  { g_cfg.minSims = 1; }
    if (g_cfg.maxSims < g_cfg.minSims) { g_cfg.maxSims = g_cfg.minSims; }

    /*
       两个结构开关的取值校验。**不许静默退回默认**: 打错一个字母
       (--trunk=shaerd) 会让这一跑量的是另一个口径, 而报告里只差一个词 ——
       这正是本文件反复强调的那类"看起来正常的错"。
    */
    if (g_cfg.trunk != "shared" && g_cfg.trunk != "separate") {
        std::printf("[错误] --trunk 只接受 shared / separate, 收到 '%s'\n",
                    g_cfg.trunk.c_str());
        std::exit(2);
    }
    if (g_cfg.tbHeads != "honor" && g_cfg.tbHeads != "legacy") {
        std::printf("[错误] --tb-heads 只接受 honor / legacy, 收到 '%s'\n",
                    g_cfg.tbHeads.c_str());
        std::exit(2);
    }
}

} // namespace

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    parseArgs(argc, argv);
    RL::Random::setSeed(g_cfg.seed);

    /*
       [2026-09 独立类拆分] `--backbone` 的四个取值现在对应**四个不同的类**
       (见 test/sacaz_variants.h)。这里按变体构造, 再把"对局 + 逐手校验"整段交给
       模板 `runSacVsAb<A>` —— 于是"四个骨干跑的是不是同一段代码"是编译期事实。
       `--trunk` / `--tb-heads` 两个开关照旧透给构造函数。
    */
    sacazx::Variant variant;
    if (!sacazx::parseVariant(g_cfg.backbone, variant)) {
        std::printf("[错误] 未知骨干: %s (可选: mlp / moe-mlp / tb / dense-tb)\n",
                    g_cfg.backbone.c_str());
        return 1;
    }

    /* 所有 agent 共用同一个 Chess 对象 (与 GUI 一致); 逐手串行, 没有并发 */
    Chess c;
    c.reset();

    sacazx::Opts o;
    o.shared = (g_cfg.trunk == "shared");
    o.tbHonorHeads = (g_cfg.tbHeads == "honor");
    return sacazx::withSacazAgent(c, variant, o, [&](auto &sac) {
        /*
           [2026-09 动态奖励分配] 奖励旋钮在**训练之前**写进实例 (warmup 就在 runSacVsAb 里)。
           走 visit: lambda 里是真实类型, 与拆分前 `sac.rewardShape = ...` 同一件事。
        */
        sac.learnFromSearch = g_cfg.learnFromSearch;
        /*
           [2026-10] 无辅助损失的偏置均衡。必须在 warmup (trainSelfPlay) **之前**写入。
           走 trait: 纯 MLP / legacy 支没有稀疏 MoE 层, 那里是空操作 (不编译不过)。
        */
        sacazx::MoeBias<std::decay_t<decltype(sac)> >::set(sac, g_cfg.lossFreeBias,
                                                          g_cfg.lossFreeBiasRate);
        sac.rewardShape = g_cfg.rewardShape;
        sac.mateScoreMode = g_cfg.mateScoreMode;
        sac.matRewardBoost = g_cfg.matRewardBoost;
        sac.mateRewardBoost = g_cfg.mateRewardBoost;
        return runSacVsAb(sac, c, variant);
    }, 1);
}

/*
 * [2026-09 独立类拆分] 主体从 main 抽成模板: 对四个类**写法完全同形** ——
 * 公共 API + `A::STATE_DIM/ACTION_DIM` + 两个 trait
 * (`sacazx::MoeInfo` / `sacazx::TbHeadInfo`, 把"只有某些骨干才有的读数"抹平)。
 * 只属于某些骨干的读数 (专家数 / 注意力头) 在别的骨干上返回 0 / -1, 与拆分前一致。
 */
template <class A>
int runSacVsAb(A &sac, Chess &c, sacazx::Variant variant)
{
    const double tBuild0 = nowMs();
    /*
       参数与 GUI 的 SAC+AZ-MoE 完全一致 (SACAZ_HIDDEN/SACAZ_MOE_AUX + lr 0.001,
       c_puct 1.5, 模拟次数见 --sims 或 --budget)。
       内存: 独立口径下五个 TB 网约 1.6 GB; 共享口径下 2.50x 的参数降幅
       (test_sacaz [17B]: 143,903,940 -> 57,586,536)。
    */
    ABAgent ab(c, g_cfg.depth);
    const double tBuild1 = nowMs();

    if (!g_cfg.quiet) {
        std::printf("=== SAC+AZ(骨干=%s) vs Alpha-Beta 静默对弈验证 ===\n",
                    sac.backboneName());
        std::printf("结构    : %s | TB 头口径 %s (请求 %d / 实际 %d / 分配 %d, d_k=%d,"
                    " 注意力元素 %lld)\n",
                    A::trunkModeName(sac.trunkMode),
                    g_cfg.tbHeads == "honor" ? "honor (按请求头数)" : "legacy (最大整除因子)",
                    sacazx::TbHeadInfo<A>::requested(sac), sacazx::TbHeadInfo<A>::used(sac),
                    sacazx::TbHeadInfo<A>::allocated(sac), sacazx::TbHeadInfo<A>::dim(sac),
                    sacazx::TbHeadInfo<A>::elements(sac));
        std::printf("SAC+AZ  : state=%d action=%d  专家=%d topK=%d  唯一参数量=%lld\n",
                    A::STATE_DIM, A::ACTION_DIM,
                    sacazx::MoeInfo<A>::expertCount(sac), sacazx::MoeInfo<A>::topK(sac),
                    sac.uniqueParamCount());
        std::printf("AB      : 深度 %d\n", g_cfg.depth);
        std::printf("规则    : %d 局 (交换先后手), 每局最多 %d 手, 随机开局 %d 步, seed=%u\n",
                    g_cfg.games, g_cfg.maxPlies, g_cfg.openingPlies, g_cfg.seed);
        std::printf("构建耗时: %.1f s\n", (tBuild1 - tBuild0) / 1000.0);
    }

    bool loaded = true;
    if (!g_cfg.loadPrefix.empty()) {
        loaded = sac.loadModel(g_cfg.loadPrefix);
        if (!g_cfg.quiet) {
            std::printf("权重    : %s -> %s\n", g_cfg.loadPrefix.c_str(),
                        loaded ? "载入成功" : "**载入失败**");
        }
        if (!loaded) {
            /* 显式要验一个已训练模型, 却载不进来 —— 这是失败, 不能装作没看见 */
            std::printf("VERDICT: FAIL (权重载入失败: %s)\n", g_cfg.loadPrefix.c_str());
            return 1;
        }
    } else if (!g_cfg.quiet) {
        std::printf("权重    : 未载入 —— SAC+AZ 是**随机初始化**的网络, "
                    "下面的比分不是棋力\n");
    }

    if (g_cfg.warmupGames > 0) {
        const double t0 = nowMs();
        sac.trainSelfPlay(g_cfg.warmupGames, g_cfg.warmupSims, g_cfg.maxPlies,
                          false /* verbose */, 1.0f, 0.25f);
        if (!g_cfg.quiet) {
            std::printf("热身    : 自对弈 %d 局 (%d 模拟/步), %.1f s; learnSteps=%d\n",
                        g_cfg.warmupGames, g_cfg.warmupSims, (nowMs() - t0) / 1000.0,
                        sac.getLearnSteps());
        }
        /*
           [2026-10] 专家负载必须**按前向来源拆开**读 (与 bench_sacmoetb_train 同一口径):
           生命周期累计混着 MCTS 推理前向, 而推理前向在数量上通常压倒训练前向 ——
           判断"偏置均衡在训练批上生效没有"只能看训练侧那一行。
        */
        if (!g_cfg.quiet) {
            std::vector<long long> tr, inf;
            sacazx::MoeInfo<A>::usageSplit(sac, tr, inf);
            auto loadLine = [&](const char *name, const std::vector<long long> &v) {
                if (v.empty()) {
                    return;
                }
                long long tot = 0;
                for (long long x : v) { tot += x; }
                if (tot <= 0) {
                    std::printf("负载(%s) : 无前向\n", name);
                    return;
                }
                double mx = 0.0, mn = 1.0;
                int eff = 0;
                std::printf("负载(%s) : {", name);
                for (std::size_t i = 0; i < v.size(); i++) {
                    const double sh = (double)v[i] / (double)tot;
                    mx = std::fmax(mx, sh);
                    mn = std::fmin(mn, sh);
                    if (sh > 0.05) { eff++; }
                    std::printf("%lld%s", v[i], (i + 1 < v.size()) ? "," : "}");
                }
                std::printf(" 总=%lld MaxVio=%.3f 最小份额=%.3f 有效专家=%d\n",
                            tot, mx * (double)v.size() - 1.0, mn, eff);
            };
            loadLine("训练侧", tr);
            loadLine("推理侧", inf);
        }
    }

    int simsForSac = g_cfg.sims;
    if (g_cfg.msBudget > 0.0) {
        const double msPerSim = calibrateMsPerSim(c, sac);
        if (msPerSim > 0.0) {
            simsForSac = (int)(g_cfg.msBudget / msPerSim);
            simsForSac = std::max(g_cfg.minSims, std::min(g_cfg.maxSims, simsForSac));
            if (!g_cfg.quiet) {
                std::printf("等时间  : 标定 %.3f ms/模拟 -> 每步预算 %.0f ms = %d 次模拟\n",
                            msPerSim, g_cfg.msBudget, simsForSac);
            }
        } else if (!g_cfg.quiet) {
            std::printf("等时间  : 标定失败, 退回固定 %d 次模拟\n", simsForSac);
        }
    }
    if (!g_cfg.quiet) { std::printf("\n"); }

    /* ---- 对局 + 逐手校验 ---- */
    int sacWins = 0, abWins = 0, draws = 0, broken = 0;
    int pliesTotal = 0;
    double sacMsPerMove = 0.0, abMsPerMove = 0.0;
    int sacMoveSamples = 0, abMoveSamples = 0;
    bool allFinite = true;
    double worstQmax = 0.0;
    double worstPiDev = 0.0;

    const double tStart = nowMs();
    for (int i = 0; i < g_cfg.games; i++) {
        const bool sacIsRed = (i % 2 == 0);
        const GameStat g = playGame(c, sac, ab, sacIsRed, simsForSac);

        const int score = sacScore(g);
        const bool bad = g.sacIllegal || g.sacNoMove || g.abInvalid;
        if (bad)            { broken++; }
        else if (score > 0) { sacWins++; }
        else if (score < 0) { abWins++; }
        else                { draws++; }

        pliesTotal += g.plies;
        if (g.sacMoves > 0) { sacMsPerMove += g.sacMs * g.sacMoves; sacMoveSamples += g.sacMoves; }
        if (g.abMoves > 0)  { abMsPerMove  += g.abMs  * g.abMoves;  abMoveSamples  += g.abMoves; }

        /* 每局结束后查一次数值健康 + 掩码口径 (在初始局面上, 见 numericHealth) */
        double qmax = 0.0, piDev = 0.0;
        const bool finite = numericHealth(c, sac, qmax, piDev);
        allFinite = allFinite && finite;
        worstQmax = std::fmax(worstQmax, qmax);
        worstPiDev = std::fmax(worstPiDev, piDev);

        if (!g_cfg.quiet) {
            const char *verdict = bad ? "BROKEN"
                                : (score > 0) ? "SAC wins"
                                : (score < 0) ? "AB wins" : "draw";
            std::printf("  game %2d/%d  SAC=%-5s  %-9s %3d 手  [%s]"
                        "  sac %6.1f ms/步, ab %5.1f ms/步  材料 红%.1f-黑%.1f\n",
                        i + 1, g_cfg.games, sacIsRed ? "RED" : "BLACK", verdict, g.plies,
                        g.endReason, g.sacMs, g.abMs, g.redMaterial, g.blackMaterial);
        }
    }
    const double elapsed = (nowMs() - tStart) / 1000.0;

    /* ---- MoE 路由诊断 (top-1 最容易坍缩) ---- */
    std::vector<long long> usage;
    sacazx::MoeInfo<A>::usage(sac, usage);
    long long usageTotal = 0;
    int unused = 0;
    long long usageMax = 0;
    double usageMean = 0.0;
    for (std::size_t i = 0; i < usage.size(); i++) {
        usageTotal += usage[i];
        if (usage[i] == 0) { unused++; }
        usageMax = std::max(usageMax, usage[i]);
    }
    if (!usage.empty()) { usageMean = (double)usageTotal / (double)usage.size(); }

    if (!g_cfg.quiet) {
        std::printf("\n=== 结果 (SAC+AZ 视角) ===\n");
        std::printf("  比分      : SAC+AZ %d 胜 / AB %d 胜 / 和 %d", sacWins, abWins, draws);
        if (broken > 0) { std::printf("  (+%d 局机制违规)", broken); }
        std::printf("\n");
        std::printf("  得分率    : %.1f%%  (胜=1 和=0.5; 随机权重下这个数字没有棋力含义)\n",
                    100.0 * ((double)sacWins + 0.5 * (double)draws) / (double)g_cfg.games);
        std::printf("  平均手数  : %.1f\n", (double)pliesTotal / (double)g_cfg.games);
        if (sacMoveSamples > 0 && abMoveSamples > 0) {
            const double sMs = sacMsPerMove / sacMoveSamples;
            const double aMs = abMsPerMove / abMoveSamples;
            std::printf("  思考时间  : SAC+AZ %.1f ms/步, AB %.1f ms/步  ->  AB 是 SAC 的 %.2fx\n",
                        sMs, aMs, sMs > 0.0 ? aMs / sMs : 0.0);
        }
        std::printf("  数值健康  : 全部有限=%d, |Q|max=%.3f, 合法集 Σπ 最大偏差=%.2e\n",
                    (int)allFinite, worstQmax, worstPiDev);        std::printf("  专家路由  : 总前向=%lld, 使用=[", usageTotal);
        for (std::size_t i = 0; i < usage.size(); i++) {
            std::printf("%lld%s", usage[i], (i + 1 < usage.size()) ? ", " : "]");
        }
        std::printf("  max/均值=%.2f, 未用到=%d\n",
                    usageMean > 0.0 ? (double)usageMax / usageMean : 0.0, unused);
        /*
           [2026-09 奖励复核] 终局通道的样本量: 判"后期杀将加权"这类旋钮活/死的唯一读数
           (只有 done 且分胜负的样本携带杀将奖励; 和棋的终局值恒 0)。
           [2026-09 人机终局通道] "外部补入" = 棋盘 (人走的那一手结束了对局) 交给 agent 的
           终局反馈条数 (TrainDiag::externalTerminals)。本工具是 agent 之间对弈 / 自对弈,
           棋盘侧那条通道不会触发, 所以这里应当恒为 0 —— 它非 0 就说明棋盘侧的接线错了
           (唯一的调用点是 ChessBoard::notifyHumanGameEnd)。
        */
        {
            const auto &D = sacazx::diagOf(sac);
            if (D.n > 0) {
                std::printf("  训练诊断  : 样本=%lld 被夹=%lld(%.1f%%) |y|均=%.4f |Q|均=%.4f "
                            "Q间距均=%.4f\n",
                            D.n, D.clamped, 100.0 * (double)D.clamped / (double)D.n,
                            D.yPreAbsSum / (double)D.n, D.qAbsMeanSum / (double)D.n,
                            D.qSpreadSum / (double)D.n);
                std::printf("  终局通道  : done 样本=%lld (%.4f%%) 其中分胜负=%lld (%.4f%%) "
                            "外部补入=%lld\n",
                            D.doneSamples, 100.0 * (double)D.doneSamples / (double)D.n,
                            D.decisiveSamples, 100.0 * (double)D.decisiveSamples / (double)D.n,
                            D.externalTerminals);
            }
        }
        std::printf("  总耗时    : %.1f s\n", elapsed);
    }

    if (!g_cfg.savePrefix.empty()) {
        const bool ok = sac.saveModel(g_cfg.savePrefix);
        if (!g_cfg.quiet) {
            std::printf("  权重已保存: %s_actor / _q1 / _q2 -> %s\n",
                        g_cfg.savePrefix.c_str(), ok ? "成功" : "失败");
        }
    }

    /*
       退出码只看**机制**: 非法走法 / 无效走法 / 未结束的对局 / NaN / 掩码归一坏掉
       都是缺陷; 比分与路由均匀度只是诊断 (随机权重下输棋与路由偏斜都是预期内的)。
    */
    const bool piOk = (worstPiDev < 1e-4);
    const bool mechanismOk = (broken == 0) && allFinite && piOk;

    std::printf("VERDICT: %s | 骨干=%s 局数=%d 比分=%d/%d/%d 违规=%d 数值有限=%d "
                "Σπ偏差=%.1e 专家使用=%lld(未用到 %d)\n",
                mechanismOk ? "PASS" : "FAIL",
                sac.backboneName(), g_cfg.games,
                sacWins, abWins, draws, broken, (int)allFinite, worstPiDev,
                usageTotal, unused);

    return mechanismOk ? 0 : 1;
}
