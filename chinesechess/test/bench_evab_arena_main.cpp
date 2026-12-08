/*
 * bench_evab_arena_main.cpp - EVAB 的等时锚点对局 (paired openings + Wilson 区间)
 *
 * 为什么需要它: test_evab 的对抗只有 6 局, 一局就是 16.7 个百分点 —— 任何"这一轮
 * 变强了吗"的回答都落在噪声里。而且 EVAB 的两种搜索预算 (等深度 / 等时间) 测出来
 * 的结论完全不同 (见 chinesechess/docs/agent_evab_design.md §8.2)。所以这里用**引擎之间正确的
 * 比法**:
 *
 *   * **等时**: 每一方给自己一手的时间预算 (ms); ABAgent 只支持固定深度, 所以它
 *     用 --ab-depth 固定,(想要等时就先用 profile 量出 EVAB 一手的时间再挑深度);
 *   * **配对开局**: 同一个随机开局打两局, 双方交换先后手 —— 开局的运气对两方是
 *     对称的, 这能把方差压下来 (象棋开局的随机性极大);
 *   * **Wilson 95% 区间**: 每局都是一个伯努利样本, 6 局与 200 局的"结论"完全不同,
 *     所以必须把区间打出来, 而不是只打一个百分比。
 *
 * 用法:
 *   bench_evab_arena --a=evab:6:800 --b=evab:6:800 --openings=40 --plies=8
 *   bench_evab_arena --a=evab:6:800 --b=ab:4 --openings=40 --plies=8 --moves=160
 *
 * 两方配置语法 (同一套):
 *   ab:<depth>                 Alpha-Beta, 固定深度
 *   evab:<depth>:<budgetMs>    EVAB, 深度上限 + 时间上限 (0 = 不限时)
 * 可选的后缀 (只对 evab 生效): `@lmr=0`, `@pvs=0`, `@ext=0`, `@blend=0.3`
 *   —— 用来做"这一轮改动的 A/B" (同一个二进制里两套开关对打)。
 *
 * 输出:
 *   逐局明细 (开局编号 / 红黑 / 结果 / 双方平均 ms) + 总分与 Wilson 区间 +
 *   "A 的得分率是否显著偏离 50%" 的判读。
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>
#include "chess.h"
#include "evagent.h"
#include "abagent.h"
#include "rl/util.hpp"

/* ---------------------------------------------------------------- 配置 */
struct SideCfg {
    std::string kind = "evab";    /* "evab" / "ab" */
    int depth = 6;
    long long budgetMs = 800;
    /* EVAB 的开关 (默认全开; @lmr=0 之类可以关掉做 A/B) */
    bool pvs = true;
    bool lmr = true;
    bool ext = true;
    float blend = 0.0f;
    bool clearTTPerMove = false;
    /*
     * ---- 每手先"探索 + 在线训练"再决策 (GUI 的 preTrainThenDecide 口径) ----
     * 用来回答"这笔时间花得值不值": 它给出的是**每手总时延** (探索 + 搜索),
     * 于是可以和"把同样时间全给搜索"的对手做等时对局。
     *   @explore=<steps>[:<budgetMs>]
     */
    int exploreSteps = 0;
    long long exploreBudgetMs = 0;
};

struct Cfg {
    SideCfg a;
    SideCfg b;
    int openings = 40;            /* 每个开局打两局 (换先) => 2*openings 局 */
    int plies = 8;                /* 随机开局步数 */
    int moves = 160;              /* 单局手数上限 (截断算和) */
    unsigned seed = 20261001u;
    bool verbose = false;
};

static bool parseSide(const std::string &spec, SideCfg &out)
{
    std::string s = spec;
    /* 先切出 '@' 后面的开关 */
    std::size_t at = s.find('@');
    if (at != std::string::npos) {
        std::string flags = s.substr(at + 1);
        s = s.substr(0, at);
        std::size_t begin = 0;
        while (begin < flags.size()) {
            std::size_t end = flags.find(',', begin);
            const std::string f = flags.substr(begin, (end == std::string::npos)
                                                         ? std::string::npos : end - begin);
            const std::size_t eq = f.find('=');
            if (eq != std::string::npos) {
                const std::string key = f.substr(0, eq);
                const std::string val = f.substr(eq + 1);
                const bool on = (val != "0" && val != "false");
                if (key == "pvs") { out.pvs = on; }
                else if (key == "lmr") { out.lmr = on; }
                else if (key == "ext") { out.ext = on; }
                else if (key == "blend") { out.blend = (float)std::atof(val.c_str()); }
                else if (key == "cleartt") { out.clearTTPerMove = on; }
                else if (key == "explore") {
                    const std::size_t colon = val.find(':');
                    out.exploreSteps = std::atoi(val.c_str());
                    if (colon != std::string::npos) {
                        out.exploreBudgetMs = std::atoll(val.c_str() + colon + 1);
                    }
                }
                else { std::printf("[警告] 未知开关 %s, 忽略\n", f.c_str()); }
            }
            if (end == std::string::npos) { break; }
            begin = end + 1;
        }
    }
    std::vector<std::string> parts;
    std::size_t start = 0;
    while (start <= s.size()) {
        const std::size_t pos = s.find(':', start);
        parts.push_back(s.substr(start, (pos == std::string::npos)
                                           ? std::string::npos : pos - start));
        if (pos == std::string::npos) { break; }
        start = pos + 1;
    }
    if (parts.empty() || parts[0].empty()) {
        return false;
    }
    out.kind = parts[0];
    if (parts.size() > 1) { out.depth = std::atoi(parts[1].c_str()); }
    if (parts.size() > 2) { out.budgetMs = std::atoll(parts[2].c_str()); }
    if (out.kind != "evab" && out.kind != "ab") {
        return false;
    }
    return true;
}

/* ---------------------------------------------------------------- 对局 */
struct GameStat {
    double aMsSum = 0.0;        /* A 的**每手总时延** (探索 + 搜索) */
    double bMsSum = 0.0;
    double aSearchMsSum = 0.0;  /* 其中搜索那部分 */
    double bSearchMsSum = 0.0;
    int aMoves = 0;
    int bMoves = 0;
    int aExploreRuns = 0;
    int bExploreRuns = 0;
    int plies = 0;
    int result = Chess::RESULT_DRAW;   /* 截断/和棋都记和 */
};

/* 建立一方 (每局重建: 置换表/历史都是每局新的, 与真实对局一致) */
static AgentBase *makeSide(Chess &chess, const SideCfg &cfg)
{
    if (cfg.kind == "ab") {
        return new ABAgent(chess, cfg.depth);
    }
    EVABAgent *ev = new EVABAgent(chess, 48, cfg.depth, cfg.budgetMs);
    ev->blend = cfg.blend;
    ev->usePVS = cfg.pvs;
    ev->useLMR = cfg.lmr;
    ev->useCheckExtension = cfg.ext;
    ev->clearTTPerMove = cfg.clearTTPerMove;
    return ev;
}

/*
 * 打一局: 从 (seed, openingIdx) 生成的同一个开局出发, aIsRed 决定谁执红。
 * 返回 Chess::Result; 同时记下双方每手的耗时 (用来核对"等时")。
 */
static int playOne(Chess &chess, const Cfg &cfg, int openingIdx, bool aIsRed,
                   GameStat &stat, bool verbose)
{
    /* 同一 openingIdx 的两局必须走出**同一个开局**: 用 std::rand 从固定种子重放 */
    std::srand(cfg.seed + (unsigned)openingIdx * 7919u);
    RL::Random::setSeed(cfg.seed + (unsigned)openingIdx * 131u);
    chess.reset();

    AgentBase *a = makeSide(chess, cfg.a);
    AgentBase *b = makeSide(chess, cfg.b);
    AgentBase *red = aIsRed ? a : b;
    AgentBase *black = aIsRed ? b : a;

    int result = Chess::RESULT_DRAW;
    int m = 0;
    for (; m < cfg.moves; m++) {
        const int turn = chess.sideToMove;
        if (chess.getResult(turn) != Chess::RESULT_ONGOING) {
            result = chess.getResult(turn);
            break;
        }
        AgentBase *agent = (turn == Stone::COLOR_RED) ? red : black;
        const SideCfg &sc = (agent == a) ? cfg.a : cfg.b;
        const auto t0 = std::chrono::steady_clock::now();
        Step s;
        if (m < cfg.plies) {
            /* 随机开局: 两边都不思考 (但仍受同一个开局约束) */
            std::vector<Step*> legal;
            chess.sample(turn, legal);
            if (legal.empty()) {
                Steps::instance().put(legal);
                result = (turn == Stone::COLOR_RED) ? Chess::RESULT_BLACK_WIN
                                                    : Chess::RESULT_RED_WIN;
                break;
            }
            s = *legal[(std::size_t)(std::rand() % (int)legal.size())];
            Steps::instance().put(legal);
        } else {
            /*
               GUI 口径: 先"探索 + 在线训练"再决策 (ChessBoard::preTrainThenDecide)。
               这段被算进这一手的总时延里 —— 那样才能和"把时间全给搜索"做等时对比。
            */
            if (sc.exploreSteps > 0) {
                EVABAgent *ev = dynamic_cast<EVABAgent *>(agent);
                if (ev != nullptr) {
                    if (sc.exploreBudgetMs > 0) {
                        ev->exploreBudgetMs = sc.exploreBudgetMs;
                    }
                    ev->exploreAndTrain(turn, sc.exploreSteps);
                    if (agent == a) { stat.aExploreRuns++; } else { stat.bExploreRuns++; }
                }
            }
            const auto t1 = std::chrono::steady_clock::now();
            s = agent->getBestMove(turn);
            const auto t2 = std::chrono::steady_clock::now();
            if (m >= cfg.plies) {
                if (agent == a) { stat.aSearchMsSum += std::chrono::duration<double, std::milli>(t2 - t1).count(); }
                else { stat.bSearchMsSum += std::chrono::duration<double, std::milli>(t2 - t1).count(); }
            }
            const double totalMs = std::chrono::duration<double, std::milli>(t2 - t0).count();
            if (m >= cfg.plies) {
                if (agent == a) { stat.aMsSum += totalMs; stat.aMoves++; }
                else { stat.bMsSum += totalMs; stat.bMoves++; }
            }
        }
        if (!s.valid) {
            result = (turn == Stone::COLOR_RED) ? Chess::RESULT_BLACK_WIN
                                                : Chess::RESULT_RED_WIN;
            break;
        }
        double d = 0.0;
        chess.moveForward(&s, d);
        if (verbose && (m % 20 == 0)) {
            std::printf("      ply %3d: %s\n", m + 1,
                        (turn == Stone::COLOR_RED) ? "red" : "black");
        }
    }
    if (m >= cfg.moves) {
        result = Chess::RESULT_DRAW;      /* 截断: 记和 (台架产物, 不是规则结果) */
    }
    stat.plies = m;
    stat.result = result;

    delete a;
    delete b;
    return result;
}

/* Wilson 95% 区间 (scoreRate = (win + 0.5*draw) / n) */
static void wilson(double n, double successes, double &lo, double &hi)
{
    if (n <= 0.0) { lo = 0.0; hi = 1.0; return; }
    const double z = 1.96;
    const double p = successes / n;
    const double denom = 1.0 + z * z / n;
    const double centre = p + z * z / (2.0 * n);
    const double rad = z * std::sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n));
    lo = (centre - rad) / denom;
    hi = (centre + rad) / denom;
}

/* ---------------------------------------------------------------- main */
int main(int argc, char *argv[])
{
    setvbuf(stdout, NULL, _IONBF, 0);
    Cfg cfg;
    for (int i = 1; i < argc; i++) {
        const std::string arg = argv[i];
        auto val = [&arg](const char *key) -> std::string {
            const std::string k = key;
            if (arg.rfind(k, 0) != 0) { return std::string(); }
            return arg.substr(k.size());
        };
        if (arg.rfind("--a=", 0) == 0) {
            if (!parseSide(arg.substr(4), cfg.a)) {
                std::printf("[错误] --a 解析失败: %s\n", arg.c_str());
                return 2;
            }
        } else if (arg.rfind("--b=", 0) == 0) {
            if (!parseSide(arg.substr(4), cfg.b)) {
                std::printf("[错误] --b 解析失败: %s\n", arg.c_str());
                return 2;
            }
        } else if (arg.rfind("--openings=", 0) == 0) {
            cfg.openings = std::atoi(arg.substr(11).c_str());
        } else if (arg.rfind("--plies=", 0) == 0) {
            cfg.plies = std::atoi(arg.substr(8).c_str());
        } else if (arg.rfind("--moves=", 0) == 0) {
            cfg.moves = std::atoi(arg.substr(8).c_str());
        } else if (arg.rfind("--seed=", 0) == 0) {
            cfg.seed = (unsigned)std::strtoul(arg.substr(7).c_str(), nullptr, 10);
        } else if (arg.rfind("--ab-depth=", 0) == 0) {
            /* 便捷: --a=ab 时用同一个深度; 若 --a 已写成 ab:<d> 则以 --a 为准 */
            if (cfg.a.kind == "ab") { cfg.a.depth = std::atoi(arg.substr(11).c_str()); }
        } else if (arg == "--verbose") {
            cfg.verbose = true;
        } else {
            std::printf("[错误] 未知参数: %s\n", arg.c_str());
            return 2;
        }
        (void)val;
    }
    if (cfg.openings < 1) { cfg.openings = 1; }

    std::printf("========================================\n");
    std::printf("  EVAB arena: 等时 + 配对开局 + Wilson 区间\n");
    std::printf("========================================\n");
    std::printf("  A = %s  (d%d, budget %lld ms)  |  B = %s  (d%d, budget %lld ms)\n",
                cfg.a.kind.c_str(), cfg.a.depth, cfg.a.budgetMs,
                cfg.b.kind.c_str(), cfg.b.depth, cfg.b.budgetMs);
    std::printf("  开局 %d 个 x 2 局 (换先) = %d 局, 随机开局 %d 步, 单局上限 %d 步\n",
                cfg.openings, cfg.openings * 2, cfg.plies, cfg.moves);

    Chess chess;
    int aWin = 0, draw = 0, aLoss = 0;
    double aMs = 0.0, bMs = 0.0;
    double aSearchMs = 0.0, bSearchMs = 0.0;
    int aMoves = 0, bMoves = 0;
    int aSearchMoves = 0, bSearchMoves = 0;
    int truncated = 0;

    for (int o = 0; o < cfg.openings; o++) {
        for (int swap = 0; swap < 2; swap++) {
            const bool aIsRed = (swap == 0);
            GameStat st;
            const int res = playOne(chess, cfg, o, aIsRed, st, cfg.verbose);
            aMs += st.aMsSum; bMs += st.bMsSum;
            aSearchMs += st.aSearchMsSum; bSearchMs += st.bSearchMsSum;
            aMoves += st.aMoves; bMoves += st.bMoves;
            aSearchMoves += st.aMoves; bSearchMoves += st.bMoves;
            if (res == Chess::RESULT_DRAW) {
                draw++;
            } else if ((res == Chess::RESULT_RED_WIN) == aIsRed) {
                aWin++;
            } else {
                aLoss++;
            }
            if (st.plies >= cfg.moves) { truncated++; }
            std::printf("  开局 %3d %s: A=%s -> %-9s (%3d 手)  A %6.1f ms/手 (搜索 %5.1f)  "
                        "B %6.1f ms/手 (搜索 %5.1f)\n",
                        o, aIsRed ? "A执红" : "A执黑",
                        aIsRed ? "red" : "black",
                        res == Chess::RESULT_RED_WIN ? "red win"
                            : res == Chess::RESULT_BLACK_WIN ? "black win" : "draw",
                        st.plies,
                        st.aMoves > 0 ? st.aMsSum / st.aMoves : 0.0,
                        st.aMoves > 0 ? st.aSearchMsSum / st.aMoves : 0.0,
                        st.bMoves > 0 ? st.bMsSum / st.bMoves : 0.0,
                        st.bMoves > 0 ? st.bSearchMsSum / st.bMoves : 0.0);
        }
    }

    const int n = aWin + draw + aLoss;
    const double rate = (n > 0) ? (aWin + 0.5 * draw) / (double)n : 0.0;
    double lo = 0.0, hi = 0.0;
    wilson((double)n, aWin + 0.5 * draw, lo, hi);
    std::printf("\n========================================\n");
    std::printf("  A %d 胜 %d 和 %d 负 (共 %d 局, 其中截断 %d 局)\n", aWin, draw, aLoss, n,
                truncated);
    std::printf("  A 得分率 %.1f%%   Wilson 95%% 区间 [%.1f%%, %.1f%%]\n",
                rate * 100.0, lo * 100.0, hi * 100.0);
    std::printf("  每手总时延: A %.1f ms  B %.1f ms\n",
                aMoves > 0 ? aMs / aMoves : 0.0, bMoves > 0 ? bMs / bMoves : 0.0);
    if (cfg.a.exploreSteps > 0 || cfg.b.exploreSteps > 0) {
        std::printf("  其中搜索: A %.1f ms  B %.1f ms (两者之差 = 每手探索+在线训练的时间)\n",
                    aSearchMoves > 0 ? aSearchMs / aSearchMoves : 0.0,
                    bSearchMoves > 0 ? bSearchMs / bSearchMoves : 0.0);
    }
    if (n > 0 && lo > 0.5) {
        std::printf("  判读: 区间下界 > 50%% —— A 显著强于 B (95%% 置信)\n");
    } else if (n > 0 && hi < 0.5) {
        std::printf("  判读: 区间上界 < 50%% —— A 显著弱于 B (95%% 置信)\n");
    } else {
        std::printf("  判读: 区间跨 50%% —— 这批对局**不足以**分出强弱 (要更多局)\n");
    }
    std::printf("========================================\n");
    return 0;
}
