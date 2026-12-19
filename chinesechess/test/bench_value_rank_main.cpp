/*
 * bench_value_rank_main.cpp - T1「价值一步展开 vs 搜索 Q」的秩相关探针 (不进 ctest)
 * ============================================================================
 *
 * 回答的是 `chinesechess/docs/heads_policy_value_regret_2026_12.md` §6 的 T1, 也就是
 * `chinesechess/docs/opt_plan_from_rl_rgsc_2026_12.md` §3 的 P0.3:
 *
 *   「再加一个遗憾头 (逐动作优势 ρ = Q − V) 到底有没有信息空间?」
 *
 * 判据不看训练, 只看一件事: **在同一个局面上, 根孩子的搜索 Q 有多少能被
 * "价值头的一步展开"解释掉**。
 *
 *      A0 = (−V(s')) − V(s)            γ=1, r=0  —— 与 MCTS 的备份同口径
 *      A1 = γ·(−V(s')) − V(s)          γ 取 agent 的 gamma (价值目标的口径)
 *      Q  = −child.getQ()              根孩子自己的 Q 换算到**根走棋方**视角
 *
 * 为什么 A 要写成这个形状 (推导, 也是本工具唯一一处容易搞错的口径):
 *   * `valueOfPosition(pos, color)` 返回的是 **color 视角**的 V;
 *   * 走完一手后轮到对手, 所以 V(s') 是**对手视角** ⇒ 对走子方的贡献是 −V(s');
 *   * MCTS 的备份 (`runOneSimulation` 的 Phase 4) 是**逐层翻号、不折现、不加步内奖励**,
 *     所以「γ=1, r=0」的 A0 才是搜索实际在估的那个量的一步展开; A1 是带折现的理论版,
 *     两个都报 —— 差多少本身就是一条读数。
 *
 * 三个必须说清的边界:
 *   1. **不训练** (replayBatchSize=0)。这里量的是"这份权重此刻能不能被搜索消费",
 *      不是"训练会不会变好"。
 *   2. **模拟次数是曲线的自变量**。`--sims=16,64,256,1600`: 预算很小时每个孩子只有
 *      一次访问, 此时 Q 恰好等于"该孩子的叶子值" ⇒ ρ 会接近 1 (**这是恒等式, 不是发现**);
 *      预算越大, 搜索自己的信息越多, ρ 才会掉下来。所以判据只看**大预算那一档**。
 *   3. Q 的极差很小 (|Q| ~ 1e-2) 时秩相关仍然"有定义但没意义" —— 工具会单独打印
 *      「|Q| < 1e-3 的孩子占比」和「Q 极差中位数」, 并给出退化警告。
 *
 * 判读 (阈值来自 `chinesechess/docs/heads_policy_value_regret_2026_12.md` §6 T1):
 *   * ρ* ≤ 0.5 且 top-1 ≤ 0.4  ⇒ 一步展开严重不足, 遗憾头有真实信息空间 (进 T2/T3);
 *   * ρ* ≥ 0.8 且 top-1 ≥ 0.6  ⇒ 能补的上界很小, **三头方案的理论基础不成立 (No-Go)**;
 *   * 其余 ⇒ inconclusive, 需要更多局面/权重。
 *
 * 额外附带三条**监控读数** (它们与 `rl_rgsc.opt` 的"监控面板"清单同源):
 *   * 「网络首选 vs 搜索首选」一致率 —— 接近 100% = 搜索没帮上忙 (该换选点/预算);
 *   * V(s) 的均值/标准差 —— 标准差接近 0 = 价值头塌平 (永远输出同一个数);
 *   * 每档预算的 Q 极差 —— 搜索到底有没有区分度。
 *
 * 用法:
 *   bench_value_rank [--positions=100] [--opening=6] [--seed=20260101]
 *                    [--sims=16,64,256] [--load=weights/ppomcts_seq_agent]
 *                    [--backbone=seq|mlp|tb] [--gamma=0.99] [--min-visits=1]
 *                    [--verbose] [--csv=PATH]
 *
 * 典型跑法:
 *   build\...\bench_value_rank.exe --positions=100 --sims=16,64,256,1600 ^
 *       --load=weights/ppomcts_seq_agent --backbone=seq
 *   build\...\bench_value_rank.exe --positions=100 --sims=16,64,256 ^
 *       --load=weights/ppomcts_mlp_cot_agent --backbone=mlp
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "chess.h"
#include "ppomcts_agent.h"
#include "rl/util.hpp"

namespace {

struct Cfg {
    int positions   = 100;
    int openingPlies = 6;
    unsigned seed   = 20260101u;
    std::string loadPrefix = "weights/ppomcts_seq_agent";
    std::string backbone   = "seq";     /* seq | mlp | tb */
    std::string posKey;                 /* 只对 seq 骨干: 1d | 2d | rope (空 = 用默认) */
    int  sims[8]    = { 16, 64, 256, 0, 0, 0, 0, 0 };
    int  simCount   = 3;
    float gamma     = 0.99f;
    int  minVisits  = 1;
    bool verbose    = false;
    std::string csv;
};

Cfg g_cfg;

double nowMs()
{
    using clock = std::chrono::steady_clock;
    return (double)std::chrono::duration_cast<std::chrono::nanoseconds>(
               clock::now().time_since_epoch()).count() / 1e6;
}

/*
 *  落子前把 sideToMove 对齐成"这一手该谁走"的小工具。
 *  为什么需要: `moveForward` 会翻转 sideToMove, 而调用方传进来的 turn 不一定等于
 *  棋盘当前的 sideToMove (棋谱/开局是交替的, 但搜索会把棋盘留在任意一帧) ——
 *  agent 自己也是这么做的 (selectMove 里 savedSideToMove 那段)。
 *  RAII: 作用域结束恢复原值, 对调用方零副作用。
 */
struct SideToMoveGuard {
    Chess &c;
    int saved;
    SideToMoveGuard(Chess &c_, int color) : c(c_), saved(c_.sideToMove)
    {
        c.sideToMove = color;
    }
    ~SideToMoveGuard() { c.sideToMove = saved; }
};

/*
 *  随机开局: 由**局号**播种, 与模拟次数无关 —— 于是同一份权重在不同
 *  `--sims` 下评估的是同一批局面 (跨预算配对的基础)。走法用独立 mt19937 抽,
 *  不动 agent 的随机流 (与 bench_ppo_sims 同一纪律)。
 */
void openingFor(int gameIndex, Chess &c)
{
    c.reset();
    std::mt19937 rng((unsigned)(g_cfg.seed + (unsigned)gameIndex * 7919u));
    int turn = Stone::COLOR_RED;
    for (int i = 0; i < g_cfg.openingPlies; i++) {
        std::vector<Step *> legal;
        c.sample(turn, legal);
        if (legal.empty()) {
            Steps::instance().put(legal);
            return;
        }
        std::uniform_int_distribution<std::size_t> pick(0, legal.size() - 1);
        const Step chosen(*legal[pick(rng)]);
        Steps::instance().put(legal);
        double dummy = 0.0;
        SideToMoveGuard guard(c, turn);     /* 见上方: 落子前对齐走棋方 */
        c.moveForward(&chosen, dummy);
        turn = (turn == Stone::COLOR_RED) ? Stone::COLOR_BLACK : Stone::COLOR_RED;
    }
}

/* ---- 秩相关 (Spearman = 秩上的 Pearson; 并列取平均秩) ---- */
std::vector<double> ranksOf(const std::vector<double> &v)
{
    const std::size_t n = v.size();
    std::vector<std::size_t> idx(n);
    for (std::size_t i = 0; i < n; i++) { idx[i] = i; }
    std::sort(idx.begin(), idx.end(),
              [&](std::size_t a, std::size_t b) { return v[a] < v[b]; });
    std::vector<double> r(n, 0.0);
    std::size_t i = 0;
    while (i < n) {
        std::size_t j = i;
        while (j + 1 < n && v[idx[j + 1]] == v[idx[i]]) { j++; }
        const double avg = 0.5 * ((double)i + (double)j) + 1.0;   /* 1 基平均秩 */
        for (std::size_t k = i; k <= j; k++) { r[idx[k]] = avg; }
        i = j + 1;
    }
    return r;
}

/* 返回 NaN = 有一侧方差为 0 (秩相关无定义), 调用方必须单独计数, 不能当 0 */
double spearman(const std::vector<double> &x, const std::vector<double> &y)
{
    if (x.size() != y.size() || x.size() < 3) { return std::nan(""); }
    const std::vector<double> rx = ranksOf(x);
    const std::vector<double> ry = ranksOf(y);
    const std::size_t n = rx.size();
    double mx = 0.0, my = 0.0;
    for (std::size_t i = 0; i < n; i++) { mx += rx[i]; my += ry[i]; }
    mx /= (double)n; my /= (double)n;
    double sxy = 0.0, sxx = 0.0, syy = 0.0;
    for (std::size_t i = 0; i < n; i++) {
        const double dx = rx[i] - mx, dy = ry[i] - my;
        sxy += dx * dy; sxx += dx * dx; syy += dy * dy;
    }
    if (sxx <= 0.0 || syy <= 0.0) { return std::nan(""); }
    return sxy / std::sqrt(sxx * syy);
}

int argmaxOf(const std::vector<double> &v)
{
    if (v.empty()) { return -1; }
    std::size_t best = 0;
    for (std::size_t i = 1; i < v.size(); i++) { if (v[i] > v[best]) { best = i; } }
    return (int)best;
}

struct ChildRow {
    int cid = -1;
    int actionIdx = -1;
    Step step;
    int visits = 0;
    double q = 0.0;      /* 父(根)走棋方视角 = -child.getQ() */
    double prior = 0.0;  /* 根孩子的先验 P(s,a) (根噪声关时就是网络的先验) */
    double a0 = 0.0;     /* γ=1, r=0 的一步展开优势 */
    double a1 = 0.0;     /* 带折现 γ 的一步展开优势 */
    bool vOk = false;    /* 两个 V 都取到有限值 */
};

/* 一个席位 (某个局面、某个预算) 的读数 */
struct SeatStat {
    int nChildren = 0;
    int nUsed = 0;
    double rho0 = std::nan("");
    double rho1 = std::nan("");
    bool top1_0 = false;
    bool top1_1 = false;
    bool netTopSame = false;   /* 网络首选 == 搜索首选 */
    double qRange = 0.0;
    double qAbsMean = 0.0;
    double degenQ = 0.0;       /* |Q| < 1e-3 的孩子占比 */
};

void parseSims(const char *s)
{
    g_cfg.simCount = 0;
    const char *p = s;
    while (p && *p && g_cfg.simCount < 8) {
        char *end = nullptr;
        const long v = std::strtol(p, &end, 10);
        if (end == p) { break; }
        if (v > 0) { g_cfg.sims[g_cfg.simCount++] = (int)v; }
        p = (*end == ',') ? end + 1 : end;
        if (*p == '\0') { break; }
    }
    if (g_cfg.simCount == 0) { g_cfg.sims[g_cfg.simCount++] = 256; }
    std::sort(g_cfg.sims, g_cfg.sims + g_cfg.simCount);
}

void parseArgs(int argc, char **argv)
{
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        auto val = [&](const char *key) -> const char* {
            const std::size_t n = std::strlen(key);
            if (std::strncmp(a, key, n) == 0 && a[n] == '=') { return a + n + 1; }
            return nullptr;
        };
        if (const char *v = val("--positions")) { g_cfg.positions = std::atoi(v); }
        else if (const char *v = val("--opening"))  { g_cfg.openingPlies = std::atoi(v); }
        else if (const char *v = val("--seed"))     { g_cfg.seed = (unsigned)std::atoi(v); }
        else if (const char *v = val("--sims"))     { parseSims(v); }
        else if (const char *v = val("--load"))     { g_cfg.loadPrefix = v; }
        else if (const char *v = val("--backbone")) { g_cfg.backbone = v; }
        else if (const char *v = val("--pos"))      { g_cfg.posKey = v; }
        else if (const char *v = val("--gamma"))    { g_cfg.gamma = (float)std::atof(v); }
        else if (const char *v = val("--min-visits")) { g_cfg.minVisits = std::atoi(v); }
        else if (const char *v = val("--csv"))      { g_cfg.csv = v; }
        else if (std::strcmp(a, "--verbose") == 0)  { g_cfg.verbose = true; }
        else if (std::strcmp(a, "--help") == 0 || std::strcmp(a, "-h") == 0) {
            std::printf(
                "用法: bench_value_rank [--positions=100] [--opening=6] [--seed=N]\n"
                "                      [--sims=16,64,256,1600] [--load=PREFIX]\n"
                "                      [--backbone=seq|mlp|tb] [--pos=1d|2d|rope]\n"
                "                      [--gamma=0.99] [--min-visits=1] [--csv=PATH] [--verbose]\n"
                "口径: A0=(−V(s'))−V(s) / A1=γ·(−V(s'))−V(s) vs Q=−child.getQ();\n"
                "      小预算下每孩子 1 次访问 => ρ≈1 是恒等式, 判据只看最大预算。\n"
                "      seq 权重必须 --pos=2d (否则被参数量指纹拒绝)。\n");
            std::exit(0);
        }
        else { std::fprintf(stderr, "未知参数: %s (--help 看用法)\n", a); std::exit(2); }
    }
    if (g_cfg.positions < 1) { g_cfg.positions = 1; }
    if (g_cfg.openingPlies < 0) { g_cfg.openingPlies = 0; }
    if (g_cfg.minVisits < 0) { g_cfg.minVisits = 0; }
    if (g_cfg.gamma < 0.0f || g_cfg.gamma > 1.0f) { g_cfg.gamma = 0.99f; }
}

} // namespace

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    parseArgs(argc, argv);

    /* [2026-12-20 R17] 骨干名统一走 `RL::PPO::parseBackbone()`（原来手写 mlp/tb/seq 三档，
       8 个 bench 工具各维护一份名字表 —— `conv` 到底是 ConvExperts 还是 ConvDense 就各写各的）。*/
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
    /*
        ctor 参数与 bench_agent_arena 的 `--backbone-ppo-*` 同源:
        (chess, hiddenDim, gamma, lr, cpuct, expertHidden, moeAuxCoef, withGrad, backbone)
        —— hidden/expert 都取默认 64, 与界面现役 seq 权重的布局一致。
    */
    PPOMCTSAgent ag(c, 64, g_cfg.gamma, 0.001f, 1.414f, 64, 0.1f,
                    /*withGrad=*/true, bb);
    ag.replayBatchSize = 0;   /* 不训练: 只量"这份权重此刻能不能被搜索消费" */

    /*
       位置编码必须与权重文件同构 (seq 骨干的 POS 表进参数量): `--pos=1d|2d|rope`。
       为什么要有这个旋钮: 存量 seq 权重里 1d/2d 两代都出现过, 而本工具的构造是**默认模式** ——
       不给旋钮时 1d 权重会被"参数量不匹配"当场拒绝 (拒绝是对的, 静默错位读入才是事故)。
    */
    if (!g_cfg.posKey.empty()) {
        if (!ag.setExpertPosMode(g_cfg.posKey)) {
            std::printf("**位置编码设置失败: --pos=%s 只对 seq 骨干有效且键必须合法 (1d|2d|rope)**\n",
                        g_cfg.posKey.c_str());
            return 2;
        }
        std::printf("位置编码 : %s (按 --pos 显式设置)\n", ag.posModeInUse().c_str());
    }

    const bool ok = ag.loadModel(g_cfg.loadPrefix);
    std::printf("=== 价值/遗憾 秩相关探针 T1 (chinesechess/docs/heads_policy_value_regret_2026_12.md §6) ===\n");
    std::printf("权重     : %s  (%s)  骨干=%s\n", g_cfg.loadPrefix.c_str(),
                ok ? "载入成功" : "**失败 —— 读数是随机权重, 不能当结论**",
                RL::PPO::backboneName(bb));
    if (!ok) {
        /*
           工程纪 2026-11 的坑: loadModel 失败时 stdout 曾经照样说"成功"。这里不重复
           (它现在报错), 但工具必须**自己再拦一次** —— 用随机权重跑出来的 ρ 会被误当结论。
        */
        std::printf("**权重载入失败: 本工具在随机权重上只会打印读数, 不做判读。**\n");
    }
    std::printf("口径     : A0 = (−V(s')) − V(s)  (γ=1, r=0, 与 MCTS 备份同口径)\n"
                "           A1 = γ·(−V(s')) − V(s)  (γ=%.2f)\n"
                "            V 由 valueOfPosition() 给出 (走子方视角); Q = −child.getQ() (根视角)\n",
                (double)g_cfg.gamma);
    std::printf("局面     : %d 个 (随机开局 %d 步, 由局号决定), 预算 = ", g_cfg.positions,
                g_cfg.openingPlies);
    for (int i = 0; i < g_cfg.simCount; i++) { std::printf("%d%s", g_cfg.sims[i],
                                                           (i + 1 < g_cfg.simCount) ? "/" : ""); }
    std::printf(" 次模拟\n\n");

    /* ---- 聚合容器: 每档预算一份 ---- */
    struct Bucket {
        int seats = 0;               /* 有定义的席位 (spearman 非 NaN) */
        int seatsTotal = 0;          /* 有可比数据的席位 */
        double rho0 = 0.0, rho1 = 0.0;
        int top1_0 = 0, top1_1 = 0;
        int netSame = 0;
        double qRange = 0.0, qAbs = 0.0, degen = 0.0;
        double ms = 0.0;
    };
    std::vector<Bucket> buckets((std::size_t)g_cfg.simCount);

    /* 价值头塌平监控: 所有局面的 V(s) 均值/标准差 */
    double vSum = 0.0, vSumSq = 0.0;
    int vCount = 0;
    int positionsDone = 0;
    int positionsSkipped = 0;

    FILE *csv = nullptr;
    if (!g_cfg.csv.empty()) {
        csv = std::fopen(g_cfg.csv.c_str(), "wb");
        if (csv) {
            std::fprintf(csv, "pos,sims,children,used,rho0,rho1,top1_a0,top1_a1,"
                              "net_vs_search,q_range,q_abs_mean,q_degen_frac,v_self\n");
        }
    }

    const double tStart = nowMs();
    for (int i = 0; i < g_cfg.positions; i++) {
        openingFor(i, c);
        const int turn = (g_cfg.openingPlies % 2 == 0) ? Stone::COLOR_RED
                                                       : Stone::COLOR_BLACK;
        const int opp = (turn == Stone::COLOR_RED) ? Stone::COLOR_BLACK
                                                   : Stone::COLOR_RED;
        const int res = c.getResult(turn);
        if (res != Chess::RESULT_ONGOING) {
            positionsSkipped++;      /* 开局意外终局 (极罕见): 不计入 */
            continue;
        }

        /* V(s): 根局面本身的价值 (走子方视角) —— 只用于 A 的常数项与塌平监控 */
        double vSelf = 0.0;
        const bool vSelfOk = ag.valueOfPosition(c, turn, vSelf);
        if (vSelfOk) { vSum += vSelf; vSumSq += vSelf * vSelf; vCount++; }

        /* A 的缓存: 同一局面不同预算共享 (key = actionIdx); ok 标记"算过且有限" */
        std::vector<int> cacheIdx;
        std::vector<double> cacheA0, cacheA1;
        std::vector<bool> cacheOk;

        for (int b = 0; b < g_cfg.simCount; b++) {
            const int sims = g_cfg.sims[b];
            ag.resetSearchTree();     /* 各预算独立成树, 否则 acquireRoot 会接着上一棵树长 */
            const double t0 = nowMs();
            const Step chosen = ag.selectMove(turn, sims, 0.0f);
            const double ms = nowMs() - t0;
            if (!chosen.valid) { continue; }
            const int rootID = ag.currentRoot();
            if (rootID < 0 || (std::size_t)rootID >= ag.nodes.size()) { continue; }

            std::vector<ChildRow> rows;
            const std::vector<int> &kids = ag.nodes[(std::size_t)rootID].childIDs;
            for (int cid : kids) {
                if (cid < 0 || (std::size_t)cid >= ag.nodes.size()) { continue; }
                const PPOMCTSAgent::AZNode &ch = ag.nodes[(std::size_t)cid];
                ChildRow r;
                r.cid = cid;
                r.step = ch.step;
                r.visits = ch.visitCount;
                r.q = -ch.getQ();
                r.prior = (double)ch.prior;
                rows.push_back(r);
            }
            if (rows.empty()) { continue; }

            /* 每个孩子的一步展开优势 (按 actionIdx 缓存) */
            for (ChildRow &r : rows) {
                const int ai = ag.stepToActionIdx(r.step, turn);
                r.actionIdx = ai;
                bool found = false;
                for (std::size_t k = 0; k < cacheIdx.size(); k++) {
                    if (cacheIdx[k] == ai) {
                        r.a0 = cacheA0[k];
                        r.a1 = cacheA1[k];
                        r.vOk = cacheOk[k];
                        found = true;
                        break;
                    }
                }
                if (found) { continue; }

                Chess after = c;
                double dummy = 0.0;
                {
                    SideToMoveGuard g2(after, turn);
                    after.moveForward(&r.step, dummy);
                }
                double vOpp = 0.0;
                const bool vOppOk = ag.valueOfPosition(after, opp, vOpp);
                r.vOk = vSelfOk && vOppOk;
                if (r.vOk) {
                    r.a0 = (-vOpp) - vSelf;
                    r.a1 = (double)g_cfg.gamma * (-vOpp) - vSelf;
                }
                cacheIdx.push_back(ai);
                cacheA0.push_back(r.a0);
                cacheA1.push_back(r.a1);
                cacheOk.push_back(r.vOk);
            }

            /* 只统计"有访问 + 有 V"的孩子; Q/A 的秩相关才有意义 */
            std::vector<double> qv, a0v, a1v, pr;
            SeatStat st;
            st.nChildren = (int)rows.size();
            for (const ChildRow &r : rows) {
                if (r.visits < g_cfg.minVisits) { continue; }
                if (!r.vOk) { continue; }
                qv.push_back(r.q);
                a0v.push_back(r.a0);
                a1v.push_back(r.a1);
                pr.push_back(r.prior);
            }
            st.nUsed = (int)qv.size();
            if (st.nUsed < 3) {
                if (g_cfg.verbose) {
                    std::printf("  #%3d sims %4d: 可用孩子 %d (<3) —— 跳过\n", i, sims, st.nUsed);
                }
                continue;
            }
            st.rho0 = spearman(a0v, qv);
            st.rho1 = spearman(a1v, qv);
            const int iq = argmaxOf(qv);
            st.top1_0 = (iq == argmaxOf(a0v));
            st.top1_1 = (iq == argmaxOf(a1v));
            st.netTopSame = (iq == argmaxOf(pr));

            double qMax = qv[0], qMin = qv[0], qAbs = 0.0;
            int degen = 0;
            for (std::size_t k = 0; k < qv.size(); k++) {
                qMax = std::max(qMax, qv[k]);
                qMin = std::min(qMin, qv[k]);
                qAbs += std::fabs(qv[k]);
                if (std::fabs(qv[k]) < 1e-3) { degen++; }
            }
            st.qRange = qMax - qMin;
            st.qAbsMean = qAbs / (double)qv.size();
            st.degenQ = (double)degen / (double)qv.size();

            Bucket &bk = buckets[(std::size_t)b];
            bk.seatsTotal++;
            bk.ms += ms;
            bk.qRange += st.qRange;
            bk.qAbs += st.qAbsMean;
            bk.degen += st.degenQ;
            if (std::isfinite(st.rho0)) { bk.rho0 += st.rho0; }
            if (std::isfinite(st.rho1)) { bk.rho1 += st.rho1; bk.seats++; }
            if (st.top1_0) { bk.top1_0++; }
            if (st.top1_1) { bk.top1_1++; }
            if (st.netTopSame) { bk.netSame++; }

            if (csv) {
                std::fprintf(csv, "%d,%d,%d,%d,%.6f,%.6f,%d,%d,%d,%.6f,%.6f,%.3f,%.6f\n",
                             i, sims, st.nChildren, st.nUsed,
                             std::isfinite(st.rho0) ? st.rho0 : 0.0,
                             std::isfinite(st.rho1) ? st.rho1 : 0.0,
                             st.top1_0 ? 1 : 0, st.top1_1 ? 1 : 0,
                             st.netTopSame ? 1 : 0,
                             st.qRange, st.qAbsMean, st.degenQ, vSelfOk ? vSelf : 0.0);
            }
            if (g_cfg.verbose) {
                std::printf("  #%3d sims %4d: 孩子 %2d 可用 %2d  ρ(A0,Q)=%+.3f  ρ(A1,Q)=%+.3f"
                            "  top1 A0=%s A1=%s  网络=搜索:%s  Q极差 %.4f |Q|均 %.4f  %.0f ms\n",
                            i, sims, st.nChildren, st.nUsed,
                            std::isfinite(st.rho0) ? st.rho0 : 0.0,
                            std::isfinite(st.rho1) ? st.rho1 : 0.0,
                            st.top1_0 ? "同" : "异", st.top1_1 ? "同" : "异",
                            st.netTopSame ? "同" : "异",
                            st.qRange, st.qAbsMean, ms);
            }
        }
        positionsDone++;
    }
    const double elapsed = (nowMs() - tStart) / 1000.0;
    if (csv) { std::fclose(csv); }

    if (positionsDone == 0) {
        std::printf("**没有可比对的局面** (positions=%d, skipped=%d)\n",
                    g_cfg.positions, positionsSkipped);
        return 1;
    }

    std::printf("\n=== 按预算汇总 (%d 个局面) ===\n", positionsDone);
    std::printf("  预算 | 席位 | ρ(A0,Q) | ρ(A1,Q) | top1 A0 | top1 A1 | 网络=搜索 | Q极差 | |Q|均 | 退化占比 | ms/席位\n");
    for (int b = 0; b < g_cfg.simCount; b++) {
        const Bucket &bk = buckets[(std::size_t)b];
        if (bk.seatsTotal == 0) {
            std::printf("  %4d |  0   |   --   |   --   |   --   |   --   |   --      |  --  |  --  |   --     |   --\n",
                        g_cfg.sims[b]);
            continue;
        }
        const double n = (double)bk.seatsTotal;
        const double nDef = (bk.seats > 0) ? (double)bk.seats : 1.0;
        std::printf("  %4d | %4d | %+.3f  | %+.3f  | %5.1f%%  | %5.1f%%  | %5.1f%%    | %.4f | %.4f | %5.1f%% | %6.1f\n",
                    g_cfg.sims[b], bk.seatsTotal,
                    (bk.seats > 0) ? bk.rho0 / nDef : 0.0,
                    (bk.seats > 0) ? bk.rho1 / nDef : 0.0,
                    100.0 * (double)bk.top1_0 / n, 100.0 * (double)bk.top1_1 / n,
                    100.0 * (double)bk.netSame / n,
                    bk.qRange / n, bk.qAbs / n, 100.0 * bk.degen / n,
                    bk.ms / n);
    }

    /*
        "塌平"监控: V(s) 在所有探针局面上的标准差。
        V 塌平 (输出近似常数) 时, 搜索的叶子值没有区分度 —— 这正是本仓库
        `chinesechess/docs/mcts_sims_scaling.md` §4 记录过的形状 (随机 rollout 85% 回和棋 = 常数)。
    */
    if (vCount > 0) {
        const double vm = vSum / (double)vCount;
        const double var = std::max(0.0, vSumSq / (double)vCount - vm * vm);
        std::printf("\n  价值头塌平监控: V(s) 均值 %+.4f, 标准差 %.4f (n=%d)；"
                    "标准差 ≈0 = 塌平\n", vm, std::sqrt(var), vCount);
    }

    /* ---- 判读 (只在最大预算那一档 + 权重载入成功时给结论) ---- */
    const Bucket &last = buckets[(std::size_t)(g_cfg.simCount - 1)];
    const double nLast = (last.seatsTotal > 0) ? (double)last.seatsTotal : 1.0;
    const double rho0 = (last.seats > 0) ? last.rho0 / (double)last.seats : 0.0;
    const double rho1 = (last.seats > 0) ? last.rho1 / (double)last.seats : 0.0;
    const double t1a0 = 100.0 * (double)last.top1_0 / nLast;
    const double t1a1 = 100.0 * (double)last.top1_1 / nLast;
    const double netSame = 100.0 * (double)last.netSame / nLast;
    const int    degenPct = (int)std::lround(100.0 * last.degen / nLast);

    std::printf("\n=== 判读 (最大预算 %d 次模拟) ===\n", g_cfg.sims[g_cfg.simCount - 1]);
    std::printf("  ρ(A0,Q) = %+.3f   ρ(A1,Q) = %+.3f   top-1 A0 = %.1f%%   top-1 A1 = %.1f%%\n",
                rho0, rho1, t1a0, t1a1);
    if (degenPct >= 50) {
        std::printf("  **退化警告**: %.0f%% 的根孩子 |Q| < 1e-3 —— 搜索没有区分度,"
                    " 这批秩相关不能当结论 (先查叶子值/预算)。\n", 100.0 * last.degen / nLast);
    }
    if (!ok) {
        std::printf("  **权重没载入**: 只打印读数, 不做判读 (这组数字是随机权重)。\n");
    } else if (rho1 <= 0.5 && t1a1 <= 40.0) {
        std::printf("  判定: **一步展开严重不足** (ρ ≤ 0.5 且 top-1 ≤ 40%%) ⇒ 遗憾头有真实信息空间,"
                    " 进 T2 (根选点 RM) / T3 (训练期辅助头)。\n");
    } else if (rho1 >= 0.8 && t1a1 >= 60.0) {
        std::printf("  判定: **一步展开已解释大部分搜索 Q** (ρ ≥ 0.8 且 top-1 ≥ 60%%) ⇒"
                    " 遗憾头能补的上界很小, 三头方案的理论基础不成立 (No-Go, 停)。\n");
    } else {
        std::printf("  判定: **inconclusive** (两条阈值都不满足) —— 需要更多局面/多份权重"
                    " (例如再跑一次 --load=weights/ppomcts_mlp_cot_agent --backbone=mlp)。\n");
    }
    std::printf("  旁证 (rl_rgsc.opt 的监控清单): 网络首选 == 搜索首选 %.1f%%"
                " (>90%% = 搜索没帮上忙)\n", netSame);
    std::printf("  总耗时: %.1f s (%.1f 个局面/秒)\n", elapsed,
                (double)positionsDone / std::max(1e-9, elapsed));
    std::printf("\n说明: 预算很小时每个孩子只被访问 1 次 ⇒ Q 恰好等于该孩子的叶子值, ρ 接近 1\n"
                "      是**恒等式**而不是发现; 判据请只看最大预算那一行。\n");
    return 0;
}
