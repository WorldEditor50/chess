/*
 * bench_teacher_gap_main.cpp — 老师-学生差距探针 (AlphaXiang 的失败挖掘 filter, 不进 ctest)
 * ============================================================================
 *
 * 为什么需要它 (本轮的口径缺口):
 *
 *   仓库里已经有两个"策略侧"的代理指标 —— `bench_policy_agreement` 量的是
 *   "PPO+MCTS 的**选点**与 ABAgent 一致率" (实测 22~35%), `bench_value_rank` 量的是
 *   critic 的秩相关。它们都回答不了 AlphaXiang 那条闭环里**最关键的一个问题**:
 *
 *       老师的首选着法, 到底是在学生的**先验 top-K 之外**(= 知识缺口, 可以用标签补),
 *       还是**在先验 top-K 之内、被搜索推掉了**(= 搜索/估值问题, 标签补不了)?
 *
 *   这两个诊断指向完全不同的修法:
 *     * 真·知识缺口 (先验没有, 搜索也没选中) -> 换**更强的老师打标签** + 过滤式蒸馏
 *       (= AlphaXiang 的 closed loop: 3200 自对弈 -> 输家局面 -> 老师首选不在模型
 *        top-3 的那些留下来 -> d20 打标签 -> 只训策略切片 -> 闸门决定是否晋级);
 *     * 先验有、搜索推掉 (search-only miss) -> 修叶子估值 / PUCT / 搜索结构, 与标签无关。
 *
 *   本实现的 filter 判据逐条抄自 `E:\home\github\AlphaXiang`
 *   (`PROJECT_BRIEF_selfplay_d20_failure_loop.md` 的 §Settled design knobs:
 *    "d20 best move ∉ model top-3 (at 12800-MCTS) → real knowledge gap, keep"),
 *   只是把那里的 Pikafish d20 换成**本仓库现成的 ABAgent 深度 D** ——
 *   全仓没有 FEN 接口, 接外部引擎要先写局面交换桥 (`bench_ppo_distill` 的文件头已记)。
 *   ABAgent 是本仓库**唯一**已被证明强于当前 agent 的对手 (ab-3 只拿 34.2% /
 *   ab-4 只拿 11.7%, 且 ab-4 每步墙钟与 agent 相当), 所以它是最便宜的老师。
 *
 * 量什么 (每个局面四个数):
 *   1. 老师的首选着法 aT (`ABAgent::getBestMove(color, depth)`) 与根分值;
 *   2. 学生的**先验**分布 (`RL::PPO::action`, 合法集上归一 -> 与搜索用的先验同一口径)
 *      里 aT 的名次 -> hit@1 / hit@3 / hit@5;
 *   3. 学生的**搜索**访问分布 (`visitDistribution`, 与训练标签同一个量) 里 aT 的名次
 *      -> hit@1 / hit@3;
 *   4. 交叉表四格 (先验top3 × 搜索top1) -> 其中 "先验未中 & 搜索未中" 那一格就是
 *      **AlphaXiang filter 会留下的样本**, 它的份数 = 这条闭环的**产出率**。
 *
 * ⚠ 口径边界 (必须与读数一起报):
 *   * 老师的着法本身是**深度 D 的下界估计**: `ABAgent` 的根循环是"保持当前最好"的窗口
 *     写法 (见 abagent.h 的 getLastScore 说明)。深度 4 在"双方都是 4 层"的口径里强于本
 *     agent, 但**不等于**最优着法 —— 所以"先验未中"是"与老师的差", 不是"错着"。
 *     `--depth=5` 可复核 (代价 7×, 见 agent_training_flow_2026_12.md §2)。
 *   * 先验的 top-K 只在**合法着法**上排名 (与搜索/R1 的稀疏口径一致)。
 *   * 搜索那一栏用的是**选中老师着法与否** (top-1)。访问分布的 top-3 不是"搜索会走哪
 *     一手", 它只是"搜索认为哪几手好"; top-1 才对应 `selectMove` 的实际输出
 *     (temp=0 -> 访问数 argmax, 见 pickRootChildByVisits)。
 *   * 局面集 = 随机开局 N 手 (与 bench_policy_agreement 同一造法, 同一 seed 下同一批),
 *     所以两把尺子的读数可以对照读。**不是**自对弈/输家局面集 —— AlphaXiang 用的是
 *     "输家局面" (= 自己真的会走到的分布), 那是下一步 (见文档 §待决策点)。
 *
 * 用法:
 *   bench_teacher_gap [--positions=200] [--sims=200] [--depth=4] [--opening=6]
 *                     [--seed=20240901] [--load=PREFIX] [--backbone=mlp]
 *                     [--cpuct=0.7] [--hand-blend=1.0] [--verbose=0]
 *
 * 复跑 (与 bench_policy_agreement 同局面集):
 *   bench_teacher_gap --positions=200 --sims=80 --depth=4 --load=weights/ppomcts_mlp_agent.dat
 *                     --backbone=mlp --cpuct=0.7 --hand-blend=1.0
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
#include "ppomcts_agent.h"
#include "rl/util.hpp"

namespace {

int      g_positions = 200;
int      g_sims = 200;
int      g_depth = 4;
int      g_opening = 6;
unsigned g_seed = 20240901u;
std::string g_loadPrefix;
std::string g_backbone;
float    g_cpuct = 0.7f;
float    g_handBlend = 1.0f;   /* 界面口径 (2026-12 起 leafHandBlend=1.0) */
int      g_topK = 3;           /* filter 的 K (AlphaXiang 用 3) */
bool     g_verbose = false;
/*
   [2026-12 A6] **老师强度的自证**: `--depth2=D2` (默认 0 = 关) 再跑一个更深的老师,
   量两件事 ——
     (a) **老师之间一致吗**: d4 与 d5 的首选着法相同率 = "这批标签有多确定"的直接读数;
     (b) 两档各自的知识缺口率 (老师越强缺口率一般越高 —— 那正是"d4 找不到的着法")。
   为什么必须有: AlphaXiang 把 `root_depth >= 20 and child_depth >= 20` **写死进 runner
   且不可用环境变量下调** (`V128_FULLBLOOD_D20_DATA_SCALING.md:71-77`), 并用
   depth4 → depth10 验证过"老师不够强 ⇒ 读数失真" (37.5% → 50.0%,
   `V14V_TOPK_VERIFIER.md:224-230`); 还有一条"depth-7 判出的 blunder 在 depth-12 下
   缩到 102cp / 40cp" (`v13_failure_analysis.md:95-103`)。
   代价: d5 ≈ 1065 ms/局面 (d4 ≈ 200 ms) ⇒ 只在"给老师打分"时开。
*/
int      g_depth2 = 0;
/*
   [2026-12 B1] 训练标签的亮度旋钮 (= `PPOMCTSAgent::targetTemperature`):
   1.0 = 原口径 (逐位不变); <1 更尖 (集中到访问最多的着法), >1 更平。
   本工具的访问份额那一栏可以直接看它的效果 (锐化 ⇒ 老师着法上的平均份额上升,
   而**名次类读数不变** —— 那是预期的: 单调变换不改次序)。
*/
float    g_targetTemp = 1.0f;

double nowMs()
{
    using clock = std::chrono::steady_clock;
    return (double)std::chrono::duration_cast<std::chrono::nanoseconds>(
               clock::now().time_since_epoch()).count() / 1e6;
}

/* 与 bench_policy_agreement 同一个造局面法: 随机走 opening 手, 与权重无关 */
void makePosition(int index, Chess &out)
{
    out.reset();
    out.sideToMove = Stone::COLOR_RED;
    std::mt19937 rng((unsigned)(g_seed + (unsigned)index * 7919u));
    for (int i = 0; i < g_opening; i++) {
        std::vector<Step *> legal;
        out.sample(out.sideToMove, legal);
        if (legal.empty()) break;
        std::uniform_int_distribution<std::size_t> pick(0, legal.size() - 1);
        Step chosen(*legal[pick(rng)]);
        Steps::instance().put(legal);
        double dummy = 0.0;
        out.moveForward(&chosen, dummy);
    }
}

/* 名次 = 比它大的个数 + 1 (并列按**乐观**口径: 只要概率不小于第 K 大就算命中) */
int rankIn(const std::vector<float> &prob, std::size_t at)
{
    const float p = prob[at];
    int better = 0;
    for (std::size_t i = 0; i < prob.size(); i++) {
        if (prob[i] > p) { better++; }
    }
    return better + 1;
}

double pct(long long num, long long den)
{
    return (den > 0) ? (100.0 * (double)num / (double)den) : 0.0;
}

/* 二项标准误 (百分点) */
double pctSe(long long num, long long den)
{
    if (den <= 0) { return 0.0; }
    const double p = (double)num / (double)den;
    return 100.0 * std::sqrt(p * (1.0 - p) / (double)den);
}

} // namespace

int main(int argc, char *argv[])
{
    setvbuf(stdout, NULL, _IONBF, 0);
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        const std::size_t eq = a.find('=');
        const std::string k = (eq == std::string::npos) ? a : a.substr(0, eq);
        const std::string v = (eq == std::string::npos) ? std::string() : a.substr(eq + 1);
        if (k == "--positions")     { g_positions = std::atoi(v.c_str()); }
        else if (k == "--sims")     { g_sims = std::atoi(v.c_str()); }
        else if (k == "--depth")    { g_depth = std::atoi(v.c_str()); }
        else if (k == "--opening")  { g_opening = std::atoi(v.c_str()); }
        else if (k == "--seed")     { g_seed = (unsigned)strtoul(v.c_str(), nullptr, 10); }
        else if (k == "--load")     { g_loadPrefix = v; }
        else if (k == "--backbone") { g_backbone = v; }
        else if (k == "--cpuct")    { g_cpuct = (float)atof(v.c_str()); }
        else if (k == "--hand-blend") { g_handBlend = (float)atof(v.c_str()); }
        else if (k == "--topk")     { g_topK = std::atoi(v.c_str()); }
        else if (k == "--depth2")   { g_depth2 = std::atoi(v.c_str()); }
        else if (k == "--target-temp") { g_targetTemp = (float)atof(v.c_str()); }
        else if (k == "--verbose")  { g_verbose = (std::atoi(v.c_str()) != 0); }
        else { std::fprintf(stderr, "未知参数: %s\n", a.c_str()); return 2; }
    }
    if (g_topK < 1) { g_topK = 1; }

    std::printf("=== 老师-学生差距探针 (AlphaXiang filter: 老师首选是否在模型 top-%d 之外) ===\n",
                g_topK);
    std::printf("局面     : %d 个 (随机开局 %d 手, seed=%u; 局面集与权重无关)\n",
                g_positions, g_opening, g_seed);
    std::printf("学生     : 每步 %d 模拟, c_puct=%.3f, 标签温度 T=%.3f, 叶子手工混入 b=%.2f\n",
                g_sims, g_cpuct, g_targetTemp, g_handBlend);
    std::printf("老师     : ABAgent 深度 %d (根分值 = 黑方视角下界估计, 见 abagent.h)\n", g_depth);
    if (g_depth2 > 0) {
        std::printf("老师自证 : 另有 AB 深度 %d 作对照 (量「两位老师一致率」+ 各自的缺口率)\n",
                    g_depth2);
    }

    /* 先播种再构造 agent: 未 --load 时权重是随机的, RL::Random 线程本地, 不播种不可复现 */
    RL::Random::setSeed(g_seed);

    Chess envPpo, envAb;
    envPpo.reset();
    envAb.reset();

    RL::PPO::Backbone backbone = RL::PPO::Backbone::TbExperts;
    if (!g_backbone.empty()) {
        if (!RL::PPO::parseBackbone(g_backbone.c_str(), backbone)) {
            std::fprintf(stderr, "未知骨干: %s (可用名见 RL::PPO::backboneKey)\n",
                         g_backbone.c_str());
            return 2;
        }
    }

    PPOMCTSAgent ppo(envPpo, 64, 0.99f, 0.001f, g_cpuct, 64, 0.1f, true, backbone);
    ppo.replayBatchSize = 0;          /* 只做决策, 不学习 */
    ppo.leafHandBlend = g_handBlend;  /* 与界面/台架同口径的叶子估值 */
    ppo.targetTemperature = g_targetTemp;   /* [2026-12 B1] 标签亮度 (默认 1.0 = 逐位不变) */
    if (!g_loadPrefix.empty()) {
        const bool ok = ppo.loadModel(g_loadPrefix);
        std::printf("权重     : %s -> %s\n", g_loadPrefix.c_str(),
                    ok ? "载入成功" : "**载入失败**, 用随机初始权重");
    } else {
        std::printf("权重     : 未载入 (随机初始化)\n");
    }
    std::printf("叶子口径 : leafHandBlend=%.2f (1.0 = 纯手工评估 %s, 0 = 纯 critic)\n",
                ppo.leafHandBlend,
                ppo.leafHandPositional ? "evaluatePositional()" : "evaluate()");
    ABAgent ab(envAb, g_depth);
    /* [2026-12 A6] 第二个(更深的)老师: 只用来给老师打分, 独立棋盘免得互相干扰 */
    Chess envAb2;
    envAb2.reset();
    ABAgent *ab2 = (g_depth2 > 0) ? new ABAgent(envAb2, g_depth2) : nullptr;

    long long n = 0;                 /* 有效局面数 (四个读数共用同一个分母) */
    long long priorHit1 = 0, priorHitK = 0, priorHit5 = 0;
    long long searchHit1 = 0, searchTopK = 0;
    long long teacherMissing = 0;    /* 老师的着法不在合法集里 (老师返回的 Step 非法) */
    /* 交叉表: 行 = 先验 top-K 命中?, 列 = 搜索 top-1 命中? */
    long long cellHitHit = 0, cellHitMiss = 0, cellMissHit = 0, cellMissMiss = 0;
    double priorProbSum = 0.0, visitProbSum = 0.0;   /* 老师着法上的平均份额 */
    double priorMs = 0.0, searchMs = 0.0, abMs = 0.0;
    /* [2026-12 A6] 老师自证的累计: 两位老师的首选是否相同 / 深老师的缺口 */
    long long tea2N = 0, tea2Same = 0, tea2MissK = 0;
    double ab2Ms = 0.0;

    for (int i = 0; i < g_positions; i++) {
        Chess pos;
        makePosition(i, pos);
        const int color = pos.sideToMove;

        std::vector<Step *> legal;
        pos.sample(color, legal);
        if (legal.empty()) { continue; }
        const std::size_t nLegal = legal.size();
        /* 合法着法的动作下标 (**必须在 Steps::put 之前**算 —— put 之后 Step* 会被复用) */
        std::vector<int> legalIdx;
        legalIdx.reserve(nLegal);
        for (std::size_t k = 0; k < nLegal; k++) {
            legalIdx.push_back(ppo.stepToActionIdx(*legal[k], color));
        }
        Steps::instance().put(legal);

        /* ---- 1) 老师: 首选着法 + 根分值 ---- */
        envAb = pos;
        const double tab0 = nowMs();
        const Step abMove = ab.getBestMove(color, g_depth);
        abMs += nowMs() - tab0;
        if (!abMove.valid) { continue; }
        const int aT = ppo.stepToActionIdx(abMove, color);
        bool aTLegal = false;
        for (std::size_t k = 0; k < legalIdx.size(); k++) {
            if (legalIdx[k] == aT) { aTLegal = true; break; }
        }
        if (!aTLegal) { teacherMissing++; continue; }

        /*
           [2026-12 A6] 第二位(更深)老师的首选 —— 只用来看"这批标签有多确定":
           `tea2Same` = 两位老师选同一手; `tea2MissK` = 学生先验里没有深老师的着法
           (即"深老师找出的缺口", 与主读数的缺口率对照)。
        */
        int aT2 = -1;
        if (ab2 != nullptr) {
            envAb2 = pos;
            const double tab2 = nowMs();
            const Step abMove2 = ab2->getBestMove(color, g_depth2);
            ab2Ms += nowMs() - tab2;
            if (abMove2.valid) {
                aT2 = ppo.stepToActionIdx(abMove2, color);
                for (std::size_t k = 0; k < legalIdx.size(); k++) {
                    if (legalIdx[k] == aT2) { tea2N++; break; }
                }
                if (aT2 == aT) { tea2Same++; }
            }
        }

        /* ---- 2) 学生的先验 (只在合法集上排名; 稀疏口径 = 合法集上归一) ---- */
        envPpo = pos;
        std::vector<float> priorOnLegal(legalIdx.size(), 0.0f);
        const double tp0 = nowMs();
        {
            RL::Tensor zState((std::size_t)PPOMCTSAgent::STATE_DIM, 1);
            zState.fill(0.0f);
            ppo.encodeState(zState);
            const RL::Tensor zPolicy = ppo.ppo.action(zState);   /* 深拷贝 */
            double z = 0.0;
            for (std::size_t k = 0; k < legalIdx.size(); k++) {
                const int a = legalIdx[k];
                if (a >= 0 && a < PPOMCTSAgent::ACTION_DIM) {
                    priorOnLegal[k] = zPolicy[(std::size_t)a];
                    z += (double)priorOnLegal[k];
                }
            }
            if (!(z > 1e-12)) { continue; }
            const float inv = (float)(1.0 / z);
            for (std::size_t k = 0; k < priorOnLegal.size(); k++) { priorOnLegal[k] *= inv; }
        }
        priorMs += nowMs() - tp0;
        /* 老师着法在**合法集**里的位置 (= 名次的分母; 与搜索/R1 的稀疏口径一致) */
        std::size_t atLegal = legalIdx.size();
        for (std::size_t k = 0; k < legalIdx.size(); k++) {
            if (legalIdx[k] == aT) { atLegal = k; break; }
        }
        const int pRank = rankIn(priorOnLegal, atLegal);
        const float pT = priorOnLegal[atLegal];
        priorProbSum += (double)pT;
        /* [2026-12 A6] 深老师的着法在先验里有没有 (同一份先验, 同一条判据) */
        if (aT2 >= 0) {
            for (std::size_t k = 0; k < legalIdx.size(); k++) {
                if (legalIdx[k] == aT2) {
                    if (rankIn(priorOnLegal, k) > g_topK) { tea2MissK++; }
                    break;
                }
            }
        }

        /* ---- 3) 学生的搜索: 访问分布 (与训练标签同一口径) ---- */
        envPpo = pos;                       /* 老师那一轮用了 envAb, 不干扰 envPpo */
        const double ts0 = nowMs();
        const Step ppoMove = ppo.selectMove(color, g_sims, 0.0f);
        searchMs += nowMs() - ts0;
        RL::Tensor visits((std::size_t)PPOMCTSAgent::ACTION_DIM, 1);
        bool haveVisits = false;
        if (ppoMove.valid) {
            haveVisits = ppo.visitDistribution(ppo.currentRoot(), visits);
        }
        if (!haveVisits) {
            continue;                       /* 搜索没给出分布 -> 这个局面不计入分母 */
        }
        std::vector<float> visitOnLegal(legalIdx.size(), 0.0f);
        for (std::size_t k = 0; k < legalIdx.size(); k++) {
            const int a = legalIdx[k];
            if (a >= 0 && a < PPOMCTSAgent::ACTION_DIM) {
                visitOnLegal[k] = visits[(std::size_t)a];
            }
        }
        const int sRank = rankIn(visitOnLegal, atLegal);
        const float vT = visitOnLegal[atLegal];
        visitProbSum += (double)vT;

        n++;
        const bool pInK = (pRank <= g_topK);
        const bool sTop1 = (sRank == 1);
        if (pRank <= 1)  { priorHit1++; }
        if (pInK)        { priorHitK++; }
        if (pRank <= 5)  { priorHit5++; }
        if (sTop1)       { searchHit1++; }
        if (sRank <= g_topK) { searchTopK++; }
        if (pInK && sTop1)      { cellHitHit++; }
        else if (pInK)          { cellHitMiss++; }
        else if (sTop1)         { cellMissHit++; }
        else                    { cellMissMiss++; }

        if (g_verbose) {
            std::printf("  #%3d 合法%2llu  先验名次 %3d (p=%.4f)  搜索名次 %3d (v=%.4f)"
                        "  AB分 %+7.2f  %s\n",
                        i, (unsigned long long)nLegal, pRank, (double)pT,
                        sRank, (double)vT, ab.getLastScore(),
                        pInK ? "" : (sTop1 ? "先验缺/搜索补" : "真缺口"));
        }
    }

    if (n == 0) {
        std::printf("\n**没有可比对的局面**\n");
        return 1;
    }

    std::printf("\n--- 先验 (策略头, 合法集上归一) 里老师首选的名次 ---\n");
    std::printf("  top-1 命中 : %5.1f%%  (SE %.1f)   [%lld/%lld]\n",
                pct(priorHit1, n), pctSe(priorHit1, n), priorHit1, n);
    std::printf("  top-%d 命中 : %5.1f%%  (SE %.1f)   [%lld/%lld]   <- filter 的反面\n",
                g_topK, pct(priorHitK, n), pctSe(priorHitK, n), priorHitK, n);
    std::printf("  top-5 命中 : %5.1f%%  (SE %.1f)   [%lld/%lld]\n",
                pct(priorHit5, n), pctSe(priorHit5, n), priorHit5, n);
    std::printf("  老师着法上的平均先验份额 : %.4f\n", priorProbSum / (double)n);

    std::printf("\n--- 搜索 (MCTS 访问分布) 里老师首选的名次 ---\n");
    std::printf("  top-1 命中 : %5.1f%%  (SE %.1f)   [%lld/%lld]   <- 这就是"
                " `bench_policy_agreement` 那一栏\n",
                pct(searchHit1, n), pctSe(searchHit1, n), searchHit1, n);
    std::printf("  top-%d 命中 : %5.1f%%  (SE %.1f)   [%lld/%lld]\n",
                g_topK, pct(searchTopK, n), pctSe(searchTopK, n), searchTopK, n);
    std::printf("  老师着法上的平均访问份额 : %.4f\n", visitProbSum / (double)n);

    /*
       [2026-12 A6] **老师强度的自证**。判读:
         * 一致率高 ⇒ 这批标签对"老师深度"不敏感, 用便宜的那个老师是可以的;
         * 一致率低 ⇒ 有一大块读数只是"两个深度各有各的看法", 那些位置当标签是噪声;
         * 深老师的缺口率更高是**正常**的 (它找到了浅老师找不到的着法) —— 所以
           主读数 (浅老师) 的缺口率是**下界**, 不是上界。
    */
    if (ab2 != nullptr && tea2N > 0) {
        std::printf("\n--- 老师自证 (AB 深度 %d vs 深度 %d) ---\n", g_depth, g_depth2);
        std::printf("  两位老师首选一致率 : %5.1f%%  (SE %.1f)  [%lld/%lld]\n",
                    pct(tea2Same, tea2N), pctSe(tea2Same, tea2N), tea2Same, tea2N);
        std::printf("  深老师的真缺口率   : %5.1f%%  (SE %.1f)  [%lld/%lld]"
                    "   (主读数是浅老师的 %.1f%%)\n",
                    pct(tea2MissK, tea2N), pctSe(tea2MissK, tea2N), tea2MissK, tea2N,
                    pct(cellMissMiss, n));
        if (pct(tea2Same, tea2N) < 70.0) {
            std::printf("  判读 : 一致率 < 70%% ⇒ 不少「缺口」只是两位老师的分歧 ⇒"
                        " 给它们打标签之前先用更深的老师复核\n");
        } else {
            std::printf("  判读 : 一致率 >= 70%% ⇒ 标签对老师深度不敏感, 可以先用便宜的那个\n");
        }
        std::printf("  耗时 : AB 深度 %d %.1f ms/局面\n", g_depth2, ab2Ms / (double)tea2N);
    }

    std::printf("\n--- 交叉表 (行 = 先验 top-%d, 列 = 搜索 top-1) ---\n", g_topK);
    std::printf("              搜索命中      搜索未中\n");
    std::printf("  先验命中 %10.1f%%  %10.1f%%\n",
                pct(cellHitHit, n), pct(cellHitMiss, n));
    std::printf("  先验未中 %10.1f%%  %10.1f%%\n",
                pct(cellMissHit, n), pct(cellMissMiss, n));
    std::printf("\n  读出:\n");
    std::printf("    * **真知识缺口** (先验未中 & 搜索也未中) = %5.1f%%  [%lld/%lld]\n",
                pct(cellMissMiss, n), cellMissMiss, n);
    std::printf("      -> 这一格就是 AlphaXiang 那条闭环的 filter 会留下来的样本;\n"
                "         它的份数 = 换更强老师打标签的**产出率**。\n");
    std::printf("    * 搜索能补上的缺口 (先验未中 & 搜索命中) = %5.1f%%  [%lld/%lld]\n",
                pct(cellMissHit, n), cellMissHit, n);
    std::printf("      -> 标签补不了; 它们已经靠搜索修好了。\n");
    std::printf("    * 搜索把老师的着法推掉了 (先验命中 & 搜索未中) = %5.1f%%  [%lld/%lld]\n",
                pct(cellHitMiss, n), cellHitMiss, n);
    std::printf("      -> 这一格指向**叶子估值 / PUCT / 搜索结构**, 与标签无关。\n");
    if (teacherMissing > 0) {
        std::printf("  ⚠ 老师的着法不在合法集里: %lld 例 (已排除, 不计入分母)\n", teacherMissing);
    }

    std::printf("\n--- 耗时 ---\n");
    std::printf("  AB(深度 %d) %.1f ms/局面, 先验前向 %.1f ms/局面, 搜索 %d 模拟 %.1f ms/局面\n",
                g_depth, abMs / (double)n, priorMs / (double)n, g_sims,
                searchMs / (double)n);

    std::printf("\n说明: 这是**诊断读数**, 不是棋力; 它只回答"
                "\"该换老师打标签, 还是该修搜索\"。结论仍要用配对对局定。\n");
    return 0;
}
