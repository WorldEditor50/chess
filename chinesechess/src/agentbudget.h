#ifndef AGENTBUDGET_H
#define AGENTBUDGET_H

/*
 * ============================================================================
 *  AgentBudget —— 界面给各 agent 的**每步预算**（单一来源，2026-11 O14）
 * ============================================================================
 *
 * 为什么要单独一个头文件（原来这些字面量住在 `chessboard.cpp` 的 file-static 区）：
 *
 *   1. **同一个数被抄了三处**：`chessboard.cpp` 的常量、agent 自己的默认值
 *      （`MCTS::getBestMove()` 里硬编码 800）、以及**自检面板上印出来的字符串**
 *      （`MCTS::selfCheckReport()` 把 "MCTS_SIMS = 800" 当文字写死）。
 *      改了界面预算，面板读数不会跟着变 —— 本工程把这种现象叫"假状态文字"，
 *      已经在别处修过好几回（AB 自检面板曾经印 "AB_DEPTH = 4" 而实际跑的是 L2）。
 *
 *   2. **agent 层不该依赖界面层**：`src/rl/` 是纯 C++，`src/*agent*` 也不该 include
 *      `chessboard.h`（那是 Qt 控件）。所以"预算只有一个来源"这件事必须落在一个
 *      谁都能 include 的**无依赖**头文件里。
 *
 *  用法约定：
 *   * 界面侧：`chessboard.cpp` 里那些 `static constexpr` 现在**一律指向这里**
 *     （名字不变，所以调用点一行都不用改）；
 *   * agent 侧：需要"没有显式传预算时"的默认值时读这里，不要在实现里写字面量；
 *   * 面板/日志：印出来的数必须是这里读到的值，不许再抄字符串。
 *
 *  ⚠ 这不是"配置系统"。它只回答"界面默认给多少"这一个问题；真正的预算是构造
 *    参数/调用参数（`selectMove(color, sims, temp)`、`EVABAgent(..., depth, ms)`），
 *    所以 bench / train 工具仍然可以给任何预算，不受这里影响。
 * ============================================================================
 */
namespace AgentBudget {

/* ---- 纯搜索 agent ---- */
constexpr int kAbDepth = 4;         /* Alpha-Beta 深度档 (界面 "Alpha-Beta Pruning") */
constexpr int kAbL1Depth = 1;       /* 三档弱等级 = 同一套搜索的三个深度 */
constexpr int kAbL2Depth = 2;
constexpr int kAbL3Depth = 3;
constexpr int kMctsSims = 800;      /* MCTS 每次决策的模拟次数 */

/* ---- PPO+MCTS (四条骨干各有一个预算: 每模拟代价差一个量级) ---- */
constexpr int kPpoSims = 1600;      /* seq 骨干 (现役主力) */
constexpr int kPpoTokMoeSims = 1400;
/*
   [2026-12-26] token-MoE 家族的 CoT **完整档** (复核 + 候选带宽 4) 主搜索预算:
   按"总模拟 ≈1750"反算 (与 1400 那一格同一口径 —— 1400 + 2×175 = 1750):
       1273 (主搜索) + 159 (复核 S/8) + 318 (候选带 2×S/8) = 1750   (1273 × 1.375 ≈ 1750)
   为什么保持总模拟不变: 档位只是**怎么花**同样多的模拟, 不是"多送模拟" ——
   换档位时总数对齐, 两档之间才可比 (与 MLP+思维链 1160/1280 那对数是同一套算术)。
*/
constexpr int kPpoTokMoeFullTierSims = 1273;
constexpr int kPpoSeqMlpSims = 1600;
constexpr int kPpoSeqPlainSims = 1600;
constexpr int kPpoConvSims = 1600;
/*
   [2026-11 O17] actor/critic **共享 trunk** 的 token-MoE。

   为什么可以给得比 tok-moe (1400) 多: 它的每模拟骨干前向是 tok-moe 的**一半**
   (一次前向同时出策略与价值, 见 `SharedTrunkNet::evalLeaf`) ⇒ 墙钟上 2000 次
   约等于 tok-moe 的 1400 次。这一档的**意义**是"同墙钟比深度", 而不是"同模拟
   比棋力" —— 要拿它跟 tok-moe 做**等预算**对照, 必须把这个数改回 1400
   (`test_shared_trunk` 里两条臂都是显式传预算的, 不受这里影响)。
   ⚠ 2000 是**推算** (1400 × 2 / 1.4, 1.4 是我留的余量), 不是卡表量出来的;
     第一次正式评测前应当用 `test_ppomcts` 的计时一节实测一次再说。
*/
constexpr int kPpoTokMoeSharedSims = 2000;

/* ---- EVAB: 迭代加深的深度上限 + 墙钟上限 ---- */
constexpr int kEvabDepth = 6;
constexpr long long kEvabBudgetMs = 800;

/* ---- SAC+AZ 三支 ---- */
constexpr int kSacazSims = 256;
constexpr int kSacazMoeSims = 40;
constexpr int kSacazMoeMlpSims = 256;

/* ---- DQN 系 ---- */
constexpr int kDqnmctsSims = 200;   /* DQN+MCTS 的"迭代次数" */
constexpr int kDqnmctsMoeSims = 120;   /* 代码里的实际值 (README 写的 40 已过期, 见 O14 记录) */
constexpr int kDqnabNodes = 256;

} // namespace AgentBudget

#endif // AGENTBUDGET_H
