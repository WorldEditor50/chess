/*
 * test/gui_seq_wiring_main.cpp - 钉住「界面那一支的专家**真的是**序列 Transformer」
 * ============================================================================
 *
 * 为什么需要这个测试 (它是 2026-10-16 一次**真实事故**的回归测试):
 *   `CMakeLists.txt` 用四个宏把界面里的四支 agent 的专家换成序列 Transformer:
 *     SACAZ_MOE_EXPERT_SEQ / SACAZ_LEGACY_MOE_EXPERT_SEQ /
 *     DQNMCTS_MOE_EXPERT_SEQ / DQNAB_MOE_EXPERT_SEQ
 *   但那些宏原先只加在 `chess` **自己的源文件**上 (APP_SOURCES = main / mainwindow / …),
 *   而真正**建 agent** 的 `chessboard.cpp` 与四个 agent 的 .cpp 全在 `CHESS_CORE` 里 ——
 *   它们不是 chess 的源文件 ⇒ 宏**从来没有到达建 agent 的那几个 TU**。
 *   后果 (静默、不报错、读数也看不出来): 下拉框上的字是"稀疏MoE+序列专家"
 *   (那几个字在 mainwindow.cpp 里, 它吃到了宏), 实际建出来的却是 **TB 专家**;
 *   `chessboard.cpp` 里 `a->legacyHashAction = true` 那一行同样被整段编掉。
 *   修法: 游戏层编两份 —— `CHESS_CORE`(不带宏, 给 test / bench 各目标) 与
 *   `CHESS_CORE_SEQ`(带宏, 只给界面 `chess`)。见 CMakeLists 里 CHESS_CORE_SEQ 那一段。
 *   ⚠ 四个宏在 `CHESS_CORE_SEQ` 上是 **PUBLIC**: 不只是库本身, 每一个 include
 *     这些 agent 头文件的 TU (界面自己的源文件、本测试) 都必须看到**同一套宏** ——
 *     否则 `STATE_DIM` 这样的编译期成员会在两个 TU 里取到不同的值, 那是 ODR 违反
 *     (本测试第一版就是这么炸的: 库带宏、测试不带宏 ⇒ static_assert 当场红)。
 *
 * 本测试**链 `CHESS_CORE_SEQ`**, 于是它断言的是"界面那一份"的结构。三条独立的证据:
 *
 *   [1] **编译期**: `stateDim()` 是开关的直接后果 (对齐表示 19x90 = 1710);
 *       不带宏时 DQNMCTS 是 1263、SACAZ_MOE 是 1263 ⇒ 静态断言会当场编译失败;
 *   [2] **权重前缀**: 序列专家那一支的前缀里必须带 `seq` —— 它与 TB 那一份
 *       **绝不能互相载入** (前缀是这条纪律唯一的执行点);
 *   [3] **结构 (参数量)**: TB 专家的主干是 28.8 M 级, 序列专家是 0.46 M 级 ——
 *       差 60 倍, 所以"到底是哪一种专家"可以用 `trunkParamCount()` 直接量出来,
 *       不依赖字符串、也不依赖报告里的措辞。
 *
 * 另外两条把**运行时旋钮**钉住 (超参搜索要用它们):
 *   [4] `expertHidden` (token 宽) 真的改变结构: 32 < 64 < 128 的参数严格递增;
 *   [5] 不传该参数时 == 传默认值 (MOE_SEQ_TOKDIM) ⇒ 既有调用点的结构一位不变。
 *
 * 用法:  cmake --build <build> --target test_gui_seq_wiring && <build>/test_gui_seq_wiring
 * 口径:  它**不测棋力**, 只测接线。界面上真正"跑起来是什么"还要求一次 UI 级运行
 *        (本测试所在的那一层没有 GUI)。
 */
#include <cstdio>
#include <cstring>
#include <cmath>
#include <string>

#include "chess.h"
#include "chessboard.h"          /* [2026-11 O13] 只为取 ChessBoard::agentDisplayNameOf() */
#include "dqnabagent.h"
#include "dqnmctsmoetbagent.h"
#include "sacazmoetbagent.h"

/* ============================================================================
 *  [1] 编译期: 表示维数 (开关的直接后果)
 * ============================================================================ */
static_assert(SACAZMoETbAgent::STATE_DIM == 1710,
              "CHESS_CORE_SEQ 下 SACAZMoETbAgent 必须是 19x90 = 1710 的对齐表示 "
              "(SACAZ_MOE_EXPERT_SEQ=1 隐含 SACAZ_ALIGNED_REPR=1)");
static_assert(DQNMCTSMOETbAgent::STATE_DIM == 1710,
              "CHESS_CORE_SEQ 下 DQNMCTSMOETbAgent 必须是 19x90 = 1710 的对齐表示 "
              "(DQNMCTS_MOE_EXPERT_SEQ=1 隐含对齐表示; 不带宏时是 1263)");
/* DQNAB 的表示本来就恒为 19x90 (开关只换专家) —— 这一条是"它没被顺手改坏"的对照 */
static_assert(DQNABAgent::STATE_DIM == 1710, "DQNAB 的 STATE_DIM 恒为 19x90");

namespace {

int g_total = 0;
int g_fail = 0;

void check(bool ok, const char *what)
{
    g_total++;
    if (ok) {
        std::printf("[ok]   %s\n", what);
    } else {
        g_fail++;
        std::printf("[FAIL] %s\n", what);
    }
}

bool contains(const char *hay, const char *needle)
{
    return hay != nullptr && needle != nullptr && std::strstr(hay, needle) != nullptr;
}

} // namespace

int main()
{
    std::printf("=== test_gui_seq_wiring: 界面那一支 (CHESS_CORE_SEQ) 的专家接线 ===\n\n");

    /* ========================================================================
     *  [2] 权重前缀: 序列专家那一支必须自带 seq 后缀
     * ======================================================================== */
    std::printf("--- [2] 权重前缀 (序列专家与 TB 专家不能互相载入) ---\n");
    const char *sacShared = SACAZMoETbAgent::sharedWeightPrefix();
    std::printf("     SACAZMoETbAgent::sharedWeightPrefix() = %s\n", sacShared);
    std::printf("     DQNABAgent::backboneName(SparseMoeTb) = %s\n",
                DQNABAgent::backboneName(DQNABAgent::Backbone::SparseMoeTb));
    check(contains(sacShared, "seq"),
          "SACAZMoETbAgent::sharedWeightPrefix() 带 seq (序列专家那一支)");
    check(contains(DQNABAgent::backboneName(DQNABAgent::Backbone::SparseMoeTb), "序列"),
          "DQNAB 的 SparseMoeTb 支自称**序列**专家 (不是 TB 专家)");

    /* ========================================================================
     *  [3] 结构: 主干参数量差 60 倍 ⇒ 一眼能分辨是哪种专家
     * ======================================================================== */
    std::printf("\n--- [3] 结构 (主干参数量): TB 约 28.8 M / 序列约 0.46 M ---\n");
    Chess env;
    env.reset();

    /* TB 专家的阈值: 一支 DQNAB 主干在 TB 口径下是 28.77 M 级; 序列口径 < 1 M。 */
    const long long kSeqMax = 2000000LL;

    DQNABAgent dqnab(env, 64, 0.99f, 0.001f, DQNABAgent::Backbone::SparseMoeTb);
    const long long dqnabTrunk = dqnab.trunkParamCount();
    std::printf("     DQNAB  主干参数 = %lld (头 %lld)\n", dqnabTrunk, dqnab.headParamCount());
    check(dqnabTrunk > 0 && dqnabTrunk < kSeqMax,
          "DQNAB 主干是**序列专家**那一档 (TB 口径会是 28.77 M 级)");

    DQNMCTSMOETbAgent dqnmcts(env, 64, 0.99f, 0.001f, 1.0f, 1.5f);
    const long long dqnmctsTrunk = dqnmcts.trunkParamCount();
    std::printf("     DQNMCTS 骨干名 = %s\n", dqnmcts.backboneName());
    check(contains(dqnmcts.backboneName(), "序列"),
          "DQNMCTSMOETbAgent 自称**序列**专家 (骨干名里带'序列')");
    std::printf("     DQNMCTS 主干参数 = %lld (头 %lld, STATE_DIM=%d)\n",
                dqnmctsTrunk, dqnmcts.headParamCount(), DQNMCTSMOETbAgent::STATE_DIM);
    check(dqnmctsTrunk > 0 && dqnmctsTrunk < kSeqMax,
          "DQNMCTS 主干是**序列专家**那一档 (TB 口径会是 28.77 M 级)");

    SACAZMoETbAgent sac(env, 64, 0.99f, 0.001f, 1.5f, 64, 0.1f,
                        SACAZMoETbAgent::TrunkMode::Shared);
    std::printf("     SACAZ_MOE 骨干名 = %s, 参数量 = %lld\n",
                sac.backboneName(), sac.uniqueParamCount());
    check(contains(sac.backboneName(), "序列"),
          "SACAZMoETbAgent 自称**序列**专家 (骨干名里带'序列')");

    /* ========================================================================
     *  [3b] 动作输出**与 PPO 同构**: 8100 双射 (2026-10-16 用户口径)
     * ========================================================================
     * 用户口径: "sac agent 对齐 ppo agent 输出"。表示 (19×90) 上一轮已经对齐了, 这一轮
     * 对齐的是**输出空间**: 界面那一支不再打开 `legacyHashAction`, 于是
     * `stepToActionIdx` 走 `canonicalCell(from)*90 + canonicalCell(to)` —— 与
     * `PPOMCTSAgent` 同一个 8100 双射 + 同一套合法集掩码 softmax。
     *
     * 为什么用**自检报告里的那句话**当判据: 它是本工程"实际用的是哪一套编码"的唯一
     * 可读证据 (与 `stepToActionIdx` 的判据逐字同源)。直接读私有成员做不到, 而另写一条
     * "猜"的逻辑正是当年那条三目印反的原因 (只看 legacyHashAction、漏了 ALIGNED_REPR)。
     */
    std::printf("\n--- [3b] SAC+AZ-MoE 的动作输出 = 与 PPO 同一个 8100 双射 ---\n");
    {
        const std::string rep = sac.selfCheckReport();
        const bool bijective = rep.find("对齐双射 8100") != std::string::npos;
        std::printf("     自检报告里的动作口径: %s\n",
                    bijective ? "对齐双射 8100" : "(不是双射 —— 检查 legacyHashAction)");
        check(bijective,
              "SAC+AZ-MoE 的动作口径 = 对齐双射 8100 (界面口径与 PPO 同构)");
        /*
           掩码的**逐位忠实性**同时被下面这条钉住: 掩码容器从 2 x uint64 (128 位, 会
           把 i 与 i+64k 折进同一位) 换成了 `std::bitset<ACTION_DIM>`。8100 位只能
           用 8100 位装 —— 这条断言是"没退回折叠版"的第一道门 (第二道在
           test_sacaz_aligned_seq 的学习动力学断言里)。
        */
        check(SACAZMoETbAgent::ACTION_DIM == 8100,
              "SAC+AZ-MoE 的动作空间大小 == 8100 (与 PPOMCTS 同一个动作空间)");
    }

    /* ========================================================================
     *  [4] 运行时旋钮 expertHidden 真的改结构 (32 < 64 < 128)
     * ======================================================================== */
    std::printf("\n--- [4] expertHidden (token 宽) 是**活的**运行时旋钮 ---\n");
    DQNABAgent dqnab32(env, 64, 0.99f, 0.001f, DQNABAgent::Backbone::SparseMoeTb, 32);
    DQNABAgent dqnab128(env, 64, 0.99f, 0.001f, DQNABAgent::Backbone::SparseMoeTb, 128);
    std::printf("     DQNAB 主干: tokDim 32 -> %lld | 64 -> %lld | 128 -> %lld\n",
                dqnab32.trunkParamCount(), dqnabTrunk, dqnab128.trunkParamCount());
    check(dqnab32.trunkParamCount() < dqnabTrunk
              && dqnabTrunk < dqnab128.trunkParamCount(),
          "DQNAB: tokDim 32 < 64 < 128 的参数严格递增");

    DQNMCTSMOETbAgent dqnmcts32(env, 64, 0.99f, 0.001f, 1.0f, 1.5f, false, 32);
    DQNMCTSMOETbAgent dqnmcts128(env, 64, 0.99f, 0.001f, 1.0f, 1.5f, false, 128);
    std::printf("     DQNMCTS 主干: tokDim 32 -> %lld | 64 -> %lld | 128 -> %lld\n",
                dqnmcts32.trunkParamCount(), dqnmctsTrunk, dqnmcts128.trunkParamCount());
    check(dqnmcts32.trunkParamCount() < dqnmctsTrunk
              && dqnmctsTrunk < dqnmcts128.trunkParamCount(),
          "DQNMCTS: tokDim 32 < 64 < 128 的参数严格递增");
    check(dqnmcts.expertHidden == DQNMCTSMOETbAgent::MOE_SEQ_TOKDIM
              && dqnmcts128.expertHidden == 128,
          "DQNMCTS: 不传 == 默认常量 MOE_SEQ_TOKDIM; 传了就回显真实取值");

    /* ========================================================================
     *  [5] 不传参数 == 传默认值 (既有调用点的结构一位不变)
     * ======================================================================== */
    std::printf("\n--- [5] 默认值口径 ---\n");
    DQNABAgent dqnabDefault(env, 64, 0.99f, 0.001f, DQNABAgent::Backbone::SparseMoeTb,
                            DQNABAgent::MOE_SEQ_TOKDIM);
    check(dqnabDefault.trunkParamCount() == dqnabTrunk,
          "DQNAB: 不传 expertHidden == 传 MOE_SEQ_TOKDIM (结构逐位相同)");

    /* ========================================================================
     *  [6] [2026-11 O13·第一步] agent 显示名的两条不变量
     * ========================================================================
     *  (a) **不落回兜底名** "agent": 兜底名意味着"这个类型没有显示名分支" ——
     *      下拉框/日志/比分表上会显示成 "agent", 而没有任何报错。
     *  (b) **两两不同名**: 代码里有五处注释写着同一句话 —— "两者在日志/奖励曲线/
     *      比分表上不能同名 (同名 = 读数没法归因)"。这条以前只靠人眼守, 现在钉成断言。
     *  为什么放进这一套 (它本来是"专家接线"测试): 两者都是"界面上看到的东西
     *  与真正跑的东西不一致"这一类事故, 而且都不需要跑搜索, 秒级。
     * ======================================================================== */
    std::printf("\n--- [6] agent 显示名: 不落兜底 + 两两不同 ---\n");
    {
        const ChessBoard::AgentType allTypes[] = {
            ChessBoard::AGENT_ALPHABETA, ChessBoard::AGENT_MCTS, ChessBoard::AGENT_PG,
            ChessBoard::AGENT_DQN, ChessBoard::AGENT_PPOMCTS, ChessBoard::AGENT_DQNMCTS,
            ChessBoard::AGENT_EVAB, ChessBoard::AGENT_SACAZ, ChessBoard::AGENT_SACAZ_MOE,
            ChessBoard::AGENT_DQNAB, ChessBoard::AGENT_PPOMCTS_MLP,
            ChessBoard::AGENT_SACAZ_OLD, ChessBoard::AGENT_SACAZ_OLD_MOE,
            ChessBoard::AGENT_AB_L1, ChessBoard::AGENT_AB_L2, ChessBoard::AGENT_AB_L3,
            ChessBoard::AGENT_SACAZ_MOE_MLP, ChessBoard::AGENT_DQNMCTS_MOE,
            ChessBoard::AGENT_PPOMCTS_CONV, ChessBoard::AGENT_MIXED_POOL,
            ChessBoard::AGENT_PPOMCTS_SEQMLP, ChessBoard::AGENT_PPOMCTS_TOKMOE,
            ChessBoard::AGENT_PPOMCTS_SEQPLAIN,
            /* [2026-12] 循环深度 (1 块 × loopK, 权重共享): 新类型必须进这张表,
               否则"有显示名/有前缀/有文件清单"三条断言根本检查不到它 */
            ChessBoard::AGENT_PPOMCTS_SEQLOOP,
            /* [2026-11 O17] actor/critic 共享 trunk —— 新类型必须进这张表, 否则
               "它有显示名/有前缀/有文件清单" 这三条断言根本不会检查到它 */
ChessBoard::AGENT_PPOMCTS_TOKMOE_SHARED,
            /* [2026-11] MLP 专家 + 第一档思维链: 新类型必须进这张表, 否则"有显示名/
               有前缀/有文件清单"三条断言根本检查不到它 */
            ChessBoard::AGENT_PPOMCTS_MLP_COT,
            /* [2026-11] MLP 专家 + 贪婪杀敌: 同上 —— 它与 mlp 那一支**结构完全相同**,
               所以"显示名两两不同"这条断言在这一支上格外重要 (同名 = 比分表上没法归因) */
            ChessBoard::AGENT_PPOMCTS_MLP_KILL,
            /* [2026-11] token-MoE + 贪婪杀敌: 把同一套优化应用到 transformer 骨干的第一支;
               它进这张表才能被"有显示名/有前缀/有文件清单"三条断言检查到 */
            ChessBoard::AGENT_PPOMCTS_TOKMOE_KILL,
            /* [2026-12-18] MoE 卷积残差 + 思维链: 新类型必须进这张表, 否则"有显示名/
               有前缀/有文件清单"三条断言根本检查不到它 */
            ChessBoard::AGENT_PPOMCTS_CONV_MOE_COT
        };
        int fallbackCnt = 0;
        int dupCnt = 0;
        for (const auto t : allTypes) {
            const QString nm = ChessBoard::agentDisplayNameOf(t);
            if (nm.isEmpty() || nm == QStringLiteral("agent")) {
                std::printf("     **兜底名**: 类型 %d -> \"%s\"\n", (int)t,
                            nm.toUtf8().constData());
                fallbackCnt++;
            }
            for (const auto u : allTypes) {
                if (u >= t) { break; }
                if (ChessBoard::agentDisplayNameOf(u) == nm) {
                    std::printf("     **重名**: 类型 %d 与 %d 都叫 \"%s\"\n",
                                (int)u, (int)t, nm.toUtf8().constData());
                    dupCnt++;
                }
            }
        }
        std::printf("     %d 个类型: 兜底名 %d 个, 重名 %d 对\n",
                    (int)(sizeof(allTypes) / sizeof(allTypes[0])), fallbackCnt, dupCnt);
        check(fallbackCnt == 0, "每个 AgentType 都有显示名 (不落回 \"agent\")");
        check(dupCnt == 0, "显示名两两不同 (同名 = 读数没法归因)");
    }

    /* ========================================================================
     *  [7] [2026-11 O13②] 预算列: agentSimsOf 是唯一来源
     * ========================================================================
     *  这条以前完全没有读数 —— 预算内联在两个决策 switch 的 31 处参数里,
     *  面板印的与实际传下去的可以是两个数 (本工程记过的"假状态文字")。
     *  这里钉住三件事:
     *    (a) 用模拟预算的那几支都 > 0;
     *    (b) 不用模拟预算的那几支 (AB 各档 / PG / DQN / EVAB / 混合池) **恰好是 0**
     *        —— 0 是"这支不该被传 sims"的显式表达, 不是漏填;
     *    (c) 家族内部的对齐关系: PPO 的四支 = PPO_SIMS、tok-moe 单独一档、
     *        SAC 的还原版沿用现役两档 (这三条一旦漂开, "等预算对弈"就不是等预算了)。
     * ======================================================================== */
    std::printf("\n--- [7] agentSimsOf: 每步模拟预算的单一来源 ---\n");
    {
        using CB = ChessBoard;
        const int ppoSeq    = CB::agentSimsOf(CB::AGENT_PPOMCTS);
        const int ppoMlp    = CB::agentSimsOf(CB::AGENT_PPOMCTS_MLP);
        const int ppoConv   = CB::agentSimsOf(CB::AGENT_PPOMCTS_CONV);
        const int ppoSeqMlp = CB::agentSimsOf(CB::AGENT_PPOMCTS_SEQMLP);
        const int ppoPlain  = CB::agentSimsOf(CB::AGENT_PPOMCTS_SEQPLAIN);
        /* [2026-12] 循环深度: 每模拟代价与 seq 同档 (A2 与 A1 本是同算力对照) ⇒ 同预算 */
        const int ppoSeqLoop = CB::agentSimsOf(CB::AGENT_PPOMCTS_SEQLOOP);
        /* [2026-12-18] MoE 卷积残差 + 思维链: 开着 C2 复核 ⇒ 预算跟档位走 (同 COT 那一档) */
        const int ppoConvMoeCot = CB::agentSimsOf(CB::AGENT_PPOMCTS_CONV_MOE_COT);
        const int ppoMlpCot = CB::agentSimsOf(CB::AGENT_PPOMCTS_MLP_COT);
        const int ppoTokMoe = CB::agentSimsOf(CB::AGENT_PPOMCTS_TOKMOE);
        /* [2026-11 O17] 共享 trunk: 每模拟只跑一次骨干 ⇒ 预算**刻意**比 tok-moe 多 */
        const int ppoTokMoeShared = CB::agentSimsOf(CB::AGENT_PPOMCTS_TOKMOE_SHARED);
        const int mcts      = CB::agentSimsOf(CB::AGENT_MCTS);
        const int moe       = CB::agentSimsOf(CB::AGENT_SACAZ_MOE);
        const int ab        = CB::agentSimsOf(CB::AGENT_ALPHABETA);
        const int abL2      = CB::agentSimsOf(CB::AGENT_AB_L2);
        const int evab      = CB::agentSimsOf(CB::AGENT_EVAB);
        const int mixed     = CB::agentSimsOf(CB::AGENT_MIXED_POOL);
        std::printf("     PPO: seq=%d mlp=%d conv=%d seqmlp=%d seqplain=%d seqloop=%d tokmoe=%d | "
                    "MCTS=%d SAC-MoE=%d\n",
                    ppoSeq, ppoMlp, ppoConv, ppoSeqMlp, ppoPlain, ppoSeqLoop, ppoTokMoe, mcts, moe);
        std::printf("     不用模拟预算的: AB=%d AB-L2=%d EVAB=%d 混合池=%d\n",
                    ab, abL2, evab, mixed);
        check(ppoSeq > 0 && ppoMlp > 0 && ppoConv > 0 && ppoSeqMlp > 0
                  && ppoPlain > 0 && ppoTokMoe > 0 && mcts > 0 && moe > 0,
              "(a) 用模拟预算的每支都 > 0");
        check(ab == 0 && abL2 == 0 && evab == 0 && mixed == 0,
              "(b) 不用模拟预算的每支恰好是 0 (显式, 不是漏填)");
        check(ppoSeq == ppoMlp && ppoMlp == ppoConv && ppoConv == ppoSeqMlp
                  && ppoSeqMlp == ppoPlain && ppoPlain == ppoSeqLoop,
              "(c) PPO 的四支骨干预算刻意对齐 (等预算对弈的前提; seq-loop 与 seq 同档)");
        check(ppoTokMoe != ppoSeq,
              "(c) tok-moe 单独一档 (它每模拟贵 1.15x, 预算不同是刻意的)");
        /*
           [2026-12-18] MoE 卷积残差 + 思维链 的预算必须**跟 COT 那一档一致**
           (`cotMainSims()` —— 它开着 C2 复核, 与 MLP+思维链 同一口径)。
           漏挂 `dyn` 会让它在静态初始化时取一个过期值 ⇒ 这条断言会红。 */
        std::printf("     COT 档位预算: MLP+思维链=%d, MoE卷积残差+思维链=%d\n",
                    ppoMlpCot, ppoConvMoeCot);
        check(ppoConvMoeCot > 0 && ppoConvMoeCot == ppoMlpCot,
              "(c) MoE 卷积残差 + 思维链 的预算跟档位走 (与 MLP+思维链 同值)");
        /*
           [2026-11 O17] 共享 trunk 的预算是**另一个方向**的不同: 它每模拟只跑一次
           骨干 (tok-moe 跑两次), 所以同墙钟能搜更多 ⇒ 预算 > tok-moe 的预算。
           这条断言钉住的是"这个方向" —— 若哪天有人把它改回 1400 (为了等预算对照),
           这里会红, 提醒他"等预算"与"同墙钟"是两个不同的实验, 别悄悄换掉口径。
        */
        std::printf("     共享 trunk: %d (tok-moe %d 的 %.2fx, 每模拟少一半骨干前向)\n",
                    ppoTokMoeShared, ppoTokMoe,
                    (double)ppoTokMoeShared / (double)ppoTokMoe);
        check(ppoTokMoeShared > 0 && ppoTokMoeShared > ppoTokMoe,
              "(c) 共享 trunk 的模拟预算 > tok-moe (每模拟少一半骨干前向)");
        check(CB::agentSimsOf(CB::AGENT_SACAZ_OLD) == CB::agentSimsOf(CB::AGENT_SACAZ)
                  && CB::agentSimsOf(CB::AGENT_SACAZ_OLD_MOE)
                         == CB::agentSimsOf(CB::AGENT_SACAZ_MOE),
              "(c) SAC 还原版沿用现役两档 (与改动前一致)");
        /*
           [2026-11] 新 agent (MLP 专家 + 思维链): 它的 selectMove 入参**必须小于** 1600,
           因为档位会把一次决策的总模拟推高。这条断言钉住"对齐的是总模拟数, 不是入参":
             实测档 (只复核): S + 2·S/8 = 1.25·S  ⇒ S=1280 ⇒ 1600
             旧  档 (复核+带): S + S/8 + S/4 = 1.375·S ⇒ S=1160 ⇒ 1595
           [2026-11-23] 两个口径都要成立 —— 于是这里把档位切一次再量一次。
        */
        const int mlpCotSims = CB::agentSimsOf(CB::AGENT_PPOMCTS_MLP_COT);
        const double mlpCotTotal = (double)mlpCotSims * 1.25;
        std::printf("     MLP+思维链 (实测档): 入参 %d -> 总模拟 %.0f (对齐 1600)\n",
                    mlpCotSims, mlpCotTotal);
        check(mlpCotSims > 0 && mlpCotSims < ppoSeq,
              "(c) MLP+思维链 的入参 < 1600 (档位吃掉的那部分在这里体现)");
        check(mlpCotTotal > 1500.0 && mlpCotTotal < 1700.0,
              "(c) MLP+思维链 的**总**模拟 ≈ 1600 (等预算对弈的前提)");
        CB::setCotTier(0);   /* 旧档: 复核 + 候选带, 系数 1.375 */
        const int legacySims = CB::agentSimsOf(CB::AGENT_PPOMCTS_MLP_COT);
        const double legacyTotal = (double)legacySims * 1.375;
        std::printf("     MLP+思维链 (旧档)  : 入参 %d -> 总模拟 %.0f (对齐 1600)\n",
                    legacySims, legacyTotal);
        check(legacyTotal > 1500.0 && legacyTotal < 1700.0,
              "(c) 旧档口径的总模拟同样 ≈1600 (历史读数的前提)");
        CB::setCotTier(1);   /* 立刻复原成默认口径, 后面的断言依赖它 */
        /*
           [2026-11] 新 agent (MLP 专家 + 贪婪杀敌): 它换的是**奖励**不是搜索, 所以预算
           必须与 mlp 那一支**同值** —— 两支的同预算对弈才成立, 比分差才能归因到奖励。
        */
        const int mlpKillSims = CB::agentSimsOf(CB::AGENT_PPOMCTS_MLP_KILL);
        std::printf("     MLP+贪婪杀敌: 入参 %d (mlp %d) —— 同预算才有资格比较\n",
                    mlpKillSims, ppoMlp);
        check(mlpKillSims > 0 && mlpKillSims == ppoMlp,
              "(c) MLP+贪婪杀敌 的预算 == mlp 那一支 (只换奖励, 不换预算)");
    }
    /* ========================================================================
     *  [8] [2026-11 O13③] 元数据一致性: canExplore / 权重前缀 / 权重文件清单
     * ========================================================================
     *  这三条以前都只活在 chessboard.cpp 的匿名命名空间里, 没有任何测试能碰。
     *  而它们各自对应一类"界面说 A、实际跑 B"的事故:
     *    (a) canExplore=false 却实现了 exploreAndTrain ⇒ 状态条写着"搜索";
     *    (b) 有前缀却没有文件清单 (或反之) ⇒ 启动扫描与 saveModel 对不上账
     *        —— PPO+MCTS 当年 279 MB 权重从来没被载入过就是这个形状;
     *    (c) 清单里出现**别人**的前缀 ⇒ 两个 agent 互相覆盖权重。
     * ======================================================================== */
    std::printf("\n--- [8] 元数据一致: canExplore / 权重前缀 / 文件清单 ---\n");
    {
        using CB = ChessBoard;
        struct Row { CB::AgentType t; const char *nm; bool canExplore; bool hasWeights; };
        /* 这张表就是"当前口径"的完整清单: 纯搜索的 canExplore=false 且无权得 */
        const Row rows[] = {
            { CB::AGENT_ALPHABETA,          "AB",               false, false },
            { CB::AGENT_AB_L1,              "AB-L1",            false, false },
            { CB::AGENT_AB_L2,              "AB-L2",            false, false },
            { CB::AGENT_AB_L3,              "AB-L3",            false, false },
            { CB::AGENT_MCTS,               "MCTS",             false, false },
            { CB::AGENT_MIXED_POOL,         "MIXED",            false, false },
            { CB::AGENT_PG,                 "PG",               true,  true  },
            { CB::AGENT_DQN,                "DQN",              true,  true  },
            { CB::AGENT_PPOMCTS,            "PPO-seq",          true,  true  },
            { CB::AGENT_PPOMCTS_MLP,        "PPO-mlp",          true,  true  },
            { CB::AGENT_PPOMCTS_CONV,       "PPO-conv",         true,  true  },
            { CB::AGENT_PPOMCTS_SEQMLP,     "PPO-seqmlp",       true,  true  },
            { CB::AGENT_PPOMCTS_TOKMOE,     "PPO-tokmoe",       true,  true  },
            { CB::AGENT_PPOMCTS_SEQPLAIN,   "PPO-seqplain",     true,  true  },
            /* [2026-12] 循环深度: 有权重 + 两个文件 (带 #LOOP:2 标记, 前缀必须独立) */
            { CB::AGENT_PPOMCTS_SEQLOOP,    "PPO-seqloop",      true,  true  },
            /* [2026-11 O17] 共享 trunk: 有权重 (骨干只有一份) + 两个文件 */
            { CB::AGENT_PPOMCTS_TOKMOE_SHARED, "PPO-tokmoe-shared", true, true },
            /* [2026-11] MLP 专家 + 思维链: 有权重 + 两个文件 */
            { CB::AGENT_PPOMCTS_MLP_COT,   "PPO-mlp-cot",      true,  true  },
            /* [2026-11] MLP 专家 + 贪婪杀敌: 有权重 + 两个文件 (结构同 mlp, 前缀必须独立) */
            { CB::AGENT_PPOMCTS_MLP_KILL,  "PPO-mlp-kill",     true,  true  },
            /* [2026-11] token-MoE + 贪婪杀敌: 有权重 + 两个文件 (结构同基座, 前缀必须独立) */
            { CB::AGENT_PPOMCTS_TOKMOE_KILL, "PPO-tokmoe-kill", true,  true  },
            /* [2026-12-18] MoE 卷积残差 + 思维链: 有权重 + 两个文件 (前缀沿用 MoE 版 conv) */
            { CB::AGENT_PPOMCTS_CONV_MOE_COT, "PPO-conv-moe-cot", true, true  },
            { CB::AGENT_DQNMCTS,            "DQNMCTS",          true,  true  },
            { CB::AGENT_DQNMCTS_MOE,        "DQNMCTS-moe",      true,  true  },
            { CB::AGENT_EVAB,               "EVAB",             true,  true  },
            { CB::AGENT_SACAZ,              "SACAZ",            true,  true  },
            { CB::AGENT_SACAZ_MOE,          "SACAZ-moe",        true,  true  },
            { CB::AGENT_SACAZ_MOE_MLP,      "SACAZ-moe-mlp",    true,  true  },
            { CB::AGENT_SACAZ_OLD,          "SACAZ-old",        true,  true  },
            { CB::AGENT_SACAZ_OLD_MOE,      "SACAZ-old-moe",    true,  true  },
            { CB::AGENT_DQNAB,              "DQNAB",            true,  true  }
        };
        int badExplore = 0, badPrefix = 0, badFiles = 0, badStray = 0;
        for (const Row &r : rows) {
            const bool ce = CB::agentCanExploreOf(r.t);
            const std::string pf = CB::agentWeightPrefixOf(r.t);
            const std::vector<std::string> files = CB::agentWeightFilesOf(r.t);
            if (ce != r.canExplore) {
                std::printf("     **canExplore 不符**: %s => %d (期望 %d)\n",
                            r.nm, (int)ce, (int)r.canExplore);
                badExplore++;
            }
            const bool hasPf = !pf.empty();
            if (hasPf != r.hasWeights) {
                std::printf("     **前缀有无不符**: %s => \"%s\"\n", r.nm, pf.c_str());
                badPrefix++;
            }
            if (r.hasWeights && files.empty()) {
                std::printf("     **有权重却无文件清单**: %s\n", r.nm);
                badFiles++;
            }
            if (!r.hasWeights && !files.empty()) {
                std::printf("     **纯搜索 agent 却有文件清单**: %s (%d 个)\n",
                            r.nm, (int)files.size());
                badFiles++;
            }
            /* 清单里的每一项都必须以本类型的前缀开头 (不许串到别人身上) */
            for (const std::string &f : files) {
                if (f.compare(0, pf.size(), pf) != 0) {
                    std::printf("     **越界前缀**: %s 的清单里出现 %s (前缀 %s)\n",
                                r.nm, f.c_str(), pf.c_str());
                    badStray++;
                }
            }
        }
        std::printf("     %d 个类型: canExplore 不符 %d, 前缀不符 %d, 文件清单不符 %d, "
                    "越界前缀 %d\n",
                    (int)(sizeof(rows) / sizeof(rows[0])),
                    badExplore, badPrefix, badFiles, badStray);
        check(badExplore == 0, "(a) canExplore 与实现一致 (纯搜索的 6 支为 false)");
        check(badPrefix == 0, "(b) 有权重 => 有前缀, 无非空前缀的纯搜索 agent");
        check(badFiles == 0, "(b) 有权重 => 文件清单非空; 纯搜索 => 清单为空");
        check(badStray == 0, "(c) 文件清单每一项都以本类型前缀开头 (不会串到别的 agent)");

        /* PPO 家族共用同一套 _actor/_critic 命名 ⇒ 文件个数必须相同 */
        const int nSeq  = (int)CB::agentWeightFilesOf(CB::AGENT_PPOMCTS).size();
        const int nMlp  = (int)CB::agentWeightFilesOf(CB::AGENT_PPOMCTS_MLP).size();
        const int nConv = (int)CB::agentWeightFilesOf(CB::AGENT_PPOMCTS_CONV).size();
        const int nTkm  = (int)CB::agentWeightFilesOf(CB::AGENT_PPOMCTS_TOKMOE).size();
        std::printf("     PPO 家族文件数: seq=%d mlp=%d conv=%d tokmoe=%d\n",
                    nSeq, nMlp, nConv, nTkm);
        check(nSeq == 2 && nMlp == nSeq && nConv == nSeq && nTkm == nSeq,
              "(c) PPO 家族都是 2 个文件 (_actor/_critic)");
    }

    /* ========================================================================
     *  [9] [2026-11 C7] "完整思维链"档位的接线 (默认开, 只对 token-MoE)
     * ========================================================================
     *  四项机制 (C1 PV / C2 复核 / C3 候选带宽 / C6 决策说明) 都实现在
     *  `PPOMCTSAgent` 里 ⇒ 每个 PPO 骨干都继承; 但 `verifyPass`/`candidateBand` 默认关,
     *  而界面从来没有地方设置 ⇒ 它们在 token-MoE 上一次都没生效过。
     *  这一节钉住接线本身的三条 (机制层面的验收在 `test_ppomcts` 的新 [h] 节):
     *    (a) 默认**开**, 且**只**对 token-MoE 生效 (其余骨干保持逐位不变);
     *    (b) 能关 (`setCotEnabled(false)` ⇒ 一支都不生效) —— 这是 A/B 与回归的前提;
     *    (c) 关掉之后必须能恢复 (否则"关过一次就永久失效"是最难查的那种)。
     * ======================================================================== */
    std::printf("\n--- [9] 完整思维链档位: 默认开且只对 token-MoE ---\n");
    {
        using CB = ChessBoard;
        const bool defaultOn = CB::cotEnabled();
        const bool tokOn     = CB::cotProfileAppliesTo(CB::AGENT_PPOMCTS_TOKMOE);
        const bool sharedOn  = CB::cotProfileAppliesTo(CB::AGENT_PPOMCTS_TOKMOE_SHARED);
        /* [2026-11] 新 agent: MLP 专家 + 第一档思维链 (它不是给 AGENT_PPOMCTS_MLP 开档位) */
        const bool mlpCotOn  = CB::cotProfileAppliesTo(CB::AGENT_PPOMCTS_MLP_COT);
        const bool mlpPlainOn = CB::cotProfileAppliesTo(CB::AGENT_PPOMCTS_MLP);
        const bool seqOn     = CB::cotProfileAppliesTo(CB::AGENT_PPOMCTS);
        const bool plainOn   = CB::cotProfileAppliesTo(CB::AGENT_PPOMCTS_SEQPLAIN);
        std::printf("     默认开=%d | token-MoE=%d, 共享trunk=%d, 其余 PPO (seq=%d, seqplain=%d)\n",
                    (int)defaultOn, (int)tokOn, (int)sharedOn, (int)seqOn, (int)plainOn);
        check(defaultOn && tokOn, "(a) 默认开, 且 token-MoE 拿到档位");
        check(defaultOn && sharedOn,
              "(a) [2026-11 O17] **共享 trunk** 那一支同样拿到档位 (最难读懂的一支)");
        check(!seqOn && !plainOn, "(a) 其余 PPO 骨干**不**拿档位 (保持逐位不变)");
        /*
           [2026-11] 新 agent 的"只换档位"口径: 同一骨干的两支, 一支拿档位、一支不拿。
           这条断言钉住的正是这个 agent 的存在理由 —— 如果哪天有人"顺手"给
           AGENT_PPOMCTS_MLP 也打开档位, 历史读数就全废了。
        */
        std::printf("     新 agent: MLP+思维链=%d, 而 MLP(对照)=%d\n",
                    (int)mlpCotOn, (int)mlpPlainOn);
        check(defaultOn && mlpCotOn, "(a) MLP 专家 + 思维链 那一支拿到档位");
        check(!mlpPlainOn, "(a) 对照臂 AGENT_PPOMCTS_MLP **不**拿档位 (历史读数可比)");
        /*
           [2026-12-18] MoE 卷积残差 + 思维链 同理: 拿档位的是"新开的那一支",
           而**对照臂** AGENT_PPOMCTS_CONV (无 MoE 的深卷积) 必须保持不拿 ——
           否则那一支的历史读数就全废了。
        */
        const bool convMoeCotOn = CB::cotProfileAppliesTo(CB::AGENT_PPOMCTS_CONV_MOE_COT);
        const bool convPlainOn  = CB::cotProfileAppliesTo(CB::AGENT_PPOMCTS_CONV);
        std::printf("     新 agent: MoE卷积残差+思维链=%d, 而 深卷积残差(对照)=%d\n",
                    (int)convMoeCotOn, (int)convPlainOn);
        check(defaultOn && convMoeCotOn,
              "(a) MoE 卷积残差 + 思维链 那一支拿到档位");
        check(!convPlainOn,
              "(a) 对照臂 AGENT_PPOMCTS_CONV (无 MoE 深卷积) **不**拿档位 (历史读数可比)");

        CB::setCotEnabled(false);
        const bool offTok = CB::cotProfileAppliesTo(CB::AGENT_PPOMCTS_TOKMOE);
        const bool offShared = CB::cotProfileAppliesTo(CB::AGENT_PPOMCTS_TOKMOE_SHARED);
        std::printf("     关掉之后: cotEnabled=%d, token-MoE=%d, 共享trunk=%d\n",
                    (int)CB::cotEnabled(), (int)offTok, (int)offShared);
        check(!CB::cotEnabled() && !offTok && !offShared &&
                  !CB::cotProfileAppliesTo(CB::AGENT_PPOMCTS_MLP_COT),
              "(b) 关掉 ⇒ 一支都不生效 (A/B 与回归的前提)");

        CB::setCotEnabled(true);
        const bool backTok = CB::cotProfileAppliesTo(CB::AGENT_PPOMCTS_TOKMOE);
        const bool backShared = CB::cotProfileAppliesTo(CB::AGENT_PPOMCTS_TOKMOE_SHARED);
        std::printf("     恢复之后: cotEnabled=%d, token-MoE=%d, 共享trunk=%d\n",
                    (int)CB::cotEnabled(), (int)backTok, (int)backShared);
        check(backTok && backShared, "(c) 恢复是活的 (不是一次性开关)");
    }

    /* ========================================================================
     *  [9b] [2026-11-23 ★实测档] 档位**口径**: C2 开 / C3 关, 预算跟着走
     * ========================================================================
     *  钉住四件事 (读数依据: 文档 §12 —— 只复核 65.0%, 只候选带 52.5%):
     *    (a) 默认口径 = Measured (1), 且 Measured 下 verifyPass=开 / candidateBand=0;
     *    (b) Legacy 口径仍能复跑 (verifyPass=开 / candidateBand=4) —— 历史读数要用它;
     *    (c) 总模拟数在两个口径下都 ≈1600 (Measured: S + 2·S/8 = 1.25·S, S=1280;
     *        Legacy: S + S/8 + S/4 = 1.375·S, S=1160) —— 这是"等预算对弈"的前提;
     *    (d) 整档关掉之后, 两个机制都不生效且预算回到 1280 的**主搜索本身**
     *        (档位关 = 不额外花模拟; 此时不再要求总数 ≈1600, 因为那是档位带来的开销)。
     * ======================================================================== */
    std::printf("\n--- [9b] 档位口径: 默认 Measured (复核开/候选带关) ---\n");
    {
        using CB = ChessBoard;
        bool verify = false;
        int band = -1;
        std::printf("     默认档位号 = %d (0=Legacy 1=Measured)\n", CB::cotTier());
        check(CB::cotTier() == 1, "(a) 默认口径是 Measured");

        CB::cotProfileValuesOf(CB::AGENT_PPOMCTS_MLP_COT, &verify, &band);
        std::printf("     Measured: 复核=%d | 候选带宽=%d | 主搜索=%d\n",
                    (int)verify, band, CB::agentSimsOf(CB::AGENT_PPOMCTS_MLP_COT));
        check(verify, "(a) Measured: 复核**开** (实测它无害, 锚点 65.0% / 输局 8->4)");
        check(band == 0, "(a) Measured: 候选带宽**关** (实测它把 14 个和棋换成 14 个输局)");
        const int simsMeasured = CB::agentSimsOf(CB::AGENT_PPOMCTS_MLP_COT);
        check(simsMeasured == 1280 && CB::cotMainSims() == 1280,
              "(a) Measured: 主搜索预算 = 1280 (1280 + 2*160 = 1600)");
        /*
           [2026-12-26 用户口径] **token-MoE 这一支用「完整档」**（"token moe agent 加入 cot"）:
           它原来是实测档 (复核开 / 候选带关), 现在**固定拿完整档** ⇒ 与 MLP+思维链
           (仍实测档) **不再同值**。这一条断言就是那次改动的判据 —— 改回去它会红。
           ⚠ 按 §11.5 的读数**带宽轴是 No-Go** (k=2 −13.3pp / k=8 中性) ⇒ 这一格是
           用户口径要求打开的, 不是"量到它有用"。
        */
        bool v2 = true;
        int b2 = -1;
        CB::cotProfileValuesOf(CB::AGENT_PPOMCTS_TOKMOE, &v2, &b2);
        std::printf("     token-MoE (2026-12-26 起) : 复核=%d | 候选带宽=%d | 主搜索=%d\n",
                    (int)v2, b2, CB::agentSimsOf(CB::AGENT_PPOMCTS_TOKMOE));
        check(v2 && b2 == 4,
              "(a) token-MoE 拿**完整档** (复核开 + 候选带 k=4), 而 MLP+思维链 仍实测档");
        const int simsTok = CB::agentSimsOf(CB::AGENT_PPOMCTS_TOKMOE);
        std::printf("     token-MoE 总模拟 = %d + %d(复核) + %d(候选带) = %.0f (目标 1750)\n",
                    simsTok, simsTok / 8, 2 * (simsTok / 8), simsTok * 1.375);
        check(simsTok == 1273 && CB::cotMainSimsTokMoe() == 1273,
              "(a) token-MoE 主搜索预算 = 1273 (1273*1.375 = 1750, 换档不动总模拟)");
        check(simsTok * 1375 / 1000 >= 1749 && simsTok * 1375 / 1000 <= 1751,
              "(a) 总模拟对齐 1750 (与 1400 那一格同一个总数)");
        /* 同一批: token-MoE + 贪婪杀敌 也拿完整档 (它与基座同一份预算口径) */
        bool v3 = false;
        int b3 = -1;
        CB::cotProfileValuesOf(CB::AGENT_PPOMCTS_TOKMOE_KILL, &v3, &b3);
        std::printf("     token-MoE+贪婪杀敌       : 复核=%d | 候选带宽=%d | 主搜索=%d\n",
                    (int)v3, b3, CB::agentSimsOf(CB::AGENT_PPOMCTS_TOKMOE_KILL));
        check(v3 && b3 == 4 && CB::agentSimsOf(CB::AGENT_PPOMCTS_TOKMOE_KILL) == 1273,
              "(a) `+ seq + tokmoe + kill` 现在**也**拿完整档 (用户口径) 且预算同档");
        CB::cotProfileValuesOf(CB::AGENT_PPOMCTS_MLP, &v2, &b2);
        check(!v2 && b2 == 0, "(a) 对照臂 AGENT_PPOMCTS_MLP 一项都不拿");
        /* MLP+贪婪杀敌 仍**不**拿档位 (那一对要保住"只差奖励"的单变量对照) */
        CB::cotProfileValuesOf(CB::AGENT_PPOMCTS_MLP_KILL, &v2, &b2);
        check(!v2 && b2 == 0,
              "(a) MLP+贪婪杀敌 仍不拿档位 (它那一对还留着'只动奖励一个变量'的对照)");

        /* ---- (b)(c) 旧档: 只为复跑历史读数 ---- */
        CB::setCotTier(0);
        CB::cotProfileValuesOf(CB::AGENT_PPOMCTS_MLP_COT, &verify, &band);
        const int simsLegacy = CB::agentSimsOf(CB::AGENT_PPOMCTS_MLP_COT);
        std::printf("     Legacy  : 复核=%d | 候选带宽=%d | 主搜索=%d\n",
                    (int)verify, band, simsLegacy);
        check(CB::cotTier() == 0 && verify && band == 4,
              "(b) Legacy: 复核开 + 候选带 k=4 (与 2026-11-22 那批读数同口径)");
        check(simsLegacy == 1160 && CB::cotMainSims() == 1160,
              "(c) Legacy: 主搜索预算 = 1160 (1160*1.375 = 1595)");

        /* ---- (d) 整档关掉 ---- */
        CB::setCotEnabled(false);
        CB::cotProfileValuesOf(CB::AGENT_PPOMCTS_MLP_COT, &verify, &band);
        std::printf("     档位关  : 复核=%d | 候选带宽=%d | 主搜索=%d\n",
                    (int)verify, band, CB::agentSimsOf(CB::AGENT_PPOMCTS_MLP_COT));
        check(!verify && band == 0, "(d) 整档关: 两个机制都不生效 (与「档位出现之前」一致)");
        /*
           预算这一条刻意**不**随开关变: 主搜索入参由**档位口径**决定 (此刻是 Legacy=1160),
           而不是由开关决定 —— 关掉档位时这个入参就是"纯主搜索"的预算 (没有额外开销,
           总数就等于它本身)。若哪天有人让开关也去改预算, 这一条会红,
           提醒他"两件事被绑在一起了"。
        */
        check(CB::agentSimsOf(CB::AGENT_PPOMCTS_MLP_COT) == 1160,
              "(d) 关档位不改预算入参 (它由口径决定, 不由开关决定)");

        CB::setCotEnabled(true);
        CB::setCotTier(1);
        CB::cotProfileValuesOf(CB::AGENT_PPOMCTS_MLP_COT, &verify, &band);
        check(CB::cotTier() == 1 && verify && band == 0 && CB::cotMainSims() == 1280,
              "(d) 恢复 Measured 口径 (开=复核开/带关/1280)");
    }

    /* ========================================================================
     *  [10] [2026-11] "贪婪杀敌"奖励口径的接线 (AGENT_PPOMCTS_MLP_KILL)
     * ========================================================================
     *  用户口径: "增加新的 PPO + MOE + MLP agent 实现贪婪杀敌策略, 强调多吃对方棋子优先,
     *  弱化短期杀将能力"。
     *
     *  这一支与 `AGENT_PPOMCTS_MLP` 是**同一个类、同一个骨干、同样两个权重文件**,
     *  唯一差别是奖励口径 ⇒ 它坏了**不会报错** (载入成功、对弈照跑, 只是那一支还在用
     *  老奖励)。所以这里钉四条纯元数据的判据:
     *    (a) 只有它拿这套口径 (其余 PPO 骨干一个数都不读 ⇒ 历史读数可比);
     *    (b) 四个数与规格一致 (材质 0.5 / 每子 +0.1 / 终局 0.4 / 位置权重 0);
     *    (c) 它**不拿**思维链档位 (同时动两个变量就没法归因);
     *    (d) 口径开关是活的 (关掉 ⇒ 与 mlp 老口径逐位相同; 再打开能恢复);
     *    (e) 权重前缀/文件清单与 mlp 那一支**不重合** (结构与参数量都一样, 守卫挡不住交叉
     *        载入, 前缀是唯一分界线)。
     * ======================================================================== */
    std::printf("\n--- [10] 贪婪杀敌奖励口径: 只对 MLP+贪婪杀敌 生效 ---\n");
    {
        using CB = ChessBoard;
        /* ---- (a) 只有它拿这套口径 ---- */
        const bool killOn   = CB::greedyKillProfileAppliesTo(CB::AGENT_PPOMCTS_MLP_KILL);
        const bool mlpOn    = CB::greedyKillProfileAppliesTo(CB::AGENT_PPOMCTS_MLP);
        const bool cotOn    = CB::greedyKillProfileAppliesTo(CB::AGENT_PPOMCTS_MLP_COT);
        const bool seqOn    = CB::greedyKillProfileAppliesTo(CB::AGENT_PPOMCTS);
        std::printf("     拿贪婪口径的: MLP+贪婪杀敌=%d | MLP(对照)=%d MLP+思维链=%d seq=%d\n",
                    (int)killOn, (int)mlpOn, (int)cotOn, (int)seqOn);
        check(killOn, "(a) MLP+贪婪杀敌 拿到贪婪口径");
        check(!mlpOn && !cotOn && !seqOn,
              "(a) 其余 PPO 骨干**不**拿 (mlp 的历史读数必须保持可比)");

        /* ---- (b) 五个数与规格一致 ---- */
        bool on = false;
        float mc = -1.0f, cb2 = -1.0f, ts = -1.0f, pw = -1.0f, sa = -1.0f;
        CB::greedyKillValuesOf(CB::AGENT_PPOMCTS_MLP_KILL, &on, &mc, &cb2, &ts, &pw, &sa);
        std::printf("     口径: 开=%d 材质系数=%.2f (默认口径 0.1) 每子另加=%.2f "
                    "终局缩放=%.2f 位置权重=%.2f α=%.2f\n",
                    (int)on, (double)mc, (double)cb2, (double)ts, (double)pw, (double)sa);
        check(on && mc > 0.1f, "(b) 材质系数 > 默认口径的 0.1 (吃子被抬价)");
        check(cb2 > 0.0f, "(b) 每吃一个子另有定额 (「多吃」按个数记账)");
        check(ts < 1.0f, "(b) 终局被缩放 < 1 (弱化短期杀将的主杠杆)");
        /*
           [2026-11 调优] **位置权重必须是 1.0, 不能是 0**。
           第一版设成 0 (Φ 只剩材质差), 结果是 ΔΦ 在安静着法上恒为 0 ⇒ 零信号 ——
           那与"把奖励稠密化"这个目的是相反的。实测 (probe_kill_reward [C]):
               位置权重 0 -> 安静着法 |ΔΦ|>1e-3 占比 0.0%
               位置权重 1 -> 100.0%
           所以这条断言的方向是 **>=1**, 而不是 "==0"。
        */
        check(pw >= 1.0f, "(b) 势能里的位置/将安全权重 == 1 (Φ 逐手变化 = 稠密化的来源)");
        /*
           [2026-11 调优] **α > 1 是"放大信号"的旋钮**: α·Φ 仍是状态函数 ⇒ 不改最优策略
           (PBRS 不变性), 只把稠密那部分的幅值放大。实测 α=1 -> σ 0.144 / 相对 MSE 0.98;
           α=2 -> σ 0.403 / 相对 MSE 0.83, 所以界面取 2。
        */
        check(sa > 1.0f, "(b) 势能强度 α > 1 (把稠密信号放大; α·Φ 不改最优策略)");
        /* 规格的算术 (单位 = Stone::value): 一方全部非将子力 = 3.5 */
        const double rookWorth = (double)mc * Stone::value_che + (double)cb2;
        const double maWorth   = (double)mc * Stone::value_ma + (double)cb2;
        const double defRatio  = (REWARD_MATERIAL_COEF * 3.5) / REWARD_TERMINAL;
        const double killRatio = (mc * 3.5 + cb2 * 15.0) / (double)ts;
        std::printf("     算术: 吃車=%.2f 吃馬=%.2f 赢一盘=%.2f | 吃車+吃馬=%.1f 个赢盘\n",
                    rookWorth, maWorth, (double)ts, (rookWorth + maWorth) / (double)ts);
        std::printf("     材质/终局之比: 默认 %.2f -> 贪婪 %.2f (%.1fx)\n",
                    defRatio, killRatio, killRatio / defRatio);
        /* 这一条是"吃子优先"在数字上的判据: 两个子就比赢一盘值钱 */
        check(rookWorth + maWorth > (double)ts,
              "(b) 吃車+吃馬 > 赢一盘 (「多吃对方棋子优先」在数字上成立)");
        /* 这一条是"弱化杀将"的判据: 终局相对材质被压低一个数量级 */
        check(killRatio > defRatio * 5.0,
              "(b) 材质/终局之比至少是默认口径的 5 倍 (终局被显著弱化)");
        /*
           量级守卫 —— 目标幅值要落在工程实测过的安全区 (|target| < ~1)。
           这条不是"结构上不可能更大" (critic 头是 Tanh->Linear, 不封顶), 而是
           "越大越有害"那条剂量曲线的结论 (chinesechess/docs/agent_optimization_plan_2026_11.md §7)。
        */
        const double maxMaterialReturn = mc * (REWARD_FULL_MATERIAL / 2.0) + cb2 * 15.0;
        std::printf("     量级: 吃光对方一方的材质累计回报 = %.2f (安全区 |target| < ~1)\n",
                    maxMaterialReturn);
        check(maxMaterialReturn < 1.5,
              "(b) 材质累计仍在安全量级 (抬材质必须与压终局/控 α 一起看)");

        /* ---- (c) 不拿思维链档位 ---- */
        std::printf("     思维链档位: MLP+贪婪杀敌=%d (故意关: 只换一个变量)\n",
                    (int)CB::cotProfileAppliesTo(CB::AGENT_PPOMCTS_MLP_KILL));
        check(!CB::cotProfileAppliesTo(CB::AGENT_PPOMCTS_MLP_KILL),
              "(c) 它**不**拿思维链档位 (同一次对照只动奖励这一个变量)");

        /* ---- (d) 口径开关是活的 ---- */
        CB::setGreedyKillEnabled(false);
        bool offOn = true;
        float offAlpha = -1.0f;
        CB::greedyKillValuesOf(CB::AGENT_PPOMCTS_MLP_KILL, &offOn, nullptr, nullptr,
                               nullptr, nullptr, &offAlpha);
        std::printf("     关掉口径开关: 生效=%d α=%.2f\n", (int)offOn, (double)offAlpha);
        check(!offOn, "(d) 关掉 ⇒ 这一支跑 mlp 的老奖励 (A/B 与回归的前提)");
        /* 关掉之后生效的 α 必须是 1.0, 否则"与 mlp 逐位相同"这句话就不成立 */
        check(std::fabs(offAlpha - 1.0f) < 1e-6f,
              "(d) 关掉之后生效的 α 回到 1.0 (否则不再与 mlp 逐位相同)");
        CB::setGreedyKillEnabled(true);
        bool backOn = false;
        float backAlpha = -1.0f;
        CB::greedyKillValuesOf(CB::AGENT_PPOMCTS_MLP_KILL, &backOn, nullptr, nullptr,
                               nullptr, nullptr, &backAlpha);
        std::printf("     恢复口径开关: 生效=%d α=%.2f\n", (int)backOn, (double)backAlpha);
        check(backOn && std::fabs(backAlpha - sa) < 1e-6f,
              "(d) 恢复是活的 (α 跟着回到口径值, 不是一次性开关)");

        /* ---- (e) 权重前缀/文件清单与 mlp 不重合 ---- */
        const std::string pfMlp  = CB::agentWeightPrefixOf(CB::AGENT_PPOMCTS_MLP);
        const std::string pfKill = CB::agentWeightPrefixOf(CB::AGENT_PPOMCTS_MLP_KILL);
        const std::vector<std::string> fMlp  = CB::agentWeightFilesOf(CB::AGENT_PPOMCTS_MLP);
        const std::vector<std::string> fKill = CB::agentWeightFilesOf(CB::AGENT_PPOMCTS_MLP_KILL);
        std::printf("     前缀: mlp=%s | 贪婪杀敌=%s\n", pfMlp.c_str(), pfKill.c_str());
        std::printf("     文件数: mlp=%d | 贪婪杀敌=%d\n", (int)fMlp.size(), (int)fKill.size());
        check(!pfKill.empty() && pfKill != pfMlp,
              "(e) 前缀独立 (两支参数量相同 ⇒ 结构守卫挡不住交叉载入, 前缀是唯一分界线)");
        check(fKill.size() == fMlp.size() && !fKill.empty(),
              "(e) 文件个数与 mlp 相同 (PPO 家族同一套 _actor/_critic)");
        int overlap = 0;
        for (const std::string &fk : fKill) {
            for (const std::string &fm : fMlp) {
                if (fk == fm) { overlap++; }
            }
        }
        std::printf("     与 mlp 重名的权重文件: %d 个\n", overlap);
        check(overlap == 0, "(e) 与 mlp 的权重文件**零重合** (分开存, 不会互相覆盖)");

        /* ---- (f) [2026-11 防黑客] 塑形衰减 + 和棋惩罚 ---- */
        /*
           用户第二版方案 §三: "必须配合衰减和潜在奖赏等价, 防止 agent 学会贪吃子、刷将军"。
           这两条**不进权重文件** ⇒ 盘上看不出开没开, 只能靠元数据/面板。这里钉四件事:
             (f1) 口径开着时两条都生效, 且退火终点**不是 0** (0 = 把稠密信号关掉);
             (f2) 和棋惩罚是**终局量级的比例**, 于是"和"永远严格优于"输"
                  (写死 -0.1 会与终局 0.15 打架 ⇒ 拿和棋换赌博);
             (f3) 口径关掉时两条都回到"关" (否则不再与 mlp 逐位相同);
             (f4) 衰减窗口是活的 (不是一次性开关)。
        */
        int decayEp = -1;
        float alphaTo = -1.0f, drawFrac = -1.0f;
        CB::antiHackValuesOf(CB::AGENT_PPOMCTS_MLP_KILL, &decayEp, &alphaTo, &drawFrac);
        std::printf("     防黑客: 衰减窗口=%d 局 终点α=%.2f 和棋比例=%.2f (= 终局 %.4f)\n",
                    decayEp, (double)alphaTo, (double)drawFrac,
                    (double)(drawFrac * ts));
        check(decayEp > 0, "(f1) 塑形衰减生效 (放大必须配安全阀)");
        check(alphaTo > 0.0f,
              "(f1) 退火终点 > 0 (退到 0 会把稠密信号整个关掉)");
        /*
           [2026-11 实测] **和棋惩罚出厂必须是关着的**。
           同 seed=555 / 同起点 / 各训 50 局 / 配对 100 局, 只切换这一个旋钮:
               关: 臂A 35胜 28和 37负 | 臂B 37胜 28和 35负 (A 48.6%)
               开: 臂A 44胜 21和 35负 | 臂B 35胜 21和 44负 (A 55.7%)
           ⇒ 和棋 −7 而**负局 +9**: 被压掉的和棋变成输局 (工程记过的 C3 形状)。
           所以这里断言的是 **==0**, 而不是"有惩罚"。这条断言的意义是:
           谁以后想打开它, 必须先看到这组读数, 并且先跑 >=3 个 seed。
        */
        check(drawFrac == 0.0f,
              "(f2) 和棋惩罚**出厂关** (实测: 和棋−7 而负局+9 = 把和棋换成输局)");
        /* 机制仍然活的: 把旋钮设上, 值必须按"终局量级的比例"算出来 */
        {
            Chess envF;
            envF.reset();
            PPOMCTSAgent probe(envF, 64, 0.99f, 0.001f, 1.414f, 64, 0.1f,
                               /*withGrad=*/false, RL::PPO::Backbone::MlpExperts);
            probe.greedyKill = true;
            probe.greedyTerminalScale = ts;
            probe.drawRewardFraction = -0.1f;
            const double onVal = (double)probe.drawTerminalValue();
            std::printf("     打开后: 和棋=%.4f (输=%.2f) ⇒ 和棋仍是输的 %.0f%%\n",
                        onVal, -(double)ts, 100.0 * onVal / -(double)ts);
            check(std::fabs(onVal - (-0.1 * (double)ts)) < 1e-6
                      && onVal > -(double)ts,
                  "(f2) 旋钮是活的: 和棋值 = fraction × 终局量级, 且严格优于输棋");
            probe.drawRewardFraction = 0.0f;
            check(probe.drawTerminalValue() == 0.0f,
                  "(f2) 关掉后和棋值恰好 0.0f (与改动前逐位相同)");
        }
        check(decayEp > 0, "(f4) 衰减窗口是活的 (>0 ⇒ α 会从口径值降到终点)");
    }

    /* ========================================================================
     *  [10b] 四个系数**真的**作用在奖励与势能上 (行为级, 不只看元数据)
     * ========================================================================
     *  上面 [10] 钉的是"口径元数据对不对"; 这一节钉的是"把这些数写进 agent 之后,
     *  computeReward / potentialOf / terminalRewardScale 真的跟着变"。两者缺一不可 ——
     *  本工程栽过不止一次"旋钮有值、代码没读"的静默失效。
     *
     *  为什么这一节可以做得这么直接: `PPOMCTSAgent` 的奖励函数是 `public` 的纯函数
     *  (`computeReward` 只读 `s.nextId` 与 `chess.stones[]`, `potentialOf` 只读棋盘),
     *  所以不需要跑搜索就能逐条对账; 而"跑一局看棋风"是棋力测试的事, 不是接线测试的事。
     * ======================================================================== */
    std::printf("\n--- [10b] 行为级: 四个系数真的改变奖励/势能 ---\n");
    {
        using CB = ChessBoard;
        Chess board;
        board.reset();

        /* 参照臂: 界面上的 mlp 那一支 (同一个骨干, 老奖励) */
        PPOMCTSAgent refMlp(board, 64, 0.99f, 0.001f, 1.414f, 64, 0.1f,
                            /*withGrad=*/false, RL::PPO::Backbone::MlpExperts);
        /* 被测臂: 同一个骨干 + 从元数据搬过来的贪婪口径 (与 GUI 做的是同一件事) */
        PPOMCTSAgent kill(board, 64, 0.99f, 0.001f, 1.414f, 64, 0.1f,
                          /*withGrad=*/false, RL::PPO::Backbone::MlpExperts);
        bool on = false;
        float mc = 0.0f, cb2 = 0.0f, ts = 1.0f, pw = 1.0f, sa = 1.0f;
        CB::greedyKillValuesOf(CB::AGENT_PPOMCTS_MLP_KILL, &on, &mc, &cb2, &ts, &pw, &sa);
        kill.greedyKill          = on;
        kill.greedyMaterialCoef  = mc;
        kill.greedyCaptureBonus  = cb2;
        kill.greedyTerminalScale = ts;
        kill.greedyPosWeight     = pw;
        kill.greedyShapingAlpha  = sa;

        check(refMlp.greedyKill == false, "(0) 参照臂默认**不**开贪婪口径 (类默认 = 老口径)");
        std::printf("     终局缩放: mlp=%.2f | 贪婪=%.2f\n",
                    (double)refMlp.terminalRewardScale(), (double)kill.terminalRewardScale());
        check(refMlp.terminalRewardScale() == 1.0f
                  && std::fabs(kill.terminalRewardScale() - ts) < 1e-6f,
              "(1) terminalRewardScale: mlp 恒 1.0 / 贪婪 = 终局系数");
        std::printf("     势能强度 α: mlp=%.2f | 贪婪=%.2f\n",
                    (double)refMlp.shapingAlphaEffective(),
                    (double)kill.shapingAlphaEffective());
        check(refMlp.shapingAlphaEffective() == 1.0f
                  && std::fabs(kill.shapingAlphaEffective() - sa) < 1e-6f,
              "(1) shapingAlphaEffective: mlp 走 shapingAlpha / 贪婪走 greedyShapingAlpha");

        /* ---- 吃子奖励 ---- */
        int cheId = -1, maId = -1, jiangId = -1;
        for (int i = 0; i < 32; i++) {
            const Stone *st = board.stones[i];
            if (st == nullptr || !st->alive || st->color != Stone::COLOR_BLACK) { continue; }
            if (st->type == Stone::TYPE_CHE && cheId < 0)   { cheId = st->id; }
            if (st->type == Stone::TYPE_MA  && maId < 0)    { maId = st->id; }
            if (st->type == Stone::TYPE_JIANG && jiangId < 0) { jiangId = st->id; }
        }
        Step eatChe;
        eatChe.nextId = cheId;
        Step eatMa;
        eatMa.nextId = maId;
        Step eatJiang;
        eatJiang.nextId = jiangId;
        Step quiet;                      /* nextId = 0 = 无吃子 (默认构造) */
        quiet.nextId = Stone::ID_NONE;

        const float refChe   = refMlp.computeReward(eatChe, Stone::COLOR_RED);
        const float killChe  = kill.computeReward(eatChe, Stone::COLOR_RED);
        const float refMa    = refMlp.computeReward(eatMa, Stone::COLOR_RED);
        const float killMa   = kill.computeReward(eatMa, Stone::COLOR_RED);
        const float refQuiet = refMlp.computeReward(quiet, Stone::COLOR_RED);
        const float killQuiet = kill.computeReward(quiet, Stone::COLOR_RED);
        const float refJiang = refMlp.computeReward(eatJiang, Stone::COLOR_RED);
        const float killJiang = kill.computeReward(eatJiang, Stone::COLOR_RED);
        std::printf("     吃車: mlp=%.4f 贪婪=%.4f (期望 %.4f)\n",
                    (double)refChe, (double)killChe,
                    (double)(mc * Stone::value_che + cb2 + REWARD_STEP_COST));
        std::printf("     吃馬: mlp=%.4f 贪婪=%.4f | 不吃子: mlp=%.4f 贪婪=%.4f\n",
                    (double)refMa, (double)killMa, (double)refQuiet, (double)killQuiet);
        std::printf("     吃将: mlp=%.4f 贪婪=%.4f (都只给每步代价 —— 终局另算)\n",
                    (double)refJiang, (double)killJiang);
        check(killChe > refChe, "(2) 吃車的即时奖励被抬高 (材质系数生效)");
        check(std::fabs((double)killChe
                        - (double)(mc * Stone::value_che + cb2 + REWARD_STEP_COST)) < 1e-5,
              "(2) 贪婪吃子奖励 == 系数 x 子力 + 每子定额 + 每步代价 (公式对账)");
        check(killMa > refMa, "(2) 吃馬同样被抬高");
        check(killQuiet == refQuiet && quiet.nextId == Stone::ID_NONE,
              "(2) 不吃子时两支完全一致 (只差每步代价)");
        /* 吃将不单设奖励: 它是终局, 由第 (1) 条的缩放承担 (与默认口径同一纪律) */
        check(std::fabs((double)killJiang - (double)REWARD_STEP_COST) < 1e-6,
              "(2) 吃将不单设即时奖励 (终局由 terminalRewardScale 承担)");

        /* ---- 势能: 界面口径是**稠密**的 (与 mlp 同一份 Φ); 位置权重拨到 0 才只剩材质 ---- */
        /*
           [2026-11 调优] 这一节的方向被**反过来了**, 因为第一版把"弱化杀将"实现成
           "把位置/将安全项从 Φ 里摘掉", 而那恰好是**唯一逐手变化**的成分 ⇒ 稠密化被关掉。
           现在的口径是 posWeight = 1 (Φ 与 mlp **逐位相同**), 稠密化才成立:
               位置权重 1 -> 安静着法 |ΔΦ|>1e-3 占 100%, |target|>0.1 占 53.9%
               位置权重 0 -> 0%, 0%   (probe_kill_reward 的实测)
           所以这里断言: 界面口径下两支的 Φ **逐位相同**; 只有把权重拨到 0 才退化成纯材质。
        */
        Stone *victim = board.stones[cheId];
        const double removedValue = (victim != nullptr) ? victim->value : 0.0;
        if (victim != nullptr) { victim->alive = 0; }   /* 直接摘掉一个黑車, 制造材质差 */
        const double matDiff = removedValue;            /* 红方视角 = 对方少一个車 */

        const float refPhi  = refMlp.potentialOf(Stone::COLOR_RED);
        const float killPhi = kill.potentialOf(Stone::COLOR_RED);
        const float expectMatPhi = (float)std::tanh(matDiff / (double)REWARD_POTENTIAL_SCALE);
        std::printf("     势能 Φ (红走, 黑少一車): mlp=%.4f 贪婪=%.4f (纯材质式 %.4f)\n",
                    (double)refPhi, (double)killPhi, (double)expectMatPhi);
        check(std::fabs((double)killPhi - (double)refPhi) < 1e-5,
              "(3) 界面口径下贪婪 Φ 与 mlp **逐位相同** (稠密化的前提: Φ 逐手变化)");
        check(killPhi > 0.0f, "(3) 占优方的 Φ 为正 (走子方视角的符号对)");

        /* 剂量旋钮: 位置权重 0 ⇒ 退化成纯材质势能 (这一档正是"稠密化被关掉"的样子) */
        kill.greedyPosWeight = 0.0f;
        const float killPhiMat = kill.potentialOf(Stone::COLOR_RED);
        std::printf("     posWeight=0 时的 Φ = %.4f (纯材质式 %.4f) —— 剂量旋钮是活的\n",
                    (double)killPhiMat, (double)expectMatPhi);
        check(std::fabs((double)killPhiMat - (double)expectMatPhi) < 1e-4,
              "(3) posWeight=0 ⇒ Φ == tanh(材质差/2) (这就是安静着法零信号的那一档)");
        kill.greedyPosWeight = pw;      /* 复原 */

        /* ---- (4) 面板可读证据: 自检报告里必须有"贪婪杀敌"那一节 ---- */
        /*
           这一支与 mlp **结构完全相同**、权重文件只差前缀 ⇒ "它到底跑的是哪一套奖励"
           在界面上唯一看得见的证据就是自检报告里的那几行。所以它必须存在, 而且必须
           **只**在开着的时候出现 (老 agent 的报告逐字不变)。
        */
        const std::string killRep = kill.selfCheckReport();
        const std::string refRep  = refMlp.selfCheckReport();
        const bool killShows = killRep.find("奖励 (贪婪杀敌): 开") != std::string::npos;
        const bool refHides  = refRep.find("奖励 (贪婪杀敌): 关") != std::string::npos;
        std::printf("     自检面板: 贪婪支有'开'那一节=%d | 对照臂写'关'=%d\n",
                    (int)killShows, (int)refHides);
        check(killShows, "(4) 贪婪杀敌的自检报告印出四个系数 (面板上唯一的可读证据)");
        check(refHides, "(4) 对照臂的报告写明'关' (老 agent 的口径不被误读)");
    }

    /* ========================================================================
     *  [11] [2026-11 防黑客] 塑形衰减 / 和棋值 / PBRS 一致性 (纯单测, 秒级)
     * ========================================================================
     *  这三条都是"不进权重文件"的训练口径, 所以只能靠单测钉住。逐项:
     *   (a) α 退火**轨迹**: totalEpisodes 从 0 到窗口, α 必须线性落到终点后**夹住**;
     *   (b) 关掉衰减 ⇒ α 恒为口径值 (与改动前逐位相同);
     *   (c) 和棋值 = fraction × 终局量级; fraction=0 时**恰好** 0.0f (逐位);
     *   (d) **PBRS 一致性**: `applyPotentialShaping` 与 `finalPhiScaled` 必须用**同一个**
     *       α —— 这一条如果坏掉, 塑形就不再是势能塑形 (工程 O6 那轮栽过一次同类问题),
     *       而它在退火期间**每局都在变**, 所以必须显式验。
     * ======================================================================== */
    std::printf("\n--- [11] 防黑客口径的不变量 ---\n");
    {
        Chess env11;
        env11.reset();
        PPOMCTSAgent ag(env11, 64, 0.99f, 0.001f, 1.414f, 64, 0.1f,
                        /*withGrad=*/false, RL::PPO::Backbone::MlpExperts);
        ag.greedyKill = true;
        ag.greedyShapingAlpha = 2.0f;
        ag.greedyTerminalScale = 0.15f;

        /* ---- (a) 退火轨迹 ---- */
        ag.shapingDecayEpisodes = 100;
        ag.shapingAlphaTo = 1.0f;
        const int probes[] = {0, 25, 50, 75, 100, 500};
        const float expect[] = {2.0f, 1.75f, 1.5f, 1.25f, 1.0f, 1.0f};
        std::printf("     α 退火轨迹 (窗口 100 局, 2.0 -> 1.0):\n");
        bool decayOk = true;
        for (int k = 0; k < 6; k++) {
            ag.totalEpisodes = probes[k];
            const float a = ag.shapingAlphaEffective();
            std::printf("       已练 %3d 局 -> α=%.3f (期望 %.3f)\n",
                        probes[k], (double)a, (double)expect[k]);
            if (std::fabs(a - expect[k]) > 1e-5f) { decayOk = false; }
        }
        check(decayOk, "(a) α 线性退火到终点并被夹住 (窗口外不再下降)");

        /* ---- (b) 关掉衰减 ---- */
        ag.shapingDecayEpisodes = 0;
        ag.totalEpisodes = 100000;
        std::printf("    关闭衰减后 (已练 10 万局) α=%.3f\n",
                    (double)ag.shapingAlphaEffective());
        check(std::fabs(ag.shapingAlphaEffective() - 2.0f) < 1e-6f,
              "(b) 关闭衰减 ⇒ α 恒为口径值 (与改动前逐位相同)");

        /* ---- (c) 和棋值 ---- */
        ag.drawRewardFraction = -0.1f;
        const float dv = ag.drawTerminalValue();
        std::printf("     和棋值: fraction=-0.1 x 终局 0.15 = %.4f\n", (double)dv);
        check(std::fabs(dv - (-0.015f)) < 1e-6f, "(c) 和棋值 = fraction × 终局量级");
        ag.drawRewardFraction = 0.0f;
        check(ag.drawTerminalValue() == 0.0f, "(c) fraction=0 ⇒ 和棋值恰好 0.0f (逐位不变)");

        /* ---- (d) PBRS 一致性: 两处必须用同一个 α ---- */
        /*
           构造一条两步轨迹: Φ(s1)=0.3, Φ(s2)=0.1, 首手前势能 m_phiInit=0.2。
           期望 (推导见 stone.h):
             reward'_i = reward_i + α·Φ(s_i) + γ·α·Φ(s_{i+1})
             finalPhi  = α·Φ(s_end)
           两者都取**当前** α; 若一处用了退火前、另一处用了退火后, 下面的对账会红。
        */
        ag.drawRewardFraction = 0.0f;
        ag.shapingDecayEpisodes = 100;
        ag.totalEpisodes = 50;                  /* 此刻 α 应为 1.5 */
        const float aNow = ag.shapingAlphaEffective();
        ag.m_phiInit = 0.2f;
        std::vector<RL::Step> traj;
        RL::Tensor st(PPOMCTSAgent::STATE_DIM, 1);
        st.fill(0.0f);
        RL::Tensor ac(PPOMCTSAgent::ACTION_DIM, 1);
        ac.fill(0.0f);
        traj.emplace_back(st, ac, 0.0f);
        traj.back().potential = 0.3f;
        traj.emplace_back(st, ac, 0.0f);
        traj.back().potential = 0.1f;
        ag.applyPotentialShaping(traj);
        const float expectFirst = (float)(aNow * 0.2 + (double)ag.gamma * aNow * 0.3);
        const float expectSecond = (float)(aNow * 0.3 + (double)ag.gamma * aNow * 0.1);
        const float finalPhi = ag.finalPhiScaled(traj);
        std::printf("     PBRS @α=%.2f: r0=%.4f(期望 %.4f) r1=%.4f(期望 %.4f) finalΦ=%.4f(期望 %.4f)\n",
                    (double)aNow, (double)traj[0].reward, (double)expectFirst,
                    (double)traj[1].reward, (double)expectSecond,
                    (double)finalPhi, (double)(aNow * 0.1f));
        check(std::fabs(traj[0].reward - expectFirst) < 1e-5f
                  && std::fabs(traj[1].reward - expectSecond) < 1e-5f,
              "(d) applyPotentialShaping 用的是当前(退火后)的 α");
        check(std::fabs(finalPhi - aNow * 0.1f) < 1e-5f,
              "(d) finalPhiScaled 用的是**同一个** α (边界项与塑形项不打架)");
        ag.shapingDecayEpisodes = 0;   /* 复原 */
    }

    /* ========================================================================
     *  [12] [2026-12] **每个 PPO 变体都吃同一份推理口径**
     * ========================================================================
     *  为什么要有这一节: 2026-12 的三次默认值改动（`leafHandK` 400→2.0 的量纲修正、
     *  `c_puct` 1.414→0.7、叶子评估换 `evaluatePositional()`）**都只落在
     *  `makePpomctsVariant()` 这一个函数里** —— 而 `PPOMCTSConvAgent` 那一支原来是
     *  `if (sp->convClass) return new PPOMCTSConvAgent(..., 1.414f, ...)`，
     *  **提前 return 把上面三段全跳过了** ⇒ conv agent 静默停在旧口径（b=0、c_puct=1.414、
     *  叶子评估只走 evaluate()）。"某一支悄悄不吃新口径"这种事只能靠断言钉住。
     *
     *  ⚠ 刻意不给 `AGENT_PPOMCTS_TOKMOE_SHARED` 建实例: 它的共享 trunk 是 153 M 参数
     *  （actor+critic 一起约 1.2 GB）—— 这个快测里建它会把耗时和内存都抬一个量级。
     *  它不是"口径豁免"，只是这一节不建它（构造路径与其它变体完全相同，见表里那一行）。
     * ======================================================================== */
    std::printf("\n--- [12] PPO 变体的推理口径一致 (b=1.0 / K=2.0 / 局面项 / c_puct=0.7) ---\n");
    {
        Chess env12;
        env12.reset();
        /* 构造默认值（类本身）: b 仍为 0（默认路径不变），其余三项是 2026-12 的新默认 */
        {
            PPOMCTSAgent plain(env12, 64, 0.99f, 0.001f, /*cpuct=*/0.7f, 64, 0.1f,
                               /*withGrad=*/false, RL::PPO::Backbone::MlpExperts);
            std::printf("     类默认: K=%.2f positional=%d auto=%d b=%.2f\n",
                        (double)plain.leafHandK, (int)plain.leafHandPositional,
                        (int)plain.leafHandKAuto, (double)plain.leafHandBlend);
            check(plain.leafHandK == 2.0f, "类默认 leafHandK == 2.0 (= 势能 REWARD_POTENTIAL_SCALE)");
            check(plain.leafHandPositional, "类默认 leafHandPositional == true (含将安全/空间/机动性/士象)");
            check(!plain.leafHandKAuto, "类默认 leafHandKAuto == false (auto 的依据已作废)");
            check(plain.leafHandBlend == 0.0f, "类默认 leafHandBlend 仍 == 0 (默认路径一个字节不变)");
        }
        /* 界面构造点: 每个变体都必须拿到同一份口径 */
        const ChessBoard::AgentType kTypes[] = {
            ChessBoard::AGENT_PPOMCTS,             /* seq (2d)              */
            ChessBoard::AGENT_PPOMCTS_MLP,         /* mlp                   */
            ChessBoard::AGENT_PPOMCTS_CONV,        /* **独立类** ConvDense  */
            ChessBoard::AGENT_PPOMCTS_SEQMLP,
            ChessBoard::AGENT_PPOMCTS_TOKMOE,
            ChessBoard::AGENT_PPOMCTS_SEQPLAIN,
            ChessBoard::AGENT_PPOMCTS_SEQLOOP,
            ChessBoard::AGENT_PPOMCTS_MLP_COT,
            ChessBoard::AGENT_PPOMCTS_MLP_KILL,
            ChessBoard::AGENT_PPOMCTS_TOKMOE_KILL,
            /* [2026-12-18] MoE 卷积残差 + 思维链 (ConvExperts + 实测档) */
            ChessBoard::AGENT_PPOMCTS_CONV_MOE_COT
        };
        const int kN = (int)(sizeof(kTypes) / sizeof(kTypes[0]));
        for (int i = 0; i < kN; i++) {
            PPOMCTSAgent *ag = makePpomctsVariant(env12, kTypes[i]);
            if (ag == nullptr) {
                check(false, "makePpomctsVariant 返回 nullptr");
                continue;
            }
            const double b = (double)ag->leafHandBlend;
            const double k = (double)ag->leafHandK;
            const bool pos = ag->leafHandPositional;
            const double c = (double)ag->c_puct;
            std::printf("     %-28s b=%.2f K=%.2f 局面项=%d c_puct=%.2f\n",
                        ChessBoard::agentDisplayNameOf(kTypes[i]).toUtf8().constData(),
                        b, k, (int)pos, c);
            /*
               ⚠ `c_puct` 是 **float** 成员: `(double)0.7f` 是 0.699999988…，与字面 0.7 不等
               —— 第一版这里就写了 `c == 0.7`，于是 10 个变体**全部假失败**（读数明明都是 0.70）。
               规则 4 的"两侧的值要印出来"当场就把它看出来了。
            */
            check(b == 1.0 && k == 2.0f && pos && std::fabs(c - 0.7) < 1e-6,
                  "PPO 变体的界面构造点给出同一份推理口径 (b=1/K=2/局面项/c_puct=0.7)");
            delete ag;
        }
        /*
           [2026-12-20 R15] conv-dense 那一支的**形态**必须与盘上的检查点一致。
           为什么是闸门: 盘上 `weights/ppomcts_conv_dense_agent.dat` 是 **32 通道 / 6 块**
           （actor 698,775 参数），而台架曾经对所有骨干一律取 64 通道 ⇒ 载入必被形状指纹拒
           （网络 872,119 vs 文件 698,775）。界面这一支是 `PPOMCTSConvAgent`，它必须就是
           32/6 —— 否则界面与台架/训练器三者又会各自漂一档。
        */
        {
            PPOMCTSAgent *ag = makePpomctsVariant(env12, ChessBoard::AGENT_PPOMCTS_CONV);
            if (ag == nullptr) {
                check(false, "makePpomctsVariant(AGENT_PPOMCTS_CONV) 返回 nullptr");
            } else {
                std::printf("     conv-dense 形态: 骨干=%s 通道=%d 块=%d actor 参数=%lld\n",
                            RL::PPO::backboneKey(ag->getBackbone()), ag->ppo.expertHidden,
                            ag->ppo.convBlocks, ag->ppo.actorParamCount());
                check(ag->getBackbone() == RL::PPO::Backbone::ConvDense,
                      "AGENT_PPOMCTS_CONV 是 ConvDense (无 MoE 的深卷积主干)");
                check(ag->ppo.expertHidden == RL::PPO_CONV_CHANNELS &&
                      ag->ppo.convBlocks == RL::PPO::PPO_CONV_DENSE_BLOCKS,
                      "conv-dense 通道数/块数 == 32 / 6 (与盘上检查点同一档)");
                check(ag->ppo.actorParamCount() == 698775LL,
                      "conv-dense actor 参数量 == 698,775 (= ppomcts_conv_dense_agent.dat_actor 的形态)");
                delete ag;
            }
        }
        /*
           [2026-12-20 R8 尾项] tok-moe-shared 那一支的形态：`SeqTokenMoeShared` +
           **hierPolicy/thinkingHead 两个小头** + **2d 位置编码**（三者都改权重布局/参数量）。
           实测三个数（免得下一个人再"载不进"）：
             * 界面这一支（hier+think+2d）= **803,992**（下面断言的值）；
             * 台架不带 `--hier/--think` 建出来 = 797,947（形状指纹与盘上检查点不符 ⇒ 拒载，
               所以它必须带 `--hier-ppo-a=1 --think-ppo-a=1` 才载得进）；
             * `train_bc` 构造那一刻（**还没**套 2d）= 808,536 —— 2d 比 1d 每处少 4,544
               (= (90−19)×64)，`--pos=2d` 一加就落到 803,992，与界面同一形态。
           盘上 `weights/ppomcts_tokmoe_shared_agent.dat` 是 2026-12-20 用
           `train_bc --agent=ppo-tokmoe-shared --pos=2d --positions=2000 --depth=3 --epochs=8`
           训出来的（BC 留出 CE 3.7938 → 2.6123、top-1 39.75%）。
        */
        {
            PPOMCTSAgent *ag = makePpomctsVariant(env12, ChessBoard::AGENT_PPOMCTS_TOKMOE_SHARED);
            if (ag == nullptr) {
                check(false, "makePpomctsVariant(AGENT_PPOMCTS_TOKMOE_SHARED) 返回 nullptr");
            } else {
                std::printf("     tok-moe-shared 形态: 骨干=%s paramCount=%lld actor=%lld\n",
                            RL::PPO::backboneKey(ag->getBackbone()),
                            (long long)ag->ppo.paramCount(),
                            (long long)ag->ppo.actorParamCount());
                check(ag->getBackbone() == RL::PPO::Backbone::SeqTokenMoeShared,
                      "AGENT_PPOMCTS_TOKMOE_SHARED 是 SeqTokenMoeShared");
                check(ag->ppo.paramCount() == 803992LL,
                      "tok-moe-shared paramCount == 803,992 (hier+think+2d = 盘上检查点的形态)");
                delete ag;
            }
        }
    }

    /* ================================================================
     *  [2026-12-25] **行为克隆 ↔ 策略目标**（用户口径："行为克隆走 SFT，行为克隆关闭走 RL"）
     * ================================================================
     *  三件事必须钉住（少一条就会出现"界面以为在跑 RL、其实是 SFT"这种静默错配）:
     *    (1) hint 未设置 (-1) ⇒ **一个字段都不动** ⇒ 命令行/台架/单测路径逐位不变;
     *    (2) BC 关 (0) ⇒ `ClippedPpo` (真 PPO) **并且**带着量到有效的那一配
     *        (搜索根 Q 基线 / β=1 / 丢弃 A<0 / λ=0.95);
     *    (3) BC 开 (>0) ⇒ `Distill` (SFT: 监督蒸馏)。
     */
    {
        std::printf("\n[BC↔策略目标] 行为克隆开 ⇒ SFT(监督蒸馏); 关 ⇒ RL(真 PPO + 有效那一配)\n");
        Chess env30;
        env30.reset();

        /* (1) 未设置 ⇒ 不动 */
        PPOMCTSAgent::setBcTrainingHint(-1);
        PPOMCTSAgent ag30(env30, 32, 0.99f, 0.001f, 0.7f, 32, 0.1f, /*withGrad=*/false);
        check(ag30.ppo.policyObjective == RL::PPO::PolicyObjective::Distill,
              "hint=-1 (未设置) ⇒ 新 agent 仍是库默认 Distill (命令行/台测逐位不变)");
        check(ag30.ppo.ppoAdvSource == 0 && ag30.ppo.ppoAdvBeta == 0.0f,
              "hint=-1 ⇒ 三个 PPO 旋钮也保持库默认 (没被偷偷改掉)");

        /* (2) BC 关 ⇒ RL + 有效那一配 */
        PPOMCTSAgent::setBcTrainingHint(0);
        const RL::PPO::PolicyObjective o0 = ag30.applyTrainingObjectiveFromHint();
        check(o0 == RL::PPO::PolicyObjective::ClippedPpo,
              "行为克隆关 ⇒ policyObjective = ClippedPpo (RL/真 PPO)");
        check(ag30.ppo.ppoAdvSource == 1,
              "RL: 优势基线 = **搜索根 Q** (ppoAdvSource == 1)");
        check(ag30.ppo.ppoAdvBeta == 1.0f, "RL: AWR β == 1.0");
        check(ag30.ppo.ppoAdvDropBelow == 0.0f, "RL: 丢弃 A<0 (ppoAdvDropBelow == 0)");
        check(std::fabs((double)ag30.ppo.ppoGaeLambda - 0.95) < 1e-6, "RL: GAE λ == 0.95");
        std::printf("    %s\n", ag30.trainingObjectiveLine().c_str());

        /* (3) BC 开 (老师深度 2) ⇒ SFT */
        PPOMCTSAgent::setBcTrainingHint(2);
        const RL::PPO::PolicyObjective o2 = ag30.applyTrainingObjectiveFromHint();
        check(o2 == RL::PPO::PolicyObjective::Distill,
              "行为克隆开 (深度 2) ⇒ policyObjective = Distill (SFT/监督蒸馏)");
        std::printf("    %s\n", ag30.trainingObjectiveLine().c_str());

        /* (4) 还原成未设置 ⇒ 之后的调用不再改任何东西 */
        PPOMCTSAgent::setBcTrainingHint(-1);
        ag30.ppo.policyObjective = RL::PPO::PolicyObjective::ClippedPpo;
        ag30.ppo.ppoAdvBeta = 0.25f;
        ag30.applyTrainingObjectiveFromHint();
        check(ag30.ppo.policyObjective == RL::PPO::PolicyObjective::ClippedPpo &&
                  ag30.ppo.ppoAdvBeta == 0.25f,
              "hint=-1 ⇒ applyTrainingObjectiveFromHint 一个字段都不动 (逐位不变)");
        PPOMCTSAgent::setBcTrainingHint(0);   /* 收尾: 把进程级开关还原成界面默认 (BC 关) */
    }

    /*
       ================================================================= [critic 账]
       [2026-12-26] 这一轮把"critic 现在值多少"查清了: 默认口径 (b=1.0 + 优势基线=搜索根 Q) 下
       它在**决策路径上是 0 次前向**、**优势基线也不用它**, 只剩"截断局末步自举"一个用途
       (读数与判据见 agent_strength_eval_2026_12.md §17.5)。这一节钉三件事:
         (1) 面板那行 `critic 用途` 必须把这三段事实印出来 (否则界面看不出它在不在干活);
         (2) 两个界面旋钮 (`CHESS_PPO_BOOTSTRAP` / `CHESS_PPO_VALUE_MIX`) 默认**一个字段都不动**
             —— 不设环境变量时 truncationBootstrap 保持 true、valueMixSearch 保持 0;
         (3) 设了环境变量才生效 (拒绝 > 静默退化: 值越界会被夹回 [0,1])。
    */
    std::printf("\n[critic 账] 面板要能看出 critic 在不在干活 + 两个界面旋钮 (env)\n");
    {
        Chess env31;
        env31.reset();
        PPOMCTSAgent::setBcTrainingHint(0);        /* 界面默认: 行为克隆关 ⇒ RL */
        PPOMCTSAgent ag31(env31, 32, 0.99f, 0.001f, 0.7f, 32, 0.1f, /*withGrad=*/false);
        ag31.leafHandBlend = 1.0f;                 /* 界面叶子口径 (applyPpoLeafProtocol 的值) */
        ag31.applyTrainingObjectiveFromHint();

        const std::string cu = ag31.criticUsageLine();
        std::printf("    %s\n", cu.c_str());
        check(cu.find("0 次前向") != std::string::npos,
              "面板行写明: 决策路径 **0 次** critic 前向 (b=1.0 ⇒ 叶子走 leafHandOnly)");
        check(cu.find("搜索根Q") != std::string::npos,
              "面板行写明: 优势基线 = **搜索根 Q** (不是 critic 的 V)");
        check(cu.find("退回critic步数=0") != std::string::npos,
              "面板行带**退回 critic 的步数**计数器 (证明基线真的没用 critic)");
        check(cu.find("截断自举=**用它的 ±V**") != std::string::npos,
              "面板行写明: critic 唯一还在用的地方 = 截断局末步自举");

        /* (2) 不设环境变量 ⇒ 两个字段保持类默认 (逐位不变) */
        check(ag31.truncationBootstrap == true,
              "不设 CHESS_PPO_BOOTSTRAP ⇒ truncationBootstrap 仍是 true (逐位不变)");
        check(ag31.valueMixSearch == 0.0f,
              "不设 CHESS_PPO_VALUE_MIX ⇒ valueMixSearch 仍是 0 (逐位不变)");

        /* (3) 设了就生效 —— 并且值越界会被夹回 [0,1] (不许静默变成别的口径) */
        _putenv_s("CHESS_PPO_BOOTSTRAP", "0");
        _putenv_s("CHESS_PPO_VALUE_MIX", "7.5");
        ag31.applyTrainingObjectiveFromHint();
        check(ag31.truncationBootstrap == false,
              "CHESS_PPO_BOOTSTRAP=0 ⇒ 截断自举关 (截断局 target=0, critic 彻底不出场)");
        check(ag31.valueMixSearch == 1.0f,
              "CHESS_PPO_VALUE_MIX=7.5 ⇒ 夹回 1.0 (不静默接受越界值)");
        const std::string cu2 = ag31.criticUsageLine();
        std::printf("    %s\n", cu2.c_str());
        check(cu2.find("截断自举=关") != std::string::npos &&
                  cu2.find("混搜索根Q") != std::string::npos,
              "面板行跟着变 (自举关 + value 目标混搜索 Q) ⇒ 旋钮与读数同一来源");
        _putenv_s("CHESS_PPO_BOOTSTRAP", "");
        _putenv_s("CHESS_PPO_VALUE_MIX", "");

        /* (4) 面板真的带这一行 (selfCheckReport 里能搜到) */
        const std::string rep = ag31.selfCheckReport();
        check(rep.find("critic 用途:") != std::string::npos,
              "自检面板 (selfCheckReport) 里真的有 `critic 用途:` 这一行");
    }

    std::printf("\n=== 断言 %d 条, 失败 %d 条 ===\n", g_total, g_fail);
    if (g_fail != 0) {
        std::printf("**接线错了**: 界面那一支的专家不是序列 Transformer —— "
                    "检查 CHESS_CORE_SEQ 是否真的带上了那四个宏 (见 CMakeLists)。\n");
    }
    return g_fail == 0 ? 0 : 1;
}
