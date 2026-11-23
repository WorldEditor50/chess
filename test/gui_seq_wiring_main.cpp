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
            /* [2026-11 O17] actor/critic 共享 trunk —— 新类型必须进这张表, 否则
               "它有显示名/有前缀/有文件清单" 这三条断言根本不会检查到它 */
ChessBoard::AGENT_PPOMCTS_TOKMOE_SHARED,
            /* [2026-11] MLP 专家 + 第一档思维链: 新类型必须进这张表, 否则"有显示名/
               有前缀/有文件清单"三条断言根本检查不到它 */
            ChessBoard::AGENT_PPOMCTS_MLP_COT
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
        const int ppoTokMoe = CB::agentSimsOf(CB::AGENT_PPOMCTS_TOKMOE);
        /* [2026-11 O17] 共享 trunk: 每模拟只跑一次骨干 ⇒ 预算**刻意**比 tok-moe 多 */
        const int ppoTokMoeShared = CB::agentSimsOf(CB::AGENT_PPOMCTS_TOKMOE_SHARED);
        const int mcts      = CB::agentSimsOf(CB::AGENT_MCTS);
        const int moe       = CB::agentSimsOf(CB::AGENT_SACAZ_MOE);
        const int ab        = CB::agentSimsOf(CB::AGENT_ALPHABETA);
        const int abL2      = CB::agentSimsOf(CB::AGENT_AB_L2);
        const int evab      = CB::agentSimsOf(CB::AGENT_EVAB);
        const int mixed     = CB::agentSimsOf(CB::AGENT_MIXED_POOL);
        std::printf("     PPO: seq=%d mlp=%d conv=%d seqmlp=%d seqplain=%d tokmoe=%d | "
                    "MCTS=%d SAC-MoE=%d\n",
                    ppoSeq, ppoMlp, ppoConv, ppoSeqMlp, ppoPlain, ppoTokMoe, mcts, moe);
        std::printf("     不用模拟预算的: AB=%d AB-L2=%d EVAB=%d 混合池=%d\n",
                    ab, abL2, evab, mixed);
        check(ppoSeq > 0 && ppoMlp > 0 && ppoConv > 0 && ppoSeqMlp > 0
                  && ppoPlain > 0 && ppoTokMoe > 0 && mcts > 0 && moe > 0,
              "(a) 用模拟预算的每支都 > 0");
        check(ab == 0 && abL2 == 0 && evab == 0 && mixed == 0,
              "(b) 不用模拟预算的每支恰好是 0 (显式, 不是漏填)");
        check(ppoSeq == ppoMlp && ppoMlp == ppoConv && ppoConv == ppoSeqMlp
                  && ppoSeqMlp == ppoPlain,
              "(c) PPO 的四支骨干预算刻意对齐 (等预算对弈的前提)");
        check(ppoTokMoe != ppoSeq,
              "(c) tok-moe 单独一档 (它每模拟贵 1.15x, 预算不同是刻意的)");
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
            /* [2026-11 O17] 共享 trunk: 有权重 (骨干只有一份) + 两个文件 */
            { CB::AGENT_PPOMCTS_TOKMOE_SHARED, "PPO-tokmoe-shared", true, true },
            /* [2026-11] MLP 专家 + 思维链: 有权重 + 两个文件 */
            { CB::AGENT_PPOMCTS_MLP_COT,   "PPO-mlp-cot",      true,  true  },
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
        /* 同一口径下: 拿档位的三支应该**同值**, 不拿档位的四支应该 verify=0/band=0 */
        bool v2 = true;
        int b2 = -1;
        CB::cotProfileValuesOf(CB::AGENT_PPOMCTS_TOKMOE, &v2, &b2);
        check(v2 == verify && b2 == band,
              "(a) token-MoE 与 MLP+思维链 拿到**同一份**口径");
        CB::cotProfileValuesOf(CB::AGENT_PPOMCTS_MLP, &v2, &b2);
        check(!v2 && b2 == 0, "(a) 对照臂 AGENT_PPOMCTS_MLP 一项都不拿");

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

    std::printf("\n=== 断言 %d 条, 失败 %d 条 ===\n", g_total, g_fail);
    if (g_fail != 0) {
        std::printf("**接线错了**: 界面那一支的专家不是序列 Transformer —— "
                    "检查 CHESS_CORE_SEQ 是否真的带上了那四个宏 (见 CMakeLists)。\n");
    }
    return g_fail == 0 ? 0 : 1;
}
