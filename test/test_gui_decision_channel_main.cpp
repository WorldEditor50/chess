#include <QApplication>
#include <QString>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>

#include "chessboard.h"

/*
   ================================================================
   [2026-11 Q2 界面级] 走**真实 GUI 决策路径**, 验证"决策样本通道"真的接上了
   ================================================================
   为什么要这一层 (unit 层已经有了 `test_decision_channel`):
   单元测试证明的是"agent 侧的通道"(recordDecisionSamples → 入池 → notifyGameResult 挂得上),
   但界面这一侧还有一道闸门 `ChessBoard::finishDecisionSearchPPO` ——
   它决定**什么时候**把 `recordDecisionSamples` 打开。闸门写错的话(比如跟 `searchLearningEnabled()`
   走, 而人机对局里 AI 是 `SIDE_FROZEN`), 单元测试全绿、界面那条通道仍然是死的。
   这正是本工程记录过的事故形态 ("没有可挂的真实决策样本 —— 这一局的输赢没有进学习回路")。

   做法: 用 `QT_QPA_PLATFORM=offscreen` 起无头 QApplication, 构造 ChessBoard,
   直接调 `aiThinkForAgentRaw(红, AGENT_PPOMCTS)` (界面那一支的**唯一**决策入口),
   然后从 `getAgentSelfCheck(AGENT_PPOMCTS)` 的面板文本里读回"入池 N 条"。
   ⚠ 这个测试**必须**在中文面板文本上做字符串匹配 —— 所以它同时是"面板读数可读"的断言:
     读数行被改名/删掉时它会红, 那正是提醒"改读数的人要同步这个测试"。
   ================================================================ */

namespace {

int g_fail = 0;
int g_checks = 0;

void check(bool cond, const char *what)
{
    g_checks++;
    if (!cond) {
        g_fail++;
        std::printf("  [FAIL] %s\n", what);
    }
}

/* 从面板文本里抽 "入池 <N> 条" / "抽取 <M> 次" 的数字; 找不到返回 -1 */
long long intAfter(const std::string &text, const char *anchor)
{
    const std::size_t p = text.find(anchor);
    if (p == std::string::npos) { return -1; }
    std::size_t i = p + std::string(anchor).size();
    while (i < text.size() && (text[i] == ' ' || text[i] == '\t')) { i++; }
    long long v = 0;
    bool any = false;
    while (i < text.size() && text[i] >= '0' && text[i] <= '9') {
        v = v * 10 + (text[i] - '0');
        any = true;
        i++;
    }
    return any ? v : -1;
}

} // namespace

int main(int argc, char *argv[])
{
    /* offscreen: CI/无显示会话也能跑 (这是"界面级测试能进 ctest"的前提) */
    qputenv("QT_QPA_PLATFORM", "offscreen");
    /* 固定种子: 断言虽然不依赖具体走法, 但"同一命令两次跑两次"应当是同一结果 (R1 的口径) */
    qputenv("CHESS_SEED", "20261120");
    QApplication app(argc, argv);

    const bool d1Mode = (argc > 1) && (std::string(argv[1]) == "--d1");

    std::printf("=== Q2 界面级: 决策样本通道 ===\n");

    ChessBoard board;
    board.setMatchMode(ChessBoard::MATCH_TRAIN);

    /*
       ===== [D1] 后台训练的跨轮回放池 (界面级) =====
       走真实控制面: setBgTrainCarryPool(true) → setBackgroundTrainRound(小) →
       startBackgroundTraining() → 等池跨轮被收回来 → stop。
       判据: `bgTrainPoolSize() > 0` 只可能在"一轮训练结束、守卫把池收回来"之后出现,
       所以它是"池活过了一轮"的唯一直接证据 (对照臂: carry=false 时它必须恒为 0)。
    */
    if (d1Mode) {
        std::printf("=== D1 界面级: 跨轮回放池 (逐分支) ===\n");
        /*
           为什么要逐分支跑: 10 个 PPO 分支里,**两种代码形态**混着 ——
           `PPOMCTSAgent clone(...)` 用 `clone.ppo`, 而 `std::unique_ptr<PPOMCTSAgent> clone`
           用 `clone->ppo`。接线写错形态时编译会报错, 但"接在错的分支上"编译不报错 ——
           所以每一支都得真的跑一轮看池有没有回来。这里挑三个代表 (基础 / MLP / token-MoE),
           正好覆盖两种形态与三套不同预算常量。
        */
        struct Arm { ChessBoard::AgentType type; const char *tag; };
        const Arm arms[] = {
            {ChessBoard::AGENT_PPOMCTS,        "ppomcts (clone.ppo)"},
            {ChessBoard::AGENT_PPOMCTS_MLP,    "mlp (clone.ppo)"},
            {ChessBoard::AGENT_PPOMCTS_TOKMOE, "tokmoe (clone->ppo)"},
        };
        board.setBackgroundTrainRound(1, 20, 4);   /* 1 局 × 20 手 × 4 模拟: 一轮一两秒 */
        for (int ai = 0; ai < (int)(sizeof(arms) / sizeof(arms[0])); ai++) {
            board.setAgentType(arms[ai].type);
            std::printf("  -- %s (模式=%d, 暂停=%d) --\n", arms[ai].tag,
                        (int)board.getMatchMode(), (int)board.isBackgroundTrainingPaused());
            for (int arm = 0; arm < 2; arm++) {
                const bool carry = (arm == 1);
                board.setBgTrainCarryPool(carry);
                board.startBackgroundTraining();
                std::size_t size = 0;
                for (int i = 0; i < 600; i++) {          /* 最多等 60 s/臂 */
                    size = board.bgTrainPoolSize();
                    if (size > 0) { break; }
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                }
                board.stopBackgroundTraining();
                std::printf("     carry=%d: 池 %zu 条\n", (int)carry, size);
                if (carry) {
                    check(size > 0, "[D1] 该分支 carry=开 ⇒ 一轮结束后池被收回来");
                } else {
                    check(size == 0, "[D1] 该分支 carry=关 (默认) ⇒ 池不跨轮, 恒为 0");
                }
            }
            /* 清空池, 免得上一支的样本让下一支的"carry=关"误判 */
            board.bgTrainPool().clear();
        }
        std::printf("%s: %d 项断言 / %d 失败\n",
                    (g_fail == 0) ? "PASS" : "FAIL", g_checks, g_fail);
        return (g_fail == 0) ? 0 : 1;
    }

    const std::string before =
        board.getAgentSelfCheck(ChessBoard::AGENT_PPOMCTS);
    const long long addsBefore = intAfter(before, "入池 ");
    /*
       ⚠ 首决策**之前**面板里没有这一行是**预期**的: 常驻 agent 是懒建的, 还没有实例时
       `getAgentSelfCheck` 返回的是"没有实例"的报告。第一版把这条写成了断言, 于是测试
       自己红了 —— 留下的教训: 面板读数的存在性依赖于"实例是否已建", 不能反过来断言。
    */
    std::printf("  决策前: 入池读数 = %lld %s\n", addsBefore,
                (addsBefore < 0) ? "(无实例 ⇒ 面板无该行, 预期行为)" : "");

    /* 走真实 GUI 决策入口 (`aiThinkForTest` 只是 `aiThinkForAgent` 的 public 转发,
       所以 finishDecisionSearchPPO 那道闸门照常生效) */
    const Step s = board.aiThinkForTest(Stone::COLOR_RED, ChessBoard::AGENT_PPOMCTS);
    std::printf("  决策: valid=%d (%d,%d)->(%d,%d)\n", (int)s.valid,
                s.pos.x, s.pos.y, s.nextPos.x, s.nextPos.y);
    check(s.valid, "aiThinkForAgentRaw 返回合法走法");

    const std::string after =
        board.getAgentSelfCheck(ChessBoard::AGENT_PPOMCTS);
    const long long addsAfter = intAfter(after, "入池 ");
    std::printf("  决策后: 入池读数 = %lld%s\n", addsAfter,
                (addsBefore >= 0) ? (" (增加 " + std::to_string(addsAfter - addsBefore) + ")").c_str() : "");
    check(addsAfter >= 0, "决策后面板可读 (实例已建 ⇒ 数据利用行存在)");
    /*
       这一条就是 Q2 的界面级判据: 走一次真实决策, 池里必须多出决策样本。
       新实例的池起点必为 0 (懒建 + 一轮一个), 所以"决策后 ≥ 1"就足够;
       如果拿得到决策前的读数, 再额外要求"确实增加了"。
       (改动前这条是 0 —— 池里没有 isDecision 样本, 人机终局无处可挂。)
    */
    check(addsAfter >= 1, "走一次 GUI 决策后池里有决策样本 (改动前是 0)");
    if (addsBefore >= 0) {
        check(addsAfter > addsBefore, "池内条数在决策后增加了");
    }

    /*
       ============================================================
       §[6] [2026-11 D4/D7/S1] 界面口径的池策略**真的接上了**
       ============================================================
       为什么必须在这里断言: D4/D7/D6 的类默认值全是"关"（逐位不变），
       真正生效的是界面层 `applyPpoBalance` 里的常量。而"界面开了没有"这件事
       以前完全无法从测试里看出来 —— 那正是本工程反复踩的"开关写了但没生效"。
       判据（面板文本）:
         * `池 N/2048`        ⇒ D4 的容量对齐生效（类默认是 20000）;
         * `上限 8, 启用`      ⇒ D7 的复用封顶生效;
         * `局面重复率 x%`     ⇒ S1 的读数在跑（界面在线池很小 ⇒ 应为 0.0%）;
         * `信息量拒绝 0.0%`   ⇒ D6 在界面默认关（换了就是换抽样分布, 要有据才开）。
    */
    {
        /*
           面板里"池 N/2048"这一段就是 D4 的证据。第一版写了个两整数解析器, 结果把
           `池 1/2048` 读成 0（解析器自己错了, 面板是对的）—— 又一次"读数工具骗人"。
           这里改成**直接找字面量**: 更笨, 但没有解析环节可以出错。
        */
        const std::size_t dl = after.find("数据利用");
        if (dl != std::string::npos) {
            std::printf("  面板原文(数据利用): %s\n", after.substr(dl, 160).c_str());
        }
        check(after.find("/2048") != std::string::npos,
              "[D4] 界面池容量被对齐到 2048 (类默认 20000 ⇒ 面板会显示 /20000)");
        check(after.find("/20000") == std::string::npos,
              "[D4] 面板里不再出现类默认容量 20000");
        check(after.find("上限 8, 启用") != std::string::npos,
              "[D7] 界面复用封顶 = 8 且处于启用态");
        check(after.find("抽样口径:") != std::string::npos,
              "[S1] 面板出现新的抽样口径行 (局面重复率/信息量拒绝/封顶跳过)");
        check(after.find("信息量拒绝 0.0%") != std::string::npos,
              "[D6] 界面默认不开信息量加权 (换了抽样分布才算生效)");
    }

    std::printf("%s: %d 项断言 / %d 失败\n", (g_fail == 0) ? "PASS" : "FAIL", g_checks, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
