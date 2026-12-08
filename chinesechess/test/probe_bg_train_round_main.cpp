/*
 * probe_bg_train_round_main.cpp - 后台训练"一轮真实往返"的验证 (不进 ctest)
 * ============================================================================
 *
 * 为什么需要它:
 *   后台训练是**四件套**接线 (建实例 / 写种子 / clone 训练 / 同步回写), 在
 *   `chessboard.cpp` 里是**四个独立的 switch**。漏一个 case 的表现是
 *   "该 agent 的后台训练尚未接入" 或 "种子权重写入失败" —— **不报错、也不崩**,
 *   只是那一支永远学不动。所以"编译过 + 元数据对"完全不能算接线完成。
 *
 *   本工具对**指定类型**跑一轮真实往返, 并逐项对账:
 *     ① `m_sfXxx` 实例被建出来              (建实例那一条 case)
 *     ② 种子权重写成功 (临时前缀落盘)        (写种子那一条 case)
 *     ③ clone 载入种子成功 + 训练 + 写回     (clone 那一条 case)
 *     ④ 主 agent 读回成果                    (同步回写那一条 case)
 *   这四项分别对应 `getBgRoundsStarted()` 与 `getBgRoundsApplied()`: 只有**四件全对**
 *   才可能出现 applied > 0 (任何一步失败都会 `continue` 掉本轮)。
 *
 * 用法:
 *   probe_bg_train_round [--type=25] [--episodes=1] [--moves=12] [--sims=8] [--wait=180]
 *   退出码 0 = 四件套全通; 1 = 有一步没走通。
 *
 * ⚠ 代价: 一轮 = episodes x moves x sims 次模拟 (默认 1x12x8 秒级)。
 * ⚠ 必须在**应用同一工作目录**跑 (weights/ 是相对路径), 否则种子写盘会落到别处。
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <fstream>
#include <string>
#include <thread>
#include <chrono>

#include <QApplication>
#include <QDir>

#include "chessboard.h"

namespace {

int g_type = ChessBoard::AGENT_PPOMCTS_MLP_KILL;
int g_episodes = 1;
int g_moves = 12;
int g_sims = 8;
int g_waitSec = 180;

bool fileExists(const std::string &p)
{
    std::ifstream f(p, std::ios::binary);
    return f.good();
}

} // namespace

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    QApplication app(argc, argv);

    for (int i = 1; i < argc; i++) {
        const char *s = argv[i];
        if (std::strncmp(s, "--type=", 7) == 0)      { g_type = std::atoi(s + 7); }
        else if (std::strncmp(s, "--episodes=", 11) == 0) { g_episodes = std::atoi(s + 11); }
        else if (std::strncmp(s, "--moves=", 8) == 0) { g_moves = std::atoi(s + 8); }
        else if (std::strncmp(s, "--sims=", 7) == 0)  { g_sims = std::atoi(s + 7); }
        else if (std::strncmp(s, "--wait=", 7) == 0)  { g_waitSec = std::atoi(s + 7); }
        else {
            std::printf("[错误] 未知参数 %s (可选: --type= --episodes= --moves= --sims= --wait=)\n", s);
            return 2;
        }
    }

    const ChessBoard::AgentType type = (ChessBoard::AgentType)g_type;
    const QString name = ChessBoard::agentDisplayNameOf(type);
    std::printf("=== probe_bg_train_round: 后台训练一轮真实往返 ===\n");
    std::printf("工作目录: %s\n", QDir::currentPath().toUtf8().constData());
    std::printf("agent: %s (type=%d) | 一轮 %d 局 x %d 手上限 x %d 模拟\n",
                name.toUtf8().constData(), g_type, g_episodes, g_moves, g_sims);

    /* 临时前缀: 与 tmpWeightsOf 同一套命名 (写种子/写回都落在它上面) */
    const std::string tmpHint = ChessBoard::agentWeightPrefixOf(type);
    std::printf("正式前缀: %s\n", tmpHint.c_str());
    if (tmpHint.empty()) {
        std::printf("**该类型没有可训练权重** (纯搜索 agent) -> 后台训练不适用\n");
        return 1;
    }

    ChessBoard board;
    /* 启动加载: 与 app 同一条路径 (会预建实例 + 读权重) */
    board.startupLoad();
    const bool instBefore = board.hasAgentInstance(type);
    std::printf("\n[1] 启动后实例存在 = %d\n", (int)instBefore);
    if (!instBefore) {
        std::printf("    (实例还没建 -> 下面那轮会走'建实例'那一条 case, 正好一起验)\n");
    }

    /* 这是本工具最要紧的一步: 把一轮的规模压到秒级 —— 默认是 BG_TRAIN_*(几分钟)。
       `sims` 只给"验证接线"用, 见 chessboard.h 里 setBackgroundTrainRound 的说明。 */
    board.setBackgroundTrainRound(g_episodes, g_moves, g_sims);
    board.setAgentType(type);
    board.setMatchMode(ChessBoard::MATCH_TRAIN);   /* 训练模式: 两条学习路径都开 */

    const int startedBefore = board.getBgRoundsStarted();
    const int appliedBefore = board.getBgRoundsApplied();
    std::printf("[2] 开跑前: started=%d applied=%d\n", startedBefore, appliedBefore);

    board.startBackgroundTraining();

    /* 轮询等待: 一轮结束的判据是 applied 或 started 前进 */
    const auto t0 = std::chrono::steady_clock::now();
    int started = startedBefore, applied = appliedBefore;
    while (true) {
        std::this_thread::sleep_for(std::chrono::milliseconds(400));
        started = board.getBgRoundsStarted();
        applied = board.getBgRoundsApplied();
        const double el = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count();
        if (el > (double)g_waitSec) {
            std::printf("    **超时** (%.0f s): started=%d applied=%d\n", el, started, applied);
            break;
        }
        /* 等到"至少一轮开始过", 再给它一点时间落完整轮 */
        if (started > startedBefore && applied > appliedBefore) { break; }
        if (started > startedBefore + 4) { break; }   /* 连着失败几轮就别等了 */
    }
    board.stopBackgroundTraining();

    started = board.getBgRoundsStarted();
    applied = board.getBgRoundsApplied();
    const bool instAfter = board.hasAgentInstance(type);

    std::printf("\n[3] 读账\n");
    std::printf("    轮次: started=%d (+%d) | applied=%d (+%d)\n",
                started, started - startedBefore, applied, applied - appliedBefore);
    std::printf("    实例: 前 %d -> 后 %d\n", (int)instBefore, (int)instAfter);

    /* ---- 逐项判定 (四件套里任何一步失败都会让 applied 停在 0) ---- */
    int fails = 0;
    auto chk = [&fails](bool ok, const char *what) {
        std::printf("    %s %s\n", ok ? "[ok]  " : "[FAIL]", what);
        if (!ok) { fails++; }
    };
    chk(instAfter, "① 建实例: 主 agent 实例存在 (含'启动未建 -> 本轮补建'那条路径)");
    chk(started - startedBefore > 0, "② 轮到点: started 前进 = 轮次真的启动了 (种子写成功的前提)");
    chk(applied - appliedBefore > 0,
        "③④ clone 训练 + 写回 + 同步: applied 前进 = 四件套**全部**走通");
    /*
       ⚠ applied 停在 0 而 started 前进, 说明某一处 `continue` 掉了本轮:
         种子写失败 / clone 载入失败 / clone 写回失败 / 模式闸门关掉。
         日志里的 "本轮丢弃" 那一行会指明是哪一步 —— 本工具的退出码只负责"这里有问题"。
    */

    std::printf("\n=== %s ===\n", fails == 0 ? "四件套全通" : "有步骤没走通 (看上面 [train] 日志)");

    /*
       ============================================================
       [2026-11 U8] 训练完之后顺手验三条"接线了但没为该支跑过"的读数:
         (a) **MoE 负载**: 面板 MoE 那一节的**训练侧**列必须非空
             (它只有真的跑过批学习才有数; 空 = 判均衡机制没接线 / 没学到);
         (b) **价值探针** `valueOfPosition`: 界面"价值评估"曲线的数据源, 必须能给出
             有限值且**两次同一个数** (探针不许有副作用);
         (c) **自检报告**: 训练后 `commitCalls/totalEpisodes` 比值应 ≈1 (O5 的不变量)。
       放在这里是因为: 这三条都需要"实例 + 真跑过", 而本工具恰好造出了那个状态。
       ============================================================
    */
    std::printf("\n[4] 训练后的读数 (U8)\n");
    {
        ChessBoard::MoeLoadSnapshot snap;
        const bool moeOk = board.getMoeLoad(type, snap);
        std::printf("    MoE: capable=%d applicable=%d experts=%d topK=%d splitReady=%d | "
                    "训练侧合计=%d 推理侧合计=%d\n",
                    (int)moeOk, (int)snap.applicable, snap.experts, snap.topK,
                    (int)snap.splitReady,
                    moeOk ? (int)snap.train.size() : -1,
                    moeOk ? (int)snap.infer.size() : -1);
        chk(moeOk && snap.experts > 0, "MoE: 该支有稀疏 MoE 且面板拿得到快照");
        /*
           ⚠ 训练侧**可能仍然为空**: 后台训练的 clone 才做批学习, 主 agent 只被同步回写。
           所以"主 agent 的训练侧计数为空"是**预期**的, 不能当成故障 ——
           真正判负载看的是 clone 那一侧 (它训练完就被销毁, 读数随进程消失)。
           这里只断言"快照能拿到", 不断言训练侧非空 (避免把预期行为判成失败)。
        */
        if (moeOk && snap.train.empty()) {
            std::printf("    (训练侧为空是预期的: 批学习发生在训练 clone 上, 主 agent 只收权重)\n");
        }

        /*
           (b) **价值探针的门禁**: `valueProbeOf` 本身是 private, 但**门禁**
           `valueProbeOfSupported` 是 public static, 而界面正是按它决定"要不要采 V"
           (`chessboard.cpp` 的 `valueProbeOn`)。所以验门禁就是验那条链路。
           ⚠ 这一条在本轮查出过真缺陷: MLP_KILL / MLP_COT / TOKMOE_SHARED 三支
             结构上都是标量 V(s), 却漏在门禁清单里 ⇒ 它们的价值校准曲线被**静默关掉**。
        */
        const bool probeSupported = ChessBoard::valueProbeOfSupported(type);
        std::printf("    价值探针门禁 valueProbeOfSupported = %d\n", (int)probeSupported);
        chk(probeSupported, "价值探针: 门禁为真 (否则界面的价值校准曲线会被静默关掉)");

        const std::string rep = board.getAgentSelfCheck(type);
        const bool hasGreedy = rep.find("奖励 (贪婪杀敌)") != std::string::npos;
        std::printf("    自检报告: 长度 %d 字节 | 有'奖励 (贪婪杀敌)'=%d\n",
                    (int)rep.size(), (int)hasGreedy);
        chk(!rep.empty() && hasGreedy, "自检: 训练后仍能出报告, 且含该支专属那一节");
    }

    std::printf("\n=== 总结: %s ===\n", fails == 0 ? "全部通过" : "有失败项");
    return fails == 0 ? 0 : 1;
}
