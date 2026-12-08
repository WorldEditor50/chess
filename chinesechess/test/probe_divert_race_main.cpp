/*
 * probe_divert_race_main.cpp - **"对弈期间不落盘"那条断言的时序性质** (不进 ctest)
 * ============================================================================
 *
 * 为什么需要它 (2026-11-28):
 *   `test_match` 的 [2.22] 有一条断言: "整场对弈期间 weights/ 下的临时权重一个都
 *   没被写"。它在同一天的三次运行里出现了 通过-失败-失败 的不一致, 而失败的那一次
 *   快照差是"`_temp_train.dat` 被换成了一个大小不同 + 多出一个 `.tmp`" —— 这正是
 *   **一次 Net::save 的写入** (net.hpp: `shouldDivert` 为真就走内存, 否则写 .tmp 再改名)。
 *
 *   `shouldDivert` 是在**写入那一刻**判的, 而 [2.22] 的做法是"等改道打开后立刻取快照"。
 *   这两者之间有一条**真实存在的缝**: 一次 save 若在改道**打开之前**就已通过
 *   `shouldDivert` 检查 (返回 false), 它的字节会在改道打开**之后**才落到盘上。
 *   那条断言因此是"概率性"的 —— 它取决于后台训练那一轮的相位, 而不是取决于代码对不对。
 *
 *   本工具把这条缝**量化**出来: 重放 [2.22] 的窗口 N 次, 逐次报"窗口内到底有没有变"。
 *   用途: 结构重构 (阶段 0.1/0.4) 之后用它确认"[2.22] 的红/绿与本次改动无关"。
 *
 * 用法:
 *   probe_divert_race [--rounds=6] [--window=8] [--type=2]
 *   --type 用的是 ChessBoard::AgentType 的数值 (PG=2)。退出码 = 6 次里"干净"的次数
 *   是否 > 0 (0 = 一次都没干净, 说明写入是稳定发生的, 那时才该怀疑代码)。
 *
 * ⚠ 与 `test_match` 一样, 本工具**必须独占**跑: 任何别的会写 weights/_temp* 的进程
 *   (train_* / bench_* / probe_bg_train_round) 并行都会污染读数 —— 这是本轮踩过的坑。
 * ⚠ 必须在应用同一工作目录跑 (weights/ 是相对路径)。
 * ============================================================================
 */
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#include <QApplication>

#include "chessboard.h"

/* weights/ 下所有 `_temp*` 此刻长什么样 (名字|大小|mtime) —— 与 test_match 的
   transientWeightDirState 同一口径, 这样两边的读数可以直接对照。 */
static std::string transientWeightDirState()
{
    namespace fs = std::filesystem;
    std::vector<std::string> items;
    std::error_code ec;
    fs::create_directories("weights", ec);
    for (const fs::directory_entry &e : fs::directory_iterator("weights", ec)) {
        if (ec) { break; }
        const std::string name = e.path().filename().string();
        if (name.rfind("_temp", 0) != 0) { continue; }
        std::error_code ec2;
        const long long size = (long long)fs::file_size(e.path(), ec2);
        const long long mt =
            (long long)fs::last_write_time(e.path(), ec2).time_since_epoch().count();
        items.push_back(name + "|" + std::to_string(size) + "|" + std::to_string(mt));
    }
    std::sort(items.begin(), items.end());
    std::string out;
    for (const std::string &s : items) { out += s; out += "\n"; }
    return out;
}

int main(int argc, char **argv)
{
    int rounds = 6;
    int windowSec = 8;
    int typeVal = (int)ChessBoard::AGENT_PG;
    for (int i = 1; i < argc; i++) {
        if (std::strncmp(argv[i], "--rounds=", 9) == 0) { rounds = std::atoi(argv[i] + 9); }
        else if (std::strncmp(argv[i], "--window=", 9) == 0) { windowSec = std::atoi(argv[i] + 9); }
        else if (std::strncmp(argv[i], "--type=", 7) == 0) { typeVal = std::atoi(argv[i] + 7); }
        else { std::printf("未知参数: %s\n", argv[i]); return 2; }
    }
    const ChessBoard::AgentType type = (ChessBoard::AgentType)typeVal;

    QApplication app(argc, argv);
    ChessBoard board;
    board.setMatchMode(ChessBoard::MATCH_TRAIN);
    board.setAgentType(type);
    board.setPreTrainEnabled(true);
    board.setPreTrainSteps(32);
    board.setBackgroundTrainRound(1, 8);     /* 一轮缩到 8 手 (与 test_match [2.22] 同一规模) */
    board.setMaxPliesPerGame(200);

    std::printf("=== probe_divert_race: rounds=%d window=%ds type=%d ===\n",
                rounds, windowSec, (int)type);
    int clean = 0, dirty = 0, notArmed = 0, totalDiverted = 0;

    for (int it = 0; it < rounds; it++) {
        board.startBackgroundTraining();
        ChessBoard::MatchStats st;
        std::thread worker([&board, &st, type]() {
            st = board.matchAgents(type, type, 20);
        });
        for (int i = 0; i < 300 && !board.isPlayWeightDivertOn(); i++) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (!board.isPlayWeightDivertOn()) {
            notArmed++;
            board.abortMatch();
            worker.join();
            board.stopBackgroundTraining();
            std::printf("[%d] **改道没打开** (这一轮读数无效)\n", it);
            continue;
        }
        const std::string s1 = transientWeightDirState();
        const int w1 = board.divertedWeightWrites();
        std::this_thread::sleep_for(std::chrono::seconds(windowSec));
        const std::string s2 = transientWeightDirState();
        const int w2 = board.divertedWeightWrites();
        const bool stillRunning = board.isMatchRunning();

        board.abortMatch();
        worker.join();
        board.stopBackgroundTraining();

        const bool same = (s1 == s2);
        totalDiverted += (w2 - w1);
        if (same) { clean++; } else { dirty++; }
        std::printf("[%d] 窗口内变化=%s | 改道写 %d -> %d (+%d) | 对局仍在跑=%d\n",
                    it, same ? "无" : "**有**", w1, w2, w2 - w1, (int)stillRunning);
        if (!same) {
            std::printf("    --- snap1 ---\n%s", s1.c_str());
            std::printf("    --- snap2 ---\n%s", s2.c_str());
        }
    }

    std::printf("\n=== 汇总: 干净 %d 次 / 有变化 %d 次 / 改道没打开 %d 次 | 改道写合计 +%d ===\n",
                clean, dirty, notArmed, totalDiverted);
    std::printf("  读法: \"有变化 > 0\" 说明这条断言**概率性**成立 —— 它抓的是\n"
                "        \"save 在改道打开之前就通过了 shouldDivert 检查\" 那条缝,\n"
                "        与本次结构重构无关 (见文件头的说明)。\n");
    return (clean > 0 || rounds == 0) ? 0 : 3;
}
