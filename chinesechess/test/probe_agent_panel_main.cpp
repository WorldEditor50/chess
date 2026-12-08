/*
 * probe_agent_panel_main.cpp — 把界面"模型自检"面板那一行 **原样** 打出来。
 * ============================================================================
 * 为什么需要这个工具 (而不是靠日志): `test_match [2.11]` 只印完整报告的
 * **一个例子**(Alpha-Beta), 其余 19 支只报行数/字节数, 而 app 的启动日志只印
 * `[selfcheck] ... 最佳变化`。于是"面板上到底写着复核开不开、候选带宽几、
 * 叶子价值缩没缩"**没有任何一条读数**能确认。
 *
 * 它走的正是界面那条路: `ChessBoard::getAgentSelfCheck(type)` —— 与面板同一个函数。
 * 同一把锁、同一份 `PPOMCTSAgent::selfCheckReport()`。所以本工具印出来的第 ② 节
 * (思维链档位 / 叶子权重缩放) 就是用户在界面上会看到的那几行。
 *
 * 用法:  probe_agent_panel [--type=22] [--all]
 *   默认打印 AGENT_PPOMCTS_MLP_COT (= 22) 的报告; `--all` 打印全部有实例的 agent。
 * 退出码 0 = 正常; 2 = 参数错误。
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include <QApplication>

#include "chessboard.h"
#include <QDir>
#include "stone.h"

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    QApplication app(argc, argv);

    int type = ChessBoard::AGENT_PPOMCTS_MLP_COT;
    bool all = false;
    for (int i = 1; i < argc; i++) {
        if (std::strncmp(argv[i], "--type=", 7) == 0) {
            type = std::atoi(argv[i] + 7);
        } else if (std::strcmp(argv[i], "--all") == 0) {
            all = true;
        } else {
            std::printf("[错误] 未知参数 %s (可选 --type=N / --all)\n", argv[i]);
            return 2;
        }
    }

    ChessBoard board;
    /*
       自检实例是**按需建的**: `startupLoad()` 就是 app 启动时跑的那条路径
       (建实例 + 读权重 + 逐支自检), 所以只要它跑过, `getAgentSelfCheck` 就有内容。
       ⚠ 必须与应用同一个**工作目录**: `startupLoad()` 从 `weights/` (相对 CWD) 读文件,
       在 build 目录里跑会找不到权重 ⇒ 不建实例 ⇒ 报告为空串, 而空串会被误读成
       "这一支没有自检" (本工程最讨厌的那种静默)。所以下面会先印 CWD。
    */
    {
        const std::string cwd = QDir::currentPath().toStdString();
        std::printf("工作目录: %s\n", cwd.c_str());
    }
    board.startupLoad();
    /*
       档位口径是**运行期**状态, 所以先把当前口径印出来 —— 否则"报告里写 1280"
       而"我以为是 1160"这种对照就没有锚点。
    */
    std::printf("=== 档位口径: cotTier=%d (0=Legacy 1=Measured), 思维链主搜索=%d ===\n",
                ChessBoard::cotTier(), ChessBoard::cotMainSims());

    if (all) {
        int n = 0;
        /* 逐支打印 (没有实例的那几支会给出"暂无实例"的空报告) */
        for (int t = 0; t <= 40; t++) {
            const std::string rep = board.getAgentSelfCheck((ChessBoard::AgentType)t);
            if (rep.empty()) { continue; }
            std::printf("\n----- type=%d -----\n%s", t, rep.c_str());
            n++;
        }
        std::printf("\n(共 %d 支有实例)\n", n);
        return 0;
    }

    const std::string rep = board.getAgentSelfCheck((ChessBoard::AgentType)type);
    /*
       [2026-11] 先印**权重状态**再印自检报告 —— 这正是界面面板的顺序
       (`getAgentWeightStatus` + `getAgentSelfCheck`)。
       为什么要加: `startupLoad()` **忽略 loadModel 的返回值**, 所以"实例存在"**不能**
       证明权重载入成功 (载入失败时实例照样建出来, 只是随机权重)。这一行是"盘上有文件
       且真的载进来了没有"的唯一可读证据。
    */
    {
        const std::string w = board.getAgentWeightStatus((ChessBoard::AgentType)type);
        if (!w.empty()) {
            std::printf("\n----- 权重状态 (type=%d) -----\n%s", type, w.c_str());
        }
    }
    std::printf("\n----- %s (type=%d) 的自检报告 -----\n%s",
                ChessBoard::agentDisplayNameOf((ChessBoard::AgentType)type).toUtf8().constData(),
                type, rep.c_str());
    return 0;
}
