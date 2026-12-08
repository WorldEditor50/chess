/*
 * intl_console_main.cpp - 国际象棋: 命令行对弈界面
 *
 * 用法:
 *   intlchess_cli.exe [选项]
 *     --white human|ai:<深度>     白方玩家 (默认 human)
 *     --black human|ai:<深度>     黑方玩家 (默认 ai:4)
 *     --time <毫秒>               每手搜索时间上限 (0 = 只按深度, 默认 3000)
 *     --fen "<FEN>"               从指定局面开局
 *     --moves "e4 e5 Nf3"         先走这些着法 (用坐标式或 SAN), 走完再进交互
 *     --perft <深度>               只做 perft 并退出 (规则自检)
 *
 * 对局中的命令 (轮到人时输入):
 *   ?            列出当前全部合法走法 (SAN)
 *   悔棋/undo     回退 (人机对弈退两步)
 *   记录/moves    显示本局记谱 (SAN)
 *   fen          显示当前 FEN
 *   eval         显示当前静态评估 (白方视角, 兵为单位)
 *   hint         让引擎给一手建议 (不动棋盘)
 *   深度 <n>      调整 AI 搜索深度
 *   新局/new      重开
 *   帮助/help     命令一览
 *   退出/quit     结束
 */
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "intl_board.h"
#include "intl_game.h"
#include "intl_notation.h"
#include "intl_player_agents.h"
#include "intl_players.h"
#include "intl_search.h"

using namespace intl;

namespace {

void printBoard(const Board &b)
{
    std::cout << "\n    +---+---+---+---+---+---+---+---+\n";
    for (int rank = 7; rank >= 0; rank--) {
        std::cout << "  " << (rank + 1) << " |";
        for (int file = 0; file < 8; file++) {
            const int p = b.pieceAt(makeSquare(file, rank));
            std::cout << ' ';
            std::cout << (p == NO_PIECE ? '.' : pieceToChar(p));
            std::cout << " |";
        }
        std::cout << "\n    +---+---+---+---+---+---+---+---+\n";
    }
    std::cout << "      a   b   c   d   e   f   g   h\n";
}

void printStatus(const IntlGame &g)
{
    const Board &b = g.board();
    const int moveNo = b.fullmoveNumber();
    const Color side = b.sideToMove();
    std::cout << "第 " << moveNo << " 回合, "
              << (side == WHITE ? "白方" : "黑方") << "走。";
    if (b.inCheck(side)) {
        std::cout << " 【被将军!】";
    }
    Board::DrawReason why = Board::NOT_DRAW;
    const Board::Result r = g.result(&why);
    if (r != Board::ONGOING) {
        std::cout << "\n" << resultText(r, why) << "\n";
    }
    std::cout << "\n";
}

void printHelp()
{
    std::cout <<
        "命令:\n"
        "  ?              列出当前全部合法走法 (SAN)\n"
        "  悔棋 / undo    回退一手 (人机对弈退到上一次轮到你)\n"
        "  记录 / moves   显示本局记谱 (SAN)\n"
        "  fen            显示当前 FEN\n"
        "  eval           当前静态评估 (白方视角, 1 = 一个兵)\n"
        "  hint           让引擎给一手建议 (不动棋盘)\n"
        "  深度 <n>       调整 AI 搜索深度\n"
        "  新局 / new     重开一局\n"
        "  退出 / quit    结束\n"
        "走法输入: 坐标式 e2e4 / e7e8q, 或 SAN: e4, Nf3, O-O, exd5, e8=Q\n";
}

SearchOptions makeOptions(int depth, int timeMs)
{
    SearchOptions opt;
    opt.depth = depth;
    opt.maxTimeMs = timeMs;
    return opt;
}

/* 解析 "--white human" / "--black ai:4" */
bool parseSideSpec(const std::string &spec, bool &isHuman, int &depth)
{
    if (spec == "human" || spec == "人") {
        isHuman = true;
        return true;
    }
    /* rl: / mcts: / random 这几路交给 intl_player_agents 构造, 这里只承认它是"非人" */
    if (spec.rfind("rl:", 0) == 0 || spec.rfind("mcts:", 0) == 0 || spec == "random") {
        isHuman = false;
        return true;
    }
    if (spec.rfind("ai", 0) == 0 || spec.rfind("ab:", 0) == 0) {
        isHuman = false;
        depth = 4;
        const size_t colon = spec.find(':');
        if (colon != std::string::npos) {
            depth = std::atoi(spec.c_str() + colon + 1);
            if (depth < 1) {
                depth = 1;
            }
            if (depth > 9) {
                depth = 9;
            }
        }
        return true;
    }
    return false;
}

} // namespace

int main(int argc, char **argv)
{
    initZobrist();

    bool whiteHuman = true, blackHuman = false;
    /* 原始 spec: human / ai:N / ab:N / rl:... —— 决定"用什么 agent" */
    std::string whiteSpec, blackSpec;
    int whiteDepth = 3, blackDepth = 4;
    int timeMs = 3000;
    std::string startFen = Board::startFen();
    std::vector<std::string> preMoves;
    int perftDepth = -1;

    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&](std::string &out) -> bool {
            if (i + 1 >= argc) {
                return false;
            }
            out = argv[++i];
            return true;
        };
        std::string v;
        if (a == "--white") {
            if (!next(v)) {
                return 2;
            }
            whiteSpec = v;
            if (!parseSideSpec(v, whiteHuman, whiteDepth)) {
                std::cerr << "--white 需要 human / ai:<深度> / ab:<深度> / mcts:<模拟数> / random / rl:<spec>\n";
                return 2;
            }
        } else if (a == "--black") {
            if (!next(v)) {
                return 2;
            }
            blackSpec = v;
            if (!parseSideSpec(v, blackHuman, blackDepth)) {
                std::cerr << "--black 需要 human / ai:<深度> / ab:<深度> / mcts:<模拟数> / random / rl:<spec>\n";
                return 2;
            }
        } else if (a == "--time") {
            if (!next(v)) {
                return 2;
            }
            timeMs = std::atoi(v.c_str());
            if (timeMs < 0) {
                timeMs = 0;
            }
        } else if (a == "--fen") {
            if (!next(startFen)) {
                return 2;
            }
        } else if (a == "--moves") {
            if (!next(v)) {
                return 2;
            }
            std::istringstream iss(v);
            std::string tok;
            while (iss >> tok) {
                preMoves.push_back(tok);
            }
        } else if (a == "--perft") {
            if (!next(v)) {
                return 2;
            }
            perftDepth = std::atoi(v.c_str());
        } else if (a == "--help" || a == "-h") {
            std::cout << "intlchess_cli --white human|ai:N --black human|ai:N "
                         "--time MS --fen FEN --moves LIST --perft N\n";
            return 0;
        } else {
            std::cerr << "未知参数: " << a << "\n";
            return 2;
        }
    }

    if (perftDepth >= 0) {
        Board b;
        if (!b.setFen(startFen)) {
            std::cerr << "FEN 非法: " << startFen << "\n";
            return 2;
        }
        const uint64_t n = b.perft(perftDepth);
        std::cout << "perft(" << perftDepth << ") = " << n << "\n";
        return 0;
    }

    IntlGame game;
    if (!game.setFen(startFen)) {
        std::cerr << "FEN 非法: " << startFen << "\n";
        return 2;
    }
    if (startFen != Board::startFen()) {
        std::cout << "[开局] 非标准开局: " << startFen << "\n";
    }

    /* ---- 构造两侧玩家: human / ai:<n> / ab:<n> / mcts:<n> / rl:<path>:<骨干>:sims=N ---- */
    std::unique_ptr<PlayerBase> whiteHolder;
    std::unique_ptr<PlayerBase> blackHolder;
    if (whiteHuman) {
        whiteHolder.reset(new HumanPlayer(std::cin, std::cout));
    } else if (!whiteSpec.empty() && whiteSpec != "ai") {
        std::string err;
        whiteHolder = makeAgentFromSpec(whiteSpec, &err);
        if (!whiteHolder) {
            std::cerr << "白方 spec 失败: " << err << std::endl;
            return 2;
        }
    } else {
        whiteHolder.reset(new AlphaBetaPlayer(whiteDepth, timeMs));
    }
    if (blackHuman) {
        blackHolder.reset(new HumanPlayer(std::cin, std::cout));
    } else if (!blackSpec.empty() && blackSpec != "ai") {
        std::string err;
        blackHolder = makeAgentFromSpec(blackSpec, &err);
        if (!blackHolder) {
            std::cerr << "黑方 spec 失败: " << err << std::endl;
            return 2;
        }
    } else {
        blackHolder.reset(new AlphaBetaPlayer(blackDepth, timeMs));
    }
    game.setPlayers(whiteHolder.get(), blackHolder.get());
    game.setPlayers(whiteHolder.get(), blackHolder.get());

    /* 先走 --moves 里给的着法 (只走, 不管是谁的回合) */
    for (const std::string &mv : preMoves) {
        Board copy = game.board();
        const Move m = parseMove(mv, copy);
        if (!m.valid() || !game.play(m)) {
            std::cerr << "[--moves] 走不通: " << mv << "\n";
            return 2;
        }
    }

    std::cout << "国际象棋 (intlchess) — 白方: " << whiteHolder->name()
              << " / 黑方: " << blackHolder->name() << "\n";
    std::cout << "输入 help 看命令。\n";

    const int maxPlies = 600;
    while (game.plyCount() < maxPlies) {
        Board::DrawReason why = Board::NOT_DRAW;
        const Board::Result r = game.result(&why);
        if (r != Board::ONGOING) {
            break;
        }
        printBoard(game.board());
        printStatus(game);

        PlayerBase *p = game.playerToMove();
        std::vector<Move> legal;
        game.board().generateLegal(legal);
        if (legal.empty()) {
            break;
        }

        if (p->isHuman()) {
            /* 人这一边: 先给一条静默命令通道, 再让人走走法 */
            std::cout << "[人] 请走 (输入 help 看命令): ";
            std::cout.flush();
            std::string line;
            if (!std::getline(std::cin, line)) {
                std::cout << "\n(输入结束, 退出)\n";
                break;
            }
            std::string t = line;
            size_t b = 0;
            while (b < t.size() && (t[b] == ' ' || t[b] == '\t')) {
                b++;
            }
            t = t.substr(b);
            while (!t.empty() && (t.back() == '\r' || t.back() == ' ' || t.back() == '\t')) {
                t.pop_back();
            }

            if (t.empty()) {
                continue;
            }
            if (t == "quit" || t == "exit" || t == "退出") {
                break;
            } else if (t == "help" || t == "帮助" || t == "h") {
                printHelp();
                continue;
            } else if (t == "undo" || t == "悔棋") {
                if (!game.undoForSide(game.board().sideToMove())) {
                    std::cout << "(没有可悔的棋)\n";
                }
                continue;
            } else if (t == "moves" || t == "记录") {
                std::cout << "记谱 (SAN): " << game.moveListSan() << "\n";
                std::cout << "记谱 (坐标): " << game.moveListCoord() << "\n";
                continue;
            } else if (t == "fen") {
                std::cout << "FEN: " << game.board().fen() << "\n";
                continue;
            } else if (t == "eval") {
                std::cout << "静态评估 (白方视角): " << game.board().evaluate()
                          << " (兵为单位), 当前走子方视角: "
                          << game.board().evaluateForSideToMove() << "\n";
                continue;
            } else if (t == "hint") {
                SearchOptions ho = makeOptions(3, 1500);
                SearchResult hint = findBestMove(game.board(), game.historyWithCurrent(), ho);
                Board copy = game.board();
                std::cout << "建议: " << moveToSan(copy, hint.move)
                          << " (" << hint.move.toUci() << ") — " << hint.note << "\n";
                continue;
            } else if (t.rfind("深度", 0) == 0 || t.rfind("depth", 0) == 0) {
                int d = 0;
                const size_t sp = t.find(' ');
                if (sp != std::string::npos) {
                    d = std::atoi(t.c_str() + sp + 1);
                }
                if (d < 1) {
                    d = 1;
                }
                if (d > 9) {
                    d = 9;
                }
                /* 深度是构造参数(刻意的: 预算不该是 agent 内部的写死常量)。
                 * 运行中改深度要对具体的 AlphaBetaPlayer 做动态转换, 这里不做。 */
                (void)d;
                std::cout << "AI 深度只能在启动时设置 (--white ab:N / --black ab:N)。\n";
                continue;
            } else if (t == "new" || t == "新局") {
                game.reset();
                std::cout << "(重新开局)\n";
                continue;
            }

            Move m = parseMove(t, game.board());
            if (!m.valid()) {
                std::cout << "[输入] 认不出 '" << t << "'。输入 ? 列合法走法, help 看命令。\n";
                continue;
            }
            if (!game.play(m)) {
                std::cout << "[输入] 走法非法。\n";
                continue;
            }
        } else {
            const Move m = p->chooseMove(game.board(), legal, game.historyWithCurrent());
            if (!m.valid() || !game.play(m)) {
                std::cout << "[引擎] 返回了非法走法, 直接判负\n";
                break;
            }
        }
    }

    /* --- 收尾: 重算一次终局 --- */
    printBoard(game.board());
    Board::DrawReason why = Board::NOT_DRAW;
    const Board::Result r = game.result(&why);
    if (r == Board::ONGOING) {
        std::cout << "对局未分胜负 (达到 " << game.plyCount() << " 手的手数上限或提前退出)。\n";
    } else {
        std::cout << resultText(r, why) << "\n";
    }
    std::cout << "记谱 (SAN): " << game.moveListSan() << "\n";
    std::cout << "记谱 (坐标): " << game.moveListCoord() << "\n";
    return 0;
}
