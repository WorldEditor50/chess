/*
 * gui_selftest_impl.cpp - GUI 冒烟测试的实现 (被两个 main 共用)
 *
 * `intlchess_gui` 是 WIN32 子系统, 它的 stdout 在没挂控制台时不可见;
 * 所以同一段 selftest 也编进一个控制台子系统 (`intlchess_gui_selftest`),
 * 人能看到哪条断言失败, ctest 也能。GUI 的 `--selftest` 只用来给退出码。
 */
#include <QApplication>
#include <cstdio>

#include "gui_mainwindow.h"
#include "gui_selftest.h"

namespace intl {
namespace gui {

int runGuiSelfTest()
{
    MainWindow w;
    w.show();
    QApplication::processEvents();

    BoardWidget *board = w.boardWidget();
    if (!board) {
        std::printf("[selftest] FAIL: 找不到 BoardWidget\n");
        return 1;
    }
    /* 白方 (人类) e2-e4 */
    board->simulateClick(board->centerOfSquare(makeSquare(4, 1)));
    if (board->selectedSquare() != makeSquare(4, 1)) {
        std::printf("[selftest] FAIL: 点 e2 之后没选中 e2 (selected=%d)\n",
                    board->selectedSquare());
        return 1;
    }
    if (board->legalTargetCount() == 0) {
        std::printf("[selftest] FAIL: 选中 e2 之后没有合法落点\n");
        return 1;
    }
    board->simulateClick(board->centerOfSquare(makeSquare(4, 3)));
    if (w.plyCount() < 1) {
        std::printf("[selftest] FAIL: 走 e2e4 之后对局没有前进 (plies=%d)\n", w.plyCount());
        return 1;
    }
    if (!w.moveListSan().contains("e4")) {
        std::printf("[selftest] FAIL: 棋谱里没有 e4: \"%s\"\n",
                    w.moveListSan().toStdString().c_str());
        return 1;
    }
    /* 悔棋: 退回开局 */
    const int before = w.plyCount();
    if (!w.undoOnce() || w.plyCount() >= before) {
        std::printf("[selftest] FAIL: 悔棋失败 (plies=%d)\n", w.plyCount());
        return 1;
    }
    /* 跳到 0 手 (从开局重放) */
    if (!w.jumpToPly(0) || w.plyCount() != 0) {
        std::printf("[selftest] FAIL: 跳到开局失败 (plies=%d)\n", w.plyCount());
        return 1;
    }
    /* 新局 */
    w.startNewGame();
    if (w.plyCount() != 0) {
        std::printf("[selftest] FAIL: 新局之后不是开局\n");
        return 1;
    }
    std::printf("[selftest] OK: 点击/走子/悔棋/跳转/新局全部通过\n");
    return 0;
}

} // namespace gui
} // namespace intl
