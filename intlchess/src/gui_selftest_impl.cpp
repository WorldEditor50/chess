/*
 * gui_selftest_impl.cpp - GUI 冒烟测试的实现 (被两个 main 共用)
 *
 * `intlchess_gui` 是 WIN32 子系统, 它的 stdout 在没挂控制台时不可见;
 * 所以同一段 selftest 也编进一个控制台子系统 (`intlchess_gui_selftest`),
 * 人能看到哪条断言失败, ctest 也能。GUI 的 `--selftest` 只用来给退出码。
 *
 * 除了"点得动", 这里还验**画得出来** (以前只验到能编能起, 渲染没人看过,
 * 而文档里记着风险: Windows 缺字体时棋子会退化成方框):
 *   1. 字体覆盖: 12 个棋子字形 (U+2654..U+265F) 必须都在当前字体里
 *      (`QFontMetrics::inFont`) —— 缺字形是"方框"的唯一成因;
 *   2. 像素级: 抓 BoardWidget 的图像, 统计深/浅两色格子的占比是否接近 1:1,
 *      并数出"既不是浅格色也不是深格色"的像素 (棋子/文字/网格) 必须显著 > 0;
 *   3. 存一张 PNG 到工作目录 (`gui_selftest_board.png`), 给人眼复核。
 * 我 (agent) 读不了图, 所以第 3 条是留给人的; 第 1、2 条是能自动钉住的部分。
 */
#include <QApplication>
#include <QComboBox>
#include <QFontMetrics>
#include <QImage>
#include <QString>
#include <cstdio>
#include <memory>
#include <string>

#include "gui_board.h"
#include "gui_mainwindow.h"
#include "gui_selftest.h"
#include "intl_player_agents.h"

namespace intl {
namespace gui {

namespace {

/* 统计抓图里的像素: 浅格 / 深格 / 其他 (棋子、文字、网格线、高亮) */
struct PixelStats
{
    int total = 0;
    int light = 0;
    int dark = 0;
    int other = 0;
};

bool nearColor(QRgb p, QColor c, int tol)
{
    return std::abs(qRed(p) - c.red()) <= tol && std::abs(qGreen(p) - c.green()) <= tol &&
           std::abs(qBlue(p) - c.blue()) <= tol;
}

PixelStats analyze(const QImage &img, bool includeWindowChrome)
{
    PixelStats s;
    const QColor light = BoardWidget::lightColor();
    const QColor dark = BoardWidget::darkColor();
    /* 只看棋盘区域 (含窗口边框时上下左右各让一圈, 避免把工具栏算成"其他") */
    const int top = includeWindowChrome ? img.height() / 6 : 0;
    const int bottom = includeWindowChrome ? (img.height() * 5) / 6 : img.height();
    for (int y = top; y < bottom; y++) {
        for (int x = 0; x < img.width(); x++) {
            const QRgb p = img.pixel(x, y);
            s.total++;
            if (nearColor(p, light, 6)) {
                s.light++;
            } else if (nearColor(p, dark, 6)) {
                s.dark++;
            } else {
                s.other++;
            }
        }
    }
    return s;
}

/* 棋子字形覆盖: 任何一种缺字形, 画出来就是方框 */
bool glyphsCovered(QString *missing)
{
    QFontMetrics fm(QApplication::font());
    static const ushort codes[12] = { 0x2654, 0x2655, 0x2656, 0x2657, 0x2658, 0x2659,
                                      0x265A, 0x265B, 0x265C, 0x265D, 0x265E, 0x265F };
    bool all = true;
    for (ushort c : codes) {
        if (!fm.inFont(QChar(c))) {
            all = false;
            if (missing) {
                *missing += QString(" U+%1").arg(c, 4, 16, QChar('0')).toUpper();
            }
        }
    }
    return all;
}

} // namespace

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

    /* ---- 渲染验证 1: 棋子字形必须在字体里 ---- */
    {
        QString missing;
        if (!glyphsCovered(&missing)) {
            std::printf("[selftest] FAIL: 字体缺棋子字形:%s (会画成方框)\n",
                        missing.toStdString().c_str());
            return 1;
        }
        std::printf("[selftest] 字体覆盖: 12 个棋子字形全部存在\n");
    }

    /* ---- 渲染验证 2: 抓棋盘图像, 统计深/浅格与"其他"像素 ---- */
    {
        QApplication::processEvents();
        const QImage img = board->grab().toImage();
        if (img.isNull() || img.width() < 200 || img.height() < 200) {
            std::printf("[selftest] FAIL: 抓到的棋盘图像无效 (%dx%d)\n", img.width(),
                        img.height());
            return 1;
        }
        const PixelStats s = analyze(img, false);
        const double lightRatio = s.total > 0 ? (double)s.light / (double)s.total : 0.0;
        const double darkRatio = s.total > 0 ? (double)s.dark / (double)s.total : 0.0;
        const double otherRatio = s.total > 0 ? (double)s.other / (double)s.total : 0.0;
        std::printf("[selftest] 像素: %dx%d 浅格 %.1f%% / 深格 %.1f%% / 其他 %.1f%%\n",
                    img.width(), img.height(), lightRatio * 100.0, darkRatio * 100.0,
                    otherRatio * 100.0);
        /* 64 格里 32 浅 32 深 -> 两色应大致相当; 太偏说明棋盘没画满/被遮挡 */
        if (lightRatio < 0.2 || darkRatio < 0.2) {
            std::printf("[selftest] FAIL: 棋盘两色占比异常 (浅 %.2f / 深 %.2f)\n", lightRatio,
                        darkRatio);
            return 1;
        }
        if (lightRatio > 0.55 || darkRatio > 0.55) {
            std::printf("[selftest] FAIL: 某一色占了一半以上, 格子没画成棋盘 (浅 %.2f / 深 %.2f)\n",
                        lightRatio, darkRatio);
            return 1;
        }
        /* 开局 32 枚棋子 + 坐标文字 + 网格线: "其他"像素必须有可见的量 */
        if (otherRatio < 0.02) {
            std::printf("[selftest] FAIL: 除格子外的像素只占 %.3f, 棋子/文字可能没画出来\n",
                        otherRatio);
            return 1;
        }
        const QString path = QString::fromUtf8("gui_selftest_board.png");
        if (img.save(path)) {
            std::printf("[selftest] 已存截图: %s (供人眼复核)\n", path.toStdString().c_str());
        }
    }

    /* ---- 验证 3: 下拉框里的每个固定 agent 都能真的构造出来 ----
     *  标签表与 spec 表是同一张表 (MainWindow::fixedAgentSpecs), 所以这里断言的
     *  就是"用户选中那一项时真正会拿到的东西"。spec 写错/插项错位在编译期发现不了,
     *  只能靠这一格。 */
    {
        const QStringList specs = MainWindow::fixedAgentSpecs();
        if (specs.size() < 8) {
            std::printf("[selftest] FAIL: 下拉框固定项只有 %d 个 (应含人类/AB 四档/随机/MCTS 两档)\n",
                        (int)specs.size());
            return 1;
        }
        if (specs.at(6) != QString::fromUtf8("mcts:32") ||
            specs.at(7) != QString::fromUtf8("mcts:128")) {
            std::printf("[selftest] FAIL: MCTS 两档的 spec 不对: \"%s\" \"%s\"\n",
                        specs.at(6).toStdString().c_str(), specs.at(7).toStdString().c_str());
            return 1;
        }
        for (int i = 0; i < specs.size(); i++) {
            const std::string spec = specs.at(i).toStdString();
            if (spec == "human") {
                continue;
            }
            std::string err;
            std::unique_ptr<intl::PlayerBase> p = intl::makeAgentFromSpec(spec, &err);
            if (!p) {
                std::printf("[selftest] FAIL: 下拉第 %d 项 spec \"%s\" 构造失败: %s\n", i,
                            spec.c_str(), err.c_str());
                return 1;
            }
        }
        /* GUI 下拉必须把这些固定项都列出来 (models/ 里的模型再追加在后面) */
        const QList<QComboBox *> boxes = w.findChildren<QComboBox *>();
        if (boxes.isEmpty()) {
            std::printf("[selftest] FAIL: 找不到双方 agent 下拉框\n");
            return 1;
        }
        for (QComboBox *box : boxes) {
            if (box->count() < specs.size()) {
                std::printf("[selftest] FAIL: 下拉框只有 %d 项, 固定项应有 %d 项\n", box->count(),
                            (int)specs.size());
                return 1;
            }
        }
        std::printf("[selftest] agent 选项: %d 个固定项 + 模型项, %d 个下拉框, 全部可构造\n",
                    (int)specs.size(), (int)boxes.size());
    }

    std::printf("[selftest] OK: 点击/走子/悔棋/跳转/新局 + 字形覆盖 + 像素渲染 + agent 选项全部通过\n");
    return 0;
}

} // namespace gui
} // namespace intl
