/*
 * intl_gui.cpp - 国际象棋: Qt6 图形界面
 *
 * 这不是一个"另一套规则"的实现: 棋盘、走法、终局、记谱一律走 intlchess_core
 * (与控制台版**完全同一份代码**), 这个文件只负责画和点。
 *
 * 交互:
 *   * 点自己的子 -> 高亮它所有合法落点 -> 点落点落子;
 *   * 升变时弹一个四选一 (后/车/象/马);
 *   * 右侧: 新局 / 悔棋 / 人机或机机 / AI 难度 / 走法记录 / 状态。
 *
 * 线程: AI 搜索在 UI 线程同步跑 (带时间上限), 最长卡 1.5 s —— 这个尺度下
 * 开线程带来的复杂 (取消/竞态/棋盘共享) 不值得; 真要做异步应把 Engine 放进
 * worker 并给 Board 快照, 那是下一步的事。
 */
#include <QApplication>
#include <QComboBox>
#include <QElapsedTimer>
#include <QFont>
#include <QGridLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QInputDialog>
#include <QLabel>
#include <QMainWindow>
#include <QMessageBox>
#include <QPainter>
#include <QPushButton>
#include <QStringList>
#include <QTextEdit>
#include <QTimer>
#include <QVBoxLayout>
#include <QWidget>
#include <QMouseEvent>

#include <cstring>
#include <iostream>
#include <memory>
#include <string>

#include "intl_board.h"
#include "intl_game.h"
#include "intl_notation.h"
#include "intl_players.h"
#include "intl_search.h"

using namespace intl;

namespace {

/* ---------------------------------------------------------------------------
 *  BoardWidget - 只画棋盘与棋子, 决策全在 GUIController 里
 * ------------------------------------------------------------------------- */
class BoardWidget : public QWidget
{
public:
    explicit BoardWidget(QWidget *parent = nullptr) : QWidget(parent)
    {
        setMinimumSize(480, 480);
        setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
        setMouseTracking(true);
    }

    /* 由控制器设置"当前可点的合法落点" (棋子颜色 = 落点提示) */
    void setLegalTargets(const std::vector<Move> &moves)
    {
        m_targets = moves;
        update();
    }
    void setSelected(Square sq)
    {
        m_selected = sq;
        update();
    }
    void setLastMove(const Move &m)
    {
        m_last = m;
        update();
    }
    void setPlayerSide(Color c)
    {
        m_playerSide = c;
        update();
    }
    /* 把窗口坐标换算成格子; 不在棋盘上返回 kNoSquare */
    Square squareAt(const QPoint &pt) const;
    /* 某格中心的窗口坐标 (冒烟测试用; 必须在 show() 之后调) */
    QPoint centerOfSquare(Square sq) const
    {
        return QPoint(m_origin.x() + (fileOf(sq) + 0.5) * m_cell,
                      m_origin.y() + (7 - rankOf(sq) + 0.5) * m_cell);
    }
    /* 冒烟测试用的"合成点击" (走的是和真鼠标事件完全同一条 onSquareClicked 路径) */
    void simulateClick(const QPoint &pt)
    {
        if (onSquareClicked) {
            onSquareClicked(squareAt(pt));
        }
    }
    Square selectedSquare() const { return m_selected; }
    int legalTargetCount() const { return (int)m_targets.size(); }

    std::function<void(Square)> onSquareClicked;

protected:
    void paintEvent(QPaintEvent *) override
    {
        QPainter p(this);
        p.setRenderHint(QPainter::Antialiasing, false);

        /* 棋盘是方的: 取短边, 居中 */
        const int side = qMin(width(), height());
        const int originX = (width() - side) / 2;
        const int originY = (height() - side) / 2;
        const int cell = side / 8;
        m_origin = QPoint(originX, originY);
        m_cell = cell;

        QFont labelFont = font();
        labelFont.setPointSize(qMax(8, cell / 5));
        p.setFont(labelFont);

        for (int rank = 7; rank >= 0; rank--) {
            for (int file = 0; file < 8; file++) {
                const int sq = makeSquare(file, rank);
                const QRect r(originX + file * cell,
                              originY + (7 - rank) * cell, cell, cell);
                const bool light = ((file + rank) & 1) != 0;
                QColor c = light ? QColor(0xF0, 0xD9, 0xB5) : QColor(0xB5, 0x88, 0x63);
                if (sq == m_selected) {
                    c = QColor(0x8F, 0xC4, 0x4F);
                } else if (m_last.valid() && (sq == m_last.from || sq == m_last.to)) {
                    c = light ? QColor(0xF6, 0xE7, 0x9E) : QColor(0xD9, 0xC2, 0x72);
                }
                p.fillRect(r, c);

                /* 落点提示: 空格画圆点, 可吃子画角标 */
                for (const Move &mv : m_targets) {
                    if (mv.from != m_selected) {
                        continue;
                    }
                    if (mv.to != sq) {
                        continue;
                    }
                    p.setPen(Qt::NoPen);
                    p.setBrush(m_board.pieceAt(sq) != NO_PIECE
                                   ? QColor(200, 60, 60, 180)
                                   : QColor(60, 60, 60, 110));
                    if (m_board.pieceAt(sq) != NO_PIECE) {
                        p.drawEllipse(r.adjusted(cell / 6, cell / 6, -cell / 6, -cell / 6));
                    } else {
                        const int d = cell / 4;
                        p.drawEllipse(r.center().x() - d / 2, r.center().y() - d / 2, d, d);
                    }
                }

                /* 棋子 */
                const int piece = m_board.pieceAt(sq);
                if (piece != NO_PIECE) {
                    QFont pf = font();
                    pf.setPointSize(qMax(16, cell * 3 / 5));
                    p.setFont(pf);
                    p.setPen(Qt::NoPen);
                    p.drawText(r, Qt::AlignCenter, unicodePiece(piece));

                    /* 简单描边: 一圈 1px 的深色/浅色轮廓, 让棋子在任何底色上都立得起来 */
                    p.setPen(colorOf(piece) == WHITE ? QColor(30, 30, 30)
                                                     : QColor(240, 240, 240));
                    p.drawRect(r.adjusted(1, 1, -2, -2));
                }
            }
        }

        /* 坐标字母/数字 */
        p.setPen(QColor(0x44, 0x44, 0x44));
        const char files[] = "abcdefgh";
        for (int file = 0; file < 8; file++) {
            const QRect r(originX + file * cell, originY + 8 * cell, cell, cell / 2);
            p.drawText(r, Qt::AlignCenter, QString(QChar(files[file])));
        }
        for (int rank = 7; rank >= 0; rank--) {
            const QRect r(originX - cell, originY + (7 - rank) * cell, cell, cell);
            p.drawText(r, Qt::AlignCenter, QString::number(rank + 1));
        }
    }

    void mousePressEvent(QMouseEvent *e) override
    {
        if (e->button() != Qt::LeftButton) {
            return;
        }
        const Square sq = squareAt(e->pos());
        if (sq != kNoSquare && onSquareClicked) {
            onSquareClicked(sq);
        }
    }

public:
    Board m_board;   /* 控制器每步同步进来 (只用于绘制) */
    Color m_playerSide = WHITE;

private:
    /* 白方 = U+265A..U+265F 实体字形, 黑方 = U+2654..U+2659 (直接写 Unicode:
     * 源码是 UTF-8, MSVC 用 /utf-8 编译, 不再经过字节字面量的坑) */
    static QString unicodePiece(int piece)
    {
        static const QChar white[7] = {
            QChar(), QChar(0x265F), QChar(0x265E), QChar(0x265D),
            QChar(0x265C), QChar(0x265B), QChar(0x265A)
        };
        static const QChar black[7] = {
            QChar(), QChar(0x2659), QChar(0x2658), QChar(0x2657),
            QChar(0x2656), QChar(0x2655), QChar(0x2654)
        };
        const int t = typeOf(piece);
        if (t < 1 || t > 6) {
            return QString();
        }
        return QString(colorOf(piece) == WHITE ? white[t] : black[t]);
    }

    Square m_selected = kNoSquare;
    Move m_last;
    std::vector<Move> m_targets;
    QPoint m_origin;
    int m_cell = 60;
};

Square BoardWidget::squareAt(const QPoint &pt) const
{
    if (m_cell <= 0) {
        return kNoSquare;
    }
    const int file = (pt.x() - m_origin.x()) / m_cell;
    const int row = (pt.y() - m_origin.y()) / m_cell;
    if (file < 0 || file > 7 || row < 0 || row > 7) {
        return kNoSquare;
    }
    return makeSquare(file, 7 - row);
}

/* ---------------------------------------------------------------------------
 *  MainWindow
 * ------------------------------------------------------------------------- */
class MainWindow : public QMainWindow
{
public:
    MainWindow()
    {
        setWindowTitle("intlchess - 国际象棋");
        buildUi();
        startNewGame();
    }

    /* 给 GUI 冒烟测试 (--selftest) 用: 直接读对局的 SAN 记谱 */
    std::string moveListSan() const { return m_game.moveListSan(); }
    const IntlGame &game() const { return m_game; }

private:
    void buildUi()
    {
        auto *central = new QWidget(this);
        auto *h = new QHBoxLayout(central);

        m_boardWidget = new BoardWidget(central);
        m_boardWidget->onSquareClicked = [this](Square sq) { onSquareClicked(sq); };
        h->addWidget(m_boardWidget, /*stretch*/ 3);

        auto *panel = new QWidget(central);
        auto *v = new QVBoxLayout(panel);

        m_status = new QLabel(panel);
        m_status->setWordWrap(true);
        m_status->setMinimumHeight(56);
        v->addWidget(m_status);

        auto *controls = new QGroupBox("控制", panel);
        auto *cv = new QVBoxLayout(controls);

        auto *modeRow = new QHBoxLayout();
        modeRow->addWidget(new QLabel("对战模式:", controls));
        m_mode = new QComboBox(controls);
        m_mode->addItem("人机 (我执白)");
        m_mode->addItem("人机 (我执黑)");
        m_mode->addItem("机机 (AI 对 AI)");
        modeRow->addWidget(m_mode);
        cv->addLayout(modeRow);

        auto *depthRow = new QHBoxLayout();
        depthRow->addWidget(new QLabel("AI 深度:", controls));
        m_depth = new QComboBox(controls);
        for (int d = 1; d <= 6; d++) {
            m_depth->addItem(QString::number(d) + (d <= 2 ? " (快)" : (d >= 5 ? " (慢)" : "")));
        }
        m_depth->setCurrentIndex(3);   /* 默认 4 层 */
        depthRow->addWidget(m_depth);
        cv->addLayout(depthRow);

        auto *btnRow = new QHBoxLayout();
        auto *newBtn = new QPushButton("新局", controls);
        auto *undoBtn = new QPushButton("悔棋", controls);
        auto *hintBtn = new QPushButton("提示", controls);
        btnRow->addWidget(newBtn);
        btnRow->addWidget(undoBtn);
        btnRow->addWidget(hintBtn);
        cv->addLayout(btnRow);

        v->addWidget(controls);

        v->addWidget(new QLabel("走法记录 (SAN):", panel));
        m_moves = new QTextEdit(panel);
        m_moves->setReadOnly(true);
        m_moves->setFont(QFont("Consolas", 10));
        v->addWidget(m_moves, /*stretch*/ 1);

        m_info = new QLabel(panel);
        m_info->setWordWrap(true);
        m_info->setStyleSheet("color:#555;");
        v->addWidget(m_info);

        h->addWidget(panel, /*stretch*/ 2);
        setCentralWidget(central);
        resize(1000, 700);

        connect(newBtn, &QPushButton::clicked, this, [this]() { startNewGame(); });
        connect(undoBtn, &QPushButton::clicked, this, [this]() { onUndo(); });
        connect(hintBtn, &QPushButton::clicked, this, [this]() { onHint(); });
        connect(m_mode, QOverload<int>::of(&QComboBox::currentIndexChanged), this,
                [this](int) { startNewGame(); });
    }

    /* 当前模式: 0 = 我执白, 1 = 我执黑, 2 = 机机 */
    int mode() const { return m_mode ? m_mode->currentIndex() : 0; }
    bool whiteIsHuman() const { return mode() == 0; }
    bool blackIsHuman() const { return mode() == 1; }

    void startNewGame()
    {
        m_game.reset();
        m_selected = kNoSquare;
        m_boardWidget->setPlayerSide(mode() == 1 ? BLACK : WHITE);
        m_boardWidget->setLastMove(Move());
        refreshAll();
        maybeRunAi();
    }

    void syncBoardToWidget()
    {
        m_boardWidget->m_board = m_game.board();
    }

    void refreshAll()
    {
        syncBoardToWidget();
        m_boardWidget->setSelected(m_selected);
        m_boardWidget->setLegalTargets(legalMovesFrom(m_selected));
        m_moves->setPlainText(QString::fromStdString(m_game.moveListSan()));
        m_moves->moveCursor(QTextCursor::End);

        Board::DrawReason why = Board::NOT_DRAW;
        const Board::Result r = m_game.result(&why);
        const Board &b = m_game.board();
        QString status;
        if (r == Board::ONGOING) {
            status = QString("第 %1 回合 — %2走")
                         .arg(b.fullmoveNumber())
                         .arg(b.sideToMove() == WHITE ? "白方" : "黑方");
            if (b.inCheck(b.sideToMove())) {
                status += "  【被将军】";
            }
        } else {
            status = QString::fromStdString(resultText(r, why));
        }
        m_status->setText(status);
        m_info->setText(QString("评估 (白方视角): %1   |   FEN: %2")
                            .arg(b.evaluate())
                            .arg(QString::fromStdString(b.fen())));
        m_boardWidget->update();
    }

    std::vector<Move> legalMovesFrom(Square sq) const
    {
        std::vector<Move> out;
        if (sq == kNoSquare) {
            return out;
        }
        std::vector<Move> all;
        Board copy = m_game.board();
        copy.generateLegal(all);
        for (const Move &m : all) {
            if (m.from == sq) {
                out.push_back(m);
            }
        }
        return out;
    }

    bool humanToMove() const
    {
        const Color side = m_game.board().sideToMove();
        if (side == WHITE) {
            return whiteIsHuman();
        }
        return blackIsHuman();
    }

    void maybeRunAi()
    {
        if (humanToMove()) {
            return;
        }
        if (m_game.result() != Board::ONGOING) {
            return;
        }
        /* 用单次事件循环把"AI 思考"排到当前 UI 操作之后, 让界面先把人这一手画出来 */
        QTimer::singleShot(30, this, [this]() { runAiMove(); });
    }

    void runAiMove()
    {
        if (humanToMove() || m_game.result() != Board::ONGOING) {
            return;
        }
        SearchOptions opt;
        opt.depth = m_depth ? m_depth->currentIndex() + 1 : 4;
        opt.maxTimeMs = 2000;
        m_status->setText("AI 思考中…");
        qApp->processEvents();
        const SearchResult r = findBestMove(m_game.board(), m_game.historyWithCurrent(), opt);
        if (!r.move.valid() || !m_game.play(r.move)) {
            m_info->setText("AI 返回了非法走法 (不应发生), 已停手。");
            return;
        }
        m_boardWidget->setLastMove(r.move);
        m_selected = kNoSquare;
        refreshAll();
        m_info->setText(QString("AI: %1  (%2)").arg(QString::fromStdString(r.note))
                                       .arg(bestMoveSan(r.move)));
        maybeRunAi();
    }

    void onUndo()
    {
        /* 人机: 退回到"我又要动"的状态; 机机: 退一手 */
        const int plies = (mode() == 2) ? 1 : 2;
        if (!m_game.undo(plies)) {
            return;
        }
        m_boardWidget->setLastMove(m_game.moves().empty() ? Move() : m_game.moves().back());
        m_selected = kNoSquare;
        refreshAll();
        /* 若退到 AI 该走 (机机模式), 让它继续; 人机模式退两步后一定轮到我 */
        if (mode() == 2) {
            maybeRunAi();
        }
    }

    void onHint()
    {
        SearchOptions opt;
        opt.depth = 4;
        opt.maxTimeMs = 1500;
        const SearchResult r = findBestMove(m_game.board(), m_game.historyWithCurrent(), opt);
        if (r.move.valid()) {
            QMessageBox::information(this, "提示",
                                     QString("建议: %1  (%2)")
                                         .arg(bestMoveSan(r.move))
                                         .arg(QString::fromStdString(r.note)));
        }
    }

    QString bestMoveSan(const Move &m) const
    {
        Board copy = m_game.board();
        return QString::fromStdString(moveToSan(copy, m));
    }

    void onSquareClicked(Square sq)
    {
        if (m_game.result() != Board::ONGOING || !humanToMove()) {
            return;
        }
        Board &b = m_game.board();
        const int piece = b.pieceAt(sq);

        /* 第一次点: 选自己的子 */
        if (m_selected == kNoSquare) {
            if (piece != NO_PIECE && colorOf(piece) == b.sideToMove()) {
                m_selected = sq;
                refreshAll();
            }
            return;
        }

        /* 第二次点: 落点 (如果点的是自己的另一个子, 换选中) */
        if (piece != NO_PIECE && colorOf(piece) == b.sideToMove() && sq != m_selected) {
            m_selected = sq;
            refreshAll();
            return;
        }

        const std::vector<Move> targets = legalMovesFrom(m_selected);
        for (const Move &m : targets) {
            if (m.to != sq) {
                continue;
            }
            Move chosen = m;
            /* 升变: 默认后; 有多个升变选项时弹窗 */
            int promoCount = 0;
            for (const Move &x : targets) {
                if (x.to == sq && (x.flags & MF_PROMOTION)) {
                    promoCount++;
                }
            }
            if (promoCount > 1) {
                QStringList items{"后 (Q)", "车 (R)", "象 (B)", "马 (N)"};
                bool ok = false;
                const QString pick = QInputDialog::getItem(
                    this, "升变", "这个兵升变成什么?", items, 0, false, &ok);
                if (!ok) {
                    return;
                }
                const int idx = items.indexOf(pick);
                const int wanted[4] = { QUEEN, ROOK, BISHOP, KNIGHT };
                for (const Move &x : targets) {
                    if (x.to == sq && (x.flags & MF_PROMOTION) && x.promote == wanted[idx]) {
                        chosen = x;
                    }
                }
            }
            if (m_game.play(chosen)) {
                m_boardWidget->setLastMove(chosen);
                m_selected = kNoSquare;
                refreshAll();
                maybeRunAi();
            }
            return;
        }

        /* 点到非法落点: 取消选中 */
        m_selected = kNoSquare;
        refreshAll();
    }

    IntlGame m_game;
    BoardWidget *m_boardWidget = nullptr;
    QLabel *m_status = nullptr;
    QLabel *m_info = nullptr;
    QTextEdit *m_moves = nullptr;
    QComboBox *m_mode = nullptr;
    QComboBox *m_depth = nullptr;
    Square m_selected = kNoSquare;
};

/* ---------------------------------------------------------------------------
 *  GUI 冒烟测试: --selftest
 * ---------------------------------------------------------------------------
 *  为什么要有它: 界面这东西"编译通过 + 起得来"完全不能证明"点一下真的会走棋"。
 *  而本机(以及任何没有图形桌面的 CI)都不方便截图比图。所以这里做一次**有头**的
 *  冒烟(需要真窗口, 但不需要人看): 把窗口摆出来, 走完整的点击路径
 *  (点 e2 -> 有选中 -> 点 e4 -> 棋谱出现 e4), 并在失败时非零退出。
 *
 *  测试的是**与人对弈那一条**路径: 走完人这一手之后 AI 会排一个 30 ms 后的
 *  单次事件(见 maybeRunAi), 这里在断言后直接返回, 不等它 —— 断言只看"人这一手
 *  真的进了对局", 这正是 GUI 最容易断的一环。
 *
 *  用法: intlchess_gui.exe --selftest
 *  退出码: 0 = 通过, 1 = 失败(并把失败点打到 stdout)。
 */
int runGuiSelfTest()
{
    MainWindow w;
    w.show();
    QApplication::processEvents();      /* 让第一次 show 完成, 棋盘拿到尺寸 */

    /* 棋盘是中央 widget 的第一个子项 (见 buildUi 的 h->addWidget(m_boardWidget, 3));
     * 不用 findChild 是因为那要求 BoardWidget 带 Q_OBJECT (要跑 moc), 而本文件
     * 刻意把 moc 挡在外面 (--selftest 只是冒烟, 不值得为它引入一处 moc 依赖)。 */
    BoardWidget *board = nullptr;
    if (w.centralWidget() && w.centralWidget()->layout() &&
        w.centralWidget()->layout()->count() > 0) {
        board = dynamic_cast<BoardWidget *>(
            w.centralWidget()->layout()->itemAt(0)->widget());
    }
    if (!board) {
        std::cout << "[selftest] FAIL: 找不到 BoardWidget\n";
        return 1;
    }
    const QPoint e2 = board->centerOfSquare(makeSquare(4, 1));
    const QPoint e4 = board->centerOfSquare(makeSquare(4, 3));

    board->simulateClick(e2);
    if (board->selectedSquare() != makeSquare(4, 1)) {
        std::cout << "[selftest] FAIL: 点 e2 之后没有选中 e2 (selected="
                  << board->selectedSquare() << ")\n";
        return 1;
    }
    if (board->legalTargetCount() == 0) {
        std::cout << "[selftest] FAIL: 选中 e2 之后没有合法落点\n";
        return 1;
    }
    board->simulateClick(e4);
    if (w.moveListSan().find("e4") == std::string::npos) {
        std::cout << "[selftest] FAIL: 点 e4 之后棋谱里没有 e4 (现在是 \""
                  << w.moveListSan() << "\")\n";
        return 1;
    }
    std::cout << "[selftest] OK: e2e4 走通, 棋谱 = \"" << w.moveListSan() << "\"\n";
    return 0;
}

} // namespace

int main(int argc, char **argv)
{
    QApplication app(argc, argv);
    QApplication::setApplicationName("intlchess");

    bool selfTest = false;
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--selftest") == 0) {
            selfTest = true;
        }
    }
    if (selfTest) {
        return runGuiSelfTest();
    }

    MainWindow w;
    w.show();
    return app.exec();
}
