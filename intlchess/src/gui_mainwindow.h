#ifndef INTL_GUI_MAINWINDOW_H
#define INTL_GUI_MAINWINDOW_H

/*
 * ============================================================================
 *  gui_mainwindow.h - 主窗口
 * ============================================================================
 *
 *  版式参照中国象棋程序 (mainwindow.cpp + mainwindow.ui):
 *    左边棋盘 | 右边控制面板 (双方 agent 选择 / 对局控制 / 局面信息 / 走法记录)
 *    菜单栏 + 工具栏 + 状态栏, 以及"棋谱库" (存/取对局)。
 *
 *  与本工程其它部分的关系:
 *    * 规则/终局/记谱 = intlchess_core (与命令行版同一份);
 *    * agent = intlchess 的 PlayerBase (人 / Alpha-Beta / 训练好的 RL 模型);
 *    * AI 搜索在**后台线程**跑 (QtConcurrent), 主线程只接收结果 —— 这是相对
 *      上一版 GUI 的最重要改进: 那版在 UI 线程里同步搜, 最多卡 1.5 s。
 *
 *  给 --selftest 暴露的接口: 走一步、悔棋、跳到第 N 手、状态摘要。
 */

#include <QMainWindow>
#include <QComboBox>
#include <QLabel>
#include <QLineEdit>
#include <QPushButton>
#include <QSpinBox>
#include <QTableWidget>
#include <QString>
#include <QStringList>
#include <QVector>

#include <functional>
#include <memory>
#include <vector>

#include "intl_board.h"
#include "intl_game.h"
#include "intl_players.h"
#include "gui_board.h"
#include "gui_widgets.h"

namespace intl {
namespace gui {

class MainWindow : public QMainWindow
{
    Q_OBJECT
public:
    explicit MainWindow(QWidget *parent = nullptr);
    ~MainWindow() override;

    /* ---- 给冒烟测试的接口 (也方便脚本驱动) ---- */
    bool playHumanMove(const Move &m);          /* 按"人走一手"处理 */
    QString moveListSan() const;
    QString statusText() const;
    const Board &board() const { return m_game.board(); }
    BoardWidget *boardWidget() const { return m_board; }
    bool undoOnce();                            /* 悔一手 (机机/人机都退一手) */
    bool jumpToPly(int ply);                    /* 跳到第 ply 手之后 (0 = 开局) */
    int plyCount() const { return m_game.plyCount(); }
    void startNewGame();
    QString gameFilePath() const { return m_dbPath; }
    /* 下拉框里"固定选项"的 spec 列表 (下标 == 下拉框下标, 人类 = "human")。
     * 给冒烟测试用: 标签表和 spec 表是同一张表, 所以这里返回的就是下拉框真正
     * 会交给 makeAgentFromSpec 的东西 —— 断言它可构造, 就钉住了"选中的项能真的
     * 走棋" (中间插一项导致错位这类事故, 编译期发现不了)。 */
    static QStringList fixedAgentSpecs();

private slots:
    void onSquareClicked(int square);
    void onModeChanged();
    void onNewGame();
    void onUndo();
    void onRedo();
    void onFlipBoard(bool on);
    void onHint();
    void onCopyFen();
    void onSaveGame();
    void onLoadGame();
    void onDeleteGame();
    void onJumpRequested(int ply);
    void onFirst();
    void onPrev();
    void onNext();
    void onLast();
    void onAbout();

private:
    void buildUi();
    void buildMenuBar();
    void buildToolBar();
    void buildStatusBar();
    void applyTheme();
    bool ensureEngine();
    void syncBoardToWidget();
    void refreshAll();
    void refreshMoveList();
    void refreshStatus();
    void refreshEvalBar();
    void startAiIfNeeded();
    void scheduleAiThinking(int delayMs);
    void runAiThinking(int generation, QString spec, int timeMs);
    void applyAiMove(const Move &m);
    void cancelAi();
    PlayerBase *agentForSide(Color c) const;
    QString agentSpecForSide(Color c) const;
    void setControlsEnabled(bool on);
    void loadGamesFromDisk();
    void saveGamesToDisk();
    /* 每手之前调用, 记录"被吃子"给记谱/统计 (与 CLI 一致) */
    void recordMoveResult(const Move &m, Board &after);
    void updateMaterialLabel();

    IntlGame m_game;
    QStringList m_san;              /* 每手的 SAN */
    QStringList m_coord;            /* 每手的 UCI */

    BoardWidget *m_board = nullptr;
    ThinkingIndicator *m_thinking = nullptr;
    MoveListWidget *m_moveList = nullptr;

    /* 控制面板 */
    QComboBox *m_whiteAgent = nullptr;
    QComboBox *m_blackAgent = nullptr;
    QSpinBox *m_aiTime = nullptr;
    QLabel *m_statusLabel = nullptr;
    QLabel *m_evalLabel = nullptr;
    QLabel *m_materialLabel = nullptr;
    QLabel *m_fenLabel = nullptr;
    QLabel *m_plyLabel = nullptr;
    QTableWidget *m_gameTable = nullptr;
    QPushButton *m_newBtn = nullptr;
    QPushButton *m_undoBtn = nullptr;
    QPushButton *m_redoBtn = nullptr;
    QPushButton *m_hintBtn = nullptr;
    QLineEdit *m_searchEdit = nullptr;

    /* AI 线程状态 */
    int m_aiGeneration = 0;
    bool m_aiRunning = false;
    bool m_redoPending = false;

    /* 走子历史 (悔棋时用; IntlGame 自己也有, 这里是"被吃子"等界面信息) */
    std::vector<Move> m_moveHistory;

    QString m_dbPath;
};

} // namespace gui
} // namespace intl

#endif // INTL_GUI_MAINWINDOW_H
