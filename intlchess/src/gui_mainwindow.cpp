/*
 * gui_mainwindow.cpp - 国际象棋主窗口
 *
 * 结构对齐中国象棋程序的 mainwindow:
 *   * 菜单栏: 对局 / 视图 / 棋谱库 / 帮助
 *   * 工具栏: 新局 / 悔棋 / 重做 / 翻转 / 提示
 *   * 左侧: 棋盘 (BoardWidget) + 思考指示条
 *   * 右侧: 控制面板 (双方 agent / 思考时限 / 局面信息) + 走法记录 +
 *           棋谱库 (一个纯文本的 .pgn 风格文件, 无 SQL 依赖)
 *
 * 线程模型 (与上一版 GUI 的关键差别):
 *   AI 搜索用 QtConcurrent 在后台跑, 结果通过 QMetaObject::invokeMethod 回主线程。
 *   generation 计数保证"悔棋/新局之后回来一个过期结果"会被丢弃 —— 这类竞态在
 *   同步版本里不存在, 所以上面那一版没有暴露, 但换成异步之后必须显式处理。
 */
#include "gui_mainwindow.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include <QAction>
#include <QApplication>
#include <QCheckBox>
#include <QClipboard>
#include <QComboBox>
#include <QDir>
#include <QCoreApplication>
#include <QFile>
#include <QFileDialog>
#include <QFormLayout>
#include <QInputDialog>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QLabel>
#include <QLineEdit>
#include <QMenuBar>
#include <QMessageBox>
#include <QPainter>
#include <QPushButton>
#include <QScrollBar>
#include <QSpinBox>
#include <QSplitter>
#include <QStatusBar>
#include <QTableWidget>
#include <QTextEdit>
#include <QTimer>
#include <QToolBar>
#include <QToolButton>
#include <QVBoxLayout>
#include <QtConcurrent>
#include <QDateTime>
#include <QFutureWatcher>
#include <QTextStream>

#include "intl_notation.h"
#include "intl_player_agents.h"
#include "intl_search.h"

namespace intl {
namespace gui {

namespace {

/* 棋谱库文件的一行: 时间 \t 结果 \t 手数 \t 走法(空格分隔) \t 终局 FEN */
const char *kDbHeader = "# intlchess games v1: time \\t result \\t plies \\t moves \\t fen\n";

/* ---------------------------------------------------------------------------
 *  GUI 下拉框的"固定 agent 选项": 标签与 spec **合成一张表**。
 *  为什么: 之前标签列表 (`kinds`) 与 `agentSpecForSide` 的 switch 是两份独立的
 *  顺序, 中间插一项就静默错位 (下拉写着"MCTS", 实际构造的却是别的东西)。
 *  合成一张表之后, 下标就是下拉框下标, 错位不可能再发生。
 * ------------------------------------------------------------------------- */
struct AgentChoice
{
    const char *label;
    const char *spec;
};

const AgentChoice kFixedChoices[] = {
    { "人类", "human" },
    { "Alpha-Beta · 弱 (depth 2)", "ab:2" },
    { "Alpha-Beta · 中 (depth 3)", "ab:3" },
    { "Alpha-Beta · 强 (depth 4)", "ab:4" },
    { "Alpha-Beta · 很强 (depth 5)", "ab:5" },
    { "随机 (对照)", "random" },
    /* 无网络 MCTS: 同一棵 PUCT 树 + 随机 rollout 叶子 (mcts: spec)。
     * 放进 GUI 是因为它是"树没坏"的活体探针 —— 不需要权重文件也能搜。 */
    { "MCTS · 无网络 (32 次模拟)", "mcts:32" },
    { "MCTS · 无网络 (128 次模拟)", "mcts:128" }
};

const int kFixedChoiceCount = (int)(sizeof(kFixedChoices) / sizeof(kFixedChoices[0]));

QString resultToString(Board::Result r, Board::DrawReason why)
{
    switch (r) {
    case Board::WHITE_WIN: return QString::fromUtf8("白胜");
    case Board::BLACK_WIN: return QString::fromUtf8("黑胜");
    case Board::DRAW: return QString::fromUtf8("和棋");
    default: return QString::fromUtf8("进行中");
    }
    (void)why;
}

/* 局面材料差 (白 - 黑), 用"兵"为单位 */
int materialBalance(const Board &b)
{
    static const int kVal[7] = { 0, 1, 3, 3, 5, 9, 0 };
    int white = 0, black = 0;
    for (int sq = 0; sq < 120; sq++) {
        const int p = b.pieceAt(sq);
        if (p == NO_PIECE) {
            continue;
        }
        if (colorOf(p) == WHITE) {
            white += kVal[typeOf(p)];
        } else {
            black += kVal[typeOf(p)];
        }
    }
    return white - black;
}

} // namespace

/* =========================================================================
 *  构造 / UI
 * ========================================================================= */

MainWindow::MainWindow(QWidget *parent) : QMainWindow(parent)
{
    setWindowTitle(QString::fromUtf8("国际象棋 · intlchess"));
    setMinimumSize(1120, 760);
    m_dbPath = QDir::current().filePath("intlchess_games.tsv");

    buildUi();
    buildMenuBar();
    buildToolBar();
    buildStatusBar();
    applyTheme();
    loadGamesFromDisk();
    startNewGame();
}

MainWindow::~MainWindow() = default;

void MainWindow::buildUi()
{
    auto *central = new QWidget(this);
    auto *h = new QHBoxLayout(central);
    h->setContentsMargins(10, 8, 10, 8);
    h->setSpacing(10);

    /* ---- 左: 棋盘 + 思考条 ---- */
    auto *left = new QWidget(central);
    auto *lv = new QVBoxLayout(left);
    lv->setContentsMargins(0, 0, 0, 0);
    lv->setSpacing(6);
    m_board = new BoardWidget(left);
    m_board->onSquareClicked = [this](Square sq) { onSquareClicked(sq); };
    lv->addWidget(m_board, /*stretch*/ 1);
    m_thinking = new ThinkingIndicator(left);
    lv->addWidget(m_thinking);
    h->addWidget(left, /*stretch*/ 5);

    /* ---- 右: 控制面板 ---- */
    auto *panel = new QWidget(central);
    auto *pv = new QVBoxLayout(panel);
    pv->setContentsMargins(0, 0, 0, 0);
    pv->setSpacing(8);

    /* 对局信息 */
    auto *info = new QGroupBox(QString::fromUtf8("对局"), panel);
    auto *infoV = new QVBoxLayout(info);
    m_statusLabel = new QLabel(info);
    m_statusLabel->setObjectName("statusLabel");
    m_statusLabel->setWordWrap(true);
    infoV->addWidget(m_statusLabel);
    auto *infoRow = new QHBoxLayout();
    m_plyLabel = new QLabel(info);
    m_evalLabel = new QLabel(info);
    m_materialLabel = new QLabel(info);
    m_plyLabel->setObjectName("mutedLabel");
    m_evalLabel->setObjectName("mutedLabel");
    m_materialLabel->setObjectName("mutedLabel");
    infoRow->addWidget(m_plyLabel);
    infoRow->addWidget(m_evalLabel);
    infoRow->addWidget(m_materialLabel);
    infoRow->addStretch(1);
    infoV->addLayout(infoRow);
    pv->addWidget(info);

    /* 双方 agent */
    auto *agents = new QGroupBox(QString::fromUtf8("双方"), panel);
    auto *ag = new QFormLayout(agents);
    m_whiteAgent = new QComboBox(agents);
    m_blackAgent = new QComboBox(agents);
    QStringList kinds;
    kinds.reserve(kFixedChoiceCount);
    for (int i = 0; i < kFixedChoiceCount; i++) {
        kinds.append(QString::fromUtf8(kFixedChoices[i].label));
    }
    m_whiteAgent->addItems(kinds);
    m_blackAgent->addItems(kinds);
    /* models/*.dat: 训练好的 RL 模型也接进下拉框 (与命令行 rl: spec 同一条路径) */
    {
        QDir dir(QDir::current().filePath("models"));
        if (!dir.exists()) {
            dir = QDir(QCoreApplication::applicationDirPath() + "/models");
        }
        const QStringList files = dir.entryList(QStringList() << "*.dat", QDir::Files);
        for (const QString &f : files) {
            const QString label = QString::fromUtf8("RL 模型 · ") + f;
            m_whiteAgent->addItem(label, dir.filePath(f));
            m_blackAgent->addItem(label, dir.filePath(f));
        }
    }
    m_whiteAgent->setCurrentIndex(0);
    m_blackAgent->setCurrentIndex(3);
    ag->addRow(QString::fromUtf8("白方:"), m_whiteAgent);
    ag->addRow(QString::fromUtf8("黑方:"), m_blackAgent);
    m_aiTime = new QSpinBox(agents);
    m_aiTime->setRange(100, 30000);
    m_aiTime->setSingleStep(100);
    m_aiTime->setValue(1500);
    m_aiTime->setSuffix(QString::fromUtf8(" ms"));
    ag->addRow(QString::fromUtf8("思考时限:"), m_aiTime);
    connect(m_whiteAgent, QOverload<int>::of(&QComboBox::currentIndexChanged), this,
            [this](int) { onModeChanged(); });
    connect(m_blackAgent, QOverload<int>::of(&QComboBox::currentIndexChanged), this,
            [this](int) { onModeChanged(); });
    pv->addWidget(agents);

    /* 对局控制 */
    auto *controls = new QGroupBox(QString::fromUtf8("控制"), panel);
    auto *cv = new QHBoxLayout(controls);
    m_newBtn = new QPushButton(QString::fromUtf8("新局"), controls);
    m_undoBtn = new QPushButton(QString::fromUtf8("悔棋"), controls);
    m_redoBtn = new QPushButton(QString::fromUtf8("重做"), controls);
    m_hintBtn = new QPushButton(QString::fromUtf8("提示"), controls);
    cv->addWidget(m_newBtn);
    cv->addWidget(m_undoBtn);
    cv->addWidget(m_redoBtn);
    cv->addWidget(m_hintBtn);
    connect(m_newBtn, &QPushButton::clicked, this, &MainWindow::onNewGame);
    connect(m_undoBtn, &QPushButton::clicked, this, &MainWindow::onUndo);
    connect(m_redoBtn, &QPushButton::clicked, this, &MainWindow::onRedo);
    connect(m_hintBtn, &QPushButton::clicked, this, &MainWindow::onHint);
    pv->addWidget(controls);

    /* 走法记录 */
    auto *movesBox = new QGroupBox(QString::fromUtf8("走法记录"), panel);
    auto *mv = new QVBoxLayout(movesBox);
    m_moveList = new MoveListWidget(movesBox);
    m_moveList->setMinimumHeight(160);
    connect(m_moveList, &MoveListWidget::jumpRequested, this, &MainWindow::onJumpRequested);
    auto *navRow = new QHBoxLayout();
    auto *firstBtn = new QPushButton(QString::fromUtf8("|◀"), movesBox);
    auto *prevBtn = new QPushButton(QString::fromUtf8("◀"), movesBox);
    auto *nextBtn = new QPushButton(QString::fromUtf8("▶"), movesBox);
    auto *lastBtn = new QPushButton(QString::fromUtf8("▶|"), movesBox);
    for (auto *b : { firstBtn, prevBtn, nextBtn, lastBtn }) {
        b->setFixedWidth(40);
    }
    navRow->addStretch(1);
    navRow->addWidget(firstBtn);
    navRow->addWidget(prevBtn);
    navRow->addWidget(nextBtn);
    navRow->addWidget(lastBtn);
    navRow->addStretch(1);
    connect(firstBtn, &QPushButton::clicked, this, &MainWindow::onFirst);
    connect(prevBtn, &QPushButton::clicked, this, &MainWindow::onPrev);
    connect(nextBtn, &QPushButton::clicked, this, &MainWindow::onNext);
    connect(lastBtn, &QPushButton::clicked, this, &MainWindow::onLast);
    mv->addWidget(m_moveList, /*stretch*/ 1);
    mv->addLayout(navRow);
    pv->addWidget(movesBox, /*stretch*/ 1);

    /* 棋谱库 */
    auto *dbBox = new QGroupBox(QString::fromUtf8("棋谱库"), panel);
    auto *dbv = new QVBoxLayout(dbBox);
    auto *dbRow = new QHBoxLayout();
    auto *saveBtn = new QPushButton(QString::fromUtf8("保存本局"), dbBox);
    auto *loadBtn = new QPushButton(QString::fromUtf8("载入选中"), dbBox);
    auto *delBtn = new QPushButton(QString::fromUtf8("删除选中"), dbBox);
    dbRow->addWidget(saveBtn);
    dbRow->addWidget(loadBtn);
    dbRow->addWidget(delBtn);
    dbRow->addStretch(1);
    dbv->addLayout(dbRow);
    m_gameTable = new QTableWidget(dbBox);
    m_gameTable->setColumnCount(4);
    m_gameTable->setHorizontalHeaderLabels({ QString::fromUtf8("时间"),
                                             QString::fromUtf8("结果"),
                                             QString::fromUtf8("手数"),
                                             QString::fromUtf8("走法") });
    m_gameTable->horizontalHeader()->setStretchLastSection(true);
    m_gameTable->verticalHeader()->setVisible(false);
    m_gameTable->setEditTriggers(QAbstractItemView::NoEditTriggers);
    m_gameTable->setSelectionBehavior(QAbstractItemView::SelectRows);
    m_gameTable->setSelectionMode(QAbstractItemView::SingleSelection);
    m_gameTable->setMinimumHeight(110);
    dbv->addWidget(m_gameTable, /*stretch*/ 1);
    connect(saveBtn, &QPushButton::clicked, this, &MainWindow::onSaveGame);
    connect(loadBtn, &QPushButton::clicked, this, &MainWindow::onLoadGame);
    connect(delBtn, &QPushButton::clicked, this, &MainWindow::onDeleteGame);
    pv->addWidget(dbBox, /*stretch*/ 1);

    m_fenLabel = new QLabel(panel);
    m_fenLabel->setObjectName("fenLabel");
    m_fenLabel->setTextInteractionFlags(Qt::TextSelectableByMouse);
    m_fenLabel->setWordWrap(true);
    pv->addWidget(m_fenLabel);

    h->addWidget(panel, /*stretch*/ 4);
    setCentralWidget(central);
}

void MainWindow::buildMenuBar()
{
    auto *gameMenu = menuBar()->addMenu(QString::fromUtf8("对局(&G)"));
    auto *newAct = gameMenu->addAction(QString::fromUtf8("新局(&N)"));
    newAct->setShortcut(QKeySequence::New);
    connect(newAct, &QAction::triggered, this, &MainWindow::onNewGame);
    auto *undoAct = gameMenu->addAction(QString::fromUtf8("悔棋(&U)"));
    undoAct->setShortcut(QKeySequence::Undo);
    connect(undoAct, &QAction::triggered, this, &MainWindow::onUndo);
    auto *redoAct = gameMenu->addAction(QString::fromUtf8("重做(&R)"));
    redoAct->setShortcut(QKeySequence::Redo);
    connect(redoAct, &QAction::triggered, this, &MainWindow::onRedo);
    gameMenu->addSeparator();
    auto *hintAct = gameMenu->addAction(QString::fromUtf8("提示(&H)"));
    connect(hintAct, &QAction::triggered, this, &MainWindow::onHint);
    gameMenu->addSeparator();
    auto *quitAct = gameMenu->addAction(QString::fromUtf8("退出(&Q)"));
    quitAct->setShortcut(QKeySequence::Quit);
    connect(quitAct, &QAction::triggered, this, &QWidget::close);

    auto *viewMenu = menuBar()->addMenu(QString::fromUtf8("视图(&V)"));
    auto *flipAct = viewMenu->addAction(QString::fromUtf8("翻转棋盘(&F)"));
    flipAct->setCheckable(true);
    connect(flipAct, &QAction::toggled, this, &MainWindow::onFlipBoard);
    auto *fenAct = viewMenu->addAction(QString::fromUtf8("复制 FEN(&C)"));
    connect(fenAct, &QAction::triggered, this, &MainWindow::onCopyFen);

    auto *dbMenu = menuBar()->addMenu(QString::fromUtf8("棋谱库(&D)"));
    auto *saveAct = dbMenu->addAction(QString::fromUtf8("保存本局(&S)"));
    connect(saveAct, &QAction::triggered, this, &MainWindow::onSaveGame);
    auto *loadAct = dbMenu->addAction(QString::fromUtf8("载入选中(&L)"));
    connect(loadAct, &QAction::triggered, this, &MainWindow::onLoadGame);

    auto *helpMenu = menuBar()->addMenu(QString::fromUtf8("帮助(&H)"));
    auto *aboutAct = helpMenu->addAction(QString::fromUtf8("关于(&A)"));
    connect(aboutAct, &QAction::triggered, this, &MainWindow::onAbout);
}

void MainWindow::buildToolBar()
{
    auto *tb = addToolBar(QString::fromUtf8("主工具栏"));
    tb->setMovable(false);
    tb->setIconSize(QSize(18, 18));
    auto *newAct = tb->addAction(QString::fromUtf8("新局"));
    connect(newAct, &QAction::triggered, this, &MainWindow::onNewGame);
    auto *undoAct = tb->addAction(QString::fromUtf8("悔棋"));
    connect(undoAct, &QAction::triggered, this, &MainWindow::onUndo);
    auto *redoAct = tb->addAction(QString::fromUtf8("重做"));
    connect(redoAct, &QAction::triggered, this, &MainWindow::onRedo);
    auto *hintAct = tb->addAction(QString::fromUtf8("提示"));
    connect(hintAct, &QAction::triggered, this, &MainWindow::onHint);
    auto *flipAct = tb->addAction(QString::fromUtf8("翻转"));
    connect(flipAct, &QAction::triggered, this,
            [this]() { m_board->setFlipped(!m_board->isFlipped()); });
    tb->addSeparator();
    auto *fenAct = tb->addAction(QString::fromUtf8("复制 FEN"));
    connect(fenAct, &QAction::triggered, this, &MainWindow::onCopyFen);
    auto *saveAct = tb->addAction(QString::fromUtf8("保存本局"));
    connect(saveAct, &QAction::triggered, this, &MainWindow::onSaveGame);
}

void MainWindow::buildStatusBar()
{
    statusBar()->showMessage(QString::fromUtf8("就绪"));
    auto *perm = new QLabel(this);
    perm->setObjectName("mutedLabel");
    perm->setText(QString::fromUtf8("规则/终局/记谱 = intlchess_core (与命令行版同一份)"));
    statusBar()->addPermanentWidget(perm);
}

void MainWindow::applyTheme()
{
    /* 参照 appstyle.qss 的配色: 暖色底、深棕边框、绿色强调 */
    setStyleSheet(R"(
        QMainWindow, QWidget { background: #f7f1e3; color: #2b241c; }
        QGroupBox {
            border: 1px solid #d8cbb2; border-radius: 6px;
            margin-top: 10px; padding-top: 8px; background: #fdfaf1;
        }
        QGroupBox::title {
            subcontrol-origin: margin; left: 10px; padding: 0 4px;
            color: #6d4c2f; font-weight: bold;
        }
        QPushButton {
            background: #fffaf0; border: 1px solid #c9b892; border-radius: 4px;
            padding: 5px 10px; color: #3a2d1e;
        }
        QPushButton:hover { background: #ffe9c4; }
        QPushButton:pressed { background: #f2d9a8; }
        QComboBox, QSpinBox, QLineEdit {
            background: #fffdf7; border: 1px solid #c9b892; border-radius: 4px;
            padding: 3px 6px;
        }
        QTableWidget {
            background: #fffdf7; alternate-background-color: #f6efdf;
            gridline-color: #e0d4bd;
        }
        QHeaderView::section {
            background: #ece0c4; color: #4a3826; border: 1px solid #d8cbb2;
            padding: 3px 6px;
        }
        QStatusBar { background: #ece0c4; }
        QToolBar { background: #ece0c4; border: none; spacing: 4px; padding: 2px; }
        QLabel#statusLabel { font-size: 14px; font-weight: bold; color: #3a2d1e; }
        QLabel#mutedLabel { color: #7a6a52; }
        QLabel#fenLabel { color: #7a6a52; font-family: Consolas, monospace; font-size: 11px; }
    )");
}

/* =========================================================================
 *  对局流程
 * ========================================================================= */

void MainWindow::startNewGame()
{
    cancelAi();
    m_game.reset();
    m_san.clear();
    m_coord.clear();
    m_moveHistory.clear();
    m_redoPending = false;
    m_board->setSelected(kNoSquare);
    m_board->setLastMove(Move());
    m_board->setFlipped(false);
    m_board->setPlayerSide(WHITE);
    refreshAll();
    startAiIfNeeded();
}

QString MainWindow::agentSpecForSide(Color c) const
{
    const QComboBox *box = (c == WHITE) ? m_whiteAgent : m_blackAgent;
    if (!box) {
        return QString::fromUtf8("ab:3");
    }
    const int idx = box->currentIndex();
    if (idx >= 0 && idx < kFixedChoiceCount) {
        return QString::fromUtf8(kFixedChoices[idx].spec);
    }
    /* 固定项之后是 models/ 里的 RL 模型; userData 里存了完整路径。
     * 骨干默认 mlp (训练 CLI 的默认), 用 64 次模拟。 */
    const QString path = box->itemData(idx).toString();
    if (path.isEmpty()) {
        return QString::fromUtf8("ab:3");
    }
    return QString::fromUtf8("rl:") + path + QString::fromUtf8(":mlp:sims=64");
}

QStringList MainWindow::fixedAgentSpecs()
{
    QStringList out;
    for (int i = 0; i < kFixedChoiceCount; i++) {
        out.append(QString::fromUtf8(kFixedChoices[i].spec));
    }
    return out;
}

PlayerBase *MainWindow::agentForSide(Color c) const
{
    const QString spec = agentSpecForSide(c);
    if (spec == QString::fromUtf8("human")) {
        return nullptr;
    }
    /* 共享缓存 (裸指针 + 手动管理): AlphaBetaPlayer 内部带引擎 (置换表),
     * 每手重建会丢掉它。这里刻意不用 unique_ptr 作 map 值 —— QHash 的迭代器
     * 需要一个可拷贝的值类型。 */
    static QHash<QString, PlayerBase *> cache;
    auto it = cache.constFind(spec);
    if (it != cache.constEnd()) {
        return it.value();
    }
    std::string err;
    PlayerBase *p = makeAgentFromSpec(spec.toStdString(), &err).release();
    if (!p) {
        return nullptr;
    }
    cache.insert(spec, p);
    return p;
}

bool MainWindow::ensureEngine()
{
    return agentForSide(WHITE) != nullptr || agentForSide(BLACK) != nullptr;
}

void MainWindow::startAiIfNeeded()
{
    if (m_aiRunning) {
        return;
    }
    if (m_game.result() != Board::ONGOING) {
        return;
    }
    const Color side = m_game.board().sideToMove();
    const QString spec = agentSpecForSide(side);
    if (spec == QString::fromUtf8("human")) {
        return;
    }
    scheduleAiThinking(60);
}

void MainWindow::scheduleAiThinking(int delayMs)
{
    if (m_aiRunning) {
        return;
    }
    const Color side = m_game.board().sideToMove();
    const QString spec = agentSpecForSide(side);
    if (spec == QString::fromUtf8("human")) {
        return;
    }
    m_aiRunning = true;
    ++m_aiGeneration;
    const int gen = m_aiGeneration;
    m_thinking->setActive(true);
    m_board->setThinking(true);
    setControlsEnabled(false);
    QTimer::singleShot(delayMs, this, [this, gen, spec]() {
        runAiThinking(gen, spec, m_aiTime ? m_aiTime->value() : 1500);
    });
}

void MainWindow::runAiThinking(int generation, QString spec, int timeMs)
{
    Board snapshot = m_game.board();
    std::vector<uint64_t> history = m_game.historyWithCurrent();
    const QString s = spec;
    /* 后台线程里挑一手; 这里拿的是棋盘**快照**, 不与主线程共享可变状态 */
    QFuture<Move> future = QtConcurrent::run([snapshot, history, s, timeMs]() -> Move {
        std::string err;
        std::unique_ptr<PlayerBase> agent = makeAgentFromSpec(s.toStdString(), &err);
        if (!agent) {
            return Move();
        }
        std::vector<Move> legal;
        snapshot.generateLegal(legal);
        if (legal.empty()) {
            return Move();
        }
        return agent->chooseMove(snapshot, legal, history);
    });
    auto *watcher = new QFutureWatcher<Move>(this);
    connect(watcher, &QFutureWatcher<Move>::finished, this,
            [this, watcher, generation]() {
                const Move m = watcher->result();
                watcher->deleteLater();
                if (generation != m_aiGeneration) {
                    return;   /* 期间悔棋/新局了, 丢弃过期结果 */
                }
                m_aiRunning = false;
                m_thinking->setActive(false);
                m_board->setThinking(false);
                setControlsEnabled(true);
                applyAiMove(m);
            });
    watcher->setFuture(future);
}

void MainWindow::cancelAi()
{
    ++m_aiGeneration;   /* 让还没回来的结果失效 */
    m_aiRunning = false;
    if (m_thinking) {
        m_thinking->setActive(false);
    }
    if (m_board) {
        m_board->setThinking(false);
    }
}

void MainWindow::applyAiMove(const Move &m)
{
    if (!m.valid()) {
        statusBar()->showMessage(QString::fromUtf8("AI 没给出走法 (无合法走法?)"), 4000);
        return;
    }
    if (!playHumanMove(m)) {
        statusBar()->showMessage(QString::fromUtf8("AI 返回了非法走法, 对局暂停"), 6000);
        return;
    }
    startAiIfNeeded();
}

bool MainWindow::playHumanMove(const Move &m)
{
    if (m_game.result() != Board::ONGOING) {
        return false;
    }
    if (!m_game.board().isLegal(m)) {
        return false;
    }
    Board before = m_game.board();
    Move copy = m;
    QString san = QString::fromStdString(moveToSan(before, m));
    if (!m_game.play(m)) {
        return false;
    }
    m_san.append(san);
    m_coord.append(QString::fromStdString(m.toUci()));
    m_moveHistory.push_back(m);
    m_board->setLastMove(m);
    m_board->setSelected(kNoSquare);
    m_redoPending = false;
    refreshAll();
    return true;
}

void MainWindow::onSquareClicked(int square)
{
    const Square sq = (Square)square;
    if (sq == kNoSquare || m_game.result() != Board::ONGOING) {
        return;
    }
    const Color side = m_game.board().sideToMove();
    const QString spec = agentSpecForSide(side);
    if (spec != QString::fromUtf8("human")) {
        return;   /* 轮到 AI: 不接受手动点击 */
    }

    Board &b = m_game.board();
    const int piece = b.pieceAt(sq);

    if (m_board->selectedSquare() == kNoSquare) {
        if (piece != NO_PIECE && colorOf(piece) == side) {
            m_board->setSelected(sq);
            std::vector<Move> legal;
            b.generateLegal(legal);
            std::vector<Move> from;
            for (const Move &mv : legal) {
                if (mv.from == sq) {
                    from.push_back(mv);
                }
            }
            m_board->setLegalTargets(from);
        }
        return;
    }

    /* 点自己的另一个子: 换选中 */
    if (piece != NO_PIECE && colorOf(piece) == side && sq != m_board->selectedSquare()) {
        m_board->setSelected(sq);
        std::vector<Move> legal;
        b.generateLegal(legal);
        std::vector<Move> from;
        for (const Move &mv : legal) {
            if (mv.from == sq) {
                from.push_back(mv);
            }
        }
        m_board->setLegalTargets(from);
        return;
    }

    /* 落子: 在"选中的起点 -> 这一格"里找合法走法 */
    std::vector<Move> legal;
    b.generateLegal(legal);
    std::vector<Move> candidates;
    for (const Move &mv : legal) {
        if (mv.from == m_board->selectedSquare() && mv.to == sq) {
            candidates.push_back(mv);
        }
    }
    if (candidates.empty()) {
        m_board->setSelected(kNoSquare);
        m_board->setLegalTargets({});
        refreshStatus();
        return;
    }
    Move chosen = candidates.front();
    if (candidates.size() > 1) {
        /* 升变: 四选一 */
        QStringList items{ QString::fromUtf8("后 (Q)"), QString::fromUtf8("车 (R)"),
                           QString::fromUtf8("象 (B)"), QString::fromUtf8("马 (N)") };
        bool ok = false;
        const QString pick = QInputDialog::getItem(
            this, QString::fromUtf8("升变"), QString::fromUtf8("这个兵升变成什么?"),
            items, 0, false, &ok);
        if (!ok) {
            m_board->setSelected(kNoSquare);
            m_board->setLegalTargets({});
            return;
        }
        const int wanted[4] = { QUEEN, ROOK, BISHOP, KNIGHT };
        for (const Move &mv : candidates) {
            if ((mv.flags & MF_PROMOTION) && mv.promote == wanted[items.indexOf(pick)]) {
                chosen = mv;
            }
        }
    }
    if (!playHumanMove(chosen)) {
        statusBar()->showMessage(QString::fromUtf8("走法非法"), 3000);
        return;
    }
    startAiIfNeeded();
}

void MainWindow::onNewGame()
{
    startNewGame();
}

bool MainWindow::undoOnce()
{
    cancelAi();
    if (!m_game.undo(1)) {
        return false;
    }
    /* 注意: m_san / m_coord **不删** —— 它们是"这一局一共走过的着法",
     * 悔棋只把局面往回退, 着法记录留着, 重做/跳转才能从它重放。 */
    if (!m_moveHistory.empty()) {
        m_moveHistory.pop_back();
    }
    m_board->setSelected(kNoSquare);
    m_board->setLegalTargets({});
    m_board->setLastMove(m_game.moves().empty() ? Move() : m_game.moves().back());
    refreshAll();
    return true;
}

void MainWindow::onUndo()
{
    if (!undoOnce()) {
        statusBar()->showMessage(QString::fromUtf8("没有可悔的棋"), 3000);
        return;
    }
    /* 人机对弈: 悔到"轮到我"为止 (若悔完一轮还是 AI 走, 再悔一手)。
     * 机机局只悔一手 —— 这是两种模式不同的语义, 写在这里免得被读成 bug。 */
    bool humanVsAi = false;
    for (Color c : { WHITE, BLACK }) {
        if (agentSpecForSide(c) == QString::fromUtf8("human")) {
            humanVsAi = true;
        }
    }
    if (humanVsAi) {
        int guard = 0;
        while (m_game.result() == Board::ONGOING && !m_game.moves().empty() &&
               agentSpecForSide(m_game.board().sideToMove()) != QString::fromUtf8("human") &&
               guard++ < 2) {
            if (!undoOnce()) {
                break;
            }
        }
    }
    m_redoPending = false;
    startAiIfNeeded();
}

void MainWindow::onRedo()
{
    /* 重做一手: 从"这一局一共走过的着法"里取出下一手重放。
     * 与"跳转到第 N 手"共用同一条重放路径 (按 UCI 重建局面), 不另存快照。 */
    const int cur = m_game.plyCount();
    if (cur >= (int)m_coord.size()) {
        m_redoPending = false;
        /* 没有可重放的着法: 若轮到 AI, 就让它重新想一手 */
        if (m_game.result() == Board::ONGOING &&
            agentSpecForSide(m_game.board().sideToMove()) != QString::fromUtf8("human")) {
            startAiIfNeeded();
        }
        return;
    }
    cancelAi();
    Board copy = m_game.board();
    const Move m = parseMove(m_coord[cur].toStdString(), copy);
    if (!m.valid() || !m_game.play(m)) {
        statusBar()->showMessage(QString::fromUtf8("重做失败 (着法已不合法)"), 4000);
        return;
    }
    m_moveHistory.push_back(m);
    m_board->setLastMove(m);
    m_redoPending = (m_game.plyCount() < (int)m_coord.size());
    refreshAll();
    startAiIfNeeded();
}
/* =========================================================================
 *  视图 / 跳转
 * ========================================================================= */

bool MainWindow::jumpToPly(int ply)
{
    /* 跳到第 ply 手之后的局面: **从开局重放** m_coord 的前 ply 手。
     * 这样前进/后退都成立, 而且与"棋谱库按 UCI 重放"是同一套逻辑。 */
    if (ply < 0) {
        ply = 0;
    }
    const int total = (int)m_coord.size();
    if (ply > total) {
        ply = total;
    }
    cancelAi();
    m_redoPending = (ply < total);
    m_game.reset();
    int applied = 0;
    for (int i = 0; i < ply; i++) {
        Board copy = m_game.board();
        const Move m = parseMove(m_coord[i].toStdString(), copy);
        if (!m.valid() || !m_game.play(m)) {
            break;
        }
        applied++;
    }
    /* m_san / m_coord 是"这一局一共走过的"着法 (导航与重做都靠它),
     * 不跟着跳转截断; 只把 moveHistory 视作"当前累计", 由 refresh 重新算。 */
    m_board->setSelected(kNoSquare);
    m_board->setLegalTargets({});
    m_board->setLastMove(applied > 0 ? m_game.moves().back() : Move());
    refreshAll();
    return applied == ply;
}

void MainWindow::onJumpRequested(int ply)
{
    jumpToPly(ply);
}

void MainWindow::onFirst() { jumpToPly(0); }
void MainWindow::onPrev() { jumpToPly(m_game.plyCount() - 1); }
void MainWindow::onNext()
{
    if (m_game.plyCount() < (int)m_san.size()) {
        jumpToPly(m_game.plyCount() + 1);
    }
}
void MainWindow::onLast() { jumpToPly((int)m_san.size()); }

void MainWindow::onFlipBoard(bool on)
{
    m_board->setFlipped(on);
}

void MainWindow::onCopyFen()
{
    QApplication::clipboard()->setText(QString::fromStdString(m_game.board().fen()));
    statusBar()->showMessage(QString::fromUtf8("FEN 已复制"), 2500);
}

void MainWindow::onHint()
{
    if (m_game.result() != Board::ONGOING) {
        return;
    }
    SearchOptions opt;
    opt.depth = 3;
    opt.maxTimeMs = 1200;
    const SearchResult r = findBestMove(m_game.board(), m_game.historyWithCurrent(), opt);
    if (!r.move.valid()) {
        return;
    }
    Board copy = m_game.board();
    const QString san = QString::fromStdString(moveToSan(copy, r.move));
    statusBar()->showMessage(QString::fromUtf8("提示: ") + san + QString::fromUtf8(" (") +
                             QString::fromStdString(r.move.toUci()) + QString::fromUtf8(")"),
                             6000);
    m_board->setSelected(r.move.from);
}

void MainWindow::onModeChanged()
{
    if (m_board) {
        m_board->setPlayerSide(WHITE);
    }
    refreshStatus();
    if (!m_aiRunning) {
        startAiIfNeeded();
    }
}

void MainWindow::onAbout()
{
    QMessageBox::about(
        this, QString::fromUtf8("关于 intlchess"),
        QString::fromUtf8(
            "国际象棋 · 神经网络/搜索 Agent 演示\n\n"
            "规则内核与命令行版共用同一份代码 (intlchess_core)。\n"
            "AI 由 Alpha-Beta 搜索 (可选 RL 模型 via rl: 前缀) 提供。\n"
            "走法记录用 SAN 记谱, 棋谱存为 intlchess_games.tsv (纯文本)。"));
}

/* =========================================================================
 *  刷新
 * ========================================================================= */

void MainWindow::syncBoardToWidget()
{
    m_board->setBoard(m_game.board());
}

void MainWindow::refreshAll()
{
    syncBoardToWidget();
    refreshMoveList();
    refreshStatus();
    refreshEvalBar();
    updateMaterialLabel();
    m_fenLabel->setText(QString::fromUtf8("FEN: ") +
                        QString::fromStdString(m_game.board().fen()));
}

void MainWindow::refreshMoveList()
{
    if (!m_moveList) {
        return;
    }
    m_moveList->setMoves(m_san, m_game.plyCount());
}

void MainWindow::refreshStatus()
{
    if (!m_statusLabel) {
        return;
    }
    Board::DrawReason why = Board::NOT_DRAW;
    const Board::Result r = m_game.result(&why);
    const Board &b = m_game.board();
    const QString sideName = b.sideToMove() == WHITE ? QString::fromUtf8("白方")
                                                     : QString::fromUtf8("黑方");
    QString text;
    if (r == Board::ONGOING) {
        text = QString::fromUtf8("轮到 ") + sideName;
        if (b.inCheck(b.sideToMove())) {
            text += QString::fromUtf8("  【被将军】");
        }
        const QString spec = agentSpecForSide(b.sideToMove());
        if (spec != QString::fromUtf8("human")) {
            text += QString::fromUtf8("  ·  AI") + (m_aiRunning ? QString::fromUtf8(" 思考中…")
                                                               : QString());
        }
    } else {
        text = resultToString(r, why);
        if (r == Board::DRAW) {
            text += QString::fromUtf8(" · ") + QString::fromStdString(drawReasonText(why));
        }
    }
    m_statusLabel->setText(text);
    m_plyLabel->setText(QString::fromUtf8("第 %1 回合 / %2 手")
                            .arg(b.fullmoveNumber())
                            .arg(m_game.plyCount()));
    if (m_newBtn) {
        m_newBtn->setEnabled(true);
    }
    if (m_undoBtn) {
        m_undoBtn->setEnabled(m_game.plyCount() > 0);
    }
    if (m_redoBtn) {
        m_redoBtn->setEnabled(m_redoPending);
    }
}

void MainWindow::refreshEvalBar()
{
    if (!m_evalLabel) {
        return;
    }
    const int ev = m_game.board().evaluateForSideToMove();
    QString sign = ev > 0 ? QString("+") : QString();
    m_evalLabel->setText(QString::fromUtf8("评估 %1%2")
                             .arg(sign)
                             .arg(QString::number(ev / 100.0, 'f', 2)));
}

void MainWindow::updateMaterialLabel()
{
    if (!m_materialLabel) {
        return;
    }
    const int bal = materialBalance(m_game.board());
    QString s;
    if (bal == 0) {
        s = QString::fromUtf8("子力 均势");
    } else if (bal > 0) {
        s = QString::fromUtf8("子力 白 +%1").arg(bal);
    } else {
        s = QString::fromUtf8("子力 黑 +%1").arg(-bal);
    }
    m_materialLabel->setText(s);
}

QString MainWindow::moveListSan() const
{
    return m_san.join(' ');
}

QString MainWindow::statusText() const
{
    return m_statusLabel ? m_statusLabel->text() : QString();
}

void MainWindow::setControlsEnabled(bool on)
{
    if (m_whiteAgent) {
        m_whiteAgent->setEnabled(on);
    }
    if (m_blackAgent) {
        m_blackAgent->setEnabled(on);
    }
    if (m_aiTime) {
        m_aiTime->setEnabled(on);
    }
}

/* =========================================================================
 *  棋谱库 (纯文本)
 * ========================================================================= */

void MainWindow::loadGamesFromDisk()
{
    if (!m_gameTable) {
        return;
    }
    m_gameTable->setRowCount(0);
    QFile f(m_dbPath);
    if (!f.open(QIODevice::ReadOnly | QIODevice::Text)) {
        return;
    }
    QTextStream in(&f);
    in.setEncoding(QStringConverter::Utf8);
    while (!in.atEnd()) {
        const QString line = in.readLine();
        if (line.isEmpty() || line.startsWith('#')) {
            continue;
        }
        const QStringList cols = line.split('\t');
        if (cols.size() < 4) {
            continue;
        }
        const int row = m_gameTable->rowCount();
        m_gameTable->insertRow(row);
        m_gameTable->setItem(row, 0, new QTableWidgetItem(cols[0]));
        m_gameTable->setItem(row, 1, new QTableWidgetItem(cols[1]));
        m_gameTable->setItem(row, 2, new QTableWidgetItem(cols[2]));
        m_gameTable->setItem(row, 3, new QTableWidgetItem(cols.size() > 3 ? cols[3] : ""));
        m_gameTable->item(row, 3)->setToolTip(cols.size() > 4 ? cols[4] : "");
    }
}

void MainWindow::saveGamesToDisk()
{
    QFile f(m_dbPath);
    if (!f.open(QIODevice::WriteOnly | QIODevice::Text | QIODevice::Truncate)) {
        statusBar()->showMessage(QString::fromUtf8("棋谱库写入失败: ") + m_dbPath, 6000);
        return;
    }
    QTextStream out(&f);
    out.setEncoding(QStringConverter::Utf8);
    for (int r = 0; r < m_gameTable->rowCount(); r++) {
        out << m_gameTable->item(r, 0)->text() << '\t' << m_gameTable->item(r, 1)->text()
            << '\t' << m_gameTable->item(r, 2)->text() << '\t'
            << m_gameTable->item(r, 3)->text() << '\t' << m_gameTable->item(r, 3)->toolTip()
            << '\n';
    }
}

void MainWindow::onSaveGame()
{
    if (m_san.isEmpty()) {
        statusBar()->showMessage(QString::fromUtf8("还没有走法, 不保存"), 3000);
        return;
    }
    Board::DrawReason why = Board::NOT_DRAW;
    const Board::Result r = m_game.result(&why);
    const int row = m_gameTable->rowCount();
    m_gameTable->insertRow(row);
    m_gameTable->setItem(row, 0,
                         new QTableWidgetItem(QDateTime::currentDateTime().toString(
                             "yyyy-MM-dd hh:mm:ss")));
    m_gameTable->setItem(row, 1, new QTableWidgetItem(resultToString(r, why)));
    m_gameTable->setItem(row, 2, new QTableWidgetItem(QString::number(m_san.size())));
    m_gameTable->setItem(row, 3, new QTableWidgetItem(m_coord.join(' ')));
    m_gameTable->item(row, 3)->setToolTip(QString::fromStdString(m_game.board().fen()));
    saveGamesToDisk();
    statusBar()->showMessage(QString::fromUtf8("已保存到棋谱库"), 3000);
}

void MainWindow::onLoadGame()
{
    const int row = m_gameTable->currentRow();
    if (row < 0) {
        statusBar()->showMessage(QString::fromUtf8("先选一行棋谱"), 3000);
        return;
    }
    const QString moves = m_gameTable->item(row, 3)->text();
    const QStringList uci = moves.split(' ', Qt::SkipEmptyParts);
    startNewGame();
    for (const QString &u : uci) {
        Board copy = m_game.board();
        const Move m = parseMove(u.toStdString(), copy);
        if (!m.valid()) {
            break;
        }
        playHumanMove(m);
    }
    statusBar()->showMessage(QString::fromUtf8("已载入棋谱"), 3000);
}

void MainWindow::onDeleteGame()
{
    const int row = m_gameTable->currentRow();
    if (row < 0) {
        return;
    }
    if (m_gameTable->item(row, 3) &&
        m_gameTable->item(row, 3)->text().trimmed() == m_coord.join(' ')) {
        statusBar()->showMessage(QString::fromUtf8("正在对局的那一局没有删除"), 3000);
        return;
    }
    m_gameTable->removeRow(row);
    saveGamesToDisk();
}

} // namespace gui
} // namespace intl
