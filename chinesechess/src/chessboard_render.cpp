/*
 * chessboard_render.cpp —— 棋盘的**渲染与输入** (2026-11 结构优化 · 阶段 1)
 *
 * 从 `chessboard.cpp`(曾经的 10639 行单文件) 里整段搬出来的: 几何计算 / paintEvent /
 * 思考遮罩 / 棋子绘制 / 鼠标按下。搬的时候**逐字拷贝**, 唯一变化是这里的 include 与
 * 这段说明 —— 于是"只搬家、不改语义"可以用 diff 自证。
 *
 * 本 TU 负责:  initThinkVisuals / getStoneCenter / getStonePos / getRect / selectStone /
 *              moveStone / paintEvent / thinkingOverlayRect / drawThinkingOverlay /
 *              drawStone / mousePressEvent
 * 本 TU **不**负责:
 *              · 决策链      (chessboard.cpp 的 bgThink_* / bgDecide_*)
 *              · 训练与对弈  (bgTrainRound_* / bgMatchGameSeries / backgroundTrainLoop)
 *              · 构造与析构  (ChessBoard::ChessBoard / ~ChessBoard 仍在 chessboard.cpp)
 *              · 诊断面板    (待搬, 见 chinesechess/docs/code_structure_optimization_plan_2026_11.md)
 * 依赖:        chessboard.h (类声明) + chessboard_internal.hpp (kPi)
 */

#include "chessboard.h"
#include "chessboard_internal.hpp"

#include <QDebug>
#include <QFontMetrics>


/*
 * initThinkVisuals - 建立"思考中"状态条的动画与信号连线
 *
 * 所有跨线程信号都用 AutoConnection: emit 发生在工作线程/AI 线程, 而本对象
 * (以及主窗口) 住在 GUI 线程, Qt 在 emit 时判定接收者线程不同 -> 自动排队,
 * 于是下面这些槽都在 GUI 线程执行, 可以安全地读写控件状态。
 */
void ChessBoard::initThinkVisuals()
{
    m_animTimer = new QTimer(this);
    m_animTimer->setInterval(40);            /* 25 fps, 只重绘顶部一小条 */
    connect(m_animTimer, &QTimer::timeout, this, [this]() {
        ++m_animPhase;
        if (m_animPhase > 100000) {
            m_animPhase = 0;
        }
        update(thinkingOverlayRect());
    });

    m_busyClickTimer = new QTimer(this);
    m_busyClickTimer->setSingleShot(true);
    m_busyClickTimer->setInterval(2500);
    connect(m_busyClickTimer, &QTimer::timeout, this, [this]() {
        if (!m_busyClickSeen) {
            return;
        }
        m_busyClickSeen = false;
        update(thinkingOverlayRect());
    });

    connect(this, &ChessBoard::aiThinkingStarted, this,
            [this](const QString &, int) {
                m_thinkClock.start();
                m_thinkStage.clear();
                m_busyClickSeen = false;
                if (m_animTimer != nullptr && !m_animTimer->isActive()) {
                    m_animPhase = 0;
                    m_animTimer->start();
                }
                update(thinkingOverlayRect());
            });
    connect(this, &ChessBoard::aiThinkingStage, this, [this](const QString &stage) {
        m_thinkStage = stage;
        update(thinkingOverlayRect());
    });
    connect(this, &ChessBoard::aiThinkingStopped, this, [this]() {
        if (m_animTimer != nullptr) {
            m_animTimer->stop();
        }
        m_busyClickTimer->stop();
        m_busyClickSeen = false;
        m_thinkStage.clear();
        update(thinkingOverlayRect());
    });
}

/* 获取石头中心的点坐标 */
QPoint ChessBoard::getStoneCenter(int x, int y)
{
    return QPoint(offsetX + y * gridSize, offsetY + x * gridSize);
}

/* 获取石头位置 (棋盘坐标) */
Pos ChessBoard::getStonePos(const QPoint &point)
{
    /*
       用 floor 语义做舍入。原来写的是 (p - offset + grid/2) / grid, C++ 的整数
       除法向零截断, 于是 point.y() ∈ [0,19] 时 (py-20)/60 得到 0 而不是 -1 ——
       棋盘上/左各 20px 的空白被误判成第 0 行/第 0 列; 相与地, x<0 / y<0 这两个
       守卫永远不会成立。
    */
    const int x = static_cast<int>(std::floor((point.y() - offsetY + gridSize / 2.0) / gridSize));
    const int y = static_cast<int>(std::floor((point.x() - offsetX + gridSize / 2.0) / gridSize));
    if (x < 0 || x > 9 || y < 0 || y > 8) {
        return Pos(-1, -1);
    }
    return Pos(x, y);
}

QRect ChessBoard::getRect(QPoint &center)
{
    QPoint topLeft(center.x() - stoneRadius, center.y() - stoneRadius);
    QSize size(stoneRadius * 2, stoneRadius * 2);
    QRect rect(topLeft, size);
    return rect;
}

Stone *ChessBoard::selectStone(const QPoint &point)
{
    Pos pos = getStonePos(point);
    if (pos.x < 0 || pos.y < 0) {
        return nullptr;
    }
    return chess.m_map[pos];
}

bool ChessBoard::moveStone(const QPoint &point)
{
    Pos pos = getStonePos(point);
    if (pos.x < 0 || pos.y < 0) {
        return false;
    }
    Stone *stone = chess.m_map[pos];

    /* 点击己方棋子: 选中它 (不落子) */
    if (stone != nullptr && stone->color == color) {
        selectID = stone->id;
        return false;
    }
    if (selectID == -1) {
        return false;
    }

    Stone *selected = chess.m_map.get(selectID);
    if (selected == nullptr || selected->alive == false) {
        selectID = -1;
        return false;
    }

    /*
       构造候选走法, 由 Chess::isLegalMove 统一校验: 走法形状 + 走后自己是否被将
       (含"不应将"与两将照面)。原来这里只看 selected->tryMoveTo(pos), 于是玩家
       可以自杀、可以在被将时走别的子、也可以主动走出照面。

       ---- 自由走子 (调试开关, 2026-09 用户要求) ----
       用户要"能故意输给 AI"(送将/不应将), 而上面那条校验恰好挡住了它 ——
       打开 m_freeMove 时**只跳过"走后是否被将"这一半**, 走法形状仍然要合法
       (马走日、象走田…), 于是可以自杀/不应将。默认关闭。
       (为什么不整个跳过: 那样连形状都不判, 会走出"炮直飞"这种局面,
        棋盘状态可能自相矛盾 —— 调试开关不该制造比问题更难查的状态。)
    */
    Step step;
    step.id = selectID;
    step.pos = selected->pos;
    step.nextId = (stone != nullptr) ? stone->id : Stone::ID_NONE;
    step.nextPos = pos;
    step.reward = 0;
    step.valid = true;

    /*
       形状校验: 直接用棋子自己的走法规则 (tryMoveTo 是"形状 + 目标占用"那一层,
       与 isLegalMoveInternal 里的形状判定同源)。自由走子时不再要求"走后不被将"。
    */
    /*
       形状/规则校验。
       ---- 自由走子 (调试开关, 2026-09 用户口径) ----
       用户要求"被将军时我希望能移动所有棋子"。在它之前, 这个开关只跳过了
       "走后是否被将"这一半, 形状仍按棋子走 (马走日、兵只能前进或过河横走) ——
       于是在被将军时挪别的子仍然被拒, 用户看到的仍然是"走不动"。
       现在口径是: 打开后**任意棋子可以走到任意一格**, 所以这里整个跳过校验。
       落地由 `Chess::freeMove` 传给 Stone::moveTo (跳过 tryMoveTo), 保证吃子结算、
       m_map、alive 仍走同一条路 (见 stone.h 的 moveTo 说明)。
    */
    if (m_freeMove) {
        chess.freeMove = true;
        dbgLog(QStringLiteral("自由走子: 跳过形状校验, 从 (%1,%2) 到 (%3,%4), 类型=%5")
                   .arg(step.pos.x).arg(step.pos.y)
                   .arg(step.nextPos.x).arg(step.nextPos.y)
                   .arg((int)selected->type));
    } else {
        chess.freeMove = false;
        const bool shapeOk = chess.isLegalMove(color, &step);
        dbgLog(QStringLiteral("规则校验: isLegalMove %1 (从 (%2,%3) 到 (%4,%5), 类型=%6)")
                   .arg(shapeOk ? QStringLiteral("通过") : QStringLiteral("不通过"))
                   .arg(step.pos.x).arg(step.pos.y)
                   .arg(step.nextPos.x).arg(step.nextPos.y)
                   .arg((int)selected->type));
        if (shapeOk == false) {
            /*
               [诊断] 被拒时把"这个子**实际**能走到哪"列出来 —— 用户报"红兵过河后不能
               左右走"的时候, 这一行直接给出答案: 横走的目标在不在列表里。
               (列表用与规则同源的 getPossibleSteps + tryMoveTo, 不是另写一套判定。)
            */
            std::vector<Step *> cand;
            selected->getPossibleSteps(cand);
            QStringList targets;
            for (Step *c : cand) {
                if (c != nullptr && selected->tryMoveTo(c->nextPos)) {
                    targets << QStringLiteral("(%1,%2)").arg(c->nextPos.x).arg(c->nextPos.y);
                }
            }
            Steps::instance().put(cand);
            dbgLog(QStringLiteral("  该子的形状可达目标: %1")
                       .arg(targets.isEmpty() ? QStringLiteral("(空)") : targets.join(' ')));
            return false;
        }
    }

    double totalReward = 0;
    chess.moveForward(&step, totalReward);
    selectID = -1;
    color = (color == Stone::COLOR_RED) ? Stone::COLOR_BLACK : Stone::COLOR_RED;
    chess.sideToMove = color;
    return true;
}

void ChessBoard::paintEvent(QPaintEvent *)
{
    QPainter painter(this);
    painter.setRenderHint(QPainter::Antialiasing, true);

    /* 绘制棋盘背景 */
    painter.setBrush(QColor(222, 184, 135));
    painter.drawRect(rect());

    /* 绘制网格线 */
    QPen pen(Qt::black, 2);
    painter.setPen(pen);
    for (int i = 0; i < 10; i++) {
        painter.drawLine(offsetX, offsetY + i * gridSize, offsetX + 8 * gridSize, offsetY + i * gridSize);
    }
    for (int i = 0; i < 9; i++) {
        painter.drawLine(offsetX + i * gridSize, offsetY, offsetX + i * gridSize, offsetY + 4 * gridSize);
        painter.drawLine(offsetX + i * gridSize, offsetY + 5 * gridSize, offsetX + i * gridSize, offsetY + 9 * gridSize);
    }

    /*
       棋子与选中高亮都在锁内画: AI 工作线程 (process) 和 Agent 对弈线程都在改
       chess, 而绘制发生在 GUI 线程。锁的临界区很短 (只读一遍棋子), 不与搜索重叠
       —— 两个写者都只在"落子"那一瞬间持锁, 思考期间不持锁。
    */
    {
        QMutexLocker locker(&mutex);

        /* 绘制棋子 */
        for (int i = 0; i < 32; i++) {
            Stone *stone = chess.m_children[i];
            if (stone == nullptr || stone->alive == false) {
                continue;
            }
            drawStone(painter, stone);
        }

        /* 绘制选中高亮 (灰色边框) */
        if (selectID != -1) {
            Stone *selected = chess.m_map.get(selectID);
            if (selected != nullptr) {
                QPoint center = getStoneCenter(selected->pos.x, selected->pos.y);
                QRect highlightRect = getRect(center).adjusted(-3, -3, 3, 3);

                /* 1. 外发光光晕 (半透明灰色圆环) */
                QRadialGradient glow(center, stoneRadius + 8);
                glow.setColorAt(0.0, QColor(160, 160, 160, 120));
                glow.setColorAt(0.7, QColor(160, 160, 160, 60));
                glow.setColorAt(1.0, QColor(160, 160, 160, 0));
                painter.setBrush(glow);
                painter.setPen(Qt::NoPen);
                painter.drawEllipse(center, stoneRadius + 8, stoneRadius + 8);

                /* 2. 高亮边框 (灰色粗线) */
                painter.setBrush(Qt::NoBrush);
                painter.setPen(QPen(QColor(128, 128, 128), 4));
                painter.drawEllipse(highlightRect);

                /* 3. 内发光 (半透明灰色填充) */
                painter.setBrush(QColor(160, 160, 160, 30));
                painter.setPen(QPen(QColor(128, 128, 128), 2));
                painter.drawEllipse(getRect(center));
            }
        }
    }

    /* "AI 正在思考"的状态条画在最上层 */
    drawThinkingOverlay(painter);
}

/*
 * thinkingOverlayRect - 状态条的位置
 *
 * 画在棋盘**上方的空白带**里: 最上面一排棋子的圆心在 offsetY=50, 半径 24, 所以
 * y < 26 这条横带是完全空着的。放在这里既不遮挡任何棋子, 又正好在玩家盯着的
 * 棋盘内部, 不需要去右边的控制栏找。
 */
QRect ChessBoard::thinkingOverlayRect() const
{
    constexpr int kBoxH = 22;
    int boxW = width() - 16;
    if (boxW > 470) {
        boxW = 470;
    }
    if (boxW < 160) {
        boxW = qMax(100, width() - 4);
    }
    return QRect((width() - boxW) / 2, 2, boxW, kBoxH);
}

void ChessBoard::drawThinkingOverlay(QPainter &painter)
{
    const bool selfPlay = m_selfPlaying.load();
    if (state != STATE_THINKING && !selfPlay) {
        return;
    }

    const QRect box = thinkingOverlayRect();
    /* 40ms 一帧 * 40 帧 = 1.6 秒转一圈 */
    const qreal phase = (m_animPhase % 40) / 40.0;
    const qreal wave = 0.5 + 0.5 * std::sin(phase * 2.0 * kPi);

    painter.save();
    painter.setRenderHint(QPainter::Antialiasing, true);

    /* 深色药丸底 (棋盘是米黄, 深底浅字最醒目) */
    painter.setPen(Qt::NoPen);
    painter.setBrush(QColor(28, 38, 54, 230));
    painter.drawRoundedRect(box, box.height() / 2.0, box.height() / 2.0);

    /* 左端: 一圈旋转的粒子 (呼吸 + 公转 + 彗尾), 与 ThinkingIndicator 同款视觉 */
    const QPointF c(box.left() + 13.0, box.center().y() + 0.5);
    const qreal ringR = 6.4 + 0.9 * wave;
    constexpr int kDots = 8;
    for (int i = 0; i < kDots; ++i) {
        const qreal k = 1.0 - i / static_cast<qreal>(kDots);   /* 彗头 = 1 */
        const qreal ang = phase * 2.0 * kPi - i * (2.0 * kPi / kDots);
        QColor dot(96, 180, 255);
        dot.setAlphaF(0.18 + 0.82 * k * k);
        painter.setBrush(dot);
        const qreal r = 1.0 + 1.5 * k;
        painter.drawEllipse(QPointF(c.x() + ringR * std::cos(ang),
                                    c.y() + ringR * std::sin(ang)), r, r);
    }

    /* 文字: [agent] 正在思考 3.24s · ① 探索环境 + 预训练 (≤64 步) */
    const long long ms = m_thinkClock.isValid() ? m_thinkClock.elapsed() : 0;
    QString text = selfPlay ? QStringLiteral("AI 对弈中") : QStringLiteral("AI 正在思考");
    text += QStringLiteral("  ") + shortElapsed(ms);
    if (!m_thinkStage.isEmpty()) {
        text += QStringLiteral("   ·   ") + m_thinkStage;
    }

    QFont f = painter.font();
    f.setPointSize(8);
    f.setBold(true);
    painter.setFont(f);

    const int textLeft = box.left() + 25;
    const int textRight = box.right() - 8;
    const QFontMetrics fm(f);
    if (m_busyClickSeen) {
        const QString hint = QStringLiteral("请稍候, 现在还不能走子");
        const int hintW = fm.horizontalAdvance(hint) + 10;
        painter.setPen(QColor(255, 196, 92));
        painter.drawText(QRect(textRight - hintW, box.top(), hintW, box.height()),
                         Qt::AlignVCenter | Qt::AlignRight, hint);
        painter.setPen(QColor(236, 242, 250));
        painter.drawText(QRect(textLeft, box.top(), textRight - textLeft - hintW, box.height()),
                         Qt::AlignVCenter | Qt::AlignLeft,
                         fm.elidedText(text, Qt::ElideRight, textRight - textLeft - hintW));
    } else {
        painter.setPen(QColor(236, 242, 250));
        painter.drawText(QRect(textLeft, box.top(), textRight - textLeft, box.height()),
                         Qt::AlignVCenter | Qt::AlignLeft,
                         fm.elidedText(text, Qt::ElideRight, textRight - textLeft));
    }

    painter.restore();
}

void ChessBoard::drawStone(QPainter &painter, const Stone *stone)
{
    QPoint center = getStoneCenter(stone->pos.x, stone->pos.y);
    QRect rect = getRect(center);

    /* 绘制棋子背景 */
    painter.setBrush(QColor(255, 206, 158));
    painter.setPen(QPen(Qt::black, 2));
    painter.drawEllipse(rect);

    /* 绘制棋子文字 */
    painter.setFont(QFont("SimSun", 18, QFont::Bold));
    if (stone->color == Stone::COLOR_RED) {
        painter.setPen(Qt::red);
    } else {
        painter.setPen(Qt::black);
    }
    painter.drawText(rect, Qt::AlignCenter, QString::fromStdString(stone->name));
}
void ChessBoard::mousePressEvent(QMouseEvent *event)
{
    if (event->button() != Qt::LeftButton) return;

    /*
       AI 思考期间点棋盘: 拒绝落子是对的 (轮到 AI 走), 但必须给出反馈。
       原来的实现只是静默 return, 玩家看到的是"棋子没动, 我也点不动", 分不清
       是"还在算"还是"已经卡死" —— 加入"走子前先探索+预训练"之后单步思考涨到
       秒级, 这个问题就很突出了。这里在状态条上闪一句"请稍候"。
    */
    if (state == STATE_THINKING || m_selfPlaying.load()) {
        /*
           [诊断 2026-09] 用户报"红兵过河后不能左右走": 规则本身允许 (见 Bing::tryMoveTo),
           所以要先排除"点击根本没被处理"这一类 —— 状态不对时点击是被**静默丢弃**的,
           玩家看到的"走不动"和"规则不许走"完全一样。这里把真相打出来。
        */
        dbgLog(QStringLiteral("点击被丢弃: state=%1 (0=IDLE/1=THINKING/2=TERMINATE), "
                              "m_selfPlaying=%2, 红方=(%3,%4)")
                   .arg((int)state.load())
                   .arg((int)m_selfPlaying.load())
                   .arg(getStonePos(event->pos()).x)
                   .arg(getStonePos(event->pos()).y));
        if (state == STATE_THINKING && !m_busyClickSeen) {
            m_busyClickSeen = true;
            m_busyClickTimer->start();
            update(thinkingOverlayRect());
        }
        return;
    }
    if (state != STATE_IDEL) {
        dbgLog(QStringLiteral("点击被丢弃: state=%1 (既不是 IDLE 也不是 THINKING)")
                   .arg((int)state.load()));
        return;
    }
    /* [2026-10 移除] 这里原有 `if (isReplayMode()) { 点击被丢弃: 回放模式 }` ——
       回放功能整体删除后这个守卫不可能成立 (见 mainwindow.h 的说明) */

    if (selectID == -1) {
        /* 选择己方棋子 */
        Stone *stone = selectStone(event->pos());
        if (stone == nullptr) return;
        if (stone->color != color) return; /* 不能选对方棋子 */
        selectID = stone->id;
        dbgLog(QStringLiteral("选中棋子 id=%1 类型=%2 位置=(%3,%4)")
                   .arg(selectID).arg((int)stone->type)
                   .arg(stone->pos.x).arg(stone->pos.y));
        update();
        return;
    }

    /* 已有选中棋子 -> 尝试移动 */
    bool moved = moveStone(event->pos());
    if (!moved) {
        /*
           [诊断] 走不动时把"为什么不许"打出来: 形状/被将/目标占用/自由走子开关。
           这条日志就是为了回答"到底是规则不许、还是开关没生效、还是没选中"。
        */
        const Pos from = getStonePos(event->pos());
        dbgLog(QStringLiteral("走子被拒: selectID=%1 目标=(%2,%3) 自由走子=%4")
                   .arg(selectID).arg(from.x).arg(from.y)
                   .arg((int)m_freeMove));
        /* 移动失败 (含非法走法): 可能是点到了己方另一棋子, 重新选 */
        Stone *stone = selectStone(event->pos());
        if (stone != nullptr && stone->color == color) {
            selectID = stone->id;
        } else {
            selectID = -1;
        }
        update();
        return;
    }

    /* 玩家走棋成功 → 判定是否将杀 / 困毙 / 和棋 */
    int result = chess.getResult(chess.sideToMove);
    /*
       ---- 对弈期间: 权重不落盘 (2026-10 用户口径) ----
       "人机这一局"从**玩家落第一子**起算 (不按"按了开局"算: 启动后直接走子也是
       一局棋, 而那时没人按过开局 —— 按"按过开局"算会漏掉这一整类用法)。
       解除点是终局 (notifyHumanGameEnd, 三条终局路径都经过它) 或重开一局 (reset)。
       幂等: 每走一手调一次也没关系 (状态没变时 updatePlayWeightDivert 直接返回)。
    */
    setHumanGameInProgress(true);
    if (result != Chess::RESULT_ONGOING) {
        state = STATE_TERMINATE;
        /*
           [P1 人机终局通道] 先把结果交给学习器 (AI 执黑, 这一手是**人**把它将死的 ——
           而它自己的 learnFromSearchStep 只在"它自己那一手结束对局"时才写终局, 于是
           这一局的 −1 原来谁都收不到)。必须在 state/update 之前调用: agent 要按**当前**
           棋盘 (终局局面) 算终局奖励, 而 reset() 会把它推回开局。
        */
        notifyHumanGameEnd(result);
        update();
        emit sendResult(result);
        return;
    }

    /* 切换为AI思考 */
    selectID = -1;
    state = STATE_THINKING;
    update();
    /*
       wakeAll() 必须在持有同一个 mutex 时调用。原来这里是无锁调用, 存在经典的
       丢唤醒窗口: worker 已判定 state != STATE_THINKING (此时还是 IDLE) 但还没
       进入 wait(), GUI 此刻把 state 改成 THINKING 并 wakeAll() —— 由于 GUI 不
       持锁, 这一步可以被插进 worker 的判断与等待之间, worker 随后长睡, 棋盘
       再也不会有 AI 落子。
    */
    {
        QMutexLocker locker(&mutex);
        condit.wakeAll();
    }
}

