/*
 * gui_board.cpp - 国际象棋棋盘控件实现
 *
 * 绘制策略 (对标中国象棋程序的 chessboard_render.cpp):
 *   * 棋盘底: 深棕外框 + 两色格 + 淡色描边; 坐标在框内。
 *   * 棋子: 用 Unicode 实心字形 (U+265A..U+265F), 白子画深色轮廓、黑子画浅色轮廓,
 *     带一层同色淡影, 让"白子在任何格子上都看得清"这件事不依赖字体粗细。
 *   * 高亮: 选中 (青绿)、上一步 (琥珀)、将军 (红)、合法落点 (圆点/圆环)。
 *   * 拖拽: 棋子跟着鼠标走, 原格画半透明残影; 松手落在合法格就落子。
 */
#include "gui_board.h"

#include <algorithm>
#include <cmath>

#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QResizeEvent>

#include "nn_board.h"

namespace intl {
namespace gui {

namespace {
constexpr int kMarginRatio = 100;   /* 棋盘四周留白 = 格宽的 1/8 左右 */

QString glyphFor(int piece)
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
} // namespace

BoardWidget::BoardWidget(QWidget *parent) : QWidget(parent)
{
    setMinimumSize(420, 420);
    setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
    setMouseTracking(true);
    setFocusPolicy(Qt::ClickFocus);
}

QColor BoardWidget::lightColor() { return QColor(0xF0, 0xD9, 0xB5); }
QColor BoardWidget::darkColor() { return QColor(0xB5, 0x88, 0x63); }

void BoardWidget::setBoard(const Board &b)
{
    m_board = b;
    update();
}

void BoardWidget::setSelected(Square sq)
{
    m_selected = sq;
    update();
}

void BoardWidget::setLegalTargets(const std::vector<Move> &moves)
{
    m_targets = moves;
    update();
}

void BoardWidget::setLastMove(const Move &m)
{
    m_last = m;
    update();
}

void BoardWidget::setHoverSquare(Square sq)
{
    if (sq == m_hover) {
        return;
    }
    m_hover = sq;
    update();
}

void BoardWidget::computeGeometry()
{
    /* 棋盘边距 = 格宽 / 4, 整体在控件里居中 (坐标字母/数字画在边距里) */
    const int side = qMin(width(), height());
    m_cell = std::max(1, (side * 5 / 6) / 8);
    m_margin = std::max(10, m_cell / 4);
    const int boardPx = m_cell * 8;
    m_origin = QPoint((width() - boardPx) / 2, (height() - boardPx) / 2);
}

QRect BoardWidget::squareRect(Square sq) const
{
    const int file = fileOf(sq);
    const int rank = rankOf(sq);
    const int x = m_flipped ? 7 - file : file;
    const int y = m_flipped ? rank : 7 - rank;
    return QRect(m_origin.x() + x * m_cell, m_origin.y() + y * m_cell, m_cell, m_cell);
}

QPoint BoardWidget::centerOfSquare(Square sq) const
{
    return squareRect(sq).center();
}

Square BoardWidget::squareAt(const QPoint &pt) const
{
    if (m_cell <= 0) {
        return kNoSquare;
    }
    const int x = (pt.x() - m_origin.x()) / m_cell;
    const int y = (pt.y() - m_origin.y()) / m_cell;
    if (x < 0 || x > 7 || y < 0 || y > 7) {
        return kNoSquare;
    }
    const int file = m_flipped ? 7 - x : x;
    const int rank = m_flipped ? y : 7 - y;
    return makeSquare(file, rank);
}

void BoardWidget::resizeEvent(QResizeEvent *e)
{
    QWidget::resizeEvent(e);
    computeGeometry();
}

/* =========================================================================
 *  绘制
 * ========================================================================= */

void BoardWidget::paintEvent(QPaintEvent *)
{
    computeGeometry();
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing, true);
    p.setRenderHint(QPainter::TextAntialiasing, true);
    drawBoard(p);
    drawHints(p);
    drawPieces(p);
    drawThinking(p);
}

void BoardWidget::drawBoard(QPainter &p)
{
    /* 外框: 深棕木纹 (细渐变) */
    const QRect outer = geometry().adjusted(4, 4, -4, -4);
    QLinearGradient frameGrad(outer.topLeft(), outer.bottomLeft());
    frameGrad.setColorAt(0.0, QColor(0x6D, 0x4C, 0x2F));
    frameGrad.setColorAt(1.0, QColor(0x4E, 0x34, 0x1E));
    p.setPen(Qt::NoPen);
    p.setBrush(frameGrad);
    p.drawRoundedRect(outer, 10, 10);

    /* 格子 */
    p.setRenderHint(QPainter::Antialiasing, false);
    for (int rank = 0; rank < 8; rank++) {
        for (int file = 0; file < 8; file++) {
            const Square sq = makeSquare(file, rank);
            const QRect r = squareRect(sq);
            p.fillRect(r, ((file + rank) & 1) ? lightColor() : darkColor());
        }
    }
    /* 棋盘内描边 */
    p.setPen(QPen(QColor(40, 26, 12, 120), 2));
    const QRect boardRect(m_origin.x(), m_origin.y(), 8 * m_cell, 8 * m_cell);
    p.setBrush(Qt::NoBrush);
    p.drawRect(boardRect);

    /* 坐标 */
    QFont labelFont = font();
    labelFont.setPointSizeF(std::max(7.0, m_cell * 0.18));
    p.setFont(labelFont);
    p.setPen(QColor(0xF2, 0xE5, 0xCC));
    const char files[] = "abcdefgh";
    for (int i = 0; i < 8; i++) {
        const int file = m_flipped ? 7 - i : i;
        QRect r(m_origin.x() + i * m_cell, m_origin.y() + 8 * m_cell + 2, m_cell, m_margin - 2);
        p.drawText(r, Qt::AlignCenter, QString(QChar(files[file])));
        const int rank = m_flipped ? i : 8 - i;
        QRect r2(m_origin.x() - m_margin, m_origin.y() + i * m_cell, m_margin - 2, m_cell);
        p.drawText(r2, Qt::AlignCenter, QString::number(rank));
    }

    /* 上一步与选中/将军高亮 */
    auto paintHighlight = [&](Square sq, const QColor &c) {
        if (sq == kNoSquare) {
            return;
        }
        p.setRenderHint(QPainter::Antialiasing, true);
        p.setPen(Qt::NoPen);
        p.setBrush(QColor(c.red(), c.green(), c.blue(), 120));
        p.drawRect(squareRect(sq).adjusted(1, 1, -1, -1));
    };
    if (m_last.valid()) {
        paintHighlight(m_last.from, QColor(0xFF, 0xC8, 0x4A));
        paintHighlight(m_last.to, QColor(0xFF, 0xC8, 0x4A));
    }
    if (m_selected != kNoSquare) {
        paintHighlight(m_selected, QColor(0x3D, 0xB9, 0x7E));
    }
    /* 将军: 走子方的王所在的格描红边 */
    const Color side = m_board.sideToMove();
    if (m_board.inCheck(side)) {
        const Square k = m_board.kingSquare(side);
        if (k != kNoSquare) {
            p.setPen(QPen(QColor(0xE5, 0x39, 0x35), std::max(2, m_cell / 16)));
            p.setBrush(Qt::NoBrush);
            p.drawRect(squareRect(k).adjusted(2, 2, -2, -2));
        }
    }
}

void BoardWidget::drawHints(QPainter &p)
{
    if (m_selected == kNoSquare) {
        return;
    }
    p.setRenderHint(QPainter::Antialiasing, true);
    for (const Move &m : m_targets) {
        if (m.from != m_selected) {
            continue;
        }
        const QRect r = squareRect(m.to);
        const bool capture = m_board.pieceAt(m.to) != NO_PIECE ||
                             (m.flags & MF_EN_PASSANT);
        p.setPen(Qt::NoPen);
        if (capture) {
            p.setBrush(QColor(0xD3, 0x2F, 0x2F, 150));
            p.drawEllipse(r.adjusted(m_cell / 10, m_cell / 10, -m_cell / 10, -m_cell / 10));
            p.setBrush(Qt::NoBrush);
            p.setPen(QPen(QColor(0xD3, 0x2F, 0x2F), std::max(2, m_cell / 18)));
            p.drawEllipse(r.adjusted(m_cell / 6, m_cell / 6, -m_cell / 6, -m_cell / 6));
        } else {
            p.setBrush(QColor(0x20, 0x20, 0x20, 130));
            const int d = std::max(4, m_cell / 5);
            p.drawEllipse(r.center().x() - d / 2, r.center().y() - d / 2, d, d);
        }
    }
}

void BoardWidget::drawPieces(QPainter &p)
{
    QFont pf = font();
    pf.setPointSizeF(std::max(12.0, m_cell * 0.62));
    p.setFont(pf);
    p.setRenderHint(QPainter::Antialiasing, true);

    const Square dragSq = m_dragging ? m_dragFrom : kNoSquare;
    for (int rank = 0; rank < 8; rank++) {
        for (int file = 0; file < 8; file++) {
            const Square sq = makeSquare(file, rank);
            const int piece = m_board.pieceAt(sq);
            if (piece == NO_PIECE) {
                continue;
            }
            const QRect r = squareRect(sq);
            const bool isWhite = colorOf(piece) == WHITE;
            /* 拖拽中的棋子: 在原格画半透明残影 */
            const int alpha = (sq == dragSq) ? 90 : 255;
            if (alpha != 255) {
                p.save();
                p.setOpacity(alpha / 255.0);
            }
            /* 阴影 */
            p.setPen(Qt::NoPen);
            p.setBrush(QColor(0, 0, 0, 50));
            const QRectF shadow = QRectF(r).translated(m_cell * 0.03, m_cell * 0.03);
            p.drawText(shadow, Qt::AlignCenter, glyphFor(piece));
            /* 字形 (白子先画深色描边、再画亮色主体; 黑子反之) */
            p.setPen(isWhite ? QColor(30, 24, 18) : QColor(245, 240, 230));
            p.drawText(QRectF(r).adjusted(0.6, 0.6, 0.6, 0.6), Qt::AlignCenter, glyphFor(piece));
            p.setPen(isWhite ? QColor(0xF7, 0xF3, 0xEC) : QColor(0x1E, 0x1A, 0x16));
            p.drawText(QRectF(r), Qt::AlignCenter, glyphFor(piece));
            if (alpha != 255) {
                p.restore();
            }
        }
    }

    /* 拖拽中的棋子 (跟随鼠标) */
    if (m_dragging && m_dragFrom != kNoSquare) {
        const int piece = m_board.pieceAt(m_dragFrom);
        if (piece != NO_PIECE) {
            const bool isWhite = colorOf(piece) == WHITE;
            p.save();
            p.setOpacity(0.92);
            p.setPen(isWhite ? QColor(30, 24, 18) : QColor(245, 240, 230));
            const QRectF cr(m_dragPos.x() - m_cell * 0.5, m_dragPos.y() - m_cell * 0.5,
                            m_cell, m_cell);
            p.drawText(cr, Qt::AlignCenter, glyphFor(piece));
            p.setPen(isWhite ? QColor(0xF7, 0xF3, 0xEC) : QColor(0x1E, 0x1A, 0x16));
            p.drawText(cr.adjusted(0.6, 0.6, 0.6, 0.6), Qt::AlignCenter, glyphFor(piece));
            p.restore();
        }
    }
}

void BoardWidget::drawThinking(QPainter &p)
{
    if (!m_thinking) {
        return;
    }
    p.setRenderHint(QPainter::Antialiasing, true);
    p.setPen(Qt::NoPen);
    p.setBrush(QColor(0, 0, 0, 90));
    p.drawRoundedRect(geometry().adjusted(4, 4, -4, -4), 10, 10);

    /* 棋盘中央: "思考中…" + 三个呼吸点 */
    QFont f = font();
    f.setPointSizeF(std::max(12.0, m_cell * 0.32));
    f.setBold(true);
    p.setFont(f);
    p.setPen(QColor(255, 255, 255, 230));
    const QRect box(0, height() / 2 - m_cell, width(), m_cell * 2);
    p.drawText(box, Qt::AlignCenter, QString::fromUtf8("思考中…"));
    const QPoint c = box.center() + QPoint(0, m_cell * 0.9);
    for (int i = 0; i < 3; i++) {
        p.setBrush(QColor(255, 210, 90, 220));
        const int r = std::max(2, m_cell / 10);
        p.drawEllipse(c + QPoint((i - 1) * m_cell / 4, 0), r, r);
    }
}

/* =========================================================================
 *  交互 (点击 + 拖拽)
 * ========================================================================= */

void BoardWidget::simulateClick(const QPoint &pt)
{
    if (onSquareClicked) {
        onSquareClicked(squareAt(pt));
    }
}

void BoardWidget::mousePressEvent(QMouseEvent *e)
{
    if (e->button() != Qt::LeftButton) {
        return;
    }
    const Square sq = squareAt(e->pos());
    if (sq == kNoSquare) {
        return;
    }
    if (onSquareClicked) {
        onSquareClicked(sq);
    }
    /* 如果 controller 选中了这格, 就允许拖拽 */
    if (sq == m_selected && m_board.pieceAt(sq) != NO_PIECE) {
        m_dragging = true;
        m_dragFrom = sq;
        m_dragPos = e->pos();
        update();
    }
}

void BoardWidget::mouseMoveEvent(QMouseEvent *e)
{
    if (m_dragging) {
        m_dragPos = e->pos();
        update();
        return;
    }
    setHoverSquare(squareAt(e->pos()));
}

void BoardWidget::mouseReleaseEvent(QMouseEvent *e)
{
    if (!m_dragging || e->button() != Qt::LeftButton) {
        return;
    }
    m_dragging = false;
    const Square to = squareAt(e->pos());
    const Square from = m_dragFrom;
    m_dragFrom = kNoSquare;
    update();
    if (to != kNoSquare && to != from && onSquareClicked) {
        onSquareClicked(to);   /* 交给 controller 判定"这是不是合法落点" */
    }
}

void BoardWidget::leaveEvent(QEvent *)
{
    setHoverSquare(kNoSquare);
}

} // namespace gui
} // namespace intl
