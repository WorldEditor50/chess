/*
 * gui_widgets.cpp - ThinkingIndicator / MoveListWidget
 */
#include "gui_widgets.h"

#include <algorithm>
#include <cmath>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#include <QHeaderView>
#include <QMouseEvent>
#include <QPainter>
#include <QTimer>

namespace intl {
namespace gui {

/* =========================================================================
 *  ThinkingIndicator
 * ========================================================================= */

ThinkingIndicator::ThinkingIndicator(QWidget *parent) : QWidget(parent)
{
    setMinimumHeight(34);
    setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
}

void ThinkingIndicator::setActive(bool on)
{
    if (m_active == on) {
        return;
    }
    m_active = on;
    m_tick = 0;
    if (m_timer) {
        killTimer(m_timer);
        m_timer = 0;
    }
    if (on) {
        m_timer = startTimer(50);
    }
    update();
}

void ThinkingIndicator::setLabel(const QString &text)
{
    m_label = text;
    update();
}

void ThinkingIndicator::timerEvent(QTimerEvent *)
{
    m_tick++;
    update();
}

void ThinkingIndicator::paintEvent(QPaintEvent *)
{
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing, true);
    const QRect r = rect();
    if (!m_active) {
        p.setPen(QColor(0x88, 0x88, 0x88));
        p.drawText(r, Qt::AlignVCenter | Qt::AlignLeft, QString());
        return;
    }

    /* 左侧: 旋转的三个粒子 + 中心的呼吸圆 */
    const int h = r.height();
    const QPointF c(r.left() + h * 0.6, r.center().y());
    const double phase = (m_tick % 60) / 60.0 * 2.0 * M_PI;
    p.setPen(Qt::NoPen);
    for (int i = 0; i < 3; i++) {
        const double a = phase + i * 2.0 * M_PI / 3.0;
        const double radius = h * 0.30;
        const QPointF pt(c.x() + radius * std::cos(a), c.y() + radius * std::sin(a));
        const int alpha = 120 + i * 45;
        p.setBrush(QColor(0x2E, 0x7D, 0x32, std::min(255, alpha)));
        p.drawEllipse(pt, h * 0.11, h * 0.11);
    }
    const double breath = 0.5 + 0.5 * std::sin(phase * 2.0);
    p.setBrush(QColor(0x2E, 0x7D, 0x32, (int)(120 + 120 * breath)));
    p.drawEllipse(c, h * 0.16, h * 0.16);

    /* 右侧: 文字 + 三个呼吸点 */
    QFont f = font();
    f.setBold(true);
    p.setFont(f);
    p.setPen(QColor(0x2E, 0x7D, 0x32));
    const int textX = r.left() + (int)(h * 1.6);
    p.drawText(QRect(textX, r.top(), r.width() - textX, r.height()),
               Qt::AlignVCenter | Qt::AlignLeft, m_label);
    const int dotsX = textX + p.fontMetrics().horizontalAdvance(m_label) + 6;
    for (int i = 0; i < 3; i++) {
        const double t = (m_tick / 10.0 + i * 0.6);
        const int alpha = (int)(90 + 120 * (0.5 + 0.5 * std::sin(t)));
        p.setBrush(QColor(0x2E, 0x7D, 0x32, std::min(255, alpha)));
        p.drawEllipse(QPointF(dotsX + i * 9, r.center().y() + 4), 2.5, 2.5);
    }
}

/* =========================================================================
 *  MoveListWidget
 * ========================================================================= */

MoveListWidget::MoveListWidget(QWidget *parent) : QTableWidget(parent)
{
    setColumnCount(3);
    setHorizontalHeaderLabels({ QString::fromUtf8("回合"), QString::fromUtf8("白"),
                                QString::fromUtf8("黑") });
    horizontalHeader()->setStretchLastSection(true);
    horizontalHeader()->setSectionResizeMode(0, QHeaderView::Fixed);
    setColumnWidth(0, 48);
    setColumnWidth(1, 90);
    verticalHeader()->setVisible(false);
    setEditTriggers(QAbstractItemView::NoEditTriggers);
    setSelectionMode(QAbstractItemView::SingleSelection);
    setSelectionBehavior(QAbstractItemView::SelectRows);
    setAlternatingRowColors(true);
    setWordWrap(false);
    connect(this, &QTableWidget::cellDoubleClicked, this, &MoveListWidget::onCellActivated);
    connect(this, &QTableWidget::cellClicked, this, &MoveListWidget::onCellActivated);
}

void MoveListWidget::setMoves(const QStringList &sanMoves, int currentPly)
{
    m_updating = true;
    m_san = sanMoves;
    const int rows = (sanMoves.size() + 1) / 2;
    setRowCount(rows);
    for (int r = 0; r < rows; r++) {
        auto *num = new QTableWidgetItem(QString::number(r + 1) + ".");
        num->setTextAlignment(Qt::AlignCenter);
        setItem(r, 0, num);
        for (int c = 1; c <= 2; c++) {
            const int idx = r * 2 + (c - 1);
            auto *it = new QTableWidgetItem(idx < sanMoves.size() ? sanMoves[idx] : QString());
            setItem(r, c, it);
        }
    }
    setCurrentPly(currentPly);
    m_updating = false;
}

void MoveListWidget::setCurrentPly(int ply)
{
    m_current = std::max(0, std::min(ply, (int)m_san.size()));
    for (int r = 0; r < rowCount(); r++) {
        for (int c = 1; c <= 2; c++) {
            if (auto *it = item(r, c)) {
                const int idx = r * 2 + (c - 1);
                QFont f = font();
                if (idx + 1 == m_current) {
                    f.setBold(true);
                    it->setFont(f);
                    it->setBackground(QColor(0xDD, 0xEF, 0xD8));
                } else {
                    f.setBold(false);
                    it->setFont(f);
                    it->setBackground(Qt::transparent);
                }
            }
        }
    }
    if (m_current > 0) {
        const int idx = m_current - 1;
        scrollToItem(item(idx / 2, 1 + (idx % 2)));
    }
}

void MoveListWidget::onCellActivated(int row, int col)
{
    if (m_updating || row < 0) {
        return;
    }
    int idx = row * 2 + (col == 2 ? 1 : 0);
    if (col == 0) {
        idx = row * 2;   /* 点"回合"列: 跳到白方那一手 */
    }
    if (idx < (int)m_san.size()) {
        emit jumpRequested(idx + 1);
    }
}

} // namespace gui
} // namespace intl
