#ifndef INTL_GUI_WIDGETS_H
#define INTL_GUI_WIDGETS_H

/*
 * ============================================================================
 *  gui_widgets.h - 界面里几个"小而专"的控件
 * ============================================================================
 *
 *  参照中国象棋程序的 thinkingindicator.cpp / metricsview.cpp / 主窗口里的
 *  局面信息区, 但只保留"对国际象棋有用"的部分:
 *
 *    ThinkingIndicator : "AI 正在思考" 的旋转粒子 + 呼吸点 (对应那边的沙漏+粒子)
 *    MoveListWidget    : 走法记录 (SAN) + 上一手/下一手/跳转, 双击跳到该局面
 *    GameTableWidget   : 棋谱库 (保存/载入/删除), 纯文本文件, 无 SQL 依赖
 *
 *  刻意**不做**的: 曲线控件 (那边用来画损失/奖励曲线, 国际象棋这边没有训练
 *  数据流), 以及 SQLite 棋局库 (多一个依赖只为了存几行文本不划算)。
 */

#include <QString>
#include <QStringList>
#include <QTableWidget>
#include <QWidget>

#include <vector>

namespace intl {
namespace gui {

/* ---------------------------------------------------------------------------
 *  ThinkingIndicator: 旋转粒子 + 呼吸点 + 文字
 * ------------------------------------------------------------------------- */
class ThinkingIndicator : public QWidget
{
    Q_OBJECT
public:
    explicit ThinkingIndicator(QWidget *parent = nullptr);
    void setActive(bool on);
    bool isActive() const { return m_active; }
    void setLabel(const QString &text);

protected:
    void paintEvent(QPaintEvent *) override;
    void timerEvent(QTimerEvent *) override;

private:
    bool m_active = false;
    int m_tick = 0;
    int m_timer = 0;
    QString m_label = QString::fromUtf8("AI 思考中");
};

/* ---------------------------------------------------------------------------
 *  MoveListWidget: 走法记录与导航
 * ------------------------------------------------------------------------- */
class MoveListWidget : public QTableWidget
{
    Q_OBJECT
public:
    explicit MoveListWidget(QWidget *parent = nullptr);

    /* 重设整局记录 (SAN 列表, 每两项一行) */
    void setMoves(const QStringList &sanMoves, int currentPly);
    /* 高亮当前手 (0 = 初始局面) */
    void setCurrentPly(int ply);
    int currentPly() const { return m_current; }
    int plyCount() const { return (int)m_san.size(); }

signals:
    /* 用户双击/点击了某一行 -> 跳到那一手之后的局面 */
    void jumpRequested(int ply);

private:
    void onCellActivated(int row, int col);
    QStringList m_san;
    int m_current = -1;
    bool m_updating = false;
    QTableWidgetItem *m_sel = nullptr;
};

} // namespace gui
} // namespace intl

#endif // INTL_GUI_WIDGETS_H
