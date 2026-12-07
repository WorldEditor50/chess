#ifndef INTL_GUI_BOARD_H
#define INTL_GUI_BOARD_H

/*
 * ============================================================================
 *  gui_board.h - 国际象棋棋盘控件 (只负责"画"和"点")
 * ============================================================================
 *
 *  参照中国象棋程序 (src/chessboard_render.cpp + 主窗口) 的图形设计:
 *    * 木质棋盘 + 高 DPI 抗锯齿;   * 选中格 / 上一步 / 将军 三色高亮;
 *    * 合法落点提示 (空点小圆、可吃子圆环);   * 坐标字母数字;
 *    * "思考中"覆盖层 (半透明 + 进度感)。
 *
 *  控件不持有对局逻辑: 它只接收 `Board`(用于绘制)、`Move`(上一步)、
 *  合法落点集合、以及"这一手还没落下的拖拽状态"。所有决策都在
 *  IntlGuiMainWindow 里, 这样 GUI 只是 intlchess_core 的一个前端 ——
 *  与命令行版共用同一份规则/终局/记谱。
 */

#include <functional>
#include <vector>

#include <QPoint>
#include <QWidget>

#include "intl_board.h"

namespace intl {
namespace gui {

class BoardWidget : public QWidget
{
    Q_OBJECT
public:
    explicit BoardWidget(QWidget *parent = nullptr);

    /* 供控制器灌入状态 (只读快照) */
    void setBoard(const Board &b);
    void setSelected(Square sq);
    void setLegalTargets(const std::vector<Move> &moves);
    void setLastMove(const Move &m);
    void setPlayerSide(Color c) { m_playerSide = c; update(); }
    void setFlipped(bool flipped) { m_flipped = flipped; update(); }
    bool isFlipped() const { return m_flipped; }
    void setThinking(bool on) { m_thinking = on; update(); }
    void setHoverSquare(Square sq);

    Square selectedSquare() const { return m_selected; }
    int legalTargetCount() const { return (int)m_targets.size(); }

    /* 坐标换算 (冒烟测试与主窗口都用) */
    Square squareAt(const QPoint &pt) const;
    QPoint centerOfSquare(Square sq) const;

    /* 冒烟测试入口: 与真实鼠标走**同一条** onSquareClicked 路径 */
    void simulateClick(const QPoint &pt);

    /* 落点选择结果 (含升变选项) */
    std::function<void(Square)> onSquareClicked;

    /* 棋盘配色 (公开: GUI selftest 要在像素层面验证"确实画成了棋盘"，
     * 颜色散落在测试里会与实际渲染漂移) */
    static QColor lightColor();
    static QColor darkColor();

signals:
    void squareClicked(int square);
    void dragStarted(int square);

protected:
    void paintEvent(QPaintEvent *e) override;
    void resizeEvent(QResizeEvent *e) override;
    void mousePressEvent(QMouseEvent *e) override;
    void mouseMoveEvent(QMouseEvent *e) override;
    void mouseReleaseEvent(QMouseEvent *e) override;
    void leaveEvent(QEvent *e) override;

private:
    void computeGeometry();          /* 依据当前控件尺寸算出 origin / cell */
    QRect squareRect(Square sq) const;
    void drawBoard(QPainter &p);
    void drawPieces(QPainter &p);
    void drawHints(QPainter &p);
    void drawThinking(QPainter &p);
    static QString pieceGlyph(int piece);

    Board m_board;                   /* 只用于绘制 (快照) */
    Square m_selected = kNoSquare;
    Move m_last;
    std::vector<Move> m_targets;
    Color m_playerSide = WHITE;
    bool m_flipped = false;
    bool m_thinking = false;
    Square m_hover = kNoSquare;

    /* 拖拽 */
    bool m_dragging = false;
    Square m_dragFrom = kNoSquare;
    QPoint m_dragPos;

    QPoint m_origin;
    int m_cell = 0;
    int m_margin = 0;
};

} // namespace gui
} // namespace intl

#endif // INTL_GUI_BOARD_H
