#ifndef INTL_NOTATION_H
#define INTL_NOTATION_H

/*
 * ============================================================================
 *  intl_notation.h - 走法记谱与解析
 * ============================================================================
 *
 *  支持两种输入, 学的是"人怎么下棋"而不是"引擎怎么通信":
 *    1. **坐标式**: "e2e4" / "e7e8q" / "e1g1"(易位也可写成这种) —— 最不容易
 *       歧义, 适合脚本/回归测试。
 *    2. **SAN (标准代数记谱)**: "e4" / "Nf3" / "exd5" / "O-O" / "O-O-O" /
 *       "e8=Q" / "Nbd2"(消歧) / "Qh4+" / "#" —— 人在纸上/棋谱里写的就是这些。
 *
 *  解析的歧义消解只走**一条路**: 先由 Board 生成全部合法走法, 再让 SAN 的
 *  约束 (棋子/起点/目标/吃子/升变/易位) 去筛。所以"解析出来的走法一定是合法
 *  的" —— 不存在"解析器认为合法、棋盘认为不合法"的第二套规则。
 */

#include <string>
#include <vector>

#include "intl_board.h"

namespace intl {

/* 把走法写成 SAN。调用时 board 必须**还没有走这一手** (要用它判断吃子与将军)。 */
std::string moveToSan(Board &board, const Move &m);

/* 列出全部合法走法的 SAN, 一格一个, 换行分隔 (给界面/日志用) */
std::string legalMovesToSan(Board &board);

/* 整盘棋的坐标记谱 (如 "1. e2e4 e7e5 2. g1f3 ..."), 每手一段 */
std::string movesToCoordList(const std::vector<Move> &moves);

/* 解析用户输入:
 *   - "e2e4" / "e2-e4" / "e7e8q" 坐标式;
 *   - SAN 式 "e4" / "Nf3" / "O-O" / "e8=Q" / "Qh4+";
 *   - 命令前缀归调用方处理 (这里只认走法)。
 * 失败返回 valid()==false 的 Move。 */
Move parseMove(const std::string &text, Board &board);

/* 大小写/空白不敏感的等比较 (SAN 的 'B'/'b' 在个别棋谱里混用) */
bool sanEquals(const std::string &a, const std::string &b);

} // namespace intl

#endif // INTL_NOTATION_H
