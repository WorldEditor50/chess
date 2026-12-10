#ifndef INTL_SEARCH_H
#define INTL_SEARCH_H

/*
 * ============================================================================
 *  intl_search.h - AI 搜索 (迭代加深 Alpha-Beta)
 * ============================================================================
 *
 * 为什么是"手写 alpha-beta"而不是接一个神经网络:
 *   本工程在中国象棋那一侧已经有完整的 RL 内核 (src/rl/), 但那是**中国象棋**
 *   的编码/动作空间; 国际象棋这一模块的目标是"一个能真的下一盘、规则一处
 *   不错、行为可解释的对手"。经典搜索有两个别的方法给不了的性质:
 *     * **可解释**: 每一手都能报出"搜了多深、多少个节点、PV 是什么";
 *     * **可验收**: 它的正确性只依赖两件可测的东西 —— 走法生成 (perft) 与
 *       评估函数 (子力/PST), 而这两件都能写成断言。
 *   将来接 RL 时, 这里 `SearchResult` 就是"引擎侧的对照通道" (与中国象棋那边
 *   ABAgent 的角色一样: 给学习型 agent 提供固定基准)。
 *
 *  组成 (每一项都对应一个经典坑):
 *    * 迭代加深   —— 任意时刻被打断都有一个"完整搜过上一层"的走法可用;
 *    * PV 表      —— 上一层的首选走法在下一层优先搜, 反复加深几乎免费;
 *    * 置换表     —— Zobrist 键 -> 深度/分值/走法; 分值按 ply 修正将杀距离,
 *                    否则同一个将杀在不同深度上读出不同的数;
 *    * 静态搜索   —— 叶子节点只扩吃子/升变, 直到"安静", 治水平线效应;
 *    * 空着裁剪   —— 局面"轮走方没有威胁"时直接跳过一手 (带条件, 见代码);
 *    * late move reduction —— 排序靠后的安静走法降深度先试。
 */

#include <cstdint>
#include <string>
#include <vector>

#include "intl_board.h"

namespace intl {

/* 将杀分值: 与正常评估 (最多几百分) 拉得很开, 保证"将杀优先于一切" */
constexpr int kMateScore = 30000;

/*
 *  叶子评估钩子（EVAB = "学出来的 Alpha-Beta" 用）: 留空就用手工评估
 *  `Board::evaluateForSideToMove()`。签名必须按**轮走方视角、兵 = 100**返回，
 *  与手工评估同量纲 —— 否则搜索的替换表/裁剪阈值全都会错位。
 *  用函数指针 + ctx 而不是 std::function：这是热路径（每个叶子一次），
 *  避免每次调用都走一次间接 + 可能的小对象分配。
 */
using LeafEvaluator = int (*)(const Board &board, void *ctx);

struct SearchOptions {
    int depth = 6;              /* 最大深度 (半回合) */
    int maxTimeMs = 3000;       /* 时间上限 (毫秒); 0 = 不限 */
    bool useNullMove = true;    /* 空着裁剪开关 (测试里可关掉做对照) */
    bool useQuiescence = true;  /* 静态搜索开关 */
    bool useLmr = true;         /* late move reduction 开关 */
    int ttMegaBytes = 16;       /* 置换表大小 */
    /* 可选叶子评估（EVAB）; 非空时**替代**手工评估, ctx 原样透传 */
    LeafEvaluator leafEval = nullptr;
    void *leafEvalCtx = nullptr;
};

struct SearchResult {
    Move move;                  /* 最佳走法 (可能无效: 无合法走法) */
    int  score = 0;             /* 走子方视角分值 (兵为单位) */
    int  depth = 0;             /* 实际完成的深度 */
    uint64_t nodes = 0;         /* 搜过的节点数 (make/unmake 次数) */
    uint64_t qnodes = 0;        /* 其中静态搜索里的节点数 */
    int  timeMs = 0;
    std::vector<Move> pv;       /* 主变 (从根开始) */
    bool stopped = false;       /* 是否因时间/深度中断 */
    std::string note;           /* 说明 (例如 "depth=6 (time cap)") */
};

/* 引擎 (可复用置换表; 内部用独立 Board 副本, 不改调用方的棋盘) */
class Engine
{
public:
    /* 搜一手。board 不会被修改 (内部拷贝/撤销都还原)。 */
    SearchResult search(const Board &board,
                        const std::vector<uint64_t> &history,
                        const SearchOptions &opt);

    /* 清空置换表 (换局/换局面时用) */
    void clearTable();

    /* 上一次搜索的置换表命中率等统计 (调试/自检用) */
    uint64_t ttHits() const { return m_ttHits; }
    uint64_t ttProbes() const { return m_ttProbes; }

    /*
     * 置换表读写。**不是给外部用的 API**: intl_search.cpp 的匿名命名空间里
     * SearchState 要直接调它们。放在 public 只是因为 C++ 里"匿名命名空间的
     * 结构体"没法声明成成员函数的友元 (它没有外部可见的名字)。
     * 别在别的 TU 里调这两个函数 —— 它们的参数语义 (flag 编码) 全在 .cpp 里。
     */
    void store(uint64_t key, int depth, int score, int flag, const Move &m);
    bool probe(uint64_t key, int depth, int alpha, int beta, int ply,
               int &outScore, Move &outMove);

private:
    struct TTEntry {
        uint64_t key = 0;
        int32_t  score = 0;
        int16_t  depth = -1;
        uint8_t  flag = 0;      /* 0 = 空, 1 = 精确, 2 = 下界, 3 = 上界 */
        uint8_t  from = 0;
        uint8_t  to = 0;
        uint8_t  promote = 0;
        uint8_t  pad = 0;
    };

    void resizeTable(int megabytes);

    std::vector<TTEntry> m_table;
    size_t m_tableMask = 0;
    uint64_t m_ttHits = 0;
    uint64_t m_ttProbes = 0;
};

/* 便捷接口: 一次性搜索 (内部每次新建 Engine; 适合一次性的"提示"/"AI 落一子") */
SearchResult findBestMove(Board &board, const std::vector<uint64_t> &history,
                          const SearchOptions &opt);

} // namespace intl

#endif // INTL_SEARCH_H
