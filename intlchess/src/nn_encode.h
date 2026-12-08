#ifndef INTL_ENCODE_H
#define INTL_ENCODE_H

/*
 * ============================================================================
 *  intl_encode.h - 局面编码 (喂网络的那一份)
 * ============================================================================
 *
 *  编码是 64 个方格 x 20 个平面 (行主序, a1=0 .. h8=63), 外加 4 个 aux 标量。
 *
 *  为什么要有 aux 而不是全塞进平面:
 *    * "半回合时钟 / 重复次数"不是棋盘的一部分, 把它们画成平面会随局面哈希漂移,
 *      而且 MCTS 里同一个局面的不同历史会得到不同的输入 —— 那会让价值头学成
 *      "历史相关"而不是"局面相关"; 用 aux 标量把它们隔离成 4 个数, 权重小、
 *      语义清楚。
 *    * 仓库那边 90 维编码对"轮谁走 / 重复 / 时钟"**零通道** (评审 C2), 这里
 *      12/13/14/15 号平面 + aux 把它补上, 并且测试里用"三组对照编码必须不同"
 *      当判据。
 *
 *  平面表 (与 intlchess/docs/agent_design.md §1.1 一致, 改这里必须同步改文档):
 *    0..5    白方 兵/马/象/车/后/王
 *    6..11   黑方 兵/马/象/车/后/王
 *    12      轮到白方走
 *    13      白方还有易位权 (K 或 Q)
 *    14      黑方还有易位权
 *    15      过路兵格存在
 *    16      白方被将
 *    17      黑方被将
 *    18      tanh(半回合时钟 / 40)       (全局标量, 铺满平面)
 *    19      tanh(重复计数 / 3)          (全局标量, 铺满平面)
 *
 *  aux (4 个): [tanh(半回合时钟/40), tanh(重复次数/3), 轮到黑方=1, 残局=1]
 */

#include <cstdint>
#include <vector>

#include "intl_board.h"
#include "nn/nn_net.h"

namespace intl {
namespace nn {

constexpr int kPlanes = 20;
constexpr int kCells = 64;
constexpr int kStateDim = kPlanes * kCells;   /* 1280 */
constexpr int kAuxDim = 4;
constexpr int kInputDim = kStateDim + kAuxDim; /* 1284 */

/* 把一个局面编码进 feat (长度 kInputDim) / aux (长度 kAuxDim)。
 * history 是"含当前局面在内"的哈希历史 (可为空: 那就当只出现 1 次)。 */
void encodePosition(const Board &b, const std::vector<uint64_t> &history,
                    float *feat, float *aux);

/* 便捷版: 返回 vector (测试/训练小批量用; 热路径请用上面的指针版) */
void encodePosition(const Board &b, const std::vector<uint64_t> &history,
                    std::vector<float> &feat, std::vector<float> &aux);

/* 供测试用: 直接给一个"自定义"编码 (例如打乱平面顺序) 校验形状 */
inline int stateDim() { return kStateDim; }
inline int auxDim() { return kAuxDim; }
inline int inputDim() { return kInputDim; }

/* 检查 feat/aux 是否有限 (NaN/Inf 会让训练静默发散, 训练里每批都查一次) */
bool allFinite(const float *v, int n);

/* 便捷: 从局面直接做一次网络前向 (编码 + forward)。游戏侧用, 所以留在这里`n * 而不是公共层 —— 公共层不认识 Board。 */
rlcommon::nn::NetOut forwardPosition(rlcommon::nn::INet &net, const Board &board,
                                        const std::vector<uint64_t> &history);

} // namespace nn
} // namespace intl

#endif // INTL_ENCODE_H
