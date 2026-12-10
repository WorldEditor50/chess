/*
 * ============================================================================
 *  rlcore/layers/composite/transformer_policy_value.h - 兼容转发头
 * ============================================================================
 *
 *  D2' 第 2 步时 Transformer 骨干单独占一个文件；第 3 步加 MoE 时发现两者的公共骨架
 *  （嵌入 / block 链 / 池化 CLS / 三头）完全一致，只有 block 的 FFN 不同 —— 于是抽出
 *  `SeqPolicyValueBase<Block>` 与两个 block 类，统一放在 `seq_policy_value.h`
 *  （规则 9：变体靠类/模板参数，而不是复制一份实现）。
 *
 *  本文件只是转发，**不要**在这里再放实现（否则与 `seq_policy_value.h` 重复定义）。
 * ============================================================================
 */
#ifndef RLCORE_LAYERS_COMPOSITE_TRANSFORMER_POLICY_VALUE_H
#define RLCORE_LAYERS_COMPOSITE_TRANSFORMER_POLICY_VALUE_H

#include "layers/composite/seq_policy_value.h"

#endif  // RLCORE_LAYERS_COMPOSITE_TRANSFORMER_POLICY_VALUE_H
