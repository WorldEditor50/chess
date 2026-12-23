#ifndef PPO_H
#define PPO_H
#include <iostream>
#include <string>
#include <fstream>
#include <vector>
#include <deque>
#include <random>
#include <cmath>
#include <ctime>
#include <cstdlib>
#include <limits>
/* [2026-11 S1] 池内局面重复率读数用 (不同 state 哈希的集合) */
#include <unordered_set>
#include <cstring>
#include <algorithm>
#include "net.hpp"
#include "actions/action_space.h"   /* [2026-12 L2] rlcore 的 iActionSpace / FromToSpace */
#include "rl_basic.h"
#include "parameter.hpp"
#include "annealing.hpp"
#include "expert.hpp"          /* 专家类型 / ExpertFactory / scaleExpertInit */
#include "transformer.hpp"
#include "seq_transformer.hpp" /* [2026-10] 真正的序列 Transformer 专家 (SeqExperts 骨干) */
#include "seq_adapter.hpp"     /* [2026-10 第五轮] Transformer -> MoE 的全局摘要适配层 */
#include "conv_resnet.hpp"     /* [2026-10 第三轮] conv2d+ResNet 专家 (ConvExperts 骨干) */
/* [2026-11 O17] actor/critic **共享 trunk** 的载体 (新类, 见那个文件头的完整说明) */
#include "shared_trunk.hpp"

namespace RL {

/*
 * [2026-10] 实时路由探针 (界面呼吸灯) —— 定义在 rl/sparse_moe.hpp, 而本头文件**故意
 * 不包含它** (那一份很重: transformer/expert/net 全在里面, 而这里只需要一个指针)。
 */
class MoERouteProbe;
/* [2026-11 O17] 稀疏 MoE 的接口 —— 与上面同一个理由只做前置声明: 本头文件只把
   它当**指针**用 (actor/critic 侧的层清单), 真正的定义在 rl/sparse_moe.hpp。 */
class ISparseMoE;

/*
 * ============================================================
 *  PPO 的稀疏 MoE 骨干配置 —— 换专家 / 换专家数 / 换 top-k 只改这一段
 * ============================================================
 *
 * 结构参数必须编译期确定 (模板参数), 所以放在 namespace 作用域而不是类成员。
 *
 *  TB 专家的结构:
 *    PPO_MOE_TB_HEADS = 15 -> **1710/15 = 114 维/头, 且整除** (见下面的头数口径修正)
 *    PPO_MOE_TB_DFF   = 360 -> 约 d_model/4.75 (压住 TB 专家里 FFN 的开销;
 *                              注意力那 4·d_model² 才是大头 —— 实测它占一个专家
 *                              **90.4% 的参数**与 96.5% 的 FLOPs, FFN 只占 9.5% / 3.5%)
 *
 *  换专家只改 `PPOExpert` 这一行 (几种专家都在 ExpertFactory 里注册过):
 *    using PPOExpert = TransformerBlock<PPO_MOE_TB_HEADS, PPO_MOE_TB_DFF, true>;  // 现役
 *    using PPOExpert = MlpExpert;                       // MLP 专家 (专家数配 8/2)
 *    using PPOExpert = Layer<Gelu>;                     // 无 MHA 的廉价专家 (见 LayerExperts)
 *
 *  ------------------------------------------------------------------
 *  [2026-10] 头数口径修正: 请求 16 头 -> 实用 15 头, 且显式 HonorHeads = true
 *  ------------------------------------------------------------------
 *  实测 (本机 `probe_tb_init`, d_model = PPOMCTSAgent::STATE_DIM = 1710):
 *    * 原口径写 `PPO_MOE_TB_HEADS = 16`, 注释还写"1440/16 = 90 维/头" ——
 *      而 1440 是 `DQNABAgent::STATE_DIM`, 根本不是这个 agent 的 d_model;
 *    * `TransformerBlock<16,360>` 的第三个模板参数 `HonorHeads` **默认 false**,
 *      于是走"头数必须整除 d_model"的老规则: `1710 = 2·3²·5·19`, 16 ∤ 1710 ⇒
 *      **静默降到 15 头**、d_k = 114。即"请求 16, 实用 15", 而没有任何读数会变 ——
 *      这正是 `dev_sacmoetb_2026_09.md` 记过的同类缺陷 (那次是请求 15 / 实用 3)。
 *  修法 = "把请求写成真实值" + "让降级没有发生的空间":
 *    * `PPO_MOE_TB_HEADS = 15`: 1710 = 15 × 114, **整除、覆盖满** (`uncoveredCoords()==0`);
 *    * 第三个模板参数显式写 `true`: 以后即使有人把 d_model 换成不整除的维数,
 *      "请求的头数"与"实用的头数"也永远相等 (自检面板把两者都打出来, 见 §自检)。
 *  **兼容性**: 15 头 × d_k=114 与原口径**完全同构** ⇒ `paramCount()` 不变
 *  (actor 仍是 52,388,888), 存量 `weights/ppomcts_agent.dat_*` **仍可载入, 且同一份
 *  权重的前向输出逐位不变**。唯一差别是"从随机初始化重训"时的初始化随机数流
 *  (原口径构造 16 个 head 再丢掉 1 个, 现在构造 15 个) ⇒ 新初始化的权重与旧的不同。
 *  记录: `chinesechess/docs/tb_expert_training_2026_10.md`。
 */
constexpr int PPO_MOE_TB_HEADS = 15;
constexpr int PPO_MOE_TB_DFF   = 360;
/*
 * ---- [2026-10 第二次口径] 用户口径: "将 sac agent 与 ppo agent 的 TB 专家数量降为 4,
 *      top-k 变为 1": 8/2 -> 4/1 (回到 2026-10 之前那一档) ----
 *
 * 两个数都是 `SparseMoE<Expert, NumExperts, TopK>` 的**编译期模板参数**, 所以这是
 * 结构性改动: `paramCount()` 变了、内存布局变了、`weights/ppomcts_agent*` 的存量权重
 * 全部作废 (`Net::load` 的参数量守卫**明确拒绝**, 不是静默错读 —— 那正是守卫存在的理由)。
 * 这一次是**往回切**, 所以下面 8/2 的那笔账保留成历史记录 (它是"要不要再提上去"的
 * 唯一依据), 而当前生效的是 4/1 那一列。
 *
 * ---- 两档的实测账 (同一张表, 见本节末尾与 README) ----
 *   E=4/top-1 (**当前**): 参数量 actor 52,388,888 + critic 51,862,453 = **104.3 M**;
 *                          单网络前向 3.59 ms; **11.02 ms/模拟 ⇒ 400 模拟 = 4.31 s/步**;
 *                          峰值工作集 **1,608 MB**  (2026-10 换回来当天用
 *                          `bench_ppo_backbone_tb --ui-sims=400` + `measure_peak_working_set.ps1` 实测)
 *   E=8/top-2 (已回退):     参数量 75.3 M/网络 (actor+critic **207.8 M**); 单网络前向 6.24 ms;
 *                          **20.1 ms/模拟 ⇒ 400 模拟 = 7.99 s/步**; 峰值工作集 3,301 MB
 *   ⇒ 两条实测比值: 参数量 **1.99×**、每模拟 **1.82×**、峰值内存 **2.05×** —— 与"参数 ∝ E、
 *     算力 ∝ k"的预期一致 (E 与 k 同时减半, 所以两个方向都省一半)。
 *   SAC 支同型改动 (共享骨干, 20 局自对弈): 参数量 2.00x, 训练 20 局时间 1.88x, ms/步 1.90x,
 *   峰值工作集 577 MB -> 1,138 MB (1.97x); **本次切回 4/1 后 `test_sacaz` 整轮
 *   324.9 s -> 162.9 s (1.99x)** —— 那是这一支最直接的一条总账读数。
 *   两条不同的账要分开记:
 *     * **加 E 只加内存**(参数量 ∝ E, 算力与 E 无关);
 *     * **加 top-k 直接乘算力**(算力 ∝ k), 而"模拟次数"是本工程**唯一测出过棋力**的
 *       杠杆 (40/64/120 模拟 -> 42.2% / 50.0% / 62.5%) ⇒ 8/2 那一半是拿唯一有效的旋钮
 *       去换容量。**这次切回 4/1 就是把那个旋钮换回来**: 界面预算 `PPO_SIMS` 仍是 400
 *       (用户 2026-10 口径: "保持 400, 恢复到历史配对"), 于是每步墙钟从 8.0 s 回到 ~3.2 s,
 *       而**搜索深度一点没减** —— 这正是这次改动的收益所在 (见 chessboard.cpp 的 PPO_SIMS)。
 *   PPO 这条还要多一层: 它**没有共享骨干**, actor 与 critic 各背一套完整 TB 专家
 *   (SAC 那两支是共享骨干 + 三头)。所以同样的 E/k 下 PPO 的内存约是 SAC 的 2 倍 ——
 *   实测值见本节末尾与 README (E=8/top-2 时 actor+critic ≈ 2.4 GB / 峰值工作集 3,301 MB;
 *   4/1 那一档是它的一半量级, 换成"可用"的关键就是这一步)。
 *
 * ---- 负载: 专家越多越不均衡, 所以偏置均衡是配套前提 (不是可选项) ----
 *   SAC 支实测 (同一轮): E=4 训练侧 MaxVio 0.049, E=8 变 0.477 (**差一个数量级**);
 *   开了无辅助损失偏置均衡之后 E=8 回到 0.050。PPO 这边默认开着同一个机制
 *   (`moeLossFreeBias`, 见 chessboard.cpp 的 PPO_MOE_LOSSFREE)。
 *   ⇒ 切回 E=4 之后**偏斜本来就小**(0.049 那一档), 均衡机制**继续开着**即可 ——
 *     它是"专家越多越需要"的东西, 但关掉它换不来什么, 反而丢掉 E 再变大时的保护。
 *
 * ---- 棋力: 两档都**没有**结论 ----
 *   SAC 支那次 32 局里只有 4 局分出胜负, 两组 95% 区间全跨 50%; PPO 这条更弱
 *   (与 Alpha-Beta 的对局实测 0 胜)。所以**不要**把这次改动当成"更强"或"更弱"——
 *   它换来的是"每步 3.2 s 而不是 8.0 s"+ 峰值内存减半, 代价是容量 (38 M vs 75 M)。
 *   真要棋力结论只有锚点对局 (bench_anchor, ~80 Elo 分辨力)。
 */
constexpr int PPO_MOE_EXPERTS  = 4;
constexpr int PPO_MOE_TOPK     = 1;

/*
 * 现役 TB 专家: 第三个模板参数 `HonorHeads` **必须显式给 true**。
 * 见上面那段"头数口径修正": 不给它就会走"头数必须整除 d_model"的老规则,
 * 而"请求的头数 != 实用的头数"这种偏差在本工程里只会表现为"慢"和"容量少",
 * 不报错、不改任何读数 (dev_sacmoetb_2026_09.md §1 的教训)。
 */
using PPOExpert = TransformerBlock<PPO_MOE_TB_HEADS, PPO_MOE_TB_DFF, true>;

/*
 * ================================================================
 *  MLP 专家配置 (2026-09: 从"唯一骨干"变成"两个骨干之一")
 * ================================================================
 * 上面那套 TB 专家是现役骨干, 而 E=8 / top-2 的 **MlpExpert** 配置并没有被删掉 ——
 * 它现在由**另一个 agent** 使用 (界面上的 "PPO+MCTS (AlphaZero, MLP专家)",
 * ChessBoard::AGENT_PPOMCTS_MLP), 于是可以在同一个算法下直接对弈比较几种骨干。
 *
 * ⚠ 下面这张历史表的**维数是 d=1440** (复现脚本 `.r1build/bench_ppo_expert.cpp`
 *   里写死了 `D = 1440`), 而生产路径的 d_model = STATE_DIM = **1710** ——
 *   所以"38.0 M"不是现役 TB actor 的参数量, 现役是 **52,388,888** (见文件顶部那段)。
 *   本表留着只当"不同专家类型的相对单价"用:
 *
 *   配置                        参数量     前向       前向+反向
 *   MlpExpert        E=8 top-2   2.15 M   0.139 ms    1.94 ms
 *   TB<15,360>       E=4 top-1  (38.0 M @1440 / 52.4 M @1710)  3.59 ms  32.1 ms
 *   TB<15,360>       E=8 top-2  75.3  M   6.24  ms   41.0  ms   (2026-10 第一次口径, 已回退)
 *
 * 选择方式见 `PPO::Backbone` —— 运行时参数。**默认是 TB 专家 (E=4/top-1)**, 所以
 * 现役 agent 与测试跟着编译期常量走; 想比"便宜骨干"就在另一个 agent 那一支上看。
 * ⚠ MLP 专家那一档**不动** (它本来就是 E=8/top-2, 而且算力便宜 ~25x): 这正是
 *   "几个骨干各有一套常量"的意义 —— 改一支不会连坐另一支。
 */
constexpr int PPO_MOE_MLP_EXPERTS = 8;
constexpr int PPO_MOE_MLP_TOPK    = 2;

/*
 * ================================================================
 *  [2026-10] 第三种骨干: 无 MHA 的廉价专家 `LayerExperts`
 * ================================================================
 * 为什么加它 (全部是实测, 见 `chinesechess/docs/tb_expert_training_2026_10.md`):
 *
 *   * 实测 (probe, d_model=1710): 一个 TB 专家的 **90.4% 参数是注意力**, 而这条支路
 *     在初始化时**功能上是死的** —— `softmax(z)` 是**全局**归一 (`util.hpp:465` 对整张
 *     `d_k×d_k` 张量求和), 于是 `Σ_ij z_ij = 1` ⇒ 每行只有 `1/d_k` 的质量 ⇒
 *     单头输出 ∝ `|v|/d_k`。实测量级: `|x|=11.53, |attn_out|=0.017, |ffn_out|=8.16`,
 *     **注意力只占块输出方差的 1.45e-06**, 而且换局面时它几乎不变 (近似常数偏置)。
 *   * 也就是说 "52.4 M 参数的 Transformer 专家" 实际是
 *     **恒等残差 + 一个 360 宽的 GELU FFN (~1.2 M 有效参数) + 一个常数**。
 *   * 代价却全是它付的: 一个 BC 更新 TB **1.374 s** vs MLP **0.050 s** (27.5×,
 *     batch=32/lr=0.002 实测), 而**学到的 CE 曲线两者同量级** —— 见
 *     `train_bc --agent=ppo|ppo-mlp` 的受控 A/B (训练 CE 3.649->2.046 vs 3.662->2.068)。
 *
 * 所以这一支 = "把那条死支路删掉, 只留一个廉价非线性":
 *   `Layer<Gelu>` 专家 (d -> d 单层 FC + GELU, 复用 `ExpertFactory<Layer<Fn>>`,
 *   **不需要**新写专家类), 每个专家 `d²+d = 2,925,811` 参数, E=4/top-1 ⇒ MoE 11.7 M
 *   (vs TB 的 51.75 M, **4.4× 小**), 每专家前向 FLOPs 2.92 M (vs TB 35.3 M, **12× 小**)。
 * 为什么不是"直接换掉 TB 专家": 本工程的约定是"加一支不一定连坐另一支" ——
 * TB 那一支的存量权重、界面条目、所有实测读数都还在, 这一支**只多了一个枚举值**,
 * 走同一条 `makeMoeLayer` 工厂 (ppo.cpp), 所以两者的搜索/训练/存盘/诊断代码逐行相同。
 * 它目前**只接到库与工具**(`train_bc --agent=ppo-layer` / `train_ppo --backbone=layer` /
 * `bench_agent_arena --backbone-ppo=layer`), 界面条目等有了读数再决定 (加界面 agent 要动
 * 十几个构造点, 不该和"验证结构假设"混在一轮里)。
 */
constexpr int PPO_MOE_LAYER_EXPERTS = 4;
constexpr int PPO_MOE_LAYER_TOPK    = 1;
using PPOLayerExpert = Layer<Gelu>;

/*
 * ================================================================
 *  [2026-10] 第四种骨干: **真正的序列 Transformer** (`SeqExperts`)
 * ================================================================
 * 前三支的专家都是"向量进 / 向量出"的层, 其中 `TransformerBlock` 那条(TB 专家)在
 * 结构上**不是 attention** (单向量 ⇒ 没有 token 轴; `softmax` 还是全局归一 ⇒ 输出被
 * 压掉 1/d_k)。本支用 `RL::SeqTransformerExpert` 换成标准 Pre-LN Transformer 编码器:
 *   * 状态按**格子**切 token (1710 = 90 格 × 19 平面 ⇒ T=90, featDim=19);
 *   * 可学的位置嵌入 (没有它棋盘就是无序的格子袋);
 *   * `scores = Q Kᵀ/√d_k` 是 (T×T), **按 key 轴逐行 softmax**, `O = P V`;
 *   * `Blocks` 层 Pre-LN + 残差 + GELU FFN;
 *   * 逐格输出投影回 19 维 → 散回 1710 (满足 MoE"输入输出同维"的契约)。
 * 实现与验证细节见 `src/rl/seq_transformer.hpp` 顶部; 实测读数见
 * `chinesechess/docs/tb_expert_training_2026_10.md` §10。
 *
 * **为什么 dIn 必须能被 PPO_SEQ_LEN 整除**: 这个 token 化是按格子的, 而本工程的编码是
 * "平面优先" (`state[plane*CELLS + cell]`) ⇒ dIn = 平面数 × 90。PPO 的 STATE_DIM = 1710
 * 正好是 19×90 ✓。SAC/DQN 那条 1263 = 17×90+3 的编码**不满足** (3 个规则上下文是额外
 * 追加的标量), 所以这一支目前只接 PPO —— 构造时会对不整除的维数**响亮失败**, 不静默降级。
 */
constexpr int PPO_SEQ_LEN    = 90;   /* = ChessState::CELLS: 每格一个 token */
constexpr int PPO_SEQ_HEADS  = 4;
constexpr int PPO_SEQ_BLOCKS = 2;
constexpr int PPO_MOE_SEQ_EXPERTS = 4;
constexpr int PPO_MOE_SEQ_TOPK    = 1;
using PPOSeqExpert = SeqTransformerExpert<PPO_SEQ_LEN, PPO_SEQ_HEADS, PPO_SEQ_BLOCKS>;

/*
 * ================================================================
 *  [2026-12] 循环深度骨干 (`SeqLoop`): **1 个块, 应用 loopK 次** (权重共享)
 * ================================================================
 * 背景与全部读数: `chinesechess/docs/loop_transformer_agent_2026_12.md`。
 *
 * 这一支存在的意义是 **A0/A1/A2 三臂里的 A2**: 与现役 `SeqExperts` (A1 = 2 块堆叠)
 * **同算力、半参数**, 与 `SeqPlain` (A0 = 1 块一遍) 相比**同参数、双算力**。
 * 于是"循环 vs 堆叠"、"循环 vs 不循环"两组单变量对照都能用同一个骨干回答。
 *
 * 为什么是 1 个块 (而不是把现役的 2 块再循环一遍): 后者 (A3 = 2 块 × 2 次)
 * 每模拟前向 ×2, 且 parametric 上与 A1 完全相同 (参数逐位相同) —— 它只在
 * "每步内计算深度"这一个维度上变, 适合放到**权重标记**已经就位之后当第二步。
 * 见文档 §3.2 的臂表; A3 的那条路径在类层面同样可用 (enableLoop 对任意 Blocks 生效),
 * 只是本轮没有为它加骨干枚举。
 *
 * ⚠ 权重格式带 `#LOOP:<k>` 自描述标记 (k>1 时写); 与堆叠权重**互不通用**, 载入错配
 *   会**响亮失败** (参数量守卫看不见循环 — 见 seq_transformer.hpp 的 read/failLoop)。
 * ⚠ 这一支目前只接 PPO 与工具 (train_bc / train_ppo / arena), 界面条目 etc.
 *   照本工程惯例等读数出来再决定 (见 ppo.h 里 LayerExperts 那段原话)。
 */
constexpr int PPO_SEQ_LOOP_BLOCKS = 1;   /* A2: 单块; 循环次数由构造参数 loopK 给 */
using PPOSeqLoopExpert = SeqTransformerExpert<PPO_SEQ_LEN, PPO_SEQ_HEADS, PPO_SEQ_LOOP_BLOCKS>;

/*
 * ================================================================
 *  [2026-10 第三轮] 第五种骨干: **conv2d + ResNet 专家** (`ConvExperts`)
 * ================================================================
 *  前四支的专家都在"向量"上做文章 (TB/MLP/Layer 是单向量, seq 是按格切 token),
 *  而这一支把状态**当成图像**看: `1710 = 19 通道 x 10 行 x 9 列`
 *  (`state[plane*90 + cell]`, `cell = x*9 + y`, 数据本来就是行主序 ⇒ 零拷贝重排)。
 *  结构: `Conv(23->C,3x3)+Tanh` → `Blocks x [Conv(C->C,3x3)+Tanh+残差]` →
 *  `Conv 1x1(C->19)` → 展平回 1710。19 个通道之外还拼了 4 个**坐标/区域通道**
 *  (行 ramp / 列 ramp / 河界 / 九宫, 零参数) —— 纯平移等变在象棋上是**部分错误**的
 *  假设 (兵的过河、九宫), 见 `chinesechess/docs/conv_resnet_moe_analysis.md` §6.1。
 *
 *  实现与验证细节见 `src/rl/conv_resnet.hpp` 顶部; 实测与棋力读数见
 *  `chinesechess/docs/conv_resnet_agent_2026_10.md`。
 *
 *  为什么保留 MoE (那份分析文档 §5 建议"先别上 MoE"): 这是**用户口径** ——
 *  "接入 ppo + mcts + alphazero + moe 实现新的 agent"。文档当时的理由是
 *  "conv 之后参数变得极便宜、而算力成为瓶颈, MoE 解决的是不缺的问题";
 *  本支按口径实现, 并把那份担心变成**可测的读数** (E=4/top-1 下每步的墙钟与
 *  BC 保真度, 与不带 MoE 的同结构对照 —— 见文档的 §A/B)。
 */
constexpr int PPO_CONV_CHANNELS = 32;   /* 主干通道数 (expertHidden 的语义) */
constexpr int PPO_CONV_BLOCKS   = 4;    /* 残差块数 (编译期, 与 conv_resnet.hpp 一致) */
constexpr int PPO_MOE_CONV_EXPERTS = 4;
constexpr int PPO_MOE_CONV_TOPK    = 1;
using PPOConvExpert = ConvResNetExpert;

/*
 * Simplified PPO for AlphaZero-style Chinese Chess.
 *
 * 骨干 (2026-09 第二次改版): **专家从 MlpExpert 换成 TransformerBlock**。
 *   旧: SparseMoE<MlpExpert, 8, 2>                  (便宜的 MLP 专家, 容量小)
 *   新: SparseMoE<TransformerBlock<16,360>, 8, 2>   (与 SAC+AZ 那条骨干同一族)
 * 第一次改版是"稠密 MOE<8,4> -> 稀疏路由" (下面那段注释), 那件事没有回退。
 *
 *   actorP  : state -> SparseMoE(E=4, top-1, 专家 = TB<16,360>) -> Tanh(h) -> Softmax(actionDim)
 *   critic  : state -> SparseMoE(E=4, top-1, 专家 = TB<16,360>) -> Tanh(h) -> Linear(1)
 *   (E/top-k 在 2026-10 先按用户口径从 4/1 提到 8/2, 同月又按用户口径**降回 4/1**
 *    —— 两笔账都留在文件顶部那段注释里, 不要只留一半。)
 *
 * 为什么换专家类型: MlpExpert 的容量被它的隐层宽度锁死 (2·d·h ≈ 0.18 M MAC/专家), 而
 * TransformerBlock 专家带完整的注意力 + FFN (4·d² + 2·d·d_ff ≈ 9.3 M MAC/专家) ——
 * 参数量 2.15 M -> 38.0 M (**17.7×**, E=4/top-1 口径), 这是"专家"这个词在本工程里
 * 第一次真的代表容量。
 *
 * 代价 (实测: 单网络, d=1440/h=64/头=8100, MSVC Release + AVX2;
 *       复现脚本 .r1build/bench_ppo_expert.cpp):
 *
 *   配置                        参数量     前向       前向+反向    每层四份缓冲
 *   MlpExpert        E=8 top-2   2.15 M   0.139 ms    1.94 ms      34 MB
 *   TB<16,360>       E=4 top-1  38.0  M   3.59  ms   32.1  ms     608 MB
 *   TB<16,360>       E=8 top-2  75.3  M   6.24  ms   41.0  ms    1205 MB
 *
 * 这张表就是"E/top-k 各买什么"的全部依据 —— **两笔账必须分开记**:
 *   1. **内存** ∝ E: `withGrad=true` 时每个全连接张量有 w/g/v/m **四份** (见
 *      rl/layer.h 的 iFcLayer 构造函数), 于是每个网络的四份缓冲从 608 MB 涨到
 *      1205 MB。而 PPO 这条**没有共享骨干** —— actor 与 critic 各背一套完整专家
 *      (SAC 那两支是共享骨干 + 三头) ⇒ 峰值内存约是表里那个数的**两倍**。
 *   2. **算力** ∝ k, 与 E 无关: top-k 直接乘在每模拟的前向上 (3.59 -> 6.24 ms,
 *      1.74×)。而"模拟次数"是本工程**唯一测出过棋力**的杠杆 (40/64/120 模拟 ->
 *      42.2% / 50.0% / 62.5%), 所以 k 那一半是拿唯一有效的旋钮去换容量 —— 界面上
 *      必须把预算按实测重算 (chessboard.cpp 的 PPO_SIMS), 不能当它免费。
 *
 * 历史上这两个数已经来回切过三次, 每次的代价都是同一笔 (存量权重作废 + 重训):
 *   8/2 -> 4/1 (E=8/top-2 的 actor+critic ≈ 2.4 GB, 不可用)
 *   4/1 -> 8/2 (2026-10 第一次用户口径)
 *   8/2 -> 4/1 (**2026-10 第二次用户口径, 当前生效**) —— 那批
 *   `weights/ppomcts_agent.dat_actor/_critic` (实测 529.7 MB / 527.0 MB) 随之作废,
 *   `Net::load` 的参数量守卫会**明确拒绝**它们 (不是静默错读 —— 那正是守卫存在的理由),
 *   所以这一支必须**从随机初始化重训**。
 * 要再切回"容量优先", 改的仍然只有文件顶部 PPO_MOE_EXPERTS / PPO_MOE_TOPK 两个常量。
 *
 * 第一次改版 (稠密 MOE -> 稀疏路由, 未回退): 稠密的 MOE 会把**全部**专家都算一遍
 * 再做门控加权和, 于是"专家数"直接乘在算力上 —— 那是稠密混合, 不是 MoE 的卖点。
 * 稀疏版只算门控选中的 top-k 个:
 *   参数量 ~ E×(每个专家)   算力 ~ k×(每个专家)      ← 算力与 E 无关
 * 实测 (chinesechess/docs/agents_design.md §11.4): 28.7 M 参数下 42.0 -> 10.4 ms/模拟 (4.1×)。
 *
 * 两个必须配套的东西 —— 缺任何一个, 稀疏 MoE 都学不起来:
 *
 *   1. scaleLayerInit(): 输入维数从 90 涨到上千之后, iFcLayer 默认的 U(-1,1)
 *      初始化会让 pre-activation 的标准差达到 sqrt(d/3) ≈ 22 (d=1440), Tanh 一上来
 *      就饱和、梯度接近 0, 网络基本不动。普通层按 1/sqrt(fan_in) 重缩一遍把标准差拉回
 *      ~0.6; 专家的权重由 SparseMoE 的构造函数自己用 scaleExpertInit 缩过了。
 *
 *   2. 负载均衡辅助损失 (moeAuxCoef): 没有它, softmax 的反向会把"没被选中"的专家的
 *      门控概率继续压低, 路由几轮之内就坍缩到少数专家、其余永远不训练。见
 *      sparse_moe.hpp 的 addAuxGradient() 与 test_sparse_moe 的有限差分验证。
 *
 * 全连接头 / 损失函数的学习部分与原来一致 (无 clip、无 KL 惩罚、无 actorQ):
 *   Policy loss: cross-entropy(actor(state) || MCTS 目标分布)
 *   Value loss:  MSE(critic(state), 回报)
 */
class PPO
{
public:
    /* 稀疏 MoE 骨干的结构。模板参数必须编译期确定, 所以做成常量而不是运行时成员
       (真正的取值在文件顶部: PPO_MOE_* —— 这里只是给上层留的稳定别名)。 */
    static constexpr int MOE_EXPERTS  = PPO_MOE_EXPERTS;
    static constexpr int MOE_TOPK     = PPO_MOE_TOPK;
    static constexpr int MOE_TB_HEADS = PPO_MOE_TB_HEADS;
    static constexpr int MOE_TB_DFF   = PPO_MOE_TB_DFF;
    /* MLP 专家那一套的别名 (E=8 / top-2) */
    static constexpr int MOE_MLP_EXPERTS = PPO_MOE_MLP_EXPERTS;
    static constexpr int MOE_MLP_TOPK    = PPO_MOE_MLP_TOPK;
    /* 廉价专家那一套的别名 (Layer<Gelu>, E=4 / top-1) */
    static constexpr int MOE_LAYER_EXPERTS = PPO_MOE_LAYER_EXPERTS;
    static constexpr int MOE_LAYER_TOPK    = PPO_MOE_LAYER_TOPK;
    /* 序列 Transformer 那一套的别名 (E=4 / top-1; token 宽度 = expertHidden) */
    static constexpr int MOE_SEQ_EXPERTS = PPO_MOE_SEQ_EXPERTS;
    static constexpr int MOE_SEQ_TOPK    = PPO_MOE_SEQ_TOPK;
    static constexpr int SEQ_LEN         = PPO_SEQ_LEN;
    static constexpr int SEQ_HEADS       = PPO_SEQ_HEADS;
    static constexpr int SEQ_BLOCKS      = PPO_SEQ_BLOCKS;
    /* conv2d+ResNet 那一套的别名 (E=4 / top-1; 通道数 = expertHidden, 块数 = 编译期) */
    static constexpr int MOE_CONV_EXPERTS = PPO_MOE_CONV_EXPERTS;
    static constexpr int MOE_CONV_TOPK    = PPO_MOE_CONV_TOPK;
    static constexpr int CONV_CHANNELS    = PPO_CONV_CHANNELS;
    static constexpr int CONV_BLOCKS      = PPO_CONV_BLOCKS;

    /*
     * ---- 骨干选择 (本工程的扩展, 2026-09; 第三支 2026-10) ----
     * 上游 snakeAI 只有一种编译期骨干 (PPOExpert), 而"MLP 专家"这条配置在本工程里
     * 已经被 SACAZAgent 用作对照骨干 (见它的 Backbone::SparseMoeMlp)。把它做成
     * **构造参数**之后, 同一个 PPO 实现 (搜索、训练、存盘、诊断全部共用) 就能带几种
     * 专家, 而不必复制一份 rl/ppo.cpp —— 复制才是真正的风险 (三份拷贝迟早漂移,
     * 见 expert.hpp 顶部的教训)。
     *
     * 几种骨干的**结构差异只有 MoE 层里的专家类型与 (E, top-k)**; 其余层
     * (Tanh(h) / Softmax / Linear 头)、损失、优化器、权重格式全部相同。
     * 权重文件带结构指纹 (张量元素总数 == paramCount()), 所以不同骨干的检查点
     * **互相拒绝载入**而不是静默串权重。
     */
    enum class Backbone {
        TbExperts = 0,   /* TransformerBlock<15,360,HonorHeads> 专家, E=4 top-1 (现役) */
        MlpExperts,      /* MlpExpert 专家, E=8 top-2 (便宜 ~25x, 容量小 ~21x) */
        LayerExperts,    /* Layer<Gelu> 专家 (无 MHA), E=4 top-1 —— 见文件顶部那一节 */
        SeqExperts,      /* SeqTransformerExpert: **真正的**序列 Transformer, E=4 top-1 */
        ConvExperts,     /* [2026-10 第三轮] ConvResNetExpert: 棋盘图像 + 卷积残差, E=4 top-1 */
        /*
           [2026-10-17 用户口径] (用户: "使用单独类实现 PPO + MCTS + ConvResNet agent,
           不使用 MOE, ConvResNet 加深网络, 代替 chess 程序现有 ConvResNetExpert 对应的 agent")
           **无 MoE 的深卷积主干**: 整条 `ConvResNetExpert` 直接当**一层**用 (它本来就是
           `iLayer`), 前面没有门控、没有专家集合、也没有负载均衡 —— 于是
           ① 算力 = 一个网络(不是 k 个专家), ② 参数不再被 E 倍放大,
           ③ 深度由 `convBlocks` 决定 (`PPO_CONV_DENSE_BLOCKS` = 6, 比 ConvExperts 的 4 更深),
           ④ 空间归纳偏置**只有一份**, 不存在"每个专家各学一套空间特征"的分裂。
           旁证: 本仓库 2026-10-16 的 E=1 vs E=4 消融 (`bench_gate_moe --experts=1|4`)
           在同等前向算力下 4 个专家**没有**降低误差 (XOR 任务上反而更差约 30%)。
        */
        ConvDense,
        /*
           [2026-10-17] **conv+ResNet 提特征 -> 序列 Transformer**: 用户问
           "使用 conv+resnet 提取特征再传给 seq transformer 专家是否会更好"。
           实现上**不写新的复合层**: `Net` 本身就是一条链, 于是这条骨干 = 链里先后放
           两个**已验证的层** ——
             ① `ConvResNetExpert` (23 通道图像 -> 19x90 特征, C 通道, convBlocks 个残差块);
             ② `PPOSeqExpert` (把 1710 看成 90 个 token x 19 维, 做多头注意力)。
           好处: 前向/反向/稀疏头/权重读写/copyTo/参数统计**全部复用**既有实现,
           不需要一个新的 iLayer 子类 (复合层最容易在 backward 链式那一步出错)。
           它与 `ConvDense` 的差别**只有一个变量**: 多了一段注意力 —— 这正是要 A/B 的那件事。
        */
        ConvThenSeq,
        /*
           [2026-10 第五轮 用户口径] **序列 Transformer 提特征 -> 全局摘要适配 -> 稀疏 MoE
           (MLP 专家)**。用户: "整理以上方法实现新的 agent, 实现全新的 Transformer 适配
           方案, MLP 专家也同样适配优化"。

           链 (actor/critic 各一份):
             ① `PPOSeqExpert`      : 90 token x 19 维, 输出逐格 19 维特征 (1710);
             ② `SeqSummaryAdapter` : **本次的新适配方案** —— 逐平面均值/最大值 (38 维) 经
                                     小投影变成逐平面偏置, 广播回每个格子 (FiLM 式全局
                                     摘要混入 token 特征, 1710 进 1710 出);
             ③ `SparseMoE<MlpExpert, 8, 2>` : router 与 MLP 专家都吃到"token 特征 +
                                     摘要"; 专家宽度 = expertHidden, token 宽度 = seqTokDim;
             ④ `Tanh` + 输出头 (actor Softmax / critic Linear) 与其它骨干逐字相同。

           为什么可加"少量全局摘要"而不破坏契约: 摘要是 x 的确定函数, 混回 x 的同一块
           缓冲里 ⇒ 链仍是单进单出 (见 rl/seq_adapter.hpp 顶部)。它花的参数只有
           19*(2*19) + 19 = 741 个/网, 算力 O(1710) —— 与 9.67 M MAC 的 trunk 相比可忽略。

           ⚠ 与既有骨干的权重**互不通用** (层类型序列指纹 + 参数量都不同, `Net::load`
             会明确拒绝); 权重前缀必须另起一个。
           ⚠ 摘要层依赖"状态是平面优先的 19 x 90": dIn 必须是 90 的整数倍, 否则构造期
             **响亮 abort**。SAC/DQN 的 1263 维编码不满足, 所以本骨干只接 PPO。
           ⚠ 它**没有** token 级路由 (每格各选专家): 那是另一个架构 (见评估文档);
             本骨干仍是"每个局面选一次 top-k 专家"。
           ⚠ `seqTokDim` 与 `expertHidden` 是两个旋钮 (默认都 64): 前者只改 trunk 的
             token 宽度, 后者只改 MLP 专家隐层 —— 想单独 A/B 时不会再互相拖。
        */
        SeqThenMlpExperts,
        /*
           [2026-10 第五轮 用户口径] **token 级 MoE**: 用户 "按设计实现新的 agent"
           (设计文档 `rlcore/docs/token_moe_design.md`, 实现 `rl/token_moe.hpp`)。

           与上面 SeqThenMlpExperts 的差别**只有 FFN 的路由粒度**:
             ① token 级骨干 (本枚举): seq trunk 的每个 block 里, 共享 FFN
                (`ffnUp/ffnDown`) 被换成 **每个 token 各自 top-k 路由**的 E 个小 FFN
                (`g+bias` 选 k 个, `g` 加权输出);
             ② 棋盘级骨干 (SeqThenMlpExperts): 整局面的 1710 维向量选**一次** top-k 专家。
           拿掉共享 FFN 之后, router 天然吃到"token 隐表示 + 少量全局摘要" ——
           trunk 内部的注意力已经把全局信息混进每个 token, 不再需要额外摘要层。

           默认形态: E=4, K=1, **只在最后一层 block 上开** (最后一层贴近输出头, 影响最直接;
           同时把算力/参数量控制在"与共享 FFN 同量级"), loss-free 偏置均衡开, 辅助损失 0。
           这些旋钮都在构造参数里 (见下), 关闭时与 SeqExperts 逐位相同。

           ⚠ 与既有骨干权重**互不通用**, 前缀必须另起 (`weights/ppomcts_tokmoe_agent.dat`)。
        */
        SeqTokenMoe,
        /*
           ================================================================
           [2026-10 第五轮 · 下一步实验] **单 trunk + 共享 FFN, 无任何路由**

           为什么需要它 (这是 token MoE 那条线一直缺的**对照臂**):
             现有的每个对照都换掉了不止一个变量 ——
               * `SeqExperts`  = 4 个完整 seq trunk 的**棋盘级** MoE (参数 ×4,
                                 每个局面只选 1 个 ⇒ 有效参数 ≈ 1 个);
               * `SeqTokenMoe` = 1 个 trunk, 但最后一层的 FFN 被换成 E 个专家
                                 (算力 ≈ 1 个 FFN, **参数 ×E**);
               * `SeqPlain`(本枚举) = 1 个 trunk, FFN **就是那一个共享的**
                                 (算力 ≈ 1 个 FFN, 参数 ×1)。
           于是 `SeqPlain` vs `SeqTokenMoe` 才是**"每格路由 vs 不路由"的单变量对照**
           (算力相同、参数不同 —— 路由买到的是容量), 而 `SeqPlain` vs `SeqExperts`
           是"有没有棋盘级路由"的对照。chinesechess/docs/token_moe_agent_2026_10.md §6.2 第 3 条
           一直欠的就是这一支。

           实现上它极薄: 链里只放**一层** `PPOSeqExpert` —— 它本身就是"序列 Transformer
           + 共享 FFN", 与 `ConvDense` 把 `ConvResNetExpert` 直接当一层是同一种做法。
           骨架/参数/读写/优化器全部复用既有实现, 所以它**没有**新的数值路径。
           ⚠ 与其它序列骨干**权重互不通用** (参数量/层类型指纹不同, `Net::load` 会拒)。
        */
        SeqPlain,
        /*
           ================================================================
           [2026-11 O17 用户口径] **actor/critic 共享 trunk 的 token-MoE**
           ================================================================
           用户: "使用新的 c++ 类实现 PPO actor/critic 共享 trunk, 然后接入完整的思维链"。

           这一支的**骨干与 `SeqTokenMoe` 逐层相同** (同一个 `PPOSeqExpert`,
           同样的 E/K/lastOnly 旋钮, 同样的 loss-free 偏置均衡), 唯一的差别是
           **头怎么接**:
              分离 (所有既有骨干): [骨干] -> Tanh -> 策略头   +   [骨干] -> Tanh -> 价值头
              共享 (本枚举)      : [骨干] -> Tanh -> {策略头, 价值头}
           于是"共享 vs 分离"是**单变量对照** —— 这也正是它必须落在 token-MoE 上的理由
           (那一支同时开着完整思维链档位, 见 `ChessBoard::applyCotProfile`)。

           为什么不是"再给 PPO 加一个 bool 成员": 共享不是"多建一根指针", 它改变了
           **前向/反向/优化器/存盘**四件事的口径 (骨干一次前向喂两个头; 两份损失在骨干上
           相加后只反向一次; 骨干只被优化器更新一次; `_critic` 文件里不再有骨干)。
           这四件事被收进新类 `RL::SharedTrunkNet` (rl/shared_trunk.hpp), 本枚举只是
           "按它建网"的开关。

           ⚠ 权重与所有既有骨干**互不通用** (参数量少一份骨干 ⇒ `Net::load` 会拒);
             权重前缀也另起 (`weights/ppomcts_tokmoe_shared_agent.dat_*`)。
           ⚠ 判据 (计划 §5 O17): 参数量 ≈ 分离口径的 1/2、**每模拟骨干前向 2 -> 1**
             (由 `SharedTrunkNet::trunkForwards` 与 agent 的计数器读出来)。
           ================================================================
        */
        SeqTokenMoeShared,
        /*
           ================================================================
           [2026-12] **循环深度骨干** (`SeqLoop`): 1 个块应用 loopK 次 (权重共享)。
           ================================================================
           用户口径: "分析使用 loop transformer 实现 agent 的可行性" +
           "按照方案实现 agent" (`chinesechess/docs/loop_transformer_agent_2026_12.md`)。
           设计要点 (见文档 §3.2 / §4.3):
             * 与 `SeqExperts` (2 块堆叠) **同算力、半参数** —— "循环 vs 堆叠"单变量对照;
             * 与 `SeqPlain` (1 块一遍) **同参数、双算力** —— "循环 vs 不循环"单变量对照;
             * `loopK` 是**运行时**参数 (不是模板参数): 同一条网可以 K=2/K=4 载入同一
               权重文件之外的东西没有 —— 而 K 改变前向语义 ⇒ 权重带 `#LOOP:<k>` 标记。
           ⚠ 循环**不改变参数量** (权重共享), 而 `Net::load` 的结构指纹只比参数量与
             层类型序列 ⇒ 它与堆叠权重文件"看起来"完全兼容。防呆靠 `#LOOP:` 标记 +
             `SeqTransformerExpert::read` 的响亮失败 (本工程 POS2D / #TOKMOE 同型).
           ⚠ 与 token-MoE 互斥 (两者都改 block 的 FFN 口径; 一轮只变一个变量).
        */
        SeqLoop
    };
    static const char *backboneName(Backbone b);
    /* 骨干名 (供工具/测试做参数与文件名用; 与界面显示名分开) */
    static const char *backboneKey(Backbone b);
    /* 解析 `tb` / `mlp` / `layer` (大小写不敏感); 失败返回 false 且不改 out */
    static bool parseBackbone(const char *s, Backbone &out);

    /*
       ================================================================
        [2026-11 O17] 头的接法 (计划 §5 判据 ①: 默认 Separate)
       ================================================================
        `Heads::Shared` 目前只有 `Backbone::SeqTokenMoeShared` 一个载体 —— 因为"共享
        哪一段"必须先有一段可共享的 trunk (token-MoE 的 seq trunk 是最自然的那个)。
        把它做成独立枚举而不是 bool 参数, 是为了让"接法"与"骨干"在读数里分开:
        自检面板/测试可以分别报"骨干是什么"与"头怎么接"。
       ================================================================
    */
    enum class Heads { Separate = 0, Shared };
    static Heads headsOf(Backbone b);
    static const char *headsName(Heads h);
    /* ConvDense 的默认深度 (残差块数): 比 ConvExperts 的 4 深, 见上面那段口径 */
    static constexpr int PPO_CONV_DENSE_BLOCKS = 6;

    PPO(){}
    explicit PPO(int stateDim, int hiddenDim, int actionDim,
                 /* 只有 MlpExpert 专家用它; TransformerBlock 专家的 FFN 宽度由
                    PPO_MOE_TB_DFF 决定, 这个参数被忽略 (签名保持不变, 免得改一圈调用方) */
                 int expertHidden = 64,
                 float moeAuxCoef = 0.1f,
                 /* false = 只推理 (不分配 g/v/m 梯度缓冲, 内存与构造时间约 1/4)。
                    多线程分身训练的 worker 用这个形态 —— 它们只做搜索不做反向。 */
                 bool withGrad = true,
                 /* 骨干 (见上面的 Backbone)。**默认值 = 现役的 TB 专家**, 所以所有
                    既有调用方 (agent / 测试 / bench / train_ppo) 行为逐位不变。 */
                 Backbone backbone = Backbone::SeqExperts,   /* 2026-12: SeqTransformer 取代 TransformerBlock 作默认专家 */
                 /*
                    [2026-10-17] **只对 Backbone::ConvDense 生效**的两个旋钮:
                      convBlocks      : 残差块数 (0 = PPO_CONV_DENSE_BLOCKS);
                      convCoordPlanes : 是否拼 4 个零参数坐标/区域通道 (行 ramp / 列 ramp /
                                        河界 / 九宫)。默认 true = 与 ConvExperts 同口径;
                                        设 false 就得到 19 通道那一档 —— 这是
                                        `chinesechess/docs/conv_resnet_moe_analysis.md` §6.1 那条
                                        "坐标平面必须加" 假设**唯一**的消融入口。
                    两个参数都**不改变既有骨干的行为** (其它骨干根本不读它们)。
                 */
                 int convBlocks = 0,
                 bool convCoordPlanes = true,
                 /*
                    [2026-10 第五轮] **只对 Backbone::SeqThenMlpExperts 生效**的两个旋钮:
                      seqTokDim   : seq trunk 的 token 宽度 (0 = 用 expertHidden)。它只影响
                                    trunk 里每个 Linear 的形状, 与 MLP 专家隐层解耦 ——
                                    "全新的 Transformer 适配方案"的第一步就是把这个量
                                    从 expertHidden 里拆出来 (以前两者共用一个数, A/B 时
                                    会一起变)。
                      seqAdaptive : 是否在 trunk 之后、MoE 之前插入 `SeqSummaryAdapter`
                                    (token 特征 + 全局摘要)。true = 本骨干的设计形态;
                                    false = **对照臂** (纯 seq -> MoE), 用于
                                    "摘要适配到底值不值" 的单变量 A/B。
                    两个参数都**不改变既有骨干的行为** (其它骨干根本不读它们)。
                 */
                 int seqTokDim = 0,
                 bool seqAdaptive = true,
                 /*
                    [2026-10 第五轮] **只对 Backbone::SeqTokenMoe 生效**的四个旋钮:
                      tokenMoeE        : 每层专家数 (默认 4);
                      tokenMoeK        : 每 token 选几个 (默认 1; 必须 1<=K<=E);
                      tokenMoeLastOnly : true = 只替换最后一层 block 的 FFN (默认),
                                         false = 每一层都替换 (参数/算力 ×blocks);
                      tokenMoeAuxCoef  : Switch 式辅助负载损失系数 (默认 0 = 只走
                                         loss-free 偏置这一条路, 见设计文档 §6)。
                    四个参数都**不改变既有骨干的行为** (其它骨干根本不读它们); E/K 非法时
                    构造期**响亮 abort**, 不会静默退化成"没有 MoE"。
                 */
                 int tokenMoeE = 4,
                 int tokenMoeK = 1,
                 bool tokenMoeLastOnly = true,
                 float tokenMoeAuxCoef = 0.0f,
                 /*
                    ================================================================
                    [2026-11 C4/C5] **只对共享 trunk 口径生效**的两个头 (默认都关)
                    ================================================================
                    用户口径 (计划 §4 C4/C5, 前置是 O17 的共享 trunk):
                      C4 分层动作分解 π(from)·π(to|from) —— 需要一个独立的 from 头,
                         它必须与策略/价值头**吃同一个 h** (共享口径才有);
                      C5 中间"思考"头驱动搜索控制 —— 同一次前向里的小头, 输出只当
                         **控制信号** (候选带宽 / 复核门槛), 不进主损失的目标。

                    两个参数都**不改变任何既有骨干的行为** (Separate 口径下根本读不到
                    它们; 共享口径下默认 false ⇒ 与只做 O17 时的网逐位相同)。
                    ⚠ `hierPolicy` 会改变**参数与权重格式** (多一个 from 头) ⇒ 打开之后
                      存量权重载不进这一支 (参数量守卫会拒), 必须重训。
                    ================================================================
                 */
                 bool hierPolicy = false,
                 bool thinkingHead = false,
                 /*
                    [2026-11 M2c] 有界 critic 头 (Tanh 输出层)。**必须在构造时给**:
                    它决定建网时最后一层用 `Layer<Tanh>` 还是 `Layer<Linear>`,
                    构造完再设成员不会改变已经建好的层 (那才是静默 no-op)。
                    默认 false ⇒ 与改动前逐位相同。
                 */
                 bool boundedCriticHead = false,
                 /*
                    ================================================================
                    [2026-12] **只对 Backbone::SeqLoop 生效**的循环深度。
                    ================================================================
                    1 个块应用 loopK 次 (权重共享)。必须 >= 1 (本支要求显式给; 0 会
                    **响亮 abort**, 不静默退化成"没有循环" —— 那样与 SeqPlain 的
                    读数会混在一起而看不出是哪一支)。其它骨干根本不读它, 默认 0
                    ⇒ 所有既有调用方逐位不变。
                    ================================================================
                 */
                 int loopK = 0,
                 /*
                    [2026-12-18 §T5] 建"对手决策预测"辅助头 (hidden → actionDim 一层)。
                    ⚠ 必须在**构造时**给: 构造完再设成员不会把层建出来 (静默 no-op)。
                    默认 false ⇒ 与改动前逐位相同。
                 */
                 bool auxOppHead = false,
                 /* [2026-12-18 §T5] 另两个辅助头（同样必须构造时给; 默认 false ⇒ 逐位不变） */
                 bool auxEvalHead = false,
                 bool auxDangerHead = false,
                 /* [2026-12-19 §T2] 终局势能预测头 */
                 bool auxTermEvalHead = false,
                 /* [2026-12-19 §T3/§T5] 战术事件头 (h→4) / 终局方式头 (h→5) */
                 bool auxTacticsHead = false,
                 bool auxEndHead = false,
                 /*
                    [2026-12-20 R14] conv 骨干的**空间注意力**（每专家 +19 参数）。
                    `-1` = 不指定 ⇒ 沿用进程级环境变量 `CHESS_CONV_SPATIAL_ATTN`（旧行为，
                    所有既有调用方逐位不变）；`0` = 强制关；`1` = 强制开。
                    为什么要做成构造参数: 开/关的**参数量指纹不同**，于是"开注意力的 agent"
                    与"不带的 agent"在同一进程里**必须能共存**（否则 conv+注意力 vs conv
                    的配对头对头做不了 —— 那是 §11.3 留下的 R14）。取值在建网期间
                    （`ConvSpatialAttnScope`）压进 override 槽，只作用于这一次建网。
                 */
                 int convSpatialAttn = -1);
    virtual ~PPO(){}

    /*
       ================================================================
       [2026-12-18 §T5] **辅助任务: 站在对方位置思考决策**（默认关）
       ================================================================
       用户口径: "辅助任务（如站在对方位置思考决策）"。

       任务定义（本工程的可落地版本 = **对手决策预测**）:
         输入 = 走子方在 s_t 的骨干特征 h(s_t);
         目标 = **对手**在该轨迹下一步 (s_{t+1}) 的决策分布 π_opp（就是
                `trajectory[t+1].action`, 合法集 = `legalPerStep[t+1]`）;
         损失 = 掩码交叉熵（合法集上 softmax, 与主策略同一条数值路径）。
       为什么是"预测对手的着法"而不是"把同一盘面按对手视角重新编码再喂同一策略头":
         后者需要"棋盘 → 规范视角状态"的重编码通道, 代价高得多; 而且自对弈里两侧本就
         共用同一个 π ⇒ 那件事**已经在发生**了, 它不构成新信号。真正缺的信号是
         "对手会怎么应" —— 这份监督**就在轨迹里**, 不需要任何额外搜索。
       ⚠ 已知的口径噪音（必须写下来, 否则读数会被误读）: 目标 π_opp 是**以 a_t 已发生
         为条件**采到的分布, 而输入 h(s_t) 在 a_t 之前。所以这个任务学的是
         "对手在这个局面下通常怎么应", 不是"对手在任何我走法之后怎么应"。
       ⚠ **推理零成本**: 头只在训练时用; `paramCount()` 不含它（它是独立 `Net`,
         不是 actor/critic 的一部分）⇒ **权重文件格式不变**, 也**不会**被存盘
         (训练用的辅助头, 训完就丢 —— 明确写在这里, 不是"忘了存")。
       ⚠ 默认 `auxOppHead=false` ⇒ 不建这个头, 任何既有路径逐位不变。
       ================================================================
    */
    bool auxOppHeadEnabled() const { return auxOppHead_; }
    bool auxEvalHeadEnabled() const { return auxEvalHead_; }
    bool auxTermEvalHeadEnabled() const { return auxTermEvalHead_; }
    bool auxDangerHeadEnabled() const { return auxDangerHead_; }
    bool auxTacticsHeadEnabled() const { return auxTacticsHead_; }
    bool auxEndHeadEnabled() const { return auxEndHead_; }
    /* 辅助损失的系数 (0 = 完全不用它; 默认 0 ⇒ 与改动前逐位相同) */
    float auxOppCoef = 0.0f;
    float auxEvalCoef = 0.0f;
    float auxTermEvalCoef = 0.0f;   /* [§T2] 终局势能预测 */
    float auxDangerCoef = 0.0f;
    float auxTacticsCoef = 0.0f;    /* [§T3] 对手下一步的战术事件 (4 类) */
    float auxEndCoef = 0.0f;        /* [§T5] 终局方式 (5 类) */
    /*
       [2026-12-19 §T6] **辅助系数的退火因子**（默认 1.0f ⇒ 逐位不变）。
       由 `PPOMCTSAgent::auxCoefScaleEffective()` 按 `totalEpisodes` 线性从 1 退到 0
       并写进这里；`awrLearnFromReplay` 构造辅助目标时把每个 `aux*Coef` 乘上它。
       理由与 §2.3-ter 的 β 退火同源：辅助任务是**前期塑形**（把一个稠密/低噪的任务
       借给共享 h），后期应该交还给主损失 —— 否则它会一直占着 64 维 h 的方向。
       ⚠ 退到 0 时 `BcAuxTargets::any()` 变假 ⇒ 走原来的 `sparsePolicyBackward`
        ⇒ 只剩主任务, 与"没开辅助"逐位相同。
    */
    float auxCoefScale = 1.0f;
    long long auxOppSkipped = 0;   /* 目标没落在合法集里 / 没有 h: 丢弃并计数 */
    long long auxEvalSkipped = 0;
    long long auxTermEvalSkipped = 0;
    long long auxDangerSkipped = 0;
    long long auxTacticsSkipped = 0;
    long long auxEndSkipped = 0;
    /* 辅助头的规模（测试/自检用）: 0 = 没建 */
    long long auxOppParamCount() const { return auxOppHead_ ? auxOpp_.paramCount() : 0; }
    long long auxEvalParamCount() const { return auxEvalHead_ ? auxEval_.paramCount() : 0; }
    long long auxTermEvalParamCount() const { return auxTermEvalHead_ ? auxTermEval_.paramCount() : 0; }
    long long auxDangerParamCount() const { return auxDangerHead_ ? auxDanger_.paramCount() : 0; }
    long long auxTacticsParamCount() const { return auxTacticsHead_ ? auxTactics_.paramCount() : 0; }
    long long auxEndParamCount() const { return auxEndHead_ ? auxEnd_.paramCount() : 0; }
    /* 只读累计读数: 参与了辅助损失的样本数 / Σ辅助损失 (已乘系数) */
    long long auxOppSamples = 0;
    double auxOppLossSum = 0.0;
    long long auxEvalSamples = 0;
    double auxEvalLossSum = 0.0;
    long long auxTermEvalSamples = 0;
    double auxTermEvalLossSum = 0.0;
    long long auxDangerSamples = 0;
    double auxDangerLossSum = 0.0;
    long long auxTacticsSamples = 0;
    double auxTacticsLossSum = 0.0;
    long long auxEndSamples = 0;
    double auxEndLossSum = 0.0;
    /* 本批的辅助样本数 (批边界由 `bcApplyGradients` 复位; 用来决定"要不要动辅助头的优化器") */
    long long auxOppBatchCount = 0;
    long long auxEvalBatchCount = 0;
    long long auxTermEvalBatchCount = 0;
    long long auxDangerBatchCount = 0;
    long long auxTacticsBatchCount = 0;
    long long auxEndBatchCount = 0;

    /* Forward - returns policy (Softmax) probabilities */
    Tensor &action(const Tensor &state);

    /*
        ================================================================
         R1 (2026-09): 只算合法列的策略前向
        ================================================================
        `action(state)` 每次都要把策略头 (64x8100) 整块 2.07 MB 读一遍, 而搜索里
        每个模拟只需要**那几十个合法着法**的概率 —— 而搜索是访存带宽受限的 (P7:
        聚合吞吐在 ~15 GB/s 到顶)。这里改成:
            forwardTrunk (跑到 Tanh(h) 为止) + 只算 idx 那几行的 logits + 在 idx 上 softmax

        语义:**与"action(state) 之后只在 idx 上取子集再归一化"逐元素相等**
        (推导见 rl/layer.h 的 Layer<Softmax>)。所以不需要重训、不动权重格式,
        下游的选点口径也不变。逐元素断言 (容差 1e-6) 在 test_ppomcts 的 R1 一节。

        probs 与 idx 一一对应 (probs[i] = P(idx[i])), 和 ≈ 1。
        返回 false 只表示"idx 为空" (没有任何可算的动作); 头不支持稀疏输出时
        内部自动回退全量前向 (只影响速度, 不影响数值)。
    */
    bool actionMasked(const Tensor &state,
                      const std::vector<int> &idx,
                      std::vector<float> &probs);

    /* Forward - returns scalar value V(s) */
    float value(const Tensor &state);

    /*
       ================================================================
        [2026-11 O17] 共享 trunk 的入口 (只有 `headsOf(backbone) == Shared` 时非空)
       ================================================================
        为什么把这几个函数放在**公开**接口里而不是让调用方直接摸 `sharedTrunk_`:
        搜索侧 (PPOMCTSAgent) 需要的是"一次骨干前向同时给出策略与价值", 那是一个
        **语义** (而不是一张网)。所以这里给的是三个动作:
          * `evalLeafShared`   : 前向一次 -> 合法集上的策略概率 + 价值 (原子操作);
          * `sharedParamCount`: 参数量 (共享口径 = 1 份骨干 + 2 个头);
          * `sharedCounters`  : 前向/反向次数 (判据 ② 的读数来源)。
        分离口径下 `hasSharedTrunk()` 恒假 ⇒ 调用方走原来的两条调用, 一个字节都不变。
       ================================================================ */
    bool hasSharedTrunk() const { return sharedTrunk_ != nullptr; }
    SharedTrunkNet *sharedTrunk() { return sharedTrunk_.get(); }
    const SharedTrunkNet *sharedTrunk() const { return sharedTrunk_.get(); }
    /*
       ================================================================
        [2026-11 C4/C5] 两个开关的**只读**状态 + 思考头的控制信号
       ================================================================
        `hierPolicy` 是**构造期**量 (多一个 from 头 = 网的结构变了), 所以这里只暴露
        只读查询; `thinkingHead` 也是构造期量 (多一个头)。
        思考头的**输出**是运行期量: 一次前向就能拿到两个 (0,1) 的控制信号,
        由 agent 拿去调搜索参数 (候选带宽 / 复核门槛)。不训练它去逼近任何"正确答案",
        而是自监督对齐"本轮目标的归一化熵"与"|价值目标|" —— 见 shared_trunk.hpp 的说明。
       ================================================================ */
    bool hierPolicyEnabled() const { return hierPolicy_; }
    bool thinkingHeadEnabled() const { return thinkingHead_; }
    /* 用**当前 h** 取思考信号 (需要先跑过骨干); 空/失败返回 false */
    bool thinkSignals(std::vector<float> &out);
    /* 最近一次 evalLeafShared 顺手取到的思考信号 (供 agent 直接读) */
    const std::vector<float> &lastThinkSignals() const { return thinkSignals_; }
    /* [C4] 分层归一的读数: 最近一次稀疏前向的"from 边缘"与"to 条件"是否真的分开算了 */
    long long hierForwards() const { return hierForwards_; }
    long long thinkForwards() const { return thinkForwards_; }
    /*
       叶子估值 + 合法集策略: **一次骨干前向**。
       返回 false = 不是共享口径, 或走不了稀疏策略路径 —— 调用方必须回退到
       `actionMasked` + `value` 那两条调用 (**不能**把 probs 当 0 用)。
    */
    bool evalLeafShared(const Tensor &state,
                        const std::vector<int> &legalIdx,
                        std::vector<float> &probs,
                        float &valueOut);
    /* 参数量: 共享口径只算一份骨干 (分离口径 = actorP + critic) */
    long long paramCount() const;

    /* Train on one state: cross-entropy(policy, target) + MSE(value, outcome)
     *   state       : STATE_DIM board encoding
     *   actionTarget: actionDim-dim target distribution (normalized)
     *   valueTarget : +1.0 (win for current player), -1.0 (loss), 0.0 (draw) */
    void trainStep(const Tensor &state,
                   const Tensor &actionTarget,
                   float valueTarget,
                   float lr);

    /* Self-play training: compute discounted returns and train PPO on trajectory
     *   trajectory   : list of (state, action_onehot, reward)。reward 必须是**走子方
     *                  视角**的即时奖励 (与 PPOMCTSAgent::computeReward 同一口径)
     *   finalOutcome : 终局结果, 从**最后一步走子方**的视角:
     *                  +1 胜 / -1 负 / 0 和 (或"回放被截断、没有终局"时给 0)。
     *                  函数内部会做视角逐手翻转 —— 细节见 ppo.cpp 里 learnSelfPlay
     *                  的推导注释。给错视角的话, 训练目标会在一半的样本上整体反号,
     *                  而且不会报任何错。 */
    void learnSelfPlay(std::vector<Step>& trajectory,
                       float finalOutcome,
                       float learningRate,
                       bool applyNow = true);

    /*
       ================================================================
       [2026-12 在线路径的策略方向] `advantagePolicy` —— 用**回报**给策略梯度加权
       ================================================================
       现象 (2026-09 就定位、一直没修的一条): GUI 每一手都会走
       `PPOMCTSAgent::exploreAndTrain` -> `learnSelfPlay`, 而这条路径给策略的目标是
       "**被采样那一步的 one-hot**"、advantage 恒等于 1:
         * 合法集口径下期望梯度恰为 0 —— 目标就是它自己的采样分布;
         * 全量 8100 口径下期望方向是 `-(1-Z)·π_legal` —— 一条**与回报无关**的常力;
         * 而优化器 (RMSProp 逐坐标归一 + `clipGrad` 逐张量单位化) 让每步位移恒等于
           ~lr、与梯度大小无关。
       ⇒ 每走一手, actor 都被推一次**固定尺寸、方向与回报无关**的步子。训练越久,
         策略里被这次随机游走带进去的噪声越多 —— 这正是"跑了很多轮、损失不降、
         棋力反而变低"的形状 (数值见 chinesechess/docs/ppo_optimization_2026_09.md §5)。

       做法: 把每一步的策略梯度按**该步的折现回报**加权 (REINFORCE 的加权), 权重用
       轨迹内均值做基线中心化 —— 常数基线不改变期望, 只降方差:
           dL/dlogit = w_t·(p − onehot(a_t)),   w_t = G_t − mean(G)
       依据: E[G·(p − e_a)] = p⊙(E[G] − E[G|a]) ≠ 0 (只要"哪一手好"与回报相关),
       也就是**回报第一次进了 actor 的梯度**。价值项一字不改 (仍按 MSE 学 G_t)。

       ⚠ 默认 `false` ⇒ 与改动前**逐位相同** (A/B 与历史读数靠它)。
       ⚠ 它**不改**策略目标的归一化口径 (仍是全量 8100; R2 的 masked 口径是另一条
         还没接进在线路径的线) —— 本项只把"方向"补上, 不掺第二件事。
       ================================================================
    */
    bool advantagePolicy = false;
    /* 读数: 加权路径走了几步 / 权重的平均绝对值 (0 = 从没走过加权路径) */
    long long advPolicySteps() const { return advPolicySteps_; }
    double advPolicyMeanAbsWeight() const
    {
        return (advPolicyWeightCount_ > 0)
                   ? (advPolicyAbsWeightSum_ / (double)advPolicyWeightCount_) : 0.0;
    }
    void resetAdvPolicyCounters()
    {
        advPolicySteps_ = 0;
        advPolicyAbsWeightSum_ = 0.0;
        advPolicyWeightCount_ = 0;
    }
    long long advPolicySteps_ = 0;
    double advPolicyAbsWeightSum_ = 0.0;
    long long advPolicyWeightCount_ = 0;

    /*
       ================================================================
       [2026-12 在线路径的步数] `onlineAccumMoves` —— 每 K 手才做一次优化器更新
       ================================================================
       机制 (为什么这是"步数"而不是"损失尺度"的问题): 优化器是 RMSProp 逐坐标归一
       + `clipGrad` 逐张量单位化 ⇒ **每步位移恒等于 ~lr, 与梯度大小无关**. 于是
       "每一手都更新" = 每一手都把全部权重推一次**固定尺寸**的步子, 而这批梯度只来自
       一条 64 步的 rollout (信息量有限、还要乘上采样噪声). 训练越久, 权重里被这次
       随机游走带进去的噪声越多 —— 实测 4 局 GUI 口径的在线学习就把 critic 的输出
       标准差从 0.022 压到 0.004, 先验的 top-1 份额从 0.27 掉到 0.20 (见
       `probe_online_ab`)。

       做法: 梯度继续逐手**累积** (优化器的 g 缓冲区本来就是这样), 但**每 K 手**
       才 `applyGradients` 一次 —— 累积的样本更多, 方向更稳, 而优化器步数少 K 倍.
       这正是工程台账 (`optimization_master_plan_2026_11.md` B2) 说的"只有步数能改"
       的那条杠杆用在**减少**步数上。

       ⚠ 默认 1 ⇒ 每手一步, 与改动前**逐位相同**。
       ⚠ 代价: 上报损失的节奏变成每 K 手一次 (界面的损失曲线点会变稀, 这是真的:
         不是丢点, 是那 K 手里本来就没有优化器更新).
       ⚠ 残留: 一局结束时如果还差最后几手没到 K, 那些梯度会一直挂到下一局 —— 
         `resetOnlineAccum()` 由调用方在换局时决定要不要清 (清掉 = 丢掉不足 K 手的
         那部分梯度, 不清 = 跨局累积). 默认**不清**, 因为跨局累积与"一局一池"无关,
         只是把 K 手凑齐.
       ================================================================
    */
    int onlineAccumMoves = 1;
    long long onlineAccumPending = 0;      /* 已经累积、还没 apply 的手数 (读数用) */
    long long onlineAccumApplies = 0;      /* 累积路径真正 apply 的次数 (读数用) */
    void resetOnlineAccumCounters()
    {
        onlineAccumPending = 0;
        onlineAccumApplies = 0;
    }

    /*
       按"视角逐手翻转"计算折现回报 (推导见 ppo.cpp 的 learnSelfPlay)。

       独立成 public 纯函数是为了能被单元测试**直接查数值**: 这个符号约定写错不会
       报任何错, 只会让一半样本的目标反号, 而这种错误只能靠"手算一个 2~3 步的
       小例子对一下"来发现。口径与 learnSelfPlay 完全一致 —— finalOutcome 按
       **最后一步走子方**的视角给。
    */
    std::vector<float> discountedReturns(const std::vector<Step> &trajectory,
                                         float finalOutcome) const;

    /* 与 discountedReturns 同一口径, 但直接吃"每步即时奖励"数组 —— 自对弈时轨迹里
       只留 (state, 稀疏策略目标, reward), 不必构造 RL::Step 里的 8100 维稠密目标。 */
    std::vector<float> discountedReturnsFromRewards(const std::vector<float> &rewards,
                                                    float finalOutcome) const;

    /*
       ================================================================
       [2026-11 M2] λ-return (TD(λ) 混合): 把 MC 目标的方差换一点偏差
       ================================================================
       问题 (本轮实测): 默认目标 `|target| 均值 0.50`, 而 critic 输出的 `|V| 均值 1.27`
       —— **2.5×**, 也就是 critic 的输出尺度远超它被要求拟合的量。
       同一批读数里还有: 87% 和棋 + 60 ply 截断 ⇒ 大头目标的末项是 critic 自己的自举值
       (自指), 而纯 MC 会把整条轨迹的噪声一路累加进去 (方差 ∝ 剩余步数)。

       做法 (与 `truncationBootstrap` / `valueMixSearch` **同一处**, 不新开第二条价值通路):
           G_{T-1} = finalOutcome                     (与今天一致)
           G_t     = r_t − γ·[ (1−λ)·V(s_{t+1}) + λ·G_{t+1} ]
       `V(s_{t+1})` 直接从**轨迹里存好的 state** 前向取 (不需要棋盘), 而且它天然是
       "对手视角" —— 负号就是视角翻转 (与 `discountedReturnsFromRewards` 里
       `r = reward − γ·r` 同一套符号约定)。
       λ=0 ⇒ 纯 MC (**与改动前逐位相同**); λ=1 ⇒ 纯自举; 常用 0.9~0.95。

       ⚠ 代价: 每局多 T 次前向 (T=步数, 60 手约 0.1~0.3 s)。
       ⚠ 诚实标注: 这是**换学习问题** (方差↓、偏差↑, 且目标里含 V 本身), 只能用
         读数 (|V|/|target| 比率、目标方差) 与对局验收, 不能用"逐位相同"。
    */
    std::vector<float> lambdaReturns(const std::vector<Step> &trajectory,
                                     float finalOutcome,
                                     const std::vector<float> &valuesAtStep) const;
    float lambdaReturn = 0.0f;

    /*
       ================================================================
       [2026-12] **策略目标分家** (评估见 chinesechess/docs/ppo_vs_distill_split_2026_12.md)

       这一条是本仓库最大的一次"名实之辩": 长期被叫作 PPO 的策略项其实是
       **对搜索访问分布的监督交叉熵** (`dL/dz = p − t`, 无 GAE / 无优势, 回报从来
       没进过 actor 的梯度 —— 审计见 selfplay_stall_2026_12.md §1)。
       现在两个实现各有名字:

         * `Distill`    (默认) = 监督蒸馏。`policyDlogit`: `dL/dz = p − t`;
                        外加老式的"陈旧度闸门" (A = t − p_old 的 ρ 裁剪) 与熵项。
                        **代码一行没改 ⇒ 默认逐位不变。**
         * `ClippedPpo`        = 真 PPO。只对 `sampledAction` 定义 `rho = p(a)/p_old(a)`,
                        用 `advantage`(A_t) 套裁剪代理 `min(rho·A, clip(rho)·A)`,
                        梯度由 `RL::ppoPolicyGradSparse` 算 (rlcore, 与稠密版同语义)。

       ⚠ 新口径的三条边界 (都是"拒绝 > 静默退化"):
         1. 样本没有 `sampledAction` ⇒ 不产生策略梯度并计数 (`ppoMissingAction_`);
         2. 分层口径 (`sharedTrunk_->hierEnabled()`) ⇒ **拒绝**并打印 (ρ 定义在
            from 头还是 to 头那一级还没定义);
         3. 稀疏头不可用 (要回退到稠密口径) ⇒ 同样**拒绝**并计数。
       ================================================================
    */
    enum class PolicyObjective { Distill = 0, ClippedPpo = 1 };
    PolicyObjective policyObjective = PolicyObjective::Distill;
    const char *policyObjectiveName() const
    {
        return (policyObjective == PolicyObjective::ClippedPpo)
                   ? "ppo(裁剪代理+优势)" : "distill(监督蒸馏 CE on π_visit)";
    }
    /* GAE 的 λ 与"局内标准化"开关 (只用在新口径; 默认值对老口径无影响) */
    float ppoGaeLambda = 0.95f;
    bool  ppoAdvNormalize = true;
    /*
       [2026-12-24 P9] **VECT（截断价值估计）**：`ppoGaeHorizon = L > 0` 时把 GAE 的求和
       截断到 L 步（`A_t = Σ_{l=0}^{L−1} (−1)^l (γλ)^l δ_{t+l}`），0 = 现在的整条轨迹求和。

       为什么（外部建议 + 本仓库读数）：本线一局的 horizon 长达 200 手，
       `(γλ)^l = 0.94^l` 在 l=20 仍有 0.29、l=50 仍有 0.05 ⇒ 远期噪声会沿长链条传回当前动作。
       §13 的实测也支持"长链有害"：λ 扫描里 λ=1（= 纯 MC，最长链）**38.8%** 最差、
       λ=0.95 45.4% 最好、λ=0（1 步 TD(Q)）40.4%。
       本项与 λ 正交：λ 改**每步的折扣**，L 改**能看多远**。

       两条可断言的极限（都进 `test_policy_objective`）：
         * L = 1        ⇒ A_t = δ_t（与 λ=0 那一支逐位相同）
         * L ≥ n（轨迹长度）⇒ 与 L = 0 的整条求和逐位相同
       默认 0 ⇒ 逐位不变。
    */
    int ppoGaeHorizon = 0;
    /*
       ================================================================
       [2026-12-23] **两个真 PPO 的优化旋钮**（默认值 = 不改行为 ⇒ 逐位不变）

       1. `ppoCriticEvery`（**加长 critic 更新周期**）
          阶段 2 的节拍是"每局 1 次优化器步"，而 RMSProp 逐坐标归一 + `clipGrad`
          逐张量单位化 ⇒ **每一步每个参数位移恒 ≈ lr**。于是 actor 与 critic 同频
          被推: actor 每局都动, critic 也每局都动 ⇒ 下一局的 GAE 优势是拿"一个自己
          也在漂移的 V"算出来的（本仓库既有读数: critic 与**搜索 Q** 的秩相关只有
          0.176~0.224, 而 value MSE 每局都在 0.06~0.39 之间振荡）。
          把 critic 改成**每 K 个优化器步才更一次**（K>1）:
            * 好处: 一个更稳的 V 会给出更稳的优势方向; critic 的更新量也减少 K 倍
              （"每步恒定位移"的噪声累积因此少 K 倍）；
            * 代价: critic 追目标更慢（滞后 K 步）。
          这是**该量的旋钮**（也是用户口径"加长 critic 更新周期"）。默认 1 = 每步都更
          = 与改动前逐位相同。读数: `ppoCriticTaken_` / `ppoCriticSkipped_`。

       2. `ppoAdvDropBelow` / `ppoAdvBeta`（**AWR 式"挑更好的数值来训练"**）
          AWR 的做法是 `w = exp(clamp(A/β))` 给样本加权（把"比基线好"的步放大）。
          本实现在**真 PPO 的策略梯度**上做同一件事, 两个可分别开关的件:
            * `ppoAdvDropBelow > -inf` ⇒ **A < 门槛的样本直接不学**（并计数）；
            * `ppoAdvBeta > 0`          ⇒ 策略梯度乘 `w = exp(clamp(A/β, ±20))`
              （AWR 的权重; 注意 A 已做**局内标准化**, 所以 β 的含义是"几个标准差"）。
          默认: `-inf` / `0` ⇒ **一个字节都不改**（逐位不变）。
          读数: `ppoAdvDropped_` / `ppoAdvWeightMean_`。
          ⚠ 与 PPO 的裁剪是两回事: 裁剪管"这一样本能走多远", 这两个件管"要不要学它"。
       ================================================================
    */
    int   ppoCriticEvery = 1;          /* 1 = 每步都更 critic (现状) */
    float ppoAdvDropBelow = -1.0e30f;  /* A 低于它就丢弃该样本 (默认关) */
    float ppoAdvBeta = 0.0f;           /* >0 ⇒ AWR 式权重 exp(clamp(A/β)) (默认关) */
    /*
       [2026-12-24 P12] **β 退火**（默认关 ⇒ 逐位不变）:
       `ppoAdvBetaStart > 0 && ppoAdvBetaAnnealEpisodes > 0` 时, β 随自对弈局号
       从 `ppoAdvBetaStart` **线性降到** `ppoAdvBeta`（终点）：
           β(ep) = start + (目标 − start) · min(1, ep / 退火局数)
       为什么: β 强 (小) ⇒ AWR 权重 `exp(A/β)` 的选择性很猛, 而它起作用的前提是
       "A 的符号可信"。本线的 A 在**早期**最不可信（critic 与搜索 Q 的秩相关只有
       0.176~0.224, 且 SFT 起点的 critic 是被 AB 根分训过的、与搜索 Q 脱节的那个）——
       早期用猛的 β 等于把噪声放大。退火 = "先弱选择, 等 A 可信再加力"。
       ⚠ 这是假设, 不是结论: 判据只能是等时配对胜率（见 docs/opt_ledger_2026_12.md）。
       调用点: `PPOMCTSAgent::trainSelfPlay` 每局开头一次 `annealAdvBeta(ep)`。
    */
    float ppoAdvBetaStart = 0.0f;
    float ppoAdvBetaTarget = 0.0f;
    int   ppoAdvBetaAnnealEpisodes = 0;
    int   ppoAdvBetaEpisode() const { return ppoAdvBetaEpisode_; }
    int   ppoAdvBetaEpisode_ = 0;
    /* 按局号推进 β (未配退火时直接返回, 不动 ppoAdvBeta) */
    void annealAdvBeta(int episode);
    /*
       **每打一局调一次**的入口（`PPOMCTSAgent::trainSelfPlay` 用的就是它）:
       内部 **先给局号 +1 再定 β** ⇒ 第 g 局用 β(g), 退火局数 = 总局数时**最后一局
       正好落在终点 β**（否则停在 β(N−1), 存下来的权重不是"终点那一配"）。
       为什么不是直接把 `ep` 传进去: `train_ppo` 是 **一局一调**
       `trainSelfPlay(1, …)` ⇒ 函数内 `ep` 恒为 0, 退火永远停在起点 β。
       第一版就是这么写的, 读数一字不差地暴露了它: 整臂的 AWR 权重均值 1.168、
       末行印的 β = **4.000**(起点) —— 那不是"退火没效果", 那是**退火没接上**。
       现在局号记在对象里 (跨调用累积), 两种调用方式都对。
    */
    void advanceAdvBeta();
    /*
       [2026-12-23 N1] **优势的基线从哪来**:
         0 = `GAE(V_critic)` —— critic 的输出 (现状)。⚠ 它与**搜索 Q** 的秩相关只有
             0.176~0.224 ⇒ 优势里的 V 很可能是噪声。
         1 = `GAE(搜索根 Q)` —— 用每一步**搜索根 Q** 当基线 (`trajectory[t].searchQ`)。
             取不到那一步 (hasSearchQ == false) 就退回 critic 的 V 并计数
             (`ppoSearchQMiss_`) —— 静默混两种基线比缺一个更糟。
       默认 0 ⇒ 逐位不变。
    */
    int ppoAdvSource = 0;
    long long ppoSearchQMiss() const { return ppoSearchQMiss_; }
    long long ppoSearchQMiss_ = 0;
    /*
       [2026-12-24 P11] **优势标准化的口径**: 局内 (默认) 还是**批内**。
         * false (默认) ⇒ `gaeAdvantages(normalize=true)` 在**一局**里做 mean 0 / sd 1
           (现状, 逐位不变): 一局里所有步共享同一套统计量;
         * true        ⇒ 入库的是**原始** A (`gaeAdvantages(normalize=false)`),
           标准化搬到 `learnFromReplay` 的**批**上 —— 每批用**这一批样本**的 mean/sd。
       为什么可能更好 (外部建议 B 的第 3 条): PPO 的标准做法就是 minibatch 内标准化,
       而局内标准化会让"同一批里来自不同局的样本"带着各自的尺度 ⇒ 梯度里各局的权重
       不可比 (一局 sd 大、一局 sd 小, 标准化之后都被拉到 1)。
       为什么可能更差: 批内统计量随抽样抖动, 而且 AWR 的 β 含义会从"局内几个标准差"
       变成"批内几个标准差" —— 后者跨批不可比。
       ⚠ 关着的时候一个字节都不改; 读数 `ppoAdvBatchMean()/ppoAdvBatchSd()` 是每批的统计量
         (只看最后一批不够, 所以要均值)。
    */
    bool ppoAdvNormalizeBatch = false;
    long long ppoAdvBatchBatches() const { return ppoAdvBatchBatches_; }
    double ppoAdvBatchSdMean() const
    {
        return (ppoAdvBatchBatches_ > 0)
                   ? (ppoAdvBatchSdSum_ / (double)ppoAdvBatchBatches_) : 0.0;
    }
    double ppoAdvBatchMeanAbs() const
    {
        return (ppoAdvBatchBatches_ > 0)
                   ? (ppoAdvBatchMeanSum_ / (double)ppoAdvBatchBatches_) : 0.0;
    }
    long long ppoAdvBatchBatches_ = 0;
    long long ppoAdvBatchSamples_ = 0;
    double ppoAdvBatchMeanSum_ = 0.0;
    double ppoAdvBatchSdSum_ = 0.0;
    /*
       [2026-12-24 M8] **权重文件的语义标签** (默认空 ⇒ 写出的字节与改动前逐字节相同)。
       由**游戏侧**设置 —— 只有它知道状态编码的语义 (规则 9: rlcore 不许知道状态编码)。
       写进两个权重文件的头 (第 5 个可选字段), 载入时:
         * 文件有标签 && 标签不同 ⇒ **拒绝载入**并响亮报错;
         * 文件没标签 (存量权重)   ⇒ 照旧接受, 计数 `Net::tagMissingOnLoad()`;
         * 本字段为空 (老行为)     ⇒ 完全忽略。
       为什么要它: 权重文件只记形状, 不记"输入是怎么编码出来的"; 语义变了而形状没变时
       载入会静默成功, 输出全是垃圾。见 net.hpp 的 semanticTag 注释。
    */
    std::string weightSemanticTag;
    long long ppoCriticTaken() const { return ppoCriticTaken_; }
    long long ppoCriticSkipped() const { return ppoCriticSkipped_; }
    long long ppoAdvDropped() const { return ppoAdvDropped_; }
    double ppoAdvWeightMean() const
    {
        return (ppoWeightCount_ > 0) ? (ppoWeightSum_ / (double)ppoWeightCount_) : 0.0;
    }
    void resetPpoAdvanceCounters()
    {
        ppoCriticTaken_ = 0;
        ppoCriticSkipped_ = 0;
        ppoAdvDropped_ = 0;
        ppoWeightSum_ = 0.0;
        ppoWeightCount_ = 0;
    }
    long long ppoCriticTaken_ = 0;
    long long ppoCriticSkipped_ = 0;
    long long ppoAdvDropped_ = 0;
    double ppoWeightSum_ = 0.0;
    long long ppoWeightCount_ = 0;
    /* 本批要不要更新 critic (由 learnFromReplay 按 ppoCriticEvery 决定; 默认恒 true) */
    bool criticUpdateThisBatch_ = true;
    long long criticBatchSerial_ = 0;    /*
       GAE 优势 (口径与 discountReturns/lambdaReturns **同一套符号约定**: 视角逐手翻转,
       所以"下一步"那两项都取负号):

           delta_t = r_t − γ·V(s_{t+1}) − V(s_t)        (t < N−1)
           delta_{N−1} = r_{N−1} + γ·finalOutcome − V(s_{N−1})
           A_t = delta_t − γ·λ·A_{t+1}                  (A_N = 0)

       λ=0 ⇒ 一步 TD 误差; V≡0 且 λ=1 ⇒ 退化成 discountedReturns (两条都进测试)。
       `finalOutcome` 按**最后一步走子方**的视角给 (与 discountedReturns 相同)。
       `normalize=true` 时做**局内**标准化 (均值 0 / 标准差 1), 因为样本来自一个跨局
       回放池, 全池标准化会让尺度随池龄漂。
    */
    std::vector<float> gaeAdvantages(const std::vector<float> &rewards,
                                     const std::vector<float> &valuesAtStep,
                                     float finalOutcome,
                                     float gamma, float lambda,
                                     bool normalize) const;

    /* ---- 新口径的读数 (老口径下恒为 0) ---- */
    long long ppoObjectiveSteps() const { return ppoObjectiveSteps_; }
    long long ppoClippedActions() const { return ppoClippedActions_; }
    long long ppoMissingAction() const { return ppoMissingAction_; }
    long long ppoRefusedHier() const { return ppoRefusedHier_; }
    double ppoAdvAbsMean() const
    {
        return (ppoAdvCount_ > 0) ? (ppoAdvAbsSum_ / (double)ppoAdvCount_) : 0.0;
    }
    void resetPpoObjectiveCounters()
    {
        ppoObjectiveSteps_ = 0;
        ppoClippedActions_ = 0;
        ppoMissingAction_ = 0;
        ppoRefusedHier_ = 0;
        ppoAdvAbsSum_ = 0.0;
        ppoAdvCount_ = 0;
    }
    long long ppoObjectiveSteps_ = 0;
    long long ppoClippedActions_ = 0;
    long long ppoMissingAction_ = 0;
    long long ppoRefusedHier_ = 0;
    double ppoAdvAbsSum_ = 0.0;
    long long ppoAdvCount_ = 0;

    /*
       ================================================================
       [2026-11 M2b] 价值输出的读侧上界 `V = L·tanh(raw/L)` (0 = 关 = 逐位不变)
       ================================================================
       动机见 `ppo.cpp` 里 `boundValue` 的注释: 默认口径下 `|V|` 是 `|target|` 的 **2.5 倍**,
       而 PUCT 把 Q 与先验项直接相加 ⇒ 价值尺度会改变探索/利用的实际配比。
       * `valueBound <= 0` ⇒ 关闭, `value()` 原样返回 (**与改动前逐位相同**);
       * 打开后**只影响读侧** (MCTS 叶子估值 / 自举 / 面板), 训练前向一字未动。
       ⚠ `valueBoundHits()` / `valueBoundSeen()` 是这条开关的**唯一判据**:
         hits≈0 ⇒ 惰性 (无害, 也说明"输出超界"不是当前症状);
         hits 很高 ⇒ tanh 已饱和 ⇒ 读侧在丢区分度, 真正的修法是改输出层 (M2b 的下一层)。
    */
    float valueBound = 0.0f;
    long long valueBoundHits() const { return valueBoundHits_; }
    long long valueBoundSeen() const { return valueBoundSeen_; }
    double valueBoundHitShare() const
    {
        return (valueBoundSeen_ > 0)
                   ? ((double)valueBoundHits_ / (double)valueBoundSeen_) : 0.0;
    }
    float boundValue(float raw);
    long long valueBoundHits_ = 0;
    long long valueBoundSeen_ = 0;

    /*
       ================================================================
       [2026-11 M2c] 有界 critic **头** (输出层换成 Tanh, 默认关 = 逐位不变)
       ================================================================
       M2b 把问题量成了数: `--value-bound=1.0` 时 **2544/5773 = 44.1%** 的读侧输出
       超过 ±1 —— 也就是"超界"不是个别样本, 而是**输出层的整体尺度**。
       读侧 tanh (M2b) 只能把症状压住, 而且饱和就丢区分度; 真正的修法在**结构**上。

       做法: 分离口径下 critic 的最后两层是
           Tanh(stateDim → hidden) -> Linear(hidden → 1)
       把最后一个 `Linear` 换成 `Layer<Tanh>` —— 层形状**完全不变** (hidden → 1, 带偏置),
       变的只有激活: 输出天然落在 (-1, 1)。共享 trunk 口径下换的是 `valueL.back()`。

       ⚠ 三件必须说清的事:
         1. **默认 `false`** ⇒ 建网与改动前**逐位相同** (仍是 Linear 输出);
         2. 打开后**权重文件形状兼容** (hidden→1 不变), 但**数值含义不同** —
            旧权重读进来会立刻被 tanh 压缩 (一份训到 |V|≈1.3 的线性头装进 tanh 头,
            输出会被压到 ≈0.87)。所以它**不是热开关**, 是"换学习问题", 必须重训;
         3. tanh 饱和区的梯度 = 1−V² ⇒ 当目标靠近 ±1 时梯度会**变小**。
            这就是它和 M2b 的本质区别: M2b 在**读数**处饱和, M2c 在**训练**处饱和。
            用 `criticDiag.satCount / total` (|V| > 0.99) 判断"饱和是不是又成了新的瓶颈"。
    */
    bool boundedCriticHead = false;
    long long criticHeadSaturated() const { return criticDiag.satCount; }
    double criticHeadSatShare() const
    {
        return (criticDiag.total > 0)
                   ? ((double)criticDiag.satCount / (double)criticDiag.total) : 0.0;
    }

    /* ================================================================
     *  梯度累积 (P3) + 回放池 (P4), 2026-09
     * ----------------------------------------------------------------
     *  原来 trainStep 是"一条样本 -> 前向+反向+优化器"。实测 (test_ppomcts 的
     *  compute budget 一节) 一步 trainStep 里 **优化器占 66%、前向只占 1%** ——
     *  每样本单独做一次全参数 RMSProp 基本是纯浪费。DQN/SAC 那边本来就是"累批再
     *  更新" (rl/dqn.cpp 的 learn(): 循环 experienceReplay 累积, 最后只调一次
     *  RMSProp), PPO 是唯一漏掉的那个。
     *
     *  (2026-09 附注: 那两个百分比是在 MLP 专家骨干 (3.8 M 参数) 上量的。换成
     *  TransformerBlock 专家 (75 M 参数) 之后**这个占比更高**: 空载实测
     *  trainStep = 305 ms、单独计时的优化器 ≈ 277 ms ⇒ **优化器占约 91%** ——
     *  优化器成本按参数量线性涨, 而前向+反向只是其中一小部分。
     *  同一段计时还有个坑: 它是"反复调 RMSProp 而不重新 backward"的纯访存微基准,
     *  机器一忙就被挤 (同一次改动里量到过 439 ms > 整步 335 ms, 每样本成本成负数),
     *  而且梯度被清零后 v = rho·v 会衰减到浮点非规格化数 (R1.5 记过这个效应)。
     *  test_ppomcts 现在遇到这种失真会打印"不可用"而不是负数; 要拿到可信占比,
     *  得让每次调用前梯度都非零。)
     *
     *  但**累积本身不是净赢**: 它把优化器成本按 batchSize 摊薄, 同时把优化器**步数**
     *  也除以 batchSize —— 没有回放池时, 你只是用"更少但更便宜的更新"换了原来那批
     *  更新。必须配回放池才能真赚到: 回放池让"一次更新能看到 batchSize×epochs 条经验"
     *  而样本生成成本不涨。
     *
     *  (2026-09 更正: 这一条原来写的是"同一批数据可以反复过很多遍, **每遍都产生新更新**"
     *  —— 不准确。`learnFromReplay` 的优化器调用在**所有 epoch 之后只有一次**, 所以
     *  只产生一次更新; 而且多 epoch 是**每遍重新抽样本**, 不是把同一批重复算几遍
     *  (后者在 clipGrad 下连方向都改不了, 见 rl/sac.cpp 里那段说明)。
     *  真正的收益是"每单位样本生成成本拿到更多梯度信号"。实测成本基准 (同一台机器):
     *  重新生成一条样本 ≈ 55 ms, 重放一条 ≈ 20 ms, 重放 + 累积 ≈ 7 ms ——
     *  复用比重生成便宜 3~8 倍。)
     * ================================================================ */

    /*
       回放池样本。刻意省内存:
         state          : STATE_DIM 稠密 (1440 float = 5.8 KB)
         actionIdx/...  : 策略目标只存**根的访问分布里的非零项** (~40 项),
                          而不是 8100 维稠密分布 (32 KB) —— 这就是"轨迹只存 action
                          index"的落地方式, 而且不丢 P5 那套软目标。
    */
    struct ReplaySample {
        Tensor state;
        std::vector<int>   actionIdx;   /* 访问分布的非零动作下标 */
        std::vector<float> actionProb;  /* 与 actionIdx 等长, 和 ≈ 1 */
        /*
           R2: 该局面的**完整合法着法**下标。

           注意它与 actionIdx 是两件事: actionIdx 只是"访问分布落在哪几个动作上"
           (搜索展开过的那些), 而训练侧的 softmax 分母要覆盖的是**全部合法着法** ——
           用 actionIdx 当分母等于把没被搜索访问到的合法着法从策略里抹掉, 那是另一种
           (更糟的) 学习问题。空 = 不知道 -> 退回全量 8100 维口径 (旧行为)。
        */
        std::vector<int>   legalIdx;
        /*
          信任域 (2026-09): **采集这条样本时**的策略在该样本 legalIdx 上的概率
          (`oldProb[k]` 对应 `legalIdx[k]`, 与 targetProb 同一子集空间)。
          为什么要在**入库时**存: PPO 的 ratio 只能对"旧策略"取 —— 训练时 actor
          已经被更新过若干次, 现场重算出来的 p 是**新策略**, 用它当分母等于恒等
          比值 1, 裁剪项直接失效 (那是本仓库改版前的状态: 只有交叉熵, 完全没有
          信任域, 见 rl/ppo.h 顶部"无 clip、无 KL 惩罚"那段自述)。
          为空 = 旧口径 (没有信任域, 行为与改版前逐位相同)。
        */
        std::vector<float> oldProb;
        float valueTarget;
        /*
           ================================================================
           [2026-12] **真 PPO 的两个字段** (`policyObjective == ClippedPpo` 时才读)

           为什么必须新增而不是"从现有字段推":
             PPO 的比率 `rho = p(a)/p_old(a)` **只对实际走过的那一手 a 有定义**。
             本仓库回放池里存的是**访问分布** (`actionIdx/actionProb`) —— 那不是
             "走了哪一手", 拿它的 argmax 顶替等于换了一个语义 (而且是静默的)。
           `sampledAction` = -1 ⇒ 这条样本在新口径下**不产生策略梯度**, 并被计数
             (`ppoMissingAction_`); 这样"用了多少样本"才是个读数而不是猜。
           `advantage` = 该步的优势 A_t; 语义由调用方定 (GAE / MC−V / 搜索 Q − V)。
           ================================================================
        */
        int sampledAction = -1;
        float advantage = 0.0f;
        /*
           [2026-10] "这一手是**真实对弈里的决策**样本" (不是 rollout / 自对弈轨迹样本)
           —— 由 PPOMCTSAgent::learnFromSearchStep 入池时置位。notifyGameResult 只认
           这一种 (从池尾往前找第一条); 其它字段是"终局回填"重算价值目标时要用到的
           原始量 (见 ppomcts_agent.cpp 的 notifyGameResult):
             * rawReward       : 未塑形的即时奖励 r (mover 视角);
             * phiBeforeScaled : Φ(s_i)·α —— PBRS 边界项 (终局回填时按"最后一步=终局"
                                 换算, 推导与 exploreAndTrain 的 finalPhiScaled 同一套);
             * done            : 终局是否已写入 (幂等标记 —— 同一局可能通知多次)。
        */
        bool isDecision = false;
        bool done = false;
        float rawReward = 0.0f;
        float phiBeforeScaled = 0.0f;
        /*
           [2026-11 D0.1] 入池序号 (单调递增, 由 RL::PPO::replayAdds_ 发号)。
           用途只有一件: 算"这条样本被抽到时已经多老了" —— `age = replayAdds_ - addSerial`,
           单位是**入池条数**而不是"轮", 所以改 batch/learning cadence 时这个读数的口径不变。
           刻意不用时间戳: 时间戳会把"学习节拍"与"墙钟"混在一起, 而我们要量的是节拍。
        */
        long long addSerial = 0;
        /*
           ================================================================
           [2026-11 D7] 在线路径的**每样本抽取次数** (`drawCount`)
           ================================================================
           在线对弈路径的复用因子是 **~128**（RL::Step 轨迹每步入池、每局结束反复批学习），
           而池里可能只有几百条 —— 于是"同一条样本被学上百次"就是过拟合小池。
           D7 给它一个上限: `PPO::reuseCap > 0` 时, 已被抽满 `reuseCap` 次的样本在抽样时
           被跳过（抽样入口 `pickReplayIndex`, CPU/GPU 共用）。
           默认 `reuseCap = 0` ⇒ 不读也不写这个计数器 ⇒ 与改动前**逐位相同**。
           ================================================================ */
        std::uint16_t drawCount = 0;

        /*
           ================================================================
           [2026-12-18 §T5] **辅助任务的目标**（"站在对方位置思考决策"）
           ================================================================
           这条样本是轨迹第 t 步。若调用方给了下面三项, 它们描述的是**对手**
           在**下一步 (t+1)** 的决策：`oppTargetIdx/oppTargetProb` = 对手那一步的
           策略目标（稀疏），`oppLegalIdx` = 那个局面的**完整合法集**（掩码 softmax
           的分母必须是完整合法集, 与主任务同一条纪律）。
           空 = 这条样本不参与辅助损失（绝大多数既有调用方都留空 ⇒ 逐位不变）。
           ================================================================
        */
        std::vector<int>   oppLegalIdx;
        std::vector<int>   oppTargetIdx;
        std::vector<float> oppTargetProb;
        bool hasOppAux() const
        {
            return !oppLegalIdx.empty() && !oppTargetIdx.empty() &&
                   oppTargetIdx.size() == oppTargetProb.size();
        }
        /*
           [2026-12-18 §T5] 另两个辅助任务的目标（缺省 = 这条样本不带它们）:
             * `posEvalTarget`: 走子方视角的势能 Φ(s_t) ∈ (−1,1)（局面评估预测）；
             * `dangerCells`  : **我方将要被吃的棋子**在 s_t 时的格子 (0..89, 可多个) ——
                               用户口径: "危险棋子预测是指预测我方将要被吃的棋子"。
                               空 + `hasDanger=true` = 明确"这个窗口内我不会丢子"。
           ⚠ `hasDanger` 与 `dangerCells.empty()` 是两件事: 前者说"这条样本带这个目标",
             后者是它的取值 ("不丢子" 也是一条要学的信息, 不能当"没给")。

           [2026-12-19 §10-T1] **危险头换标签空间**：`dangerCells`（被吃的）之外再加
           `myCellMask`（**我方所有子**在 s_t 的格子 = softmax 的合法集）+ `dangerTarget`
           （被吃那一枚的格子；`-1` = 不丢子 = 类 `90`）。
           为什么：逐格独立 sigmoid 的正例率只有 **0.5%**（实测 `p=0.4971%`），
           `H(p)=0.031` 而随机头是 0.693 ⇒ **95% 的 loss 降幅只是在学基率**。
           换成"我方棋子格 ∪{不丢子} 上的 softmax"（≤16+1 类）后：
           先是"会不会丢"（约 30%/70%），再是"哪一枚"（类间竞争，softmax 天然做），
           基率与识别被拆成两级。
        */
        bool  hasPosEval = false;
        float posEvalTarget = 0.0f;
        /*
           [2026-12-19 §T2] **终局势能预测**: 目标 = Φ(s_N)（**终局**局面的势能）按步数奇偶
           翻到该步走子方视角。与 `posEvalTarget`（静态 Φ(s_t)，只依赖当前局面）的区别:
           这是**未来信息**，且把"三值结果"变成稠密的 (−1,1) 连续目标 —— 价值头是 ±1/0
           的三值（87% 是和棋 ⇒ 大批样本同一个数）。
        */
        bool  hasTermEval = false;
        float termEvalTarget = 0.0f;
        bool  hasDanger = false;
        /* [§T3] 对手下一步的战术事件 (0 无 / 1 吃子 / 2 将军 / 3 两者) */
        bool  hasTactics = false;
        int   tacticsClass = 0;
        /* [§T5] 终局方式 (0 我胜 / 1 我负 / 2 和·重复 / 3 和·限着 / 4 和·其它) */
        bool  hasEnd = false;
        int   endClass = 0;
        std::vector<int> dangerCells;      /* 将被吃掉的格子 (可多个; 头只学第一个) */
        std::vector<int> myCellMask;       /* 我方所有子的格子 = 危险头的合法集 (升序) */
        int   dangerTarget = -1;           /* 被吃那一枚的格子; -1 = "不丢子"(类 90) */
        bool  hasDangerSoft() const { return hasDanger && !myCellMask.empty(); }

        /*
           ================================================================
           [2026-11 D6] 信息量加权 (`infoWeight`, 抽取时按槽位里的 valueTarget 现算)
           ================================================================
           D3 是"按**年龄**加权"(保鲜), D6 是"按**信息量**加权"。入库时能拿到的最强信息量
           代理是 |价值目标| —— 和棋/截断局的目标接近 0, "有明确胜负"的局面目标大。
           `PPO::infoWeight > 0` 时接受概率 = (1 + W·|valueTarget|) / (1 + W) (拒绝采样),
           于是预算从"无差别样本"移向"目标更有内容"的样本。
           ⚠ 权重**必须在抽取时算**: 价值目标要到局末才回填 (`notifyGameResult`),
             入库时算的权重与"实际教的东西"几乎无关 (实测反例: 拒绝 45.6% 之后批内
             |target| 均值反而 0.153 → 0.127, 那就是口径错位的证据)。
           ⚠ 这是**换抽样分布**: 只能用读数（clip / 年龄 / 等墙钟强度）验收, 不能用"逐位相同"。
           默认 `infoWeight = 0` ⇒ 这一步**不消耗任何随机数** ⇒ 逐位相同。
           ================================================================
        */
        float sampleWeight = 1.0f;   /* 预留: 目前权重在抽取时现算, 此字段不参与决策 */
    };

    /* 池容量 (条数)。20000 x 1440 x 4B ≈ 115 MB —— 这是稠密状态存储的代价。
       要放到 10^5 条以上就该像 SACAZAgent 那样把状态也存成稀疏 (平面编码里只有
       几十个非零格; 一局 32 个子 + 威胁平面 ≈ 200 项), 那是后续项。 */
    std::size_t replayCapacity = 20000;
    std::deque<ReplaySample> replay;

    /*
       ================================================================
       [2026-11 D4] 池容量与复用目标**对齐** (capacityForReuse)
       ================================================================
       实测前提 (台账 D4 前提验证): 容量 20000 与 240 的 **R 完全一样 (1.07)** —— 容量
       在"每轮只学 1 遍"的节拍下对复用没有贡献, 它只决定**样本能活多久** (年龄中位 255→127)
       与内存 (20000 × 1440 × 4B ≈ 115 MB / 1710 维更多)。
       正确的对齐方式: 池只要**装得下"复用窗口"里会产生的样本**即可
           capacity ≈ reuseTarget × 每局样本数 × 常数
       常量取 16 (≈16 局的滚动窗口): 这样 R=1 时容量 ≈ 1920 (内存 −90%), R=8 时 ≈15360。
       默认**不改** (`replayCapacity` 仍是 20000): 存量配置的年龄读数因此保持可比。
       打开方式: `train_ppo --pool-auto=1`（走 `applyAutoCapacity`）。
       ================================================================ */
    std::size_t capacityForReuse(int reuseTarget_, int samplesPerEpisode) const
    {
        const long long win = (long long)std::max(1, reuseTarget_)
                            * (long long)std::max(1, samplesPerEpisode) * kPoolWindowEpisodes;
        /* 下界 240 = D4 前提验证里用的那一档 (>= 批大小×epochs, 否则池比一批还小) */
        long long cap = std::max<long long>(kPoolFloorSamples, win);
        if (cap > 20000) { cap = 20000; }
        return (std::size_t)cap;
    }
    static constexpr int kPoolWindowEpisodes = 16;
    static constexpr long long kPoolFloorSamples = 240;
    /* 返回旧容量, 便于调用方打印"从多少改到多少" */
    std::size_t applyAutoCapacity(int reuseTarget_, int samplesPerEpisode)
    {
        const std::size_t old = replayCapacity;
        replayCapacity = capacityForReuse(reuseTarget_, samplesPerEpisode);
        return old;
    }

    /*
       ================================================================
       [2026-11 S1] 池内局面重复率读数 (决定 S2 做不做)
       ================================================================
       为什么先量它: S2 要建"跨会话局面缓存", 前提是**同一局面会被重复生成**。
       象棋没有随机性, 自对弈若对同一开局集反复跑 (R3 的配对开局就是如此),
       重复率可能极高 —— 那说明"缓存局面"确实能省掉搜索; 也可能很低 (前 4 手随机
       开局就把局面打散了) —— 那 S2 的收益就只值 1/(重复率) 的折扣。
       做法: 入池时对 state 做 FNV-1a(逐浮点位模式) 哈希, 记"不同哈希数"; 丢样本时
       **不**回收计数 (代价是读数是"上界", 宁可高估重复率也不低估)。
       默认就在记 (只增两个计数器, 不改任何数值); 判据是 `duplicateShare()`。
       ================================================================ */
    long long distinctStates() const { return (long long)stateHashes_.size(); }
    /*
       [2026-11 S1 生产防护] 这个集合只**增**不删 (为了不低估重复率), 而 `replayAdds_`
       在长会话里可以到百万级 ⇒ 不封顶就是内存泄漏 (每项 ≈32 B, 100 万条 ≈32 MB)。
       封顶后读数含义变成**下界**: 超过 kMaxHashTracked 之后不再插入, 于是
       `duplicateShare()` 会把新出现的局面也算成"已见过" —— 它只会**高估**重复率,
       不会低估, 与这条读数的用途 (决定 S2 做不做) 方向一致。
    */
    static constexpr std::size_t kMaxHashTracked = 200000;
    bool hashTrackingSaturated() const
    {
        return stateHashes_.size() >= kMaxHashTracked;
    }
    double duplicateShare() const
    {
        const long long adds = replayAdds_;
        if (adds <= 0) { return 0.0; }
        const double d = 1.0 - (double)stateHashes_.size() / (double)adds;
        return (d < 0.0) ? 0.0 : d;
    }
    std::unordered_set<std::uint64_t> stateHashes_;
    /* FNV-1a over the raw float bit patterns (不用 (int) 截断: 0.001 与 0.0010001 要分得开) */
    static std::uint64_t hashState(const Tensor &state)
    {
        std::uint64_t h = 1469598103934665603ull;
        for (std::size_t i = 0; i < state.numel(); i++) {
            std::uint32_t u = 0;
            const float v = state[i];
            std::memcpy(&u, &v, sizeof(u));
            h ^= (std::uint64_t)u;
            h *= 1099511628211ull;
        }
        return h;
    }

    /*
       ================================================================
       [2026-11 D0.1] 数据利用读数: 复用因子 R 与池年龄
       ================================================================
       背景 (本工程的实测口径): "一条样本被学了几次"这个量在代码里**根本不存在** ——
       它只是 `batchSize × epochs × learnSteps / 每轮新增样本` 这个商, 而三条路径上
       它分别是 ~1.07 (后台自对弈) / ~128 (在线对弈) / ~1~2 (多线程), 相差两个数量级,
       面板上一个数都不印。于是"提高数据利用效率"这件事既无法对账也无法归因。

       这里只做**计数**, 不改变任何抽样/更新行为:
         * `replayAdds_` : 入池条数 (单调发号器, 同时给 ReplaySample::addSerial 用);
         * `replayDraws_`: 被抽出来参与梯度累积的条数 (batchSize × epochs, 逐 draw 累加);
         * `reuseFactor()` = draws / adds —— **目标口径**下它就等于"每条样本被学几次";
         * 年龄直方图: 每次 draw 记 `age = replayAdds_ - addSerial` 的 log2 桶,
           用来回答"这些复用发生在样本多大岁数上" (池容量只影响这一条, 不影响 R)。

       ⚠ 口径边界: 这些计数**只覆盖 CPU 抽样路径** (`learnFromReplay` 的逐样本循环)。
         opt-in 的 GPU 学习路径 (`gpuLearn_`) 走设备侧样本副本, 不喂这两个计数 ——
         用它的时候 `replayDraws_` 会是 0, 那是"没测", 不是"没学"。
    */
    static constexpr int kReplayAgeBuckets = 24;   /* 覆盖到 2^23 ≈ 8.4M 条年龄 */
    long long replayAdds() const { return replayAdds_; }
    long long replayDraws() const { return replayDraws_; }
    double reuseFactor() const
    {
        return (replayAdds_ > 0) ? ((double)replayDraws_ / (double)replayAdds_) : 0.0;
    }
    /* 年龄分位数 (q ∈ [0,1]): 返回的是**桶上界** (2^b - 1), 见 .cpp 的说明 */
    double ageQuantile(double q) const;
    /*
       [2026-11 D0.1] 记一次 draw —— R 与年龄直方图的**唯一**更新点。

       为什么必须抽成函数: CPU 逐样本路径与 GPU 整批路径**都在抽样本**, 但它们各自
       维护一个循环。两个循环各写一份计数, 迟早只剩一份是对的 (本工程在 actionMasked /
       稀疏头那条线上吃过同一个亏)。走设备路径时真正被学到的样本数**不会**变少,
       变的只是"在哪算" —— 所以计数必须在两边都记, 否则 R 会凭空少掉一个量级。
    */
    void noteDraw(const ReplaySample &s)
    {
        replayDraws_++;
        const long long age = replayAdds_ - s.addSerial;
        int bucket = 0;
        long long a = age;
        while (a > 0 && bucket < kReplayAgeBuckets - 1) { a >>= 1; bucket++; }
        ageHist_[bucket]++;
    }
    /* 走了设备整批路径的更新次数 (0 = 全部走 CPU; 与 lastLearnUsedGpu() 一起看) */
    long long gpuLearnSteps() const { return gpuLearnSteps_; }

    /*
       ================================================================
       [2026-11 D0.3] 信任域读数: 被裁掉的坐标份额 / 整条被裁的样本份额
       ================================================================
       `policyDlogit` 里被裁剪的坐标梯度**直接记 0** (rl/ppo.cpp 的 ratio 分支),
       于是"抽到一条老样本"与"付了前向+反向的钱却什么都没更新"是同一件事。
       这两个数就是那条通道的度量:
         * `clipFraction()`        = 被裁坐标 / 参与 ratio 的坐标总数;
         * `fullyClippedShare()`   = 所有坐标全被裁的样本 / 参与 ratio 的样本数;
       判据: D5 (draw 时刷新 p_old) 打开后 `fullyClippedShare()` 必须下降, 否则
       说明"老样本还能用"这条假设不成立 —— 那时应当改口径, 而不是继续加 epochs。
       ⚠ 分母只算**真的走了 ratio 分支**的样本 (纯交叉熵的样本不进分母)。
    */
    double clipFraction() const
    {
        return (clipTotalCoords_ > 0)
                   ? ((double)clipCoords_ / (double)clipTotalCoords_) : 0.0;
    }
    double fullyClippedShare() const
    {
        return (clipSamples_ > 0)
                   ? ((double)fullyClippedSamples_ / (double)clipSamples_) : 0.0;
    }
    long long ratioSamples() const { return clipSamples_; }
    long long clipCoords_ = 0;
    long long clipTotalCoords_ = 0;
    long long fullyClippedSamples_ = 0;
    long long clipSamples_ = 0;

    /*
       ================================================================
       [2026-11 Q5] 设备学习路径的**口径闸门**
       ================================================================
       事实 (本轮实测, 不是推断): `learnFromReplayGpu` 把样本按 `state + 稠密 8100 维
       target` 上传, **既不读 `legalIdx` 也不读 `oldProb`** ⇒ 它学的是
           "全量 8100 softmax (Z<1, 概率质量漏给非法手) + 纯交叉熵 (无信任域)"
       而 CPU 路径学的是
           "合法列 masked softmax (Z≡1) + 裁剪代理目标"
       —— 两个不同的学习问题, 而界面默认就走设备那条 (CHESS_GPU_TRAIN 未设时)。

       实测代价 (`train_ppo --games=16 --sims=8`, 同种子):
           默认(设备)  : 设备批 15/16 步, 参与 ratio 128 条, clip 0.0%
           CHESS_GPU_TRAIN=0: 设备批 0 步,   参与 ratio 2048 条, clip 30.4%
       ⇒ 同一个实验里"经过信任域的样本"差 16 倍。

       这里的处置 (最小且可信的一条): **只在口径真的等价时才走设备**, 即
         * `maskedTrainHead == true` 且池里存在带 `legalIdx` 的样本 ⇒ 回退 CPU;
         * `clipEps > 0` 且池里存在带 `oldProb` 的样本 ⇒ 回退 CPU;
       两条都不成立时 (纯稠密口径: `maskedTrainHead=false` 且 `clipEps=0`, 例如
       BC/蒸馏那类调用) 设备路径仍然可用。
       ⚠ 代价 (如实记): 生产配置下**设备路径等于被关掉**, 训练慢约 1.9×
         (B=64 实测 579 vs 1112 ms/步)。但这 1.9× 之前买的是**另一个学习问题** ——
         按本工程的惯例 (静默口径分歧是头号 bug 类), 宁可先统一再谈加速。
         要真正拿回这 1.9×, 得让设备路径支持"合法列 + 裁剪" (那是独立一轮的工作)。
       回退原因**必须可读**: `lastGpuBailReason()` 由面板与 train_ppo 打印。
    */
    long long replayMasked() const { return replayMasked_; }
    long long replayWithRatio() const { return replayWithRatio_; }
    const std::string &lastGpuBailReason() const { return gpuBailReason_; }
    long long replayMasked_ = 0;      /* 池里带 legalIdx 的样本数 */
    long long replayWithRatio_ = 0;   /* 池里带 oldProb 的样本数 */
    std::string gpuBailReason_;       /* 最近一次"为什么没走设备" */

    /*
       ================================================================
       [2026-11 D3] 年龄加权采样 (保鲜): "近期窗口 + 历史尾部"两段抽
       ================================================================
       问题 (D0.1/D0.3 量出来的): 抽样是**全池均匀**, 而信任域分母 `p_old` 是入库时算的
       ⇒ 一条老样本的 rho 早已跑出 `1±clipEps`, 每个坐标都被裁成 0 ⇒
       **抽到它 ≠ 用上它** (实测 `R=4.27` 时 clip 坐标 38.4%)。
       与 D1 叠加时更严重: 跨轮保池会让"更老"的样本进池 (D1 的已知风险)。

       为什么不逐 draw 重算权重: 那是 O(pool) 的热路径。这里改成两段:
         * 以 `recentShare` 的概率在**近期窗口** `[n-recentWindow, n)` 里均匀抽;
         * 其余概率在**历史尾部** `[0, n-recentWindow)` 里均匀抽。
       两个量都是常量 (没有 λ), 所以"抽到哪儿"可以直接数出来 (`recentDrawShare()`),
       而且不依赖池大小 —— 换容量不会偷偷改变抽样分布的形状。

       **默认口径 = 关闭, 且与改动前逐位相同**: `recentShare >= 1.0` 或 `recentWindow == 0`
       时走**原来那一次** `pickAll(Random::engine)` —— 连随机流的消耗次数都不变,
       所以同一 seed 下的抽样序列逐位一致 (可以由 `--recent-share=1` 与改动前的读数对账)。
       打开它属于**换抽样分布**, 只能用读数验收 (clip / 年龄分位 / 等墙钟强度), 不能用"逐位相同"。
    */
    float recentShare = 1.0f;          /* 1.0 = 关 (逐位同旧); 0.8 = 80% 走近期窗口 */
    std::size_t recentWindow = 0;      /* 0 = 窗口 = 全池 (等价于关) */
    long long recentDraws() const { return recentDraws_; }
    double recentDrawShare() const
    {
        return (replayDraws_ > 0) ? ((double)recentDraws_ / (double)replayDraws_) : 0.0;
    }
    long long recentDraws_ = 0;
    /* 抽样下标的**唯一**入口 (CPU / GPU 两条路共用): 默认配置与改动前逐位相同。 */
    std::size_t nextReplayIndex(std::uniform_int_distribution<std::size_t> &pickAll);

    /*
       ================================================================
       [2026-11 D6 / D7] 在 `nextReplayIndex` 之上加两层**可选**约束
       ================================================================
       为什么必须包在同一个函数里: 池有**五个**抽样点 (CPU 学习 / GPU 学习 / 在线 / MT / BC),
       每个点各写一份"跳过哪些样本"的判据 ⇒ 迟早只有一份是对的。这里只留一个入口,
       两个覆盖面广的学习路径 (CPU/GPU 的 learnFromReplay) 都走它。

       * D6 `infoWeight` : 拒绝采样, 接受概率 = w / (1 + infoWeight), w = 1 + infoWeight·|target|
                            ← 默认 0 ⇒ 不消耗随机数, 逐位同旧。判据: `infoRejectShare()`。
       * D7 `reuseCap`   : `drawCount >= reuseCap` 的样本跳过 ← 默认 0 ⇒ 同旧。判据: `capSkips()`。
       两者同时打开时的顺序是"先信息量、再上限", 且**重试次数封顶 8** —— 池小/约束紧时
       宁可退回无约束抽样, 也不要让抽样卡死 (那会表现为"训练卡住"而不是报错)。
       ================================================================ */
    std::size_t pickReplayIndex(std::uniform_int_distribution<std::size_t> &pickAll);
    float infoWeight = 0.0f;              /* 0 = 关 (逐位同旧); 1.0 = 权重 1..2 */
    long long infoRejects() const { return infoRejects_; }
    long long infoPickAttempts() const { return infoPickAttempts_; }
    double infoRejectShare() const
    {
        return (infoPickAttempts_ > 0)
                   ? ((double)infoRejects_ / (double)infoPickAttempts_) : 0.0;
    }
    int reuseCap = 0;                     /* 0 = 关 (逐位同旧); k>0 = 每条最多被抽 k 次 */
    long long capSkips() const { return capSkips_; }
    long long infoRejects_ = 0;
    long long infoPickAttempts_ = 0;
    long long capSkips_ = 0;
    /* 权重的归一化分母 (池内 |target| 的最大值, 只增不减 ⇒ 迟滞是安全的: 只在分母偏小时
       权重被截到 1, 方向仍然正确) */
    float infoMaxAbsTarget_ = 0.0f;
    float infoMaxAbsTarget() const { return infoMaxAbsTarget_; }
    /* [2026-11 Q3] critic 优化器状态规模 (冻结期间必须恒定) */
    double criticMomentL1() const { return critic.momentL1(); }

    /*
       ================================================================
       [2026-11 D5] draw 时刷新 `p_old` (默认关; A/B 臂)
       ================================================================
       问题: `oldProb` 是**入库时**算的 (见 ppomcts_agent.cpp 的采集段)。于是池里的样本
       一旦变旧, `rho = p_new / p_old` 就跑到 `1±clipEps` 之外 ⇒ 每个坐标被裁成 0 ⇒
       这条 draw 付了前向+反向的钱却什么都没更新 (D0.3 的 `clipFraction` / `全裁样本`)。
       D3 把"抽到老样本的概率"降下来了 (clip 28.2% → 17.7%), 它降的是**剩余部分**。

       做法: 打开后在**采样之后、累积梯度之前**用当前 actor 重算该样本在其 `legalIdx`
       上的概率并写回槽位。rho 于是只反映"本批之内/最近一次使用以来"的漂移。

       ⚠ **一条必须写下来的数学后果**: `learnFromReplay` 无论抽多少批都**只做一次**
       优化器更新 (rl/ppo.cpp 的 applyGradients), 而刷新之后 `p_old ≡ p_new` ⇒
       `rho ≡ 1` ⇒ 裁剪项**永不触发** ⇒ 策略项退化成纯交叉熵。
       也就是说: **在当前"每批一步"的设定下, 刷新 p_old 等价于关掉信任域**。
       所以这一项的真实含义不是"优化", 而是"把'老样本 → 零梯度'换成'老样本 → 全速 CE'"
       —— 到底哪个好只能用对局验收, 不能用读数; 读数只能证明"它确实这么做了"
       (判据: `clipFraction` → ≈0% 且 `全裁样本` → ≈0%)。
       成本: 每条 draw 多一次 forward (D0.2 实测一条重放 ≈41 ms, 前向约占其中一小半)。
    */
    bool refreshOldProb = false;
    long long refreshes() const { return refreshes_; }
    long long refreshes_ = 0;
    /* 用当前 actor 重算一条样本的 p_old (只在 refreshOldProb 打开时被调用) */
    void refreshOldProbOf(ReplaySample &s);

    /*
       ================================================================
       [2026-11 M1] 优化器: RMSProp (默认) / Adam
       ================================================================
       默认 `false` ⇒ 与改动前**逐位相同** (走的还是 `RMSPropMode`, 参数一个没动)。
       打开之后 actor 与 critic 都改走 `Net::AdamMode` —— 它与 `RMSPropMode` 接受
       **同一套裁剪口径参数**, 所以两个优化器的差别只剩下更新规则本身 (不掺裁剪差异)。

       参数 (与论文命名相反, 见 `Net::AdamMode`):
         * `adamBeta1` = **一阶矩**衰减 (论文 β1), 默认 0.9;
         * `adamBeta2` = **二阶矩**衰减 (论文 β2), 默认 **0.95** —— 刻意取比 0.999 短:
           方差记忆 ~20 步而不是 ~1000 步, 于是目标尺度变化时跟得上 (本工程是**非平稳**
           任务: 自对弈目标一直在动, 还有塑形 α 退火)。长动量 (β1) 才是这段要小心的地方。
       ⚠ `sharedTrunk_` 口径暂不支持 —— 那个分支里保留了显式分支与读数, 不做静默回退。
       ⚠ 优化器状态 (`m / v / alpha_ / beta_`) 是**每张网络实例**的: 后台训练每轮新建 clone
         就会从 t=1 重来 (与 D1 的池不同, 这些状态目前**不跨轮**)。
       ⚠ 验收提醒: |ΔV| 这类**位移**读数对步数不单调 (实测 12→24→48→96 步给
         0.119→0.253→0.152→0.174, V 会穿零) ⇒ 判断 Adam 好坏必须看**方向/多探针/对局**,
         不能只看位移大小。
    */
    bool useAdam = false;
    float adamBeta1 = 0.9f;
    float adamBeta2 = 0.95f;
    /*
       ================================================================
       [2026-11 M1b] 权重衰减系数 (默认 0.001 = 与改动前**逐位相同**)
       ================================================================
       先把一件事说清, 否则"要不要上 AdamW"这个问题会被问错方向:
       `Optimize` 里所有更新式都是 `w = (1−gamma)·w − <自适应步>` —— 衰减**乘在权重上、
       不参与梯度**。这正是 **AdamW 的"解耦衰减"** 形式, 而**不是** AdamL2
       (`g += wd·w` 会被逐坐标归一重新缩放, 那是 AdamW 要修的病)。
       也就是说: **本工程结构上已经是 AdamW**, 换名字不会有任何变化。

       真正的差别在**系数的口径**, 两者差两个数量级:
         * 本工程: `gamma` 是**每步绝对收缩率** (0.001 = 每步 0.1%), 与 lr 无关;
         * 官方 AdamW: `lr · lambda` (例如 1e-3 × 0.01 ≈ 1e-5 每步)。
       而且本工程的归一化步长**恰好也是 ~lr = 0.001** ⇒ 衰减与学习在**同一量级**竞争,
       这是本工程独有的性质 (标准 AdamW 里衰减比步长小 100 倍)。

       所以值得测的不是"换 AdamW", 而是"**0.001 这个衰减是不是太大**"。
       `test_ppomcts` 测试 17[a] 记过一个直接后果: 冻结 critic 时若不把 decay 也归零,
       权重每步缩 0.1% ⇒ 12 步后 V(s) 就能测出差。
    */
    float weightDecay = 0.001f;
    /* 打开了 Adam 却走了共享 trunk (暂不支持) 的次数 —— 必须可读, 不许静默回退 */
    long long adamSharedTrunkFallbacks() const { return adamSharedTrunkFallbacks_; }
    long long adamSharedTrunkFallbacks_ = 0;
    void resetUtilizationCounters()
    {
        replayAdds_ = 0;
        replayDraws_ = 0;
        gpuLearnSteps_ = 0;
        for (int i = 0; i < kReplayAgeBuckets; i++) { ageHist_[i] = 0; }
    }
    long long replayAdds_ = 0;
    long long replayDraws_ = 0;
    long long gpuLearnSteps_ = 0;
    long long ageHist_[kReplayAgeBuckets] = { 0 };

    /* 清掉 MoE 门控批统计, 让负载均衡辅助损失只反映本批的训练前向 */
    void resetMoeBatchStats();
    /*
       ================================================================
       [2026-10] 批边界的两步: 先"结算本批", 再"注入辅助损失"
       ================================================================
       为什么必须有这两个函数而不是把逻辑塞进 applyGradients(): 批统计 (`usageBatch` /
       `batchForwardCount`) 的**生命周期**是"上一次 resetMoeBatchStats() 到下一次",
       而能读它的两个消费者要求的时机不同:

         * `addAuxGradient(coef)`  —— 必须在**读完之后自己清空** (它的实现末尾就清了),
           所以它只能在批的最后被调用**一次**;
         * `updateLossFreeBias()` —— 同样读"本批各专家被选中多少次", 但它**不清**统计。
           因此它必须排在 addAuxGradient **之前**, 否则读到的是全 0。

       `finalizeMoeBatch()` 就是"按正确顺序做这两件事"的唯一入口, 且**默认配置下是空操作**
       (`lossFreeBias=false` 时既不累计也不注入任何东西 —— 保持与改动前逐位相同)。
       调用点: `learnFromReplay` / `learnSelfPlay` / `trainStep` 在 `applyGradients` 之前。
    */
    void finalizeMoeBatch();
    /*
       [2026-12] 把 `deferDWGrad()` 期间 MHA 攒下的权重梯度一次性刷进 g.*
       （遍历 actor / critic / sharedTrunk 三条链的 `flushDeferredGrad()`）。
       调用点: `learnFromReplay` 的批尾（在 `applyGradients` 之前）。
    */
    void flushDeferredGradAll();
    /* 只做偏置控制回路那一半 (可单独调用; 见 finalizeMoeBatch 的说明) */
    void applyMoeBiasUpdate();
    /*
       ================================================================
       [2026-10] 把两层骨干的门控换成三层 MLP: `d_model -> hidden (tanh) -> E`
       ================================================================
       与 `RL::SparseMoE::enableMlpGate` 同一套机制 (线性门控只能用 E 张超平面切状态
       空间; 真实棋局状态的方向几乎共线 ⇒ 表达力先于均衡成为瓶颈)。

       ⚠ **必须在任何前向之前调用** —— 它会重建并重新初始化门控权重。
       ⚠ **会让存量权重作废**: 线性门控是 `wg (E,d_model)`, MLP 门控是
         `wg1 (hidden,d_model) + wg2 (E,hidden)`, 形状不同 ⇒ `Net::load` 的参数量守卫
         明确拒绝, 只能从随机初始化重练 (`SparseMoE::read` 还会检查 `#GATE:mlp:<h>`
         自描述标记, 所以"MLP 权重喂给线性网络"不会静默错位)。
       ⚠ 它**不是**负载均衡的手段: 受控实验里 MLP 门控买到路由纯度 +0.15~0.31, 同时
         把 MaxVio 从 0.30 推到 1.43~1.79。正确用法是与 `moeLossFreeBias` **配对**
         (前者管路由得更准, 后者管负载别塌)。见
         `chinesechess/docs/moe_gate_experiment_2026_10.md` 的 §0/§7。
       ⚠ 幂等只在"意图"层面 (已经是 MLP 就直接返回): "同一个 hidden 重复调用"由调用方
         (agent 的 `gateMlpHidden`) 去挡。真正的要求是**只调一次、在任何前向之前**。
    */
    void enableMlpGate(int hidden);
    /* 只累积梯度 (前向 + 反向), 不碰优化器 */
    void accumulateGrad(const Tensor &state, const Tensor &actionTarget, float valueTarget,
                        float policyWeight = 1.0f);

    /*
        ================================================================
         R2 (2026-09): 训练侧也只算合法列
        ================================================================
        `accumulateGrad` 那条路每条样本都要: 把 8100 维策略头整个算一遍 (前向 + 反向),
        再对**全部** 8100 个槽位做 softmax, 交叉熵的分母因此把概率质量也分给了非法槽位
        (于是合法集上的质量 Z < 1, R1 测到的 Z 均值 0.51–0.59 就是这件事).

        这里换成: 骨干跑到 h -> 头只算 legalIdx 那几行 -> **只在合法集上 softmax** ->
        CE 对合法 logits 的解析梯度正好是 `p - t` -> 只更新合法行的权重、只从合法行
        反传梯度 (再往下走 `Net::backwardFrom`)。

        这是**换学习问题**, 不是等价优化 (见 chinesechess/docs/issues_review.md 的 R2 一节):
        合法集上的概率和为 1 (Z ≡ 1), 非法槽位不再被训练也不再参与归一化。

        legalIdx 必须与该局面的全部合法着法一致; target (targetIdx/targetProb) 是它
        的子集 (访问分布)。目标没覆盖到的合法着法目标值为 0 = "不该走", 这正是我们
        想要的信号。legalIdx 为空、头不支持稀疏、或没有梯度缓冲时**自动回退**到
        `accumulateGrad` 的全量口径。
    */
    void accumulateGradSparse(const Tensor &state,
                              const std::vector<int> &legalIdx,
                              const std::vector<int> &targetIdx,
                              const std::vector<float> &targetProb,
                              float valueTarget,
                              /*
                                信任域 (可省): 与 legalIdx 等长的**旧策略**概率。
                                给出时策略项从"纯交叉熵"换成 PPO 的裁剪代理目标
                                  L = -min(rho*A, clip(rho,1±eps)*A),  rho = p_new/p_old
                                再加上熵奖励项 (entropyCoef)。
                                省略时行为与改版前逐位相同 (纯交叉熵)。
                              */
                              const std::vector<float> &oldProb = std::vector<float>(),
                              /*
                                 ============================================================
                                 [2026-12] **策略目标分家**: 这两个参数只在
                                 `policyObjective == PolicyObjective::ClippedPpo` 时被读。

                                   `sampledAction` : 这一手**实际走了哪个动作**(绝对下标);
                                                     缺(-1) ⇒ 该样本不产生策略梯度并计数,
                                                     绝不拿访问分布的 argmax 顶替。
                                   `advantage`     : 该步的优势 A_t (GAE / MC−V / 搜索Q−V 都行,
                                                     语义由调用方定)。
                                 ============================================================
                              */
                              int sampledAction = -1,
                              float advantage = 0.0f);

    /*
       R2 总开关 (默认开)。关掉就退回"全量 8100 维 softmax + 全量目标"的旧学习问题 ——
        留给 A/B 用, 也是"两种口径下同一批数据怎么学"的对照。
    */
    bool maskedTrainHead = true;

    /*
       ================================================================
       [2026-10] 行为克隆 (BC): **只更新 actor, critic 一个字节都不动**
       ================================================================
       为什么单独一对入口, 而不是"把 accumulateGradSparse 的 valueTarget 传 0":
       那条路**一定会**跑一次 critic 前向 + 反向 (rl/ppo.cpp 的末尾几行), 于是
       "BC 不碰价值头"这条承诺就只能靠约定, 而不能靠结构与测试。这里把 critic
       整段摘掉, 于是它是一条**可断言**的性质 (test_bc 用权重校验和钉住)。

       三条口径 (与 PPO 的在线学习**刻意不同**, 这是监督学习):
         * **纯交叉熵**: 信任域 (clipEps / ratio) 与熵奖励都是 PPO 的机制 ——
           BC 没有"旧策略"这回事, 也不该用熵奖励去偏离老师。所以 BC 路径**不读**
           `clipEps` / `entropyCoef` (它们仍是在线路径的旋钮)。
         * **合法列口径 (R2)**: 走 forwardTrunk + sparseLogits, softmax 的分母是
           该局面的**完整合法集** (Z ≡ 1) —— 与在线训练同一个学习问题, 于是
           "BC 预训练出来的先验"与"在线继续训下去"是同一个归一化口径。
           `maskedTrainHead=false` 或稀疏路径不可用时退回**全量 8100 维**口径
           (那正是 `bench_ppo_distill --actor=1` 在 2026-09 用的那一条, 留作对照臂;
           两个口径的概率尺度差一个 1/Z, 而 Z 依赖网络状态: 随机初始化的网络上实测
           **0.006**, 旧口径 bc 权重上实测 **0.51~0.59** —— 任何情况下都不可混用权重
           做增量对比)。
         * **MoE 辅助损失只注入 actor**: critic 这一批根本没有前向, 它的门控批统计
           是**别的批**的残留 —— 注进去等于用别的批的负载去推 critic 的路由。

       调用序列 (批的边界是硬约束): `resetMoeBatchStats()` ->
       N 次 `bcGradSparse` -> 一次 `bcApplyGradients(lr)`。
    */
    /*
       BC 一次梯度累积的**结果** (为什么用枚举而不是 bool: 三种情形的后续处理完全
       不同 —— 稀疏口径是生产路径, 全量口径是对照臂, 目标落空是**必须报警的缺陷**;
       用一个 bool 表达它们必然在读日志时丢掉信息)。
    */
    enum class BcOutcome {
        Sparse = 0,      /* 走了合法列掩码口径 (R2), 参与了一次 actor 反向 */
        Dense,           /* 退回全量 8100 维口径 (对照臂 / 头不支持稀疏) */
        TargetMissed     /* **目标不在合法集里**: 丢弃这条样本, 计数, 不反向 */
    };
    /*
       ================================================================
       [2026-12-18 §T5] **三个辅助任务的目标**（一条样本可以同时带多个）
       ================================================================
       用户口径: "辅助任务（如站在对方位置思考决策）" + "可以加入棋局局面评估预测、
       危险棋子预测"。三条都是**自监督**（目标都在轨迹里 / 在状态编码里），不需要额外搜索:

         1. `opp*`     对手决策预测（站在对方位置思考）:
                      目标 = 对手在**下一步**的决策分布, 合法集 = 那一步的完整合法集。
         2. `posEval`  **局面评估预测**: 目标 = 走子方视角的势能 Φ(s_t) ∈ (−1,1)
                      (`Chess::evaluatePositional()` 的 tanh 归一; 即经典评估器的蒸馏)。
                      ⚠ 这条信号**不是**价值头那份 (价值头学的是折现回报 G);
                        两者一个"看得懂局面"、一个"看得懂胜负", 目标函数不同。
         3. `danger`   **危险棋子预测**: 目标 = 对手下一步落点上**站着我的哪个子**
                      (90 格 one-hot, 或"不丢子"那一类)。
                      为什么这条值得做: 状态编码里只有"我这格被攻击"的平面, 而"对手
                      下一步会不会真的吃到它"要靠预测对手的着法 —— 网络自己必须把
                      "对手的意图"与"我的悬子"两件事凑起来才算得对。
       ================================================================
    */
    struct BcAuxTargets {
        /* 1) 对手决策预测（稀疏: 合法集 + 目标分布） */
        const std::vector<int>   *oppLegalIdx = nullptr;
        const std::vector<int>   *oppTargetIdx = nullptr;
        const std::vector<float> *oppTargetProb = nullptr;
        float auxOppCoef = 0.0f;
        /* 2) 局面评估预测: Φ(s_t), 走子方视角 */
        bool  hasPosEval = false;
        float posEvalTarget = 0.0f;
        float auxEvalCoef = 0.0f;
        /* 2-bis) [§T2] 终局势能预测: Φ(s_N), 该步走子方视角 */
        bool  hasTermEval = false;
        float termEvalTarget = 0.0f;
        float auxTermEvalCoef = 0.0f;
        /* 3) 危险棋子预测（我方将要被吃的棋子）: 合法集 = 我方棋子格 ∪ {不丢子}, 目标 = 一枚 */
        bool  hasDanger = false;
        const std::vector<int> *dangerMask = nullptr;   /* 我方棋子格 (softmax 的合法集) */
        int   dangerTarget = -1;                        /* 被吃的格子; -1 = 不丢子 (类 90) */
        float auxDangerCoef = 0.0f;
        /* [§T3] 对手下一步的战术事件 (4 类) */
        bool  hasTactics = false;
        int   tacticsClass = 0;
        float auxTacticsCoef = 0.0f;
        /* [§T5] 终局方式 (5 类) */
        bool  hasEnd = false;
        int   endClass = 0;
        float auxEndCoef = 0.0f;
        bool any() const
        {
            return (auxOppCoef != 0.0f && oppLegalIdx != nullptr && oppTargetIdx != nullptr &&
                    oppTargetProb != nullptr && !oppLegalIdx->empty() &&
                    !oppTargetIdx->empty() &&
                    oppTargetIdx->size() == oppTargetProb->size()) ||
                   (hasPosEval && auxEvalCoef != 0.0f) ||
                   (hasTermEval && auxTermEvalCoef != 0.0f) ||
                   (hasDanger && auxDangerCoef != 0.0f) ||
                   (hasTactics && auxTacticsCoef != 0.0f) ||
                   (hasEnd && auxEndCoef != 0.0f);
        }
    };
    BcOutcome bcGradSparse(const Tensor &state,
                           const std::vector<int> &legalIdx,
                           const std::vector<int> &targetIdx,
                           const std::vector<float> &targetProb,
                           /*
                              [2026-12-18 §T2 AWR] **逐样本权重**（Advantage-Weighted
                              Regression 的 exp(A/β)）: 只乘在这一条样本的 dlogit 上
                              (`dlogit[i] = w·(p_i − t_i)`), 于是"加权交叉熵"的梯度。
                              ⚠ 默认 **1.0f** ⇒ `1.0f * x == x`
                              ⇒ 既有路径（BC / DAgger）**逐位不变**。
                              ⚠ 只在**稀疏(合法列掩码)口径**下生效 —— 全量/回退那一支
                              (`bcGradDense`) 无法用"缩小目标"表达加权 CE (p − w·t ≠ w(p − t)),
                              所以 `weight != 1.0f` 走到回退时**丢弃该样本并计数**
                              (`awrDenseRefused`), 而不是静默按 1.0 学。
                           */
                           float weight = 1.0f);
    /*
       [2026-12-18 §T5] 带辅助任务的重载: 与上面那个**同一条数值路径**, 只是把辅助损失的
       dL/dh 与策略头的 dL/dh 相加后**一次**反传 (`aux.any() == false` 时与上面逐位相同)。
       为什么单独一个重载而不是继续往参数表里塞: 目标已经是一个 7 字段的结构, 塞进签名里
       每个既有调用点都要多读 7 个默认参数才能确认"我没改口径"。
    */
    BcOutcome bcGradSparse(const Tensor &state,
                           const std::vector<int> &legalIdx,
                           const std::vector<int> &targetIdx,
                           const std::vector<float> &targetProb,
                           float weight,
                           const BcAuxTargets &aux);
    /* 全量口径的 actor 交叉熵 (对照臂 / 稀疏路径不可用时的回退) */
    void bcGradDense(const Tensor &state, const Tensor &target);
    /* 应用累积的 BC 梯度: 只更新 actor, 只写 lastActorLoss */
    void bcApplyGradients(float lr);
    /*
       ================================================================
       [2026-12-18 §T2] **AWR：Advantage-Weighted Regression**（off-policy 加权回归）
       ================================================================
       动机（参考麻将 agent Tjong 一类"监督 + 自对弈"的混合路线，以及 AWR 原文
       Peng et al. 2019）：PPO 的 ratio/裁剪在**回放池里有大量陈旧样本**时很脆；
       AWR 把策略更新换成一个**纯监督**的目标：

           max_θ  E_{(s,π)~回放} [ w(s) · CE(π_target(s), π_θ(s|·)) ],
           w(s) = exp( clamp( (G(s) − V(s)) / β , −clip , +clip ) )

       好处（本仓库为什么值得试）：
         * 它**没有** ratio 裁剪、没有 KL 项 ⇒ 与 `bcGradSparse` 同一套数值路径
           （已由 test_bc 的解析梯度闸门钉住），可以拿现成的 masked softmax；
         * 它的权重是"优势越大越像监督"，在**和棋占大头**的象棋里天然给"赢面"
           样本更高权重（与 §T3"和棋稠密化"配套）；
         * 它与 `bcGradSparse` 共用实现 ⇒ 出问题只在"权重怎么算"这一处。
       ⚠ 默认**不动任何既有路径**：`awrLearnFromReplay` 只有显式调用才会跑到
         （AWR 的开关是 `PPOMCTSAgent::awrEnabled`，默认 false）。
       ================================================================
    */
    bool awrLearnFromReplay(std::size_t batchSize, int epochs, float lr,
                            float beta, float weightClip);
    /*
       [2026-12-18 §T2-fix] AWR 里**价值头也要训**（默认开）。

       为什么必须补这一条（不是"顺手加的"）：AWR 的权重是 `w = exp((G − V(s))/β)`，
       `V(s)` 来自 critic；而 `bcGradSparse` + `bcApplyGradients` **只动 actor** ⇒
       只用它的话, critic 在这一支里**一个字节都不动**, 优势永远是一个冻结的 V 算出来的。
       实测症状: `train_ppo` 的报告在这一支里打出"优化器步数: 0 步"（它读的是在线
       `learningSteps` 计数, 而 AWR 走 BC 那条优化器），而**权重其实已经变了**
       （哈希不同）—— 读数与事实不一致, 这是本仓库明确禁止的那种读数。
       现在: 批内所有 `A` 用**更新前**的 V 算（否则同批样本的权重尺度会被中途改掉）,
       批尾再做一次价值回归（`valueGrad` 逐条 + `valueApplyGradients`，目标 = `valueTarget`,
       与在线口径同一个目标）。
       ⚠ `awrTrainCritic=false` 可以退回"只训 actor"（做消融用）；默认 true。
    */
    bool awrTrainCritic = true;
    long long awrSteps = 0;   /* AWR 实际做了多少次优化器更新 (报告用; bcSteps 那一族之外) */
    /*
       AWR 的读数（只读累计；口径=上面那个公式）：
         awrSamples       : 真正参与更新的样本数
         awrSkippedNoLegal: 因"没有完整合法集"被跳过的样本数（回退口径无法加权）
         awrWeightSum     : Σw（批平均权重 = awrWeightSum / awrSamples）
         awrWeightMin/Max : 实际用到的权重端点（**必须打出来**：β 选错时全挤在一个端点）
         awrLossSum       : Σ (w·CE) —— 与 awrWeightSum 一起给出"加权后的批平均 CE"
    */
    long long awrSamples = 0;
    long long awrSkippedNoLegal = 0;
    double awrWeightSum = 0.0;
    double awrWeightMin = 0.0;
    double awrWeightMax = 0.0;
    double awrLossSum = 0.0;
    /*
       [2026-12-19 §T24] **最近一次** AWR 批的读数（累计的 awrWeightMin/Max 会被早期离群值
       钉死，看不出"权重塌到 1.0"这个随时间的趋势）。这一组是每批覆盖写的：
         awrLastWMin/Max/Mean : 这一批实际用到的权重区间与均值
         awrLastAdvAbsMean    : 这一批 |G − V| 的平均值（**能不能塌到 1.0 就看它**）
         一旦 critic 把 G 拟合得很好 ⇒ |G−V|→0 ⇒ w=exp(A/β)→1 ⇒ AWR 退化成无权重 BC。
         这就是"要不要训 critic"这个问题的判据，所以必须打出来。
    */
    double awrLastWMin = 0.0;
    double awrLastWMax = 0.0;
    double awrLastWMean = 0.0;
    double awrLastAdvAbsMean = 0.0;
    double awrLastVMean = 0.0;
    double awrLastGMean = 0.0;
    long long awrLastCount = 0;
    /*
       [2026-12-19 §T24] AWR 的**优势基线来源**：
         0 (默认) : `V(s)` = 当前 critic 的输出 (原口径, 逐位不变)
         > 0      : **不走 critic** 的 EMA 基线 — 每样本 `ref ← (1−rate)·ref + rate·G`,
                    `A = G − ref`。用来把"w 经 V 耦合塌向 1.0"与"critic 批尾回归本身"
                    分开归因 (见 ppomcts_agent.cpp 的环境变量注释 / docs §10.9)。
       ⚠ 打开后**少一次 critic 前向/样本**（基线不再查网），所以这两条路的耗时也不同。
    */
    float awrAdvBaselineRate = 0.0f;
    double awrRefV = 0.0;
    long long awrRefVCount = 0;

    /*
       BC 的读数 (**只读累计**, 不参与任何计算):
         bcSamples      : 累积的 BC 样本数 (只数**真正参与更新**的那些)
         bcSteps        : 累积的 actor 优化器步数
         bcSparseSteps  : 走稀疏(R2 合法列)口径的样本数 —— 与 bcSamples 一起读才知道
                          "这批到底学的哪个口径" (退回全量时它不动, 而损失曲线不会说)
         bcTargetMisses : **目标不在合法集里**而被丢弃的样本数。这是 BC 最阴的一种
                          静默失败, 而且它**不是零梯度**:
                              t ≡ 0  =>  L = −Σ t·log π ≡ **0**   (损失读数完美)
                                        dL/dz = π − t = **π ≠ 0**  (梯度是"把该局面
                                        所有合法 logit 一起抬高", 对这条样本无效而
                                        对别的局面实实在在地改权重)
                          所以内核**丢弃**它并计数; 非零就说明**造样本那一层**的
                          视角/索引算错了。
    */
    long long bcSamples = 0;
    long long bcSteps = 0;
    long long bcSparseSteps = 0;
    long long bcTargetMisses = 0;
    double bcLossSum = 0.0;
    std::size_t bcSampleCount = 0;

    /*
       ================================================================
       [2026-11 V1] 价值头的监督: `valueGrad` / `valueApplyGradients`
       ================================================================
       现象 (这是这一节存在的**唯一**理由): 上面那对 BC 入口的承诺是"critic 一个字节
       都不动" —— 结构性承诺是对的, 但它留下一个洞: **监督训练出来的模型带着一个
       从没被训练过的价值头**。而这个价值头有两个实实在在的下游:
         1. MCTS 的**叶子估值** (`PPOMCTSAgent::evaluateLeafAtNode` 读的就是 V(s)):
            未训练的 V 让 1600 次模拟里的大部分"思考"都在拿噪声当评估;
         2. 思维链档位的 **C2 定招后复核** (`verifyPass`): 它拿 V(best) 与 V(次优)
            的**边际**当第二意见。2026-11-22 的配对读数里, 只开复核的那一臂是
            唯一整体得分率显著下降的臂 (50.5%, 配对 CI [−16.9,−1.1]pp):
            "复核"等于拿随机数当第二意见。
       所以这里补一对**与 BC 镜像**的入口:

         `bcGradSparse`  + `bcApplyGradients`  : 只动 actor  (承诺: critic 不动)
         `valueGrad`     + `valueApplyGradients`: 只动 critic (承诺: **actor 不动**)

       两条承诺都用**权重校验和**钉住 (test_bc 钉前者, test_value_head 钉后者)。

       口径 (这是**监督**, 不是在线):
         * 目标由调用方给 (`valueTarget`, 走子方视角, 端点是 ±1): AB 根分值归一化
           或终局 ±1 都行 —— 这里只吃数, 不生成标签;
         * 损失是**纯 MSE** (`Loss::MSE::df`, 与在线路径 critic 段逐字相同);
           没有 GAE、没有回报折现、不读 `clipEps`/`entropyCoef` —— 那些是在线路径的机制;
         * `clampValue` 照旧生效 (把它夹到 ±clampValue); 默认 2.0 对 [−1,1] 的目标
           不起作用, 但"两条路的夹法一致"这件事比省一次比较重要;
         * **非有限目标直接丢弃并计数** (`valueTargetSkips`), 不是"夹一下继续" ——
           一个 NaN 目标会污染价值头的权重, 而且是**静默**的。

       ⚠ 共享 trunk 口径下的取舍 (刻意的, 不是漏写): 只把梯度反到**价值头**,
         **不反到骨干**。理由:"只训价值头"这条承诺必须是真的 —— 反向进骨干就等于
         偷偷改 actor 的骨干 (策略立刻变了)。代价是价值头在一片**冻结的 h** 上学。
         要联合训练就该走 `accumulateGradSparse` —— 那才是它的语义。
       ================================================================
    */
    void valueGrad(const Tensor &state, float valueTarget);
    /*
       应用累积的价值头梯度: 只更新 critic (或共享口径的价值头), 只写 `lastLoss`。
       没有样本时**什么都不做** (不调优化器) —— 否则 RMSProp 会在上一条样本残留的
       梯度上再走一步, 那是一个静默的重复更新 (与 bcApplyGradients 的空批纪律一致)。
    */
    void valueApplyGradients(float lr);
    /* 价值头监督的只读累计 (与 bcSamples 一族同风格) */
    long long valueSamples = 0;         /* 真正参与更新的条数 */
    long long valueSteps = 0;           /* 优化器步数 */
    long long valueTargetSkips = 0;     /* 非有限目标被丢弃的条数 (必须为 0 才可信) */
    double valueLossSum = 0.0;          /* 批内 MSE 累加 (valueApplyGradients 取平均写 lastLoss) */
    std::size_t valueSampleCount = 0;   /* 批次内的样本数 (批边界由调用方控制) */

    /*
       [内部内核] 稀疏策略路径的前后半段。`accumulateGradSparse` (在线) 与
       `bcGradSparse` (BC) **共用**它们: 两条路的第一步与最后一步是同一件事, 各写
       一份必然漂移 (本工程记过很多次"改一处必须改两处"的账), 而中间那一步
       (dlogit 怎么算) 才是两者真正的差别。
       外部不要直接调用 —— 它们是实现细节, 不是 API。
    */
    bool sparsePolicyForward(const Tensor &state,
                             const std::vector<int> &legalIdx,
                             const std::vector<int> &targetIdx,
                             const std::vector<float> &targetProb,
                             std::vector<float> &probs,
                             std::vector<float> &tgt,
                             double &ce,
                             bool &degenerate);
    void sparsePolicyBackward(const Tensor &state,
                              const std::vector<int> &legalIdx,
                              const std::vector<float> &dlogit);
    /*
       [2026-12-18 §T5] 把一个 FC 头的稀疏梯度**累积**进 `eiAccum`（而不是立刻反传）。
       为什么要这一层: 辅助头与策略头吃的是**同一个 h**, 于是它们的 dL/dh 必须先相加、
       再走**一次**骨干反向 —— 分开反两次 = 骨干反向成本翻倍, 而且累加顺序会掩盖
       "两份梯度是否都进来了"。`sparsePolicyBackward` 就是它的薄包装 (行为逐位不变)。
    */
    static void headBackwardSparse(RL::iFcLayer *head, const Tensor &h,
                                   const std::vector<int> &legalIdx,
                                   const std::vector<float> &dlogit,
                                   std::vector<float> &eiAccum);
    /*
       [2026-12-18 §T5] 辅助任务 ("站在对方位置思考决策") 的一步梯度:
       输入 h（已经算好的骨干特征, 由调用方给出）, 目标是**对手下一步**的稀疏策略分布。
       返回 false = 没建这个头 / 目标没落在合法集里（后者计数, 不学）。
       ⚠ 它**只**动 `auxOpp_` 的权重梯度与写进 `eiAccum` 的 dL/dh; 不碰 actorP 的策略头。
    */
    bool auxOppGradSparse(const Tensor &h,
                          const std::vector<int> &oppLegalIdx,
                          const std::vector<int> &oppTargetIdx,
                          const std::vector<float> &oppTargetProb,
                          float coef,
                          std::vector<float> &eiAccum);
    /*
       [2026-12-18 §T5] 另外两个辅助头的一步梯度（同样的契约: 只动自己的权重 + 把
       dL/dh 累加进 `eiAccum`; 形状不符/未建头 ⇒ 计数并返回 false, 不静默学错东西）:
         `auxEvalGrad`   : h → 1 (Tanh), 目标 = Φ(s_t) ∈ (−1,1), 损失 = coef·(y−t)²
         `auxDangerGrad` : h → 91 (**我方棋子格 ∪ {不丢子} 上的 softmax, 单类 CE**),
                           目标 = "我方将要被吃的棋子"在 s_t 时的格子 (或 90 = 不丢子)
    */
    bool auxEvalGrad(const Tensor &h, float target, float coef,
                     std::vector<float> &eiAccum);
    /* [§T2] 终局势能预测: 与 auxEvalGrad 同一套 (Tanh(h→1) + coef·(y−t)²), 只是另一张网/另一条读数 */
    bool auxTermEvalGrad(const Tensor &h, float target, float coef,
                         std::vector<float> &eiAccum);
    bool auxDangerGrad(const Tensor &h, const std::vector<int> &maskCells, int targetCell,
                       float coef, std::vector<float> &eiAccum);
    /*
       [2026-12-19 §T3/§T5] 两个**低维分类**辅助头的一步梯度（Softmax CE, 类别数固定）:
         `auxTacticsGrad` : h → 4（对手下一步: 无 / 吃我子 / 将我 / 两者）
         `auxEndGrad`     : h → 5（终局方式: 我胜 / 我负 / 和·重复 / 和·限着 / 和·其它）
       ⚠ 两类都是"未来才知道"的标签（判据 1），且类别频率都是 10~40% 级 —— 没有危险头
         那种 0.5% 的基率病。越界类别 ⇒ 丢弃并计数。
    */
    bool auxTacticsGrad(const Tensor &h, int cls, float coef, std::vector<float> &eiAccum);
    bool auxEndGrad(const Tensor &h, int cls, float coef, std::vector<float> &eiAccum);
    /*
       [2026-11 O17] dL/dlogit 的**唯一**算法 (ratio 裁剪 + 熵项 + 纯 CE 三种口径)。

       抽成独立函数是因为"共享 trunk"这一支也需要同一份 dlogit: 它与分离口径的差别
       只有"梯度往哪里走" (共享: 与价值头的 dL/dh 相加后一次进骨干; 分离: 直接
       backwardFrom), **算法一个字都不能变**。写成两份必然漂移 —— 与本文件上面那对
       内核函数同一条理由。
       `degenerate` = 合法集上的指数和不是有限正数 ⇒ 调用方必须让 dlogit 恒为 0。
    */
    void policyDlogit(const std::vector<float> &probs,
                      const std::vector<float> &tgt,
                      const std::vector<float> &oldProb,
                      bool degenerate,
                      std::vector<float> &dlogit);
    /* 把累积的梯度一次性应用 (注入 MoE 辅助损失 -> RMSProp), 然后清零 */
    void applyGradients(float lr);

    void addReplay(const Tensor &state,
                   const std::vector<int> &actionIdx,
                   const std::vector<float> &actionProb,
                   float valueTarget,
                   /* R2: 该局面的完整合法着法 (可省; 省了就是旧的全量口径) */
                   const std::vector<int> &legalIdx = std::vector<int>(),
                   /*
                     信任域: 采集时策略在 legalIdx 上的概率 (与 legalIdx 等长, 可省)。
                     省略 = 这一条不参与 ratio 裁剪 (退化成纯交叉熵), 调用方应尽量给。
                   */
                   const std::vector<float> &oldProb = std::vector<float>(),
                   /*
                      [2026-12-18 §T5] 辅助任务目标（对手在下一步的决策）。三项都可省;
                      省掉 = 这条样本不参与辅助损失。长度/覆盖性不符会被**丢掉并计数**
                      (见 ReplaySample::hasOppAux), 不会静默用半份目标去学。
                   */
                   const std::vector<int> &oppLegalIdx = std::vector<int>(),
                   const std::vector<int> &oppTargetIdx = std::vector<int>(),
                   const std::vector<float> &oppTargetProb = std::vector<float>(),
                   /* [2026-12-18 §T5] 局面评估预测 / 危险棋子预测的目标（可省） */
                   bool hasPosEval = false,
                   float posEvalTarget = 0.0f,
                   bool hasDanger = false,
                   const std::vector<int> &dangerCells = std::vector<int>(),
                   /* [2026-12-19 §T1] 危险头的 softmax 合法集(我方棋子格) + 目标格(-1=不丢子) */
                   const std::vector<int> &myCellMask = std::vector<int>(),
                   int dangerTarget = -1,
                   /* [2026-12-19 §T2] 终局势能预测的目标 Φ(s_N) (该步走子方视角) */
                   bool hasTermEval = false,
                   float termEvalTarget = 0.0f,
                   /* [2026-12-19 §T3/§T5] 战术事件类别 (0..3) / 终局方式类别 (0..4) */
                   bool hasTactics = false,
                   int tacticsClass = 0,
                   bool hasEnd = false,
                   int endClass = 0,
                   /* [2026-12] 真 PPO 要用的两个字段 (只在 policyObjective==ClippedPpo 时读) */
                   int sampledAction = -1,
                   float advantage = 0.0f);
    /*
       从回放池随机采样 batchSize 条、过 epochs 遍, 累积梯度后做**一次**优化器更新。
       返回 false 表示池子不够大或 epochs<=0 (什么都没做)。
       两处 loss 上报取**批平均**(与 DQN 报平均 TD 误差同一个口径)。
    */
    bool learnFromReplay(std::size_t batchSize, int epochs, float lr);

    /* ================= GPU 学习路径（opt-in，默认关闭）=================
       打开后 `learnFromReplay` 会先把这一批样本**攒成批**，在设备上做前向+反向
       （多 epoch 用 `+=` 累加），梯度回读后仍然调用**同一个** `applyGradients(lr)`
       —— 裁剪/衰减/辅助损失的口径与 CPU 路径完全同源。
       结构不匹配（共享 trunk、非 TB-MoE 骨干、维度不符、批太大）或设备不可用时
       **自动回退** CPU 逐样本路径；`lastLearnUsedGpu()` 报告实际走了哪条。 */
    void enableGpuLearning(bool on) { gpuLearn_ = on; }
    bool gpuLearningEnabled() const { return gpuLearn_; }
    bool lastLearnUsedGpu() const { return lastLearnUsedGpu_; }

    /* 学习步结束后是否**每步**把设备权重下载回主机。
       默认 false（设备为权威副本，训练步里零搬运 —— 这是拿到加速的前提）；
       主机侧要用权重（CPU 推理、存档、worker 同步）之前调 `syncGpuWeightsToHost()`。 */
    void setGpuSyncEachStep(bool on) { gpuSyncEachStep_ = on; }
    /* 把设备上的**权威权重**下载回主机（MoE + 两个头；一次 152 MB）。 */
    bool syncGpuWeightsToHost();
    /* **设备侧批量推理**：权重常驻、一批一次往返。`count` 必须 == 建链时的批大小，
       `out` 收 `count × actionDim` 的策略分布（与 CPU 前向逐行 TV ≤ 2e-3 已验）。 */
    bool predictBatchGpu(const float *states, std::size_t count, float *out);
    bool hasGpuLearnState() const { return gpuState_ != nullptr; }

    bool gpuLearn_ = false;
    bool lastLearnUsedGpu_ = false;
    bool gpuSyncEachStep_ = false;
    struct GpuLearnState;
    std::shared_ptr<GpuLearnState> gpuState_;   /* 不完整类型：ppo.h 不引入 OpenCL */
    /* 返回 false = 本步没走设备（调用方随后跑 CPU 路径）。 */
    bool learnFromReplayGpu(std::size_t batchSize, int epochs, float lr);
    std::size_t replaySize() const { return replay.size(); }
    void clearReplay()
    {
        replay.clear();
        replayMasked_ = 0;
        replayWithRatio_ = 0;
    }
    /*
       取走整个回放池并把自己清空 (deque 的 swap 是 O(1))。

       多线程分身训练用它把样本从 worker 交给共享池: worker 用自己的 agent 跑自对弈
       (replayBatchSize=0 时 commitEpisode 只入池不学习), 每局结束后把池子整体搬走。
       刻意不在 RL::PPO 里加锁 —— 让这个类保持单线程, 由调用方决定怎么并发。
    */
    std::deque<ReplaySample> takeReplay()
    {
        std::deque<ReplaySample> out;
        out.swap(replay);
        /* [2026-11 Q5] 池被搬空 ⇒ 池内容相关的计数一起归零 (否则设备路径会误判"池里还有 masked 样本") */
        replayMasked_ = 0;
        replayWithRatio_ = 0;
        return out;
    }

    /*
       ================================================================
       [2026-11 D1] `adoptReplay`: 把**外部持有**的池内容接进来 (swap 语义, O(1))
       ================================================================
       为什么需要它: 后台训练每轮新建一个 `PPOMCTSAgent clone` (`chessboard_bgtrain.cpp`),
       而回放池是 `RL::PPO` 的实例成员 ⇒ **一轮结束池随 clone 析构** —— 一轮 ≈89 s 的
       搜索产物只被学 1.07 次就被扔掉 (见 chinesechess/docs/optimization_master_plan_2026_11.md D1)。
       把池的载体提到 `ChessBoard`, 每轮"交出去 → 训练 → 收回来"即可跨轮复用。

       ⚠ 三件事必须在接管的**同一处**做完, 否则读数是错的 (本工程的头号 bug 类是静默错口径):
         1. **口径画像计数** (`replayMasked_ / replayWithRatio_`) 要按实际内容**重算** ——
            它们描述"池里有什么", 换了一批样本就必须跟着变 (Q5 的设备闸门靠它们决策);
         2. **发号器 `replayAdds_` 要推到 ≥ 池内最大 `addSerial`** —— 否则年龄算出负数,
            会被压进桶 0, 于是"池年龄"读数会假装一切都是新鲜的;
         3. `replayDraws_` 不归零 (它是**累计**的"被学了几次", 跨轮才有意义)。
    */
    void adoptReplay(std::deque<ReplaySample> &ext)
    {
        replay.clear();
        replay.swap(ext);
        replayMasked_ = 0;
        replayWithRatio_ = 0;
        long long maxSerial = 0;
        for (std::size_t i = 0; i < replay.size(); i++) {
            if (!replay[i].legalIdx.empty()) { replayMasked_++; }
            if (!replay[i].oldProb.empty()) { replayWithRatio_++; }
            if (replay[i].addSerial > maxSerial) { maxSerial = replay[i].addSerial; }
        }
        if (maxSerial > replayAdds_) { replayAdds_ = maxSerial; }
    }

    /*
       Save / Load weights

       返回**真实结果** (两个网络都成功才 true)。原来是 void, 把内核 Net::save/load
       的 int 结果吞掉了 —— 于是"文件在但结构/CRC 不匹配而被拒载"这件事到不了调用方,
       各 agent 的 loadModel() 只好按"文件可读"返回 true, 表现为**静默从随机权重重来**
       却报告成功。签名从 void 改成 bool 对所有既有调用方源码兼容 (可以忽略返回值)。
    */
    bool save(const std::string &actorPara, const std::string &criticPara);
    bool load(const std::string &actorPara, const std::string &criticPara);

    /* ----------------------------------------------------------------
     *  稀疏 MoE 诊断 (只读, 不参与任何计算; 给测试与调参用)
     * ---------------------------------------------------------------- */
    /* 两个网络的稀疏 MoE 层数 (actor + critic, 应为 2) */
    int moeLayerCount() const;
    int moeExpertCount() const;
    int moeTopK() const;
    /*
       [2026-10] 两个"专家级旋钮": 位置编码模式 (1d/2d/rope) 与 dropout 概率。
       走 `SparseMoE` → 每个专家的虚函数转发 (**只有 SeqExperts 骨干响应**);
       返回 false = 这个骨干不支持该旋钮 (TB/MLP/Layer 三个骨干都返回 false)。
       约定: 构造网之后、开始训练之前调用一次 (位置编码会重新分配该模式的参数)。
    */
    bool setExpertPosMode(const std::string &key);
    bool setExpertDropout(float p);
    /* 参数量 (只读诊断) */
    long long actorParamCount() const { return actorP.paramCount(); }
    long long criticParamCount() const { return critic.paramCount(); }
    /* 把两个网络的专家使用次数**逐专家相加**输出 (长度 = 专家数) */
    void moeUsage(std::vector<long long> &out) const;
    /*
       [2026-10] 按**前向来源**拆开的专家使用次数 (长度 = 专家数)。
         * `trainOut` = 各训练批的前向 (由 `finalizeMoeBatch()` 在批边界累计);
         * `inferOut` = MCTS 展开 / 叶子估值 / 评测对弈的前向 (= 合计 − 训练侧)。
       为什么必须拆: 搜索一次决策就要几十~几百次前向, 数量上压倒训练批 —— 只看合计会把
       "搜索访问到的局面分布"当成"训练批的路由分布", 于是**判不出均衡机制有没有生效**。
       与 SAC 那两个 MoE agent 的 `moeUsageSplit` 同一口径 (实现见 rl/sparse_moe.hpp 的
       `ISparseMoE::usageSnapshotSplit`)。
    */
    void moeUsageSplit(std::vector<long long> &trainOut,
                       std::vector<long long> &inferOut) const;
    /* 读一份"无辅助损失偏置"的快照 (每个专家一个 b_i; 未开启时为空) */
    void moeBiasSnapshot(std::vector<float> &out) const;
    void resetMoeUsage();
    /*
       [2026-10 第五轮] token 级 MoE 的只读诊断 (只有 SeqTokenMoe 骨干非空):
         hasTokenMoe  : 本骨干是否开了 token 级路由;
         tokenMoeUsage: actor + critic 逐专家相加的 token 累计计数 (长度 = E)。
    */
    bool hasTokenMoe() const;
    void tokenMoeUsage(std::vector<long long> &out) const;
    /*
       [2026-10 第五轮 · 诊断] **每格 × 每专家**的累计选中计数 (长度 = T*E, 行主序 t*E+i)。
       只取 **actor**: 这张表用来回答"专家的分工是按棋盘位置出现的吗", 而 critic 的路由
       是另一套参数 —— 两边相加等于把两个分布平均, 读不出分工 (见 ppo.cpp 的注释)。
       没有 token 级 MoE 时返回**空** (长度 0), 调用方据此说"这一支不适用"。
    */
    void tokenMoeCellUsage(std::vector<long long> &out) const;
    /*
       [2026-10] "此刻哪个专家在工作"的**无锁**实时探针 (界面呼吸灯)。
       取的是 **actor (策略网)** 那一层 —— 理由见 ppo.cpp 里的说明。
    */
    const MoERouteProbe *moeRouteProbe() const;
    /*
       [2026-10 第五轮] token 级 MoE 的**呼吸灯探针** (只读、无锁; 取 actor 网里最后一个
       开着 token MoE 的 block)。没有 token MoE 时返回 nullptr。
       ⚠ 与上面 `moeRouteProbe()` 是**两个不同的探针**: 那个是棋盘级 `SparseMoE` 的
       (每帧一次 top-k; `w` = 该次 top-k 的门控概率), 这个是 token 级的 (每帧 90 个 token
       各选一次; `w` = 该专家分到的**负载份额**)。界面上两者画同一排柱子, 但量纲不同 ——
       见 `token_moe.hpp` 里 `probe` 成员的注释。
    */
    const MoERouteProbe *tokenMoeRouteProbe() const;

    /* ----------------------------------------------------------------
     *  [2026-10] TB 专家的"结构自检"读数 (只读)
     * ----------------------------------------------------------------
     * 为什么必须有它: "请求 16 个头 / 实用 15 个头"这件事在改动前**一个读数都不变**
     * (慢一点、容量少一点, 别的一模一样) —— 见 ppo.h 顶部的头数口径修正。
     * 把这三个数打到自检面板上, 下次同类偏差当场可见, 不用靠人去读模板参数。
     * 非 TransformerBlock 骨干返回 -1 / 0 (与 iLayer 的约定一致)。
     */
    int tbHeadsRequested() const;    /* 模板参数里请求的头数 */
    int tbHeadsUsed() const;         /* 真正参与前向的头数 */
    int tbHeadDim() const;           /* 每个头的 d_k */
    long long tbAttnElements() const;/* numHeads * d_k^2 (TB 专家的单价来源) */
    /*
       一个 TB 专家里"注意力 vs FFN vs LayerNorm"的参数拆解 (只读诊断)。
       实测 (d_model=1710): 注意力 90.4% / FFN 9.5% / LN 0.05% —— 而注意力那条支路
       在初始化时只贡献 1.45e-06 的输出方差 (见文件顶部那一节)。三个数都是 0 表示
       当前骨干不是 TransformerBlock 专家。
    */
    void tbExpertParamBreakdown(long long &attn, long long &ffn, long long &ln) const;

public:
    int stateDim;
    int actionDim;
    /*
       ================================================================
        [2026-12 三层判据の L2] 动作空间由 rlcore 的接口表达
       ================================================================
        规则 9 要求"动作维度由 `ActionSpace` 注入"；rlcore 侧已有
        `RL::actions::iActionSpace`（`FromToSpace(n)` 就是 `action = from*n+to` 的双射）。
        本类**不**再硬编码语义：`setActionSpace()` 校验 `actionDim() == actionDim`，
        不一致就抛异常（响亮失败，而不是算出一堆看起来合理的数字）。
        * 默认 nullptr ⇒ 行为与改动前逐位相同（不强制游戏侧立刻注入）；
        * 指针**不接管所有权**，调用方保证生命周期长于本对象；
        * 名字进日志/自检面板（`actionSpaceName()`），用于核对"跑的是哪套动作空间"。
    */
    const RL::actions::iActionSpace *actionSpacePtr = nullptr;
    void setActionSpace(const RL::actions::iActionSpace *space);
    const RL::actions::iActionSpace *actionSpace() const { return actionSpacePtr; }
    std::string actionSpaceName() const
    {
        return actionSpacePtr != nullptr ? std::string(actionSpacePtr->name()) : std::string("(未注入)");
    }
    int expertHidden;      /* MLP 专家的隐层宽度 (只有 MlpExperts 骨干用它) */
    /* 本实例的骨干 (构造时定, 之后不要改: 网络结构已经按它建好了) */
    Backbone backbone = Backbone::SeqExperts;   /* 2026-12: 默认已切到 Seq 专家 */
    /*
       [2026-10-17] 只有 Backbone::ConvDense 读这两个 (见构造函数那段说明):
         convBlocks      : 残差块数 (0 = PPO_CONV_DENSE_BLOCKS = 6);
         convCoordPlanes : 是否拼 4 个零参数坐标/区域通道 (true = 23 通道, false = 19)。
       它们是**构造期**量 (网络已经建好之后再改没有意义), 但都带默认值, 于是
       "不传" 与改动前逐位相同。
    */
    int convBlocks = 0;
    bool convCoordPlanes = true;
    /*
       [2026-10 第五轮] 只对 Backbone::SeqThenMlpExperts 读的两个构造期量:
         seqTokDim   : seq trunk 的 token 宽度 (0 = 用 expertHidden; 见构造函数那段);
         seqAdaptive : 是否插入 SeqSummaryAdapter (true = 设计形态, false = 对照臂)。
       带默认值, 所以不传的调用方行为逐位不变。
    */
    int seqTokDim = 0;
    bool seqAdaptive = true;
    /*
       [2026-10 第五轮] 只对 Backbone::SeqTokenMoe 读的四个构造期量 (见构造函数那段):
       tokenMoeE/K/LastOnly/AuxCoef。带默认值 ⇒ 不传的调用方行为逐位不变。
    */
    int tokenMoeE = 4;
    int tokenMoeK = 1;
    bool tokenMoeLastOnly = true;
    float tokenMoeAuxCoef = 0.0f;
    /*
       [2026-12] 只对 Backbone::SeqLoop 读的循环深度 (构造期量; 见构造函数那段)。
       默认 0 ⇒ 不传的调用方行为逐位不变。
    */
    int loopK = 0;
    /*
       [2026-12-20 R14] conv 骨干的空间注意力（构造期量）: −1 未指定 / 0 关 / 1 开。
       `convSpatialAttnInUse()` 读**实际生效**的值（从建好的网里读回来），
       不是构造参数的回显 —— "设了却没生效"在本工程出现过，读回来才看得见。
    */
    int convSpatialAttn = -1;
    /*
       实际生效的空间注意力状态（构造期由 `resolveConvSpatialAttn()` 决定，conv 骨干才有
       意义）。**网级证明**是 `paramCount()` 的 +19/专家（见 `test_conv_resnet` [5b] 与
       R14 新增的 per-agent 用例），这里只是让台架/自检能把"这一支到底开没开"打出来。
    */
    bool convSpatialAttnOn_ = false;
    bool convSpatialAttnInUse() const { return convSpatialAttnOn_; }
    float gamma;
    float exploringRate;
    /* 负载均衡辅助损失系数, <=0 关闭。与 SACAZAgent 的默认值一致 (0.1) */
    float moeAuxCoef;

    /*
       ================================================================
       [2026-10] 无辅助损失偏置均衡 (Loss-Free Balancing, arXiv:2408.15664)
       ================================================================
       修的是 PPO 这条骨干上实测出来的缺陷: **只靠辅助损失, 专家负载根本拉不平**。
       `chinesechess/docs/moe_gate_experiment_2026_10.md` 的 [3b] 在同一批真实棋局状态上做过受控对照:
       `linear+softmax` 门控即使把 `coef` 开到 **10**, MaxVio 也恒为理论最大值 3.000、
       有效专家 1.00 —— 根因是 **辅助损失的梯度正比于饿死专家自己的门控概率 (≈0)**,
       放大系数乘的仍然是 0。而把均衡的作用点从"梯度"换到"top-k 的 argmax 比较项"之后,
       同一实验里 MaxVio 降到 0.29~0.32、有效专家回到 4.00。

       机制 (与 SAC 那两个 MoE agent 共用同一份实现, 见 rl/sparse_moe.hpp):
           选择专家时比较  gate[i] + biasGate[i]
           输出加权仍用    gate[i]            ← 偏置**不进**输出权重, 所以前向数值不变
           每批结束后      biasGate[i] += rate * sign(mean_load − load_i)
       它是**纯控制回路、不产生任何梯度** —— 这正是"调大 auxLossCoef" 与它的本质区别
       (后者往主目标里注入干扰梯度)。

       ⚠ 两个刻度坑 (SAC 支实测): 论文推荐 0.001, 但那是在"学习步密集"的设定下 ——
       本工程的训练节拍很稀疏 (一局一步 RMSProp), 0.001 在会话尺度上几乎不动。
       `chinesechess/docs/moe_gate_experiment_2026_10.md` §8 用的是 0.01。所以 rate 要**按学习步数**
       选, 不能照抄论文。

       **默认关**: 关着时走与改动前逐位相同的那条分支 (不碰偏置、不清批统计)。
    */
    bool  moeLossFreeBias = false;
    float moeLossFreeBiasRate = 0.01f;
    /*
       [2026-10 第五轮] **token 级 MoE 的 loss-free 偏置** (与上面那条是两套独立开关:
       那一条管棋盘级 SparseMoE, 这一条管 block FFN 里的 token 级路由)。
       默认 **开** (`TokenMoEFFN` 的构造成员默认值也是开), 理由见 rlcore/docs/token_moe_design.md
       §3.3: token 级路由的选择**离散且无梯度**, 只靠辅助损失拉不平 (梯度 ∝ p≈0)。
       `setTokenMoeLossFreeBias(on, rate)` 转发到 actor + critic 的每个 token MoE 层。
    */
    bool  tokenMoeLossFreeBias = true;
    float tokenMoeLossFreeBiasRate = 0.01f;
    /* 把 token 级 MoE 的均衡开关写给两个网络里的每一层 (幂等; 只改控制回路, 不动梯度) */
    void setTokenMoeLossFreeBias(bool on, float rate);

    /*
       ================================================================
       [2026-10 第五轮] **冻结 critic** (`--freeze-critic`)
       ================================================================
       背景是 `chinesechess/docs/token_moe_agent_2026_10.md` §6.0.1 的混搭消融: 一次 800 模拟的自我
       对弈微调之后, actor 与 critic **双双变差** (相对 BC6k 分别 -22.5 / -15 点)。
       叶子估值用的就是 critic, 而 PPO 的批更新里两半是同一个优化器步 —— 于是"只想调
       策略"必然连带把估值一起拖走。
       打开后: critic 仍**前向** (叶子要用), 只是**不更新** (走 `lr = 0` 的同一条
       RMSProp 调用 —— 语义是"位移为 0", 并顺带把该批梯度清零, 不留下会在解冻后突然
       生效的累积梯度)。默认 `false` ⇒ 既有训练路径逐位不变。
    */
    bool freezeCritic = false;

    /*
       ================================================================
       [2026-10] 梯度裁剪口径 —— "clipGrad" 这个名字骗了所有人 (但换掉它也修不了训练)
       ================================================================
       `Optimize::RMSProp(..., clipGrad=true)` 做的是 `dw /= dw.norm2() + 1e-8` ——
       **不是裁剪, 是把每个权重张量的梯度归一化到单位长度** (实测: 尺度 1 与 1e6 的
       同一份梯度, 一步之后的 |Δw| 完全相同)。

       但**不要**因此以为"换成真正的裁剪就能让 TB 好训" —— RMSProp 自己逐坐标归一
       (`v[i]=ρv+(1−ρ)dw²`, `Δw=−lr·dw/(sqrt(v)+ε)`), 任何整张量的等比缩放都会被它抵消,
       所以三种模式在实用梯度尺度上是**同一条轨迹** (实测相对差 < 1e-6; 唯一差别在
       |g| ∈ [1e-16, 3e-9] 这条极窄的带里, 见 rl/optimize.h 顶部那一节)。
       TB 真正的机制是: **RMSProp 让每个坐标都按 ±lr 走**, 于是占 90.4% 参数、对输出方差
       只贡献 1.45e-06 的注意力, 与承载全部信号的 FFN 拿到同样的步长。修它要么改结构
       (删掉那条死支路 / 让它真的参与函数), 要么改优化器族, 不是改这个开关。

       那这三个模式存在的意义: 把语义写清楚 + 让对照实验能只靠命令行跑 + 配
       `actorGradNorm` 读出"这一步真实的信号有多大" (这个数以前没有)。
       `PerTensorUnitNorm` 是**默认**, 逐位不变 —— 换默认值等于让所有既有读数不可复现。
    */
    int   gradClipMode = RL::GRAD_CLIP_PER_TENSOR_UNIT_NORM;
    float gradClipNorm = 1.0f;
    /*
       最近一次优化器调用**之前**的梯度范数 (只读诊断): 这是"这次更新到底有多大的
       信号"的唯一读数 —— 关掉裁剪之后它就是判断"学习率要不要跟"的依据。
       `gradNormTotal()` 取 actor+critic; `bcApplyGradients` 只更新 actor。

       ⚠ 它**默认不算** (`trackGradNorm=false`): 算一次要把 52 M 参数的梯度全部读一遍,
       而 TB 骨干下一步 trainStep 的优化器本来就占 ~91% —— 在训练主路径上白加一遍读
       不划算。需要它的地方 (自检面板 / train_bc / train_ppo / `GlobalNorm` 裁剪)
       显式打开; 非 legacy 的裁剪口径下**必须**算 (那是裁剪本身要用的)。
    */
    bool   trackGradNorm = false;
    double actorGradNorm = 0.0;
    double criticGradNorm = 0.0;

    /*
       ================================================================
       信任域 + 值域约束 (2026-09 新增, 修的是"名字叫 PPO 但没有 PPO 的机制")
       ================================================================
       本文件顶部原来自己写着"**无 clip、无 KL 惩罚、无 actorQ**" —— 也就是说策略项
       就是 `cross-entropy(actor, MCTS 访问分布)`, 那是**行为克隆**, 不是 PPO。
       实测 (chinesechess/docs/arena_sac_vs_ppo_report.md §5.4): 这个 agent 训练 150 局 / 400 局后
       对同一个 MCTS 基线的得分率是 48.3% / 56.7% / 50.0%, **区间全部跨 50%**
       (inconclusive) —— 策略确实在变尖 (熵 0.999 -> 0.906 -> 0.828), 但棋力没有
       任何可测的变化, 和棋率极高 (PPO400 对 MCTS 是 2 胜 2 负 36 和)。

       三个旋钮, 各自对应一条已知缺陷:
         clipEps    : ratio 裁剪。ρ = p_new/p_old, 目标
                      `L = -min(ρ·A, clip(ρ,1±ε)·A)`, A = t_a - p_old(a)。
                      旧策略概率在**入库时**随样本存下 (见 ReplaySample::oldProb) ——
                      训练时重算出来的只能是新策略, 拿它当分母等于没有信任域。
                      `clipEps <= 0` 关掉 (退回纯交叉熵, 与改版前逐位一致)。
         entropyCoef: 熵奖励。改版前策略**没有任何熵项**, 只能被搜索目标推着走,
                      于是很容易收敛到"求稳/求循环"(和棋率 87% 就是这么来的)。
         clampValue : critic 目标夹到 [-clampValue, +clampValue]。价值目标本身是
                      折扣回报 (|r|<=1 + 势能塑形), 越界只可能来自自举发散;
                      与 SACAZAgent 的 clampTarget 同一思路 (那边实测 |Q| 从 0.063
                      漂到 13.4, 直接把搜索的 PUCT 打坏)。
                       `clampValue <= 0` 关掉。
    */
    float clipEps = 0.2f;
    float entropyCoef = 0.01f;
    float clampValue = 2.0f;

    /*
       ================================================================
       ---- 训练中的 critic 诊断 (2026-09, 只读累计; 不参与任何计算) ----
       ================================================================
       为什么需要它: 上面 `clampValue` 的注释说"价值目标本身是折扣回报 (|r|<=1 + 势能塑形),
       越界只可能来自自举发散" —— 这个前提**是错的**: 势能项 Φ(s_i)+γΦ(s_{i+1}) 的幅度
       可达 ±1±0.99, 于是 |r'| 的上界约 **2.34** (见 stone.h 的 PBRS 一节与
       chinesechess/docs/sac_critic_diagnosis_2026_09.md 的同类推导), 已经越过 clampValue=2。
       也就是说"夹住多少"是个**可测的事实**, 而不是可以靠注释断言掉的。

       与 SAC 那一轮完全同型的教训 (那边 `m_maxAbsTarget` 报的是**夹后**极值, 天生看不见
       夹了多少 ⇒ 必须补"夹前分布 + 夹住比例"): 这里累计
         clamped/total        : 目标被 clampValue 夹住的比例 (夹住 = 该样本的目标是常数, 
                                对它所在的那一步只提供不了区分度)
         |target| 均值/最大   : 夹**前**的量级 (判断 clampValue 该设多少)
         |V| 均值             : 在线 critic 自己输出的量级 (与 |target| 一起看, 才知道
                                "critic 有没有被推成常数偏置")
       调用方 (train_ppo / GUI 自检) 读 `criticDiag()`; 需要按段读就自己取差值。
    */
    struct CriticDiag {
        long long total = 0;        /* 参与统计的样本数 */
        long long clamped = 0;      /* 夹**前** |target| > clampValue 的条数 */
        double targetAbsSum = 0.0, targetAbsMax = 0.0;
        double valueAbsSum = 0.0;
        double targetSum = 0.0;
        /*
           [2026-11 M2c] |V| 侧的两个读数 (只增字段, 不改任何既有累计量):
             satCount   : |V| > 0.99 的条数 ⇒ 有界头下 = tanh **饱和**比例;
                          无界头下 = "输出超出价值该有的量程"比例 (与 M2b 的 44.1% 同义)。
             valueAbsMax: |V| 的历史最大值 —— 单看均值会掩盖"少数样本爆掉"。
        */
        long long satCount = 0;
        double valueAbsMax = 0.0;
    };
    CriticDiag criticDiag;
    void resetCriticDiag() { criticDiag = CriticDiag(); }
    /* [2026-11 M2c] 五处 valueAbsSum 累加点统一走这里, 保证 sat 与 max 与均值同源 */
    void noteValueMag(double a)
    {
        criticDiag.valueAbsSum += a;
        if (a > criticDiag.valueAbsMax) { criticDiag.valueAbsMax = a; }
        if (a > 0.99) { criticDiag.satCount++; }
    }

    /*
       诊断钩子 (默认 nullptr = 零开销): 非空时 `accumulateGradSparse` 会把
       (probs, g, dlogit) 三组各 n 个数按序 push 进去 —— 供 `test_grad` 直接核对
       "解析梯度是否等于 p − t", 而不是在测试里用同一套公式重推一遍
       (那样是"自己证明自己")。只在测试里挂, 生产路径不碰。
    */
    std::vector<float> *gradProbe = nullptr;

    int learningSteps;
    /*
     * 最近一次 trainStep 的标量损失 (界面"训练损失曲线"用, **不参与任何计算**):
     *   lastLoss      : critic 的价值 MSE (主曲线用它 —— 与 DQN 的 TD 误差同类)
     *   lastActorLoss : actor 的交叉熵 (策略离"搜索给的走法"有多远)
     */
    double lastLoss = std::numeric_limits<double>::quiet_NaN();
    double lastActorLoss = std::numeric_limits<double>::quiet_NaN();

    /* 批内损失累加 (accumulateGrad 攒, applyGradients 取平均后写进上面两个) */
    double batchLossSum = 0.0;
    double batchActorLossSum = 0.0;
    std::size_t batchLossCount = 0;

    Net actorP;      /* Policy network:  state -> actionDim Softmax */
    Net critic;      /* Value network:   state -> 1-dim scalar    */
    /*
       [2026-12-18 §T5] 辅助头 (hidden → actionDim, 一层)。**不在** actor/critic 里,
       所以 `paramCount()` 不含它 ⇒ 权重文件格式不变, 也不会被存盘 (训练用的头, 训完就丢)。
       默认 `auxOppHead_ = false` ⇒ 连层都不建 ⇒ 任何既有路径逐位不变。
    */
    bool auxOppHead_ = false;
    Net auxOpp_;
    /* [2026-12-18 §T5] 另两个辅助头: 局面评估预测 (h→1 Tanh) 与 危险棋子预测 (h→91 Softmax) */
    bool auxEvalHead_ = false;
    Net auxEval_;
    /* [2026-12-19 §T2] 终局势能预测头: 与 eval 头同构 (Tanh(h→1)), 但目标是 Φ(s_N) */
    bool auxTermEvalHead_ = false;
    Net auxTermEval_;
    bool auxDangerHead_ = false;
    Net auxDanger_;
    /*
       [2026-12-19 §T3/§T5] 另两个**低维**辅助头（都是用"未来事件"当标签, 判据 1 成立）:
         * `auxTactics_` (h→4, softmax): 对手**下一步**的战术事件
           0 = 无 / 1 = 吃我的子 / 2 = 将我 / 3 = 两者都有 —— 这是 8100 维 π_opp 的
           低维高信噪比替代（信息增量 + 相关性强 + 头小）。
         * `auxEnd_` (h→5, softmax): **终局方式**（该步走子方视角）
           0 = 我胜 / 1 = 我负 / 2 = 和·三次重复 / 3 = 和·60 回合无吃子 / 4 = 和·其它。
           价值头是标量期望, 不含"怎么结束"; 而和棋占 87%、其中"三次重复"与"60 回合限着"
           是两种完全不同的可操作对象。
    */
    bool auxTacticsHead_ = false;
    Net auxTactics_;
    bool auxEndHead_ = false;
    Net auxEnd_;

    /*
       ================================================================
        [2026-11 O17] 共享 trunk 的载体 (**只有** SeqTokenMoeShared 骨干非空)
       ================================================================
        `actorP` / `critic` 在共享口径下仍然存在, 但它们是**视图**: 与 `sharedTrunk_`
        共用同一批层对象 (`shareLayersFrom` 的用途), 于是
          * `action()` / `actionMasked()` / `value()` / BC 的 `actorP.backward()`
            这些"只碰一张网"的路径**一行都不用改**;
          * 而"两份损失都要碰骨干"的那四条路径 (accumulateGrad /
            accumulateGradSparse / applyGradients / save+load) **必须**走
            `sharedTrunk_`, 否则骨干会被反向/更新两次 (那等于学习率乘 2)。
        哪些函数走了视图、哪些走了 `sharedTrunk_`, 每条都在函数体里写明了理由 ——
        这是本项唯一需要小心的地方。
       ================================================================
    */
    std::unique_ptr<SharedTrunkNet> sharedTrunk_;
    /*
       ---- actor 侧 / critic 侧的 MoE 层清单 (共享口径下去重) ----
       所有"遍历 actor 与 critic 的 MoE 层"的诊断都从这里取。共享口径下两张视图
       **共用同一批骨干层**, 直接相加会把每一层算两遍 —— 对只读读数只是数字翻倍,
       但对 `addAuxGradient` / `finalizeMoeBatch` 是**真的把梯度注入两次**。
       分离口径下它返回的东西与 `sparseMoeLayers(critic)` 逐项相同 (顺序也相同),
       所以既有读数与行为一个字节都不变。
    */
    /*
       [2026-11] **把非参数状态复位** (两套 MoE 的 loss-free 偏置 + 批统计)。
       它们故意不进权重文件、也不被 copyTo 复制 ⇒ "载入同一份权重"不等于"回到同一个
       模型"。任何"从同一出发点跑两条臂"的 A/B 都必须先调它 (见 ppo.cpp 的说明)。
       生产路径不调用 (那会改变训练行为)。
    */
    void resetNonParamState();
    std::vector<ISparseMoE *> actorSideMoes();
    std::vector<ISparseMoE *> criticSideMoes();
    std::vector<iLayer *>     actorSideTokenMoes();
    std::vector<iLayer *>     criticSideTokenMoes();

    /* [2026-11 C4/C5] 构造期开关 (只有共享口径会真的建出那两个头) + 读数计数 */
    bool hierPolicy_ = false;
    bool thinkingHead_ = false;
    long long hierForwards_ = 0;
    long long thinkForwards_ = 0;
    /* 最近一次 evalLeafShared 顺手取到的思考信号 (两个 (0,1) 的控制量) */
    std::vector<float> thinkSignals_;
};

} // namespace RL
#endif // PPO_H
