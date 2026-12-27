/*
 * chessboard_agentprofile.cpp —— **agent 的构造规格与口径接线** (阶段 1 / P4)
 *
 * 这一块回答一个问题: "这支 agent 该怎么造、挂哪套口径"。内容:
 *   · 思维链档位 (CotTier / s_cotEnabled / s_cotTier / COT_* 常量 / cotProfile* 与
 *     cotProfileValuesOf / setCotEnabled / setCotTier / cotMainSims);
 *   · 贪婪杀敌口径 (s_greedyKillEnabled / KILL_* 常量 / kDenseRewardRegs 注册表 /
 *     greedyKillProfile* 与 greedyKillValuesOf / antiHackValuesOf);
 *   · PPO 家族的构造规格表 (PpoRewardProfile / PpoVariantSpec / kPpoVariants[] /
 *     ppoSpecOf / makePpomctsVariant) 与 9 个 makePpomcts*Agent 薄转调;
 *   · 位置编码 (PPOMCTS_POS_MODE / applyPpomctsPosMode)、PG 截断奖励;
 *   · 后台训练与临时权重的常量 (BG_TRAIN_* / TMP_WEIGHTS*)。
 *
 * 为什么这些在一个 TU: 规格表、口径与工厂是**同一张表的三列** —— 加一支 agent 时
 * 你要在 PpoVariantSpec 加一行, 并在口径表里登记它的档位/奖励。分开会立刻漂。
 *
 * ⚠ `s_cotEnabled` / `s_cotTier` / `s_greedyKillEnabled` 是**可变文件级状态**,
 *   它们与本 TU 的读写点同住 (所以不需要 extern)。
 * 依赖: chessboard.h + chessboard_internal.hpp (>1500 行的原因: 规格/口径/工厂三者互锁)
 */

#include "chessboard.h"
#include "chessboard_internal.hpp"

#include "sacazlegacyagent.h"
#include "sacazmoetbagent.h"
#include "sacazmoemlpagent.h"
#include "ppomctsconvagent.h"

#include <QDebug>
#include <QString>

#include <string>
#include <vector>


enum class CotTier { Legacy = 0, Measured = 1 };
static bool    s_cotEnabled = true;                    /* 档位总开关 (默认开) */
static CotTier s_cotTier    = CotTier::Measured;       /* 默认 = 实测档 (C2 开 / C3 关) */
/* C2 定招后复核: 两套口径都开 (实测它无害/小赚; C3 那种"换输局"的现象没有出现) */
static constexpr bool COT_VERIFY = true;
/* C3 候选带宽: **只有旧档开**; 实测档恒 0 (k=4 会把解围着法挤出候选) */
static constexpr int COT_CANDIDATE_BAND_LEGACY = 4;
static constexpr int COT_BAND_WARMUP = 0;              /* 0 = 自动 (max(2k, sims/8)) */

/*
   ================================================================
    [2026-11] **MLP 专家 + 思维链** 的每步主搜索预算 (`AGENT_PPOMCTS_MLP_COT`)

    两个数都按"**总模拟数** ≈1600"反算出来的 (算术见上面那段档位说明):
        旧档 (含候选带):  1160 => 1160 + 145 + 290 = 1595
        实测档 (只复核):  1280 => 1280 + 320       = 1600
    ⚠ 想按模拟数比较棋力时请用 bench 显式 `--sims=`, 不要把界面预算当"同预算"证据。
   ================================================================
*/
static constexpr int PPO_MLP_COT_SIMS_LEGACY   = 1160;
static constexpr int PPO_MLP_COT_SIMS_MEASURED = 1280;
/*
   ================================================================
    [2026-11] **MLP 专家 + 贪婪杀敌**的每步主搜索预算 (`AGENT_PPOMCTS_MLP_KILL`)

    刻意**就是** `PPO_MLP_SIMS`(=`PPO_SIMS`=1600), 不为它新开一档:
      * 骨干一样 (`Backbone::MlpExperts`)、搜索一样、档位不拿 ⇒ 每模拟代价与 mlp 那一支
        同档, 同预算的比较才把"差在哪"干净地归到**奖励**这一项上;
      * 新开一个数就是给"两支到底谁强"再掺一个变量 (与 AGENT_PPOMCTS_CONV 那里
        "不新增预算常量"是同一条纪律)。
    对照读法: `bench_*` 里显式给同一 `--sims=`, 不要拿界面预算当"同预算"的证据。
   ================================================================
*/
/*
   [2026-11] **token级MoE + 贪婪杀敌**的每步主搜索预算 (`AGENT_PPOMCTS_TOKMOE_KILL`)
   沿用基座 `PPO_TOKMOE_SIMS`(1400), 而**不是** mlp 的 1600: token-MoE 每模拟比 MLP
   贵 ~1.15x, 与基座同档才让"它 vs 基座"是**等预算**对照 (只差奖励口径这一项)。
*/
/*
 * SAC+AZ 每次决策的 MCTS 模拟次数。实测 (test_sacaz, 本机 AVX2): 64 次模拟约 3 ms,
 * 也就是 ~0.05 ms/模拟 —— 它的网络是 1260->64->64->128 的小 MLP, 比 EVAB 的
 * alpha-beta 搜索便宜得多, 所以这里给到 256 次 (约 12 ms), 换更准的访问分布。
 * 需要更强就继续加大: 成本是线性的。
 */
/*
 * EVAB 的搜索预算。**不能用 AB_DEPTH**: EVAB 有置换表 + 迭代加深 + 走法排序 +
 * 静态搜索, 同一深度比 ABAgent 快一个数量级 (本机实测初始局面:
 *   EVAB depth 4 = 90 ms,  depth 5 = 188 ms,  depth 6 = 890 ms
 *   AB   depth 4 = 89 ms,  depth 5 = 1873 ms
 * 也就是 EVAB 用 AB 深度 4 的时间可以搜到深度 5。原来这里写的是 AB_DEPTH(4),
 * 等于把"学到的评估 + 更强的搜索"这两个卖点都关掉了 —— 实测那样下的 EVAB 与
 * ABAgent 走法 22/30 相同, 只会和棋。
 *
 * 深度给到 6 而把**时间上限**当真正的约束 (800 ms): 叶子评估的代价取决于 blend (见 evagent.h 里 blendMax
 * 的注释: blend>0 时每步要跑网络前向, 会贵 10 倍以上), 用迭代加深 + 时间上限就
 * 自动"贵了就搜浅一点", 不需要为两个模式各调一个深度。
 */
/*
   稀疏 MoE (TB 专家) 骨干的那个变体。
   ---- [2026-09 dev-sacmoetb] 这一档从 16 提到 40, 依据是同机实测 ----
   提出 16 时的一次模拟是 ~10.9 ms (老口径: 请求 15 个头却只跑 3 个, 而且一次叶子估值要
   把骨干前向三遍)。本轮两处改动把这两个数都压下来了 (test_sacaz [17A]/[17B]):
     * TB 专家头数口径修复: 单专家前向 15.7 ms -> 5.4 ms (2.9x);
     * 共享骨干: 一次叶子估值的骨干前向 3 次 -> 1 次 (selectMove 实测 9.3 -> 4.1 ms/模拟);
   于是同样 175 ms/步的预算能跑的模拟数从 ~19 变成 ~42。取 **40** (约 165 ms/步),
   留一点余量给"棋盘恢复 / 合法着法生成"这些不随模拟数伸缩的开销。
   **这条数字必须能复跑**: `bench_sacaz_vs_ab --budget=175 --trunk=shared` 会现场标定
   ms/模拟 并回算模拟次数; 换机器/换编译器之后以那个读数为准。
   为什么值得提: 16 < 分支数 (~39) 意味着**一次深挖都没有** —— π 目标退化成"把自己
   先验前 16 名抹平" (issues_review C16)。40 刚过分支数地板, 才开始有真正的深挖。
*/
/*
   [2026-09 独立类 + 实测] MoE+MLP 专家那一支的界面模拟次数。
   原来照抄 TB 那一档 (40), 但**实测它根本不吃模拟预算** —— 本机 Release/AVX2,
   `bench_sacaz_vs_ab --backbone=moe-mlp --trunk=shared --games=8 --plies=80`:

     模拟/步   每步墙钟 (界面口径, 每手还跑一次 learnBatch)   每步墙钟 (只搜索)
        40              50.1 ms                                 3.3 ms
        64              52.8 ms                                 5.2 ms
        96              55.5 ms                                 8.0 ms
       128              58.0 ms                                10.0 ms
       256              67.8 ms                                19.3 ms

   两条读法:
     * **一次模拟只要 ~0.08 ms** (共享骨干 + 稀疏路由, 比 TB 的 ~5.4 ms 便宜 65 倍);
     * **每步的大头是"从自己的搜索学一次"那次 learnBatch (~47 ms), 不是搜索**。
   所以把这个常数抬到 **256 (= `SACAZ_SIMS`, 与 AGENT_SACAZ 同档)** 只多花 ~18 ms/步,
   总墙钟 67.8 ms/步 —— 仍在界面那条 175 ms 的预算以内。
   为什么值得抬: 用户口径是"这两支在界面上应当能公平比较", 而原来 256 vs 40 的差
   会被读成"MLP 骨干比 MoE-MLP 强" (实测:A 臂 mlp@256 = 57.5% vs B 臂 moe-mlp@40 = 51.2%,
   而把 MoE 的模拟数也抬到 256 它回到 56.2% —— 差距跟着预算走, 不跟着骨干走,
   见 chinesechess/docs/sacmoetb_independent_classes_2026_09.md §8.4)。
*/
/*
 * 负载均衡辅助损失的系数。0.1 是实测选出来的 (bench_moe --cases=B --pretrain=3):
 *   aux=0     -> 8 个专家里有 3 个一次都没被选中 (路由塌了)
 *   aux=0.01  -> 都被用到, 但最大/均值仍是 4.00
 *   aux=0.1   -> 都被用到, 最大/均值 2.91   <- 选这个
 *   aux=0.5/2 -> 更均匀 (2.63/2.32), 但辅助项开始盖过真正的策略梯度
 * 这里的"批"只有 32 个样本, 而主干给门控的梯度比辅助项大两个数量级, 所以系数比
 * Switch Transformer 论文里的 0.01 要大得多才起作用。
 */
/*
 * ================================================================
 *  [2026-10 门控实验] 两个 MoE 骨干的**无辅助损失偏置均衡** (界面口径)
 * ================================================================
 *  依据: chinesechess/docs/moe_gate_experiment_2026_10.md 的"建议 1"。
 *  机制 (Loss-Free Balancing, arXiv:2408.15664 Algorithm 1): 给每个专家一个
 *  **只影响 top-k 选择、不进输出加权** 的偏置 b_i, 每批 b_i += rate*sign(mean-load_i)。
 *  因为它走 argmax 而不是损失, **不产生任何干扰梯度** —— 与"把 SACAZ_MOE_AUX 调大"
 *  有本质区别 (后者的可用窗口只有 [0.1, 0.5), 再大就盖过主目标)。
 *
 *  实测 (端到端, 训练侧专家负载的 MaxVio; 0 = 完美均衡):
 *    TB 支   : 基线 0.963  ->  开偏置 0.009   (最小份额 0.129 -> 0.247)
 *    MLP 支  : 基线 0.318  ->  开偏置 0.006   (最小份额 0.102 -> 0.124; 8 个专家)
 *  为什么这条路必须走: [3b] 实测在真实棋局状态分布上, softmax + 辅助损失
 *  **即使 coef=10 也拉不动负载** (MaxVio 恒为理论最大 3.000) —— 它的梯度正比于
 *  饿死专家自己的门控概率(≈0), 放大系数乘的仍是 0。
 *
 *  rate 取 0.01: 这是本工程实测用的值 (20 局热身 ≈2494 个学习步内到位)。
 *  论文推荐 0.001, 但在界面这种"学习步稀疏"的节奏下太慢, 未在本工程扫过。
 *  关掉 = 回到改动前的行为 (setLossFreeBias(false, ...) 等价于这一支不存在)。
 */

/*
 * ================================================================
 *  [2026-10] PPO 两支 (AGENT_PPOMCTS / AGENT_PPOMCTS_MLP) 的 MoE 均衡口径
 * ================================================================
 *  为什么 PPO 这条也要有: 它同样是**稀疏 MoE 骨干** (TB 专家 E=4 top-1 与 MLP 专家
 *  E=8 top-2), 而此前只有辅助损失 `moeAuxCoef` —— 受控实验 ([3b]) 与端到端实测都表明
 *  **只靠辅助损失拉不平负载** (coef 开到 10, 训练侧 MaxVio 仍贴在上界; 根因是它的梯度
 *  正比于饿死专家自己的门控概率 ≈0)。SAC 那两支已经拿到这条修法 (训练侧 MaxVio
 *  0.963 -> 0.009 / 0.318 -> 0.006), PPO 这里此前是**空缺**, 这次补齐。
 *
 *  ---- 偏置均衡 (非参数缓冲, 默认开是安全的) ----
 *  它不进权重文件、不进参数量、不产生梯度 ⇒ 打开它**不会**让存量权重作废。
 *  刻度: rate=0.01 (本工程实测值)。论文推荐 0.001, 但那是在"学习步密集"的设定下,
 *  而本工程一局才一步 RMSProp —— 0.001 在会话尺度上几乎不动。
 *
 *  ---- MLP 门控 (默认关, 打开会让存量权重作废) ----
 *  三层 `d_model -> hidden (tanh) -> E`, 与 SAC 那两支同一个接口 (`enableMlpGate`)。
 *  为什么默认仍然是关 (三条, 都是实测):
 *    1. 形状变了 ⇒ `Net::load` 的参数量守卫会**拒绝**存量权重 (只能重训);
 *    2. 棋力没有结论 (SAC 支: 20 局 + 8 局对照, 区间跨 50%);
 *    3. 它**不是**均衡手段, 方向甚至相反: SAC 支实测训练侧更均衡 (0.049->0.009)
 *       而评测侧更偏 (0.264->0.598)。正确用法是**与偏置均衡配对**。
 *  要与不要, 都靠这个常量一处决定 (它是 >0 才装, 且必须在任何前向之前装)。
 * ================================================================
 */

/*
 * ================================================================
 *  [2026-10] 棋程序里 **AGENT_PPOMCTS 的骨干 = 序列 Transformer 专家**
 * ================================================================
 *  用户口径: "PPO agent 的 TB 专家默认使用 seq transformer"。
 *
 *  为什么做成**一处常量**而不是散在各构造点: 骨干决定网络结构与参数总量, 而 PPO+MCTS
 *  这一支在界面里被构造 **7 次** (预加载、工厂、决策路径兜底、按需建网、后台训练 clone …),
 *  漏掉任何一处都会让"训练用的那一支"与"决策用的那一支"不是同一个结构 —— 这种错在
 *  权重往返上**看不出来** (与 applyPpoBalance 那条纪律同一个道理, 见它的注释)。
 *  改骨干只改这一行。
 *
 *  ⚠ 两个骨干不是一回事:
 *    `Backbone::TbExperts`  = `TransformerBlock<15,360>` 专家 (12.94 M 参数/专家,
 *                             实测量级 ~3 ms/次前向)
 *    `Backbone::SeqExperts` = `SeqTransformerExpert<90,4,2>` (91,731 参数/专家,
 *                             Pre-LN 标准编码器, 见 chinesechess/docs/seq_transformer_design.md)
 *    两者都是 E=4 / top-1 的稀疏 MoE, 差别只在**专家内部的结构**。
 *
 *  ⚠ 权重文件跟着换前缀 (见 defaultWeightPath: `weights/ppomcts_seq_agent.dat`):
 *    结构指纹对不上时 `loadModel` 会**明确拒绝**, 所以存量的 TB 权重
 *    (`weights/ppomcts_agent.dat_*`) 不会被误载入, 也不会被覆盖 (它仍在盘上, 需要时
 *    用 `train_bc/train_ppo --backbone=tb` 那一侧; 界面这一支今后只认 seq 前缀)。
 *
 *  ⚠ `AGENT_PPOMCTS_MLP` 显式传 `MlpExperts`, **不受**本常量影响 (两支的权重前缀本来
 *    就不同)。测试与 bench 里那些没传骨干的构造点是 `PPOMCTSAgent` 的**类默认**
 *    (仍是 TB) —— 本常量只作用于界面这一支, 所以那些基线不动。
 * ================================================================
 */

/*
 * ================================================================
 *  [2026-10-15] 用户口径: "把所有 agent 里的 TB 专家换成 seq transformer,
 *               输入都使用 19x90 特征, 与 ppo agent 对齐"
 * ================================================================
 *  上一轮只把 **PPO 那一支** 的默认骨干换成了 seq (`PPOMCTS_BACKBONE` 那一行,
 *  2026-10-10 用户口径); 本轮把界面里**另外四支 TB 专家骨干**也换掉:
 *     AGENT_SACAZ_MOE     SACAZMoETbAgent   稀疏 MoE 专家 -> SeqTransformerExpert<90,4,2>,
 *                                            表示同时切到对齐口径 1710 = 19×90
 *     AGENT_SACAZ_OLD_MOE SACAZLegacyAgent  同上 (该类不在下拉框里, 但仍是 agent)
 *     AGENT_DQNMCTS_MOE   DQNMCTSMOETbAgent 同上, 表示 1263 = 17×90+3 -> 1710
 *     AGENT_DQNAB         DQNABAgent        只换专家 (表示本来就是 19×90 = 1710)
 *
 *  怎么做: **不改源码默认值**, 而是给 `chess` (界面) 这个 target 加四个编译宏
 *  (见 CMakeLists.txt 里 `target_compile_definitions(chess ...)`)。于是:
 *    * 界面 = 四支 seq + 19×90; 每个开关都**隐含**该 agent 的 19×90 表示
 *      (序列专家按格子切 token, 要求 dIn % 90 == 0 —— 这是硬前提, 不是偏好);
 *    * test / bench / train_* 这些 target 不带宏 ⇒ 仍旧跑 TB 那一套,
 *      既有断言、读数与权重文件一位不动 ("改前"始终可对照);
 *    * 每支的权重前缀都换了 (sacaz_moe_seq_shared_agent / sacaz_old_moe_seq_agent /
 *      dqnmcts_moe_seq_agent / dqnab_seq_agent): 结构指纹与参数量都变了,
 *      **存量 TB 权重按设计载不进来**, 这是看得见的失败, 不是静默错读。
 *
 *  [2026-10-16 用户口径] AGENT_SACAZ_MOE / AGENT_SACAZ_OLD_MOE 的**动作口径**:
 *    用户口径从"保留 128 槽哈希动作头"改为**与 PPO 对齐** —— 策略输出的就是同一个
 *    8100 双射 (canonicalCell(from)*90 + to) 上、合法集归一化的分布, 于是"算法对照"
 *    这一层才成立 (此前两个 agent 的输出空间不同构)。头张量宽度本来就是 8100
 *    (ACTION_DIM 是编译期常量), 所以这一改**不加参数**; 上一轮"掉 ~200 Elo 归因于
 *    稠密 8100 头"那条账 (chinesechess/docs/expert_search_optimization_plan_2026_10.md §8.4 /
 *    chinesechess/docs/sac_regression_2026_09.md) 量的是"对齐表示 + 稠密头"整档, 本轮的棋力
 *    **没有实测**, 需重训后复核。详见 sacazmoetbagent.h 里 `legacyHashAction`
 *    那段说明 (那个消融开关仍然保留, 类默认值仍是 false)。
 * ================================================================
 */
/*
 * ================================================================
 *  [2026-10 第二轮] AGENT_PPOMCTS 的**位置编码** = 可学 2D (10 行 + 9 列)
 * ================================================================
 *  用户口径: "chess程序使用2d编码, 模拟次数与mlp专家对齐"。
 *
 *  `1d`(默认) / `2d` / `rope` 三者的实测与理论见
 *  `chinesechess/docs/seq_transformer_encoding_eval_2026_10.md`。选 2d 的依据 (三条, 按权重排):
 *   1. **棋力打平**: 100 局 / 50 个配对开局 / 等模拟预算下对纯 MCTS 是
 *      1d 57.5% / **2d 57.0%** / rope 53.0% (区间 ±10 个百分点, 三者互相分不出来),
 *      头对头 6 场全部 inconclusive ⇒ **不能**用"它更强"来当理由;
 *   2. **保真度最好**: 行为克隆的留出 CE 两种数据量下都是最低 (2000 局面 2.5188 /
 *      6000 局面 **2.4750**), 且**过拟合最轻** (train/留出 CE 差 0.388, 1d 是 0.497);
 *   3. **参数效率**: 位置参数 1,216 (1d 是 5,760), actor 991,596 (1d 1,009,772)。
 *  理论上 2d 的行列分解正是棋盘"行效应 + 列效应"的因子结构, 而 rope 的相对性虽然
 *  是这一类任务的正确方向, 但 `t = 9x + y` 的光栅下标把二维几何折掉了一半
 *  (323 种盘内位移只对应 179 个 `Δt`), 且 base=10000 对 T=90 太长 (8 对旋转里只有
 *  ~2 对提供无歧义相位)。
 *
 *  ⚠ **权重不兼容**: 位置编码是权重文件**自描述**的一部分 (非 1d 会多写一行
 *    `POS2D` 标记, 且参数量不同: 1d 1,009,772 / 2d 991,596 / rope 986,732)。
 *    改这一个常量 ⇒ 旧模式的 seq 权重会**被守卫明确拒绝**(不是静默错位), 必须重训
 *    (`train_bc --agent=ppo-seq --pos=2d` 或 `train_ppo --backbone=seq --pos=2d`)。
 *    实测本机盘上没有 seq 存量权重 (只有 TB 的 `weights/ppomcts_agent.dat_*`),
 *    所以这次切换没有作废任何模型。
 * ================================================================
 */
static const char *const PPOMCTS_POS_MODE = "2d";
/*
 * 把位置编码设到**界面上这一支**的网络上。
 *
 * 为什么做成函数而不是在 7 个构造点各写一行 `setExpertPosMode("2d")`:
 * 漏掉任何一处都会让"训练用的那一支"与"决策用的那一支"不是同一个结构 ——
 * 而这件事在权重往返上**看不出来**(参数量与标记一致时). 位置编码这一项更隐蔽:
 * 漏设的那一处会退回类默认的 1d, 载入 2d 权重时**被守卫拒绝**(还算看得见),
 * 但如果它恰好是"保存/克隆"那一处, 就会把 1d 的网当成 2d 的网存下去。
 * 与 PPOMCTS_BACKBONE / applyPpoBalance 同一条纪律: 结构只允许有一个来源。
 *
 * [2026-11-23 ★方案 B] 设不上时**不再 qFatal**, 而是**响亮告知并继续**。
 * 为什么改 (这是一条既有事故, 见 chinesechess/docs/agent_optimization_plan_2026_11.md §14.5):
 *   本分支的 `PPOMCTS_BACKBONE = SeqExperts` 与 `PPOMCTS_POS_MODE = "2d"` 配在一起,
 *   在**当前编译口径**下 `setExpertPosMode("2d")` 返回 false ⇒ 这一行 qFatal 让
 *   **app 一启动就 abort** (实测: `[weights] PPO+MCTS: 146 ms` 之后进程直接没了)。
 *   而位置编码是**增强旋钮**, 不是正确性前提 —— 设不上时网络仍然用类默认的 `1d`,
 *   一切都还能跑。用 "abort 整个程序" 去表达 "这个旋钮没生效" 是杀错了对象。
 *
 * 那"设了却没生效"会不会变成静默事故? **不会**, 有两条独立读数:
 *   1. 这里当场往 stderr 打一行 `[PPOMCTS] 位置编码 ... 设不上 ...`;
 *   2. `PPOMCTSAgent::selfCheckReport` 印的是**从网里读回来**的 `posModeInUse()`
 *      (不是口令值) —— "面板说 1d、口令写 2d" 一眼能看出来。
 * 真正该 fatal 的只剩一种: **口令本身写错了** (不是 1d/2d/rope 之一) —— 那是 bug,
 * 不是"这个骨干不支持", 所以仍然响亮失败。
 */
void applyPpomctsPosMode(PPOMCTSAgent &ag)
{
    if (ag.setExpertPosMode(PPOMCTS_POS_MODE)) {
        return;
    }
    const std::string key(PPOMCTS_POS_MODE);
    const bool knownKey = (key == "1d") || (key == "2d") || (key == "rope");
    if (!knownKey) {
        qFatal("[PPOMCTS] PPOMCTS_POS_MODE=\"%s\" 不是合法口径 (只有 1d / 2d / rope) "
               "—— 这是口令写错, 不是骨干不支持", PPOMCTS_POS_MODE);
    }
    qWarning("[PPOMCTS] 位置编码 \"%s\" 在这个骨干上设不上 (骨干 %s), 已退回类默认 (1d); "
             "这不是致命错误 —— 面板的自检报告会印**从网里读回来**的 posModeInUse()。",
             PPOMCTS_POS_MODE, RL::PPO::backboneName(PPOMCTS_BACKBONE));
}
/*
 * ============================================================================
 *  [2026-11 结构优化 · 阶段 0.1] PPO 家族的**构造规格表** —— 加一支 agent = 加一行
 * ============================================================================
 *  现象: 改造前有 9 个 `makePpomcts*Agent()` 工厂, **外加 6 处手抄的**
 *        `new PPOMCTSAgent(..., Backbone::MlpExperts)` (startupLoad /
 *        makeAgentInstance / aiThinkRawLocked / decideOnEnvRawLocked /
 *        loadAgentModel / 后台训练 clone)。新增一支 agent 要改约 10 处 switch,
 *        对本文件是 +738 行的量级 (实测 commit e536fca 的贪婪杀敌那一支)。
 *  根因: PPO 家族之间的差异**只有数据** —— 骨干枚举 × 奖励/搜索口径 × 若干结构旋钮;
 *        搜索、训练、自检是同一份实现 (`ppomcts_agent.cpp` 5079 行里只有 1 处
 *        `switch(backbone)`, 而且那是**自检文案**)。重复的手抄不是设计, 是"没有表"。
 *        ⇒ 手抄的直接后果就是注释里反复警告的那种事故:
 *          "结构对、口径没换" 的实例 (奖励不进权重文件 ⇒ 载入/存盘/对弈全不报错)。
 *  改法: 一张 `kPpoVariants[]` 表 + 一个 `makePpomctsVariant()` 工厂。
 *        原来那 9 个工厂函数**名字保留** (60+ 个调用点不动), 函数体变成一行转调;
 *        6 处手抄点改走同一个工厂。
 *
 *  ⚠ 这张表是**行为等价**的搬运: 每一行的值都逐一来自改造前的构造点。
 *    改它 = 改行为, 必须重跑 test_ppomcts + test_gui_seq_wiring + test_match,
 *    并给出权重指纹 (同种子同配置的权重哈希) 的证据。
 *
 *  ⚠ `posMode2d` 有两支**故意不同**, 别"顺手统一" (已逐处核对过历史口径):
 *      AGENT_PPOMCTS_MLP      不调 applyPpomctsPosMode (6 处 inline 构造点从来就没调);
 *      AGENT_PPOMCTS_MLP_COT  调它 (makePpomctsMlpCotAgent 里有)。
 *    两者骨干同为 MlpExperts, 而 `RL::PPO::setExpertPosMode` 在它上面返回 false
 *    (没有任何一层支持位置编码) ⇒ **对权重没有影响**, 差别只是后者会多打一行
 *    `[PPOMCTS] 位置编码 ... 设不上` 的 qWarning。保持原样, 不制造读数差异。
 * ============================================================================
 */
enum class PpoRewardProfile
{
    None,   /* 不额外设口径 = 类默认 */
    Cot,    /* 思维链档位 (见 applyCotProfile) */
    Kill    /* 贪婪杀敌奖励 (见 applyGreedyKillProfile) */
};
struct PpoVariantSpec
{
    /* ---- 前 12 个字段的顺序**逐字对应** PPOMCTSAgent 构造函数第 10 个参数起的那一串 ---- */
    ChessBoard::AgentType type;            /* 表的主键 (= 界面 agent 类型) */
    RL::PPO::Backbone backbone;
    int   convBlocks;
    bool  convCoordPlanes;
    int   seqTokDim;
    bool  seqAdaptive;
    int   tokenMoeE;
    int   tokenMoeK;
    bool  tokenMoeLastOnly;
    float tokenMoeAuxCoef;
    bool  hierPolicy;                      /* [C4] 策略走 π(from)·π(to|from) */
    bool  thinkingHead;                    /* [C5] 思考头 */
    /* ---- 构造之后的接线 (逐字来自各工厂原来尾部的语句) ---- */
    bool  convClass;                       /* true ⇒ 走独立类 PPOMCTSConvAgent, 参数由类自己给全 */
    bool  posMode2d;                       /* true ⇒ 调 applyPpomctsPosMode (见上面那条警告) */
    PpoRewardProfile reward;
    bool  thinkControl;                    /* [C5] 思考信号驱动候选带 */
    bool  fuseLeafEval;                    /* [O17] 叶子估值与前向融合 */
    /*
       [2026-12] 只对 Backbone::SeqLoop 生效: 每个块应用几次 (权重共享)。
       0 = 不读 (其它骨干) —— 构造参数 loopK 由 makePpomctsVariant 透传, SeqLoop 上 <1
       会在 RL::PPO 构造期**响亮 abort** (不静默退化成 1 次应用)。
    */
    int   loopK = 0;
};

/*
 * 表里的 17 列, 从左到右:
 *   type / backbone / convBlocks / convCoordPlanes / seqTokDim / seqAdaptive /
 *   tokenMoeE / tokenMoeK / tokenMoeLastOnly / tokenMoeAuxCoef /
 *   hierPolicy / thinkingHead / convClass / posMode2d / reward / thinkControl / fuseLeafEval
 *
 * ⚠ convBlocks / convCoordPlanes / seqTokDim / seqAdaptive / tokenMoe* 这几列对
 *   "不关心它们的骨干"是**无意义值** (构造里根本不会读) —— 保持默认 0/true/4/1/true/0.0f,
 *   与改造前各处 `new PPOMCTSAgent(...)` 省略这些实参完全等价。
 */
static const PpoVariantSpec kPpoVariants[] = {
    /*  type                    backbone                         cvBlk cvCrd tokD adpt  E  K last   aux   hier  think  cvCls pos2d reward                     ctrl  fuse */
    { ChessBoard::AGENT_PPOMCTS,           PPOMCTS_BACKBONE,                    0, true, 0, true, 4, 1, true, 0.0f, false, false, false, true,  PpoRewardProfile::None, false, false },
    { ChessBoard::AGENT_PPOMCTS_MLP,       RL::PPO::Backbone::MlpExperts,       0, true, 0, true, 4, 1, true, 0.0f, false, false, false, false, PpoRewardProfile::None, false, false },
    { ChessBoard::AGENT_PPOMCTS_CONV,      RL::PPO::Backbone::ConvDense,        0, true, 0, true, 4, 1, true, 0.0f, false, false, true,  false, PpoRewardProfile::None, false, false },
    { ChessBoard::AGENT_PPOMCTS_SEQMLP,    RL::PPO::Backbone::SeqThenMlpExperts,0, true, 0, true, 4, 1, true, 0.0f, false, false, false, true,  PpoRewardProfile::None, false, false },
    { ChessBoard::AGENT_PPOMCTS_TOKMOE,    RL::PPO::Backbone::SeqTokenMoe,      0, true, 0, true, 4, 1, true, 0.0f, false, false, false, true,  PpoRewardProfile::Cot,  false, false },
    { ChessBoard::AGENT_PPOMCTS_SEQPLAIN,  RL::PPO::Backbone::SeqPlain,         0, true, 0, true, 4, 1, true, 0.0f, false, false, false, true,  PpoRewardProfile::None, false, false },
    { ChessBoard::AGENT_PPOMCTS_TOKMOE_SHARED, RL::PPO::Backbone::SeqTokenMoeShared, 0, true, 0, true, 4, 1, true, 0.0f, true, true, false, true, PpoRewardProfile::Cot, true, true },
    { ChessBoard::AGENT_PPOMCTS_MLP_COT,   RL::PPO::Backbone::MlpExperts,       0, true, 0, true, 4, 1, true, 0.0f, false, false, false, true,  PpoRewardProfile::Cot,  false, false },
    { ChessBoard::AGENT_PPOMCTS_MLP_KILL,  RL::PPO::Backbone::MlpExperts,       0, true, 0, true, 4, 1, true, 0.0f, false, false, false, true,  PpoRewardProfile::Kill, false, false },
    { ChessBoard::AGENT_PPOMCTS_TOKMOE_KILL, RL::PPO::Backbone::SeqTokenMoe,    0, true, 0, true, 4, 1, true, 0.0f, false, false, false, true,  PpoRewardProfile::Kill, false, false },
    /*
       [2026-12] 循环深度 (seq-loop, A2 臂): 1 块应用 **2 次** (权重共享);
       与 seq 那一支 (2 块堆叠) 同算力、半参数, 与 seqplain (1 块一遍) 同参数、双算力。
       读数见 chinesechess/docs/loop_transformer_agent_2026_12.md §9.3/§9.4 (P2 gate = No-Go 但用户口径要求接入)。
    */
    { ChessBoard::AGENT_PPOMCTS_SEQLOOP,   RL::PPO::Backbone::SeqLoop,           0, true, 0, true, 4, 1, true, 0.0f, false, false, false, true,  PpoRewardProfile::None, false, false, /*loopK=*/2 },
    /*
       [2026-12-18] **MoE conv2d+ResNet 专家 + 思维链**（用户口径:"增加 ppo + mcts +
       alphazero + moe + convres + cot agent 到 gui 程序"）。
         * 骨干 = `Backbone::ConvExperts`（`SparseMoE<ConvResNetExpert, 4, 1>`, 4 个残差块,
           23 通道含坐标/区域通道）—— 与 `AGENT_PPOMCTS_CONV` 的 **ConvDense**（无 MoE,
           6 块, 独立类 `PPOMCTSConvAgent`）**不是同一支**：这一支有门控/专家/负载均衡;
         * 奖励口径 = `Cot` ⇒ 实测档的 **C2 复核**（`verifyPass`），候选带保持 0;
         * `cvCls = false`（走 `PPOMCTSAgent` 那一份代码，不是独立类）,
           `pos2d = false`（conv 骨干没有位置编码旋钮，构造点刻意不调 applyPpomctsPosMode）。
         ⚠ 权重前缀沿用 `weights/ppomcts_conv_agent.dat`（MoE 版 conv 的既有检查点,
           1,291,884 参数, 与本支骨干**逐位相同**）⇒ 一装上界面就有真权重, 不是空网。
    */
    { ChessBoard::AGENT_PPOMCTS_CONV_MOE_COT, RL::PPO::Backbone::ConvExperts,   0, true, 0, true, 4, 1, true, 0.0f, false, false, false, false, PpoRewardProfile::Cot,  false, false },
};
static const int kPpoVariantCount = (int)(sizeof(kPpoVariants) / sizeof(kPpoVariants[0]));

/* 查表; 不是 PPO 家族 (或忘记登记的新枚举) ⇒ nullptr, 由调用方响亮失败 */
static const PpoVariantSpec *ppoSpecOf(ChessBoard::AgentType type)
{
    for (int i = 0; i < kPpoVariantCount; i++) {
        if (kPpoVariants[i].type == type) { return &kPpoVariants[i]; }
    }
    return nullptr;
}

/* 定义在 applyCotProfile / applyGreedyKillProfile 之后 (那两个函数在本文件中更靠后) */
PPOMCTSAgent *makePpomctsVariant(Chess &env, ChessBoard::AgentType type);

/*
 * 建"界面上那一支" PPO+MCTS 网络 (骨干 + 位置编码一次设好)。
 * 所有 `new PPOMCTSAgent(... PPOMCTS_BACKBONE)` 的构造点都走这里 —— 见上一条的纪律。
 */
PPOMCTSAgent *makePpomctsAgent(Chess &env)
{
    return makePpomctsVariant(env, ChessBoard::AGENT_PPOMCTS);
}
/*
 * ================================================================
 *  [2026-10-17 用户口径] **AGENT_PPOMCTS_CONV = 单独类的 PPO+MCTS+ConvResNet (无 MoE)**
 * ================================================================
 *  用户: "使用单独类实现 PPO + MCTS + ConvResNet agent, 不使用 MOE, ConvResNet 加深网络,
 *         代替 chess 程序现有 ConvResNetExpert 对应的 agent"。
 *
 *  所以这个界面槽位现在构造的是**独立类** `PPOMCTSConvAgent` (`src/ppomctsconvagent.h`):
 *    * 主干 = 一份 `ConvResNetExpert` 直接当层用 (**没有 MoE / 门控 / 负载均衡**);
 *    * 加深 = 6 个残差块 (`PPOMCTSConvAgent::CONV_BLOCKS`, MoE 版是 4);
 *    * 通道数 = 32 (`RL::PPO_CONV_CHANNELS`), 输入 23 通道 (19 平面 + 4 坐标/区域)。
 *  依据: ①用户口径; ②本仓库 2026-10-16 的 E=1 vs E=4 消融
 *  (`bench_gate_moe --experts=1|4`) 在**同等前向算力**下 4 个专家没有降低误差
 *  (XOR 任务上反而更差约 30%) ⇒ "conv 之后上 MoE" 的前提在本工程的数据量下不成立;
 *  ③`chinesechess/docs/conv_resnet_moe_analysis.md` §5 的原始建议就是"先别上 MoE"。
 *
 *  ⚠ MoE 版**没有被删**: `RL::PPO::Backbone::ConvExperts` 仍在 (bench/train 工具与
 *    `chinesechess/docs/conv_resnet_agent_2026_10.md` 的读数要靠它对照), 只是界面这个槽位换成了无 MoE 的类。
 *  ⚠ 权重前缀随之换名 (见 defaultWeightPath): 结构完全不同 (少 3 份专家 + 门控),
 *    共用前缀就是给"载错权重"留门。存量 `weights/ppomcts_conv_agent*` 从此不被读取,
 *    想对照旧读数请走 bench/train 工具 (它们仍能建 MoE 版)。
 *  ⚠ **没有位置编码旋钮**: `setExpertPosMode` 对 conv 骨干返回 false, 所以这里刻意
 *    不调 applyPpomctsPosMode —— 调了会当场 qFatal。
 *  ⚠ 均衡/门控接线**不适用本支** (没有门控): 构造后不再 applyPpoBalance。
 * ================================================================
 */
PPOMCTSAgent *makePpomctsConvAgent(Chess &env)
{
    /*
       [2026-11 阶段 0.1] 构造转调 spec 表 (convClass 列 = true), 参数 (通道数 /
       残差块数 / 坐标通道) 由独立类 `PPOMCTSConvAgent` 自己给全。本支**不调**
       applyPpomctsPosMode (conv 骨干没有位置编码旋钮) 也**不调** applyPpoBalance
       (没有门控) —— 见上面那段注释的三条理由。
    */
    return makePpomctsVariant(env, ChessBoard::AGENT_PPOMCTS_CONV);
}
/*
 * ================================================================
 *  [2026-10 第五轮 用户口径] **AGENT_PPOMCTS_SEQMLP 的构造点**
 * ================================================================
 *  用户: "整理以上方法实现新的 agent, 实现全新的 Transformer 适配方案, MLP 专家也
 *        同样适配优化"。
 *  构造:
 *    * 骨干 = `Backbone::SeqThenMlpExperts` (seq 提特征 -> 摘要适配 -> 稀疏MoE(MLP专家));
 *    * 形状参数与另外三支 PPO 逐字相同 (hidden 64 / gamma 0.99 / lr 0.001 / c_puct 1.414 /
 *      expertHidden 64 / aux 0.1);
 *    * **位置编码 = 2d** (与现役 seq 那一支同口径): `setExpertPosMode` 本轮已扩成
 *      "遍历整条链的每一层", 所以能到达 MoE **外面**的 seq trunk; 若它返回 false
 *      applyPpomctsPosMode 会当场 qFatal —— 那说明有人把遍历范围改回去了 (不许静默 1d)。
 *  ⚠ 与 conv 那一支不同: conv 骨干没有位置编码旋钮, 所以它**刻意不调**这个函数;
 *    本支必须调, 而且必须在 `loadModel` **之前**调 (模式是权重文件自描述的一部分)。
 * ================================================================
 */
PPOMCTSAgent *makePpomctsSeqMlpAgent(Chess &env)
{
    /* [2026-11 阶段 0.1] 2d 位置编码在 spec 表的 posMode2d 列里 (= true),
       构造时当场生效 —— 仍严格早于任何 loadModel。 */
    return makePpomctsVariant(env, ChessBoard::AGENT_PPOMCTS_SEQMLP);
}
/*
 * ================================================================
 *  [2026-10 第五轮 用户口径] **AGENT_PPOMCTS_TOKMOE 的构造点**
 * ================================================================
 *  用户: "按设计实现新的 agent" (设计文档 chinesechess/docs/token_moe_design.md)。
 *  构造:
 *    * 骨干 = `Backbone::SeqTokenMoe` = seq trunk, 但 block 里的共享 FFN 被换成
 *      **每格各自 top-k 路由**的 E 个小 FFN (默认 E=4 / K=1 / 只换最后一层);
 *    * 其余形状参数与另外几支 PPO 逐字相同 (hidden 64 / gamma 0.99 / lr 0.001 /
 *      c_puct 1.414 / expertHidden 64 / aux 0.1);
 *    * **位置编码 = 2d** (与 seq / seqmlp 同口径, 且必须在 loadModel 之前设置:
 *      模式是权重文件自描述的一部分)。
 *  ⚠ 每模拟代价 ≈ seq 那一支 (trunk 算力没变, 只多了 k 个小 FFN; k=1 时 ≈ 共享 FFN),
 *    所以 PPO_SIMS 与 seq / seqmlp 同档 (1600)。
 * ================================================================
 */
/* ==================================================================
 *  [2026-11 C7] "完整思维链"档位: 状态 + 唯一写法
 * ==================================================================
 *  四项机制 (C1 PV / C2 复核 / C3 候选带宽 / C6 决策说明) 都在 `PPOMCTSAgent` 里,
 *  所以每个 PPO 骨干都继承它们 —— 但 `verifyPass` / `candidateBand` 的默认值是关的,
 *  而界面从来没有地方设置 ⇒ 它们在 token-MoE 上**一次都没生效过** (只活在测试里)。
 *  这里把"档位"做成一个开关 + 一处写法, 理由见 chessboard.h 里那段说明。
 *
 *  ⚠ 只有 token-MoE / 共享 trunk / MLP_COT 三支默认开: 它们是对照实验那几支,
 *    而且"它为什么走这一手"最难从读数里读懂。
 *    `setCotEnabled(false)` ⇒ 与改动前**逐位相同** (回归判据用这个)。
 *  [2026-11-23] 两套口径 (Legacy / Measured) 与预算反算见本文件第 411 行起的那一段;
 *    状态与常量定义在那里, 这里只放"写法"。
 * ================================================================== */

/* 把档位写进一个 PPO agent。**所有构造点都走这一处**, 免得某条路径忘了开/忘了关。 */
bool ChessBoard::cotProfileAppliesTo(AgentType type)
{
    if (!s_cotEnabled) {
        return false;
    }
    /*
       [2026-11 O17] 拿到完整思维链档位的是**"最难读懂的那两支"**:
         * token-MoE            —— 每格各自路由, Q 的差异可能只是"被路由到了谁";
         * token-MoE 共享 trunk —— 再加上"策略与价值共用一份骨干", 出一手棋时
           根本分不清是哪一头的贡献。
       其余四支 PPO 骨干 (seq / seqmlp / seqplain / conv) 保持**关** —— 它们的口径
       要与历史读数可比 ("等预算对弈"是本工程比较各骨干的前提)。
    */
    return (type == ChessBoard::AGENT_PPOMCTS_TOKMOE) ||
           (type == ChessBoard::AGENT_PPOMCTS_TOKMOE_SHARED) ||
           /*
              [2026-11 用户口径] 新 agent: MLP 专家 + 思维链。
              注意**不是**给 AGENT_PPOMCTS_MLP 打开 —— 那一支是对照用的便宜骨干,
              它的读数必须保持逐位可比; 这一支是"换了个实验条件的同一骨干"。
           */
           (type == ChessBoard::AGENT_PPOMCTS_MLP_COT) ||
           /*
              [2026-12-18 用户口径] MoE conv2d+ResNet 专家 + 思维链。
              同样**不是**给 AGENT_PPOMCTS_CONV（无 MoE 的深卷积）打开: 那一支是对照臂。
              这一支拿的是"实测档"——只开 C2 复核（`verifyPass`）, 候选带恒 0。
              依据: 2026-12-18 的 80 局并账（同一权重两侧, 只差 `--cot-ppo-a=2`）
              34 胜 12 负 34 和 = 63.75%; 见
              `chinesechess/docs/agent_training_flow_2026_12.md` §7bis。
           */
           (type == ChessBoard::AGENT_PPOMCTS_CONV_MOE_COT) ||
           /*
              [2026-12-26 用户口径] **给 `+ seq + tokmoe + kill` 也开 CoT**
              ("token moe agent 加入 cot")。
              ⚠ 这一支原来是**故意不拿档位**的 (与 MLP+贪婪杀敌同一理由: "只换奖励一个
              变量"), 现在按用户口径叠上档位 ⇒ **它不再是"只差奖励"的单变量对照**:
              要比奖励请拿 `bench_agent_arena --cot-ppo-a=0` 把两侧都关档, 或与
              `AGENT_PPOMCTS_MLP_KILL`(无档) 对照时记住这一点。
              读数 (本支的档位值不值) 见 opt_ledger_2026_12.md §13。
           */
           (type == ChessBoard::AGENT_PPOMCTS_TOKMOE_KILL);
    /*
       ⚠ `AGENT_PPOMCTS_MLP_KILL` (MLP 专家 + 贪婪杀敌) **故意不在这张名单里**:
       那一支换的是**奖励口径** (`applyGreedyKillProfile`), 它要回答的问题是
       "同一骨干、同一搜索、同一预算下, 吃子优先的奖励会下出什么棋"。再叠一层档位
       (多 ~37.5% 模拟 + 复核) 就同时动了两个变量, 那个问题就答不了了。
       要单独量"档位 × 贪婪"的交互, 请走 bench 显式开档位, 不要在这里默认打开。
    */
}

/*
   [2026-12-26] **token-MoE 家族** (决定"用哪一档"与"预算跟着档位走"两处都读它——
   写两份必然漂移)。名单只有三支: 基座 / 共享 trunk / 贪婪杀敌。
*/
static bool tokenMoeFamily(ChessBoard::AgentType type)
{
    return (type == ChessBoard::AGENT_PPOMCTS_TOKMOE) ||
           (type == ChessBoard::AGENT_PPOMCTS_TOKMOE_SHARED) ||
           (type == ChessBoard::AGENT_PPOMCTS_TOKMOE_KILL);
}

/*
   档位的**唯一算法**。`applyCotProfile` 与对外的只读入口 `cotProfileValuesOf`
   都走这里 —— 写成两份必然漂移 ("改一处必须改两处"是本工程记过很多次的老账)。
*/
static void cotProfileCompute(ChessBoard::AgentType type, bool &verify, int &band)
{
    const bool on = ChessBoard::cotProfileAppliesTo(type);
    /*
       [2026-12-26 用户口径] **token-MoE 这一支用「完整档」**（再加 C3 候选带宽 4）:
       "token moe agent 加入 cot"。
       原来是**全局**一个档位 (`s_cotTier`，默认 Measured = 只复核 / 候选带关) ⇒ 这里改成
       "全局档位 **或** 这一支自己的档位"：`setCotTier(0)` 仍然能把所有支切回旧档
       (那条历史复跑开关一字不动)，但默认下 token-MoE 的两支拿完整档，其余拿实测档。
       ⚠ 按 §11.5 的读数，**带宽轴是 No-Go**（k=2 −13.3pp / k=8 中性）⇒ 这一格是
       **用户口径要求打开**，不是"量到它有用"。它与 MLP+贪婪杀敌那两支的对照关系
       因此不再成立（同骨干非 CoT 那一支才是对照）。
    */
    const bool legacyForType = tokenMoeFamily(type);
    const bool legacy = (s_cotTier == CotTier::Legacy) || legacyForType;
    verify = on && COT_VERIFY;
    band   = (on && legacy) ? COT_CANDIDATE_BAND_LEGACY : 0;
}

void applyCotProfile(PPOMCTSAgent *ag, ChessBoard::AgentType type)
{
    if (ag == nullptr) { return; }
    /*
       [2026-11-23 ★实测档] 两件机制**分开**写, 因为它们的作用相反:
         C2 复核  —— 实测档/旧档**都开** (锚点 65.0%, 输局 8→4);
         C3 候选带 —— **只有旧档开**; 实测档恒 0 (它就是"14 个和棋换 14 个输局"的来源)。
       口径说明与读数在 chessboard.h 的 `setCotTier` 注释和文档 §12。
    */
    bool verify = false;
    int band = 0;
    cotProfileCompute(type, verify, band);
    ag->verifyPass      = verify;
    ag->candidateBand   = band;
    ag->bandWarmupSims  = COT_BAND_WARMUP;
}

void ChessBoard::cotProfileValuesOf(AgentType type, bool *verify, int *band)
{
    bool v = false;
    int b = 0;
    cotProfileCompute(type, v, b);
    if (verify != nullptr) { *verify = v; }
    if (band != nullptr)   { *band = b; }
}

void ChessBoard::setCotEnabled(bool on) { s_cotEnabled = on; }
bool ChessBoard::cotEnabled() { return s_cotEnabled; }

/* ================================================================
 *  [2026-11] **贪婪杀敌奖励口径**的唯一写法 (`AGENT_PPOMCTS_MLP_KILL`)
 * ================================================================
 *  与 `applyCotProfile` 同一个套路: 一份"元数据算法" (`greedyKillProfileCompute`) +
 *  一个"写进实例"的函数 (`applyGreedyKillProfile`) + 一个"给测试/面板读"的入口
 *  (`greedyKillValuesOf`)。三处共用一个算法, 所以"面板说 A / 实际跑 B"不可能发生。
 *
 *  这四个数就是用户口径的四条机制 (算术见 `KILL_*` 常量的注释):
 *      材质系数 0.1 -> 0.2      (車 0.13 / 兵 0.05, 含每子定额)
 *      每子另加 +0.03           ("多吃" 按个数记账)
 *      终局 ±1    -> ±0.15      (赢一盘 < 吃車 + 吃馬 —— 弱化短期杀将)
 *      势能里的位置权重 -> 0    (Φ 退化成纯材质势能, 把"将安全/空间"摘掉)
 *
 *  ⚠ **只对这一支生效**: 其余 PPO 骨干一个数都不读 (`greedyKill` 默认 false),
 *    于是 mlp / mlp-cot / seq / ... 的全部历史读数保持逐位可比。这是本工程的纪律 ——
 *    "新机制只由界面那一层显式打开, 类默认必须是老口径"。
 * ================================================================ */
/* 口径总开关 (默认开; 关 = 这一支的奖励与 mlp 那一支逐位相同, 用于 A/B) */
static bool s_greedyKillEnabled = true;

/* 四条机制的出厂值 (改数字只改这里)
   ---- 为什么是这四个数 (算术, 单位是 stone.h 的 `Stone::value`) ----
   一方全部非将子力 = **3.5** (車 2x0.5 / 馬炮 2x0.3 / 仕相 2x0.2 / 兵 5x0.1)。
   默认口径 (系数 0.1 / 终局 1.0) 下: 車 0.05, 兵 0.01, 一方全材质 **0.35**
   ⇒ 材质/终局 = 0.35, 也就是"赢一盘 = 吃七个車", 这正是"胜负驱动"的原点。
   贪婪口径 (系数 0.2 + 每子 0.03 / 终局 0.15) 下:
       車 0.13 / 馬炮 0.09 / 仕相 0.07 / 兵 0.05 ; 一方 15 子吃光 **1.15** ; 赢一盘 **0.15**
   ⇒ 材质/终局 = 7.67, 是默认口径的 **22 倍**; 而"吃一个車"已经是"赢一盘"的 0.87 倍、
      "吃車 + 吃馬" 就是 1.5 倍 —— "多吃对方棋子优先"在**数字上**成立, 不靠措辞。

   ---- [2026-11 调优] 位置权重为什么必须是 1.0 (这一条是第一版写错的地方) ----
   用户口径: "这个策略的目的是解决**将奖励稠密化**, 并且**放大奖励信号**"。
   第一版把位置权重设成 0 (想"弱化杀将"), 结果是**把稠密化本身关掉了**:
   `Φ = tanh(材质差/2)` 在两次吃子之间是**常数** ⇒ ΔΦ ≡ 0 ⇒ 安静着法(占 90% 的手)零信号,
   这恰恰与"稠密化"相反。实测 (test/probe_kill_reward, 逐手 ΔΦ):
       位置权重 0 → 安静着法里 |ΔΦ|>1e-3 的占比 = **0.0%**, |target|>0.1 占比 **0.0%**
       位置权重 1 → 同上 **100.0%**, |target|>0.1 占比 **53.9%**, 相对 MSE **0.98**
   位置/空间/机动性/将安全项是 `evaluatePositional()` 里**唯一逐手变化**的成分,
   所以"稠密化"只能靠它 —— 材质奖励与终局奖励天生都是稀疏的。
   ⇒ 位置权重 = **1.0** (与默认口径同一份 Φ), 贪婪口径只改"材质/终局的相对权重"
     与"α 的放大倍数"这两件事。这也让"这支 vs mlp 对照"真的只差奖励权重, 不差势能。

   ⚠ 为什么**不**把系数抬到 0.5 那种量级: critic 头是 `Tanh(h) -> Linear(1)` (输出**不封顶**),
     所以"越界"不是结构限制, 但工程已实测过"叶子价值越大越有害"的剂量曲线
     (chinesechess/docs/agent_optimization_plan_2026_11.md §7)。本口径把目标量级控制在 |target| < 1
     (实测最大 0.87), 是那条曲线上的安全区。 */
static constexpr float KILL_MATERIAL_COEF   = 0.2f;
static constexpr float KILL_CAPTURE_BONUS   = 0.03f;
static constexpr float KILL_TERMINAL_SCALE  = 0.15f;
/* **稠密化**的关键: 1.0 = 保留位置/将安全项 (Φ 逐手变化, 见上面的实测) */
static constexpr float KILL_POS_WEIGHT      = 1.0f;
/*
   **放大信号**的关键: α 乘在势能上。α·Φ 仍是状态函数 ⇒ PBRS 的"不改变最优策略"不变性
   对任何 α 都成立 (推导见 stone.h), 所以这是个**只改信号强度、不改最优解**的旋钮。
   实测 (同一批 seed/局数/模拟数):
       α=1: |target|>0.1 占 53.9% | 目标 σ=0.144 | 相对 MSE 0.98
       α=2: |target|>0.1 占 83.3% | 目标 σ=0.403 | 相对 MSE 0.83  ← 选它
   两条都更好, 而且 critic 的**尺度无关**拟合误差还更低 ⇒ 2.0 不是"赌一个数"。
   ⚠ 这是可扫的旋钮: `probe_kill_reward` 里 3.0 也能直接试, 不必改代码。
*/
static constexpr float KILL_SHAPING_ALPHA   = 2.0f;
/*
   ================================================================
    [2026-11 防黑客] 两条安全阀 (用户第二版方案 §三)
   ================================================================
   用户: "必须配合衰减和潜在奖赏等价, 防止 agent 学会贪吃子、刷将军的黑客行为"。
   本工程**已经有**潜在奖赏等价 (PBRS, stone.h) 与"不吃子只给每步代价"两道防线;
   这里补的两条是"放大"的配套, 否则"放大"就是单向的:

   (1) **塑形衰减** `KILL_SHAPING_DECAY_EPISODES` / `KILL_SHAPING_ALPHA_TO`
       前期 α=2 把稠密信号放大 (让 critic 先学到东西), 在这么多局内线性退到 1.0
       (默认口径), 让真目标接管。**终点是 1.0 而不是 0** —— α=0 等于把稠密信号
       整个关掉 (实测: 安静着法零信号, 见 chinesechess/docs/kill_reward_densification_2026_11.md)。
       窗口取 **2000 局**: 它是工程里"有效果的训练量"的下界 (SFT 是 2000 个局面,
       DAgger 是 6 轮 x 40 局), 且远长于 critic 的跟随速度。
   (2) **和棋惩罚** `KILL_DRAW_REWARD_FRACTION`
       和棋值 = fraction x 终局量级 (输是 −0.15)。
       按**比例**给而不是写死 −0.1: 写死会让"输 −0.15 / 和 −0.10"只差 0.05,
       agent 会拿和棋去换赌博 —— 本工程实测过那个形状 ("14 个和棋换成 14 个输局")。
       ⚠ 与 `truncationBootstrap` 的分工: **截断局不算和棋** (工程一直把
         END_TRUNCATED 与 DRAW 分开统计), 所以截断路径不吃这个惩罚。

       ⚠⚠ **[2026-11 实测: 出厂关掉]** 机制实现好了, 但**默认值取 0.0f (关)**,
       原因是实测到它**有害**。同起点 (`_sft_mlp`) / 同 seed=555 / 各训 50 局 /
       配对 100 局, 只切换这一个旋钮:
           关 (fraction=0)   : 臂A 35胜 28和 37负 | 臂B 37胜 28和 35负  (A 得分 48.6%)
           开 (fraction=−0.1): 臂A 44胜 21和 35负 | 臂B 35胜 21和 44负  (A 得分 55.7%)
       即: 和棋 **−7**, 而被惩罚那一臂的负局 **+9** —— 被压掉的和棋变成了**输局**,
       与被惩罚那一臂自己的目标正好相反。这正是工程记过的 C3 事故形状
       ("14 个和棋换成 14 个输局")。
       ⇒ 结论: 在"材质/终局 = 7.67"这套口径下, agent 已经足够不愿和棋, 再加惩罚
         只会把它推向赌博。**要重开它, 先用 >=3 个 seed 重跑上面那组对照**, 并且
         必须同时看"和棋变化 vs 负局变化", 只看得分率会漏掉这个形状。
   ================================================================
*/
static constexpr int   KILL_SHAPING_DECAY_EPISODES   = 2000;
static constexpr float KILL_SHAPING_ALPHA_TO          = 1.0f;
/* 实测有害 ⇒ 出厂关 (见上面那段读数); 打开的办法: `setGreedyKillProfile` 的常量或
   bench_dense_reward 的 `--b-draw=-0.1` */
static constexpr float KILL_DRAW_REWARD_FRACTION      = 0.0f;

/* ================================================================
 *  [2026-11] **"稠密奖励口径"的注册表** —— 哪些 agent 类型套这一套口径
 * ================================================================
 *  用户: "将当前所有策略优化应用到所有带 transformer 的 agent"。
 *
 *  原来"谁拿这套口径"是硬编码的一条判断 (`type == AGENT_PPOMCTS_MLP_KILL`)。
 *  改成**查表**之后, "把同一套优化应用到另一支骨干" = **表里加一行**, 而不是去改
 *  `greedyKillProfileAppliesTo` / `greedyKillValuesOf` / `antiHackValuesOf` 三处判断
 *  —— 本工程反复栽的"改一处忘了改两处"正是这种散落判断造成的。
 *
 *  ⚠ **注册一条的前提** (不满足就别注册):
 *    1. 该类型必须有自己的**常驻实例**与**独立权重前缀** —— 否则两支持续互相覆盖权重,
 *       而结构相同 ⇒ 载入一定成功 ⇒ **静默串读数**;
 *    2. 该类型必须已经接进 `agentInstance` / `makeAgentInstance` / 后台训练四件套等
 *       所有 switch (也就是"一个能用 agent"的完整接线), 奖励口径只是最后加的那一层;
 *    3. **默认口径不许改** —— 注册 ≠ 修改老 agent; 老 agent 的读数必须保持可比。
 *
 *  当前已注册 (见 kDenseRewardRegs):
 *    * `AGENT_PPOMCTS_MLP_KILL`    → 基座 `AGENT_PPOMCTS_MLP`    (MlpExperts)
 *    * `AGENT_PPOMCTS_TOKMOE_KILL` → 基座 `AGENT_PPOMCTS_TOKMOE` (SeqTokenMoe, transformer)
 *  其余 transformer 骨干 (PPOMCTS / SEQMLP / SEQPLAIN / TOKMOE_SHARED) 的接线清单见
 *  chinesechess/docs/sparse_reward_optimization_plan_2026_11.md §11。
 * ================================================================ */
struct DenseRewardReg {
    ChessBoard::AgentType type;   /* 拿到这套口径的类型 */
    ChessBoard::AgentType base;   /* 它的基座 (同骨干、老口径的那一支; 供对照与文档) */
};
static const DenseRewardReg kDenseRewardRegs[] = {
    { ChessBoard::AGENT_PPOMCTS_MLP_KILL,    ChessBoard::AGENT_PPOMCTS_MLP },
    { ChessBoard::AGENT_PPOMCTS_TOKMOE_KILL, ChessBoard::AGENT_PPOMCTS_TOKMOE },
};
static const int kDenseRewardRegCount = (int)(sizeof(kDenseRewardRegs)
                                              / sizeof(kDenseRewardRegs[0]));

/* 查表: 拿到这套口径的**基座类型** (没注册 = false) */
static bool denseRewardBaseOf(ChessBoard::AgentType type, ChessBoard::AgentType *base)
{
    for (int i = 0; i < kDenseRewardRegCount; i++) {
        if (kDenseRewardRegs[i].type == type) {
            if (base != nullptr) { *base = kDenseRewardRegs[i].base; }
            return true;
        }
    }
    return false;
}

/* 口径的**唯一算法**: 谁拿它 + 五个数的出厂值 */
static void greedyKillProfileCompute(ChessBoard::AgentType type, bool &on,
                                     float &materialCoef, float &captureBonus,
                                     float &terminalScale, float &posWeight,
                                     float &shapingAlpha)
{
    const bool applies = denseRewardBaseOf(type, nullptr);
    on            = applies && s_greedyKillEnabled;
    materialCoef  = KILL_MATERIAL_COEF;
    captureBonus  = KILL_CAPTURE_BONUS;
    terminalScale = KILL_TERMINAL_SCALE;
    posWeight     = KILL_POS_WEIGHT;
    shapingAlpha  = KILL_SHAPING_ALPHA;
}

void applyGreedyKillProfile(PPOMCTSAgent *ag, ChessBoard::AgentType type)
{
    if (ag == nullptr) { return; }
    bool on = false;
    float mc = 0.0f, cb = 0.0f, ts = 1.0f, pw = 0.0f, sa = 1.0f;
    greedyKillProfileCompute(type, on, mc, cb, ts, pw, sa);
    ag->greedyKill          = on;
    ag->greedyMaterialCoef  = mc;
    ag->greedyCaptureBonus  = cb;
    ag->greedyTerminalScale = ts;
    ag->greedyPosWeight     = pw;
    /*
        α 写进 `greedyShapingAlpha` (agent 自己的成员), **不**写 `shapingAlpha` ——
        greedyKill 为假时 alpha 一律取 `shapingAlpha`, 两条路互不影响 (见头文件那一段)。
        ⚠ 口径关掉时也把它复位成 1.0: 关掉口径之后这一支跑的就是 mlp 的老奖励,
          留着一个 2.0 的 α 会让"关掉口径"与 mlp 不再逐位相同 —— 而这是 A/B 的前提。
    */
    ag->greedyShapingAlpha  = on ? sa : 1.0f;
    /*
       [2026-11 防黑客] 两条安全阀随同一份口径走:
         * 口径开着 ⇒ 塑形衰减 + 和棋惩罚按 KILL_* 生效 (放大必须配安全阀);
         * 口径关掉 ⇒ 两个都复位成"关" (0 / 0), 否则"关掉口径"就不再与 mlp 逐位相同。
       它们都**不进权重文件**, 所以面板上必须能读到 (见 selfCheckReport 的"防黑客"节)。
    */
    ag->shapingDecayEpisodes = on ? KILL_SHAPING_DECAY_EPISODES : 0;
    ag->shapingAlphaTo       = KILL_SHAPING_ALPHA_TO;
    ag->drawRewardFraction   = on ? KILL_DRAW_REWARD_FRACTION : 0.0f;
}

/*
 * ============================================================================
 *  [2026-12-25] applyPpoLeafProtocol —— **界面"叶子/探索口径"的唯一实现**
 * ============================================================================
 *  从 `makePpomctsVariant` 里**逐字抽出来** (一行逻辑都没改), 因为原来它只作用在
 *  **决策路径**的实例上, 而后台训练的 clone 是另建的实例 —— clone 停在类默认
 *  (`leafHandBlend=0` = critic 叶子, `c_puct=1.414`) ⇒ **训练标签来自"旧口径的搜索"**。
 *  那正是 `train_ppo --leaf-protocol=prod` 修掉的那条 (+8.7pp, 5 臂并账 t=4.72),
 *  界面这几个 clone 一直没跟上。
 *
 *  `verbose=true`  = 决策路径: 照旧打印那两行 (静默改棋风是本工程反复栽过的坑);
 *  `verbose=false` = 训练 clone: 不重复打印 (同一轮日志里已经有一条)。
 *  三个环境变量覆盖 (`CHESS_PPO_HAND_BLEND` / `_HAND_K` / `_HAND_POS`) 两边都照旧生效。
 * ============================================================================
 */
void applyPpoLeafProtocol(PPOMCTSAgent &ag, bool verbose)
{
    /* 叶子估值的手工评估混入 (b=1.0 默认) */
    float b = 1.0f;      /* [2026-12] 界面默认值：手工评估混入叶子值 */
    /*
       ⚠⚠ K 的界面默认 **400 → 2.0（2026-12 修正，量纲 bug）**：`Chess::evaluate()` 的
       单位是子力值（車 0.5 / 兵 0.1，单方全部非将子力 3.5，加 PST 后量程 ±4.5），
       **不是 ~10³**。K=400 使 `tanh(v/K) ≤ 9.9e-3` ⇒ 手工评估等于没进搜索。
       2.0 与 `stone.h` 的 `REWARD_POTENTIAL_SCALE` 同源。等时 150 ms、40 局配对实测：
       K=2 对 K=400 那一档 = **12 胜 0 负 28 和（65.0%，t=+4.49）、材料差 +2.0**。
    */
    float k = 2.0f;
    const char *hb = std::getenv("CHESS_PPO_HAND_BLEND");
    if (hb != nullptr && *hb != '\0') {
        b = (float)std::atof(hb);
        if (b < 0.0f) { b = 0.0f; }
        if (b > 1.0f) { b = 1.0f; }
    }
    const char *hk = std::getenv("CHESS_PPO_HAND_K");
    const bool kGiven = (hk != nullptr && *hk != '\0');
    if (kGiven) {
        k = (float)std::atof(hk);
        /* 下限从 1.0 放到 0.01：量纲修正后 0.5 / 1.0 都是**合法**的实验档，
           原写法会把 1.0 及以下静默换回 400 —— 旋钮打下去没反应的老坑。 */
        if (!(k > 0.01f)) { k = 2.0f; }
    }
    ag.leafHandBlend = b;
    ag.leafHandK = k;
    /*
       ⚠ `leafHandK` 只在 `leafHandKAuto == false` 时才被读（auto 时 K 由
       `leafHandKBase·sqrt(sims/64)` 算，见 blendHandEval）⇒ 显式给了
       `CHESS_PPO_HAND_K` 必须同时把 auto 关掉，否则这个环境变量是**哑的**
       （"旋钮打下去没反应"正是本工程反复记过的一类坑）。
       与台架 `--hand-k-ppo-*` 同一条纪律。
    */
    if (kGiven) { ag.leafHandKAuto = false; }
    /*
       [2026-12] 叶子手工评估的来源：**界面默认 = `evaluatePositional()`**
       （材质+PST **+ 将安全/空间/机动性/士象**，与 `leafHandPositional` 构造默认同值）。
       依据（等时 150 ms、配对开局、两侧 b=1.0 K=2.0 c=0.7 的头对头）：16 局 87.5%
       （t=+5.61）+ 24 局 79.2%（t=+7.00）并账 **82.5%**、材料差两批 CI 都整段为正。
       ⇒ `evaluate()` 那一格现在是**回退用**的：`set CHESS_PPO_HAND_POS=0`（不改代码）。
       读数见 docs/agent_strength_eval_2026_12.md §12。
    */
    const char *hp = std::getenv("CHESS_PPO_HAND_POS");
    if (hp != nullptr && *hp != '\0') {
        ag.leafHandPositional = (std::atoi(hp) != 0);
        if (verbose) {
            std::fprintf(stderr, "[PPOMCTS] 叶子手工评估 = %s（CHESS_PPO_HAND_POS=%s）\n",
                         ag.leafHandPositional
                             ? "evaluatePositional()（材质+PST+将安全/空间/机动性/士象）"
                             : "evaluate()（材质+PST；局面项关）",
                         hp);
        }
    } else {
        ag.leafHandPositional = true;
        if (verbose) {
            std::fprintf(stderr, "[PPOMCTS] 叶子手工评估 = evaluatePositional()"
                                 "（界面默认；含将安全/空间/机动性/士象；"
                                 "CHESS_PPO_HAND_POS=0 可回退）\n");
        }
    }
    if (verbose) {
        if (b > 0.0f) {
            std::fprintf(stderr,
                         "[PPOMCTS] 叶子估值手工混入: b=%.2f K=%.2f%s%s"
                         "（v=(1-b)·V_nn + b·tanh(v_hand/K)；K 的单位 = evaluate() 的子力单位；"
                         "见 docs/agent_strength_eval_2026_12.md §9）\n",
                         (double)b, (double)k,
                         (hb != nullptr && *hb != '\0') ? " [由 CHESS_PPO_HAND_BLEND 覆盖]"
                                                        : " [界面默认]",
                         kGiven ? " [K 由 CHESS_PPO_HAND_K 显式指定]"
                                : (ag.leafHandKAuto ? " [K 随模拟数自动放大]" : " [K 固定]"));
        } else {
            std::fprintf(stderr,
                         "[PPOMCTS] 叶子估值手工混入**已关闭** (b=0) ⇒ 回到 critic 说话的老路径"
                         "（CHESS_PPO_HAND_BLEND=0）\n");
        }
    }
    /* 探索常数 c_puct: 界面默认 0.7 (量纲修好之后重扫出来的那一格; 1.414 = 旧默认) */
    float cp = 0.7f;
    {
        const char *c = std::getenv("CHESS_PPO_CPUCT");
        if (c != nullptr && *c != '\0') {
            const float v = (float)std::atof(c);
            if (v > 0.0f) {
                cp = v;
                if (verbose) {
                    std::fprintf(stderr, "[PPOMCTS] c_puct 由 CHESS_PPO_CPUCT 覆盖为 %.4f"
                                         "（界面默认 0.7；1.414 = 修正前的旧默认）\n", (double)cp);
                }
            } else if (verbose) {
                std::fprintf(stderr, "[PPOMCTS] CHESS_PPO_CPUCT=\"%s\" 无效（须 > 0）⇒ 用默认 0.7\n", c);
            }
        }
    }
    ag.c_puct = cp;
}

/*
 * ============================================================================
 *  [2026-11 结构优化 · 阶段 0.1] PPO 家族的**唯一构造点**
 * ============================================================================
 *  所有 PPO 家族的实例都从这里建: 9 个 `makePpomcts*Agent()` 与原来 6 处**手抄**的
 *  `new PPOMCTSAgent(..., MlpExperts)` (startupLoad / makeAgentInstance /
 *  aiThinkRawLocked / decideOnEnvRawLocked / loadAgentModel / 后台训练 clone) 都转调它。
 *
 *  它做四件事, 顺序与改造前各工厂**逐字相同**:
 *    1. 查表 —— 不是 PPO 家族 / 忘记登记 ⇒ **响亮失败** (见下面那条 qFatal 的理由);
 *    2. 建网 —— 形状参数全族一致: hidden 64 / gamma 0.99 / lr 0.001 / c_puct 1.414 /
 *       expertHidden 64 / moeAuxCoef 0.1 / withGrad true; 其余旋钮从 spec 取;
 *    3. 位置编码 —— spec 的 posMode2d 列 (conv 那一支**故意是 false**, 见表的注释);
 *    4. 口径与两个开关 —— reward / thinkControl / fuseLeafEval。
 *
 *  ⚠ `applyPpoBalance` **刻意不在这里**: 它由调用方在构造之后自己调 (conv 那一支不调,
 *    因为没有门控)。改造前就是这个分工, 挪进来会悄悄改掉 conv 的行为。
 * ============================================================================
 */
PPOMCTSAgent *makePpomctsVariant(Chess &env, ChessBoard::AgentType type)
{
    const PpoVariantSpec *sp = ppoSpecOf(type);
    if (sp == nullptr) {
        /*
           "忘记登记"是这张表唯一能引入的新事故 (改造前是"忘记改第 10 处 switch")。
           所以这里**响亮失败**: 若悄悄建一个默认骨干的实例, 界面会显示 A、实际跑 B,
           而那正是本工程记录过很多次的最坏形状。
        */
        qFatal("[PPOMCTS] agent 类型 %d 不在 kPpoVariants[] 表里 —— 新增 agent 必须先在"
               " chessboard.cpp 的 PPO 规格表里加一行 (见那里的注释)",
               (int)type);
        return nullptr;   /* qFatal 之后的兜底, 让编译器看清 sp 非空 */
    }
    /*
       [2026-12] `c_puct` 界面默认 **1.414 → 0.7**（与 `PPOMCTSAgent` 构造默认同值）。
       依据：叶子值修成 `tanh(v_hand/2.0)` 之后 Q 的量级回到 ±1，PUCT 探索项的相对强度变了
       —— 等时 150 ms 配对实测 **c=0.7 对 c=1.414 = 81.2%（t=+3.42）**、c=2.5 对 1.414 = 25.0%、
       c=0.35/0.5 对 0.7 不显著 ⇒ 好区间 [0.35, 0.7]。见
       `docs/agent_strength_eval_2026_12.md` §10。可用 `CHESS_PPO_CPUCT` 覆盖。
       ⚠ 这一段**必须算在 conv 那一支之前**：原来 conv 提前 `return`，把 c_puct 写死成
       1.414f，并且跳过下面那段共用的"叶子估值口径" ⇒ **PPOMCTSConvAgent 静默停在旧口径**
       （c_puct=1.414 且 b=0 = 叶子值全靠 critic）。修法就是让两支共享同一段。
    */
    float cpuct = 0.7f;
    {
        const char *cp = std::getenv("CHESS_PPO_CPUCT");
        if (cp != nullptr && *cp != '\0') {
            const float v = (float)std::atof(cp);
            if (v > 0.0f) {
                cpuct = v;
                std::fprintf(stderr, "[PPOMCTS] c_puct 由 CHESS_PPO_CPUCT 覆盖为 %.4f"
                                     "（界面默认 0.7；1.414 = 修正前的旧默认）\n", (double)cpuct);
            } else {
                std::fprintf(stderr, "[PPOMCTS] CHESS_PPO_CPUCT=\"%s\" 无效（须 > 0）⇒ 用默认 0.7\n", cp);
            }
        }
    }
    PPOMCTSAgent *ag = nullptr;
    if (sp->convClass) {
        /*
           独立类: 参数 (通道数 / 残差块 / 坐标通道) 由类自己给全, backbone 列对它是无效值。
           [2026-12] 它**也**吃共享的 c_puct 与下面那段叶子估值口径（原来没有）。
           ⚠ 这一支现在**没有可用检查点**（前缀 `weights/ppomcts_conv_dense_agent.dat` 盘上
           没有文件，见 chessboard_agentinstance.cpp 的注释：新结构从空网起步）⇒ 这两处对
           它只是"口径对齐"，不会改变任何已有读数；要量它的棋力得先训出权重。
        */
        ag = new PPOMCTSConvAgent(env, /*hiddenDim=*/64, 0.99f, 0.001f, cpuct,
                                  PPOMCTSConvAgent::CONV_CHANNELS,
                                  PPOMCTSConvAgent::CONV_BLOCKS,
                                  /*withGrad=*/true,
                                  PPOMCTSConvAgent::CONV_COORD_PLANES);
    } else {
        ag = new PPOMCTSAgent(env, 64, 0.99f, 0.001f, cpuct, 64, 0.1f, true,
                              sp->backbone,
                              sp->convBlocks, sp->convCoordPlanes,
                              sp->seqTokDim, sp->seqAdaptive,
                              sp->tokenMoeE, sp->tokenMoeK,
                              sp->tokenMoeLastOnly, sp->tokenMoeAuxCoef,
                              sp->hierPolicy, sp->thinkingHead,
                              /*boundedCriticHead=*/false, /*loopK=*/sp->loopK);
        if (sp->posMode2d) {
            applyPpomctsPosMode(*ag);
        }
        switch (sp->reward) {
        case PpoRewardProfile::None: break;
        case PpoRewardProfile::Cot:  break;      /* CoT 档位改由下面那段按名单统一落地 */
        case PpoRewardProfile::Kill: applyGreedyKillProfile(ag, type); break;
        }
        /*
           [2026-12-26 用户口径] **给 `+ seq + tokmoe + kill` 也开 CoT**:
           CoT 档位从 `reward == Cot` 那一格**独立出来**, 判据统一走
           `cotProfileAppliesTo(type)` (名单只有一处可读) —— 否则"既换奖励又要档位"
           那一支在枚举里表达不出来 (reward 只有一格, 而 Kill 与 Cot 是两件事)。
           ⇒ `reward` 列现在只表达"换的是什么**奖励**", "拿不拿**档位**"由名单决定。
           行为等价性: 原本拿档位的四支 (TOKMOE / TOKMOE_SHARED / MLP_COT /
           CONV_MOE_COT) 仍在名单里 ⇒ 结果与改动前逐字相同; 新增的是 TOKMOE_KILL。
        */
        if (ChessBoard::cotProfileAppliesTo(type)) { applyCotProfile(ag, type); }
        if (sp->thinkControl) { ag->thinkControl = true; }
        if (sp->fuseLeafEval) { ag->fuseLeafEval = true; }
    }
    /*
       ================================================================
       [2026-12 棋力评估 → **界面默认已启用**] 叶子估值的手工评估混入
       （`leafHandBlend`，默认 **1.0**）
       ================================================================
       口径与读数见 `chinesechess/docs/agent_strength_eval_2026_12.md` §2.2 / §5.1 / §2.5.3：
         * b=0 = 旧行为：叶子值 = critic 的 V ×leafValueScale；
         * b=1.0 = 叶子值换成 `Chess::evaluate()` 的 tanh 归一（策略先验仍来自网络）。
       为什么**默认开**（本轮把业主决策落了地）：
         * agent 对纯 MCTS（等模拟数、40 局）**22.5% → 50.0%**（CI 不重叠）；
         * **真等时**（时间闸、等时比 1.00×）：150 ms 40 局 **47.5% [32.9, 62.5]**、
           1056 ms（≈mcts-800）48 局 **41.7% [28.8, 55.7]** —— 同一档在改动前是
           12.5% / 17.5% 与 15.0% / 5.0%（**决定性落后**）；
         * 顺带变快：`b >= 1` 时 `leafHandOnly()` 跳过那次**被 ×0 丢掉**的 critic
           前向（同轮 A/B 每步 **154.2 → 34.5 ms**，4.47×）⇒ 同样时间能多搜 4–10×。
       ⚠ 已知代价（写在同文档里，不粉饰）：
         * 对 `AB`(depth 2) **仍 2.5%**（那是另一个量级的问题，这条改动治不了）；
         * 终局材料稳定净亏 0.6–1.0 子（赢在将杀、输在子力）；
         * 推理时叶子信号**不再来自 critic** ⇒ "训练 critic 还有没有意义"这个问题
           （`docs/heads_policy_value_regret_2026_12.md` 的 T3）需要重新回答。
       回到旧行为只需一个环境变量（不需要改代码）：
             set CHESS_PPO_HAND_BLEND=0        （可选 CHESS_PPO_HAND_K=2.0）
       ⚠ 默认生效时**响亮报告一行**（stderr）：静默改棋风是本工程反复栽过的坑。
       ================================================================
    */
    /*
       [2026-12-25] 叶子/探索口径已抽成 `applyPpoLeafProtocol(ag, verbose)` ——
       因为**后台训练的 clone** 也是另建的实例, 它原来停在类默认 (b=0 critic 叶子 +
       c_puct=1.414) ⇒ 训练标签来自"旧口径的搜索" (就是 train_ppo --leaf-protocol=prod
       修掉的那条, +8.7pp / 5 臂并账 t=4.72)。现在决策实例与 clone 调同一个函数。
    */
    applyPpoLeafProtocol(*ag, /*verbose=*/true);
    /* [2026-12-18 §T2/§T3] 训练口径的环境变量旋钮（实现在 ppomcts_agent.cpp；台架也要调） */
    applyTjongTrainingEnv(ag);
    return ag;
}

bool ChessBoard::greedyKillProfileAppliesTo(AgentType type)
{
    return denseRewardBaseOf(type, nullptr);
}

void ChessBoard::greedyKillValuesOf(AgentType type, bool *on, float *materialCoef,
                                    float *captureBonus, float *terminalScale,
                                    float *posWeight, float *shapingAlpha)
{
    bool o = false;
    float mc = 0.0f, cb = 0.0f, ts = 1.0f, pw = 0.0f, sa = 1.0f;
    greedyKillProfileCompute(type, o, mc, cb, ts, pw, sa);
    if (on != nullptr)            { *on = o; }
    if (materialCoef != nullptr)  { *materialCoef = mc; }
    if (captureBonus != nullptr)  { *captureBonus = cb; }
    if (terminalScale != nullptr) { *terminalScale = ts; }
    if (posWeight != nullptr)     { *posWeight = pw; }
    /* 口径关掉时**生效的** α 是 1.0 (见 applyGreedyKillProfile 的说明), 如实回报 */
    if (shapingAlpha != nullptr)  { *shapingAlpha = o ? sa : 1.0f; }
}

void ChessBoard::antiHackValuesOf(AgentType type, int *decayEpisodes, float *alphaTo,
                                  float *drawFraction)
{
    const bool applies = denseRewardBaseOf(type, nullptr) && s_greedyKillEnabled;
    if (decayEpisodes != nullptr) { *decayEpisodes = applies ? KILL_SHAPING_DECAY_EPISODES : 0; }
    if (alphaTo != nullptr)       { *alphaTo = KILL_SHAPING_ALPHA_TO; }
    if (drawFraction != nullptr)  { *drawFraction = applies ? KILL_DRAW_REWARD_FRACTION : 0.0f; }
}

void ChessBoard::setGreedyKillEnabled(bool on) { s_greedyKillEnabled = on; }
bool ChessBoard::greedyKillEnabled() { return s_greedyKillEnabled; }

void ChessBoard::setCotTier(int tier)
{
    /* 越界即夹回默认 (实测档) —— 一个拼错的口径值不该静默变成"另一个档" */
    s_cotTier = (tier == (int)CotTier::Legacy) ? CotTier::Legacy : CotTier::Measured;
}
int ChessBoard::cotTier() { return (int)s_cotTier; }

/*
   档位决定的主搜索预算: 只复核 ⇒ 1.25·S = 1600 ⇒ S = 1280;
   旧档 (复核 + 候选带) ⇒ 1.375·S ≈ 1600 ⇒ S = 1160。
   ⚠ 这是"等**总模拟**"口径, 不是"等墙钟" —— 两个档位的墙钟本来就差一点。
*/
int ChessBoard::cotMainSims()
{
    return (s_cotTier == CotTier::Legacy) ? PPO_MLP_COT_SIMS_LEGACY
                                          : PPO_MLP_COT_SIMS_MEASURED;
}

/*
   [2026-12-26] **token-MoE 家族**的主搜索预算也跟档位走 (按总模拟 ≈1750 反算,
   与 `PPO_TOKMOE_SIMS = 1400` 同口径 —— 那是"实测档"的那一格):
       实测档 (只复核):        1400 => 1400 + 2x175  = 1750   (= PPO_TOKMOE_SIMS)
       完整档 (复核 + 候选带): 1273 => 1273 + 159 + 318 = 1750  (1273 * 1.375 ≈ 1750)
   ⚠ 只改"入参", 总数对齐不动: 拿它跟别的支比棋力时仍要**显式给同一个 `--sims`**
     (bench 那边按骨干取档位默认, 见 `--cot-ppo-a` 的自动档)。
*/
int ChessBoard::cotMainSimsTokMoe()
{
    /*
       token-MoE 家族的档位**恒为完整档** (见 `cotProfileCompute` 的 legacyForType) ⇒
       预算也只有一个值。写成函数而不是在表里写常数, 是为了让"档位 ⇄ 预算"的对应
       只有一处 (同一个文件里改档位的人顺手就能看见这个数)。
       `PPO_TOKMOE_SIMS`(1400) 仍是"实测档"那一格, 留作回退/对照时的口径。
    */
    return PPO_TOKMOE_FULL_TIER_SIMS;            /* 1273 => 1273*1.375 ≈ 1750 */
}


PPOMCTSAgent *makePpomctsTokMoeAgent(Chess &env)
{
    /*
       [2026-11 C7] **完整思维链档位** (C1 PV / C2 定招后复核 / C3 候选带宽 /
       C6 结构化决策说明): 只有 token-MoE 这一支默认开, 见 `applyCotProfile`
       与 chessboard.h 的说明。放在这里是因为本函数是 token-MoE 的**唯一构造点**
       (预加载 / 工厂 / 兜底 / 训练 clone 全走它), 所以不存在"某条路径忘了开"。
       [2026-11 阶段 0.1] 这条纪律现在由 `kPpoVariants[]` 的 reward 列落实:
       本支 = PpoRewardProfile::Cot, 而"唯一构造点"就是 makePpomctsVariant。
    */
    return makePpomctsVariant(env, ChessBoard::AGENT_PPOMCTS_TOKMOE);
}
/*
 * ================================================================
 *  [2026-10 第五轮 · 下一步实验] **AGENT_PPOMCTS_SEQPLAIN 的构造点**
 * ================================================================
 *  对照臂: **单 trunk + 共享 FFN, 没有任何路由** (`Backbone::SeqPlain`)。
 *  构造与其它 PPO 逐字相同 (hidden 64 / gamma 0.99 / lr 0.001 / c_puct 1.414 /
 *  expertHidden 64 / aux 0.1), 加 2d 位置编码 —— 必须在 `loadModel` **之前**设置
 *  (模式是权重文件自描述的一部分, 顺序写反会变成"权重与网不匹配")。
 *  它进界面的目的不是"更可能赢", 而是让"路由 vs 不路由"能在同一套搜索/训练/评估下对打
 *  (`chinesechess/docs/token_moe_agent_2026_10.md` §6.5: 与 tok-moe 的 CE 只差 0.031 nats、
 *  200 局头对头 52.8%、材料差 CI 跨 0 ⇒ 路由没换来棋力, 却要多付 4 倍 FFN 参数)。
 * ================================================================
 */
PPOMCTSAgent *makePpomctsSeqLoopAgent(Chess &env)
{
    /*
       [2026-12] **循环深度 (Loop Transformer, A2 臂) 的唯一构造点**:
       1 块 seq transformer 应用 loopK=2 次 (权重共享), 见
       `chinesechess/docs/loop_transformer_agent_2026_12.md`。参数全在 spec 表那一行 (loopK 列):
         * backbone = SeqLoop, loopK = 2, 2d 位置编码, 奖励/档位/融合都是默认关;
         * 权重带 `#LOOP:2` 标记 (循环不改参数量 ⇒ 只能靠标记拦错配)。
       读数: P1 (BC 300 局面) A2 vs A1 −0.085 nats inconclusive; P2 200 局 50.7%
       （Wilson [43.9,57.6]）⇒ No-Go (文档 §9.4)。接界面是按用户口径的显式要求。
    */
    return makePpomctsVariant(env, ChessBoard::AGENT_PPOMCTS_SEQLOOP);
}
/*
 * ================================================================
 *  [2026-12-18 用户口径] **AGENT_PPOMCTS_CONV_MOE_COT 的构造点**
 * ================================================================
 *  "ppo + mcts + alphazero + moe + convres + cot agent"。
 *  参数全在 `kPpoVariants[]` 那一行 (backbone = ConvExperts, reward = Cot,
 *  cvCls = false, pos2d = false), 所以**这里只转调那一处** ——
 *  手抄参数就是"训练用的那一支与决策用的那一支对不上"的老路。
 *  ⚠ 思维链档位由 `applyPpoInferenceDefaults` 那一段的 `applyCotProfile` 接线
 *    (实测档: verifyPass=true, candidateBand=0)。
 * ================================================================
 */
PPOMCTSAgent *makePpomctsConvMoeCotAgent(Chess &env)
{
    return makePpomctsVariant(env, ChessBoard::AGENT_PPOMCTS_CONV_MOE_COT);
}
PPOMCTSAgent *makePpomctsSeqPlainAgent(Chess &env)
{
    /* [2026-11 阶段 0.1] 构造转调 spec 表 (posMode2d = true) */
    return makePpomctsVariant(env, ChessBoard::AGENT_PPOMCTS_SEQPLAIN);
}
/*
 * ================================================================
 *  [2026-11 O17 用户口径] **AGENT_PPOMCTS_TOKMOE_SHARED 的构造点**
 * ================================================================
 *  用户: "使用新的 c++ 类实现 PPO actor/critic 共享 trunk, 然后接入完整的思维链"。
 *
 *  与 `makePpomctsTokMoeAgent` 的差别**只有一个构造参数** (骨干枚举):
 *      SeqTokenMoe        -> 两张网各背一套骨干 (`actorP` / `critic`)
 *      SeqTokenMoeShared  -> 一份骨干 + 两个头 (`RL::SharedTrunkNet`)
 *  其余形状参数逐字相同 (hidden 64 / gamma 0.99 / lr 0.001 / c_puct 1.414 /
 *  expertHidden 64 / aux 0.1), 位置编码同样是 **2d** —— 于是"共享 vs 分离"真的是
 *  单变量对照, 权重前缀独立 (`weights/ppomcts_tokmoe_shared_agent.dat`)。
 *
 *  ⚠ 模拟预算**故意比 tok-moe 少**: 每模拟只跑一次骨干 ⇒ 同样的墙钟时间能多搜
 *    ~1.7 倍模拟。预算由 `agentSimsOf` 给出 (见那里的实测/换算说明)。
 * ================================================================
 */
/*
 * ================================================================
 *  [2026-11 用户口径] **AGENT_PPOMCTS_MLP_COT 的构造点** (MLP 专家 + 第一档思维链)
 * ================================================================
 *  骨干与 `makePpomctsMlpAgent` **逐字相同** (Backbone::MlpExperts, hidden 64 / aux 0.1),
 *  外加一次 `applyCotProfile` —— 第一档思维链 (C1 PV / C2 复核 / C3 候选带宽 / C6 说明)。
 *  为什么单独一个函数而不是给 mlp 那一支加开关: 那一支是对照用的便宜骨干, 它的读数
 *  必须保持逐位可比; 见 AGENT_PPOMCTS_MLP_COT 枚举处的说明。
 *  ⚠ 模拟预算由 `agentSimsOf` 给 (`PPO_MLP_COT_SIMS`), 按**总模拟数** 1595≈1600 对齐。
 * ================================================================
 */
PPOMCTSAgent *makePpomctsMlpCotAgent(Chess &env)
{
    /* [2026-11 阶段 0.1] 构造转调 spec 表 (reward = Cot, posMode2d = true) */
    return makePpomctsVariant(env, ChessBoard::AGENT_PPOMCTS_MLP_COT);
}
/*
 * ================================================================
 *  [2026-11 用户口径] **AGENT_PPOMCTS_MLP_KILL 的构造点** (MLP 专家 + 贪婪杀敌奖励)
 * ================================================================
 *  用户: "增加新的 PPO + MOE + MLP agent 实现贪婪杀敌策略, 强调多吃对方棋子优先,
 *         弱化短期杀将能力"。
 *
 *  骨干与 `makePpomctsMlpAgent` **逐字相同** (Backbone::MlpExperts, hidden 64 / aux 0.1),
 *  外加一次 `applyGreedyKillProfile` —— 奖励口径换成"吃子优先/弱化杀将"那一套
 *  (四个数见 `applyGreedyKillProfile` 的注释)。**刻意不给 mlp 那一支加开关**: 那一支是
 *  本工程最常拿来做对照的便宜骨干, 它的历史读数与"等预算对弈"口径必须保持可用。
 *
 *  ⚠ 与 mlp-cot 的区别: 那一支改的是**搜索口径** (档位), 这一支改的是**奖励口径**。
 *    两者都可能将来合流, 但现在必须分开 —— 同时开两个变量就没法归因。
 *  ⚠ 模拟预算由 `agentSimsOf` 给 (`PPO_MLP_KILL_SIMS` = `PPO_MLP_SIMS`), 与 mlp 同档。
 * ================================================================
 */
PPOMCTSAgent *makePpomctsMlpKillAgent(Chess &env)
{
    /* [2026-11 阶段 0.1] 构造转调 spec 表 (reward = Kill, posMode2d = true) */
    return makePpomctsVariant(env, ChessBoard::AGENT_PPOMCTS_MLP_KILL);
}
/*
 * ================================================================
 *  [2026-11 用户口径] **AGENT_PPOMCTS_TOKMOE_KILL 的构造点**
 *  (token-MoE 骨干 + 同一套稠密奖励口径)
 * ================================================================
 *  骨干与基座 `makePpomctsTokMoeAgent` **逐字相同** (Backbone::SeqTokenMoe, E=4/K=1/
 *  只换最后一层 + 2d 位置编码), 外加一次 `applyGreedyKillProfile` —— 口径由
 *  `kDenseRewardRegs` 注册表给出 (与 MLP_KILL 共用同一份五个数)。
 *  ⚠ 这是"把同一套优化应用到 transformer 骨干"的**第一支样板**: 其余四支
 *    (PPOMCTS / SEQMLP / SEQPLAIN / TOKMOE_SHARED) 照本函数复制即可, 清单见
 *    chinesechess/docs/sparse_reward_optimization_plan_2026_11.md 的 §11。
 *  ⚠ 构造必须走这里: 手抄参数会得到一个"结构对、口径没换"的实例, 而奖励不进权重文件
 *    ⇒ 载入/存盘/对弈全都不报错 (只有棋风与读数安静地不同)。
 * ================================================================
 */
PPOMCTSAgent *makePpomctsTokMoeKillAgent(Chess &env)
{
    /* [2026-11 阶段 0.1] 构造转调 spec 表 (E=4/K=1/只换最后一层 + reward = Kill) */
    return makePpomctsVariant(env, ChessBoard::AGENT_PPOMCTS_TOKMOE_KILL);
}
/*
 * ==================================================================
 *  [2026-11] PG 后台训练的**截断伪终局奖励** —— 接线的唯一写法
 * ==================================================================
 *  实测 (probe_pg_round): `PGEagent::train(1 局, 40 手)` / `(1,120)` / `(4,40)`
 *  三种规模训练完之后**权重逐字节相同**、`lastTrainLoss == 0`。
 *  根因: 从标准开局自对弈几乎必然"跑到步数上限", 而那条路径把每步 reward 设成 0;
 *  `DPG::reinforce1` 用折扣回报, 全 0 奖励 ⇒ 回报全 0 ⇒ 优势全 0 ⇒ **梯度 0**。
 *  于是界面上"后台训练在跑"、PG 的权重却一条都不动 —— 这正是 test_match [2.7k] 的
 *  两条正对照一直红的原因 (它们没错, 是 PG 真的没在学)。
 *
 *  修法: 截断时用**终局子力差**当伪终局奖励 (与 PPO 那一侧的势能塑形是同一件事)。
 *  ⚠ 与 applyPpoBalance 同一条纪律: **类默认仍是 0 (逐位不变)**, 只在界面这一层
 *    显式打开 —— bench/历史读数的口径不受影响。
 * ==================================================================
 */
static constexpr float PG_TRUNCATION_REWARD_SCALE = 0.5f;

void applyPgTruncationReward(PGEagent &ag)
{
    ag.truncationRewardScale = PG_TRUNCATION_REWARD_SCALE;
}
PPOMCTSAgent *makePpomctsTokMoeSharedAgent(Chess &env)
{
    /*
       [2026-11 C4/C5] 这一支是"完整思维链"的落点, 所以那两个头也开在这里:
         hierPolicy=true   : 策略概率走 π(from)·π(to|from) (独立的 from 头);
         thinkingHead=true : 思考头 (自监督: 目标的归一化熵 / |价值目标|)。
       ⚠ 与 tok-moe **不同**的不只是"骨干几份": 参数与权重格式也变了 (多了两个头),
         所以两支的权重互不通用 (参数量守卫会拒) —— 这正是"单变量对照"之外必须
         说清楚的一条 (对照的是"共享与否", 不是"有没有 C4/C5")。要严格单变量就把
         这两个参数置 false, 会得到只有 O17 的那一版。
       [2026-11 阶段 0.1] 下面三处接线现在都在 spec 表里:
         hierPolicy/thinkingHead = true (第 11/12 列), reward = Cot, posMode2d = true;
         thinkControl = true 与 fuseLeafEval = true (最后两列)。
    */
    /* [2026-11 C5] 思考头驱动搜索控制 (候选带宽度随"目标有多尖"变) */
    /*
       [2026-11 O17 + C7] **完整思维链档位**接在这一支上 (与 tok-moe 同一条口径):
       C1 PV / C2 定招后复核 / C3 候选带宽 / C6 决策说明。放在这里是本函数的唯一
       构造点收口 —— 与 `makePpomctsTokMoeAgent` 同一写法, 见 `applyCotProfile`。
    */
    /*
       [2026-11 O17] **叶子估值与前向融合**: 共享 trunk 的全部意义就在这一次前向里。
       开关放在 agent 上 (默认关), 这里打开 ⇒ "每模拟骨干前向 2 -> 1"。
    */
    return makePpomctsVariant(env, ChessBoard::AGENT_PPOMCTS_TOKMOE_SHARED);
}
/*
 * DQN+AB (AB 当 DQN 的 planning head) 的一次决策预算。
 * 单位是**搜索节点数** (= 网络前向次数), 不是模拟次数: TB 骨干实测 ~3 ms/节点,
 * 所以 256 节点 ≈ 0.8 s/步、能搜到 2~3 层 (bench_dqnab_vs_ab 实测深度 2.5)。
 * 要更深的规划就把它调大 (线性变贵), 或者把骨干换成 MLP (同一套算法便宜两个数量级,
 * 同样预算能搜 4~6 层)。
 */
/*
   DQN+MCTS (稀疏MoE+TB专家) 每次决策的模拟次数。

   实测 (本机, Release): 一次叶子估值 (骨干 1 次前向) = 2.9~3.0 ms ⇒ 40 次模拟 = 123~135
   ms/步、120 次 = 364~371 ms/步。

   为什么取 120 而**不是** 40 (我最初填的就是 40): 40 次时搜索**退化了** —— 开局有 ~40 个
   合法着法, 每个孩子恰好被访问 1 次、严格打平, 于是根选择退化成"按先验顺序取第一个孩子"
   (先验 = 合法槽位上 Q 的 softmax) = 一层 Q 贪心, MCTS 那部分等于没干活。
   证据 (`bench_dqnmcts_moe --mode=agree --positions=16 --sims=40 --sims2=120`): 两个预算
   选出的着法一致率 **0/16 = 0%** —— 预算确实是这条路径上真的会改行为的旋钮。
   同一份工具里也能看到: 稀疏路由 vs 等参数稠密 = 3.99x, 所以"省算力"这件事已经由骨干
   拿到了, 这里把省下来的时间还给搜索。

   旧类 DQNMCTS_ITERATIONS=200 不能照搬: 那是 d_model=90 的稠密 MoE 预算 (一次模拟便宜
   两个数量级), 搬过来就是 1.3 s/步。
*/
/* 单局手数上限已集中到 ChessBoard::DEFAULT_MAX_PLIES (界面上可用 setMaxPliesPerGame 调) */

/*
 * 后台训练的单轮规模。训练线程只在每轮开始时检查停止标志, 所以这几个数字直接
 * 决定"关窗要等多久"。原来是 4 局 x 200 步 x 50 次 MCTS 模拟 —— 每步都要跑网络
 * 前向, 一轮可能几分钟, 关窗时 GUI 线程会冻在 join() 上。
 *
 * ---- BG_TRAIN_SIMS 为什么从 20 提到 400 (2026-09) ----
 * 20 次模拟在象棋中局是**结构性退化**: 实测根节点平均有 38.7 个合法着法
 * (bench_ppo_sims --probe-positions), 而选择阶段只在"未展开列表为空"时才向下深挖
 * (见 ppomcts_agent.cpp 的 SELECTION)。于是
 *     前 #legal 次模拟 = 把先验最高的那些孩子各展开一次 (每人恰好 1 次访问),
 *     max(0, sims − #legal) 次才是真正的深挖。
 * 20 < 38.7 ⇒ **一次深挖都没有**, 搜索只铺开了先验最高的 20 个孩子。于是
 *     π_target = "我自己前 20 名上各 1/20 的均匀分布",
 *     出招      = 从这个均匀分布里采样 (温度 1.0)。
 * 也就是说搜索提供的信息量是**零**: 目标只教网络"对你自己的先验前 20 名保持均匀",
 * 是一个把先验抹平的算子 —— 这直接解释了"跑很多轮棋力不动"。
 * 提到 400 后深挖余量约 361 次 (90%), 目标才真正携带搜索结果。
 * 代价: 每步约 8 ms/模拟 (当前 5.2e7 参数的骨干) ⇒ 单步从 ~0.16 s 涨到 ~3.2 s;
 * 一轮 (1 局 x 60 手上限) 从秒级变成分钟级, 所以 BG_TRAIN_EPISODES 保持 1,
 * 关窗等待时间仍由单轮决定。
 */
/*
 * 每局步数上限。
 * ⚠️ **不要调到 32 以下**: SAC+AZ / DQN+AB 的 learnBatch 有"回放池 < batchSize(=32)
 * 就直接返回、连 m_lastLoss 都不写"的门控 (sacazagent.cpp:857 / dqnabagent.cpp:1152),
 * 而 clone 每轮都是从空池开始 —— 少于 32 手的一轮会**一次梯度更新都不做**, 却照样
 * 把"没变过的权重"写回主 agent (损失曲线也不会上报, 因为 m_lastLoss 还是 NaN)。
 * test_match [2.13] 的第一版给了 6 手, 正是这么失败的 (三个 agent 全部"上报 0 次")。
 */
/*
 * ================================================================
 *  [2026-10 第四轮] 后台训练的**对手池** (混合对局)
 * ================================================================
 *  用户口径: "实现 mcts, abagent-1,2,3,4 混合对局, mcts 对局数量占 50%,
 *            其余 abagent 平分, 按照均匀分布采样选择 agent 对弈训练"。
 *
 *  落地: 两个 PPO 变体 (AGENT_PPOMCTS / AGENT_PPOMCTS_CONV) 的后台训练 clone 在
 *  `trainSelfPlay` 之前打开对手池 —— 每局按均匀分布抽一个对手 (MCTS 50%,
 *  AB-L1..L4 各 12.5%), 对手的手**不进学习方的样本** (只推进局面), 每局换先手。
 *  语义与两条边界的完整说明见 `src/ppomcts_agent.h` 的"训练对手池"一节。
 *
 *  ⚠ **代价**: MCTS 对手 800 次迭代 ≈ 1.0 s/手 (实测 1.24 ms/迭代), 一局 60 手上限里
 *    它大约走一半 ⇒ **每轮多 ~30 s**; AB-L1..L4 是 0/3/34/90 ms 量级, 可忽略。
 *    换来的东西是"学习方的回报带着真对手的影响" —— 纯自对弈学到的永远是"怎么跟自己下"。
 *  ⚠ 关掉它就回到纯自对弈 (与改动前逐位相同): 把下面这个常量改成 false。
 * ================================================================
 */
/*
 * EVAB 后台训练的搜索深度。**不能照抄界面的 EVAB_DEPTH(6)**: 一轮是
 * BG_TRAIN_EPISODES 局 x BG_TRAIN_MAX_MOVES 手, 而 EVAB 的每一手要搜两次
 * (playDepth 选步 + labelDepth 生成 TD-leaf 标签, 见 evagent.h 的 trainSelfPlay)。
 * 本机实测 (初始局面): depth 4 = 90 ms, depth 5 = 188 ms, depth 6 = 890 ms,
 * 于是一轮 60 手在 3+4 下约 10 s、在 4+5 下约 17 s、照抄 6 就是分钟级 ——
 * 而关窗要等整整一轮 (训练线程只在每轮开头看停止标志, 见 stopBackgroundTraining)。
 * 取 3/4 是"一轮留在 10 s 量级"与"标签必须比选步更深"这两条的交点。
 */
/*
 * SAC+AZ 后台训练每步的模拟次数。MLP 骨干实测 ~0.05 ms/模拟, 所以这里直接用
 * BG_TRAIN_SIMS(400): 一轮 60 手约 1.2 s, 而且 400 远大于分支数 (~39), π 目标是
 * 真搜索出来的 (与 C16 那条"20 次模拟 = 零深挖"同一个道理)。
 */
/*
 * 稀疏 MoE 骨干那一个变体: 实测 ~10.9 ms/模拟, 所以**不能用 400**
 * (400 x 60 手 ≈ 4.4 分钟/步…… 实际是 4.4 分钟一轮都不止)。
 * 界面上的决策预算是 16 次 (175 ms/步, 见 SACAZ_MOE_SIMS), 但训练要的是 π 目标质量:
 * 16 < 分支数 38.7 ⇒ **一次深挖都没有**, 目标退化成"把自己先验前 16 名抹平"(C16)。
 * 给 64: 刚过分支数地板, 深挖余量约 25 次 (39%), 一轮 60 手约 42 s —— 与
 * PPO+MCTS 那一档 (分钟级) 同一量级, 关窗等待可以接受。
 */

/* 这个 agent 的后台训练临时前缀 (见上面那段注释) */
/*
   [2026-11 遗留修复 · 表驱动] 原来是 16 个 case 的 switch;
   现在是一张表 + 一次线性查表 (agent 类型只有 27 个, 查表开销可忽略)。
   加一支 agent = 表里加一行 (以前是 switch 里加一个 case)。
   每个 case 的注释逐字挪到对应表行上方 (同一注释块只出现一次)。
*/
struct TmpWeightsEntry
{
    ChessBoard::AgentType type;
    const char * value;
};
static const TmpWeightsEntry kTmpWeightsTable[] = {
    { ChessBoard::AGENT_PPOMCTS_MLP, TMP_WEIGHTS_PPOMCTS_MLP },
    /* conv 骨干那一支: 自己的临时前缀 (理由见它的定义处) */
    { ChessBoard::AGENT_PPOMCTS_CONV, TMP_WEIGHTS_PPOMCTS_CONV },
    /* [2026-10 第五轮] 新骨干: 自己的临时前缀 (理由见 TMP_WEIGHTS_PPOMCTS_SEQMLP 的定义) */
    { ChessBoard::AGENT_PPOMCTS_SEQMLP, TMP_WEIGHTS_PPOMCTS_SEQMLP },
    /* [2026-10 第五轮] token 级 MoE: 自己的临时前缀 (理由见它的定义处) */
    { ChessBoard::AGENT_PPOMCTS_TOKMOE, TMP_WEIGHTS_PPOMCTS_TOKMOE },
    /* [2026-10 第五轮 · 下一步实验] 无路由对照臂: 自己的临时前缀 */
    { ChessBoard::AGENT_PPOMCTS_SEQPLAIN, TMP_WEIGHTS_PPOMCTS_SEQPLAIN },
    /* [2026-12] 循环深度: 自己的临时前缀 (权重带 #LOOP:2 标记, 与没有标记的任何一支互不通用) */
    { ChessBoard::AGENT_PPOMCTS_SEQLOOP, TMP_WEIGHTS_PPOMCTS_SEQLOOP },
    /* [2026-12-18] MoE conv 专家 + 思维链: 自己的临时前缀 (与 conv-dense 那一支同名结构, 必须分开) */
    { ChessBoard::AGENT_PPOMCTS_CONV_MOE_COT, TMP_WEIGHTS_PPOMCTS_CONV_MOE_COT },
    /* [2026-11 O17] 共享 trunk: 自己的临时前缀 (权重布局与 tok-moe 不同, 见常量定义) */
    { ChessBoard::AGENT_PPOMCTS_TOKMOE_SHARED, TMP_WEIGHTS_PPOMCTS_TOKMOE_SHARED },
    /* [2026-11] MLP 专家 + 思维链: 自己的临时前缀 */
    { ChessBoard::AGENT_PPOMCTS_MLP_COT, TMP_WEIGHTS_PPOMCTS_MLP_COT },
    /* [2026-11] MLP 专家 + 贪婪杀敌: 自己的临时前缀 (结构与 mlp 相同, 守卫挡不住, 见定义处) */
    { ChessBoard::AGENT_PPOMCTS_MLP_KILL, TMP_WEIGHTS_PPOMCTS_MLP_KILL },
    /* [2026-11] token-MoE + 贪婪杀敌: 自己的临时前缀 (结构同基座, 守卫挡不住) */
    { ChessBoard::AGENT_PPOMCTS_TOKMOE_KILL, TMP_WEIGHTS_PPOMCTS_TOKMOE_KILL },
    { ChessBoard::AGENT_SACAZ, TMP_WEIGHTS_SACAZ },
    { ChessBoard::AGENT_SACAZ_MOE, TMP_WEIGHTS_SACAZ_MOE },
    /* [2026-09 独立类] MoE+MLP 专家那一支的临时前缀: 与另外三支**必须不同** (同一条纪律) */
    { ChessBoard::AGENT_SACAZ_MOE_MLP, TMP_WEIGHTS_SACAZ_MOE_MLP },
    { ChessBoard::AGENT_SACAZ_OLD, TMP_WEIGHTS_SACAZ_OLD },
    { ChessBoard::AGENT_SACAZ_OLD_MOE, TMP_WEIGHTS_SACAZ_OLD_MOE },
    { ChessBoard::AGENT_DQNAB, TMP_WEIGHTS_DQNAB },
    /* 独立前缀 (见上面那条注释: 它与 DQN+AB 的 _trunk 同名) */
    { ChessBoard::AGENT_DQNMCTS_MOE, TMP_WEIGHTS_DQNMCTS_MOE },
};

const char *tmpWeightsOf(ChessBoard::AgentType type)
{
    for (const TmpWeightsEntry &e : kTmpWeightsTable) {
        if (e.type == type) { return e.value; }
    }
    return TMP_WEIGHTS;   /* 原 default 分支 */
}





