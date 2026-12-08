
/*
 * ============================================================================
 *  [2026-11 结构优化] 本文件的实现**已经全部拆分出去** —— 这里是"外壳"
 * ============================================================================
 *  拆分前它是 10639 行的单文件 (全仓唯一超 1 万行的文件)。现在按域分成:
 *    chessboard_agentprofile.cpp   构造规格与口径 (档位 / 贪婪杀敌 / 规格表 / 工厂)
 *    chessboard_agentfactory.cpp   工厂剩余部分与权重路径表
 *    chessboard_agentinstance.cpp  实例懒建与权重存取
 *    chessboard_lifecycle.cpp      单例 / 启动加载 / 构造 / 析构
 *    chessboard_weightio.cpp       改道 / 冻结 / 审计 / 退出保存
 *    chessboard_bgtrain.cpp        后台训练 (控制面 + 21 个训练轮 + 主循环)
 *    chessboard_think.cpp          决策主链 (含 46 个 bgThink_* / bgDecide_* 分支)
 *    chessboard_match.cpp          一场对打 (含 matchAgents 的驱动)
 *    chessboard_bc.cpp             行为克隆
 *    chessboard_gameflow.cpp       棋局状态机
 *    chessboard_diagnostics.cpp    自检面板与价值曲线
 *    chessboard_agentmeta.cpp      agent 元数据与查询
 *    chessboard_render.cpp         渲染与输入
 *  跨 TU 的常量/模板/函数声明集中在 src/chessboard_internal.hpp (非公开 API)。
 *
 *  ⚠ 本文件**保留** include 块与上面的文件级说明, 一个字节都没删: 那些注释讲的是
 *    include 的来历与 AI 预算的实测依据 (AB_DEPTH 四档的实测耗时等), 放到任何一个
 *    域 TU 里都会变成断章, 留在外壳里最不误导。
 *  ⚠ 本 TU 现在是**空的** (只有 include 与注释)。它留在 CMake 的源文件列表里是**故意的**:
 *    删掉它就等于删掉上面这些说明; 而空 TU 的编译代价近乎为零。
 * ============================================================================
 */
#include "agentbudget.h"
#include "chessboard.h"
/* [2026-11 结构优化 · 阶段 1] 拆分内部头: 跨 TU 的常量/模板/帮助函数声明 (非公开 API) */
#include "chessboard_internal.hpp"
#include "bcagent.hpp"      /* 行为克隆的 agent 胶水层 (sampleFrom / update; 2026-10) */
#include "rl/bc_auto.hpp"   /* 连败自动克隆的**纯判据** (2026-10-16; test_bc_auto 钉住) */
#include "rl/cpuinfo.hpp"
#include "rl/diag.h"        /* 价值评估曲线的口径: zFromGameResult / valueDiagOf (2026-10) */
/*
   [2026-10 用户口径 "对弈期间不更新保存模型权重"] 临时权重路径改走内存的通道。
   放在 chessboard.cpp 顶层: 本文件里"武装/解除 + 三条边界"是它唯一的用法。
*/
#include "rl/weightio.hpp"
#include "rl/mixed_opponents.hpp"   /* [2026-10 第四轮] 混合对手池的权重/采样 (与训练侧同源) */
/*
   [2026-10] 实时路由探针的**完整定义** (界面呼吸灯)。
   chessboard.h 只有它的前向声明 (那个头要保持轻), 而 `liveMoeRoute` 要读它的原子
   快照, 所以完整定义在这里要进来 —— 与下面几个 agent 的 .cpp 同一个做法。
*/
#include "rl/sparse_moe.hpp"
/* AGENT_SACAZ_OLD 用的是这个**独立类** (不是 SACAZAgent + 开关, 也不是它的派生类), 见头注释 */
#include "sacazlegacyagent.h"
#include "sacazmoetbagent.h"   /* AGENT_SACAZ_MOE = 稀疏 MoE + TB 专家 (独立类) */
#include "sacazmoemlpagent.h"  /* AGENT_SACAZ_MOE_MLP = 稀疏 MoE + MLP 专家 (独立类) */
#include "ppomctsconvagent.h"  /* AGENT_PPOMCTS_CONV = 独立类: 无 MoE 的深 ConvResNet (2026-10-17) */
#include <QDebug>
#include <QDir>
#include <QFile>        /* 冻结快照的清理 (releaseFrozenOpponent) 与审计比对 */
#include <QFontMetrics>
#include <QStringList>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <fstream>      /* 自检面板要报"权重文件在不在、多大" */
#include <iterator>     /* 审计的逐字节比对用 istreambuf_iterator */
#include <limits>
#include <memory>       /* 后台训练 clone: unique_ptr 保证每条 break 都释放那一份 conv 网络 */
#include <set>          /* backgroundTrainLoop: "没接后台训练"每种 agent 只报一次 */
#include <string>
#include <vector>


/*
 * ChessBoard - 核心游戏面板
 * 负责: 棋盘绘制、走法执行、AI调度、数据库记录、回放
 */

/*
 * AI 搜索预算。这几个数字以前散落在注释里, 而且和真实参数对不上
 * (注释写"深度=8"、UI 标签写"深度=4"、实际是 5; 注释写 800 次模拟、实际 80;
 *  注释写 400 次迭代、实际 6)。集中在这里, 只留一个来源。
 *
 * AB_DEPTH 取 4 的依据 (本机实测, test_ab 的搜索基准):
 *   深度 3 = 63 ms, 深度 4 = 169 ms, 深度 5 = 3605 ms
 * 走法合法性过滤 (sample() 会剔除自杀/不应将/照面) 与"两个节点类型都做静态
 * 搜索"都会增加节点成本, 深度 5 在 GUI 里已经是 3.6 秒一步。需要更强棋力时把
 * 这里调大即可。
 */
/*
 * AGENT_ALPHABETA 的搜索深度 (= 界面上那一档"Alpha-Beta Pruning (深度=4)")。
 * ⚠ 这里是**既有对照组的基准深度, 不要改**: 三档弱等级 (AGENT_AB_L1/L2/L3) 是
 *   另外三个类型、另外三个数字 (见下面 AB_L2_DEPTH / AB_L3_DEPTH), 它们**不**动这一个。
 */
/*
 * ---- Alpha-Beta 三档弱等级的深度 (2026-09) ----
 * 深度 1 / 2 / 3。**只改这三个常量就能调等级**: 决策路径、状态条、自检都从
 * ChessBoard::abDepthOf() 取数, 不会再出现"某一支还印着别的深度"。
 *
 * 【实测 2026-09 · `test_ab benchmark` · 本机 Release/AVX2 · 初始局面】
 *     深度 1 = 0 ms | 深度 2 = 3 ms | 深度 3 = 34 ms | 深度 4 = 90 ms | 深度 5 = 1920 ms
 *   (同一份基线的历史读数在 chinesechess/docs/issues_review.md:179-180 记成 3≈57/4≈148/5≈3.1 s,
 *    与本次实测有出入 —— 那份是旧机器/旧构建, 两者都不是"错", 但**不要**把两份数字
 *    混着引用。要用就把命令与日期一起抄下来, 与 chinesechess/docs/mcts_sims_scaling.md 的惯例一致。)
 * 结论: L1~L3 每步都是 0~34 ms 量级 —— 便宜到可以拿来当"每局都要打的陪练",
 * 而它们与 AGENT_ALPHABETA (深度 4, ~90 ms) 一起构成一条**不随训练漂移**的棋力阶梯。
 */
/*
 * PPO+MCTS 每次决策的模拟次数。**必须远大于中局分支数 (~38.7)**, 理由见下面
 * BG_TRAIN_SIMS 的长注释: 少于分支数时搜索一次深挖都没有, 出招与策略目标都退化成
 * "先验前 N 名的均匀分布"。80 次时实测仍有约 48% 的访问落在"每个孩子一次"的
 * 地板里 (bench_ppo_sims 的根节点诊断), 400 次降到约 10%。
 *
 * ---- 历史账 (为什么曾经是 400, 以及为什么现在不是) ----
 *   * 2026-10 之前/之后一段: 骨干是 TB 专家 (E=4/top-1, actor+critic 104.3 M 参数),
 *     实测 **11.02 ms/模拟 ⇒ 400 模拟 = 4.31 s/步** (bench_ppo_backbone_tb),
 *     E=8/top-2 那一档更贵 (20.1 ms/模拟 = 8.0 s/步)。那时 400 是"4/1 配 400"的
 *     历史配对, 用户口径是"保持 400, 恢复到历史配对"。
 *   * [2026-10 第二轮] 骨干换成**序列 Transformer 专家** (见 PPOMCTS_BACKBONE:
 *     E=4/top-1, actor 1.0 M 参数 = TB 的 1/52) 之后, 同一台机器上实测
 *     (bench_agent_arena, 单进程, pos=2d 的 seq 权重):
 *       400 模拟 = **1.49 s/步** (3.71 ms/模拟) | 800 = 2.98 s | **1600 = 5.96 s**
 *     ⇒ 一次模拟便宜 ~3 倍, 于是"同样 6 秒"现在能搜 **1600** 次而不是 400 次。
 *
 * ---- [2026-10 第二轮] 用户口径: **模拟次数与 MLP 专家对齐** ⇒ 1600 ----
 * 原文: "chess程序使用2d编码，模拟次数与mlp专家对齐"。两支 PPO 用**同一个预算**
 * (PPO_MLP_SIMS) 之后, 界面上的两个 PPO 变体终于**可比**了 —— 在此之前
 * "哪一个更强"在界面口径下无法回答, 因为比的其实是搜索预算 (400 vs 1600);
 * 而 `bench_agent_arena` 的注释里早就把这件事写成纪律:
 * "模拟次数是本工程**唯一测出过棋力**的杠杆 (40/64/120 -> 42.2%/50.0%/62.5%)"。
 *
 * 代价 (诚实记下): 界面上一手从 ~1.5 s 变成 **~6.0 s** (1600 x 3.71 ms)。这是
 * "拿墙钟换棋力"的取舍, 与 2026-09 把这一档从 80 提到 400 是同一类决定 ——
 * 搜索深度不够时, π 目标根本不含搜索结果 (见 BG_TRAIN_SIMS 的长注释)。
 * 想改回去只动这一个数 (成本线性); 想"又快又深"就换 AGENT_PPOMCTS_MLP 那一支
 * (MLP 专家 ~0.22 ms/模拟, 同一预算约 0.35 s/步)。
 */
/*
 * PPO+MCTS (MLP 专家骨干) 每次决策的模拟次数。
 *
 * [2026-10 第二轮] **刻意与 PPO_SIMS 相等** (用户口径: 两支对齐), 所以这里写成
 * `= PPO_SIMS` 而不是两个独立的 1600 —— 写成两个数迟早会漂开, 而"漂开"这件事在
 * 界面上看不出来, 只会让"哪个骨干更强"重新变成"哪个预算更大"。
 *
 * 历史 (为什么它以前是 PPO_SIMS 的 4 倍): MLP 专家比 TB 专家便宜 ~25x
 * (单网络前向实测 0.139 ms vs TB<16,360> 3.59 ms, 见 rl/ppo.h 顶部那张表),
 * 所以那时的口径是"用便宜的算力换更准的访问分布"。现在这一支仍是**最便宜**的
 * (整步 ~0.35 s), 想再换"更快"或"更准"只需改 PPO_SIMS (两支一起动)。
 */
/*
 * PPO+MCTS (token 级 MoE 骨干) 每次决策的模拟次数。
 *
 * ⚠ [2026-10 第五轮 · 性能之三] 这一支的每**模拟**代价实测是 seq 的 **1.15x**
 * (同机 Release、同协议、同一进程: 200 模拟/步 ⇒ 477 ms/步 vs 415 ms/步; 见
 *  chinesechess/docs/token_moe_agent_2026_10.md §5.3)。这个数是这样来的:
 *   ① 一次模拟要跑**两遍网络** (actor 的 trunk + critic 的整网) ⇒ "每网络前向"的增量
 *      在模拟层被放大一倍;
 *   ② 每网络前向现在是 **0.95x**(!!) —— 把 FFN 从"逐 token axpy"换成"按专家 gather +
 *      批量 GEMM"之后, token MoE 的 FFN 反而比同 FLOPs 的共享 FFN 略便宜 (权重只读
 *      一遍 + 批量乘加吃满 AVX2)。改动前那一档是 1.50x / 每模拟 1.9x。
 *  于是按**墙钟对齐**的模拟数从 800 提到 1400: 1400/1600 = 0.875 ≈ 1/1.15。
 *  ⚠ 想按模拟数比较棋力时, 请用 bench_agent_arena 显式 `--sims=`, 不要把界面预算
 *    当成"同预算"证据 (界面上这几个骨干的模拟数本来就不同档, 见上面 MLP 那一条)。
 */
/* [2026-11 O17] actor/critic 共享 trunk 的 token-MoE: 每模拟只跑一次骨干 ⇒ 预算更多
   (口径与理由写在 agentbudget.h 的那个常量处; 要等预算对照就显式传 1400) */

/*
   ================================================================
    [2026-11-23 ★实测档] 思维链档位的**两套口径** (Legacy / Measured)
   ================================================================
    2026-11-23 的配对读数把"档位里哪一件有用、哪一件有害"分开了
    (同一 SFT 权重、同一 50 开局集、MCTS-800 锚点、预算对齐; 记账见
     chinesechess/docs/agent_optimization_plan_2026_11.md §12):

        档位全关 @1600           27/8/65    59.5%
        只复核 (C2) @1280        34/4/62    65.0%   ← 胜局最多、输局最少
        只候选带 (C3) @1422      27/22/51   52.5%   ← 14 个和棋换成 14 个输局
        全开 (C2+C3) @1160       28/22/50   53.0%

    ⇒ 产品口径: **C2 开、C3 关**。
      * C2 单独开是唯一"胜局明显变多"的臂 (锚点 65.0%, 同场配对 52.5%、
        输局 8→4), 机制上它是"多花 2·S/8 次模拟再确认一遍";
      * C3 的负收益有明确机制: 候选带 k=4 把**防守/解围着法**挤出候选 ——
        它不是丢子 (材料差还是正的 +0.3), 而是**被将死**。

    **预算必须跟着变** (这一点最容易漏): 档位一开, 一次决策的总模拟数是
         S(主搜索) + 复核 2·clamp(S/8, 8, 256)          [C2 开, C3 关]
    要让总模拟仍是 1600:  S + 2·(S/8) = 1.25·S = 1600  ⇒  **S = 1280**
    (旧档同时带候选带, 是 S + S/8 + S/4 = 1.375·S ⇒ S = 1160; 两者都 ≈1600。)

    ⚠ `Legacy` 保留的唯一目的是复跑历史读数 (1160 + 候选带 k=4);
      `setCotEnabled(false)` 仍然把整档关掉 ⇒ 与"档位出现之前"逐位相同。
   ================================================================
*/
