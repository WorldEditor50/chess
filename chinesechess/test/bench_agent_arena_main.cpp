/*
 * bench_agent_arena_main.cpp - 受控对局竞技场 (SAC+AZ / PPO+MCTS / MCTS / AB)
 * ============================================================================
 *
 * 为什么要新写一个 (而不是改 bench_sacaz_vs_ab / bench_ppo_vs_ab):
 *   那两个各自只测"一个 agent 对 AB", 而"哪个算法更强"是个**三方**问题:
 *   两个学习 agent 之间、以及各自对同一个无学习基线 (MCTS) 的比分, 只有放在
 *   **同一套协议、同一个随机种子、同一份权重**下才可比。这个程序把三方装进一个
 *   二进制: `--a=` / `--b=` 各选一个 agent, 其余 (随机开局、交换先后手、手数上限、
 *   逐手合法性校验、模拟次数) 全部共用。
 *
 * 两个模式:
 *   --mode=train   自对弈训练 A 与 B (相同局数/模拟次数/温度/种子/线程数=1),
 *                  各自存盘。**每个 agent 只用自己那一个 Chess 对象**, 互不干扰。
 *   --mode=match   载入 (或不载入) 权重, 打 N 局受控对局。
 *
 * 公平性 (缺一条这个对照就没有意义):
 *   1. **交换先后手**: 局数强制偶数, 第 i 局 A 执红当且仅当 i 为偶数;
 *   2. **同一组随机开局**: 每局先用同一颗种子随机走 opening 步合法棋 (双方都不参与);
 *   3. **同一模拟预算**: `--sims` 同时给 A 和 B (MCTS/AB 各有自己的口径, 报告里打印);
 *   4. **逐手合法性校验**: 任何一方返回非法/无效走法都记成 BROKEN 并让退出码非 0;
 *   5. **非 0 退出码只看机制**, 比分不影响退出码 (随机权重输棋不是缺陷)。
 *
 * 输出:
 *   * 人类可读的逐局表 + 汇总 (比分 / 得分率 / Wilson 95% 区间 / Elo 差 / ms 每步);
 *   * --csv=<path> 写机读结果, 供后续汇总脚本用 (一行一场)。
 *
 * 统计口径 (为什么必须给区间):
 *   11 局的比分差在 ±8.8% 噪声带以内是分辨不出来的 (见 chinesechess/docs/mcts_sims_scaling.md §3)。
 *   所以这里一律同时报 **得分率 + Wilson 95% 置信区间**, 并把"区间跨过 50%"显式标成
 *   `inconclusive` —— 避免把一个噪声读数读成"算法更高效"。
 *
 * 用法:
 *   bench_agent_arena.exe --mode=train --a=sac --b=ppo --games=200 --sims=64
 *                         --plies=120 --opening=4 --seed=20240901 --save-prefix=weights/arena
 *   bench_agent_arena.exe --mode=match --a=sac --b=mcts --games=60 --sims=200
 *                         --load-a=<prefix> --load-b=<prefix> --csv=out.csv
 *
 *   ---- [2026-10] "只换骨干"的等模拟对照 (这才是能回答"哪个骨干更强"的口径) ----
 *   bench_agent_arena.exe --mode=match --a=ppo --b=ppo ^
 *                         --backbone-ppo-a=tb --backbone-ppo-b=mlp --games=100 --sims=400
 *   要点: ① A/B 的骨干**各自**由 --backbone-ppo-a / -b 指定 (同一场里一边一个);
 *         ② `--sims` 本来就是 A/B 共用, 所以这一场是**等搜索预算**的;
 *         ③ 界面口径下两支 PPO 的模拟预算不同 (400 vs 1600), 那样比的是搜索预算
 *            而不是骨干 —— 而模拟次数是本工程唯一测出过棋力的杠杆。
 *
 *   ---- [2026-10] "只换序列编码"的等模拟对照 (seq 专家) ----
 *   bench_agent_arena.exe --mode=match --a=ppo --b=ppo ^
 *                         --backbone-ppo-a=seq --backbone-ppo-b=seq ^
 *                         --pos-ppo-a=2d --pos-ppo-b=1d ^
 *                         --load-a=weights/enc_2d --load-b=weights/enc_1d ^
 *                         --games=40 --sims=64
 *   要点: `--pos-ppo-a/-b` 是**每侧**的位置编码 (1d 可学 90 个位置向量 / 2d 可学
 *         10 行+9 列 / rope 无参数相对位置); 三者的参数量与权重格式都不同
 *         (91,731 / 87,187 / 85,971), 所以两边必须各自载入对应模式的权重 ——
 *         模式与权重文件不匹配时 `SeqPosEnc::read` 会**响亮失败**, 不会静默串权重。
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "chess.h"
#include "abagent.h"
#include "mcts.h"
#include "opening_book.h"   /* [2026-10] 固定开局集 (与 bench_anchor 同一份实现) */
#include "sacaz_variants.h"
#include "ppomcts_agent.h"
#include "rl/ppo.h"
#include "rl/util.hpp"
#include <cstdarg>

/*
   刻意**不**写 `using namespace RL;` —— `RL::Step`(一条经验) 与 `::Step`(象棋的一步)
   同名, 把 RL 整个拉进全局作用域会让每个 `Step` 变成歧义符号 (同 bench_sacaz_vs_ab)。
*/

namespace {

/*
   ---- 临时诊断 (2026-09): 把训练进度落到文件 ----
   为什么需要它: PPO 的 trainSelfPlay 在本程序里**只要它先训练**就稳定崩在
   0xC0000005 (访问违例), 而 Release 构建没有 PDB, 拿不到符号化栈。把"崩前最后到达的
   一手/一个阶段"写进文件是零成本的定位手段 (崩溃后读最后一行即可)。
   默认**关闭**: 只有设了环境变量 ARENA_TRACE 才写。
*/
static FILE *g_traceFile = nullptr;

static void traceOpen()
{
    const char *p = std::getenv("ARENA_TRACE");
    if (p == nullptr || *p == '\0') { return; }
    g_traceFile = std::fopen(p, "w");
}

static void tracef(const char *fmt, ...)
{
    if (g_traceFile == nullptr) { return; }
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(g_traceFile, fmt, ap);
    va_end(ap);
    std::fflush(g_traceFile);
}

/* 无条件的阶段标记 (不需要环境变量): 崩溃前最后一条就是死点 —— stderr 不缓冲, 必到 */
static void mark(const char *what)
{
    std::fprintf(stderr, "[arena] %s\n", what);
    std::fflush(stderr);
}

/* ============================================================
 *  配置
 * ============================================================ */
/*
   [2026-11 R4] SPRT 的两类错误上限 (固定为 0.05, 与 BayesElo/ cutechess 的默认同一口径)。
   写成常量而不是开关: 它的取值会改变"停在哪一局", 一旦可配, 不同报告之间就没法对账了 ——
   真要改, 改这里并回填台账。
*/
constexpr double kSprtAlpha = 0.05;   /* 假阳 (H0 为真却接受 H1) */
constexpr double kSprtBeta  = 0.05;   /* 假阴 (H1 为真却接受 H0) */

enum class Kind { SAC, PPO, MCTS, AB, NONE };

struct Cfg {
    std::string mode = "match";         /* train | match */
    std::string aName = "sac";          /* sac | ppo | mcts | ab */
    std::string bName = "mcts";
    int games = 20;                     /* match: 对局数; train: 每个 agent 的自对弈局数 */
    int sims = 64;                      /* A/B 每步模拟次数 (MCTS 用同一数字) */
    /*
       [2026-10 第五轮 · 下一步实验] **双方共用的出招温度** (默认 0 = argmax)。
       存在的理由: 200 局配对里 69~77% 是和棋 (三次重复/60 手), 分辨力全被吃掉了;
       temp>0 时双方从访问分布抽样, 对局散开、分胜负比例上升。两边同参数 ⇒ A/B 公平。
       写进协议行与 CSV, 否则"这批读数带不带温度"只能靠回看命令行。
    */
    float temp = 0.0f;
    int maxPlies = 120;                 /* 每局手数上限 (到上限判和) */
    int openingPlies = 4;               /* 随机开局步数 */
    int abDepth = 2;                    /* --b=ab 时的搜索深度 */
    /*
       [2026-12 借自 AlphaXiang] **闸门必须同时要求"分胜负的局数"够多**。
       出处: `AlphaXiang/xiangqi_arena.py:794-795` 的晋级判据是
       `winrate >= 0.55` **且** `non_draw >= 10` (`min_non_draw_games`)。
       为什么本仓库更需要它: 我们的对局和棋率高达 87% ⇒ 得分率本身几乎**没有分辨力**
       —— "6 胜 4 负 90 和" 的得分率是 55%, 但分胜负只有 10 局; 这说明不了任何事,
       而旧口径会把它与"30 胜 20 负 50 和"打印成同一个形状的读数。
       AlphaXiang 那边还有一条同源读数: 12 局的标准误 ≈ **14pp**
       (`V14S_PHASE1_SEARCH_TUNING.md:253-257`), 10 局筛出 80% 而 50 局只有 62.0%。
       0 = 关 (回到改动前的口径: 只在 `--min-decisive=0` 下才不打印那一段)。
    */
    int minDecisive = 10;
    std::string backboneSac = "mlp";    /* mlp | moe-mlp | tb | dense-tb */
    /*
       [2026-10] PPO 的骨干 (tb | mlp | layer), **A 与 B 各一份**。
       为什么必须分开两份: `buildAgent` 对 A/B 是同一段代码, 用一份配置就只能让两边
       用同一种骨干 —— 而"TB 专家 vs MLP 专家谁更强"这个问题恰恰需要**一边一个**:
         bench_agent_arena --mode=match --a=ppo --b=ppo ^
                           --backbone-ppo-a=tb --backbone-ppo-b=mlp --games=100 --sims=400
       默认两边都是 mlp = 与改动前逐位相同 (这一支此前写死 MlpExperts)。
       加它的目的就是让"只换骨干"的对照能在**同一模拟预算**下跑 —— 界面上的两支 PPO
       用的是不同的模拟预算 (400 vs 1600, chessboard.cpp 的 PPO_SIMS / PPO_MLP_SIMS),
       那是"用便宜的算力换更多模拟"的设计选择, 但它让"骨干谁强"在界面口径下无法回答,
       而模拟次数是本工程唯一测出过棋力的杠杆 (40/64/120 -> 42.2%/50.0%/62.5%)。
    */
    /*
       ================================================================
        [2026-11 O17/C4/C5] **共享口径的两个构造开关** (每侧独立; 只对
        backbone-ppo-*=tok-moe-shared 生效)
       ================================================================
        为什么必须有: 本工具直接用 `RL::PPO` 建 agent, 而界面那一层是在
        `ChessBoard::makePpomctsTokMoeSharedAgent` 里打开 `fuseLeafEval` /
        `hierPolicy` / `thinkingHead` 的。没有这三个开关的话:
          * "共享口径省一半骨干前向"在**对局**上永远测不到 (两侧都跑两次前向);
          * "C4/C5 开 vs 关" 也永远测不到 (两侧同构)。
        实测教训: 2026-11-21 第一轮共享 vs 分离的对局里每步耗时是 **1.00x**,
        正是因为 fuseLeafEval 没开 —— 那不是"没差别", 是"没测到"。
       ⚠ `hierPolicy` 会改变**参数与权重布局** (多一个 from 头) ⇒ 开了它的那一侧
         必须**单独重训**, 不能复用另一侧的权重。`fuseLeafEval` 不改布局 ⇒ 可以用
         同一份权重直接 A/B。
       ================================================================
    */
    /*
       [2026-11] **第一档思维链档位** (C1 PV / C2 复核 / C3 候选带宽 / C6 说明)。
       它只影响**决策路径** (verifyPass/candidateBand), 不改权重布局 ⇒ 两侧可以
       档位拆成**三个可分别打开的件** (消融用): 1 = 全开 (复核 + 候选带),
       2 = 只复核 (C2), 3 = 只候选带 (C3)。只有 C3 会**收窄根上的搜索面** ——
       锚点对照里"开档位赢得更少"若成立, 嫌疑就在它身上, 所以必须能单独测。
       ⚠ 三个数值必须与 chessboard.cpp 的 COT_VERIFY / COT_CANDIDATE_BAND /
         COT_BAND_WARMUP 保持一致 —— 改一处要改两处 (这里刻意不做成运行时读。)
    */
    /*
       [2026-12-26] `cotA/cotB` 的默认从 `0` 改成 **-1 = "命令行没给"**:
       没给时按骨干取默认 (tok-moe / tok-moe-shared ⇒ 2 只复核, 其余 ⇒ 0), 见 parseArgs 末尾
       那段。显式给 `=0` 仍然是"关" (A/B 要关两侧时照旧 --cot-ppo-a=0 --cot-ppo-b=0)。
    */
    int cotA = -1, cotB = -1;          /* -1=按骨干默认 0=关 1=全开 2=只复核 3=只候选带 */
    /*
       [2026-12-24 P2] **"搜索看不到吃子序列" 的两个护栏** (逐侧独立, 默认全关):
         leafMate1      : 叶子处判定"这一步有杀"(一步杀扩展)
         rootMate1Guard : 根上定招后, 若"走完对手有一步杀"就按访问数换一手
       依据: docs/ppo_vs_distill_split_2026_12.md §13 (负局 76% 净亏 ≥1 子; 材料差随
       sims 单调改善) + AlphaXiang 的 mate-1 叶子扩展/根护栏 (零训练 16.7%→47.5%)。
    */
    int leafMate1A = 0, leafMate1B = 0;
    int rootGuardA = 0, rootGuardB = 0;
    /*
       [2026-12-24 S3] 根层 alpha-beta 复核: `--root-ab-verify-ppo-a=K` 取访问数前 K 个
       候选各跑一次 AB (深度 `--root-ab-depth-ppo-a`, 默认 2), 只有超过定招
       `--root-ab-margin-ppo-a` 才改选。**必须按等时口径评** (`--budget-a/--budget-b`):
       它每次决策多花 K 次 AB 搜索 (ab-3 ≈ 11 ms、ab-2 ≈ 4 ms)。
    */
    int rootAbVerifyA = 0, rootAbVerifyB = 0;
    int rootAbDepthA = 2, rootAbDepthB = 2;
    double rootAbMarginA = 0.0, rootAbMarginB = 0.0;
    /* [2026-12-24 S4 再扫] 候选带宽的 k 覆盖 (0 = 用生产档常量 kCotBand=4) */
    int cotBandA = 0, cotBandB = 0;
    /*
       [2026-12-26] **"更深的复核" (C2 加深)**: `--cot-verify-cands-ppo-a=K` (0 = 库默认 2)
       与 `--cot-verify-sims-ppo-a=S` (-1 = 库默认 = 自动 simulations/8 夹 ≤256)。
       ⚠ 预算账: **主搜索 + 候选数×每候选模拟 = 总模拟** ⇒ 加深只能从主搜索里挪;
         要比"值不值"就必须把两侧的**总模拟**对齐 (日志里印这笔账)。
       ⚠ 只在复核对那一档开着时才有意义 (`--cot-ppo-a=1|2`), 给了却没开复核 ⇒ 报错退出
         (拒绝 > 静默退化, 见 opt_ledger §0.1 方法学第 7 条)。
    */
    int cotVerifyCandsA = 0, cotVerifyCandsB = 0;
    int cotVerifySimsA = -1, cotVerifySimsB = -1;
    /*
       [2026-12-25 P13-gap] PPO 的三个旋钮 (流水线的 `-Objective ppo` 阶段走的就是本台架的
       `--mode=train`, 原来它们只存在于 train_ppo ⇒ 流水线拿不到有效那一配)。
       默认值 = "没设" (源串空 / β<0 / 丢弃 0) ⇒ 保持库默认 ⇒ 老行为逐位不变。
    */
    std::string advSourceA, advSourceB;
    float advBetaA = -1.0f, advBetaB = -1.0f;     /* <0 = 没设 */
    /*
       ⚠ "没设"的哨兵必须与有效值分得开: 有效那一配用的正是 `--adv-drop-below=0`
       (A<0 就不学) ⇒ 一开始拿 0 当"没设", 于是 `--adv-drop-below-ppo-a=0` 被静默忽略
       (冒烟日志里印出 `A 丢弃门槛 关`, 一眼看出来的)。现在哨兵 = -1e30
       (= 库默认值本身, 显式设它等于关掉, 无害)。
    */
    float advDropA = -1.0e30f, advDropB = -1.0e30f;
    /*
       [2026-12-24 M4] **长将/长捉判负** (默认关 = 改动前的口径)。
       `--long-check=1` 打开 —— 那是**改规则**, 会让重复局面从"判和"变成"施害方判负",
       跑出来的得分率与所有历史读数不可比。它在这里的意义是**量影响面**:
       同样的权重、同样的开局, 打开前后的胜负分布差多少 (= 这条规则到底多久会触发)。
    */
    int longCheck = 0;
    int simsA = 0, simsB = 0;          /* 逐侧模拟预算 (0 = 用 --sims) */
    /* [2026-12 棋力评估] 逐侧**时间**预算 (ms/步; 0 = 用 sims)。给了就从标定的
       ms/模拟 反推"这一步能做多少次模拟" —— 见 calibrateMsPerSim 的说明。 */
    double budgetA = 0.0, budgetB = 0.0;
    /* [2026-11 V2] 叶子价值缩放 (逐侧; -1 = 不动, 见 ppomcts_agent.h 的 leafValueScale) */
    float vscaleA = -1.0f, vscaleB = -1.0f;
    /* [2026-12 棋力评估] 手工评估混进叶子值 (逐侧; -1 = 不动, 0 = 显式关)
       见 ppomcts_agent.h 的 leafHandBlend; 读数见 docs/agent_strength_eval_2026_12.md */
    float handBlendA = -1.0f, handBlendB = -1.0f;
    float handKA = -1.0f, handKB = -1.0f;   /* 分子力折到 [−1,1] 的尺度 (>0 才生效) */
    /* [2026-12] 叶子手工评估是否用 evaluatePositional()（含将安全/空间/机动性/士象）:
       -1 = 不传 = 默认关; 0/1 = 显式. 见 ppomcts_agent.h 的 leafHandPositional 与
       docs/agent_strength_eval_2026_12.md §12 */
    int handPosA = -1, handPosB = -1;
    /*
       [2026-12] **逐侧 PUCT 常数**（`--cpuct-ppo-a/b`，默认 −1 = 不动 = `c_puct=1.414`）。
       为什么要它: b=1.0 之后叶子值是**手工评估**（tanh(v/K)，量级与网络 V 不同），
       而 PUCT 的探索项是 `c·P·√N/(1+n)` —— 探索强度是相对 Q 的量级定的，
       所以换了叶子估值来源就该重扫这个常数。见 agent_strength_eval §6 候选。
    */
    float cpuctPpoA = -1.0f, cpuctPpoB = -1.0f;
    /*
       [2026-12-20 R14] **逐侧空间注意力**（`--spatial-attn-ppo-a/b=0|1`，默认 −1 = 不动
       = 沿用进程级 `CHESS_CONV_SPATIAL_ATTN`）。
       为什么需要: 开/关的参数量指纹不同（每专家 +19）⇒ 原来同一进程里"开注意力"与
       "不带"的两个 agent **没法共存**（一侧开会把另一侧检查点拒载），于是
       "conv+注意力 vs conv" 的配对头对头做不了。现在它走 `PPOMCTSAgent` 的构造参数
       ⇒ 一开一关可以同时在同一个进程里跑。
       ⚠ 只对 conv 系骨干（`conv` / `conv-dense` / `conv-seq`）有意义。
    */
    int spatialAttnA = -1, spatialAttnB = -1;
    /*
       [2026-12-20 Q1] **逐侧叶子静态搜索深度**（`--quiesce-ppo-a/b=N`，默认 −1 = 不动 = 0 = 关）。
       0 = 叶子只吃静态分（现行为）；1 = 只看一层吃子/回吃；2 = 两层。
       为什么需要: 叶子静态评估在"我刚吃子、对方马上吃回来"的局面里照实给分，而 AZ 没有剪枝
       去结构性消掉这种假象 ⇒ 对深度 3/4 的 AB 打不动（见 tjong 文档 §12.4 的 AB 阶梯）。
    */
    int quiesceA = -1, quiesceB = -1;
    /*
       [2026-12-21 Q1-b] 两个修正项（见 ppomcts_agent.h 的 leafQuiesceDecoupled / leafQuiesceCap）：
         --quiesce-decouple-ppo-a/b=0|1  吃子搜索内部改用材质+PST（默认 0 = 与 Q1 原样相同）
         --quiesce-cap-ppo-a/b=F         把吃子增量夹在 [0, F]（原始单位，0.5 ≈ 一个車；0 = 不夹）
    */
    int quiesceDecoupleA = -1, quiesceDecoupleB = -1;
    float quiesceCapA = -1.0f, quiesceCapB = -1.0f;
    /*
       [2026-12 P2 收尾] 逐侧**时间闸**（`--timebox-a/--timebox-b=MS`，0 = 关）。
       与 `--budget-*` 的区别:
         * `--budget`：先标定 ms/模拟 → 反推一个**固定的 sims**（可复现，但每步成本
           随局面浮动 3–4× ⇒ 实际时长只能到 ±40%）；
         * `--timebox`：直接把墙钟预算交给搜索（每步时长 ±5%，但**模拟数随机器浮动**
           ⇒ 不可逐位复现）。
       两者都设时以 timebox 为准（它才是真的等时）。
    */
    float timeBoxA = 0.0f, timeBoxB = 0.0f;
    /*
       [2026-12 P4-T2] 逐侧**根选点口径**（`--root-pick-ppo-a/b=visits|q|qmin`，默认空 = 不动）。
       `q` = 按 Q argmax 出招；`qmin` = 只在访问数 ≥ `--root-pick-min-ppo-*=N` 的孩子里按 Q。
       T2 的"根选点用遗憾匹配"在确定性选点下等价于 `q`（见 ppomcts_agent.h 的 RootPick）。
    */
    std::string rootPickA, rootPickB;
    int rootPickMinA = 3, rootPickMinB = 3;
    /* 时间闸模式下的 sims 上限（到时间就停；上限只是"别忘了别跑太久"的兜底） */
    int timeBoxSimsCap = 20000;
    bool fuseA = false, fuseB = false;         /* 叶子估值与前向融合 (不改权重) */
    bool hierA = false, hierB = false;         /* 分层动作分解 (改权重, 需重训) */
    bool thinkA = false, thinkB = false;       /* 思考头 (改权重, 需重训) */

    std::string backbonePpoA = "mlp";
    std::string backbonePpoB = "mlp";
    /*
       [2026-12] **策略目标**: "distill" (默认 = 监督蒸馏, 逐位不变) | "ppo" (真 PPO)。
       逐侧独立 (与 `--backbone-ppo-a/b` 同一条纪律): 这样才能在同一批开局上
       让"真 PPO"与"监督蒸馏"直接对弈, 或只改这一个旋钮做对照。
       `gaeLambda` 只在 "ppo" 下被读 (GAE 的 λ)。
    */
    std::string objectivePpoA = "distill";
    std::string objectivePpoB = "distill";
    float gaeLambdaA = 0.95f;
    float gaeLambdaB = 0.95f;
    /*
       [2026-10] **每侧**的序列专家旋钮 (只对 `--backbone-ppo-*=seq` 有效)。
       为什么必须每侧一份: "哪种序列编码(位置编码)棋力更好"这个问题只有让 A/B
       **一边一种编码、其余全同**才能回答 —— 与 `--backbone-ppo-a/-b` 同一个理由。
         * `posPpoA/B`   : "1d"(可学 90 个位置向量) / "2d"(可学 10 行+9 列) / "rope"(无参数旋转);
         * `dropoutPpoA/B`: <0 = 不调用该旋钮 (默认), >=0 = 显式设置 (0 = 关闭);
         * `expertPpoA/B`: token 宽度 (0 = 默认 64), 走 PPOMCTSAgent 的 expertHidden。
       **空串 / 负数 / 0 一律表示"不调用"** ⇒ 不传这几个参数时行为与改动前逐位相同。
       非 seq 骨干上显式设置会**响亮失败**(转发接口返回 false), 不静默忽略。
    */
    std::string posPpoA, posPpoB;
    float dropoutPpoA = -1.0f, dropoutPpoB = -1.0f;
    int expertPpoA = 0, expertPpoB = 0;
    /*
       [2026-10 第五轮] 每侧的 `--seq-adapt-ppo-a/b` (默认 1): 只对
       `--backbone-ppo-*=seq-mlp` 有意义的"全局摘要适配层"开关 ——
       这是"seq trunk + MoE"与"seq trunk + 适配 + MoE"的单变量对照。
    */
    bool seqAdaptPpoA = true, seqAdaptPpoB = true;
    /*
       [2026-10 第五轮] 每侧的 **token 级 MoE** 旋钮 (只对 `--backbone-ppo-*=tok-moe`
       有意义): `--token-e-ppo-a/b`、`--token-k-ppo-a/b`、`--token-blocks-ppo-a/b=last|all`。
       每侧一份的理由与上面完全相同: "token 级路由到底值不值"要拿 `tok-moe` 与 `seq`
       (同一 trunk、只差 FFN 路由) 在**同预算**下对弈才答得出来。
       默认 E=4 / K=1 / 只换最后一层 = 与界面 AGENT_PPOMCTS_TOKMOE 同一形态;
       非 tok-moe 骨干上显式设置会**响亮失败** (不静默忽略)。
    */
    int tokenEPpoA = 4, tokenEPpoB = 4;
    int tokenKPpoA = 1, tokenKPpoB = 1;
    bool tokenLastPpoA = true, tokenLastPpoB = true;
    bool tokenGivenA = false, tokenGivenB = false;
    /*
       [2026-12] 每侧的**循环深度** (只对 `--backbone-ppo-*=seq-loop` 有效; 见
       rl/ppo.h 的 SeqLoop 与 chinesechess/docs/loop_transformer_agent_2026_12.md)。
         * 默认 2 = A2 臂 (1 个块应用 2 次, 与 2 块堆叠同算力、半参数);
         * 非 seq-loop 骨干上显式给 `--loop-k-ppo-a/b` 会**响亮失败**;
         * seq-loop 骨干上给 <1 也会**响亮失败** (不静默退化成 1 次应用)。
    */
    int loopKPpoA = 2, loopKPpoB = 2;
    bool loopGivenA = false, loopGivenB = false;
    /*
       [2026-10 超参搜索] **每侧**的头部瓶颈宽度 (= `PPOMCTSAgent` 构造的第 1 个参数,
       也就是成员 `hiddenDim`: 专家之后、输出头之前那一层的宽度)。
       为什么需要它: `--expert-ppo-a/b` 管的是**专家内部**的 token 宽度, 而"骨干之后的
       瓶颈"是另一个旋钮 —— 两者要一起扫才能回答"哪一档最好", 而 `buildAgent` 对 A/B
       是同一段代码, 只有一个全局值时两边就只能同宽 (与 `--backbone-ppo-a/-b` 同一个
       理由: 对照必须**一边一档、其余全同**)。
       0 = 不设置 = 默认 64 ⇒ 不传参数时行为与改动前**逐位相同**。
       ⚠ 必须与训练该权重文件时的宽度一致 (权重形状是 `Tanh(STATE_DIM->h)` 与
         `Softmax(h->ACTION_DIM)`), 不匹配会被 `Net::load` 的参数量守卫拒绝。
    */
    int hiddenPpoA = 0, hiddenPpoB = 0;
    /*
       [2026-10] 两个"让读数可比"的开关 (默认**关** ⇒ 不传参数时行为与改动前逐位相同)。
       为什么需要它们: 本工具的每一局开局是"用共享的 `RL::Random` 随机走 opening 手"
       (randomOpening), 而 `RL::Random` 同时被 agent 自己的搜索消耗 ⇒ **各臂看到的开局
       并不相同** (第一局相同, 之后随各自的走子分叉)。而"固定开局集"是 bench_anchor
       的配对口径, 面对"分辨三个序列编码"这种小差异时, 它是最大的一笔方差削减。
         * `pairedOpenings=1`: 用 `test/opening_book.h` 预生成 games 个开局 (局部
           `std::mt19937_64`, 只由 seed/index 决定), 每局用其中一个, 并打印开局集
           **FNV 指纹** —— 指纹变了 = 开局集变了, 两次读数不可比。
         * `seedPlainRng`: `MCTS` 基线的 rollout 走 `std::rand()`, 而它的播种是
           `std::srand(time(nullptr))` (**一次/进程**, 见 mcts.cpp 的构造函数) ⇒ 基线
           本身跨运行不可复现（实测：同一条命令两次 **18.8% vs 31.2%**）。
           **[2026-12 P6] 现在默认就播种**（用 `--seed`，于是同一命令逐位可复现）；
           要退回旧行为用 `--unseed-mcts-rng`，那样报告里会打印一行显式警告。
           `--seed-mcts-rng` 仍被接受（向后兼容，等价于默认）。
    */
    /*
       [2026-11 R4] SPRT 的开关与目标。
       `sprtP1` = H1 下的得分率 (默认 0.55 ≈ +35 Elo); `sprt` 默认关 ——
       固定局数的历史读数全部按"跑完 games 局"得到的, 打开 SPRT 会改变"跑到哪停",
       于是 **局数不再可比**。所以它必须是显式 opt-in, 且报告里写清停在第几局。
    */
    bool  sprt = false;
    float sprtP1 = 0.55f;
    bool pairedOpenings = false;
    bool seedPlainRng = true;   /* [2026-12 P6] 默认播种（可复现）; --unseed-mcts-rng 退回 */
    std::vector<Opening> book;
    unsigned long long bookFnv = 0;
    int sacHidden = 64;
    float sacCpuct = 1.5f;
    float sacValueScale = 1.0f;   /* 只影响搜索期叶子估值 (默认 1 = 原行为) */
    /*
       ---- SAC 消融旋钮 (2026-09) ----
       用来回答"某一项改动到底帮忙还是帮倒忙"。每一项都对应上一轮改动里的一个决定,
       默认值 = 当前实现的取值 (所以不传参时行为与之前逐位一致)。
    */
    float sacClampTarget = 2.0f;   /* <=0: 关掉 TD 目标值域约束 */
    float sacHuber = 1.0f;         /* <=0: 关掉 Huber, 退回纯 MSE */
    float sacEntropyRatio = 0.5f;  /* 目标熵 = ratio x log(合法数); 改前是 0.98 */
    float sacAlphaLr = 5e-3f;      /* alpha 的学习率; 改前是 1e-3 */
    int sacResetInterval = 64;     /* 目标网同步; <=0: 不动 */
    float sacRewardScale = 1.0f;   /* 即时奖励整体缩放 (测"奖励塑形"的影响) */
    bool forceSparseLeaf = false;  /* 强制走稀疏头 (诊断用) */
    bool sacLegacyHash = false;    /* 表示消融: 动作退回 128 槽哈希 (状态仍 19 平面) */
    std::string loadA, loadB;           /* 权重前缀 */
    std::string savePrefix;             /* train 模式的存盘前缀 (-> <prefix>_sac_* / _ppo_*) */
    std::string csvPath;
    /*
       [2026-10 第七轮] **逐局 CSV**（`--games-csv=<path>`）：每局一行。
       为什么需要它：汇总 CSV 只有一行（胜负/得分率/Wilson），而**配对检验**
       （同一开局下 A 先执红再执黑的两局天然相关）必须看到**逐局**结果才能做 ——
       池化 Wilson 把配对的方差信息丢掉了，同样局数下分辨力差一大截。
       列：game,opening,a_color,a_score,plies,end_reason,broken
         * `opening` = 第 i/2 个开局（同一开局的相邻两局构成一对）；
         * `a_score` = A 视角 +1/0/-1（胜/和/负）；
         * `broken`  = 1 表示该局出现非法走法（配对检验必须整场作废）。
       默认空 = 不写（与改动前逐位相同）。
    */
    std::string gamesCsvPath;
    unsigned seed = 20240901;
    int probeSamples = 40;
    bool verbose = false;
    bool quiet = false;
};

Cfg g_cfg;

static double nowMs()
{
    using clock = std::chrono::steady_clock;
    return (double)std::chrono::duration_cast<std::chrono::nanoseconds>(
               clock::now().time_since_epoch()).count() / 1e6;
}

/* ============================================================
 *  名字 <-> 枚举
 * ============================================================ */
static bool parseKind(const std::string &s, Kind &out)
{
    if (s == "sac")  { out = Kind::SAC;  return true; }
    if (s == "ppo")  { out = Kind::PPO;  return true; }
    if (s == "mcts") { out = Kind::MCTS; return true; }
    if (s == "ab")   { out = Kind::AB;   return true; }
    return false;
}

static const char *kindName(Kind k)
{
    switch (k) {
    case Kind::SAC:  return "SAC+AZ";
    case Kind::PPO:  return "PPO+MCTS";
    case Kind::MCTS: return "MCTS";
    case Kind::AB:   return "AB";
    default:         return "NONE";
    }
}

static bool parseSacBackbone(const std::string &s, sacazx::Variant &out)
{
    if (s == "mlp")      { out = sacazx::Variant::Mlp;        return true; }
    if (s == "moe-mlp")  { out = sacazx::Variant::MoeMlp;     return true; }
    if (s == "tb")       { out = sacazx::Variant::MoeTb;      return true; }
    if (s == "dense-tb") { out = sacazx::Variant::DenseMoeTb; return true; }
    return false;
}

/* ============================================================
 *  统计: Wilson 95% 区间 + Elo 差
 * ============================================================ */
struct ScoreStat {
    int wins = 0, losses = 0, draws = 0, broken = 0;
    /*
       [2026-11 R2] 把"无信息对局"从统计里摘出来的分桶。

       为什么要分: 本工程的训练局 87% 和棋, 而纯 MCTS 回放 85% 以和棋收尾返回 0.0
       (`chinesechess/docs/mcts_sims_scaling.md` §4) —— 那些对局对"谁更强"这个问题的**互信息≈0**,
       却都按 0.5 计进了得分率, 把 50% 附近的动态范围压扁。所以:
         * `truncated`  = 走到 `--plies` 上限 (台架截断, **不是**棋力结论);
         * `drawRule`   = 规则判和 (重复/60 回合无吃子);
         * `mate`       = 将杀/困毙 (唯一"真"胜负来源)。
       另给一份**排除截断局**的得分率: 它与"全量得分率"并存, 不互相替代 ——
       全量那份是历史读数的口径, 排除那份是分辨力更高的口径。
    */
    int truncated = 0;
    int drawRule = 0;
    int mate = 0;
    /* 只累计未截断局 (用三个裸计数而不是嵌套 ScoreStat: C++ 里结构体不能包含自身完整类型) */
    int ntrWins = 0, ntrLosses = 0, ntrDraws = 0;
    int ntrN() const { return ntrWins + ntrLosses + ntrDraws; }
    double ntrRate() const
    {
        const int m = ntrN();
        if (m == 0) { return 0.0; }
        return ((double)ntrWins + 0.5 * (double)ntrDraws) / (double)m;
    }
    void ntrInterval(double &lo, double &hi) const
    {
        const int m = ntrN();
        if (m == 0) { lo = 0.0; hi = 1.0; return; }
        const double z = 1.959963984540054;
        const double p = ntrRate();
        const double denom = 1.0 + z * z / (double)m;
        const double centre = (p + z * z / (2.0 * (double)m)) / denom;
        const double half = (z / denom)
                            * std::sqrt(p * (1.0 - p) / (double)m
                                        + z * z / (4.0 * (double)m * (double)m));
        lo = (centre - half < 0.0) ? 0.0 : (centre - half);
        hi = (centre + half > 1.0) ? 1.0 : (centre + half);
    }
    int n() const { return wins + losses + draws; }
    double rate() const {
        const int m = n();
        return (m > 0) ? ((double)wins + 0.5 * (double)draws) / (double)m : 0.0;
    }
    /* Wilson score interval (比正态近似在小样本/极端比分下正确得多) */
    void interval(double &lo, double &hi) const
    {
        const int m = n();
        if (m == 0) { lo = 0.0; hi = 1.0; return; }
        const double z = 1.959963984540054;
        const double p = rate();
        const double denom = 1.0 + z * z / (double)m;
        const double centre = (p + z * z / (2.0 * (double)m)) / denom;
        const double half = (z / denom)
                            * std::sqrt(p * (1.0 - p) / (double)m
                                        + z * z / (4.0 * (double)m * (double)m));
        lo = centre - half;
        hi = centre + half;
        if (lo < 0.0) { lo = 0.0; }
        if (hi > 1.0) { hi = 1.0; }
    }
    /* Elo 差 = -400*log10(1/S - 1); S 必须是"胜+半和"的得分率 */
    double eloDiff() const
    {
        const double s = rate();
        if (s <= 0.0 || s >= 1.0) { return (s >= 1.0) ? 800.0 : -800.0; }
        return -400.0 * std::log10(1.0 / s - 1.0);
    }
    bool conclusive() const
    {
        double lo = 0.0, hi = 1.0;
        interval(lo, hi);
        return (lo > 0.5) || (hi < 0.5);
    }
    std::string verdict() const
    {
        if (n() == 0) { return "no games"; }
        if (broken > 0) { return "BROKEN"; }
        return conclusive() ? "decisive" : "inconclusive";
    }
};

/* ============================================================
 *  一局的结果
 * ============================================================ */
struct GameStat {
    int winner = Chess::RESULT_ONGOING;
    int plies = 0;
    bool blackToMove = false;   /* 终局时轮到谁走 (记录用) */
    int score = 0;              /* A 视角: +1 A 胜, 0 和, -1 A 负 */
    bool aIllegal = false;
    bool bIllegal = false;
    const char *endReason = "";
    long long aNodes = 0;       /* A 的搜索节点数合计 (模拟次数 * 步数) */
    long long bNodes = 0;
    int aReported = 0;          /* A 上报损失的次数 (= 优化器步数, PPO 每局 1 次) */
    int bReported = 0;
    double aMsPerMove = 0.0;
    double bMsPerMove = 0.0;
    double redMaterial = 0.0;
    double blackMaterial = 0.0;
};

/* ============================================================
 *  Agent 包装: 统一 4 个 agent 的"走一步"与"上报损失"口径
 * ============================================================ */
struct Agent {
    Kind kind = Kind::NONE;
    std::string label;
    std::string backboneName;
    /* [2026-10] 序列专家的实际生效读数 (非 seq 骨干留空/0): 报告与 CSV 里要打出来,
       否则"这一场用的是哪种编码"只能靠命令行回看 —— 而报告是要被单独引用的。 */
    std::string posKeyUsed;
    float expertDropoutUsed = 0.0f;
    int tokenDimUsed = 0;
    int headDimUsed = 0;      /* [2026-10] PPO 头部瓶颈宽度 (实际生效值; 非 PPO 为 0) */
    std::unique_ptr<sacazx::AnySac> sac;   /* [2026-09 独立类] 任意骨干的 SAC+AZ */
    std::unique_ptr<PPOMCTSAgent> ppo;
    std::unique_ptr<MCTS> mcts;
    std::unique_ptr<ABAgent> ab;
    float lastLoss = std::numeric_limits<float>::quiet_NaN();
    /*
       [2026-10 第五轮 · 下一步实验] **出招温度** (默认 0 = argmax, 与改动前逐位相同)。

       为什么需要它: 200 局配对里 **69~77% 的局是和棋**(三次重复 / 60 手自然限着),
       而分辨力全被这些和棋吃掉了 (200 局只给到 ±7 点)。根因是双方都 `temp=0` ——
       同一份权重在同一局面永远选同一手, 于是"同一开局 → 同一盘和棋"。
       把温度给到 0.5~1.0 之后, 双方会从访问分布里抽样, 对局散开、分胜负的比例上升
       (代价是每周期的策略"强度"略降 —— 但 **A/B 两边用同一个温度**, 比较仍然成立)。
       ⚠ 口径: 这是**评估装置**的旋钮, 不改变任何权重/训练; CSV 与报告里会打印它。
    */
    float temp = 0.0f;

    /*
       [2026-11] **分侧模拟预算** (0 = 用 playGame 传进来的那一个)。
       为什么需要: "思维链档位开 vs 关"要比较的是**总模拟数** —— 档位一开,
       一次决策的总模拟 = 1.375 x 入参 (warm-up + 复核), 所以"开"那一侧必须把
       入参调小 (1160) 才能与"关"那一侧的 1600 对齐。而 playGame 只传一个 sims,
       所以这里加一个**逐侧覆盖**。
    */
    int simsOverride = 0;
    /*
       [2026-12 P2 收尾] **时间闸**（opt-in）: > 0 时把该侧 agent 的
       `timeBudgetMs` 置上，并把 sims 给一个上限（`--timebox-sims-cap`）。
       为什么: "标定 ms/模拟 → 反推 sims"只能到 ±40%，而 40% 足以把结论方向翻过来。
       本字段记的是**请求值**；实际跑了多少看 `usedSims()`（读 agent 的 lastUsedSims）。
    */
    float timeBoxMs = 0.0f;
    bool trainable() const { return kind == Kind::SAC || kind == Kind::PPO; }

    /* 最近一次 move 真的跑了多少次模拟（时间闸读数）；拿不到就返回 0 */
    int usedSims() const
    {
        switch (kind) {
        case Kind::PPO:  return ppo ? ppo->lastUsedSims : 0;
        case Kind::MCTS: return mcts ? mcts->lastUsedSims : 0;
        default:         return 0;
        }
    }

    Step move(int color, int sims)
    {
        /* [2026-11] 逐侧覆盖 (见 simsOverride 的说明); 0 = 用调用方给的那个 */
        if (simsOverride > 0) { sims = simsOverride; }
        switch (kind) {
        case Kind::SAC:  return sac->selectMove(color, sims, temp);
        case Kind::PPO:  return ppo->selectMove(color, sims, temp);
        case Kind::MCTS: return mcts->findBestMove(color, sims);
        case Kind::AB:   return ab->getBestMove(color);
        default:         return Step();
        }
    }

    /*
       损失上报次数 = 优化器步数。getLastTrainLoss() 在"这一手没训练"时返回的还是
       上一次的值, 所以只有**数值变了**才计一次 —— 这正是界面损失曲线取点的口径,
       用它来量"曲线密集不密集"是直接的。
    */
    void pollLoss(int &reported, float &first, float &last)
    {
        if (!trainable()) { return; }
        const float v = (kind == Kind::SAC)
                            ? sac->visit([](auto &s) { return s.getLastTrainLoss(); })
                            : ppo->getLastTrainLoss();
        if (std::isnan(v)) { return; }
        if (std::isnan(lastLoss) || v != lastLoss) {
            reported++;
            if (std::isnan(first)) { first = v; }
            last = v;
            lastLoss = v;
        }
    }

    /* 学习步数 (SAC 有独立计数; PPO 用上报次数代表) */
    int learnSteps() const
    {
        if (kind == Kind::SAC)  { return sac->getLearnSteps(); }
        if (kind == Kind::PPO)  { return ppo->getTotalEpisodes(); }
        return 0;
    }

    long long paramCount() const
    {
        if (kind == Kind::SAC) {
            return sac->visit([](auto &s) { return s.actor.paramCount(); });
        }
        if (kind == Kind::PPO) { return ppo->actorParamCount(); }
        return 0;
    }
};

/* ============================================================
 *  棋盘小工具
 * ============================================================ */
static void materialOf(Chess &c, double &red, double &black)
{
    red = 0.0;
    black = 0.0;
    for (int i = 0; i < 32; i++) {
        Stone *s = c.stones[i];
        if (s == nullptr || !s->alive) { continue; }
        if (s->color == Stone::COLOR_RED) { red += s->value; } else { black += s->value; }
    }
}

/* 随机开局: 双方都不参与, 只为把每局的起始局面岔开 */
static void randomOpening(Chess &c, int &turn, int plies)
{
    for (int i = 0; i < plies; i++) {
        if (c.getResult(turn) != Chess::RESULT_ONGOING) { return; }
        std::vector<Step*> legal;
        c.sample(turn, legal);
        if (legal.empty()) {
            Steps::instance().put(legal);
            return;
        }
        std::uniform_int_distribution<int> pick(0, (int)legal.size() - 1);
        const Step chosen = *legal[(std::size_t)pick(RL::Random::engine)];
        Steps::instance().put(legal);

        double dummy = 0.0;
        c.moveForward(&chosen, dummy);
        turn = (turn == Stone::COLOR_RED) ? Stone::COLOR_BLACK : Stone::COLOR_RED;
    }
}

/* ============================================================
 *  [2026-12 棋力评估] 标定"一次模拟多少毫秒"（等时对局用）
 *
 *  **历史**：原来只有 `calibrateMsPerSim(lo=8, hi=40)`，口径是
 *      ms/模拟 = (t(hi) − t(lo)) / (hi − lo)      —— 差掉固定开销
 *  它只给斜率、不给截距，因此等时对局无法把"每步固定开销"算进预算（见下）。
 *  两点差分现在是三点最小二乘拟合的**退化情形**，函数已合并进 calibrateBudget
 *  （`bench_ppo_backbone_tb` 里那份独立的小标定不受影响，仍走两点口径）。
 * ============================================================ */

/* ============================================================
 *  [2026-12 棋力评估 P2] 带**截距**的标定：每步时间 = 固定开销 + 模拟数 × ms/模拟
 *
 *  为什么必须补（实测）：请求 150 ms/步，A 实际跑了 189.7 ms/步 ——
 *  `calibrateMsPerSim` 只给斜率，而每步还有**固定开销**（根建立 + 首次先验前向，
 *  实测 ≈ 40 ms/步，占预算的 27%）。等时对局的"等"就不成立。
 *
 *  做法：同一局面测三个点（lo / mid / hi 次模拟），最小二乘拟合
 *      t(s) = fixed + perSim · s
 *  再用 `sims = round((budget − fixed) / perSim)` 反推。
 *  三点都打印出来（规则 4 的精神：读数必须自带自变量），拟合失败（斜率 ≤ 0）
 *  时退回旧口径（fixed=0，用 t(hi)/hi 当斜率，偏保守）。
 * ============================================================ */
struct BudgetCalib
{
    double perSim  = 1.0;   /* ms/模拟（斜率，三点拟合） */
    double fixedMs = 0.0;   /* 每步固定开销（截距，三点拟合） */
    int    lo = 8, mid = 40, hi = 80;
    double tLo = 0.0, tMid = 0.0, tHi = 0.0;
    bool   fitted = false;  /* true = 三点最小二乘拟合成功 */
    int    sims = 8;        /* 最终采用的模拟数 */
    double tFinal = 0.0;    /* 最终 sims 下的**实测** ms/步 */
    double tConfirm = 0.0;  /* 同 sims 复测（诊断冷启动） */
    bool   converged = false;
    bool   interpolated = false;   /* 用了 log-log 夹逼插值 */
    bool   shrunkAgain = false;    /* 复测超 30% ⇒ 又收了一次 */
    int    iters = 0;
    int    traceS[8] = {0};
    double traceT[8] = {0.0};
};

/*  「热」测法：在**对局用的那块棋盘**上连续走 kMoves 步，返回**去掉第一步**的平均 ms/步。
 *
 *  ⚠ 这里踩过一个坑（2026-12，必须写下来）：第一版自己造了一块 `Chess c` 来"走棋"，
 *  而 agent 内部持有的是**对局那块 `board`**（`buildAgent` 时绑的）—— 于是
 *  `ag.move()` 一直在搜**初始局面**，我的 `c.moveForward()` 对它毫无影响。
 *  读数于是变成"初始局面的 67 次模拟 = 162.8 ms"，而真实对局同 sims 只有
 *  **25 ms/步**（6×），"等时"差了一个数量级。⇒ 标定必须用**同一块棋盘**。 */
static double timeMoveWarm(Agent &ag, Chess &board, const Chess &base, int sims,
                           int kMoves, double *firstOut = nullptr)
{
    /* ⚠ 每个候选 s 必须从**同一个局面**出发（`base` 是事先定好的开局）：
       第一版每次都重新 `randomOpening` ⇒ 不同候选测的是不同局面，
       实测同一 s 的两次复测能差 3.4×（181.6 vs 623.6 ms）、
       不同 s 之间还会出现"更深的反而更便宜"的假象。 */
    board = base;
    int turn = board.sideToMove;
    double sum = 0.0;
    int n = 0;
    const bool trace = (std::getenv("CHESS_CALIB_TRACE") != nullptr);
    for (int i = 0; i < kMoves; ++i) {
        if (board.getResult(turn) != Chess::RESULT_ONGOING) { break; }
        const double t0 = nowMs();
        const long long miss0 = ag.ppo ? ag.ppo->azPriorCacheMisses() : 0;
        const Step s = ag.move(turn, sims);
        const double ms = nowMs() - t0;
        if (trace) {
            const long long miss1 = ag.ppo ? ag.ppo->azPriorCacheMisses() : 0;
            std::printf("      [标定trace] warm i=%d sims=%d turn=%d legal?=%d "
                        "先验前向=%lld => %.1f ms\n",
                        i, sims, turn, (int)s.valid, miss1 - miss0, ms);
        }
        if (i == 0) { if (firstOut) { *firstOut = ms; } }
        else { sum += ms; ++n; }
        if (!s.valid) { break; }
        double dummy = 0.0;
        board.moveForward(&s, dummy);
        turn = (turn == Stone::COLOR_RED) ? Stone::COLOR_BLACK : Stone::COLOR_RED;
    }
    if (n <= 0) { return (firstOut != nullptr) ? *firstOut : 0.0; }
    return sum / (double)n;
}

/*  「多点择优」打分：离预算越近越好，**超预算要罚**（超时比少搜更不可接受） */
static double budgetScore(double t, double budget)
{
    const double d = t - budget;
    return std::fabs(d) + ((d > 0.0) ? 0.5 * d : 0.0);
}

/*  造一个"固定开局"的局面当标定基准（**五块**：从开局到中局）。
 *  为什么必须固定：见 timeMoveWarm 的注释 —— 每个候选 s 若从不同局面出发，
 *  候选之间就不可比（实测同一 s 两次差 3.4×）。
 *  ⚠ 为什么要五块而不是两块：只用开局两块时，标定说"1210 模拟 = 145 ms"，
 *  而去掉开局后**整局实测平均 288.9 ms/步**（2×，中局分支多、新增节点多）；
 *  且随机出来的三块本身抖动大（同一预算下两次运行分别定出 514 与 1308 模拟）。
 *  最终复测对五块各走一遍取**最大**值 ⇒ 等于按"最贵的那类局面"定预算（保守）。*/
static const int kCalibBasePlies[5] = {4, 8, 16, 24, 40};

static void makeCalibBase(Chess &out, int plies)
{
    out.reset();
    int turn = Stone::COLOR_RED;
    randomOpening(out, turn, plies);
    (void)turn;
}

static BudgetCalib calibrateBudget(Agent &ag, Chess &board, double budgetMs)
{
    BudgetCalib cb;
    cb.lo = 8; cb.mid = 40; cb.hi = 80;
    Chess base1, base2;
    makeCalibBase(base1, kCalibBasePlies[0]);
    makeCalibBase(base2, kCalibBasePlies[1]);
    Chess bases[5];
    for (int i = 0; i < 5; ++i) { makeCalibBase(bases[i], kCalibBasePlies[i]); }
    /* 三点标定也用**对局那块棋盘**、且从同一个基准局面出发（见 timeMoveWarm 的坑） */
    board = base1;
    const double t0 = nowMs();
    (void)ag.move(board.sideToMove, cb.lo);
    const double t1 = nowMs();
    (void)ag.move(board.sideToMove, cb.mid);
    const double t2 = nowMs();
    (void)ag.move(board.sideToMove, cb.hi);
    const double t3 = nowMs();
    cb.tLo = t1 - t0; cb.tMid = t2 - t1; cb.tHi = t3 - t2;

    /* 三点最小二乘: y = a + b·x */
    const double xs[3] = {(double)cb.lo, (double)cb.mid, (double)cb.hi};
    const double ys[3] = {cb.tLo, cb.tMid, cb.tHi};
    double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
    for (int i = 0; i < 3; ++i) {
        sx += xs[i]; sy += ys[i]; sxx += xs[i] * xs[i]; sxy += xs[i] * ys[i];
    }
    const double den = 3.0 * sxx - sx * sx;
    double b = 0.0, a = 0.0;
    bool ok = false;
    if (den > 1e-9) {
        b = (3.0 * sxy - sx * sy) / den;
        a = (sy - b * sx) / 3.0;
        ok = (b > 1e-6);
    }
    if (ok) {
        cb.perSim = b;
        /* 截距理论上 > 0（根建立 + 首次先验前向）；负的只能是噪声 ⇒ 夹到 0 */
        cb.fixedMs = (a > 0.0) ? a : 0.0;
        cb.fitted = true;
    } else {
        /* 拟合失败：退回旧口径（用最大点直接除，含固定开销 ⇒ 预算偏保守） */
        cb.perSim = (cb.tHi > 1e-6) ? (cb.tHi / (double)cb.hi) : 1.0;
        cb.fixedMs = 0.0;
        cb.fitted = false;
    }

    int s = 8;
    if (cb.perSim > 0.0) {
        const double usable = budgetMs - cb.fixedMs;   /* 留给"模拟"的那部分时间 */
        if (usable > 0.0) { s = (int)std::lround(usable / cb.perSim); }
    }
    if (s < 8) { s = 8; }
    if (s > 20000) { s = 20000; }
    cb.sims = s;

    /*
       ★ 定点迭代（2026-12 P2 补）：三点斜率在"真实对局"里**不同档**。
      实测现场（`--budget-a=150 --hand-blend-ppo-a=1.0`，短路之后）：标定给出
      2.55 ms/模拟 ⇒ 59 模拟/步，而 A 真实只跑 **22.8 ms/步**，mcts 150 ms/步
      ⇒ "等时"差 6.6×。原因有三：选项应用顺序、标定用的不是对局那块棋盘、
      冷树 vs 热树（详见 agent_strength_eval_2026_12.md §2.5.1）。
      ⇒ 用**热测法 + 比例修正**把标定钉在目标时间上，并且：
          · 每个候选 s 测 **2 遍**（各 4 步、去掉第一步）取**较大值** ——
            单位置的 4 步样本噪声极大：实测同一候选 s 两次测出 181.6 与 623.6 ms；
          · 只接受 `t ≤ budget`；增长时留 10% 余量（`s ← s·0.9·budget/t`）；
          · 最多 6 轮，每轮 (s, t) 都记进 trace 一起打印。
    */
    {
        /*
           ★ 定点迭代 + **夹逼插值**（2026-12 P2 二次修）
           实测（固定局面之后，`--hand-blend-ppo-a=1.0`）A 的每步成本
           **对模拟数是凸的**（见下），于是"按 budget/t 比例跳"会在两端来回振荡、
           6 轮都收敛不了：

             s=  189 →   73.1 ms (0.39 ms/模拟)      s= 909 →   93.2 ms (0.10)
             s= 1268 →  159.3 ms (0.13)              s= 1635 →  530.7 ms (0.32)
             s= 2084 → 1238.8 ms (0.59)              s= 2994 → 2295.8 ms (0.77)
             s= 5864 → 2735.6 ms (0.47)

           （原因：模拟越多、树越深 ⇒ **每个模拟摊到的新增节点数上升**，
             而每个新增节点要一次先验前向。所以没有"每模拟多少钱"这个常数。）
           ⇒ 改成：把每次实测的 (s, t) 都收着，然后
              ① 在"最后一个 t ≤ budget 的 s"与"第一个 t > budget 的 s"之间
                 **按 log-log 插值**求 s*（凸函数两边夹必然夹住根）；
              ② 没有超预算的点就取最大的那个 s，反之取最小的那个 s；
              ③ 最后用 base2 复测一次，若仍超 30% 再按比例收一次。
        */
        const int kMaxIter = 8;
        int ps[16] = {0};
        double pt[16] = {0.0};
        int np = 0;

        /* 测一次候选 s（同局面两遍取较大值，保守），并把 (s,t) 收进点集/打印 trace */
        auto probe = [&](int ss) -> double {
            const double t1 = timeMoveWarm(ag, board, base1, ss, 4);
            const double t2 = timeMoveWarm(ag, board, base1, ss, 4);
            const double tb = (t2 > t1) ? t2 : t1;
            if (cb.iters < 8) { cb.traceS[cb.iters] = ss; cb.traceT[cb.iters] = tb; }
            cb.iters++;
            if (np < 16) { ps[np] = ss; pt[np] = tb; ++np; }
            return tb;
        };
        /* 当前夹逼区间：sLo = 最大的"t ≤ budget"点，sHi = 最小的"t > budget"点 */
        auto bracket = [&](int &loS, double &loT, int &hiS, double &hiT) {
            loS = 0; hiS = 0; loT = 0.0; hiT = 0.0;
            for (int i = 0; i < np; ++i) {
                if (pt[i] <= budgetMs) {
                    if (ps[i] > loS) { loS = ps[i]; loT = pt[i]; }
                } else {
                    if (hiS == 0 || ps[i] < hiS) { hiS = ps[i]; hiT = pt[i]; }
                }
            }
        };
        /* log-log 插值求"预算点"（返回 0 = 没有夹住） */
        auto interp = [&](int loS, double loT, int hiS, double hiT) -> int {
            if (loS <= 0 || hiS <= 0 || !(loT > 1e-6) || !(hiT > loT) || hiS <= loS) {
                return 0;
            }
            const double lx = std::log((double)loS) +
                              (std::log(budgetMs) - std::log(loT)) *
                                  (std::log((double)hiS) - std::log((double)loS)) /
                                  (std::log(hiT) - std::log(loT));
            int r = (int)std::lround(std::exp(lx));
            if (r <= loS) { r = loS; }
            if (r >= hiS) { r = hiS - 1; }
            return r;
        };

        /* ① 先把候选拉进预算附近（限幅缩放，避免一次跳到 4 秒） */
        int cur = s;
        for (int it = 0; it < kMaxIter; ++it) {
            const double tb = probe(cur);
            if (tb <= budgetMs && tb >= 0.80 * budgetMs) { break; }
            if (!(tb > 1e-6)) { break; }
            int loS = 0, hiS = 0;
            double loT = 0.0, hiT = 0.0;
            bracket(loS, loT, hiS, hiT);
            if (loS > 0 && hiS > 0) { break; }   /* 已经夹住 ⇒ 下面去插值精修 */
            double ratio = budgetMs / tb;
            if (ratio > 3.0) { ratio = 3.0; }
            if (ratio < 0.25) { ratio = 0.25; }
            int nxt = (int)std::lround((double)cur * ratio);
            if (nxt < 8) { nxt = 8; }
            if (nxt > 20000) { nxt = 20000; }
            if (nxt == cur) { break; }
            cur = nxt;
        }
        /* ② 夹逼 + 精修：每轮在被夹住的区间里插一个点，把区间收窄
              （凸函数 ⇒ log-log 插值会**高估** s（给出偏大的模拟数），所以最终
                还要拿"已测到的最大 t ≤ budget"那个点，不用插值出来的数字） */
        int chosen = 0;
        double chosenT = 0.0;
        for (int ref = 0; ref < 3; ++ref) {
            int loS = 0, hiS = 0;
            double loT = 0.0, hiT = 0.0;
            bracket(loS, loT, hiS, hiT);
            const int cand = interp(loS, loT, hiS, hiT);
            if (cand <= 0) { break; }
            if (cand == loS || cand == hiS) { break; }
            bool seen = false;
            for (int i = 0; i < np; ++i) { if (ps[i] == cand) { seen = true; } }
            if (seen) { break; }
            const double tc = probe(cand);
            if (tc <= budgetMs && tc >= 0.85 * budgetMs) { break; }
        }
        /* ③ 最终选择：**已测点**里"t ≤ budget 的最大 s"；若一个都没有，取最小的 s
              （最小超支）；若都远小于预算，取最大的 s。 */
        {
            int loS = 0, hiS = 0;
            double loT = 0.0, hiT = 0.0;
            bracket(loS, loT, hiS, hiT);
            if (loS > 0) {
                chosen = loS; chosenT = loT;
                /* 预算内还有余量（<80%）且夹逼区间很宽 ⇒ 用插值再要一档（保守 0.9） */
                if (loT < 0.80 * budgetMs && hiS > 0 && hiT > 0.0) {
                    const int ci = interp(loS, loT, hiS, hiT);
                    const int safe = (ci > 0) ? (int)std::lround((double)ci * 0.9) : 0;
                    if (safe > loS && safe < hiS) { chosen = safe; chosenT = loT; cb.interpolated = true; }
                }
            } else if (hiS > 0) {
                /* 全部超预算：取**最小 s** 的一点（超支最少） */
                int sm = ps[0];
                double tm = pt[0];
                for (int i = 1; i < np; ++i) {
                    if (ps[i] < sm) { sm = ps[i]; tm = pt[i]; }
                }
                chosen = sm; chosenT = tm;
            } else {
                chosen = s; chosenT = 0.0;
            }
        }
        if (chosen < 8) { chosen = 8; }
        if (chosen > 20000) { chosen = 20000; }
        /* ④ 换局面复测（**五块基准** 4/8/16/24/40 手，取**最大**值）：等于按"最贵
              的那类局面"定预算（保守）；超 25% 按比例收，最多收两轮。 */
        auto confirmMax = [&](int ss) -> double {
            double m = 0.0;
            for (int i = 0; i < 5; ++i) {
                const double t = timeMoveWarm(ag, board, bases[i], ss, 4);
                if (t > m) { m = t; }
            }
            return m;
        };
        double c2 = confirmMax(chosen);
        for (int shr = 0; shr < 2 && c2 > 1.25 * budgetMs && c2 > 1e-6; ++shr) {
            int shrunk = (int)std::lround((double)chosen * budgetMs / c2);
            if (shrunk < 8) { shrunk = 8; }
            if (shrunk >= chosen) { break; }
            chosen = shrunk;
            c2 = confirmMax(chosen);
            cb.shrunkAgain = true;
        }
        cb.sims = chosen;
        cb.tFinal = chosenT;
        cb.tConfirm = c2;
        cb.converged = (chosenT <= budgetMs && chosenT >= 0.80 * budgetMs);
    }
    return cb;
}

/* ============================================================
 *  打一局: A 执 aColor (RED/BLACK), B 执另一色
 *
 *  `opening` != nullptr 时用它 (配对开局); 为 nullptr 时走原来的
 *  `randomOpening` 路径 —— 后者是"用共享 RL::Random 现场随机", 默认口径不变。
 * ============================================================ */
static GameStat playGame(Chess &c, Agent &A, Agent &B, int aColor, int sims,
                         const Opening *opening = nullptr)
{
    GameStat g;

    c.reset();
    int turn = Stone::COLOR_RED;
    if (opening != nullptr) {
        turn = applyOpening(c, *opening);
    } else {
        randomOpening(c, turn, g_cfg.openingPlies);
    }

    double aMsSum = 0.0, bMsSum = 0.0;
    int aMoves = 0, bMoves = 0;
    float aFirst = std::numeric_limits<float>::quiet_NaN();
    float bFirst = std::numeric_limits<float>::quiet_NaN();
    float aLast = std::numeric_limits<float>::quiet_NaN();
    float bLast = std::numeric_limits<float>::quiet_NaN();

    while (g.plies < g_cfg.maxPlies) {
        const int res = c.getResult(turn);
        if (res != Chess::RESULT_ONGOING) {
            g.winner = res;
            g.endReason = (res == Chess::RESULT_DRAW) ? "repetition/60-move" : "mate";
            break;
        }

        const bool aTurn = (turn == aColor);
        Agent &mover = aTurn ? A : B;

        const double t0 = nowMs();
        const long long miss0 = mover.ppo ? mover.ppo->azPriorCacheMisses() : 0;
        const Step s = mover.move(turn, sims);
        const double ms = nowMs() - t0;
        const long long missUsed = mover.ppo ? (mover.ppo->azPriorCacheMisses() - miss0) : 0;

        /*
           [2026-12 P2 尾] `aNodes/bNodes` 记"真的搜了多少次模拟"。时间闸下请求值是
           上限（20000）⇒ 直接加它会把节点数虚报几十倍；优先用 agent 的 `lastUsedSims`。
        */
        {
            const int used = mover.usedSims();
            const int counted = (used > 0) ? used
                                           : ((mover.simsOverride > 0) ? mover.simsOverride : sims);
            if (aTurn) { aMsSum += ms; aMoves++; g.aNodes += counted; }
            else       { bMsSum += ms; bMoves++; g.bNodes += counted; }
        }
        mover.pollLoss(aTurn ? g.aReported : g.bReported,
                       aTurn ? aFirst : bFirst,
                       aTurn ? aLast : bLast);

        /*
           **合法性校验 (逐手)**, 在 moveForward 之前 —— 一旦棋盘吃了非法走法,
           后面所有读数都失去意义。
        */
        std::vector<Step*> legal;
        c.sample(turn, legal);
        bool legalMove = false;
        if (!legal.empty() && s.valid) {
            legalMove = c.isLegalMove(turn, &s);
        }
        Steps::instance().put(legal);

        if (!s.valid || !legalMove) {
            if (aTurn) { g.aIllegal = true; } else { g.bIllegal = true; }
            g.endReason = aTurn ? "A returned an ILLEGAL/invalid move"
                                : "B returned an ILLEGAL/invalid move";
            break;
        }

        if (g_cfg.verbose) {
            /*
               [2026-12 P2 尾] `sims=` 原来打的是**请求值**（`simsOverride`）。开了时间闸
               之后请求值是"上限(20000)"、实际跑的次数完全不同 ⇒ 两个都打出来：
               `sims=上限 used=实际`（`used` 取 agent 的 `lastUsedSims`）。
            */
            std::printf("      ply %3d %-5s (%d,%d)->(%d,%d) %8.1f ms  [%s]"
                        " 先验前向=%lld sims=%d used=%d\n",
                        g.plies + 1, (turn == Stone::COLOR_RED) ? "RED" : "BLACK",
                        s.pos.x, s.pos.y, s.nextPos.x, s.nextPos.y, ms,
                        aTurn ? A.label.c_str() : B.label.c_str(),
                        missUsed, mover.simsOverride > 0 ? mover.simsOverride : sims,
                        mover.usedSims());
        }

        double dummy = 0.0;
        c.moveForward(&s, dummy);
        turn = (turn == Stone::COLOR_RED) ? Stone::COLOR_BLACK : Stone::COLOR_RED;
        g.plies++;
    }
    g.blackToMove = (turn == Stone::COLOR_BLACK);

    if (g.winner == Chess::RESULT_ONGOING && !g.aIllegal && !g.bIllegal) {
        g.winner = Chess::RESULT_DRAW;
        g.endReason = "ply limit";
    }

    /* 棋盘视角 -> A 视角 */
    if (!g.aIllegal && !g.bIllegal) {
        if (g.winner == Chess::RESULT_DRAW) {
            g.score = 0;
        } else {
            const bool redWon = (g.winner == Chess::RESULT_RED_WIN);
            g.score = (redWon == (aColor == Stone::COLOR_RED)) ? 1 : -1;
        }
    }

    materialOf(c, g.redMaterial, g.blackMaterial);
    g.aMsPerMove = (aMoves > 0) ? aMsSum / (double)aMoves : 0.0;
    g.bMsPerMove = (bMoves > 0) ? bMsSum / (double)bMoves : 0.0;

    if (g_cfg.verbose && (!std::isnan(aFirst) || !std::isnan(bFirst))) {
        std::printf("      [损失上报] A %d 次 (%.5g -> %.5g), B %d 次 (%.5g -> %.5g)\n",
                    g.aReported, (double)aFirst, (double)aLast,
                    g.bReported, (double)bFirst, (double)bLast);
    }
    return g;
}

/* ============================================================
 *  probe 模式: 量一个 agent 的**策略塌缩**程度
 *
 *  为什么需要它: 主表里的"训练后变弱"只说明结果, 不说明机制。策略熵 / top1 份额 /
 *  Q 的尺度是**当场可量**的结构读数: 如果训练后熵掉到接近 0、top1 接近 1, 而搜索又
 *  按访问次数出招, 那么"每手都走同一个槽位 -> 三步重复判和"就有了直接证据, 与对局
 *  里出现的"11 手和棋"对得上。
 * ============================================================ */
struct ProbeStat {
    int n = 0;
    double entropy = 0.0;      /* 掩码 softmax 的香农熵 (nats) */
    double normEntropy = 0.0;  /* H / log(合法数), 1 = 均匀 */
    double top1 = 0.0;
    double qMin = 0.0, qMax = 0.0, qAbsMean = 0.0;
    double legal = 0.0;
    double alpha = 0.0;
    double loss = 0.0;
};

static void probeAgent(Agent &ag, int samples, int sims, ProbeStat &out)
{
    if (ag.kind != Kind::SAC && ag.kind != Kind::PPO) {
        std::printf("[probe] 只支持 sac / ppo (无学习参数的 agent 没有策略分布)\n");
        return;
    }
    const int actionDim = (ag.kind == Kind::SAC) ? SACAZAgent::ACTION_DIM
                                                 : PPOMCTSAgent::ACTION_DIM;
    const int stateDim = (ag.kind == Kind::SAC) ? SACAZAgent::STATE_DIM
                                                : PPOMCTSAgent::STATE_DIM;

    Chess c;
    c.reset();
    RL::Tensor state(stateDim, 1);
    RL::Tensor mask(actionDim, 1);
    RL::Tensor pi(actionDim, 1);

    const double t0 = nowMs();
    for (int i = 0; i < samples; i++) {
        /* 每 8 个样本重开一局: 局面既有开局的, 也有中局的 */
        if (i % 8 == 0) {
            c.reset();
            int turn = Stone::COLOR_RED;
            randomOpening(c, turn, 4);
        }
        const int turn = c.sideToMove;

        std::vector<Step*> legal;
        std::vector<int> idx;
        if (ag.kind == Kind::SAC) {
            /* [2026-09 独立类] 骨干相关的调用走 visit (lambda 里是**真实类型**,
               三个类各实例化一份 —— 编译期派发, 不是 dynamic_cast) */
            ag.sac->visit([&](auto &s) {
                s.getLegalActions(turn, legal, idx, mask);
                s.encodeStateFor(turn, state);
                s.policy(state, mask, pi);
            });
        } else {
            /* PPO 的策略走它自己的稀疏入口 (RL::PPO::actionMasked 是公开的, 见 ppo.h);
               掩码仍由 agent 的 getLegalActions 给出, 与搜索内部同一口径。 */
            ag.ppo->getLegalActions(turn, legal, idx, mask);
            ag.ppo->encodeStateFor(turn, state);
            pi.fill(0.0f);
            std::vector<float> probs;
            if (ag.ppo->ppo.actionMasked(state, idx, probs)) {
                for (std::size_t k = 0; k < idx.size() && k < probs.size(); k++) {
                    pi[idx[k]] = probs[k];
                }
            }
        }
        Steps::instance().put(legal);
        if (idx.empty()) { continue; }

        double H = 0.0, top1 = 0.0;
        for (int a = 0; a < actionDim; a++) {
            if (mask[a] <= 0.5f) { continue; }
            const double p = (double)pi[a];
            if (p > 0.0) { H -= p * std::log(p); }
            if (p > top1) { top1 = p; }
        }
        const double logLegal = std::log((double)idx.size());

        double qmin = 1e30, qmax = -1e30, qabs = 0.0;
        int qn = 0;
        if (ag.kind == Kind::SAC) {
            RL::Tensor q1(actionDim, 1), q2(actionDim, 1);
            ag.sac->visit([&](auto &s) { s.qValues(state, q1, q2); });
            for (int a = 0; a < actionDim; a++) {
                if (mask[a] <= 0.5f) { continue; }
                const double q = std::min((double)q1[a], (double)q2[a]);
                qmin = std::min(qmin, q);
                qmax = std::max(qmax, q);
                qabs += std::fabs(q);
                qn++;
            }
        }

        out.n++;
        out.entropy += H;
        out.normEntropy += (logLegal > 1e-9) ? H / logLegal : 0.0;
        out.top1 += top1;
        out.legal += (double)idx.size();
        if (qn > 0) {
            out.qMin += qmin;
            out.qMax += qmax;
            out.qAbsMean += qabs / (double)qn;
        }

        /* 往前走一手 (按策略采样), 让样本覆盖中局 */
        const int stepSims = std::max(1, sims / 8);
        const Step s = ag.move(turn, stepSims);
        if (!s.valid) { c.reset(); continue; }
        std::vector<Step*> legalNow;
        c.sample(turn, legalNow);
        const bool ok = c.isLegalMove(turn, &s);
        Steps::instance().put(legalNow);
        if (!ok) { c.reset(); continue; }
        double dummy = 0.0;
        c.moveForward(&s, dummy);
    }
    const double dt = (nowMs() - t0) / 1000.0;

    if (out.n > 0) {
        const double n = (double)out.n;
        out.entropy /= n;
        out.normEntropy /= n;
        out.top1 /= n;
        out.legal /= n;
        out.qMin /= n;
        out.qMax /= n;
        out.qAbsMean /= n;
    }
    out.alpha = (ag.kind == Kind::SAC) ? (double)ag.sac->getAlpha() : 0.0;
    out.loss = (double)((ag.kind == Kind::SAC)
                            ? ag.sac->visit([](auto &s) { return s.getLastTrainLoss(); })
                            : ag.ppo->getLastTrainLoss());

    std::printf("  %-28s 样本=%3d  合法数=%.1f  策略熵=%.3f (归一 %.3f)  "
                "top1=%.3f  |Q|=%.3f [%.3f, %.3f]  alpha=%.3f loss=%.5g  (%.1f s)\n",
                ag.label.c_str(), out.n, out.legal, out.entropy, out.normEntropy,
                out.top1, out.qAbsMean, out.qMin, out.qMax, out.alpha, out.loss, dt);
}

/* ============================================================
 *  Agent 构造
 * ============================================================ */
/* [2026-10 第五轮] token 级 MoE 的每侧配置 (见 Cfg 里 tokenEPpoA/B 的说明) */
struct TokenMoeOpts {
    int e = 4;
    int k = 1;
    bool lastOnly = true;   /* true = 只换最后一层 block 的 FFN */
    bool given = false;     /* 命令行里是否显式设置过 (非 tok-moe 骨干上要响亮失败) */
};

static void buildAgent(Agent &ag, Kind kind, Chess &c, const std::string &backbonePpo,
                       const std::string &posKey, float dropoutP, int expertHidden,
                       int headHidden, bool seqAdapt = true,
                       const TokenMoeOpts &tokenMoe = TokenMoeOpts(),
                       /* [2026-11 O17/C4/C5] 共享口径的三个构造开关 (见 g_cfg 那段说明) */
                       bool fetchFuse = false, bool fetchHier = false,
                       bool fetchThink = false,
                       /* [2026-12] 循环深度 (只对 seq-loop 生效; loopGiven=false 时取默认 2) */
                       int loopK = 2, bool loopGiven = false,
                       /* [2026-12-20 R14] conv 骨干的**空间注意力**（per-agent）:
                          -1 = 沿用进程级 CHESS_CONV_SPATIAL_ATTN（旧行为）; 0/1 = 强制关/开。
                          必须**构造时**给（它决定每个 conv 专家建不建注意力层 = 参数量指纹）。 */
                       int spatialAttn = -1,
                       /*
                          [2026-12] **策略目标分家** (评估: chinesechess/docs/ppo_vs_distill_split_2026_12.md):
                            "distill" (默认) = 监督蒸馏 `dL/dz = p − t` ⇒ 与改动前逐位相同;
                            "ppo"             = **真 PPO**: 只对实际走过的那一手定义
                                                `rho = p(a)/p_old(a)`, 优势 = GAE, 套裁剪代理。
                          ⚠ 必须与 `--backbone-ppo-a/b` 同一条纪律: 逐侧独立传进来 (不读全局),
                            否则 A/B 两侧会共用同一份目标 (那正是"旋钮静默"的形状)。
                       */
                       const std::string &objectivePpo = std::string("distill"),
                       float gaeLambda = 0.95f)
{
    ag.kind = kind;
    /* [2026-10 第五轮 · 下一步实验] 出招温度 (两边同参数; 见 Agent::temp 的注释) */
    ag.temp = g_cfg.temp;
    switch (kind) {
    case Kind::SAC: {
        sacazx::Variant bb = sacazx::Variant::Mlp;
        if (!parseSacBackbone(g_cfg.backboneSac, bb)) {
            std::printf("[错误] 未知 SAC 骨干: %s\n", g_cfg.backboneSac.c_str());
            std::exit(1);
        }
        /*
           [2026-09 独立类拆分] 这一支原来是 `SACAZAgent` + `Backbone` 枚举; 现在骨干 =
           **类型**, 所以用 `sacazx::AnySac` (三个类里选一个, 存起来) + `visit` 设旋钮。
           旋钮名与拆分前**逐字相同** (valueScale / clampTarget / …), 只是从 `ag.sac->x`
           变成 `visit` 里的 `s.x`。
        */
        sacazx::Opts o;
        o.hidden = g_cfg.sacHidden;
        o.cpuct = g_cfg.sacCpuct;
        o.aux = 0.1f;
        ag.sac.reset(new sacazx::AnySac(c, bb, o));
        ag.sac->visit([&](auto &s) {
            s.valueScale = g_cfg.sacValueScale;
            /* 消融旋钮 (默认值 = 当前实现, 所以不传参时行为不变) */
            s.clampTarget = g_cfg.sacClampTarget;
            s.huberDelta = g_cfg.sacHuber;
            s.entropyRatio = g_cfg.sacEntropyRatio;
            s.learningRateAlpha = g_cfg.sacAlphaLr;
            s.rewardScale = g_cfg.sacRewardScale;
            s.legacyHashAction = g_cfg.sacLegacyHash;
            if (g_cfg.sacResetInterval > 0) {
                s.replaceTargetIter = g_cfg.sacResetInterval;
            }
        });
        ag.backboneName = sacazx::variantName(bb);
        ag.label = std::string("SAC+AZ/") + ag.backboneName;
        break;
    }
    case Kind::PPO: {
        /*
           与 GUI 的新 agent 同一档: 默认 MLP 专家 (E=8/top-2) + MLP 骨干 + 同 lr/c_puct。
           [2026-10] 骨干改由 `--backbone-ppo-a` / `--backbone-ppo-b` 决定
           (tb | mlp | layer), 默认两边都是 mlp —— 不传参数时行为与改动前**逐位相同**。
           解析失败直接退出, 不静默退回 mlp。
        */
        RL::PPO::Backbone bb = RL::PPO::Backbone::MlpExperts;
        if (!RL::PPO::parseBackbone(backbonePpo.c_str(), bb)) {
            std::printf("[错误] 未知 PPO 骨干: %s (可选 tb / mlp / layer / seq / conv / "
                        "conv-dense / conv-seq / seq-mlp / tok-moe / seq-plain / seq-loop)\n",
                        backbonePpo.c_str());
            std::exit(1);
        }
        /*
           [2026-12-20 R15] `tokDim` 在这里同时是「MoE 专家的宽度」与「conv 主干的通道数」，
           而两者的**库默认不同**：
             * MoE 专家 / seq token 宽度：默认 64（历史口径，所有存量检查点都是它）；
             * conv（`ConvDense`）通道数：库默认 `RL::PPO_CONV_CHANNELS` = **32**
               （= 界面 `PPOMCTSConvAgent` 的默认 = 盘上 `ppomcts_conv_dense_agent.dat`
                的 32 通道）。
           台架原来对**所有**骨干一律取 64 ⇒ `--backbone-ppo-a=conv-dense
           --load=../../weights/ppomcts_conv_dense_agent.dat` 必然被形状指纹拒载
           （实测：网络 872,119 参数 vs 文件 698,794），而报错只说"参数形状不同"
           ⇒ 这就是 §12 的 R15。修法：ConvDense 且没显式给 `--expert-ppo-*` 时取
           **32**（`RL::PPO_CONV_CHANNELS` = 界面 `PPOMCTSConvAgent::CONV_CHANNELS`），
           而不是 64。
           ⚠ 注意：不能在台架里传 0 指望 `RL::PPO` 自己回落 —— `PPO` 的
             `expertHidden` 成员把 0 归一成 64，`makeMoeLayer` 的
             `ch = expertHidden>0 ? expertHidden : PPO_CONV_CHANNELS` 那个分支
             从 PPO 这条路**永远到不了**（只有 `PPOMCTSConvAgent` 走得到，因为它
             自己传 32）。所以这里必须**显式传 32**。
           ⚠ `ConvExperts`（`--backbone=conv`）**不动**：存量 `ppomcts_conv_agent.dat`
             与 T41 三份检查点都是 64 通道，改它会把 R16 的读数全部作废。
        */
        const bool convDenseBackbone = (bb == RL::PPO::Backbone::ConvDense);
        const int tokDim = (expertHidden > 0) ? expertHidden
                                              : (convDenseBackbone ? RL::PPO_CONV_CHANNELS : 64);
        if (convDenseBackbone && expertHidden <= 0) {
            std::printf("  [conv-dense] 通道数按与界面同一档取 %d (RL::PPO_CONV_CHANNELS); "
                        "要别的宽度用 --expert-ppo-*=N\n", RL::PPO_CONV_CHANNELS);
        }
        /*
           [2026-10 超参搜索] 头部瓶颈宽度: 0 = 不设置 = 默认 64 (行为与改动前逐位相同)。
           ⚠ 这两个数**都是权重形状的一部分** (`Tanh(STATE_DIM->h)` / `Softmax(h->8100)`),
           所以 `--load-*` 必须与训练时的宽度一致, 否则被 `Net::load` 的参数量守卫拒绝。
        */
        const int headDim = (headHidden > 0) ? headHidden : 64;
        /* [2026-10 第五轮] token 级 MoE 的旋钮只对 tok-moe 骨干生效 (显式设置则响亮失败) */
        if (bb != RL::PPO::Backbone::SeqTokenMoe && tokenMoe.given) {
            std::printf("[错误] --token-e/-k/-blocks 只对 --backbone-ppo-*=tok-moe 生效 "
                        "(当前 %s)\n", RL::PPO::backboneName(bb));
            std::exit(1);
        }
        /*
           [2026-11 O17/C4/C5] 三个开关只对共享口径有实际作用; 传错边就**响亮失败**,
           而不是让它静默变成一个 no-op —— "开关打错边、现象是没差别"正是这次
           1.00x 读数差点被误读的那条教训。
           ⚠ `hier/think` 改变参数与权重布局 ⇒ 开了的那一侧必须**单独重训**;
             `fuse` 只改运行期行为 (不改布局) ⇒ 同一份权重可以直接 A/B。
        */
        const bool isSharedBb = (bb == RL::PPO::Backbone::SeqTokenMoeShared);
        if ((fetchHier || fetchThink || fetchFuse) && !isSharedBb) {
            std::printf("[错误] --fuse-ppo/--hier-ppo/--think-ppo 只对 "
                        "--backbone-ppo-*=tok-moe-shared 生效 (当前 %s)\n",
                        RL::PPO::backboneName(bb));
            std::exit(1);
        }
        /*
           [2026-12] 循环深度的纪律 (见 Cfg 里 loopKPpoA/B 的说明): 只对 seq-loop 骨干
           生效; 该骨干上必须 >=1, 且**必须显式给** (不静默退化成 1 次应用, 否则读数
           会与 seq-plain 混在一起)。不传时取 A2 默认 2, 并打印出来。
        */
        if (bb != RL::PPO::Backbone::SeqLoop && loopGiven) {
            std::printf("[错误] --loop-k-ppo-* 只对 --backbone-ppo-*=seq-loop 生效 "
                        "(当前 %s)\n", RL::PPO::backboneName(bb));
            std::exit(1);
        }
        const int loopEff = (bb == RL::PPO::Backbone::SeqLoop) ? (loopGiven ? loopK : 2) : 0;
        if (bb == RL::PPO::Backbone::SeqLoop) {
            if (loopEff < 1) {
                std::printf("[错误] --loop-k-ppo-*=%d 必须 >= 1 (2 = A2 臂: 1 块应用 2 次)\n",
                            loopK);
                std::exit(1);
            }
            std::printf("[loop] 循环深度 loopK=%d (1 块应用 %d 次, 权重共享)%s\n",
                        loopEff, loopEff, loopGiven ? "" : " [默认 A2]");
        }
        /*
           [2026-12] `c_puct` 台架默认 **1.414 → 0.7**（= `PPOMCTSAgent` 构造默认 = 界面默认）：
           叶子值修成 `tanh(v_hand/2.0)` 之后 Q 的量级回到 ±1，探索项的相对强度变了。
           读数：等时 150 ms 配对 **c=0.7 对 1.414 = 81.2%（t=+3.42）**、c=2.5 对 1.414 = 25.0%、
           c=0.35/0.5 对 0.7 不显著 ⇒ 好区间 [0.35, 0.7]。见 `agent_strength_eval_2026_12.md` §10。
           ⚠ 复跑 2026-12 之前的读数要显式加 `--cpuct-ppo-a=1.414`。
        */
        ag.ppo.reset(new PPOMCTSAgent(c, headDim, 0.99f, 0.001f, 0.7f, tokDim, 0.1f, true, bb,
                                      0, true, 0, seqAdapt,
                                      tokenMoe.e, tokenMoe.k, tokenMoe.lastOnly, 0.0f,
                                      /*hierPolicy=*/isSharedBb && fetchHier,
                                      /*thinkingHead=*/isSharedBb && fetchThink,
                                      /*boundedCriticHead=*/false,
                                      /*loopK=*/loopEff,
                                      /*spatialAttn=*/spatialAttn));
        /*
           [2026-12] **策略目标分家** (评估见 chinesechess/docs/ppo_vs_distill_split_2026_12.md):
             * 默认 = `Distill` (监督蒸馏 `dL/dz = p − t`) ⇒ **与改动前逐位相同**;
             * `--objective-ppo-a=ppo` (或 -b) ⇒ 换成**真 PPO**: 只对实际走过的那一手
               定义 `rho = p(a)/p_old(a)`, 用 GAE 的优势套裁剪代理。
           ⚠ `label` 跟着变, 否则比分表上分不出"这批对局用的是哪个策略目标"。
        */
        if (objectivePpo == "ppo") {
            ag.ppo->ppo.policyObjective = RL::PPO::PolicyObjective::ClippedPpo;
            ag.ppo->ppo.ppoGaeLambda = gaeLambda;
        } else if (objectivePpo != "distill") {
            std::printf("[错误] 未知 --objective-ppo: %s (可选 distill | ppo)\n",
                        objectivePpo.c_str());
            std::exit(1);
        }
        ag.ppo->fuseLeafEval = (isSharedBb && fetchFuse);
        ag.headDimUsed = headDim;
        /*
           [2026-12-18 §T2/§T3] **训练口径的环境变量旋钮**（AWR β / 权重裁剪 /
           和棋稠密化 / fan backward）必须在这里也调一次：台架是**直接**
           `new PPOMCTSAgent(...)`，不走界面的 `makePpomctsVariant()` 工厂 ⇒ 只写在
           工厂里的话，调参那条路上环境变量是**哑的**（正是本工程反复栽的
           "旋钮打下去没反应"）。环境变量全空时这个函数一个字节都不改。
        */
        applyTjongTrainingEnv(ag.ppo.get());
        /*
           [2026-10] 序列专家的两个旋钮。**构造之后、载入权重之前**调用 —— 位置编码模式是
           权重文件自描述的一部分 (`SeqPosEnc::read` 会比对标记), 2d/rope 与 1d 的参数量也
           不同 (91,731 / 87,187 / 85,971), 所以顺序写反了会变成"权重与网不匹配":
           要么被守卫拒绝, 要么静默错位 (本工程被后者咬过多次)。
        */
        if (!posKey.empty()) {
            if (!ag.ppo->setExpertPosMode(posKey)) {
                std::printf("[错误] --pos-ppo=%s: 骨干 %s 不支持位置编码模式 "
                            "(只有 seq / conv-seq / seq-mlp / tok-moe 骨干支持)\n",
                            posKey.c_str(), RL::PPO::backboneName(bb));
                std::exit(1);
            }
        }
        if (dropoutP >= 0.0f) {
            if (!ag.ppo->setExpertDropout(dropoutP)) {
                std::printf("[错误] --dropout-ppo=%.3f: 骨干 %s 不支持专家 dropout "
                            "(只有 seq / conv-seq / seq-mlp / tok-moe 骨干支持)\n",
                            (double)dropoutP, RL::PPO::backboneName(bb));
                std::exit(1);
            }
        }
        ag.backboneName = RL::PPO::backboneName(bb);
        ag.label = std::string("PPO+MCTS/") + ag.backboneName;
        /* [2026-12] 标签跟着策略目标走 —— 否则比分表上分不出"这批对局用的是哪个", */
        if (objectivePpo == "ppo") {
            ag.label += "/真PPO(裁剪代理+GAE)";
        }
        /* [2026-12-20 R14] conv 系骨干的标签里写清**空间注意力开没开**（从网里读回来）：
           它是 +19 参数/专家的结构性差别，两臂的标签不带它就会在汇总里混成一条线。 */
        if (bb == RL::PPO::Backbone::ConvExperts || bb == RL::PPO::Backbone::ConvDense ||
            bb == RL::PPO::Backbone::ConvThenSeq) {
            ag.label += ag.ppo->spatialAttnInUse() ? "/attn=1" : "/attn=0";
        }
        if (bb == RL::PPO::Backbone::SeqLoop) {
            /* 标签里写清循环深度: 同一骨干的 K=1/2/4 是三种不同的算力/语义, 不看标签会混 */
            char lb[64];
            std::snprintf(lb, sizeof(lb), "/loopK=%d", loopEff);
            ag.label += lb;
        }
        if (bb == RL::PPO::Backbone::SeqExperts) {
            /* 标签里写**实际生效**的模式 (从网里读回来), 不是命令行的请求值 ——
               "设了却没生效"这类事故在本工程里出现过, 读回来才看得见。 */
            ag.label += "/pos=" + ag.ppo->posModeInUse();
            ag.posKeyUsed = ag.ppo->posModeInUse();
            ag.expertDropoutUsed = ag.ppo->expertDropoutInUse();
            ag.tokenDimUsed = tokDim;
        }
        if (bb == RL::PPO::Backbone::SeqThenMlpExperts) {
            /*
               [2026-10 第五轮] 新骨干的标签必须把"哪几段在变"写全, 否则 A/B 汇总里
               "seq-mlp" 与 "seq-mlp + 摘要适配" 会混成同一条线 —— 那正是要对照的两个臂。
            */
            ag.label += "/pos=" + ag.ppo->posModeInUse();
            ag.label += std::string("/adapt=") + (seqAdapt ? "1" : "0");
            ag.posKeyUsed = ag.ppo->posModeInUse();
            ag.expertDropoutUsed = ag.ppo->expertDropoutInUse();
            ag.tokenDimUsed = tokDim;
        }
        if (bb == RL::PPO::Backbone::SeqTokenMoe) {
            /* [2026-10 第五轮] token 级 MoE 的标签同样写全: E / K / 换了哪几层 block。
               "tok-moe E=4 K=2" 与 "tok-moe E=4 K=1" 是两臂, 混成一条线就没法归因。 */
            ag.label += "/pos=" + ag.ppo->posModeInUse();
            ag.label += "/tok=E" + std::to_string(tokenMoe.e)
                        + "K" + std::to_string(tokenMoe.k)
                        + (tokenMoe.lastOnly ? "L" : "A");
            ag.posKeyUsed = ag.ppo->posModeInUse();
            ag.expertDropoutUsed = ag.ppo->expertDropoutInUse();
            ag.tokenDimUsed = tokDim;
        }
        if (bb == RL::PPO::Backbone::SeqPlain) {
            /*
               [2026-10 第五轮 · 下一步实验] 单 trunk + 共享 FFN 的**对照臂**
               (与 tok-moe 只差 FFN: 算力相同、参数 1 份 vs E 份)。
               标签写 pos —— 它的权重同样是"位置编码自描述"的, 两臂 pos 不同比分就没有意义。
            */
            ag.label += "/pos=" + ag.ppo->posModeInUse();
            ag.posKeyUsed = ag.ppo->posModeInUse();
            ag.expertDropoutUsed = ag.ppo->expertDropoutInUse();
            ag.tokenDimUsed = tokDim;
        }
        break;
    }
    case Kind::MCTS:
        ag.mcts.reset(new MCTS(c, 1.414));
        ag.label = "MCTS";
        break;
    case Kind::AB:
        ag.ab.reset(new ABAgent(c, g_cfg.abDepth));
        ag.label = "AB";
        break;
    default:
        break;
    }
}

static bool loadWeights(Agent &ag, const std::string &prefix)
{
    if (prefix.empty()) { return true; }
    bool ok = true;
    if (ag.kind == Kind::SAC)     { ok = ag.sac->loadModel(prefix); }
    else if (ag.kind == Kind::PPO) { ok = ag.ppo->loadModel(prefix); }
    return ok;
}

static std::string saveWeights(Agent &ag, const std::string &prefix)
{
    if (prefix.empty()) { return "(未保存)"; }
    bool ok = true;
    if (ag.kind == Kind::SAC)      { ok = ag.sac->saveModel(prefix); }
    else if (ag.kind == Kind::PPO) { ok = ag.ppo->saveModel(prefix); }
    else                           { return "(不可训练: 无权重)"; }
    return ok ? "成功" : "**失败**";
}

static void parseArgs(int argc, char **argv)
{
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        auto val = [&](const char *key) -> const char* {
            const std::size_t n = std::strlen(key);
            if (std::strncmp(a, key, n) == 0 && a[n] == '=') { return a + n + 1; }
            return nullptr;
        };
        if (const char *v = val("--mode"))        { g_cfg.mode = v; }
        else if (const char *v = val("--a"))      { g_cfg.aName = v; }
        else if (const char *v = val("--b"))      { g_cfg.bName = v; }
        else if (const char *v = val("--games"))  { g_cfg.games = std::atoi(v); }
        else if (const char *v = val("--sims"))   { g_cfg.sims = std::atoi(v); }
    /* [2026-10 第五轮 · 下一步实验] 出招温度 (双方同参数; 见 G_cfg::temp 的注释) */
    else if (const char *v = val("--temp"))   { g_cfg.temp = (float)std::atof(v); }
        else if (const char *v = val("--plies"))  { g_cfg.maxPlies = std::atoi(v); }
        else if (const char *v = val("--min-decisive")) { g_cfg.minDecisive = std::atoi(v); }
        else if (const char *v = val("--opening")){ g_cfg.openingPlies = std::atoi(v); }
        else if (const char *v = val("--depth"))  { g_cfg.abDepth = std::atoi(v); }
        else if (const char *v = val("--backbone-sac")) { g_cfg.backboneSac = v; }
    /*
       [2026-11-23 ★修正] `--cot-ppo-a/-b` 取的是**档位号**, 不是布尔。
       原来这里写的是 `(std::atoi(v) != 0)` —— 于是 `--cot-ppo-a=2/3` 全被折叠成 1,
       而下面的装配 (`verifyPass = (cotA == 1 || cotA == 2)` / `candidateBand = (cotA == 1
       || cotA == 3)`) 又在按档位号判断 ⇒ **实测跑的是"全开", 日志里却记着我传的 2/3**。
       这正是本工程反复记的那一类事故: *读数说它没生效, 而口令打对了* —— 只是这次反了,
       口令被静默改写、日志跟着说谎 (2026-11-22 那几组"只复核/只候选带"的消融读数因此
       **全部作废**, 见 chinesechess/docs/agent_optimization_plan_2026_11.md §12)。
       现在改成原样接收并在 0..3 之外**响亮失败**。
    */
    else if (const char *v = val("--cot-ppo-a"))   { g_cfg.cotA = std::atoi(v); }
    else if (const char *v = val("--leaf-mate1-ppo-a")) { g_cfg.leafMate1A = std::atoi(v); }
    else if (const char *v = val("--leaf-mate1-ppo-b")) { g_cfg.leafMate1B = std::atoi(v); }
    else if (const char *v = val("--root-guard-ppo-a")) { g_cfg.rootGuardA = std::atoi(v); }
    else if (const char *v = val("--root-guard-ppo-b")) { g_cfg.rootGuardB = std::atoi(v); }
    else if (const char *v = val("--root-ab-verify-ppo-a")) { g_cfg.rootAbVerifyA = std::atoi(v); }
    else if (const char *v = val("--root-ab-verify-ppo-b")) { g_cfg.rootAbVerifyB = std::atoi(v); }
    else if (const char *v = val("--root-ab-depth-ppo-a")) { g_cfg.rootAbDepthA = std::atoi(v); }
    else if (const char *v = val("--root-ab-depth-ppo-b")) { g_cfg.rootAbDepthB = std::atoi(v); }
    else if (const char *v = val("--root-ab-margin-ppo-a")) { g_cfg.rootAbMarginA = std::atof(v); }
    else if (const char *v = val("--root-ab-margin-ppo-b")) { g_cfg.rootAbMarginB = std::atof(v); }
    else if (const char *v = val("--cot-band-ppo-a")) { g_cfg.cotBandA = std::atoi(v); }
    else if (const char *v = val("--cot-band-ppo-b")) { g_cfg.cotBandB = std::atoi(v); }
    else if (const char *v = val("--cot-verify-cands-ppo-a")) { g_cfg.cotVerifyCandsA = std::atoi(v); }
    else if (const char *v = val("--cot-verify-cands-ppo-b")) { g_cfg.cotVerifyCandsB = std::atoi(v); }
    else if (const char *v = val("--cot-verify-sims-ppo-a")) { g_cfg.cotVerifySimsA = std::atoi(v); }
    else if (const char *v = val("--cot-verify-sims-ppo-b")) { g_cfg.cotVerifySimsB = std::atoi(v); }
    /* [2026-12-25 P13-gap] PPO 的三个旋钮 (有效那一配 = searchq / 1.0 / 0) */
    else if (const char *v = val("--adv-source-ppo-a")) { g_cfg.advSourceA = v; }
    else if (const char *v = val("--adv-source-ppo-b")) { g_cfg.advSourceB = v; }
    else if (const char *v = val("--adv-beta-ppo-a")) { g_cfg.advBetaA = (float)std::atof(v); }
    else if (const char *v = val("--adv-beta-ppo-b")) { g_cfg.advBetaB = (float)std::atof(v); }
    else if (const char *v = val("--adv-drop-below-ppo-a")) { g_cfg.advDropA = (float)std::atof(v); }
    else if (const char *v = val("--adv-drop-below-ppo-b")) { g_cfg.advDropB = (float)std::atof(v); }
    else if (const char *v = val("--long-check")) { g_cfg.longCheck = std::atoi(v); }
    else if (const char *v = val("--cot-ppo-b"))   { g_cfg.cotB = std::atoi(v); }
    else if (const char *v = val("--budget-a"))    { g_cfg.budgetA = std::atof(v); }
    else if (const char *v = val("--budget-b"))    { g_cfg.budgetB = std::atof(v); }
    else if (const char *v = val("--sims-a"))      { g_cfg.simsA = std::atoi(v); }
    else if (const char *v = val("--sims-b"))      { g_cfg.simsB = std::atoi(v); }
    /*
       [2026-11 V2] 叶子价值的缩放系数 (逐侧)。默认 -1 = **不动** (与改版前逐位相同);
       给了就覆盖 `PPOMCTSAgent::leafValueScale`。用途见 ppomcts_agent.h 的那段说明:
       它是"训准的价值头为什么让棋变差"这条解释的**剂量-反应**判据。
    */
    else if (const char *v = val("--vscale-ppo-a")) { g_cfg.vscaleA = (float)std::atof(v); }
    else if (const char *v = val("--vscale-ppo-b")) { g_cfg.vscaleB = (float)std::atof(v); }
    else if (const char *v = val("--hand-blend-ppo-a")) { g_cfg.handBlendA = (float)std::atof(v); }
    else if (const char *v = val("--hand-blend-ppo-b")) { g_cfg.handBlendB = (float)std::atof(v); }
    else if (const char *v = val("--hand-k-ppo-a")) { g_cfg.handKA = (float)std::atof(v); }
    else if (const char *v = val("--hand-k-ppo-b")) { g_cfg.handKB = (float)std::atof(v); }
    else if (const char *v = val("--hand-pos-ppo-a")) { g_cfg.handPosA = std::atoi(v); }
    else if (const char *v = val("--hand-pos-ppo-b")) { g_cfg.handPosB = std::atoi(v); }
    else if (const char *v = val("--cpuct-ppo-a")) { g_cfg.cpuctPpoA = (float)std::atof(v); }
    else if (const char *v = val("--cpuct-ppo-b")) { g_cfg.cpuctPpoB = (float)std::atof(v); }
    else if (const char *v = val("--spatial-attn-ppo-a")) { g_cfg.spatialAttnA = std::atoi(v); }
    else if (const char *v = val("--spatial-attn-ppo-b")) { g_cfg.spatialAttnB = std::atoi(v); }
    else if (const char *v = val("--quiesce-ppo-a")) { g_cfg.quiesceA = std::atoi(v); }
    else if (const char *v = val("--quiesce-ppo-b")) { g_cfg.quiesceB = std::atoi(v); }
    else if (const char *v = val("--quiesce-decouple-ppo-a")) { g_cfg.quiesceDecoupleA = std::atoi(v); }
    else if (const char *v = val("--quiesce-decouple-ppo-b")) { g_cfg.quiesceDecoupleB = std::atoi(v); }
    else if (const char *v = val("--quiesce-cap-ppo-a")) { g_cfg.quiesceCapA = (float)std::atof(v); }
    else if (const char *v = val("--quiesce-cap-ppo-b")) { g_cfg.quiesceCapB = (float)std::atof(v); }
    else if (const char *v = val("--timebox-a")) { g_cfg.timeBoxA = (float)std::atof(v); }
    else if (const char *v = val("--timebox-b")) { g_cfg.timeBoxB = (float)std::atof(v); }
    else if (const char *v = val("--timebox-sims-cap")) { g_cfg.timeBoxSimsCap = std::atoi(v); }
    else if (const char *v = val("--root-pick-ppo-a")) { g_cfg.rootPickA = v; }
    else if (const char *v = val("--root-pick-ppo-b")) { g_cfg.rootPickB = v; }
    else if (const char *v = val("--root-pick-min-ppo-a")) { g_cfg.rootPickMinA = std::atoi(v); }
    else if (const char *v = val("--root-pick-min-ppo-b")) { g_cfg.rootPickMinB = std::atoi(v); }
        else if (const char *v = val("--fuse-ppo-a"))  { g_cfg.fuseA  = (std::atoi(v) != 0); }
    else if (const char *v = val("--fuse-ppo-b"))  { g_cfg.fuseB  = (std::atoi(v) != 0); }
    else if (const char *v = val("--hier-ppo-a"))  { g_cfg.hierA  = (std::atoi(v) != 0); }
    else if (const char *v = val("--hier-ppo-b"))  { g_cfg.hierB  = (std::atoi(v) != 0); }
    else if (const char *v = val("--think-ppo-a")) { g_cfg.thinkA = (std::atoi(v) != 0); }
    else if (const char *v = val("--think-ppo-b")) { g_cfg.thinkB = (std::atoi(v) != 0); }
    else if (const char *v = val("--backbone-ppo-a")) { g_cfg.backbonePpoA = v; }
        else if (const char *v = val("--backbone-ppo-b")) { g_cfg.backbonePpoB = v; }
    /* [2026-12] 策略目标逐侧独立: distill (默认) | ppo (真 PPO) + GAE 的 λ */
    else if (const char *v = val("--objective-ppo-a")) { g_cfg.objectivePpoA = v; }
    else if (const char *v = val("--objective-ppo-b")) { g_cfg.objectivePpoB = v; }
    else if (const char *v = val("--gae-lambda-a")) { g_cfg.gaeLambdaA = (float)std::atof(v); }
    else if (const char *v = val("--gae-lambda-b")) { g_cfg.gaeLambdaB = (float)std::atof(v); }
        /*
           [2026-10 第五轮] 每侧的 seq-mlp "摘要适配层"开关 (默认 1 = 设计形态;
           0 = 纯 seq -> MoE 对照臂)。
        */
        else if (const char *v = val("--seq-adapt-ppo-a")) { g_cfg.seqAdaptPpoA = (std::atoi(v) != 0); }
        else if (const char *v = val("--seq-adapt-ppo-b")) { g_cfg.seqAdaptPpoB = (std::atoi(v) != 0); }
        /*
           [2026-10 第五轮] token 级 MoE 的每侧旋钮 (见 Cfg 里 tokenEPpoA/B 的说明)。
           `--token-blocks-ppo-a/b` 取 "last" (默认, 只换最后一层) 或 "all" (每层都换)。
        */
        else if (const char *v = val("--token-e-ppo-a")) { g_cfg.tokenEPpoA = std::atoi(v); g_cfg.tokenGivenA = true; }
        else if (const char *v = val("--token-e-ppo-b")) { g_cfg.tokenEPpoB = std::atoi(v); g_cfg.tokenGivenB = true; }
        else if (const char *v = val("--token-k-ppo-a")) { g_cfg.tokenKPpoA = std::atoi(v); g_cfg.tokenGivenA = true; }
        else if (const char *v = val("--token-k-ppo-b")) { g_cfg.tokenKPpoB = std::atoi(v); g_cfg.tokenGivenB = true; }
        else if (const char *v = val("--token-blocks-ppo-a")) {
            g_cfg.tokenLastPpoA = (std::string(v) != "all");
            g_cfg.tokenGivenA = true;
        }
        else if (const char *v = val("--token-blocks-ppo-b")) {
            g_cfg.tokenLastPpoB = (std::string(v) != "all");
            g_cfg.tokenGivenB = true;
        }
        /* [2026-12] 每侧的循环深度 (只对 --backbone-ppo-*=seq-loop 生效) */
        else if (const char *v = val("--loop-k-ppo-a")) { g_cfg.loopKPpoA = std::atoi(v); g_cfg.loopGivenA = true; }
        else if (const char *v = val("--loop-k-ppo-b")) { g_cfg.loopKPpoB = std::atoi(v); g_cfg.loopGivenB = true; }
        /*
           [2026-10] 每侧的序列专家旋钮 (见 Cfg 里的说明)。`--expert-ppo-*` 与
           `train_bc --expert=` / `PPOMCTSAgent::expertHidden` 同一个口径 (token 宽度)。
        */
        else if (const char *v = val("--pos-ppo-a")) { g_cfg.posPpoA = v; }
        else if (const char *v = val("--pos-ppo-b")) { g_cfg.posPpoB = v; }
        else if (const char *v = val("--dropout-ppo-a")) { g_cfg.dropoutPpoA = (float)std::atof(v); }
        else if (const char *v = val("--dropout-ppo-b")) { g_cfg.dropoutPpoB = (float)std::atof(v); }
        else if (const char *v = val("--expert-ppo-a")) { g_cfg.expertPpoA = std::atoi(v); }
        else if (const char *v = val("--expert-ppo-b")) { g_cfg.expertPpoB = std::atoi(v); }
        /*
           [2026-10 超参搜索] 头部瓶颈宽度 (见 Cfg 里 hiddenPpoA/B 的说明)。0 = 默认 64。
        */
        else if (const char *v = val("--hidden-ppo-a")) { g_cfg.hiddenPpoA = std::atoi(v); }
        else if (const char *v = val("--hidden-ppo-b")) { g_cfg.hiddenPpoB = std::atoi(v); }
        else if (std::strcmp(a, "--paired-openings") == 0
                 || std::strcmp(a, "--paired-openings=1") == 0) { g_cfg.pairedOpenings = true; }
        else if (std::strcmp(a, "--seed-mcts-rng") == 0
                 || std::strcmp(a, "--seed-mcts-rng=1") == 0) { g_cfg.seedPlainRng = true; }
        /* [2026-12 P6] 退回"不播种 MCTS 的 std::rand()"（跨运行不可复现，会打印警告） */
        else if (std::strcmp(a, "--unseed-mcts-rng") == 0
                 || std::strcmp(a, "--seed-mcts-rng=0") == 0) { g_cfg.seedPlainRng = false; }
        /* [2026-11 R4] SPRT */
        else if (std::strcmp(a, "--sprt") == 0 || std::strncmp(a, "--sprt=", 7) == 0) {
            g_cfg.sprt = true;
            if (std::strncmp(a, "--sprt=", 7) == 0) { g_cfg.sprtP1 = (float)std::atof(a + 7); }
        }
        else if (const char *v = val("--sprt-p1")) { g_cfg.sprtP1 = (float)std::atof(v); }
        else if (const char *v = val("--sac-hidden"))   { g_cfg.sacHidden = std::atoi(v); }
        else if (const char *v = val("--sac-cpuct"))    { g_cfg.sacCpuct = (float)std::atof(v); }
        else if (const char *v = val("--sac-value-scale")) { g_cfg.sacValueScale = (float)std::atof(v); }
        else if (const char *v = val("--sac-clamp"))   { g_cfg.sacClampTarget = (float)std::atof(v); }
        else if (const char *v = val("--sac-huber"))   { g_cfg.sacHuber = (float)std::atof(v); }
        else if (const char *v = val("--sac-entropy-ratio")) { g_cfg.sacEntropyRatio = (float)std::atof(v); }
        else if (const char *v = val("--sac-alpha-lr")) { g_cfg.sacAlphaLr = (float)std::atof(v); }
        else if (const char *v = val("--sac-reset-interval")) { g_cfg.sacResetInterval = std::atoi(v); }
        else if (const char *v = val("--sac-reward-scale")) { g_cfg.sacRewardScale = (float)std::atof(v); }
        else if (std::strcmp(a, "--sac-legacy-hash") == 0) { g_cfg.sacLegacyHash = true; }
        else if (const char *v = val("--load-a")) { g_cfg.loadA = v; }
        else if (const char *v = val("--load-b")) { g_cfg.loadB = v; }
        else if (const char *v = val("--save-prefix")) { g_cfg.savePrefix = v; }
        else if (const char *v = val("--csv"))    { g_cfg.csvPath = v; }
        else if (const char *v = val("--games-csv")) { g_cfg.gamesCsvPath = v; }
        else if (const char *v = val("--probe-samples")) { g_cfg.probeSamples = std::atoi(v); }
        else if (const char *v = val("--seed"))   { g_cfg.seed = (unsigned)std::atoi(v); }
        else if (std::strcmp(a, "--verbose") == 0) { g_cfg.verbose = true; }
        else if (std::strcmp(a, "--quiet") == 0)   { g_cfg.quiet = true; }
        else {
            std::printf("[警告] 未知参数被忽略: %s\n", a);
        }
    }

    if (g_cfg.maxPlies < 2)  { g_cfg.maxPlies = 2; }
    if (g_cfg.sims < 1)      { g_cfg.sims = 1; }
    if (g_cfg.temp < 0.0f)   { g_cfg.temp = 0.0f; }   /* 负数没有意义; 0 = argmax */
    if (g_cfg.abDepth < 1)   { g_cfg.abDepth = 1; }
    if (g_cfg.games < 1)     { g_cfg.games = 1; }
    if (g_cfg.probeSamples < 1) { g_cfg.probeSamples = 1; }
    /*
       [2026-12-26 用户口径] **按骨干取 CoT 档位默认** —— 与界面口径对齐。
       界面里 token-MoE 那一支带思维链 (2026-12-26 起是**完整档** = 复核 + 候选带;
       见 chessboard_agentprofile.cpp 的 `cotProfileCompute`), 而台架原来 `--cot-ppo-a/-b`
       一律默认 0 ⇒ 同一支 agent 在台架上被当成"不带 CoT"测, 两边读数不可比。
       现在: **不给** `--cot-ppo-a/-b` 时按骨干取 (tok-moe / tok-moe-shared ⇒ 2 = 只复核),
       给了就照给的 (显式 `=0` 仍可关掉)。`-1` 是"没给"的哨兵。
       ⚠ 台架给 token-MoE 的默认是**实测档 (2)** 而不是界面的完整档 (1): 台架是"等预算
         比棋力"的地方, 而带宽轴已被量成 No-Go (ledger §11.5) ⇒ 不当默认;
         要完整档请显式 `--cot-ppo-a=1`。
    */
    {
        auto cotDefaultFor = [](const std::string &bb) -> int {
            return (bb == "tok-moe" || bb == "tok-moe-shared") ? 2 : 0;
        };
        if (g_cfg.cotA < 0) {
            g_cfg.cotA = cotDefaultFor(g_cfg.backbonePpoA);
            std::printf("  [CoT 默认] A 侧未给 --cot-ppo-a ⇒ 按骨干 %s 取 %d"
                        " (与界面口径对齐; 0=该骨干不带档位)\n",
                        g_cfg.backbonePpoA.c_str(), g_cfg.cotA);
        }
        if (g_cfg.cotB < 0) {
            g_cfg.cotB = cotDefaultFor(g_cfg.backbonePpoB);
            std::printf("  [CoT 默认] B 侧未给 --cot-ppo-b ⇒ 按骨干 %s 取 %d\n",
                        g_cfg.backbonePpoB.c_str(), g_cfg.cotB);
        }
    }
    if (g_cfg.mode == "match") {
        /* 交换先后手要求偶数局 */
        if (g_cfg.games % 2 != 0) { g_cfg.games++; }
    }
    /*
       mode 必须显式合法。这里踩过一次坑: 用**旧二进制**跑 `--mode=probe` 时, 旧版本
       既不认识这个模式、也不报错, 于是它静默地跑成了一场对局 —— 而报告里差点把
       那一场的"比分"当成探针读数。未知 mode 现在直接拒绝执行。
    */
    if (g_cfg.mode != "match" && g_cfg.mode != "train" && g_cfg.mode != "probe") {
        std::printf("[错误] 未知 --mode=%s (可选 match / train / probe)\n",
                    g_cfg.mode.c_str());
        std::exit(2);
    }
    /*
       [2026-11-23] CoT 档位号的**范围闸门** (与上面 mode 那条同一理由):
       0=关 1=全开 2=只复核 3=只候选带。超出范围就拒绝执行 —— 别让它静默跑成"全开"
       (那正是 2026-11-22 那批消融读数作废的原因, 见 §12)。
    */
    if (g_cfg.cotA < 0 || g_cfg.cotA > 3) {
        std::printf("[错误] --cot-ppo-a=%d 未知档位 (0=关 1=全开 2=只复核 3=只候选带)\n",
                    g_cfg.cotA);
        std::exit(2);
    }
    if (g_cfg.cotB < 0 || g_cfg.cotB > 3) {
        std::printf("[错误] --cot-ppo-b=%d 未知档位 (0=关 1=全开 2=只复核 3=只候选带)\n",
                    g_cfg.cotB);
        std::exit(2);
    }
}

} // namespace

/* ============================================================
 *  main
 * ============================================================ */
int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    parseArgs(argc, argv);
    RL::Random::setSeed(g_cfg.seed);
    /* [2026-12-19] std::rand() 那一支 (MCTS/AB 的 ties/随机开局) 也要由 --seed 派生,
       否则同一检查点跨进程不可复现 (docs §10.7)。 */
    RL::Random::setLegacySeed(g_cfg.seed);
    /*
       [2026-12-24 M4] 长将/长捉判负。默认关 ⇒ 与改动前的口径逐位相同;
       打开时**必须印出来** (下面那行), 否则"跑的是哪套规则"没有读数。
    */
    Chess::setLongCheckLoses(g_cfg.longCheck != 0);
    if (Chess::longCheckLoses()) {
        std::printf("[规则] **长将/长捉判负已打开** (M4): 重复局面若某一方全程在将军/追同一个子,\n"
                    "       则那一方判负 (不再判和)。⚠ 这改变了游戏本身 ⇒ 与历史读数不可比。\n");
    }

    Kind ka = Kind::NONE, kb = Kind::NONE;
    if (!parseKind(g_cfg.aName, ka) || !parseKind(g_cfg.bName, kb)) {
        std::printf("[错误] 未知 agent: --a=%s --b=%s (可选 sac/ppo/mcts/ab)\n",
                    g_cfg.aName.c_str(), g_cfg.bName.c_str());
        return 1;
    }

    /*
       所有 agent 必须绑定**同一个** Chess 对象 —— 也就是对局真正在走的那一个。
       这里踩过一次坑 (2026-09): 第一版让每个 agent 各持一个私有棋盘、对局再用第三个,
       结果是"第二个走子的那一方永远被判成走了非法走法" —— 因为轮到它时, 它读的是
       自己那个**还停在初始局面**的棋盘, 搜索出来的当然不是当前局面的合法走法。
       逐手串行调用时共用一个棋盘是安全的 (agent 只在调用期间持引用, 不缓存局面;
       搜索内部自己 moveForward/moveBack 成对撤销)。
    */
    Chess board;
    board.reset();

    const double tBuild0 = nowMs();
    Agent A, B;
    TokenMoeOpts tokA, tokB;
    tokA.e = g_cfg.tokenEPpoA; tokA.k = g_cfg.tokenKPpoA;
    tokA.lastOnly = g_cfg.tokenLastPpoA; tokA.given = g_cfg.tokenGivenA;
    tokB.e = g_cfg.tokenEPpoB; tokB.k = g_cfg.tokenKPpoB;
    tokB.lastOnly = g_cfg.tokenLastPpoB; tokB.given = g_cfg.tokenGivenB;
    buildAgent(A, ka, board, g_cfg.backbonePpoA,
               g_cfg.posPpoA, g_cfg.dropoutPpoA, g_cfg.expertPpoA, g_cfg.hiddenPpoA,
               g_cfg.seqAdaptPpoA, tokA, g_cfg.fuseA, g_cfg.hierA, g_cfg.thinkA,
               g_cfg.loopKPpoA, g_cfg.loopGivenA, g_cfg.spatialAttnA,
               g_cfg.objectivePpoA, g_cfg.gaeLambdaA);
    buildAgent(B, kb, board, g_cfg.backbonePpoB,
               g_cfg.posPpoB, g_cfg.dropoutPpoB, g_cfg.expertPpoB, g_cfg.hiddenPpoB,
               g_cfg.seqAdaptPpoB, tokB, g_cfg.fuseB, g_cfg.hierB, g_cfg.thinkB,
               g_cfg.loopKPpoB, g_cfg.loopGivenB, g_cfg.spatialAttnB,
               g_cfg.objectivePpoB, g_cfg.gaeLambdaB);
    /*
       [2026-11] 逐侧应用"第一档思维链档位"与逐侧模拟预算。
       档位只改决策路径 (复核 + 候选带宽), 不动权重 => 两侧共用一份权重时,
       这三行就是唯一的变量。关掉时字段都是默认值 => 与改动前逐位相同。
    */
    constexpr bool kCotVerify = true;    /* = chessboard.cpp 的 COT_VERIFY */
    constexpr int  kCotBand   = 4;       /* = chessboard.cpp 的 COT_CANDIDATE_BAND */
    /*
       [2026-12-24 S4 再扫] 候选带宽的 k 可以在命令行覆盖 (`--cot-band-ppo-a=K`) ——
       上面那个常量是**界面生产档**的口径, 扫 k=2/4/8 时不能为了量它去改界面档。
       0 / 没给 = 用 kCotBand。
    */
    const int bandK = (g_cfg.cotBandA > 0) ? g_cfg.cotBandA : kCotBand;
    const int bandKB = (g_cfg.cotBandB > 0) ? g_cfg.cotBandB : kCotBand;
    /*
       ================================================================
        [2026-12-25 P13-gap] **把 PPO 的三个旋钮也接到台架上**
       ================================================================
       为什么必须补这一处: 2026-12-24 的 P13 只切了 `train_ppo` 的默认
       (`--adv-source=searchq --adv-beta=1.0 --adv-drop-below=0` = 唯一有效那一配),
       而**台架的 `--mode=train` 是流水线 `tools/train_pipeline_tjong_*.ps1` 第 2 阶段的
       驱动入口** —— 那里原来只暴露了 `--objective-ppo-*` 与 `--gae-lambda-*`,
       三个旋钮保持在**库默认** (critic 基线 / 无 AWR 权重 / 不丢 A) = 控制臂那一配 (36.1%)。
       于是"`-Objective ppo` = 跑有效配置"这句话在流水线上是**不成立**的 (差 +5.7pp)。
       现在三个旋钮逐侧可设; 不给 = 库默认 (老行为逐位不变)。
       ⚠ 语义先校验再落: 不认识的 --adv-source 直接报错退出 (拒绝 > 静默退化)。
       ================================================================
    */
    for (int side = 0; side < 2; side++) {
        PPOMCTSAgent *p = (side == 0) ? A.ppo.get() : B.ppo.get();
        if (p == nullptr) { continue; }
        const std::string src = (side == 0) ? g_cfg.advSourceA : g_cfg.advSourceB;
        if (!src.empty()) {
            if (src == "searchq") { p->ppo.ppoAdvSource = 1; }
            else if (src == "critic") { p->ppo.ppoAdvSource = 0; }
            else {
                std::printf("[错误] --adv-source-ppo-%s=%s 不认识 (可选 critic | searchq)\n",
                            (side == 0) ? "a" : "b", src.c_str());
                return 2;
            }
        }
        const float beta = (side == 0) ? g_cfg.advBetaA : g_cfg.advBetaB;
        if (beta >= 0.0f) { p->ppo.ppoAdvBeta = beta; }
        const float drop = (side == 0) ? g_cfg.advDropA : g_cfg.advDropB;
        if (drop != -1.0e30f) {               /* -1e30 = 没设 (保持库默认 = 不丢) */
            p->ppo.ppoAdvDropBelow = drop;
        }
    }
    if (A.ppo) {
        A.ppo->verifyPass     = (g_cfg.cotA == 1 || g_cfg.cotA == 2) && kCotVerify;
        A.ppo->candidateBand  = (g_cfg.cotA == 1 || g_cfg.cotA == 3) ? bandK : 0;
        A.ppo->bandWarmupSims = 0;       /* = COT_BAND_WARMUP (自动档) */
        /* [2026-12-26] "更深的复核": 候选数与每候选模拟数 (不给 = 库默认, 逐位不变) */
        if (g_cfg.cotVerifyCandsA > 0) { A.ppo->verifyCands = g_cfg.cotVerifyCandsA; }
        if (g_cfg.cotVerifySimsA >= 0) { A.ppo->verifySims  = g_cfg.cotVerifySimsA; }
        /* [2026-12-24 P2] 两个"看不到吃子序列"的护栏 (默认关 ⇒ 逐位不变) */
        A.ppo->leafMate1       = (g_cfg.leafMate1A != 0);
        A.ppo->rootMate1Guard  = (g_cfg.rootGuardA != 0);
        /* [2026-12-24 S3] 根层 alpha-beta 复核 (默认关 ⇒ 逐位不变) */
        A.ppo->rootAbVerifyK      = g_cfg.rootAbVerifyA;
        A.ppo->rootAbVerifyDepth  = g_cfg.rootAbDepthA;
        A.ppo->rootAbVerifyMargin = (float)g_cfg.rootAbMarginA;
    }
    if (B.ppo) {
        B.ppo->leafMate1       = (g_cfg.leafMate1B != 0);
        B.ppo->rootMate1Guard  = (g_cfg.rootGuardB != 0);
        B.ppo->rootAbVerifyK      = g_cfg.rootAbVerifyB;
        B.ppo->rootAbVerifyDepth  = g_cfg.rootAbDepthB;
        B.ppo->rootAbVerifyMargin = (float)g_cfg.rootAbMarginB;
    }
    if (B.ppo) {
        B.ppo->verifyPass     = (g_cfg.cotB == 1 || g_cfg.cotB == 2) && kCotVerify;
        B.ppo->candidateBand  = (g_cfg.cotB == 1 || g_cfg.cotB == 3) ? bandKB : 0;
        B.ppo->bandWarmupSims = 0;
        if (g_cfg.cotVerifyCandsB > 0) { B.ppo->verifyCands = g_cfg.cotVerifyCandsB; }
        if (g_cfg.cotVerifySimsB >= 0) { B.ppo->verifySims  = g_cfg.cotVerifySimsB; }
    }
    /*
       [2026-12-26] 给了"更深的复核"旋钮却没开复核档 ⇒ **响亮失败**。
       不这样做的后果就是台账 §0.1 方法学第 7 条记的那类事故: 臂名写着"加深",
       实际跑的是关档, 两侧逐局相同, 结论变成"加深没用"。
    */
    if ((g_cfg.cotVerifyCandsA > 0 || g_cfg.cotVerifySimsA >= 0) &&
        !(g_cfg.cotA == 1 || g_cfg.cotA == 2)) {
        std::printf("[错误] 给了 --cot-verify-* 但 A 侧没开复核对 (--cot-ppo-a=%d 需为 1 或 2)\n",
                    g_cfg.cotA);
        return 2;
    }
    if ((g_cfg.cotVerifyCandsB > 0 || g_cfg.cotVerifySimsB >= 0) &&
        !(g_cfg.cotB == 1 || g_cfg.cotB == 2)) {
        std::printf("[错误] 给了 --cot-verify-* 但 B 侧没开复核对 (--cot-ppo-b=%d 需为 1 或 2)\n",
                    g_cfg.cotB);
        return 2;
    }
    A.simsOverride = g_cfg.simsA;
    B.simsOverride = g_cfg.simsB;
    /*
       [2026-11 V2] 叶子价值缩放: 只对 PPO 侧有意义。给到非 PPO 侧就**响亮失败** ——
       "旋钮打错边、现象是没差别"正是第一轮 1.00x 差点被误读的那条教训。
    */
    if (g_cfg.vscaleA >= 0.0f) {
        if (!A.ppo) {
            std::printf("[错误] --vscale-ppo-a 只对 PPO agent 有效 (A = %s)\n", A.label.c_str());
            std::exit(1);
        }
        A.ppo->leafValueScale = g_cfg.vscaleA;
    }
    if (g_cfg.vscaleB >= 0.0f) {
        if (!B.ppo) {
            std::printf("[错误] --vscale-ppo-b 只对 PPO agent 有效 (B = %s)\n", B.label.c_str());
            std::exit(1);
        }
        B.ppo->leafValueScale = g_cfg.vscaleB;
    }
    if (g_cfg.vscaleA >= 0.0f || g_cfg.vscaleB >= 0.0f) {
        std::printf("  [叶子价值] A: scale=%.3f | B: scale=%.3f  (只缩网络给出的 V, 不缩终局 ±1)\n",
                    (double)((g_cfg.vscaleA >= 0.0f) ? g_cfg.vscaleA : 1.0f),
                    (double)((g_cfg.vscaleB >= 0.0f) ? g_cfg.vscaleB : 1.0f));
    }
    /*
       [2026-12 棋力评估] 手工评估混进叶子值 (EVAB 式 blend)。同样**只对 PPO 侧**有意义,
       给到非 PPO 侧就响亮失败。默认 (不传) 一个字节都不动: `leafHandBlend` 默认 0。
       读数与用法: chinesechess/docs/agent_strength_eval_2026_12.md §6 候选 1。
    */
    if (g_cfg.handBlendA >= 0.0f) {
        if (!A.ppo) {
            std::printf("[错误] --hand-blend-ppo-a 只对 PPO agent 有效 (A = %s)\n", A.label.c_str());
            std::exit(1);
        }
        A.ppo->leafHandBlend = g_cfg.handBlendA;
        if (g_cfg.handKA > 0.0f) { A.ppo->leafHandK = g_cfg.handKA; A.ppo->leafHandKAuto = false; }
    }
    if (g_cfg.handBlendB >= 0.0f) {
        if (!B.ppo) {
            std::printf("[错误] --hand-blend-ppo-b 只对 PPO agent 有效 (B = %s)\n", B.label.c_str());
            std::exit(1);
        }
        B.ppo->leafHandBlend = g_cfg.handBlendB;
        if (g_cfg.handKB > 0.0f) { B.ppo->leafHandK = g_cfg.handKB; B.ppo->leafHandKAuto = false; }
    }
    /*
       [2026-12] `--hand-pos-ppo-a/b=0|1`（叶子手工评估用 `evaluatePositional()` 还是
       `evaluate()`）**刻意不套在上面的 b 判断里** —— 它是独立旋钮，不传就一个字节不动。
    */
    if (g_cfg.handPosA >= 0) {
        if (!A.ppo) {
            std::printf("[错误] --hand-pos-ppo-a 只对 PPO agent 有效 (A = %s)\n", A.label.c_str());
            std::exit(1);
        }
        A.ppo->leafHandPositional = (g_cfg.handPosA != 0);
        std::printf("  [手工评估来源] A: %s\n", A.ppo->leafHandPositional
                                                ? "evaluatePositional() (材质+PST+局面项)"
                                                : "evaluate() (材质+PST)");
    }
    if (g_cfg.handPosB >= 0) {
        if (!B.ppo) {
            std::printf("[错误] --hand-pos-ppo-b 只对 PPO agent 有效 (B = %s)\n", B.label.c_str());
            std::exit(1);
        }
        B.ppo->leafHandPositional = (g_cfg.handPosB != 0);
        std::printf("  [手工评估来源] B: %s\n", B.ppo->leafHandPositional
                                                ? "evaluatePositional() (材质+PST+局面项)"
                                                : "evaluate() (材质+PST)");
    }
    /*
       [2026-12-20 R4] **不管有没有传 `--hand-blend-*`，只要有一侧是 PPO 就印这一行。**
       为什么: `leafHandBlend` 的**类默认是 0**（critic 叶子），而界面/生产是 **1.0**
       （纯手工评估）⇒ 台架"不传参数"跑出来的比分属于**另一套口径**。
       §11.9 就栽在这里：一批 40 局读数一直在 b=0 下测，却被当成了界面口径。
       类默认**不动**（默认路径逐位不变，规则 9 的纪律），改的是"沉默": 口径必须看得见，
       而且 b<1.0 时直接明说"这一场不是界面口径"。
    */
    if (A.ppo != nullptr || B.ppo != nullptr) {
        /*
           ⚠ K 的默认值**从 agent 对象里读**，不在打印里写常数：这段原先写死 400.0f，
           而真默认后来被修正成 2.0（量纲差约 200 倍，见 ppomcts_agent.h 的 [2026-12 修正]）
           ⇒ 打印与实现会不一致。读数打印必须取实现自己的值（规则 5 的近亲）。
           非 PPO 侧（mcts/ab/sac）没有这两个成员 ⇒ 打 "(非 PPO 侧)"，不要印一个假的 0.00。
        */
        char sa[96];
        char sb[96];
        if (A.ppo) {
            std::snprintf(sa, sizeof(sa), "b=%.3f K=%.2f%s",
                          (double)A.ppo->leafHandBlend, (double)A.ppo->leafHandK,
                          A.ppo->leafHandKAuto ? " [自动 K]" : "");
        } else {
            std::snprintf(sa, sizeof(sa), "(非 PPO 侧, 不适用)");
        }
        if (B.ppo) {
            std::snprintf(sb, sizeof(sb), "b=%.3f K=%.2f%s",
                          (double)B.ppo->leafHandBlend, (double)B.ppo->leafHandK,
                          B.ppo->leafHandKAuto ? " [自动 K]" : "");
        } else {
            std::snprintf(sb, sizeof(sb), "(非 PPO 侧, 不适用)");
        }
        std::printf("  [手工评估混入] A: %s | B: %s"
                    "  (v = (1-b)·V_nn + b·tanh(v_hand/K); b=0 = 类默认/critic 叶子;"
                    " K 的单位 = evaluate() 的子力单位, 默认 2.0)\n", sa, sb);
        const bool aOff = (A.ppo != nullptr && A.ppo->leafHandBlend < 1.0f);
        const bool bOff = (B.ppo != nullptr && B.ppo->leafHandBlend < 1.0f);
        if (aOff || bOff) {
            std::printf("  ⚠ 至少一侧 b < 1.0 ⇒ 这一场**不是界面口径**（界面/生产是 b=1.0 纯手工评估，"
                        "见 docs/agent_strength_fixes_2026_12.md §0 第 14 条）。"
                        "要界面口径就显式给 --hand-blend-ppo-a/b=1.0\n");
        }
    }
    /*
       [2026-12-20 Q1] 叶子静态搜索深度（`--quiesce-ppo-a/b=N`，默认不传 = 0 = 关）。
       传了就印出**实际生效**的值（从 agent 对象读），并且只在 b≥1（手工评估叶子）时有意义。
    */
    if (g_cfg.quiesceA >= 0 || g_cfg.quiesceB >= 0) {
        if (g_cfg.quiesceA >= 0 && !A.ppo) {
            std::printf("[错误] --quiesce-ppo-a 只对 PPO agent 有效 (A = %s)\n", A.label.c_str());
            std::exit(1);
        }
        if (g_cfg.quiesceB >= 0 && !B.ppo) {
            std::printf("[错误] --quiesce-ppo-b 只对 PPO agent 有效 (B = %s)\n", B.label.c_str());
            std::exit(1);
        }
        if (g_cfg.quiesceA >= 0) { A.ppo->leafQuiesce = g_cfg.quiesceA; }
        if (g_cfg.quiesceB >= 0) { B.ppo->leafQuiesce = g_cfg.quiesceB; }
        std::printf("  [叶子静态搜索] A: depth=%d | B: depth=%d  (0 = 关/静态分；1 = 一层吃子；"
                    "只对 b≥1 的手工评估叶子有意义)\n",
                    A.ppo ? A.ppo->leafQuiesce : 0, B.ppo ? B.ppo->leafQuiesce : 0);
    }
    /* [2026-12-21 Q1-b] 两个修正项：逐侧覆盖并打印（只在给了的时候印） */
    if (g_cfg.quiesceDecoupleA >= 0 && A.ppo) {
        A.ppo->leafQuiesceDecoupled = (g_cfg.quiesceDecoupleA != 0);
    }
    if (g_cfg.quiesceDecoupleB >= 0 && B.ppo) {
        B.ppo->leafQuiesceDecoupled = (g_cfg.quiesceDecoupleB != 0);
    }
    if (g_cfg.quiesceCapA >= 0.0f && A.ppo) { A.ppo->leafQuiesceCap = g_cfg.quiesceCapA; }
    if (g_cfg.quiesceCapB >= 0.0f && B.ppo) { B.ppo->leafQuiesceCap = g_cfg.quiesceCapB; }
    if (g_cfg.quiesceDecoupleA >= 0 || g_cfg.quiesceDecoupleB >= 0 ||
        g_cfg.quiesceCapA >= 0.0f || g_cfg.quiesceCapB >= 0.0f) {
        std::printf("  [静态搜索修正] A: 解耦=%d 夹紧=%.2f | B: 解耦=%d 夹紧=%.2f "
                    "(解耦 = 吃子搜索内部只用材质+PST；夹紧 = 吃子增量上限，0 = 不夹)\n",
                    A.ppo ? (int)A.ppo->leafQuiesceDecoupled : 0,
                    A.ppo ? (double)A.ppo->leafQuiesceCap : 0.0,
                    B.ppo ? (int)B.ppo->leafQuiesceDecoupled : 0,
                    B.ppo ? (double)B.ppo->leafQuiesceCap : 0.0);
    }
    /*
       [2026-12] 逐侧 PUCT 常数（必须放在 `--budget` 之前 —— 它改变每步成本结构，
       标定必须在最终配置上做，这条顺序上的教训见 §2.5.1 病灶 1）。
    */
    if (g_cfg.cpuctPpoA >= 0.0f) {
        if (!A.ppo) {
            std::printf("[错误] --cpuct-ppo-a 只对 PPO agent 有效 (A = %s)\n", A.label.c_str());
            std::exit(1);
        }
        A.ppo->c_puct = g_cfg.cpuctPpoA;
    }
    if (g_cfg.cpuctPpoB >= 0.0f) {
        if (!B.ppo) {
            std::printf("[错误] --cpuct-ppo-b 只对 PPO agent 有效 (B = %s)\n", B.label.c_str());
            std::exit(1);
        }
        B.ppo->c_puct = g_cfg.cpuctPpoB;
    }
    if (g_cfg.cpuctPpoA >= 0.0f || g_cfg.cpuctPpoB >= 0.0f) {
        std::printf("  [PUCT] A: c=%.3f | B: c=%.3f  (默认 1.414; 探索项 c·P·√N/(1+n))\n",
                    (double)((g_cfg.cpuctPpoA >= 0.0f) ? g_cfg.cpuctPpoA : 1.414f),
                    (double)((g_cfg.cpuctPpoB >= 0.0f) ? g_cfg.cpuctPpoB : 1.414f));
    }
    /*
       [2026-12-20 R14] 空间注意力的**实际生效值**（从建好的网读回来）。
       只在 conv 系骨干上才有意义；只要任一侧是 conv，就把两侧都打出来 ——
       "一开一关能不能共存"这件事必须能在报告里直接看到，而不是靠猜。
    */
    {
        const auto isConvBackbone = [](const std::string &bb) {
            return bb == "conv" || bb == "conv-dense" || bb == "conv-seq";
        };
        if (isConvBackbone(g_cfg.backbonePpoA) || isConvBackbone(g_cfg.backbonePpoB)) {
            std::printf("  [空间注意力] A: %s | B: %s  (来源: per-agent 构造参数 = "
                        "--spatial-attn-ppo-a=%d / -b=%d; -1 = 沿用 CHESS_CONV_SPATIAL_ATTN=%s)\n",
                        (A.ppo && A.ppo->spatialAttnInUse()) ? "开" : "关",
                        (B.ppo && B.ppo->spatialAttnInUse()) ? "开" : "关",
                        g_cfg.spatialAttnA, g_cfg.spatialAttnB,
                        RL::convSpatialAttnFromEnv() ? "1" : "0/未设");
        }
    }
    /*
       [2026-12 P2 收尾] **时间闸**：与 `--budget` 互斥（都设时以 timebox 为准）。
       设了 timebox 就把该侧的 sims 抬到上限（到时间自然停），并在报告里把
       "请求值 / 实际跑了多少次" 分开打印（`lastUsedSims` vs 入参）。
    */
    auto applyTimeBox = [&](Agent &ag, float ms, const char *tag) {
        if (ms <= 0.0f) { return; }
        ag.timeBoxMs = ms;
        if (ag.ppo != nullptr) { ag.ppo->timeBudgetMs = ms; }
        else if (ag.mcts != nullptr) { ag.mcts->timeBudgetMs = ms; }
        else {
            std::printf("[错误] --timebox-%s 只对 PPO / mcts 侧有效 (该侧 = %s)\n",
                        tag, ag.label.c_str());
            std::exit(1);
        }
        ag.simsOverride = g_cfg.timeBoxSimsCap;
        std::printf("  [时间闸] %s: %.1f ms/步（上限 %d 次模拟；实际模拟数随局面浮动）\n",
                    tag, (double)ms, g_cfg.timeBoxSimsCap);
    };
    applyTimeBox(A, g_cfg.timeBoxA, "a");
    applyTimeBox(B, g_cfg.timeBoxB, "b");
    /*
       [2026-12 P4-T2] 根选点口径（必须在 --budget 之前，理由同别的选项）
    */
    auto applyRootPick = [](Agent &ag, const std::string &mode, int minV, const char *tag) {
        if (mode.empty()) { return; }
        if (ag.ppo == nullptr) {
            std::printf("[错误] --root-pick-ppo-%s 只对 PPO 侧有效 (该侧 = %s)\n",
                        tag, ag.label.c_str());
            std::exit(1);
        }
        if (mode == "visits") { ag.ppo->rootPick = PPOMCTSAgent::RootPick::Visits; }
        else if (mode == "q") { ag.ppo->rootPick = PPOMCTSAgent::RootPick::Q; }
        else if (mode == "qmin") {
            ag.ppo->rootPick = PPOMCTSAgent::RootPick::QMinN;
            ag.ppo->rootPickMinVisits = (minV > 0) ? minV : 3;
        } else {
            std::printf("[错误] --root-pick-ppo-%s=%s 不认识 (可选 visits|q|qmin)\n",
                        tag, mode.c_str());
            std::exit(1);
        }
        std::printf("  [根选点] %s: %s (minVisits=%d)\n", tag, mode.c_str(),
                    ag.ppo->rootPickMinVisits);
    };
    applyRootPick(A, g_cfg.rootPickA, g_cfg.rootPickMinA, "a");
    applyRootPick(B, g_cfg.rootPickB, g_cfg.rootPickMinB, "b");
    if ((g_cfg.timeBoxA > 0.0f || g_cfg.timeBoxB > 0.0f) &&
        (g_cfg.budgetA > 0.0 || g_cfg.budgetB > 0.0)) {
        std::printf("  [警告] --timebox 与 --budget 同时给了 ⇒ **以 timebox 为准**"
                    "（--budget 的标定会被 timebox 的 sims 上限覆盖）\n");
    }
    /*
       [2026-12 棋力评估] **等时对局**：`--budget-a/--budget-b=MS` 把"每步想花多少毫秒"
       换算成"这一步能做多少次模拟"。为什么要它：
         * 单次模拟的代价在不同骨干之间差 40×（MlpExpert 0.10 ms vs TB 4.5 ms，
           见 bench_ppo_backbone_tb），所以"等模拟数"和"等时间"是两个完全不同的问题；
         * 界面按固定 sims 跑（PPO_SIMS=1600），而人类感知的是**每步多久**；
         * 本工程唯一测出过棋力的杠杆是模拟次数 ⇒ 要把"时间预算"变成"模拟数"再比。
       做法（**P2 之后**：三点最小二乘 + 热测法定点迭代）：
         t(s) = 固定开销 + ms/模拟 · s   （同一局面测 8 / 40 / 80 三次模拟）
         sims = clamp(round((budget − 固定开销) / ms/模拟), 8, 20000)
         再用"连续走 4 步的平均耗时"按比例修正，直到 |t − budget| ≤ 12%。
       ⚠ **位置很关键**：必须放在 vscale / hand-blend **之后** —— 第一版放在它们之前，
       实测（`--hand-blend-ppo-a=1.0 --budget-a=150`）标定跑的是 b=0 的口径（每步还要
       一次 critic 前向），给出 2.55 ms/模拟 ⇒ 59 模拟/步，而真实对局（b=1.0 短路了
       critic 前向）只花 **22.8 ms/步**，对手 mcts 却是 150 ms/步 —— "等时"差 6.6×。
       不传则完全不动（`simsOverride` 仍取 `--sims-a/--sims-b`/`--sims`）。
    */
    if (g_cfg.budgetA > 0 || g_cfg.budgetB > 0) {
        auto derive = [&board](Agent &ag, double budgetMs, const char *tag) {
            const BudgetCalib cb = calibrateBudget(ag, board, budgetMs);
            ag.simsOverride = cb.sims;
            std::printf("  [等时预算] %s: 预算 %.1f ms/步 | 三点标定 "
                        "t(8)=%.2f t(40)=%.2f t(80)=%.2f ms "
                        "=> 斜率 %.4f ms/模拟 + **固定 %.2f ms/步** (%s)\n",
                        tag, budgetMs, cb.tLo, cb.tMid, cb.tHi,
                        cb.perSim, cb.fixedMs,
                        cb.fitted ? "三点最小二乘" : "拟合失败, 退回 t(hi)/hi");
            std::printf("             定点迭代 %d 轮:", cb.iters);
            for (int i = 0; i < cb.iters && i < 8; ++i) {
                std::printf(" [s=%d ⇒ %.1f ms]", cb.traceS[i], cb.traceT[i]);
            }
            std::printf("  => **%d 次模拟/步**（%s%s）| 换局面复测上界 %.1f ms/步\n",
                        cb.sims,
                        cb.interpolated ? "夹逼插值(保守 0.9)" : "已测点里 t≤预算的最大 s",
                        cb.shrunkAgain ? " + 复测后按比例再收一次" : "",
                        cb.tConfirm);
            return cb;
        };
        /* [2026-12] 该侧已给时间闸 ⇒ 不再标定（timebox 才是真的等时；两者都设会互相打架） */
        if (g_cfg.budgetA > 0 && g_cfg.timeBoxA <= 0.0f) { derive(A, g_cfg.budgetA, "A"); }
        if (g_cfg.budgetB > 0 && g_cfg.timeBoxB <= 0.0f) { derive(B, g_cfg.budgetB, "B"); }
    }
    if (g_cfg.cotA || g_cfg.cotB || g_cfg.simsA > 0 || g_cfg.simsB > 0) {
        std::printf("  [CoT] A: cot=%d sims=%d | B: cot=%d sims=%d  (逐侧覆盖; 0 = 用 --sims)\n",
                    g_cfg.cotA, g_cfg.simsA, g_cfg.cotB, g_cfg.simsB);
        /*
           [2026-12-26] **等总模拟的账**必须印出来: 复核对会把 候选数×每候选模拟 的
           模拟**额外**花在定招附近 ⇒ 两侧"输入 sims 相同"不等于"总模拟相同"。
           不印这笔账, 一次"只复核 vs 关"的对比实际比的是 1920 vs 1600 次模拟。
        */
        {
            auto verifySums = [&](const char *side, int cot, int simsIn, int candsIn, int vSimsIn) {
                const int mainSims = (simsIn > 0) ? simsIn : g_cfg.sims;
                int vSims = vSimsIn;
                if (vSims < 0) {                  /* 库默认 = 自动: sims/8, 夹 [8,256] */
                    vSims = mainSims / 8;
                    if (vSims < 8) { vSims = 8; }
                    if (vSims > 256) { vSims = 256; }
                }
                const int cands = (candsIn > 0) ? candsIn : 2;
                const bool on = (cot == 1 || cot == 2);
                std::printf("  [CoT 预算] %s: 主搜索 %d + 复核%s %d 候选 x %d = 总 %.0f (模拟/步的上界)\n",
                            side, mainSims, on ? "" : "(关)", on ? cands : 0, on ? vSims : 0,
                            (double)(mainSims + (on ? cands * vSims : 0)));
            };
            verifySums("A", g_cfg.cotA, g_cfg.simsA, g_cfg.cotVerifyCandsA, g_cfg.cotVerifySimsA);
            verifySums("B", g_cfg.cotB, g_cfg.simsB, g_cfg.cotVerifyCandsB, g_cfg.cotVerifySimsB);
        }
        /*
           [2026-11-23] **预算漏传的响亮警告**。
           事故现场: 重跑"只复核"那一臂时只写了 `--sims-a=1280` 而漏了 `--sims-b=800`,
           于是锚点侧 B 回落到默认 `--sims=64` ⇒ 那一场打出 **85.0%** (70 胜 0 负 30 和),
           看上去像"这一个机制让棋力暴涨", 其实是**对手被换成了 1/12 预算的 MCTS**。
           回显里 `B: cot=0 sims=0` 是唯一线索, 而它太容易被略读过去。
           所以这里显式把"B 会用 --sims 的默认值"喊出来 —— 只要一侧设了预算而另一侧没设。
        */
        if (g_cfg.simsA > 0 && g_cfg.simsB == 0) {
            std::printf("  [警告] 只给了 --sims-a, **B 会用 --sims=%d** (基准协议通常是 --sims-b=800);\n"
                        "         这一场的比分只在这个预算下成立, 不要拿去和 800 锚点的历史读数比。\n",
                        g_cfg.sims);
        }
        if (g_cfg.simsB > 0 && g_cfg.simsA == 0) {
            std::printf("  [警告] 只给了 --sims-b, **A 会用 --sims=%d** (对照臂的预算可能不是你要的)\n",
                        g_cfg.sims);
        }
    }
    const double tBuild1 = nowMs();

    /*
       [2026-10] 固定开局集 (opt-in): 预生成, 于是**每一局的开局与 agent 的随机流无关**。
       必须在建 agent **之后**做 (它只用局部 RNG, 与 agent 无关, 但把顺序写在这里
       可以保证"开局集在任何一次 agent 随机数消耗之前就已经定下来了")。
    */
    if (g_cfg.pairedOpenings && g_cfg.mode == "match") {
        Chess scratch;
        scratch.reset();
        /*
           开局数 = 局数的一半 (向上取整): 第 2j 与第 2j+1 局**共用第 j 个开局**,
           而这两局正好是 A 执红 / A 执黑 —— 与 bench_anchor 的配对口径一致
           (中国象棋先手优势大, 一个开局只下一次等于在测"谁执红")。
        */
        if (!makeOpenings(scratch, (g_cfg.games + 1) / 2, g_cfg.openingPlies, g_cfg.seed,
                          g_cfg.book, g_cfg.bookFnv)) {
            std::printf("VERDICT: FAIL (开局集生成失败)\n");
            return 1;
        }
    }
    /*
       MCTS 基线的 `std::rand()`: 构造函数里 `srand(time(nullptr))` 只播一次/进程,
       所以**在它之后**再播一次才能覆盖掉时间种子 (顺序反了会被构造函数覆盖)。
       只影响走 `std::rand()` 的 agent (MCTS 的 rollout), 对 PPO/AB 无影响。
    */
    if (g_cfg.seedPlainRng) { std::srand(g_cfg.seed); }

    if (!g_cfg.quiet) {
        std::printf("=== bench_agent_arena: %s  vs  %s ===\n", A.label.c_str(), B.label.c_str());
        std::printf("模式    : %s\n", g_cfg.mode.c_str());
        std::printf("协议    : %s=%d 局 | 每步模拟 %d | 每局上限 %d 手 | 随机开局 %d 步 | seed=%u\n",
                    (g_cfg.mode == "match") ? "对局" : "自对弈/agent",
                    g_cfg.games, g_cfg.sims, g_cfg.maxPlies, g_cfg.openingPlies, g_cfg.seed);
        /* [2026-10 第五轮 · 下一步实验] 温度写进协议行 (否则"带不带温度"只能回看命令行) */
        if (g_cfg.temp > 0.0f) {
            std::printf("出招温度: %.3f (**双方同参数**: 从访问分布抽样, 用来打散重复和棋;\n"
                        "          它与训练/权重无关, 只改评估装置的方差与胜负率)\n",
                        (double)g_cfg.temp);
        }
        if (A.paramCount() > 0) {
            std::printf("A 结构  : %s  可训练参数=%lld\n", A.label.c_str(), A.paramCount());
        }
        if (B.paramCount() > 0) {
            std::printf("B 结构  : %s  可训练参数=%lld\n", B.label.c_str(), B.paramCount());
        }
        /* [2026-10] 序列骨干的"实际生效"读数: 位置编码 / token 宽度 / dropout */
        if (!A.posKeyUsed.empty()) {
            std::printf("A 序列  : 位置编码=%s  token宽度=%d  dropout=%.3f  头部瓶颈=%d\n",
                        A.posKeyUsed.c_str(), A.tokenDimUsed, (double)A.expertDropoutUsed,
                        A.headDimUsed);
        }
        if (!B.posKeyUsed.empty()) {
            std::printf("B 序列  : 位置编码=%s  token宽度=%d  dropout=%.3f  头部瓶颈=%d\n",
                        B.posKeyUsed.c_str(), B.tokenDimUsed, (double)B.expertDropoutUsed,
                        B.headDimUsed);
        }
        std::printf("构建耗时: %.2f s\n", (tBuild1 - tBuild0) / 1000.0);
        if (!g_cfg.book.empty()) {
            std::printf("开局集  : %d 个 x %d 手 (局部 RNG, 与 agent 随机流无关; 每个开局下 2 局换先手) "
                        "| 指纹 %016llX\n",
                        (int)g_cfg.book.size(), g_cfg.openingPlies, g_cfg.bookFnv);
            std::printf("          (指纹变了 = 开局集变了, 两次运行**不可比**)\n");
        }
        if (g_cfg.seedPlainRng) {
            std::printf("基线 RNG: std::srand(%u) (MCTS rollout 显式播种 => 可复现; 默认口径)\n",
                        g_cfg.seed);
        } else {
            std::printf("基线 RNG: **未播种** (MCTS rollout 用 time(nullptr) ⇒ "
                        "**同一条命令跨运行不可复现**, 实测能差 18.8%% vs 31.2%%;\n"
                        "          去掉 --unseed-mcts-rng 即恢复默认的可复现口径)\n");
        }
        std::printf("\n");
    }

    /* ============================================================
     *  train 模式: 两个 agent 各自自对弈
     * ============================================================ */
    if (g_cfg.mode == "train") {
        if (!A.trainable() || !B.trainable()) {
            std::printf("[错误] train 模式要求 --a/--b 都是可训练 agent (sac/ppo)\n");
            return 1;
        }
        const int half = g_cfg.games;
        double aTrainSec = 0.0, bTrainSec = 0.0;

        /*
           **必须按 Kind 分派** —— 这里踩过一次坑 (2026-09): 第一版无条件写
           `A.sac->trainSelfPlay(...)`, 于是 `--a=ppo` 时 A.sac 是 nullptr (Agent 包装里
           只有一个指针非空), 直接访问违例 0xC0000005, 而且崩在**训练第一行之前**,
           看起来像"PPO 训练崩了"。教训与"逐手合法性校验"同类: 包装层必须按 kind 分派,
           不能假设某个成员一定有效。
        */
        auto trainOne = [&](Agent &ag, const char *tag, double &secs) {
            const double t0 = nowMs();
            std::fprintf(stderr, "[arena] %s (%s) trainSelfPlay 开始: games=%d sims=%d\n",
                         tag, ag.label.c_str(), half, g_cfg.sims);
            std::fflush(stderr);
            tracef("[trace] %s (%s) 开始 games=%d sims=%d plies=%d\n",
                   tag, ag.label.c_str(), half, g_cfg.sims, g_cfg.maxPlies);
            if (ag.kind == Kind::SAC) {
                ag.sac->trainSelfPlay(half, g_cfg.sims, g_cfg.maxPlies,
                                      false /* verbose */, 1.0f, 0.25f, 4);
            } else {
                ag.ppo->trainSelfPlay(half, g_cfg.sims, g_cfg.maxPlies,
                                      false /* verbose */, 1.0f, 0.25f);
            }
            secs = (nowMs() - t0) / 1000.0;
            std::fprintf(stderr, "[arena] %s 训练结束: %.0f s\n", tag, secs);
            std::fflush(stderr);
            tracef("[trace] %s 结束 %.1f s\n", tag, secs);
        };

        /*
           [2026-12-18 §T6] **train 模式也支持 `--load-a/--load-b`** (原来只有 match 模式
           载入 ⇒ "从上一段的检查点接着练"在这条路上做不到, 只能从随机初始化练起)。
           为什么需要它: 统一训练流程 = SFT 预热 → RL 自我对弈 → 辅助任务混入, 每段都要
           **接上一段的权重**(见 docs/tjong_style_training_2026_12.md §2.4)。
           ⚠ 载入失败**直接退出**而不是静默从随机权重练 (那样"接着练"变成"从头练",
             而读数上看不出来 —— 本工程最忌讳的假读数)。
        */
        if (!g_cfg.loadA.empty() && !loadWeights(A, g_cfg.loadA)) {
            std::printf("VERDICT: FAIL (A 权重载入失败: %s)\n", g_cfg.loadA.c_str());
            return 1;
        }
        if (!g_cfg.loadB.empty() && !loadWeights(B, g_cfg.loadB)) {
            std::printf("VERDICT: FAIL (B 权重载入失败: %s)\n", g_cfg.loadB.c_str());
            return 1;
        }
        if (!g_cfg.loadA.empty()) {
            std::printf("  train 模式: A 从 %s 接着练\n", g_cfg.loadA.c_str());
        }
        if (!g_cfg.loadB.empty()) {
            std::printf("  train 模式: B 从 %s 接着练\n", g_cfg.loadB.c_str());
        }

        trainOne(A, "A", aTrainSec);
        trainOne(B, "B", bTrainSec);

        /*
           前缀必须带上**类型名**而不是位置 ( _a / _b )。踩过一次: 原来写成
           `<prefix>_<aName>` / `<prefix>_<bName>`, 而 `--a=sac --b=ppo` 训练时两个
           agent 都会把自己的文件写成 `<prefix>_sac_*` / `<prefix>_ppo_*` —— 但
           **A 的分支用的是 A.kind**, 于是 A(sac) 写 `_sac_*`、B(ppo) 也写 `_ppo_*`,
           看起来没问题; 真正出事的是 `--a=sac --b=sac`(同类型训练两份) 时两个进程写
           同一组文件名, 后一个把前一个覆盖掉。更隐蔽的一次是 A 走 PPO 分支却按
           `aName` 命名, 让 SAC 的权重文件里装的其实是 PPO 的权重 (参数量对不上,
           载入时会被守卫拒绝 —— 但"训练完发现权重是别人的"这件事本身就是缺陷)。
           现在用 `kindName()` 直接落在文件名里, 命名与内容一致。
        */
        /*
           [2026-12-18 §T6] **两侧类型相同时必须分名字**: `--a=ppo --b=ppo` (自我对弈训练
           的标准用法, 统一训练流程就是这么调它的) 时 `kindName(A)==kindName(B)` ⇒
           上面那段说的碰撞**真的会发生**: A 先存、B 后存, A 的训练成果被静默覆盖。
           现在 kinds 相同时加 `_a_` / `_b_` 位置前缀, 不相同时与改动前逐字相同。
        */
        const bool sameKind = (std::strcmp(kindName(A.kind), kindName(B.kind)) == 0);
        const std::string kA = std::string(sameKind ? "a_" : "") + kindName(A.kind);
        const std::string kB = std::string(sameKind ? "b_" : "") + kindName(B.kind);
        const std::string pA = g_cfg.savePrefix.empty()
                                   ? std::string()
                                   : g_cfg.savePrefix + "_" + kA;
        const std::string pB = g_cfg.savePrefix.empty()
                                   ? std::string()
                                   : g_cfg.savePrefix + "_" + kB;
        const std::string rA = saveWeights(A, pA);
        const std::string rB = saveWeights(B, pB);

        std::printf("=== 自对弈训练完成 (每个 agent 各 %d 局, %d 模拟/步) ===\n", half, g_cfg.sims);
        std::printf("  自对弈用时: A(%.0f s)  B(%.0f s)\n", aTrainSec, bTrainSec);
        std::printf("  存盘    : A -> %s %s | B -> %s %s\n",
                    pA.empty() ? "(none)" : pA.c_str(), rA.c_str(),
                    pB.empty() ? "(none)" : pB.c_str(), rB.c_str());
        /*
           [2026-12-23] **真 PPO 路径的读数** (只在 `--objective-ppo-*=ppo` 下非零)。
           这一节必须印: 统一训练流程的 stage 2 走的就是 arena 的 train 模式,
           没有这三行的话"这一轮到底跑的是哪个策略目标"在日志里查不出来
           (本仓库在"旋钮静默没接上"上栽过多次 —— 见 selfplay_stall_2026_12.md §2.4)。
        */
        for (int side = 0; side < 2; side++) {
            RL::PPO *pp = (side == 0) ? (A.ppo ? &A.ppo->ppo : nullptr)
                                      : (B.ppo ? &B.ppo->ppo : nullptr);
            if (pp == nullptr) { continue; }
            std::printf("  %s 策略目标: %s\n", side == 0 ? "A" : "B", pp->policyObjectiveName());
            /*
               [2026-12-25 P13-gap] 三个 PPO 旋钮**必须在日志里看得见** —— 否则
               "流水线那一轮跑的是有效配置还是控制臂那一配"这个问题, 事后只能靠猜
               (库默认 = critic 基线 / 无权重 / 不丢 A = 36.1%; 有效配 = 41.8%)。
            */
            std::printf("  %s PPO 旋钮: 优势基线=%s | AWR β=%.3f | A 丢弃门槛 %s\n",
                        side == 0 ? "A" : "B",
                        (pp->ppoAdvSource == 1) ? "搜索根 Q (searchq)" : "critic 的 V",
                        (double)pp->ppoAdvBeta,
                        (pp->ppoAdvDropBelow > -1.0e29f)
                            ? (std::to_string((double)pp->ppoAdvDropBelow)
                                   + " (A < 它就不学)").c_str()
                            : "关");
            if (pp->policyObjective != RL::PPO::PolicyObjective::ClippedPpo) { continue; }
            const long long steps = pp->ppoObjectiveSteps();
            const long long clipped = pp->ppoClippedActions();
            const double share = (steps + clipped > 0)
                                     ? (100.0 * (double)clipped / (double)(steps + clipped))
                                     : 0.0;
            std::printf("  %s 真PPO: 走了梯度 %lld 步 | 被裁/无信号 %lld 步 (%.1f%%) | "
                        "缺 sampledAction %lld | 分层拒绝 %lld | 优势 |A| 均值 %.4f\n",
                        side == 0 ? "A" : "B", steps, clipped, share,
                        pp->ppoMissingAction(), pp->ppoRefusedHier(), pp->ppoAdvAbsMean());
            if (steps == 0 && clipped == 0) {
                std::printf("    ⚠ 0 步 ⇒ 新口径**一步都没走** (缺 sampledAction? 稀疏头不可用?) "
                            "—— 别把这一轮当成 PPO 的读数\n");
            }
        }
        std::printf("VERDICT: PASS (train) games=%d sims=%d seed=%u\n",
                    half, g_cfg.sims, g_cfg.seed);
        return 0;
    }

    /* ============================================================
     *  match 模式: 载入权重 + 受控对局
     * ============================================================ */
    if (!loadWeights(A, g_cfg.loadA)) {
        /*
           [2026-12] 载入失败时的**位置编码提示**：seq 系的检查点各自带位置编码模式，
           而台架默认不传 `--pos-ppo-a`（= 1d）。实测（2026-12）：
             * `ppomcts_tokmoe_agent.dat` 1d 时"参数量不匹配 (文件 797,947 vs 网络 802,491)"，
               **加 `--pos-ppo-a=2d` 就成功**（`ppomcts_seqplain_agent.dat` 同）；
             * 而那句"参数量不匹配"的正文写着"典型的来源是状态编码改了" —— **会把人带偏**
               （我自己先按那个提示去查状态编码，绕了一圈）。
           所以这里在"没给 --pos-ppo-a"时把这条最可能的解释直接印出来。
        */
        if (g_cfg.posPpoA.empty()) {
            std::printf("  [提示] 没有传 --pos-ppo-a。seq 系检查点的位置编码模式是文件自描述的一部分\n"
                        "         （ppomcts_seq / tokmoe / seqplain / seqloop 都是 2d —— seqloop\n"
                        "          那份文件里就是 `POS2D` 标记，2026-12-20 实测：加了它就载入成功，\n"
                        "          见 docs/agent_strength_eval_2026_12.md §1.1）⇒ 先试 --pos-ppo-a=2d。\n"
                        "         ⚠ 载入失败时打印的\"参数量不匹配\"在这种情形下**不是**状态编码变了。\n");
        }
        /*
           [2026-12-20 R15] conv 系的第二个载入陷阱：**通道数**（`--expert-ppo-*`）也是
           权重形状的一部分。台架原来对所有骨干一律 64 通道，而 conv-dense 的库默认是
           32（`PPO_CONV_CHANNELS`）。没给 `--expert-ppo-*` 时把这条直接印出来 —— 报错
           正文只有"参数形状不同"，看不出该调哪个数。
        */
        if (g_cfg.backbonePpoA == "conv" || g_cfg.backbonePpoA == "conv-dense" ||
            g_cfg.backbonePpoA == "conv-seq") {
            if (g_cfg.expertPpoA <= 0) {
                std::printf("  [提示] conv 系骨干的通道数 = `--expert-ppo-a=N`（conv-dense 库默认 %d、"
                            "conv(Experts) 存量检查点是 64）⇒ 检查点是哪一档要显式给。\n",
                            RL::PPO_CONV_CHANNELS);
            }
        }
        std::printf("VERDICT: FAIL (A 权重载入失败: %s)\n", g_cfg.loadA.c_str());
        return 1;
    }
    if (!loadWeights(B, g_cfg.loadB)) {
        std::printf("VERDICT: FAIL (B 权重载入失败: %s)\n", g_cfg.loadB.c_str());
        return 1;
    }

    /* ============================================================
     *  probe 模式: 量策略塌缩 (不需要对局)
     * ============================================================ */
    if (g_cfg.mode == "probe") {
        std::printf("=== 策略探针 (样本=%d, 每步模拟=%d) ===\n", g_cfg.probeSamples, g_cfg.sims);
        ProbeStat stA, stB;
        if (A.trainable()) { probeAgent(A, g_cfg.probeSamples, g_cfg.sims, stA); }
        if (B.trainable()) { probeAgent(B, g_cfg.probeSamples, g_cfg.sims, stB); }
        std::printf("VERDICT: PASS (probe)\n");
        return 0;
    }

    if (!g_cfg.quiet) {
        if (!g_cfg.loadA.empty()) {
            std::printf("A 权重  : %s -> 载入成功\n", g_cfg.loadA.c_str());
        }
        if (!g_cfg.loadB.empty()) {
            std::printf("B 权重  : %s -> 载入成功\n", g_cfg.loadB.c_str());
        }
        if (g_cfg.loadA.empty() && A.trainable()) {
            std::printf("A 权重  : 未载入 => **随机初始化**, 下面的比分不是棋力\n");
        }
        if (g_cfg.loadB.empty() && B.trainable()) {
            std::printf("B 权重  : 未载入 => **随机初始化**, 下面的比分不是棋力\n");
        }
        std::printf("\n");
    }

    /* ---- 对局 ---- */
    ScoreStat st;
    int pliesTotal = 0;
    long long aNodesTotal = 0, bNodesTotal = 0;
    int aReportedTotal = 0, bReportedTotal = 0;
    double aMsAcc = 0.0, bMsAcc = 0.0;
    int aMoveAcc = 0, bMoveAcc = 0;
    /*
       [2026-10] 终局**材料差** (A 视角, 单位 = Stone::value 的和): 和棋占多数时,
       "得分率"的分辨力被和棋吃光 (全和 = 50%), 而材料差是同一批对局里天然带出的
       连续读数 —— 只当**代理**, 不当棋力结论 (本工程的"代理读数"纪律: 见
       chinesechess/docs/mcts_sims_scaling.md §3 的终局评估代理)。
    */
    double aMatDiffAcc = 0.0;
    /* [2026-10 第五轮 · 下一步实验] 材料差的二阶矩与样本数 (用来给 95% CI) */
    double aMatDiffSqAcc = 0.0;
    long long aMatDiffN = 0;
    /*
       [2026-12 借自 AlphaXiang] **按颜色分列的胜负** ("aggregate score hides the
       bottleneck": `v132_black_defense_followup.md:10-24` —— d5 20 局里
       红 8-0-2 / 90% 而 黑 0-6-4 / 20%, 合计只有 55%: 汇总把瓶颈那一侧盖住了,
       于是之后他们把"红黑分列"做成强制)。
       这里记 A 视角: `aRed` = A 执红那几局, `aBlack` 同理。
       数据本来就在逐局 CSV 的 `a_color` 列里, 只是**汇总不拆** —— 本项只补汇总打印,
       不参与任何既有统计 (st 的计数一个都不动)。
    */
    ScoreStat aRed, aBlack;
    bool anyBroken = false;
    /*
       ================================================================
       [2026-11 R3] 配对开局: 每**对**样本 (2j / 2j+1, 同开局、换先) 的 A 得分和 ∈ {0,0.5,1,1.5,2}
       ================================================================
       为什么必须配对: 中国象棋先手优势大, 一个开局只下一次等于在测"谁执红";
       而且池化 Wilson 把"同一开局两局"的相关性当成独立样本, **同样局数下分辨力差一截**
       (本文件 :270-272 的注释已经写过这一点, 但那时它只是工具, 没进汇总)。
       这里把配对做成**主统计量**:
         * 每对得分和 S_i ∈ [0,2], H0 下 E[S_i] = 1;
         * `t = (mean(S) - 1) / (sd(S) / sqrt(n_pairs))`;
         * `n_pairs >= 30` 时用正态近似给双侧 p 值, 更少时**只报 t 并明确说不能给 p**
           (本工程的纪律: 读数宁可粗, 不许假装精确)。
       ================================================================ */
    std::vector<double> pairScores;
    double pairAccum = 0.0;      /* 当前这一对的累加 (见循环里的合并逻辑) */
    int pairCount = 0;
    /*
       ================================================================
       [2026-11 R6] 代理指标标定的原始数据: 每局 (材料差, 得分, 是否截断)
       ================================================================
       位置: 这是 R6 的**唯一**数据源。没有它, "材料差能替代得分率"就只是一句经验之谈
       (本工程在 chinesechess/docs/mcts_sims_scaling.md §3 用它在 7 局上给过方向, 但那不是标定)。
       ================================================================ */
    std::vector<double> gMatDiff;
    std::vector<int>    gScore;
    std::vector<bool>   gTrunc;
    /*
       ================================================================
       [2026-11 R4] SPRT (序贯停止): H0 p=0.5 / H1 p=`--sprt-p1` (默认 0.55)
       ================================================================
       为什么需要它: 固定局数的实验在"效应很大"和"效应为零"两种情形下都在浪费对局。
       SPRT 按**信息量**停 —— 同样结论省 30~50% 对局 (这是 R4 存在的全部理由)。
       用**三项式** (胜/和/负) 的似然比, 和棋率用当前观测到的比例估计 (BayesElo 的做法):
         P(s) : 胜 p_w = p - d/2, 和 d, 负 1 - p - d/2, 其中 d = 观测和棋率
       边界 (alpha = beta = 0.05): 上界 ln((1-beta)/alpha) ≈ 2.944, 下界 ln(beta/(1-alpha)) ≈ -2.944
       ⚠ 它是**看序贯数据的**, 所以"跑到哪一局停"本身是随机的 —— 报告里必须写清停在第几局。
       ================================================================ */
    double sprtLLR = 0.0;
    int sprtStoppedAt = -1;      /* -1 = 没停 (跑完固定局数) */
    const double sprtUpper = std::log((1.0 - kSprtBeta) / kSprtAlpha);
    const double sprtLower = std::log(kSprtBeta / (1.0 - kSprtAlpha));


    const double tStart = nowMs();
    /*
       [2026-10 第七轮] 逐局 CSV（见 Cfg::gamesCsvPath 的说明）。配对检验要用它；
       写不进去时**大声警告**（否则门禁会拿着旧文件做配对检验，读数看着正常）。
    */
    FILE *gamesCsv = nullptr;
    if (!g_cfg.gamesCsvPath.empty()) {
        gamesCsv = std::fopen(g_cfg.gamesCsvPath.c_str(), "w");
        if (gamesCsv != nullptr) {
            std::fprintf(gamesCsv, "game,opening,a_color,a_score,plies,end_reason,broken,mat_diff,truncated\n");
        } else {
            std::printf("[警告] 逐局 CSV 打不开: %s (配对检验将不可用)\n",
                        g_cfg.gamesCsvPath.c_str());
        }
    }
    for (int i = 0; i < g_cfg.games; i++) {
        const bool aIsRed = (i % 2 == 0);   /* 交换先后手 */
        const int aColor = aIsRed ? Stone::COLOR_RED : Stone::COLOR_BLACK;
        /*
           配对开局: 第 i 局用开局集里的第 i % N 个 (局数 > 开局数时循环使用);
           同时把共享随机流按局**重置** —— 否则第 i 局的随机状态取决于前 i-1 局
           双方的随机消耗量, 各臂之间会一路漂开 (这不是配对, 只是同协议)。
        */
        const Opening *op = nullptr;
        if (!g_cfg.book.empty()) {
            op = &g_cfg.book[((std::size_t)i / 2) % g_cfg.book.size()];
            if (g_cfg.seedPlainRng) {
                std::srand(g_cfg.seed + 7919u * (unsigned)(i + 1));
            }
        }
        const GameStat g = playGame(board, A, B, aColor, g_cfg.sims, op);

        const bool bad = g.aIllegal || g.bIllegal;
        if (gamesCsv != nullptr) {
            /* [2026-11 R6] 每局多写 `mat_diff` 与 `truncated`: 前者是代理指标标定的自变量,
               后者用来把"无信息对局"从标定里剔掉 (与 R2 的分桶同一口径)。 */
            const double rowMat = (aIsRed ? (g.redMaterial - g.blackMaterial)
                                          : (g.blackMaterial - g.redMaterial));
            const bool rowTrunc = (g.endReason != nullptr)
                                  && (std::strcmp(g.endReason, "ply limit") == 0);
            std::fprintf(gamesCsv, "%d,%d,%d,%d,%d,%s,%d,%.3f,%d\n", i + 1, i / 2,
                         aIsRed ? 1 : 0, g.score, g.plies,
                         g.endReason != nullptr ? g.endReason : "", bad ? 1 : 0,
                         rowMat, rowTrunc ? 1 : 0);
            std::fflush(gamesCsv);   /* 中途被打断时保留已下完的局 */
        }
        if (bad)            { st.broken++; anyBroken = true; }
        else if (g.score > 0) { st.wins++; }
        else if (g.score < 0) { st.losses++; }
        else                { st.draws++; }
        /* [2026-12 B2] 按颜色累加 A 视角的胜负 (bad 局不计, 与 st 同一口径) */
        if (!bad) {
            ScoreStat &cs = aIsRed ? aRed : aBlack;
            if (g.score > 0)      { cs.wins++; }
            else if (g.score < 0) { cs.losses++; }
            else                  { cs.draws++; }
        }

        /* [2026-11 R2] 结束方式分桶 + "排除截断局"的平行统计 */
        {
            const bool isTrunc = (g.endReason != nullptr)
                                 && (std::strcmp(g.endReason, "ply limit") == 0);
            const bool isRuleDraw = (g.endReason != nullptr)
                                    && (std::strcmp(g.endReason, "repetition/60-move") == 0);
            if (isTrunc)       { st.truncated++; }
            else if (isRuleDraw){ st.drawRule++; }
            else if (!bad)     { st.mate++; }
            if (!bad && !isTrunc) {
                if (g.score > 0)      { st.ntrWins++; }
                else if (g.score < 0) { st.ntrLosses++; }
                else                  { st.ntrDraws++; }
            }
        }

        /* [2026-11 R6] 收集代理标定用的原始数据 (bad 局不进) */
        if (!bad) {
            const double md = (aColor == Stone::COLOR_RED)
                                  ? (g.redMaterial - g.blackMaterial)
                                  : (g.blackMaterial - g.redMaterial);
            gMatDiff.push_back(md);
            gScore.push_back(g.score);
            gTrunc.push_back((g.endReason != nullptr)
                             && (std::strcmp(g.endReason, "ply limit") == 0));
        }

        /* [2026-11 R3] 配对样本: 每两局 (同开局、换先) 合成一对, 记 A 的得分和 ∈ [0,2]
           ⚠ 换算陷阱: `g.score` 是 A 视角的 **±1/0** (和棋 = 0), 而"得分"里和棋是 **0.5**。
           第一版直接累加 `g.score`, 于是 6 对全和棋得到"均值 0.000"而不是 1.000 ——
           读数一眼就不对, 但也可能被当成"一方被打爆"读过去。所以这里显式换算。 */
        if (!bad && g_cfg.pairedOpenings) {
            pairAccum += (g.score > 0) ? 1.0 : ((g.score < 0) ? 0.0 : 0.5);
            pairCount++;
            if (pairCount >= 2) {
                pairScores.push_back(pairAccum);
                pairAccum = 0.0;
                pairCount = 0;
            }
        }
        /* [2026-11 R4] SPRT: 三项式似然比 (和棋率按当前观测比例估) + 边界判定 */
        if (!bad && g_cfg.sprt) {
            const double nNow  = (double)st.n();
            const double drawR = (nNow > 0.0) ? ((double)st.draws / nNow) : 0.0;
            const double p0    = 0.5;
            const double p1    = g_cfg.sprtP1;
            /*
               ⚠ 概率下限是必须的, 不是为了"数值稳定"好看:
               开局若前几局全是和棋, 累计和棋率 = 1.0 ⇒ `pw = p - d/2 = 0`, `pl = 0`
               ⇒ 一旦出现第一个胜负, 似然比会是 `log(0.05) - log(0)` 这种**无穷大**。
               第一版用一个 -1e9 哨兵代替 log(0), 结果实测打印出
               `LLR = -999999995.415` —— 数值上"越界了", 但那个数没有任何统计含义。
               现在把和棋率夹到 [1e-6, 0.98]、三个概率各自夹到 >= 1e-6:
               每条对局的 LLR 增量因此有界 (|log(0.55/0.5)| ≈ 0.095 量级), 读数可解释。
            */
            const double d  = std::min(std::max(drawR, 1e-6), 0.98);
            auto lg = [](double v) { return std::log((v > 1e-6) ? v : 1e-6); };
            auto logLike = [&](double p, int score) {
                const double pw = std::max(p - d / 2.0, 1e-6);
                const double pl = std::max(1.0 - p - d / 2.0, 1e-6);
                if (score > 0) { return lg(pw); }
                if (score < 0) { return lg(pl); }
                return lg(d);
            };
            sprtLLR += logLike(p1, g.score) - logLike(p0, g.score);
            if (sprtLLR >= sprtUpper) { sprtStoppedAt = i + 1; }
            else if (sprtLLR <= sprtLower) { sprtStoppedAt = i + 1; }
        }

        pliesTotal   += g.plies;
        aNodesTotal  += g.aNodes;
        bNodesTotal  += g.bNodes;
        aReportedTotal += g.aReported;
        bReportedTotal += g.bReported;
        aMsAcc += g.aMsPerMove; bMsAcc += g.bMsPerMove;
        aMoveAcc++; bMoveAcc++;
        aMatDiffAcc += (aColor == Stone::COLOR_RED)
                           ? (g.redMaterial - g.blackMaterial)
                           : (g.blackMaterial - g.redMaterial);
        /*
           [2026-10 第五轮 · 下一步实验] 材料差的**方差累计** (为了给出 95% CI)。
           为什么值得单独给 CI: 200 局配对里 69~77% 是和棋, 胜负率的分辨力顶到 ±7 点;
           而"终局材料差"是**每局一个连续读数** (单位 = 子力值), 它的均值的标准误通常
           小得多 —— 于是同一个 200 局实验, 材料差能分辨的效应比胜负率小一个数量级。
           这是**评估装置**的改进, 不改任何权重/行为 (与 --temp 是两条不同的路)。
        */
        {
            const double d = (aColor == Stone::COLOR_RED)
                                 ? (g.redMaterial - g.blackMaterial)
                                 : (g.blackMaterial - g.redMaterial);
            aMatDiffSqAcc += d * d;
            aMatDiffN++;
        }

        if (!g_cfg.quiet) {
            const char *verdict = bad ? "BROKEN"
                                : (g.score > 0) ? "A wins"
                                : (g.score < 0) ? "B wins" : "draw";
            std::printf("  game %3d/%d  A=%-5s  %-7s %3d 手  [%s]  "
                        "A %7.1f ms/步 (%d 次上报), B %7.1f ms/步 (%d 次上报)  材料 红%.1f-黑%.1f\n",
                        i + 1, g_cfg.games, aIsRed ? "RED" : "BLACK", verdict, g.plies,
                        g.endReason, g.aMsPerMove, g.aReported, g.bMsPerMove, g.bReported,
                        g.redMaterial, g.blackMaterial);
        }
        /* [2026-11 R4] SPRT 越界 ⇒ 立刻停 (这就是"省 30~50% 局数"的来源) */
        if (sprtStoppedAt >= 0) {
            if (!g_cfg.quiet) {
                std::printf("  **SPRT 在第 %d 局越界 (LLR=%.3f) ⇒ 提前停止**\n",
                            sprtStoppedAt, sprtLLR);
            }
            break;
        }
    }
    const double elapsedSec = (nowMs() - tStart) / 1000.0;
    if (gamesCsv != nullptr) {
        std::fclose(gamesCsv);
        gamesCsv = nullptr;
        if (!g_cfg.quiet) {
            /*
               [2026-12-20] 把 `a_score` 的取值约定**印在报告里**。
               实测的坑: 自己写脚本汇总这个 CSV 时按 "1/0.5/0" 去读，于是把和棋算成了负
               ⇒ 一次 300 局的中途汇总读成 15.6%（真实是 39.1%）。列的含义必须与数据一起出现。
            */
            std::printf("  逐局 CSV  : %s  (列: game,opening,a_color,a_score,plies,end_reason,"
                        "broken,mat_diff,truncated; **a_score = +1/0/-1 = A 胜/和/负**)\n",
                        g_cfg.gamesCsvPath.c_str());
        }
    }

    double lo = 0.0, hi = 1.0;
    st.interval(lo, hi);
    const double aMs = (aMoveAcc > 0) ? aMsAcc / (double)aMoveAcc : 0.0;
    const double bMs = (bMoveAcc > 0) ? bMsAcc / (double)bMoveAcc : 0.0;
    const double rate = st.rate();
    /*
       [2026-12 A5] **闸门: 分胜负的局数够不够** (借自 AlphaXiang 的
       `winrate >= 0.55 且 non_draw >= 10`, `xiangqi_arena.py:794-795`)。
       为什么本仓库必须先过这一关: 和棋率 87% ⇒ 得分率几乎不含"谁更强"的信息。
       "6 胜 4 负 90 和" 的得分率是 55%, 分胜负只有 10 局; 它跟"30 胜 20 负 50 和"
       在旧的打印里长得一模一样。
       ⚠ 这一段**只加打印与 CSV 列**, 不改任何既有统计, 也不改退出码 (退出码仍然只看
         机制违规) —— 历史读数因此仍可比。
    */
    const int decisiveCount = st.wins + st.losses;
    const bool gateOk = (g_cfg.minDecisive <= 0) || (decisiveCount >= g_cfg.minDecisive);
    const char *gateText = (g_cfg.minDecisive <= 0)
                               ? "off"
                               : (gateOk ? "ok" : "INCONCLUSIVE(non_draw<N)");

    if (!g_cfg.quiet) {
        std::printf("\n=== 结果 (%s 视角) ===\n", A.label.c_str());
        std::printf("  比分      : A %d 胜 / B %d 胜 / 和 %d", st.wins, st.losses, st.draws);
        if (st.broken > 0) { std::printf("  (+%d 局机制违规)", st.broken); }
        std::printf("\n");
        std::printf("  得分率    : %.1f%%   95%% Wilson 区间 [%.1f%%, %.1f%%]  -> %s\n",
                    100.0 * rate, 100.0 * lo, 100.0 * hi, st.verdict().c_str());
        /*
           [2026-12 A5] 闸门行。位置紧跟得分率 (而不是并进 VERDICT 行): 读的人第一眼
           要看到的就是"这个得分率有没有分辨力"。
        */
        if (g_cfg.minDecisive > 0) {
            std::printf("  闸门      : 分胜负 %d 局 (要求 >= %d)  -> %s\n", decisiveCount,
                        g_cfg.minDecisive,
                        gateOk ? "通过" : "**INCONCLUSIVE: 分胜负局数不足, 得分率无分辨力**");
            if (!gateOk) {
                std::printf("              判读: 提高 --plies 让对局分出胜负, 或加 --temp 打散重复和棋; "
                            " 和棋多时改用「终局材料差」(下面那一行)\n");
            }
        }
        /*
           [2026-11 R2] 结束方式与"排除截断局"的得分率 —— 分辨力的第一道改造。
           判读: 截断率越高, 上面那行"全量得分率"就越接近 50% (与棋力无关); 真正该看的是
           下面那行 (排除截断) 加上终局材料差。两行并存 —— 不拿新的替换旧的, 否则历史读数
           全部失去可比性 (与 O18 "不换标尺"是同一条纪律)。
        */
        if (st.n() > 0) {
            const double truncPct = 100.0 * (double)st.truncated / (double)st.n();
            std::printf("  结束方式  : 将杀 %d | 规则判和 %d | **台架截断 %d (%.1f%%)** | 非法 %d\n",
                        st.mate, st.drawRule, st.truncated, truncPct, st.broken);
            if (st.ntrN() > 0) {
                double lo2 = 0.0, hi2 = 1.0;
                st.ntrInterval(lo2, hi2);
                const bool decisive = (lo2 > 0.5) || (hi2 < 0.5);
                std::printf("  得分率(排除截断): %.1f%%   95%% Wilson [%.1f%%, %.1f%%]  -> %s  (n=%d)\n",
                            100.0 * st.ntrRate(), 100.0 * lo2, 100.0 * hi2,
                            decisive ? "decisive" : "inconclusive", st.ntrN());
            } else {
                std::printf("  得分率(排除截断): **没有可用局** (全部被截断/非法) —— "
                            "这一轮的得分率对棋力没有信息量\n");
            }
            if (truncPct > 50.0) {
                std::printf("  判读: 截断率 > 50%% ⇒ 提高 --plies 或降低 --sims 才能让得分率有分辨力;"
                            " 有截断时终局材料差比得分率更可信\n");
            }
        }
        /*
           ================================================================
           [2026-11 R3] 配对检验: 每对 (同开局、换先) 的 A 得分和 vs H0 期望 1.0
           ================================================================
           判读: 这是本工具里**分辨力最高**的胜负统计 —— 它把"同一开局两局"的相关性消掉,
           而池化 Wilson 把那些当成独立样本。同样局数下区间通常窄一截 (数字见本条输出)。
           n_pairs < 30 时**不报 p 值** (正态近似不成立), 只报 t 并给出临界值。
        */
        if (g_cfg.pairedOpenings && pairScores.size() >= 2) {
            const double np = (double)pairScores.size();
            double mean = 0.0;
            for (std::size_t k = 0; k < pairScores.size(); k++) { mean += pairScores[k]; }
            mean /= np;
            double var = 0.0;
            for (std::size_t k = 0; k < pairScores.size(); k++) {
                const double dv = pairScores[k] - mean;
                var += dv * dv;
            }
            var = (np > 1.0) ? (var / (np - 1.0)) : 0.0;
            const double se = std::sqrt(var / np);
            const double tStat = (se > 1e-12) ? ((mean - 1.0) / se) : 0.0;
            /*
               ⚠ 换算到**与 Wilson 同一量纲** (每局得分 0..1) 才能直接比"区间窄不窄":
               配对统计量的单位是"两局之和" (0..2), 除以 2 就是每局得分, 标准误同样除以 2。
               临界值: n_pairs >= 30 用 1.96 (正态), 更少用 2.04 (t 的双侧 0.05, 约 n=30) ——
               后者偏保守, 但它至少不会假装精确。
            */
            const double meanPerGame = mean / 2.0;
            const double sePerGame   = se / 2.0;
            const double zc = (np >= 30.0) ? 1.959963984540054 : 2.04;
            const double pLo = meanPerGame - zc * sePerGame;
            const double pHi = meanPerGame + zc * sePerGame;
            const double pWidth = 2.0 * zc * sePerGame;
            const double wWidth = hi - lo;
            if (np >= 30.0) {
                const double p2 = 2.0 * (1.0 - 0.5 * (1.0 + std::erf(std::fabs(tStat) / std::sqrt(2.0))));
                std::printf("  配对检验  : %zu 对 | 每对得分均值 %.3f (H0=1.000) | t=%+.2f | p=%.4f %s\n",
                            pairScores.size(), mean, tStat, p2,
                            (p2 < 0.05) ? "**显著**" : "不显著");
            } else {
                std::printf("  配对检验  : %zu 对 | 每对得分均值 %.3f (H0=1.000) | t=%+.2f | "
                            "n<30 不给 p (|t|>2.04 才够 0.05, 当前 %s)\n",
                            pairScores.size(), mean, tStat,
                            (std::fabs(tStat) > 2.04) ? "**够**" : "不够");
            }
            std::printf("             每局得分 %.1f%%  配对 CI [%.1f%%, %.1f%%] (宽 %.1f 点) "
                        "vs Wilson 宽 %.1f 点 ⇒ %s\n",
                        100.0 * meanPerGame, 100.0 * pLo, 100.0 * pHi,
                        100.0 * pWidth, 100.0 * wWidth,
                        (pWidth < wWidth) ? "**配对更窄 (分辨力更高)**"
                                          : "配对未更窄 (样本太小或开局间无相关)");
        } else if (!g_cfg.pairedOpenings) {
            std::printf("  配对检验  : **未开配对开局** ⇒ 只有池化 Wilson (分辨力差一截)。"
                        "对比实验请加 --paired-openings\n");
        }
        /*
           ================================================================
           [2026-11 R6] 代理校准表: "材料差"能不能当"胜负"的廉价替代
           ================================================================
           为什么需要它: 胜负读数的分辨力被和棋吃光 (200 局里 69~77% 和棋),
           而"终局材料差"是同一批对局里天然带出的**连续**读数。但**代理指标必须先标定**,
           否则"材料差改善"会被当成"棋力提升"直接写进结论 —— 本工程的纪律是:
           **未标定的代理指标不许当结论**。这里给出三件事:
             ① 各结局下的材料差均值 (单调性: 胜 > 和 > 负 才有资格当代理);
             ② AUC = P(胜局材料差 > 负局材料差) (0.5 = 无信息, 1.0 = 完美分离);
             ③ Spearman ρ(材料差, 得分) 与它的显著性 (n≥30 才给 p)。
           计算时**剔除截断局** (与 R2 同一口径): 截断局的结局是台架给的, 不是棋力给的。
           ================================================================ */
        {
            double sumW = 0.0, sumD = 0.0, sumL = 0.0;
            int nW = 0, nD = 0, nL = 0;
            std::vector<double> xs, ys;      /* 非截断局的 (材料差, 得分) */
            for (std::size_t k = 0; k < gMatDiff.size(); k++) {
                if (gScore[k] > 0)      { sumW += gMatDiff[k]; nW++; }
                else if (gScore[k] < 0) { sumL += gMatDiff[k]; nL++; }
                else                    { sumD += gMatDiff[k]; nD++; }
                if (!gTrunc[k]) { xs.push_back(gMatDiff[k]); ys.push_back((double)gScore[k]); }
            }
            if (nW + nD + nL > 0) {
                std::printf("  代理校准  : 材料差均值 胜 %+.2f (n=%d) | 和 %+.2f (n=%d) | 负 %+.2f (n=%d)"
                            " ⇒ %s\n",
                            nW > 0 ? sumW / nW : 0.0, nW,
                            nD > 0 ? sumD / nD : 0.0, nD,
                            nL > 0 ? sumL / nL : 0.0, nL,
                            ((nW > 0 && nL > 0) && (sumW / nW > sumL / nL))
                                ? "**单调 (胜>负)** ⇒ 有资格当代理"
                                : "不单调 ⇒ **不能当代理** (缺一侧或反向)");
            }
            /* ② AUC: 穷举 胜×负 对 (n≤几百时 O(n²) 可接受) */
            if (nW > 0 && nL > 0) {
                long long better = 0, ties = 0, total = 0;
                for (std::size_t i = 0; i < gMatDiff.size(); i++) {
                    if (gScore[i] <= 0) { continue; }
                    for (std::size_t j = 0; j < gMatDiff.size(); j++) {
                        if (gScore[j] >= 0) { continue; }
                        total++;
                        if (gMatDiff[i] > gMatDiff[j])      { better++; }
                        else if (gMatDiff[i] == gMatDiff[j]) { ties++; }
                    }
                }
                const double auc = (total > 0)
                                       ? (((double)better + 0.5 * (double)ties) / (double)total) : 0.5;
                std::printf("  AUC(胜>负): %.3f  (0.5=无信息, 1.0=完美分离; %lld 对)\n",
                            auc, total);
            }
            /* ③ Spearman ρ (秩变换后算 Pearson) + 显著性 */
            if (xs.size() >= 8) {
                auto ranks = [](const std::vector<double> &v) {
                    std::vector<std::size_t> idx(v.size());
                    for (std::size_t i = 0; i < idx.size(); i++) { idx[i] = i; }
                    std::sort(idx.begin(), idx.end(),
                              [&](std::size_t a, std::size_t b) { return v[a] < v[b]; });
                    std::vector<double> r(v.size(), 0.0);
                    for (std::size_t k = 0; k < idx.size(); k++) { r[idx[k]] = (double)k + 1.0; }
                    return r;
                };
                const std::vector<double> rx = ranks(xs), ry = ranks(ys);
                const double n = (double)rx.size();
                double mx = 0.0, my = 0.0;
                for (std::size_t k = 0; k < rx.size(); k++) { mx += rx[k]; my += ry[k]; }
                mx /= n; my /= n;
                double sxy = 0.0, sxx = 0.0, syy = 0.0;
                for (std::size_t k = 0; k < rx.size(); k++) {
                    sxy += (rx[k] - mx) * (ry[k] - my);
                    sxx += (rx[k] - mx) * (rx[k] - mx);
                    syy += (ry[k] - my) * (ry[k] - my);
                }
                const double rho = (sxx > 1e-12 && syy > 1e-12) ? (sxy / std::sqrt(sxx * syy)) : 0.0;
                if (n >= 30.0) {
                    const double z = 0.5 * std::log((1.0 + rho) / (1.0 - rho + 1e-12));
                    const double zc = z * std::sqrt(n - 3.0);
                    const double p2 = 2.0 * (1.0 - 0.5 * (1.0 + std::erf(std::fabs(zc) / std::sqrt(2.0))));
                    std::printf("  Spearman  : ρ=%+.3f (n=%zu, 非截断局) | p=%.5f %s\n",
                                rho, xs.size(), p2, (p2 < 0.05) ? "**显著**" : "不显著");
                } else {
                    std::printf("  Spearman  : ρ=%+.3f (n=%zu, 非截断局) | n<30 不给 p\n",
                                rho, xs.size());
                }
            } else {
                std::printf("  Spearman  : 非截断局只有 %zu 局, 不足 8 ⇒ 不做标定 "
                            "(先提高 --plies 或 --sims 让对局分得出胜负)\n", xs.size());
            }
        }
        /*
           [2026-11 R4] SPRT 结论。`停在第 N 局` 必须写出来 —— 序贯停止的"局数"本身是随机量,
           拿它跟固定局数的实验比"谁省"时, 分子分母都得是同一个口径。
        */
        if (g_cfg.sprt) {
            const char *sv = (sprtLLR >= sprtUpper) ? "accept_H1 (A 更强)"
                           : (sprtLLR <= sprtLower) ? "accept_H0 (未测出差别)"
                                                    : "continue (未越界)";
            std::printf("  SPRT      : %s | LLR=%+.3f (边界 %+.3f / %+.3f) | H1 p=%.3f | "
                        "跑到第 %d 局\n",
                        sv, sprtLLR, sprtLower, sprtUpper, (double)g_cfg.sprtP1, st.n());
        }
        std::printf("  Elo 差    : %+.0f (A 相对 B)\n", st.eloDiff());
        std::printf("  平均手数  : %.1f\n", st.n() > 0 ? (double)pliesTotal / (double)st.n() : 0.0);
        std::printf("  思考时间  : A %.1f ms/步, B %.1f ms/步  -> B 是 A 的 %.2fx\n",
                    aMs, bMs, (aMs > 0.0) ? bMs / aMs : 0.0);
        std::printf("  搜索节点  : A %lld, B %lld\n", aNodesTotal, bNodesTotal);
        /*
           [2026-12-26] **复核算不起作用的唯一证据就是这几个数**:
           `跑了几次 / 改判了几次 / 最近一次用几个候选 x 每候选几次模拟`。
           改判率 0 ⇒ 复核是纯开销; 改判率 100% ⇒ 复核在随机换手 (两者都不是"有用")。
           只报棋力不报这三个数, 就没法区分"加深没跑起来"和"加深跑了但没用"。
        */
        if (A.ppo) {
            std::printf("  复核读数 A: 跑 %lld 次 / 改判 %lld 次 (%.1f%%) | 最近一次 %d 候选 x %d 模拟/候选  [verify-A]\n",
                        A.ppo->verifyRuns, A.ppo->verifySwaps,
                        (A.ppo->verifyRuns > 0)
                            ? 100.0 * (double)A.ppo->verifySwaps / (double)A.ppo->verifyRuns : 0.0,
                        A.ppo->verifyCandsUsed, A.ppo->verifySimsUsed);
        }
        if (B.ppo) {
            std::printf("  复核读数 B: 跑 %lld 次 / 改判 %lld 次 (%.1f%%) | 最近一次 %d 候选 x %d 模拟/候选  [verify-B]\n",
                        B.ppo->verifyRuns, B.ppo->verifySwaps,
                        (B.ppo->verifyRuns > 0)
                            ? 100.0 * (double)B.ppo->verifySwaps / (double)B.ppo->verifyRuns : 0.0,
                        B.ppo->verifyCandsUsed, B.ppo->verifySimsUsed);
        }
        std::printf("  终局材料差: A 平均 %+.1f (A-B, 单位=子力值; 和棋多时它比得分率分辨力高)\n",
                    st.n() > 0 ? aMatDiffAcc / (double)st.n() : 0.0);
        /*
           [2026-10 第五轮 · 下一步实验] 材料差的 95% CI (正态近似: 均值 ± 1.96·s/√n)。
           读法: **区间不含 0** 才说明"A 在材料上净赚/净亏"; 它与胜负率是两条独立的证据,
           而且通常细得多 (每局一个连续读数 vs 每局一个三值读数)。
           为什么不做配对差: 配对开局的两局(A 红 / A 黑)天然相关, 用普通 t 区间会**偏保守**
           (方差被高估) —— 保守方向不会把"没差别"读成"有差别", 对这个用途是安全的。
        */
        if (aMatDiffN > 1) {
            const double mean = aMatDiffAcc / (double)aMatDiffN;
            const double meanSq = aMatDiffSqAcc / (double)aMatDiffN;
            const double var = (meanSq - mean * mean) * (double)aMatDiffN / (double)(aMatDiffN - 1);
            const double se = (var > 0.0) ? std::sqrt(var / (double)aMatDiffN) : 0.0;
            const double ci = 1.96 * se;
            std::printf("  材料差 95%% CI: [%+.2f, %+.2f]  (n=%lld, sx=%.2f) -> %s\n",
                        mean - ci, mean + ci, aMatDiffN, std::sqrt(var > 0.0 ? var : 0.0),
                        (mean - ci > 0.0) ? "**A 在材料上净赚**"
                        : (mean + ci < 0.0) ? "**A 在材料上净亏**"
                                            : "材料上分不出差别");
        }
        /*
           [2026-12 B2] **按颜色分列**。数据就在逐局 CSV 的 `a_color` 列里, 缺的只是汇总。
           判读: 两侧差得远 ⇒ 瓶颈只在一侧 (例如"执红能赢、执黑保不住"), 而"合计得分率"
           是把两件不同的事平均掉的数 —— AlphaXiang 的原话是 "aggregate score hides the
           bottleneck", 他们据此把红黑分列做成强制。
        */
        {
            const char *who[2] = {"执红", "执黑"};
            const ScoreStat *cs[2] = {&aRed, &aBlack};
            for (int k = 0; k < 2; k++) {
                const ScoreStat &c = *cs[k];
                if (c.n() == 0) {
                    std::printf("  按颜色 %s: **没有这一侧的可用局**\n", who[k]);
                    continue;
                }
                double clo = 0.0, chi = 1.0;
                c.interval(clo, chi);
                std::printf("  按颜色 %s: A %d 胜 / %d 和 / %d 负   得分率 %5.1f%%"
                            "   95%% Wilson [%.1f%%, %.1f%%]  -> %s\n",
                            who[k], c.wins, c.draws, c.losses, 100.0 * c.rate(),
                            100.0 * clo, 100.0 * chi, c.verdict().c_str());
            }
            std::printf("           分胜负局数: 执红 %d / 执黑 %d "
                        "(这一对数比得分率更能说明「这一半对局有没有信息量」)\n",
                        aRed.wins + aRed.losses, aBlack.wins + aBlack.losses);
        }
        /*
           [2026-12-24 P2] 两个护栏的读数 —— 只在开着的时候印。
           "它到底触发了几次"必须是个数: 第一版 mate-1 判定写错了函数, base 与 leaf
           两臂逐局相同、连 ms/步都一样, 没有这行读数就只能读到"像是没效果"。
        */
        if (A.ppo && (A.ppo->leafMate1 || A.ppo->rootMate1Guard)) {
            std::printf("  A 战术护栏: leafMate1=%d (探测 %lld / 命中 %lld) | "
                        "rootGuard=%d (检查 %lld / 换手 %lld / 全送杀保持 %lld)\n",
                        (int)A.ppo->leafMate1,
                        A.ppo->mate1Probes, A.ppo->mate1LeafHits,
                        (int)A.ppo->rootMate1Guard,
                        A.ppo->guardChecks, A.ppo->guardSwaps, A.ppo->guardKept);
        }
        /*
           [2026-12-24 S3] 根层 AB 复核的读数 (只在开着时印)。
           `换手 0` 意味着这条护栏在当前权重下一次都没改过招 —— 那与"没开"是同一回事,
           没有这行就只能把"没效果"读成"没接上"或反过来。
           `棋盘还原失败` 必须恒为 0 (复核后哈希变了 = 整局失真)。
        */
        if (A.ppo && A.ppo->rootAbVerifyK > 0) {
            std::printf("  A 根层AB复核: k=%d 深度=%d 余量=%.3f | 检查 %lld 次 / "
                        "改选 %lld 次 / 保持 %lld 次 | 棋盘还原失败 %lld\n",
                        A.ppo->rootAbVerifyK, A.ppo->rootAbVerifyDepth,
                        (double)A.ppo->rootAbVerifyMargin,
                        A.ppo->rootAbChecks, A.ppo->rootAbSwaps, A.ppo->rootAbKept,
                        A.ppo->rootAbHashBad);
        }
        std::printf("  损失上报  : A %d 次, B %d 次 (每次 = 一步优化器更新)\n",
                    aReportedTotal, bReportedTotal);
        std::printf("  总耗时    : %.1f s (%.2f s/局)\n", elapsedSec,
                    st.n() > 0 ? elapsedSec / (double)st.n() : 0.0);
    }

    if (!g_cfg.csvPath.empty()) {
        FILE *f = std::fopen(g_cfg.csvPath.c_str(), "w");
        if (f != nullptr) {
            std::fprintf(f, "mode,a,b,games,sims,plies_limit,opening,seed,"
                            "a_wins,b_wins,draws,broken,score_rate,wilson_lo,wilson_hi,"
                            "elo_diff,verdict,a_ms_per_move,b_ms_per_move,"
                            "a_loss_reports,b_loss_reports,a_nodes,b_nodes,"
                            "a_params,b_params,a_backbone,b_backbone,elapsed_s,"
                            /* [2026-10] 追加在**末尾**: 上面 29 列的序号一位不动,
                               既有解析脚本 (按列号取) 不受影响 */
                            "a_pos,b_pos,a_token_dim,b_token_dim,a_dropout,b_dropout,"
                            /* [2026-10 超参搜索] 再追加两列 (同样加在**末尾**) */
                            "a_head_dim,b_head_dim,"
                            "a_material_diff_avg,"
                            /* [2026-12 B2/A5] 再追加四列 (同样加在**末尾**, 序号不变) */
                            "decisive,gates_ok,a_red_wdl,a_black_wdl\n");
            std::fprintf(f, "match,%s,%s,%d,%d,%d,%d,%u,%d,%d,%d,%d,%.6f,%.6f,%.6f,%.2f,%s,"
                            "%.3f,%.3f,%d,%d,%lld,%lld,%lld,%lld,%s,%s,%.1f,"
                            "%s,%s,%d,%d,%.3f,%.3f,%d,%d,%.3f,%d,%d,%d/%d/%d,%d/%d/%d\n",
                         g_cfg.aName.c_str(), g_cfg.bName.c_str(),
                         st.n(), g_cfg.sims, g_cfg.maxPlies, g_cfg.openingPlies, g_cfg.seed,
                         st.wins, st.losses, st.draws, st.broken, rate, lo, hi,
                         st.eloDiff(), st.verdict().c_str(), aMs, bMs,
                         aReportedTotal, bReportedTotal, aNodesTotal, bNodesTotal,
                         A.paramCount(), B.paramCount(),
                         A.backboneName.empty() ? "-" : A.backboneName.c_str(),
                         B.backboneName.empty() ? "-" : B.backboneName.c_str(),
                         elapsedSec,
                         A.posKeyUsed.empty() ? "-" : A.posKeyUsed.c_str(),
                         B.posKeyUsed.empty() ? "-" : B.posKeyUsed.c_str(),
                         A.tokenDimUsed, B.tokenDimUsed,
                         (double)A.expertDropoutUsed, (double)B.expertDropoutUsed,
                         A.headDimUsed, B.headDimUsed,
                         st.n() > 0 ? aMatDiffAcc / (double)st.n() : 0.0,
                         decisiveCount, gateOk ? 1 : 0,
                         aRed.wins, aRed.draws, aRed.losses,
                         aBlack.wins, aBlack.draws, aBlack.losses);
            std::fclose(f);
            if (!g_cfg.quiet) { std::printf("  CSV       : %s\n", g_cfg.csvPath.c_str()); }
        } else if (!g_cfg.quiet) {
            std::printf("  [警告] CSV 打不开: %s\n", g_cfg.csvPath.c_str());
        }
    }

    /*
       退出码只看机制: 非法走法 => 非 0; 比分与统计不影响。
       ⚠ 闸门 (A5) **只加在行尾**, 不插到中间: `run_ladder.ps1:76` 与
         `run_round_robin.ps1:84` 都用 `(\d+)/(\d+)/(\d+)` 抓**第一个**三段式,
         `run_ladder.ps1:77` 用 `=(\d+(\.\d+)?)%` 抓**第一个**百分比 ——
         新 token 里既没有斜杠也没有 `=数字%`, 所以两个解析器都不受影响。
    */
    std::printf("VERDICT: %s | %s vs %s | 局数=%d 比分=%d/%d/%d 得分率=%.1f%% "
                "区间[%.1f,%.1f] Elo%+.0f %s | 闸门:%s(分胜负%d,阈值%d)\n",
                anyBroken ? "FAIL" : "PASS",
                g_cfg.aName.c_str(), g_cfg.bName.c_str(), st.n(),
                st.wins, st.losses, st.draws, 100.0 * rate,
                100.0 * lo, 100.0 * hi, st.eloDiff(), st.verdict().c_str(),
                gateText, decisiveCount, g_cfg.minDecisive);
    return anyBroken ? 1 : 0;
}
