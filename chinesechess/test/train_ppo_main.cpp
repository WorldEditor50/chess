/*
 * train_ppo_main.cpp - P0.1: 无界面**常驻**训练器 (不进 ctest)
 * ============================================================================
 *
 * 做什么: 一个进程里连跑 K 局 PPO+MCTS 自对弈训练, 训练完打印一份"这一轮到底在
 *         下什么样的棋"的报告 (和棋原因分桶 / 手数 / 吃子 / 开局多样性 / 损失).
 *
 * 为什么需要它 (P0.1 的全部理由): GUI 的训练线程是**每局**走一趟
 *     seed 写盘 (weights/_temp_train.dat) -> clone 读入 -> clone 写回 -> 主 agent 读入
 * 而 actor+critic 一对约 555 MB (weights/ppo_bc_d4_actor = 279 MB), 也就是**每局
 * 2.2 GB 磁盘往返**换 3.2 分钟的自对弈 (src/chessboard.cpp:1915,1991,1999,2055)。
 * 那个架构是为"界面上看得见进度"服务的, 不适合当吞吐基线。本程序直接对**一个**
 * 常驻 agent 反复调 trainSelfPlay, 每局零磁盘 I/O、零建网/拆网。
 *
 * 它同时是 P0.2/P0.4 的落点:
 *   * P0.2 —— 和棋要**分原因** (三次重复 / 60 回合自然限着 / 台架截断)。这三类性质
 *     完全不同, 混成一桶就会把"手数上限"当成"规则问题"或"棋力到顶"去治。
 *   * P0.4 —— 一次跑完就把读数落到 CSV (TB 长表口径), 不再需要人工拼几条曲线。
 *
 * 它**不做**: 根节点/逐手诊断 (那是 bench_diag 的职责 —— 它自己驱动 selectMove 采
 * RootDiag/MoveBehavior; 训练路径里没有"决策前的根"可供事后读取)。本程序量的是
 * "生态"这一层: 和棋构成、手数、吃子、开局多样性、损失、MoE 负载。
 *
 * 用法:
 *   cmake --build <build> --target train_ppo
 *   <build>/train_ppo --games=20 --sims=400 --moves=60 --opening=8 --csv=run1
 *   <build>/train_ppo --games=20 --load=weights/ppomcts_agent.dat --save=weights/run1
 *
 * P1.1 (PBRS A/B) 的开关就在这里 —— 同一个 --seed / 同一批参数下跑两次, 比报告里的
 * 吃子与和棋构成:
 *   <build>/train_ppo --games=20 --csv=shaping_on
 *   <build>/train_ppo --games=20 --no-shaping --csv=shaping_off
 *   <build>/train_ppo --games=20 --shaping-alpha=0.25 --csv=shaping_25
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "chess.h"
#include "ppomcts_agent.h"
#include "rl/samplebank.hpp"
#include "rl/util.hpp"

namespace {

/* ============================================================
 *  配置
 * ============================================================ */
struct Cfg {
    int games = 4;
    int sims = 400;              /* 与 GUI 的 BG_TRAIN_SIMS 一致 (须远大于中局分支数) */
    int moves = 60;              /* 与 GUI 的 BG_TRAIN_MAX_MOVES 一致 (60 ply = 30 回合) */
    /*
       [2026-12 A3] **自对弈数据质量闸门** (借自 AlphaXiang 的 `selfplay_run_quality_gate`:
       `rep_draw_rate <= 60%` / `decisive >= 25%`, bootstrap 模式降级为软告警 —— 见
       `AlphaXiang/xiangqi_train.py:52-55` 与 `xiangqi_selfplay.py:106-111`)。
       为什么本仓库必须有: 和棋的终局目标恒为 0 ⇒ 那一整批样本的价值信号是常数; 截断局
       更是"没有终局"。这条不是新假设: 60 手截断下 **70% 是截断和棋**, critic 的
       ρ(V, 搜索 Q) 从 0.511 塌到 **0.097**; 把 `--moves` 抬到 200 之后 70% → **9%**、
       ρ → **0.584** (提交 `6a17d83`)。那道修法一直只是"改了个默认值", 没有闸门看着。
       阈值口径与 AlphaXiang 一致 (单位 %):
         `maxDrawRate`       —— 和棋率超过它就告警 (默认 60)
         `minDecisiveRate`   —— 分胜负率低于它就告警 (默认 25; 本仓库 = endMateRate)
       默认 = **只打印告警**, 不改训练、不改退出码 (`qualityGateStrict=0`) —— 历史读数
       与既有脚本因此不受影响; 要让闸门有牙齿就显式加 `--quality-gate-strict=1`。
    */
    int  qualityGate = 1;        /* 1 = 打印闸门报告; 0 = 关 */
    int  maxDrawRate = 60;
    int  minDecisiveRate = 25;
    int  qualityGateStrict = 0;  /* 1 = 判不过就非零退出 (脚本级硬闸门) */
    int opening = 0;             /* 每局先随机走几手 (0 = 标准开局; >0 = 打破"每局同一盘棋") */
    unsigned seed = 20240901u;
    std::string loadPrefix;
    std::string savePrefix;
    std::string csvPrefix;
    float tempRoot = 1.0f;
    float tempFinal = 0.1f;
    int replayBatch = 64;        /* 回放池触发学习的批大小 (0 = 只入池不学习) */
    /*
       [2026-11 D4 验证] 回放池容量 (0 = 不改, 用 RL::PPO 的默认 20000)。
       存在的唯一理由: 把"D4 的推论"变成可复现的 A/B ——
       复用因子 `R = 抽取次数 / 入池条数` 与**容量无关**, 容量只改变"复用发生在样本
       多大岁数上"(见 chinesechess/docs/optimization_master_plan_2026_11.md §D4)。
       所以同一 seed、同样局数下改容量, R 必须**逐位相同**, 而年龄分位数必须变。
       这两条只要有一条不成立, D4 的前提就错了, 缩小池子这条改动也就不该做。
    */
    int replayCapacity = 0;
    /* [2026-11 Q5 验证] 训练头口径: -1 = 不改 (默认合法列 masked); 0 = 全量 8100 (R2 之前) */
    int maskedTrainHead = -1;
    /* [2026-11 D2] 每新增一条样本被学几次 (-1 = 不改, 用类默认 1) */
    int reuseTarget = -1;
    /* [2026-11 D3] 年龄加权采样: recentShare >= 1.0 或 window = 0 时关闭 (逐位同改动前) */
    float recentShare = 1.0f;
    int recentWindow = 0;
    /* [2026-11 D5] draw 时刷新 p_old (-1 = 不改; 0/1 = 关/开) */
    int refreshOldProb = -1;
    /* [2026-11 M1] 优化器 (-1 = 不改用 RMSProp; 1 = Adam) */
    int useAdam = -1;
    /*
       [2026-11 M1b] 权重衰减 (-1 = 不改, 用 0.001)。
       注意本工程的衰减是**解耦**的 (`w = (1−γ)w − …`, 与 AdamW 同形), 而 γ 是**每步绝对
       收缩率**, 不是官方 AdamW 的 `lr·λ` —— 两者差约两个数量级 (0.001 vs 1e-5)。
       所以真正要测的是"0.001 是不是太大", 不是"要不要换 AdamW"。
    */
    float weightDecay = -1.0f;
    /* [2026-11 M2] λ-return (0 = 纯 MC = 改动前; 0.9~0.95 是常用值) */
    float lambdaReturn = -1.0f;
    /* [2026-11 M2b] 价值输出的读侧上界 (-1 = 不改 = 关) */
    float valueBound = -1.0f;
    /*
       [2026-11 M2c] 有界 critic 头 (输出层 Linear -> Tanh)。-1 = 不改 (关)。
       它**必须在构造 agent 时给**, 所以是 Cfg 里少数几个"早于一切成员设置"的开关。
    */
    int boundedHead = -1;
    /*
       [2026-11 D6/D7/D4] 抽样与容量的三个开关 (-1 = 不改 ⇒ 逐位同旧; 0 = 显式关)。
         * infoWeight : D6 信息量加权抽样, 权重 = 1 + w·|valueTarget| (0 = 关)
         * reuseCap   : D7 每条样本最多被抽几次 (0 = 不限)
         * poolAuto   : D4 池容量按 reuseTarget × 每局样本数 × 16 对齐 (1 = 开)
    */
    float infoWeight = -1.0f;
    int reuseCap = -1;
    int poolAuto = -1;
    /*
       [2026-11 Q3 验证] `--freeze-games=K`: 前 K 局冻结 critic, 之后解冻。
       它存在的理由只有一个 —— 让"Adam 的 m/v 有没有被冻结期的梯度污染"变成**可测**的:
       冻结 3 局再学 1 局的最终 V, 必须等于"只学 1 局"的最终 V (因为冻结期权重没动
       且优化器状态不该动); 若 m/v 被污染, 那一步的有效步长就会偏大/偏小。
       默认 -1 = 不接管 `--freeze-critic` 的语义 (逐位同改动前)。
    */
    int freezeGames = -1;
    /*
       [2026-11 D8] 样本库落盘/读入。空 = 不存也不读 (逐位同改动前)。

       为什么必须带**口径指纹**: 池里的样本不是自洽的 —— 同一条 state 配上
       "800 sims 采出来的 π" 和 "50 sims 采出来的 π" 是两个不同的监督信号,
       混在一个池里学, 读数就没法归因 (见 chinesechess/docs/optimization_master_plan_2026_11.md D8)。
       指纹不符一律**拒绝加载**并打印两边, 不做"差不多就用"。
    */
    std::string bankSave;
    std::string bankLoad;
    /*
       网络宽度 (默认与 GUI 一致: 64/64)。留出来是为 P1.1 的消融: 一次 A/B 要跑很多局面,
       用 hidden=16/expert=16 的小骨干能把单局时间压下来 (与 bench_diag 的 --hidden/--expert
       同一约定)。**注意**: 宽度是权重文件架构的一部分, 小骨干存的权重不能被 64 的
       模型载入 (Net::load 会拒绝), 反之亦然。
    */
    int hidden = 64;
    int expert = 64;
    /* P1.1 消融开关 */
    bool potentialShaping = true;
    float shapingAlpha = 1.0f;
    bool materialReward = true;
    bool truncationBootstrap = true;
    /* [2026-10 第五轮] ★Z1 先验缓存 (默认开) 与 R-2 混合池材质补齐 (默认关) */
    bool azPriorCache = true;
    bool mixedMaterialDelta = false;
    bool rootNoise = true;
    bool verbose = true;
    /*
       ---- [2026-09] critic/actor 的三组新增旋钮 + 学习节拍 ----
       这三组原来**一个都没有 CLI 开关**(只在测试里直接写成员), 而按本轮对 SAC 的诊断经验,
       "口径类旋钮没有开关" 会导致结论只能靠改源码重编 (踩过"改了源码但二进制没重编")。

       `learnPerEpisode`: 一局结束后做几次批学习。**这是本节拍问题的唯一杠杆** ——
         `RL::PPO::learnFromReplay` 无论抽多少样本都只调一次优化器 (rl/ppo.cpp),
         而每步位移又被逐张量 L2 归一化定死成 ~lr (rl/optimize.h/net.hpp 的 clipGrad),
         所以"把损失/目标乘一个常数"在 PPO 这里**完全无效**, 只有步数能改。
         实测 `--games=20` 的默认值是 **20 步** RMSProp。
       `clampValue`: critic 目标的值域约束。**注释断言的前提是错的** (势能塑形让
         |r'| 上界约 2.34 > 2), 所以"夹住多少"要先量出来 —— 诊断块会打印夹住比例。
         `0` = 关掉, 负数 = 不改 (用类默认 2.0)。
       `clipEps` / `entropyCoef`: PPO 的两个信任域/熵旋钮 (默认 0.2 / 0.01),
         `<0` = 不改。
    */
    int learnPerEpisode = 1;
    float clampValue = -1.0f;
    float clipEps = -1.0f;
    float entropyCoef = -1.0f;
    /* [2026-10 第五轮] `--lr=F`: `<0` = 不改 (用类默认 0.001), 见 main 里那段说明 */
    float learningRate = -1.0f;
    /*
       ---- [2026-10 第五轮] 冻结 critic (`--freeze-critic=0|1`, 默认 0) ----
       背景: chinesechess/docs/token_moe_agent_2026_10.md §6.0.1 的混搭消融 —— 一次 800 模拟的自我
       对弈微调之后 actor 与 critic **双双变差**。叶子估值用的就是 critic, 所以这个开关
       的作用是"只调策略" (实现: rl/ppo.cpp 的 applyGradients 里走 lr=0 的同一条
       RMSProp 调用, 位移为 0 且顺带清零梯度)。默认关 ⇒ 既有训练路径逐位不变。
    */
    bool freezeCritic = false;
    /*
       ---- [2026-10] MoE 负载均衡: 无辅助损失偏置 (Loss-Free Balancing) ----
       背景 (为什么 PPO 这条骨干需要它): 本工程实测过**只靠辅助损失 `moeAuxCoef` 拉不平
       负载** —— 在同一批真实棋局状态上 `coef` 开到 10, MaxVio 仍恒为理论最大值 3.000、
       有效专家 1.00 (根因: 辅助损失的梯度正比于饿死专家自己的门控概率 ≈0, 放大系数乘的
       仍是 0)。把均衡的作用点从"梯度"换到"top-k 的 argmax 比较项"之后, 同一实验里
       MaxVio 0.29~0.32、有效专家 4.00。见 chinesechess/docs/moe_gate_experiment_2026_10.md 的 [3b]。

       `lossFreeBiasRate` 的刻度坑: 论文推荐 0.001, 但那是在"学习步密集"的前提下。
       本工程的节拍很稀疏 (默认一局一步 RMSProp), 所以默认给 0.01 (与上面那份实验一致)。
       `0` = 不改 (用 agent 的类默认)。
    */
    bool  lossFreeBias = false;
    float lossFreeBiasRate = -1.0f;
    bool  auxCoefGiven = false;
    float auxCoef = -1.0f;
    /*
       ---- [2026-10] 骨干与梯度裁剪口径 ----
       `backbone`: "tb" (默认, 界面现役) / "mlp" / "layer" (无 MHA 的廉价专家)。
         三支走同一个 `makeMoeLayer` 工厂, 所以除了专家类型之外逐行相同。
       `gradClip`: "legacy" (默认 = 老行为) / "global" / "none"。见 rl/optimize.h。
         为什么必须做成开关: 老口径 `clipGrad` 的真实语义是"逐张量梯度归一化到单位长度",
         它把梯度大小的信息完全抹掉 (实测: 尺度 1 与 1e6 的梯度, 一步之后 |Δw| 相同) ——
         不做成一个可切换的口径, "关掉裁剪"的对照就只能靠改源码重编。
    */
    std::string backbone = "tb";
    /*
       [2026-12-26] CoT 档位 (0=关 1=全开 2=只复核 3=只候选带); **-1 = 没给 ⇒ 按骨干取**
       (tok-moe / tok-moe-shared ⇒ 2, 其余 ⇒ 0) —— 与界面/台架同一套默认。
    */
    int cot = -1;
    std::string gradClip = "legacy";
    float gradClipNorm = 1.0f;
    /*
       ---- [2026-10] 序列专家的两个旋钮 (补上: `rl/ppo.cpp` 的
       `setExpertPosMode` 注释里早就写着 `train_ppo --backbone=seq --pos=rope`,
       而这条参数一直没接 —— 没接的后果是"以为在用 2d/rope 训练, 其实用 1d",
       本工程把这类"设了却没生效"列为最贵的一类错)。
         * `posKey`   : "1d"(默认 = 老行为) / "2d"(可学 10 行+9 列) / "rope"(无参数);
         * `dropoutP` : <0 = 不调用 (默认), >=0 = 显式设置 (0 = 关闭)。
       两者都**只在 seq 骨干上有效**, 其它骨干会响亮失败 (转发接口返回 false)。
    */
    std::string posKey;
    float dropoutP = -1.0f;
    /*
       [2026-10 第五轮] 只对 `--backbone=seq-mlp` 生效 (见 rl/ppo.h):
         --seq-tok=N      seq trunk 的 token 宽度 (0 = 用 --expert);
         --seq-adapt=0|1  是否插入全局摘要适配层 (默认 1; 0 = 纯 seq->MoE 对照臂)。
       其它骨干会**响亮失败**, 与 --pos / --dropout 同一条纪律。
    */
    int seqTok = 0;
    bool seqAdapt = true;
    /* [2026-11 C4/C5] 只对 tok-moe-shared 生效 (见构造处那段说明) */
    bool hierPolicy = false;
    bool thinkingHead = false;
    bool fuseLeaf = false;
    /*
       [2026-10 第五轮] 只对 `--backbone=tok-moe` 生效 (见 rl/ppo.h):
         --token-e=N / --token-k=N / --token-blocks=last|all / --token-aux=X。
       其它骨干会**响亮失败**, 与 --seq-tok 同一条纪律。
    */
    int tokenE = 4;
    int tokenK = 1;
    bool tokenLastOnly = true;
    float tokenAux = 0.0f;
    bool tokenGiven = false;
    /*
       [2026-12] 只对 `--backbone=seq-loop` 生效: 1 个块应用 loopK 次 (权重共享),
       见 rl/ppo.h 的 SeqLoop 与 chinesechess/docs/loop_transformer_agent_2026_12.md。
       其它骨干会**响亮失败**, 与 --token-* 同一条纪律; seq-loop 上必须 >= 1。
    */
    int loopK = 0;
    bool loopGiven = false;
    /*
       ---- [2026-10 第四轮] 混合对手训练 (用户口径) ----
       "实现 mcts, abagent-1,2,3,4 混合对局, mcts 对局数量占 50%, 其余 abagent 平分,
        按照均匀分布采样选择 agent 对弈训练"。
         * `mixedOpponents=false` (默认) ⇒ **纯自对弈, 与改动前逐位相同**;
         * `mctsShare` 给 MCTS, 剩下的平分给深度 1..`abMaxDepth` 的 AB;
         * 对手的手**不进学习方的样本** (只推进局面), 见 ppomcts_agent.h 那一节。
    */
    bool mixedOpponents = false;
    float mctsShare = 0.5f;
    int opponentMctsSims = 800;   /* = 界面 MCTS agent 的预算 (MCTS_SIMS) */
    int abMaxDepth = 4;
    /* [2026-12-19 §T11] 只放深度 >= abMinDepth 的 AB 档 (默认 1 = 老行为);
       `--ab-min-depth=4` ⇒ 对手池**只放最强那一档** */
    int abMinDepth = 1;
    /*
       ---- [2026-10 第六轮] 训练侧防漂移的三个开关 (全部默认关) ----
       理由与量纲见 `src/ppomcts_agent.h` 同名成员那一节; 这里只放命令行口径:
         * `--pfsp[=1]` + `--pfsp-eta/-mcts-floor/-min-share/-refresh`:
           混合对手池从均匀分布改成前沿采样 (只改权重, 不改采样器);
         * `--filter-top1=X` / `--filter-value-abs=X`: 入池前的样本过滤;
         * `--value-mix-search=X`: 终局目标与搜索根 Q 的混合比 β。
       不传这些参数时训练路径与改动前**逐位相同**。
    */
    bool pfsp = false;
    float pfspEta = 2.0f;
    float pfspMctsFloor = 0.5f;
    float pfspMinShare = 0.05f;
    int pfspRefresh = 1;
    float filterTop1 = 0.0f;
    float filterValueAbs = 0.0f;
    float valueMixSearch = 0.0f;
    /*
       ================================================================
       [2026-12-20 R1] **训练侧的叶子估值口径**（自对弈标签的来源）
       ================================================================
       为什么必须显式给: 本工具原来是 `PPOMCTSAgent ag(..., 1.414f, ...)` 直接构造 ——
       于是训练时的自对弈搜索一直跑在
         * `leafHandBlend = 0`（类默认 = **critic 叶子**）与
         * `c_puct = 1.414`（2026-12 之前的探索常数）
       这一对**旧口径**上，而界面/评测是 `b=1.0`（纯手工评估 `evaluatePositional()`）+ `c_puct=0.7`
       ⇒ **2026-12 把叶子估值修好之后，训练侧从来没吃到过那三处修正**。
       而 R1 的核心假设正是"标签来自自己的自对弈搜索，那个搜索比 SFT 先验更弱" ——
       要检验它，先得让标签源跑在**生产口径**上。
         * `--leaf-protocol=legacy`（默认）：原样（b=0 / c_puct=1.414）⇒ 既有读数逐位不变；
         * `--leaf-protocol=prod`  ：b=1.0 + c_puct=0.7（+ 类默认 K=2.0 / `evaluatePositional()`）；
         * `--hand-blend=F` / `--cpuct=F`：逐项覆盖（-1 / 0 = 不覆盖）。
       ⚠ 只影响**训练时的自对弈搜索**（= 标签与轨迹的来源）；不改网络结构、不改权重布局。
    */
    std::string leafProtocol = "legacy";
    /* [2026-12] 策略目标: distill (默认 = 监督蒸馏) | ppo (真 PPO: 裁剪代理 + GAE) */
    std::string objective = "distill";
    float gaeLambda = -1.0f;     /* <0 = 不改 (用 RL::PPO 的默认 0.95) */
    /*
       [2026-12-24 P9] VECT 截断: --gae-horizon=L (L>0) 把 GAE 求和截断到 L 步;
       0 = 整条轨迹 (现状)。与 --gae-lambda 正交: λ 改每步折扣, L 改能看多远。
    */
    int gaeHorizon = 0;
    /*
       [2026-12-23] 真 PPO 的三个优化旋钮:
         --critic-every=K     critic 每 K 个优化器步才更一次 (1 = 每步都更);
         --adv-drop-below=X   A < X 的样本直接不学 (AWR 式"只学更好的数值");
         --adv-beta=B         AWR 式权重 w = exp(clamp(A/β)) 乘在策略梯度上 (B>0 才开).

       [2026-12-24 **P13**] **默认值已切到测到的那一配**（用户拍板）:
         --adv-source=searchq  +  --adv-beta=1.0  +  --adv-drop-below=0
       依据（docs/opt_ledger_2026_12.md §1/§7）:
         * 优势基线换**搜索根 Q** + AWR 权重: 4 粒 41.8% vs 控制臂 36.1%
           = +5.7pp（t=3.97, df=6, p<0.01）; 头对头 56.2% 胜 SFT 起点（t=+2.04）。
         * 这两半必须一起用: 只换基线 36.5%（t=0.17）、只加权 38.2%（t=1.33）。
         * `--adv-drop-below=0` **单独看是中性的**（+0.8pp, t=0.17），漏在那一配里是
           因为 4 粒臂全都带着它 ⇒ 默认也带上, 保证"默认 = 量到的那一配"。
       要复现**默认切换之前**的控制臂（critic 基线、无权重、不丢弃、旧 β=0）:
         --adv-source=critic --adv-beta=0 --adv-drop-below=-1e30
       ⚠ 库里的默认值**没动**（`RL::PPO::ppoAdvSource = 0` / `ppoAdvBeta = 0` /
         `ppoAdvDropBelow = -1e30`）—— 只有 `train_ppo` 这个命令行入口换了默认,
         所以直接调库的测试与 GUI 路径逐位不变。
    */
    int   criticEvery = 1;
    float advDropBelow = 0.0f;       /* [P13] 默认带 AWR 丢弃门槛 (旧口径: --adv-drop-below=-1e30) */
    float advBeta = 1.0f;            /* [P13] 默认 AWR 权重 β=1.0 (旧口径: --adv-beta=0) */
    /*
       [2026-12-24 P12] β 退火: `--adv-beta-start=B0 --adv-beta-episodes=K`
       ⇒ β 从 B0 线性降到 `--adv-beta` 的值, 用 K 局走完 (K=0 或没给 B0 = 不退火)。
    */
    float advBetaStart = 0.0f;
    int   advBetaEpisodes = 0;
    /*
       [2026-12-24 P11] 优势标准化口径: `--adv-normalize-batch=1` = **批内**
       (默认 0 = 局内, 与改动前逐位相同)。见 rl/ppo.h 的 ppoAdvNormalizeBatch 注释。
    */
    int   advNormalizeBatch = -1;      /* <0 = 不改 (保持库默认 false) */
    /*
       [2026-12-23 N1] 优势的基线: "searchq" (默认, = GAE(搜索根 Q)) | "critic" (GAE(V_critic))
       [2026-12-24 P13] 默认从 critic 换成 searchq (读数见上面那段注释)。
    */
    std::string advSource = "searchq";
    float overrideHandBlend = -1.0f;
    float overrideCpuct = -1.0f;
    /*
       [2026-10 第六轮] 混合对手里的 MCTS 走 `std::rand()` (time 播种) ⇒ 不播种时
       "同一 seed 两次跑出不同对局", PFSP 的权重跟着不同。打开它 = 每局按 seed 播种,
       语义与 `bench_agent_arena --seed-mcts-rng` 完全相同。**默认关** (改动前口径)。
    */
    bool seedMctsRng = false;
    /*
       [2026-10 第七轮] **冻结快照对手**: 把一份历史权重 (`--snapshot=<prefix>`) 载进
       一个同构的 PPO 实例, 接成对手池里的一档 (`abDepth = -2`)。
       它是唯一"会跟着你一起变强"的参照 —— AB/MCTS 是脚本型陪练, 强度不随你成长。
         * `snapshotShare` : 初始份额 (会与池里其它档一起归一化; PFSP 打开时会被重排);
         * `snapshotSims`  : 快照每手的模拟预算 (<=0 ⇒ 用 --sims)。
       ⚠ 权重必须与当前 `--backbone` 同构, 否则 `loadModel` **响亮失败**并退出。
    */
    std::string snapshotPrefix;
    float snapshotShare = 0.25f;
    int snapshotSims = 0;
};

Cfg g_cfg;

/* ============================================================
 *  参数
 * ============================================================ */
bool parseArgs(int argc, char **argv)
{
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        const char *eq = std::strchr(argv[i], '=');
        std::string k = a;
        std::string v;
        if (eq != nullptr) {
            k = a.substr(0, (std::size_t)(eq - argv[i]));
            v = a.substr((std::size_t)(eq - argv[i]) + 1);
        }
        if (k == "--games")  { g_cfg.games  = std::atoi(v.c_str()); }
        else if (k == "--sims")  { g_cfg.sims  = std::atoi(v.c_str()); }
        else if (k == "--moves") { g_cfg.moves = std::atoi(v.c_str()); }
        else if (k == "--quality-gate") { g_cfg.qualityGate = std::atoi(v.c_str()); }
        else if (k == "--max-draw-rate") { g_cfg.maxDrawRate = std::atoi(v.c_str()); }
        else if (k == "--min-decisive-rate") { g_cfg.minDecisiveRate = std::atoi(v.c_str()); }
        else if (k == "--quality-gate-strict") { g_cfg.qualityGateStrict = std::atoi(v.c_str()); }
        else if (k == "--opening") { g_cfg.opening = std::atoi(v.c_str()); }
        else if (k == "--seed")  { g_cfg.seed = (unsigned)std::strtoul(v.c_str(), nullptr, 10); }
        else if (k == "--load")  { g_cfg.loadPrefix = v; }
        else if (k == "--save")  { g_cfg.savePrefix = v; }
        else if (k == "--csv")   { g_cfg.csvPrefix = v; }
        else if (k == "--replay") { g_cfg.replayBatch = std::atoi(v.c_str()); }
    else if (k == "--replay-capacity") { g_cfg.replayCapacity = std::atoi(v.c_str()); }
        else if (k == "--hidden") { g_cfg.hidden = std::atoi(v.c_str()); }
        else if (k == "--expert") { g_cfg.expert = std::atoi(v.c_str()); }
        else if (k == "--temp-root")  { g_cfg.tempRoot = (float)std::atof(v.c_str()); }
        else if (k == "--temp-final") { g_cfg.tempFinal = (float)std::atof(v.c_str()); }
        else if (k == "--shaping-alpha") { g_cfg.shapingAlpha = (float)std::atof(v.c_str()); }
        else if (k == "--no-shaping") { g_cfg.potentialShaping = false; }
        else if (k == "--no-material-reward") { g_cfg.materialReward = false; }
        else if (k == "--no-bootstrap") { g_cfg.truncationBootstrap = false; }
        /* [2026-10 第五轮] ★Z1: 切回"每次展开都重算"的改动前口径 (A/B 的对照臂) */
        else if (k == "--no-az-cache") { g_cfg.azPriorCache = false; }
        /* [2026-10 第五轮] R-2: 混合对局里补齐"对手那一手造成的材质变化" */
        else if (k == "--mixed-material-delta") { g_cfg.mixedMaterialDelta = true; }
        else if (k == "--no-root-noise") { g_cfg.rootNoise = false; }
        /* [2026-12-20 R1] 训练侧叶子口径: legacy(默认) / prod(= 界面口径 b=1.0 + c_puct=0.7) */
        else if (k == "--leaf-protocol") { g_cfg.leafProtocol = v; }
        else if (k == "--objective") { g_cfg.objective = v; }
        else if (k == "--gae-lambda") { g_cfg.gaeLambda = (float)std::atof(v.c_str()); }
        else if (k == "--gae-horizon") { g_cfg.gaeHorizon = std::atoi(v.c_str()); }
        else if (k == "--adv-beta-start") { g_cfg.advBetaStart = (float)std::atof(v.c_str()); }
        else if (k == "--adv-beta-episodes") { g_cfg.advBetaEpisodes = std::atoi(v.c_str()); }
        else if (k == "--adv-normalize-batch") { g_cfg.advNormalizeBatch = std::atoi(v.c_str()); }
        else if (k == "--critic-every") { g_cfg.criticEvery = std::atoi(v.c_str()); }
        else if (k == "--adv-drop-below") { g_cfg.advDropBelow = (float)std::atof(v.c_str()); }
        else if (k == "--adv-beta") { g_cfg.advBeta = (float)std::atof(v.c_str()); }
        else if (k == "--adv-source") { g_cfg.advSource = v; }
        else if (k == "--hand-blend") { g_cfg.overrideHandBlend = (float)std::atof(v.c_str()); }
        else if (k == "--cpuct") { g_cfg.overrideCpuct = (float)std::atof(v.c_str()); }
        else if (k == "--learn-per-episode") { g_cfg.learnPerEpisode = std::atoi(v.c_str()); }
        /*
           [2026-10 第五轮] **`--lr=F`** —— 学习率。

           ⚠ 为什么现在才加: `chinesechess/docs/token_moe_agent_2026_10.md` §6.0 的 rl3/rl4/rl5 三档在
           命令行里写的是 `--lr=0.0002`, 但这个开关**以前根本不存在** ⇒ 那三档其实全部跑在
           类默认的 0.001 上 (程序只打了一行 `[警告] 未知参数: --lr=...`, 而报告里没有任何
           一行能反映它)。这正是"参数写了但没生效"这一族事故的又一例 —— 与
           chinesechess/docs/expert_width_search_2026_10.md §6 的宏事故同源。
           所以: 现在它是**真开关** (打印在配置那几行里), 并且 `<=0` 表示"不改默认"。
        */
        else if (k == "--lr") { g_cfg.learningRate = (float)std::atof(v.c_str()); }
        else if (k == "--clamp") { g_cfg.clampValue = (float)std::atof(v.c_str()); }
        else if (k == "--clip-eps") { g_cfg.clipEps = (float)std::atof(v.c_str()); }
    else if (k == "--masked") { g_cfg.maskedTrainHead = std::atoi(v.c_str()); }
    else if (k == "--reuse-target") { g_cfg.reuseTarget = std::atoi(v.c_str()); }
    else if (k == "--recent-share") { g_cfg.recentShare = (float)std::atof(v.c_str()); }
    else if (k == "--recent-window") { g_cfg.recentWindow = std::atoi(v.c_str()); }
    else if (k == "--refresh-old-prob") { g_cfg.refreshOldProb = std::atoi(v.c_str()); }
    else if (k == "--adam") { g_cfg.useAdam = std::atoi(v.c_str()); }
    else if (k == "--decay") { g_cfg.weightDecay = (float)std::atof(v.c_str()); }
    else if (k == "--lambda") { g_cfg.lambdaReturn = (float)std::atof(v.c_str()); }
    else if (k == "--value-bound") { g_cfg.valueBound = (float)std::atof(v.c_str()); }
    else if (k == "--bounded-head") { g_cfg.boundedHead = std::atoi(v.c_str()); }
    else if (k == "--info-weight") { g_cfg.infoWeight = (float)std::atof(v.c_str()); }
    else if (k == "--reuse-cap") { g_cfg.reuseCap = std::atoi(v.c_str()); }
    else if (k == "--pool-auto") { g_cfg.poolAuto = std::atoi(v.c_str()); }
    else if (k == "--freeze-games") { g_cfg.freezeGames = std::atoi(v.c_str()); }
    else if (k == "--sample-bank") { g_cfg.bankSave = v; }
    else if (k == "--load-bank") { g_cfg.bankLoad = v; }
        else if (k == "--entropy") { g_cfg.entropyCoef = (float)std::atof(v.c_str()); }
        else if (k == "--lossfree-bias") { g_cfg.lossFreeBias = (std::atoi(v.c_str()) != 0); }
        else if (k == "--lossfree-bias-rate") {
            g_cfg.lossFreeBiasRate = (float)std::atof(v.c_str());
        }
        else if (k == "--aux-coef") { g_cfg.auxCoef = (float)std::atof(v.c_str()); g_cfg.auxCoefGiven = true; }
        /*
           [2026-10] 骨干与梯度裁剪口径 (见 rl/ppo.h 顶部 / rl/optimize.h 的 GradClipMode)。
           `--backbone=layer` 是新加的无 MHA 廉价专家那一支 —— 与 TB 那一支的**唯一**差别
           就是专家类型 (同一个工厂 makeMoeLayer), 所以直接可做受控对照。
        */
        else if (k == "--backbone") { g_cfg.backbone = v; }
        else if (k == "--cot") { g_cfg.cot = std::atoi(v.c_str()); }
        else if (k == "--pos") { g_cfg.posKey = v; }
        else if (k == "--dropout") { g_cfg.dropoutP = (float)std::atof(v.c_str()); }
        else if (k == "--seq-tok") { g_cfg.seqTok = std::atoi(v.c_str()); }
        else if (k == "--seq-adapt") { g_cfg.seqAdapt = (std::atoi(v.c_str()) != 0); }
    else if (k == "--hier")  { g_cfg.hierPolicy   = (std::atoi(v.c_str()) != 0); }
    else if (k == "--think") { g_cfg.thinkingHead = (std::atoi(v.c_str()) != 0); }
    else if (k == "--fuse")  { g_cfg.fuseLeaf     = (std::atoi(v.c_str()) != 0); }
    else if (k == "--token-e")     { g_cfg.tokenE = std::atoi(v.c_str()); g_cfg.tokenGiven = true; }
    else if (k == "--token-k")     { g_cfg.tokenK = std::atoi(v.c_str()); g_cfg.tokenGiven = true; }
    else if (k == "--token-blocks") {
        g_cfg.tokenLastOnly = (v != "all");
        g_cfg.tokenGiven = true;
    }
    else if (k == "--token-aux")   { g_cfg.tokenAux = (float)atof(v.c_str()); g_cfg.tokenGiven = true; }
    /* [2026-12] 循环深度 (只对 --backbone=seq-loop 生效) */
    else if (k == "--loop-k")      { g_cfg.loopK = std::atoi(v.c_str()); g_cfg.loopGiven = true; }
        /*
           [2026-10 第四轮] 混合对手池 (见 Cfg 那一节)。`--opponents=mixed` 打开,
           其余三个参数只在打开时生效 (不开时它们不影响任何行为)。
        */
        else if (k == "--opponents") { g_cfg.mixedOpponents = (v == "mixed" || v == "1"); }
        else if (k == "--mcts-share") { g_cfg.mctsShare = (float)std::atof(v.c_str()); }
        else if (k == "--opponent-mcts-sims") { g_cfg.opponentMctsSims = std::atoi(v.c_str()); }
        else if (k == "--ab-max-depth") { g_cfg.abMaxDepth = std::atoi(v.c_str()); }
        else if (k == "--ab-min-depth") { g_cfg.abMinDepth = std::atoi(v.c_str()); }
        /*
           [2026-10 第六轮] 训练侧防漂移的开关 (见 Cfg 里那一节的说明)。
           `--pfsp` 可以不带值 (不带值 = 打开), 所以同时认 "--pfsp" 与 "--pfsp=1"。
        */
        else if (k == "--pfsp") { g_cfg.pfsp = (v.empty() || v == "1" || v == "mixed"); }
        else if (k == "--pfsp-eta") { g_cfg.pfspEta = (float)std::atof(v.c_str()); }
        else if (k == "--pfsp-mcts-floor") { g_cfg.pfspMctsFloor = (float)std::atof(v.c_str()); }
        else if (k == "--pfsp-min-share") { g_cfg.pfspMinShare = (float)std::atof(v.c_str()); }
        else if (k == "--pfsp-refresh") { g_cfg.pfspRefresh = std::atoi(v.c_str()); }
        else if (k == "--filter-top1") { g_cfg.filterTop1 = (float)std::atof(v.c_str()); }
        else if (k == "--filter-value-abs") { g_cfg.filterValueAbs = (float)std::atof(v.c_str()); }
        else if (k == "--value-mix-search") { g_cfg.valueMixSearch = (float)std::atof(v.c_str()); }
        else if (k == "--seed-mcts-rng") { g_cfg.seedMctsRng = (v.empty() || v != "0"); }
        else if (k == "--snapshot") { g_cfg.snapshotPrefix = v; }
        else if (k == "--snapshot-share") { g_cfg.snapshotShare = (float)std::atof(v.c_str()); }
        else if (k == "--snapshot-sims") { g_cfg.snapshotSims = std::atoi(v.c_str()); }
        else if (k == "--grad-clip") { g_cfg.gradClip = v; }
        else if (k == "--grad-clip-norm") { g_cfg.gradClipNorm = (float)std::atof(v.c_str()); }
        /*
           [2026-10 第五轮] 冻结 critic (见 rl/ppo.h 的 freezeCritic): RL 微调时只动策略。
           存在理由: 800 模拟自我对弈那一档的混搭消融显示 actor/critic 双双变差。
        */
        else if (k == "--freeze-critic") { g_cfg.freezeCritic = (std::atoi(v.c_str()) != 0); }
        else if (k == "--quiet") { g_cfg.verbose = false; }
        else if (k == "--help" || k == "-h") {
            std::printf(
                "用法: train_ppo [--games=N] [--sims=N] [--moves=N] [--opening=N]\n"
                "                 [--load=PREFIX] [--save=PREFIX] [--csv=PREFIX] [--seed=N]\n"
                "                 [--hidden=N] [--expert=N] [--replay=N]\n"
                "                 [--temp-root=F] [--temp-final=F]\n"
                "                 [--no-shaping] [--shaping-alpha=F] [--no-material-reward]\n"
                "                 [--no-bootstrap] [--no-root-noise] [--quiet]\n"
                "                 [--no-az-cache] [--mixed-material-delta]\n"
                "                 [--cot=0|1|2|3]         思维链档位 (0=关 1=全开 2=只复核 3=只候选带);\n"
                "                                          不给则按骨干取: tok-moe/tok-moe-shared => 2, 其余 0\n"
                "                 [--learn-per-episode=K] 每局几次批学习 (默认 1; 见头文件)\n"
                "                 [--replay-capacity=N]   回放池容量 (0=默认 20000; D4 的 A/B 用)\n"
                "                 [--reuse-target=K]      每新增一条样本学几次 (默认 1 = 改动前; D2)\n"
                "                 [--sample-bank=FILE]    训练结束把回放池**落盘** (D8; 带口径指纹)\n"
                "                 [--load-bank=FILE]      训练开始把样本库读进池 (D8; 指纹不符即拒载)\n"
                "                 [--masked=0|1] [--recent-share=F] [--recent-window=N]\n"
                "                 [--refresh-old-prob=0|1] [--adam=0|1] [--decay=F] [--lambda=F]\n"
                "                 [--value-bound=F]       读侧上界 V=L·tanh(raw/L) (0=关; M2b)\n"
                "                 [--bounded-head=0|1]    critic 输出层换 Tanh (结构性 |V|<1; M2c)\n"
                "                 [--info-weight=W]       信息量加权抽样 w=1+W·|target| (0=关; D6)\n"
                "                 [--reuse-cap=K]         每条样本最多被抽 K 次 (0=不限; D7)\n"
                "                 [--pool-auto=0|1]       池容量按 reuseTarget 对齐 (1=开; D4)\n"
                "                 [--freeze-games=K]      前 K 局冻结 critic (Q3 的 Adam 污染检验)\n"
                "                 [--lr=F]                学习率 (默认类内值 0.001; 现在**真的**生效)\n"
                "                 [--clamp=F] [--clip-eps=F] [--entropy=F]\n"
                "                 [--aux-coef=F]          MoE 辅助损失系数 (默认 0.1)\n"
                "                 [--lossfree-bias=0|1]   无辅助损失偏置均衡 (默认 0 = 关)\n"
                "                 [--lossfree-bias-rate=F] 它的步长 (默认 0.01; 见 Cfg 的刻度坑)\n"
                "                 [--backbone=tb|mlp|layer|seq|conv|conv-dense|conv-seq|seq-mlp|tok-moe|seq-plain|seq-loop]\n"
                "                                          专家骨干 (默认 tb = 界面现役;\n"
                "                                          seq = 真正的序列 Transformer, 见 rl/seq_transformer.hpp;\n"
                "                                          seq-mlp = seq提特征 + 全局摘要适配 -> MoE(MLP专家);\n"
                "                                          tok-moe = seq + **token 级 MoE** (每格各自路由的 FFN))\n"
                "                 [--pos=1d|2d|rope]      序列专家的位置编码 (默认 1d = 老行为;\n"
                "                                          只对 seq / seq-mlp 有效, 其它骨干响亮失败)\n"
                "                 [--dropout=F]           序列专家的 dropout (默认不调用 = 关闭)\n"
                "                 [--seq-tok=N]           seq-mlp 的 trunk token 宽度 (默认 0 = --expert)\n"
                "                 [--seq-adapt=0|1]       seq-mlp 是否插入全局摘要适配层 (默认 1;\n"
                "                                          0 = 纯 seq->MoE 对照臂)\n"
                "                 [--token-e=N]           tok-moe 的每层专家数 (默认 4)\n"
                "                 [--token-k=N]           tok-moe 每 token 选几个 (默认 1, 1<=K<=E)\n"
                "                 [--token-blocks=last|all] tok-moe 只换最后一层 block (默认) / 每层都换\n"
                "                 [--token-aux=F]         tok-moe 的 Switch 辅助损失系数 (默认 0 = 只用\n"
                "                                          loss-free 偏置均衡)\n"
                "                 [--loop-k=N]            seq-loop 的循环深度 (1 个块应用 N 次, 权重共享;\n"
                "                                          必须 >=1, 2 = A2 臂; 见 chinesechess/docs/loop_transformer_agent_2026_12.md)\n"
                "                 [--opponents=mixed]     [2026-10] **混合对手训练**: 每局抽一个对手\n"
                "                                         (MCTS 占 --mcts-share, 其余平分给 AB-L1..--ab-max-depth)\n"
                "                 [--mcts-share=F]        MCTS 的对局占比 (默认 0.5)\n"
                "                 [--opponent-mcts-sims=N] MCTS 对手每手的模拟次数 (默认 800 = 界面 MCTS)\n"
                "                 [--ab-max-depth=N]      AB 对手的最高深度 (默认 4 ⇒ L1..L4 各 12.5%)\n"
                "                 [--leaf-protocol=legacy|prod] [--hand-blend=F] [--cpuct=F]\n"
"                       [2026-12-20 R1] 训练侧**叶子估值口径** (自对弈标签的来源):\n"
"                       legacy(默认) = 类默认 (b=0 critic 叶子 + c_puct=1.414);\n"
"                       prod = 界面/评测口径 (b=1.0 手工评估 + c_puct=0.7);\n"
"                       --hand-blend/--cpuct 逐项覆盖 (-1/0 = 不覆盖)\n"
"                 [--grad-clip=legacy|global|none] [--grad-clip-norm=F]\n"
                "                 [--freeze-critic=0|1]   冻结 critic (只更新 actor; 默认 0)\n");
            return false;
        } else {
            std::printf("[警告] 未知参数: %s (--help 看用法)\n", argv[i]);
        }
    }
    if (g_cfg.games < 1) { g_cfg.games = 1; }
    if (g_cfg.moves < 1) { g_cfg.moves = 1; }
    return true;
}

const char *resultName(int r)
{
    if (r == Chess::RESULT_RED_WIN) { return "红胜"; }
    if (r == Chess::RESULT_BLACK_WIN) { return "黑胜"; }
    if (r == Chess::RESULT_DRAW) { return "和"; }
    return "未终局";
}

const char *endKindName(int k)
{
    switch (k) {
    case RL::Diag::END_MATE:               return "将杀";
    case RL::Diag::END_DRAW_REPEAT:        return "重复和";
    case RL::Diag::END_DRAW_NO_CAPTURE60:  return "限着和";
    case RL::Diag::END_TRUNCATED:          return "截断";
    default:                               return "未分类";
    }
}

}  // namespace

/* ============================================================
 *  main
 * ============================================================ */
namespace {

/*
   [2026-10 第七轮] 冻结快照对手: 把 PPOMCTSAgent 包成 `AgentBase`, 用**指定的**模拟
   预算走推理路径 (`selectMove(..., temp=0)`, 不加根噪声 —— 与评测口径一致)。
   为什么需要这层薄壳: `PPOMCTSAgent::getBestMove` 写死了 400 次模拟, 而快照对手的
   预算要能与 `--sims` 对上 (否则"快照 vs 学习方"的等预算前提不成立)。
   (与 `ppo_train_opponents.cpp` 的 `BudgetMcts` 同一种手法: 只在需要它的 TU 里定义。)
*/
class SnapshotPpoOpponent : public AgentBase
{
public:
    SnapshotPpoOpponent(PPOMCTSAgent &a, int sims, const std::string &name)
        : agent(a), sims_(sims > 0 ? sims : 400), name_(name) {}
    Step getBestMove(int color) override { return agent.selectMove(color, sims_, 0.0f); }
    std::string getName() const override { return name_; }

private:
    PPOMCTSAgent &agent;
    int sims_;
    std::string name_;
};

}  // namespace

int main(int argc, char **argv)
{
    if (!parseArgs(argc, argv)) {
        return 0;
    }

    RL::Random::setSeed(g_cfg.seed);
    /* [2026-12-19] 对手池里的 AB/随机开局走 std::rand() ⇒ 也由 --seed 派生
       (同一个 --seed 的两次训练现在逐位一致; docs §10.7)。 */
    RL::Random::setLegacySeed(g_cfg.seed);

    Chess board;
    /*
       ---- [2026-10] 骨干由 --backbone 决定 (默认 tb = 界面现役) ----
       解析失败**直接退出**, 不静默退回 tb —— "以为在跑 mlp 其实跑的是 tb" 这种错
       在本工程里只会表现为"读数不对但没什么异常", 属于最贵的一类错。
    */
    RL::PPO::Backbone bb = RL::PPO::Backbone::TbExperts;
    if (!RL::PPO::parseBackbone(g_cfg.backbone.c_str(), bb)) {
        std::printf("[错误] 未知 --backbone: %s (可选 tb / mlp / layer / seq / conv / "
                    "seq-mlp / tok-moe / seq-plain)\n",
                    g_cfg.backbone.c_str());
        return 2;
    }
    /*
       [2026-10 第五轮 · 下一步实验] `--seq-tok` 现在对 **seq-mlp 与 seq-plain** 都适用
       (两者都只有一个 seq trunk; seq-plain 的 token 宽度同样可调 —— 它就是"单 trunk +
       共享 FFN"那支的宽度旋钮)。`--seq-adapt` 仍然只属于 seq-mlp (那是它的适配层开关)。
    */
    if (bb != RL::PPO::Backbone::SeqThenMlpExperts
        && bb != RL::PPO::Backbone::SeqPlain
        && (g_cfg.seqTok != 0 || !g_cfg.seqAdapt)) {
        std::printf("[错误] --seq-tok 只对 --backbone=seq-mlp / seq-plain 生效, "
                    "--seq-adapt 只对 seq-mlp 生效 (当前 %s)\n",
                    RL::PPO::backboneName(bb));
        return 2;
    }
    if (bb != RL::PPO::Backbone::SeqThenMlpExperts && !g_cfg.seqAdapt) {
        std::printf("[错误] --seq-adapt 只对 --backbone=seq-mlp 生效 (当前 %s)\n",
                    RL::PPO::backboneName(bb));
        return 2;
    }
    /* [2026-10 第五轮] token-MoE 的旋钮只对 --backbone=tok-moe 生效 */
    if (bb != RL::PPO::Backbone::SeqTokenMoe && g_cfg.tokenGiven) {
        std::printf("[错误] --token-e/--token-k/--token-blocks/--token-aux "
                    "只对 --backbone=tok-moe 生效 (当前 %s)\n",
                    RL::PPO::backboneName(bb));
        return 2;
    }
    /*
       [2026-12] 循环深度的旋钮只对 --backbone=seq-loop 生效; 该骨干上必须显式给
       `--loop-k>=1` (不静默退化成"每块应用 1 次" —— 那会把读数混进 seq-plain/seq 臂)。
    */
    if (bb != RL::PPO::Backbone::SeqLoop && g_cfg.loopGiven) {
        std::printf("[错误] --loop-k 只对 --backbone=seq-loop 生效 (当前 %s)\n",
                    RL::PPO::backboneName(bb));
        return 2;
    }
    if (bb == RL::PPO::Backbone::SeqLoop) {
        if (g_cfg.loopK < 1) {
            std::printf("[错误] --backbone=seq-loop 必须给 --loop-k>=1 "
                        "(2 = A2 臂: 1 块应用 2 次; 4 = 双倍算力)\n");
            return 2;
        }
        std::printf("[loop] 循环深度 loopK=%d (1 块应用 %d 次, 权重共享)\n",
                    g_cfg.loopK, g_cfg.loopK);
    }
    /*
       [2026-11 C4/C5] 分层动作分解 / 思考头 —— **只对 tok-moe-shared 生效**,
       而且它们改变参数与权重布局 ⇒ 打开之后必须重训 (存量权重会被结构指纹拒绝)。
       传错骨干就响亮失败, 不要静默变成 no-op。
    */
    const bool isSharedBb = (bb == RL::PPO::Backbone::SeqTokenMoeShared);
    if ((g_cfg.hierPolicy || g_cfg.thinkingHead || g_cfg.fuseLeaf) && !isSharedBb) {
        std::printf("[错误] --hier/--think/--fuse 只对 --backbone=tok-moe-shared 生效 "
                    "(当前 %s)\n", RL::PPO::backboneName(bb));
        return 2;
    }
    PPOMCTSAgent ag(board, g_cfg.hidden, 0.99f, 0.001f, 1.414f, g_cfg.expert, 0.1f, true, bb,
                    0, true, g_cfg.seqTok, g_cfg.seqAdapt,
                    g_cfg.tokenE, g_cfg.tokenK, g_cfg.tokenLastOnly, g_cfg.tokenAux,
                    /*hierPolicy=*/isSharedBb && g_cfg.hierPolicy,
                    /*thinkingHead=*/isSharedBb && g_cfg.thinkingHead,
                    /*boundedCriticHead=*/(g_cfg.boundedHead > 0),
                    /*loopK=*/g_cfg.loopK);
    /*
       [2026-12-18 §T2/§T3/§T5/§T6] **训练口径的环境变量旋钮**（AWR β / 和棋稠密化 /
       fan backward / 三个辅助任务 / β 退火）必须在这里也读一次 —— 本工具也是**直接**
       `PPOMCTSAgent ag(...)` 构造，不走界面的工厂 ⇒ 只写在工厂里的话，这条**常驻训练器**
       上环境变量是**哑的**（"旋钮打下去没反应"）。环境变量全空时一个字节都不改。
       ⚠ 三个辅助头是**建网时**决定的层：它们的开关（CHESS_PPO_AUX_*）必须在进程启动前设好。
    */
    applyTjongTrainingEnv(&ag);
    /*
       [2026-12-20 R1] **训练侧叶子估值口径**（自对弈标签的来源）。
       本工具的 agent 是 `PPOMCTSAgent ag(..., 1.414f, ...)` 直接构造的 ⇒ 两处**旧口径**
       一直生效: `leafHandBlend = 0`（类默认 = critic 叶子）与 `c_puct = 1.414`
       （2026-12 把探索常数改成 0.7 之后，训练侧没跟上）。`--leaf-protocol=prod` 把这两项
       切到界面/评测口径（还有类默认的 `leafHandK=2.0` 与 `evaluatePositional()`）。
       ⚠ 不传 = legacy ⇒ 与改动前逐位相同（既有读数可复现）。
    */
    {
        if (g_cfg.leafProtocol != "legacy" && g_cfg.leafProtocol != "prod") {
            std::printf("[错误] --leaf-protocol=%s 不认识 (可选 legacy | prod)\n",
                        g_cfg.leafProtocol.c_str());
            return 2;
        }
        if (g_cfg.leafProtocol == "prod") {
            ag.leafHandBlend = 1.0f;
            ag.c_puct = 0.7f;
        }
        if (g_cfg.overrideHandBlend >= 0.0f) { ag.leafHandBlend = g_cfg.overrideHandBlend; }
        if (g_cfg.overrideCpuct > 0.0f) { ag.c_puct = g_cfg.overrideCpuct; }
        std::printf("叶子估值: b=%.2f K=%.2f 局面项=%d c_puct=%.2f (%s)\n",
                    (double)ag.leafHandBlend, (double)ag.leafHandK,
                    (int)ag.leafHandPositional, (double)ag.c_puct,
                    (g_cfg.leafProtocol == "prod") ? "prod = 界面口径"
                                                   : "legacy = 类默认 (critic 叶子 + c_puct=1.414)");
        if (g_cfg.leafProtocol == "legacy") {
            std::printf("  ⚠ 训练标签来自**旧口径**的搜索 (b=0 用 critic 当叶子) ⇒ 不是生产/评测口径；"
                        "要生产口径请加 --leaf-protocol=prod\n");
        }
    }
    /*
       [2026-12-26 用户口径] **训练工具的 CoT 档位** —— 与界面口径对齐。
       界面里 token-MoE 那一支带思维链 (2026-12-26 起是完整档), 而本工具原来**根本没有**
       档位旋钮 ⇒ 拿 `--backbone=tok-moe` 训出来的标签永远是不带 CoT 的, 与界面那支不同口径。
       现在加 `--cot=0|1|2|3` (含义与 `bench_agent_arena --cot-ppo-a` 相同: 0=关 1=全开
       2=只复核 3=只候选带), **不给则按骨干取**: tok-moe / tok-moe-shared ⇒ 2 (只复核)。
       ⚠ 台架/训练侧默认给"实测档 (2)"而不是界面的完整档 (1): 带宽轴已量成 No-Go (§11.5);
         要完整档显式 `--cot=1`。
       ⚠ `--cot=0` 仍是"关" ⇒ 与改动前逐位相同 (既有读数可复现)。
    */
    {
        const int cotDefault = (g_cfg.backbone == "tok-moe" || g_cfg.backbone == "tok-moe-shared")
                                   ? 2 : 0;
        const int cot = (g_cfg.cot >= 0) ? g_cfg.cot : cotDefault;
        if (cot < 0 || cot > 3) {
            std::printf("[错误] --cot=%d 不认识 (0=关 1=全开 2=只复核 3=只候选带)\n", cot);
            return 2;
        }
        const bool kCotVerify = true;   /* = chessboard_agentprofile.cpp 的 COT_VERIFY */
        const int  kCotBand   = 4;      /* = 那里的 COT_CANDIDATE_BAND_LEGACY */
        ag.verifyPass   = (cot == 1 || cot == 2) && kCotVerify;
        ag.candidateBand = (cot == 1 || cot == 3) ? kCotBand : 0;
        std::printf("CoT 档位: %d (%s) | 复核=%d | 候选带宽=%d%s\n", cot,
                    (g_cfg.cot >= 0) ? "命令行显式" : "按骨干取默认",
                    (int)ag.verifyPass, ag.candidateBand,
                    (cot == 0) ? " —— 不带档位 (与界面那支不同口径, 注意别混读数)" : "");
        if (cot > 0) {
            std::printf("  ⇒ 训练标签的搜索会按档位**多花**模拟 (复核 2xS/8; 候选带再加 2xS/8);"
                        " 想等总模拟对照请自己把 --sims 降下来\n");
        }
    }
    /*
       [2026-12] **策略目标分家** (评估: chinesechess/docs/ppo_vs_distill_split_2026_12.md):

         distill (默认) = 监督蒸馏: `dL/dz = p − t` (t = 搜索访问分布), 无优势项。
                          这就是过去几年被叫作 "PPO" 的那条路径 —— **默认逐位不变**。
         ppo            = 真 PPO: 只对**实际走过的那一手**定义 `rho = p(a)/p_old(a)`, 用
                          `gaeAdvantages` 算优势, 套裁剪代理 `min(rho·A, clip(rho)·A)`。
    */
    {
        if (g_cfg.objective != "distill" && g_cfg.objective != "ppo") {
            std::printf("[错误] --objective=%s 不认识 (可选 distill | ppo)\n",
                        g_cfg.objective.c_str());
            return 2;
        }
        ag.ppo.policyObjective = (g_cfg.objective == "ppo")
                                     ? RL::PPO::PolicyObjective::ClippedPpo
                                     : RL::PPO::PolicyObjective::Distill;
        if (g_cfg.gaeLambda >= 0.0f) { ag.ppo.ppoGaeLambda = g_cfg.gaeLambda; }
        if (g_cfg.criticEvery > 1) { ag.ppo.ppoCriticEvery = g_cfg.criticEvery; }
        if (g_cfg.advDropBelow > -1.0e29f) { ag.ppo.ppoAdvDropBelow = g_cfg.advDropBelow; }
        if (g_cfg.advBeta > 0.0f) { ag.ppo.ppoAdvBeta = g_cfg.advBeta; }
        if (g_cfg.advSource == "searchq") { ag.ppo.ppoAdvSource = 1; }
        else if (g_cfg.advSource != "critic") {
            std::printf("[错误] --adv-source=%s 不认识 (可选 critic | searchq)\n",
                        g_cfg.advSource.c_str());
            return 2;
        }
        /*
           ⚠ 这一行**必须**跟在 advSource 的 if/else if 之后: 第一版插在 `if` 与
           `else if` 之间, 于是 else 挂到了本行的 `if (gaeHorizon > 0)` 上 ——
           `--adv-source=searchq --gae-horizon=0` 直接被判成"不认识 searchq"
           (读数: train_exit=2, 日志一句 `[错误] --adv-source=searchq 不认识`)。
        */
        if (g_cfg.gaeHorizon > 0) { ag.ppo.ppoGaeHorizon = g_cfg.gaeHorizon; }
        if (g_cfg.advNormalizeBatch >= 0) {
            ag.ppo.ppoAdvNormalizeBatch = (g_cfg.advNormalizeBatch != 0);
        }
        /*
           [2026-12-24 P12] β 退火: 起点 + 退火局数都给了才生效; 终点就是 --adv-beta 的值
           (没给 --adv-beta 时 ppoAdvBeta 是 0 ⇒ 退到 0 = 最后关掉选择 —— 那不是本意,
           所以这里要求 advBeta > 0 才算配上, 否则**响亮拒绝**而不是静默退成 0)。
        */
        if (g_cfg.advBetaStart > 0.0f || g_cfg.advBetaEpisodes > 0) {
            if (!(g_cfg.advBeta > 0.0f) || g_cfg.advBetaEpisodes <= 0 ||
                !(g_cfg.advBetaStart > 0.0f)) {
                std::printf("[错误] β 退火要同时给: --adv-beta>0 (终点) / --adv-beta-start>0 (起点)"
                            " / --adv-beta-episodes=K>0 (退火局数)\n");
                return 2;
            }
            ag.ppo.ppoAdvBetaStart = g_cfg.advBetaStart;
            ag.ppo.ppoAdvBetaTarget = g_cfg.advBeta;   /* 没有退火时 ppoAdvBeta 就是终点 */
            ag.ppo.ppoAdvBetaAnnealEpisodes = g_cfg.advBetaEpisodes;
        }
        if (ag.ppo.ppoCriticEvery > 1 || ag.ppo.ppoAdvBeta > 0.0f ||
            ag.ppo.ppoAdvDropBelow > -1.0e29f) {
            std::printf("  优化旋钮 : critic 每 %d 步更一次 | A 丢弃门槛 %s | AWR 权重 β=%.3f\n",
                        ag.ppo.ppoCriticEvery,
                        (ag.ppo.ppoAdvDropBelow > -1.0e29f)
                            ? (std::to_string((double)ag.ppo.ppoAdvDropBelow)
                                   + " (A < 它就不学)").c_str()
                            : "关",
                        (double)ag.ppo.ppoAdvBeta);
        }
        std::printf("策略目标: %s%s\n", ag.ppo.policyObjectiveName(),
                    (ag.ppo.policyObjective == RL::PPO::PolicyObjective::ClippedPpo)
                        ? "  (adv = GAE, 见下面的优势行)"
                        : "  (默认口径 ⇒ 与改动前逐位相同)");
        if (ag.ppo.policyObjective == RL::PPO::PolicyObjective::ClippedPpo) {
            std::printf("  优势     : GAE lambda=%.2f 标准化=%s | 裁剪 eps=%.2f | VECT 截断=%s\n",
                        (double)ag.ppo.ppoGaeLambda,
                        (ag.ppo.ppoAdvNormalizeBatch
                             ? "**批内** (P11)"
                             : ((int)ag.ppo.ppoAdvNormalize ? "局内" : "关")),
                        (double)ag.ppo.clipEps,
                        (ag.ppo.ppoGaeHorizon > 0)
                            ? (std::string("L=") + std::to_string(ag.ppo.ppoGaeHorizon)).c_str()
                            : "关 (整条轨迹)");
            if (ag.ppo.ppoAdvBetaAnnealEpisodes > 0) {
                std::printf("  β 退火   : %.3f -> %.3f, 用 %d 局线性走完 (P12)\n",
                            (double)ag.ppo.ppoAdvBetaStart, (double)ag.ppo.ppoAdvBetaTarget,
                            ag.ppo.ppoAdvBetaAnnealEpisodes);
            }
            /*
               [2026-12-24 P13] 默认值已切到测到的那一配（searchq + β=1.0 + 丢弃 A<0）。
               这一行只在**用户把它改回旧口径**时才提醒, 免得"以为在跑有效配置,
               其实跑的是 36.1% 那个控制臂"。依据: docs/opt_ledger_2026_12.md §1/§7。
            */
            if (ag.ppo.ppoAdvSource == 0 || ag.ppo.ppoAdvBeta <= 0.0f) {
                std::printf("  ⚠ 提示   : 你显式关掉了测到的**有效配置**（默认应为\n"
                            "             --adv-source=searchq --adv-beta=1.0 --adv-drop-below=0,\n"
                            "             对控制臂 +5.7pp / t=3.97; 头对头 56.2% 胜 SFT 起点）。\n"
                            "             现在跑的是**旧口径**（critic 基线 / 无 AWR 权重）⇒\n"
                            "             读数应当复现控制臂 36.1%, 不是 41.8%。\n");
            }
            std::printf("  ⚠ 新口径**不宣称棋力**: critic 与搜索 Q 的秩相关只有 0.18~0.22\n"
                        "     (tjong_style_training_2026_12.md §11.8) ⇒ 优势里的 V 可能是噪声;\n"
                        "     先看 读数 (ppoObjectiveSteps / 被裁样本 / |A| 均值) 再谈对局。\n");
        }
    }
    if (g_cfg.boundedHead >= 0) {
        std::printf("[配置] critic 头: %s\n",
                    ag.ppo.boundedCriticHead
                        ? "有界 (Tanh 输出层, |V|<1; 换学习问题, 旧权重不可直接续训)"
                        : "线性 (改动前口径)");
    }
    ag.fuseLeafEval = (isSharedBb && g_cfg.fuseLeaf);
    if (g_cfg.hierPolicy || g_cfg.thinkingHead || g_cfg.fuseLeaf) {
        std::printf("  [C4/C5] hier=%d think=%d fuse=%d | 参数量 %lld\n",
                    (int)g_cfg.hierPolicy, (int)g_cfg.thinkingHead, (int)g_cfg.fuseLeaf,
                    (long long)ag.ppo.paramCount());
    }
    /*
       [2026-10] 序列专家的两个旋钮: **构造之后、载入权重之前** (与 bench_agent_arena
       同一个顺序纪律 —— 位置编码模式是权重文件自描述的一部分, 换模式必须重训/换权重)。
    */
    if (!g_cfg.posKey.empty()) {
        if (!ag.setExpertPosMode(g_cfg.posKey)) {
            std::printf("[错误] --pos=%s: 骨干 %s 不支持位置编码模式 "
                        "(只有 seq / conv-seq / seq-mlp / tok-moe 骨干支持)\n",
                        g_cfg.posKey.c_str(), RL::PPO::backboneName(bb));
            return 2;
        }
        std::printf("  [seq] 位置编码 %s (参数量 %lld)\n",
                    ag.posModeInUse().c_str(), ag.actorParamCount());
    }
    if (g_cfg.dropoutP >= 0.0f) {
        if (!ag.setExpertDropout(g_cfg.dropoutP)) {
            std::printf("[错误] --dropout=%.3f: 骨干 %s 不支持专家 dropout "
                        "(只有 seq / conv-seq / seq-mlp / tok-moe 骨干支持)\n",
                        (double)g_cfg.dropoutP, RL::PPO::backboneName(bb));
            return 2;
        }
    }
    {
        int mode = RL::GRAD_CLIP_PER_TENSOR_UNIT_NORM;
        if (!RL::parseGradClipMode(g_cfg.gradClip.c_str(), mode)) {
            std::printf("[错误] 未知 --grad-clip: %s (可选 legacy / global / none)\n",
                        g_cfg.gradClip.c_str());
            return 2;
        }
        ag.setGradClip(mode, g_cfg.gradClipNorm);
        if (g_cfg.verbose) {
            std::printf("[骨干] %s | [裁剪] %s%s\n", RL::PPO::backboneName(bb),
                        RL::gradClipModeName(mode),
                        mode == RL::GRAD_CLIP_GLOBAL_NORM ? " (见 --grad-clip-norm)" : "");
        }
    }

    /* ---- 配置: 全部走成员, 不动 trainSelfPlay 的签名 ---- */
    ag.potentialShaping = g_cfg.potentialShaping;
    ag.shapingAlpha = g_cfg.shapingAlpha;
    ag.materialRewardEnabled = g_cfg.materialReward;
    ag.truncationBootstrap = g_cfg.truncationBootstrap;
    /*
       [2026-10 第五轮] ★Z1 的 A/B 开关: `--no-az-cache` 切回"每次展开都重算父节点策略"
       的改动前口径。两臂在同一 seed / 同一局面下的决策与访问分布应当**逐位相同**
       (缓存只省算力, 不改行为) —— 这既是验收, 也是"两棵源码树两个二进制"之外
       唯一能在**同一个二进制**里做的配对 (开关本身不影响任何权重/数值口径)。
    */
    ag.setAzPriorCache(g_cfg.azPriorCache);
    /*
       [2026-10 第五轮] R-2: 混合对局里把"对手那一手造成的学习方材质变化"折进回报。
       只在 `--opponents=mixed` 时才有对手, 纯自对弈不受影响。
    */
    ag.mixedOpponentMaterialDelta = g_cfg.mixedMaterialDelta;
    ag.rootNoise = g_cfg.rootNoise;
    ag.openingPlies = g_cfg.opening;
    ag.openingSeed = g_cfg.seed;
    ag.replayBatchSize = g_cfg.replayBatch;
    if (g_cfg.replayCapacity > 0) {
        /* 下界钳到批大小: 容量 < 一批时 learnFromReplay 永远失败, 那是死锁而不是"小池"。 */
        const std::size_t cap = (std::size_t)g_cfg.replayCapacity;
        ag.ppo.replayCapacity = (cap < (std::size_t)g_cfg.replayBatch)
                                    ? (std::size_t)g_cfg.replayBatch : cap;
        std::printf("[配置] 回放池容量 = %zu (D4 A/B: R 必须与容量无关)\n",
                    ag.ppo.replayCapacity);
    }
    /*
       [2026-09] 三个新旋钮 + 学习节拍 (见 Cfg 的说明)。
       `learnStepsPerEpisode` 是**唯一**能改变"一次会话走多远"的杠杆 (逐张量归一化让
       "把损失乘常数"完全无效), 所以 A/B 的第一件事就是把它的实际步数打出来对数。
    */
    ag.learnStepsPerEpisode = g_cfg.learnPerEpisode;
    /*
       [2026-11 D2] `--reuse-target=K`: 每新增一条样本被学几次 (节拍与产出解耦)。
       与 `--learn-per-episode` 的分工: 后者是"每局固定几次", 前者按本局入池条数算。
       默认 1 ⇒ ceil(1×120/128)=1 ⇒ **与改动前逐位相同**; 设 4 时实测 R≈4.27。
    */
    if (g_cfg.reuseTarget >= 0) {
        ag.reuseTarget = g_cfg.reuseTarget;
        std::printf("[配置] reuseTarget=%d (%s)\n", ag.reuseTarget,
                    (ag.reuseTarget <= 1) ? "默认: 与改动前逐位相同"
                                          : "按本局入池条数提高复用与优化器步数");
    }
    /*
       [2026-11 D6/D7/D4] 三个"抽样/容量"开关。都要在**训练循环之前**落好:
         * D6 infoWeight : 拒绝采样加权 ⇒ 判据是 infoRejectShare() (被拒份额);
         * D7 reuseCap   : 每样本抽取上限 ⇒ 判据是 capSkips() 与年龄分位;
         * D4 poolAuto   : 容量按 reuseTarget × 每局样本数 × 16 对齐 ⇒ 判据是容量与内存。
       `每局样本数` 用 128 (一局 60 手 × 双方 ≈ 本工程的常见产出) —— 它只影响容量下界的
       乐观/保守, 不影响 R 的定义。
    */
    if (g_cfg.infoWeight >= 0.0f) {
        ag.ppo.infoWeight = g_cfg.infoWeight;
        std::printf("[配置] 信息量加权抽样: w = 1 + %.2f·|target| (%s)\n",
                    (double)ag.ppo.infoWeight,
                    (ag.ppo.infoWeight > 0.0f) ? "已开启 (换抽样分布)"
                                               : "关 (逐位同改动前)");
    }
    if (g_cfg.reuseCap >= 0) {
        ag.ppo.reuseCap = g_cfg.reuseCap;
        std::printf("[配置] 复用封顶: 每条样本最多被抽 %d 次 (%s)\n", ag.ppo.reuseCap,
                    (ag.ppo.reuseCap > 0) ? "已开启" : "关 (逐位同改动前)");
    }
    if (g_cfg.poolAuto > 0) {
        const int rt = (ag.reuseTarget > 0) ? ag.reuseTarget : 1;
        const std::size_t oldCap = ag.ppo.applyAutoCapacity(rt, 128);
        const double mbPerSample = 4.0 * (double)ag.ppo.stateDim / 1048576.0;
        std::printf("[配置] 池容量对齐 (D4): reuseTarget=%d ⇒ %zu 条 (原 %zu) | "
                    "≈%.0f MB state (原 ≈%.0f MB)\n",
                    rt, ag.ppo.replayCapacity, oldCap,
                    (double)ag.ppo.replayCapacity * mbPerSample,
                    (double)oldCap * mbPerSample);
    }
    /*
       [2026-11 D3] 年龄加权采样 (保鲜): 以 recentShare 的概率只在最近 recentWindow 条里抽。
       默认 (1.0 / 0) = 关, 抽样序列与改动前**逐位相同**。
       打开它属于换抽样分布 ⇒ 用读数验收: `近窗抽取` 份额、`clip 坐标`、池年龄分位。
    */
    if (g_cfg.recentShare < 1.0f || g_cfg.recentWindow > 0) {
        ag.ppo.recentShare = g_cfg.recentShare;
        ag.ppo.recentWindow = (g_cfg.recentWindow > 0) ? (std::size_t)g_cfg.recentWindow : 0;
        std::printf("[配置] 年龄加权采样: recentShare=%.2f, window=%d (%s)\n",
                    (double)ag.ppo.recentShare, (int)ag.ppo.recentWindow,
                    (ag.ppo.recentShare >= 1.0f || ag.ppo.recentWindow == 0)
                        ? "参数无效 ⇒ 实际仍为全池均匀" : "已开启");
    }
    /*
       [2026-11 D5] draw 时刷新 p_old。⚠ 它的数学后果 (写在 rl/ppo.h 同一节):
       刷新后 rho ≡ 1 ⇒ 裁剪永不触发 ⇒ 策略项退化成纯交叉熵。
       所以打开它 = "用关掉信任域换'老样本也能产生梯度'"。读数只能证明它这么做了,
       好不好只能靠对局。
    */
    if (g_cfg.refreshOldProb >= 0) {
        ag.ppo.refreshOldProb = (g_cfg.refreshOldProb != 0);
        std::printf("[配置] p_old 刷新 = %s (%s)\n",
                    ag.ppo.refreshOldProb ? "开" : "关",
                    ag.ppo.refreshOldProb ? "rho≡1 ⇒ 裁剪失效, 策略项退化为纯 CE"
                                          : "改动前口径 (按入库时策略做信任域)");
    }
    /*
       [2026-11 M1] 优化器。默认 RMSProp (与改动前逐位相同)。
       Adam 的意思见 `rl/ppo.h` 的同一节: 治"逐坐标步长恒等于 lr ⇒ 小信号被淹"。
       验收提醒: 位移读数 (|ΔV|) 对步数不单调, 必须配方向/多探针/对局看。
    */
    if (g_cfg.useAdam >= 0) {
        ag.ppo.useAdam = (g_cfg.useAdam != 0);
        std::printf("[配置] 优化器 = %s\n",
                    ag.ppo.useAdam ? "Adam (beta1=0.9 一阶矩 / beta2=0.95 二阶矩)"
                                   : "RMSProp (改动前口径)");
    }
    /*
       [2026-11 M1b] 权重衰减。**注意它不是 L2-in-gradient** —— `Optimize` 的更新式是
       `w = (1−γ)·w − 自适应步`, 衰减乘在权重上、不参与梯度 ⇒ 结构上等同 AdamW 的
       解耦衰减。所以这里调的是"每步收缩多少", 不是"要不要上 AdamW"。
       参考刻度: 官方 AdamW 的 `lr·λ` ≈ 1e-5/步, 而本工程默认 0.001 = **100 倍**;
       同时归一化步长也≈lr=1e-3 ⇒ 默认配置下**衰减与学习在同一量级竞争**。
    */
    if (g_cfg.weightDecay >= 0.0f) {
        ag.ppo.weightDecay = g_cfg.weightDecay;
        std::printf("[配置] 权重衰减 = %.6g/步 (解耦口径; 官方 AdamW 量级 ≈1e-5)\n",
                    (double)ag.ppo.weightDecay);
    }
    /*
       [2026-11 M2] λ-return: 0 = 纯 MC (改动前逐位相同); >0 时目标 = MC 与自举的混合。
       代价是每局多 T 次前向; 判读看 `|V| 均值 / |target| 均值` 这个比率。
    */
    if (g_cfg.lambdaReturn >= 0.0f) {
        ag.ppo.lambdaReturn = g_cfg.lambdaReturn;
        std::printf("[配置] λ-return = %.3f (%s)\n", (double)ag.ppo.lambdaReturn,
                    (ag.ppo.lambdaReturn <= 0.0f) ? "纯 MC, 与改动前逐位相同"
                                                  : "MC 与自举混合 (方差↓偏差↑)");
    }
    /*
       [2026-11 M2b] 价值输出的读侧上界 `V = L·tanh(raw/L)`。
       0/负数 = 关 (**与改动前逐位相同**)。判据是 `valueBoundHits` 的占比:
       它≈0 说明"输出超界"不是当前症状; 很高说明 tanh 已饱和、读侧在丢区分度。
    */
    if (g_cfg.valueBound >= 0.0f) {
        ag.ppo.valueBound = g_cfg.valueBound;
        std::printf("[配置] 价值输出上界 = %s\n",
                    (ag.ppo.valueBound > 0.0f)
                        ? (std::to_string((double)ag.ppo.valueBound) + " (读侧 tanh 压缩)").c_str()
                        : "关 (逐位同改动前)");
    }    if (g_cfg.clampValue >= 0.0f)  { ag.ppo.clampValue = g_cfg.clampValue; }
    if (g_cfg.clipEps >= 0.0f)     { ag.ppo.clipEps = g_cfg.clipEps; }
    /*
       [2026-11 Q5 验证] `--masked=0` 把训练侧退回**全量 8100 维 softmax** (R2 之前的
       学习问题)。它存在的唯一理由是给 Q5 的口径闸门做**正向对照**:
       只要 maskedTrainHead=false 且 clipEps=0, 设备路径与 CPU 路径学的是同一件事,
       闸门就应当放行 (设备批 > 0); 否则说明闸门把功能删掉了。
    */
    if (g_cfg.maskedTrainHead >= 0) {
        ag.ppo.maskedTrainHead = (g_cfg.maskedTrainHead != 0);
        std::printf("[配置] 训练头口径: %s\n",
                    ag.ppo.maskedTrainHead ? "合法列 masked (Z≡1)"
                                           : "全量 8100 (R2 之前口径)");
    }
    if (g_cfg.entropyCoef >= 0.0f) { ag.ppo.entropyCoef = g_cfg.entropyCoef; }
    /*
       ---- [2026-10] MoE 负载均衡的两条路 (可以同时开, 也可以只开一条) ----
       `setLossFreeBias` 而不是直接写成员: 单一真源在 `ppo` 里, 只改 agent 上的成员
       会静默不生效 (见 ppomcts_agent.h 的 setter 说明)。
    */
    if (g_cfg.auxCoefGiven) { ag.ppo.moeAuxCoef = g_cfg.auxCoef; ag.moeAuxCoef = g_cfg.auxCoef; }
    ag.setLossFreeBias(g_cfg.lossFreeBias,
                       (g_cfg.lossFreeBiasRate >= 0.0f) ? g_cfg.lossFreeBiasRate
                                                        : ag.lossFreeBiasRate);
    ag.ppo.resetCriticDiag();
    /*
       [2026-10 第五轮] `--lr`: 写 agent 的 learningRate (同一个数喂给 learnSelfPlay /
       learnFromReplay 两条路)。打印两行, 因为"lr 到底是多少"在这份报告里以前无处可查。
    */
    if (g_cfg.learningRate > 0.0f) { ag.learningRate = g_cfg.learningRate; }
    std::printf("[配置] learningRate=%.5f%s | freezeCritic=%d\n",
                (double)ag.learningRate,
                (g_cfg.learningRate > 0.0f) ? "" : " (类默认)",
                (int)ag.ppo.freezeCritic);
    /*
       [2026-11 Q6] 设备与口径: "这次在 GPU 还是 CPU 上算"必须打印。
       设备路径不读 legalIdx/oldProb ⇒ 它学的是全量 8100 softmax + 纯交叉熵,
       与 CPU 路径不是同一个学习问题; 不打印的话, 两次运行的 loss 曲线差异
       可能只是"换了口径", 而不是"改了参数"。
    */
    std::printf("[配置] 设备: %s\n", ag.gpuDevice().c_str());
    /*
       [2026-10 第五轮] 冻结 critic: 直接写 `ppo` 的成员 (单一真源, 与 clipEps/entropy
       同一种做法; 它没有 agent 级的镜像成员, 不需要 setter)。打印一行, 否则"这次到底
       冻没冻"在读数上完全看不出来 (critic 的损失曲线在冻结时照样有值)。
    */
    ag.ppo.freezeCritic = g_cfg.freezeCritic;
    if (g_cfg.freezeCritic) {
        std::printf("[配置] critic 已冻结 (只更新 actor; 叶子估值仍走 critic 的前向)\n");
    }
    const int stepsBefore = ag.ppo.learningSteps;
    const long long awrStepsBefore = ag.ppo.awrSteps;   /* [§T2-fix] AWR/BC 路径的步数基线 */
    /*
       [2026-11 验证] **探针 V**: 训练前后的权重位移读数。
       为什么需要它: 本工程最核心的一条机制论断是"逐张量 L2 归一化把每步位移定死成 ~lr,
       所以**步数是唯一能改变一次会话走多远的杠杆**"(O25)。这句话此前只有间接证据
       (test_ppomcts 里那条 25 轮的价值头实验)。这里给一个**端到端**的读数:
       同一 seed、同样局数、只改 `--reuse-target`, 看 V(固定探针) 的位移是否随之放大。
       探针输入用固定模式 (任何与权重相关的固定输入都行, 关键是**每次运行都同一个**),
       所以 V 的差值只反映权重变了多少。
    */
    RL::Tensor probeState(PPOMCTSAgent::STATE_DIM, 1);
    for (std::size_t i = 0; i < probeState.numel(); i++) {
        probeState[i] = (float)(((i * 37u) % 101u) / 101.0);
    }
    const double vBefore = ag.ppo.value(probeState);
    std::printf("[配置] 探针 V(训练前) = %.6f\n", vBefore);
    std::printf("[配置] 每局批学习 %d 次 (批 %d x %d epoch) | clampValue=%.2f clipEps=%.2f "
                "entropyCoef=%.3f\n",
                ag.learnStepsPerEpisode, ag.replayBatchSize, ag.replayEpochs,
                (double)ag.ppo.clampValue, (double)ag.ppo.clipEps,
                (double)ag.ppo.entropyCoef);
    std::printf("       MoE 均衡: 辅助损失 auxCoef=%.3f | 无辅助损失偏置 %s (rate=%.4g)\n",
                (double)ag.ppo.moeAuxCoef,
                ag.lossFreeBias ? "开" : "关", (double)ag.lossFreeBiasRate);

    /*
       P0.1 的核心: 一个常驻 agent + 一个按局日志指针。
       gameLog 非空时 trainSelfPlay 每局结束追加一条 GameStat (含和棋原因/结束方式)。
    */
    std::vector<RL::Diag::GameStat> games;
    ag.gameLog = &games;

    std::printf("=== train_ppo (P0.1 常驻训练器) ===\n");
    std::printf("  网络   : hidden=%d expert=%d, state=%d, action=%d\n",
                g_cfg.hidden, g_cfg.expert,
                PPOMCTSAgent::STATE_DIM, PPOMCTSAgent::ACTION_DIM);
    std::printf("  自对弈 : %d 局 x %d sims x %d ply 上限 | 随机开局 %d 手\n",
                g_cfg.games, g_cfg.sims, g_cfg.moves, g_cfg.opening);
    std::printf("  温度   : %.2f -> %.2f (线性) | 根噪声 %s | 回放批 %d\n",
                (double)g_cfg.tempRoot, (double)g_cfg.tempFinal,
                g_cfg.rootNoise ? "开" : "关", g_cfg.replayBatch);
    std::printf("  塑形   : %s (alpha=%.2f) | 显式材质奖励 %s | 截断自举 %s\n",
                g_cfg.potentialShaping ? "开" : "关", (double)g_cfg.shapingAlpha,
                g_cfg.materialReward ? "开" : "关",
                g_cfg.truncationBootstrap ? "开" : "关");
    std::printf("  [2026-10 第五轮] 先验缓存(★Z1) %s | 混合池材质补齐(R-2) %s\n",
                g_cfg.azPriorCache ? "开" : "关",
                g_cfg.mixedMaterialDelta ? "开" : "关");
    std::printf("  I/O    : 每局 0 次权重往返 (GUI 路径是 3 趟 x ~555 MB)\n");
    /*
       [2026-10 第四轮] 混合对手池: **建网之后、训练之前**打开一次 (对手实例绑定在
       agent 自己的棋盘上, 所以必须在 agent 建好之后)。不开时这一段一行都不执行 ⇒
       纯自对弈的行为与改动前逐位相同。
    */
    if (g_cfg.mixedOpponents) {
        ag.enableMixedOpponentTraining(g_cfg.mctsShare, g_cfg.opponentMctsSims,
                                       g_cfg.abMaxDepth, g_cfg.abMinDepth);
        if (g_cfg.seedMctsRng) {
            ag.plainRngSeed = g_cfg.seed;
            std::printf("  RNG    : --seed-mcts-rng 打开 (对手的 std::rand 每局按 seed 播种, 可复现)\n");
        }
        std::printf("  对手池 : **混合对局** (每局抽一次)\n");
        /*
           [2026-10 第六轮] PFSP / 过滤 / 价值混合 —— 三个开关都在池子建好之后接,
           顺序有意: `enablePfsp` 会立刻按"现有统计"重排一次 (统计全 0 ⇒ 与均匀分布
           同形), 这样第一局的权重就是从 PFSP 口径出来的。
           ⚠ `--pfsp` 而没开 `--opponents=mixed` 时它是**空操作** (池子为空), 这里
           直接报出来, 不让"看起来开了其实没池子"这种静默失效发生。
        */
        if (g_cfg.pfsp && ag.mixedOpponentTrainingEnabled()) {
            ag.enablePfsp(true, g_cfg.pfspEta, g_cfg.pfspMctsFloor,
                          g_cfg.pfspMinShare, g_cfg.pfspRefresh);
            std::printf("  PFSP   : 开 (eta=%.2f 地板: MCTS>=%.3f, 每档>=%.3f, 每 %d 局重排)\n",
                        (double)g_cfg.pfspEta, (double)g_cfg.pfspMctsFloor,
                        (double)g_cfg.pfspMinShare, g_cfg.pfspRefresh);
        } else if (g_cfg.pfsp) {
            std::printf("  PFSP   : **忽略** (没有混合对手池: 需要 --opponents=mixed)\n");
        } else {
            std::printf("  PFSP   : 关 (均匀分布采样, 与既有口径逐位相同)\n");
        }
        /*
           [2026-12-20 R2 修] **样本过滤 / 价值混合不依赖对手池** —— 它们原来写在这个
           `if (g_cfg.mixedOpponents)` 块里面 ⇒ 纯自对弈那一档（**默认口径**）
           `--filter-top1` / `--filter-value-abs` / `--value-mix-search` 是**静默失效**的
           （既不生效也不打印）。实测证据：`train_ppo … --value-mix-search=1.0` 与
           不带该参数跑出来的 `_actor` 文件 **MD5 完全相同**（A0EAFE46…），日志里也没有
           "价值目标"那一行。现在挪到块外、两种口径都接上并**无条件打印**。
        */
        const std::vector<PPOMCTSAgent::OpponentUse> pool = ag.trainOpponentUsage();
        for (std::size_t i = 0; i < pool.size(); i++) {
            std::printf("           %-6s 配置 %.3f -> 开局 %.3f (%d 局 / %d 手)\n",
                        pool[i].name.c_str(), (double)pool[i].initialWeight,
                        (double)pool[i].weight, pool[i].games, pool[i].plies);
        }
        std::printf("           ⚠ 对手的着法**不进学习方的样本** (只推进局面), 见 "
                    "ppomcts_agent.h 的'训练对手池'一节\n");
    }
    /*
       [2026-12-20 R2] **样本过滤 / 价值混合**（两个都不需要对手池 ⇒ 放在块外，
       纯自对弈也生效）。`valueMixSearch > 0` = 价值目标里掺进**搜索根 Q**
       —— 这正是 R2 想试的"critic 的监督目标换成搜索 Q"。
    */
    if (g_cfg.filterTop1 > 0.0f || g_cfg.filterValueAbs > 0.0f) {
        ag.setSampleFilter(g_cfg.filterTop1, g_cfg.filterValueAbs);
        std::printf("  样本过滤: π top-1 份额 > %.3f 或 |回报| > %.3f 的样本不入池\n",
                    (double)g_cfg.filterTop1, (double)g_cfg.filterValueAbs);
    } else {
        std::printf("  样本过滤: 关 (0/0)\n");
    }
    if (g_cfg.valueMixSearch > 0.0f) {
        ag.setValueMixSearch(g_cfg.valueMixSearch);
        std::printf("  价值目标: 终局 %.2f + 搜索根 Q %.2f (β=%.2f)\n",
                    (double)(1.0f - g_cfg.valueMixSearch), (double)g_cfg.valueMixSearch,
                    (double)g_cfg.valueMixSearch);
    } else {
        std::printf("  价值目标: 纯终局 (β=0, 与改动前逐位相同)\n");
    }

    /*
       ================================================================
       [2026-10 第七轮] **冻结快照对手** (`--snapshot=<prefix>`)
       ================================================================
       把一份历史权重载进一个**同构**的 PPO 实例，接成对手池里的一档（`abDepth=-2`）。
         * 池子没开时自动开一个"只有快照"的池子（否则这个参数会被静默忽略 ——
           本工程最忌讳的那类失效）；
         * 快照实例 `withGrad=false`（只推理）：参数量与布局不变，只是不分配梯度缓冲；
         * **权重与骨干不同构时 `loadModel` 会响亮失败并退出**（参数量守卫），
           不静默跳过 —— 否则你会以为在跟过去的自己下棋，其实池子里没有它。
       ================================================================
    */
    std::shared_ptr<PPOMCTSAgent> snapAgent;
    if (!g_cfg.snapshotPrefix.empty()) {
        if (!ag.mixedOpponentTrainingEnabled()) {
            std::printf("  快照对手: 池子未开 ⇒ 自动开一个**只有快照**的池子 "
                        "(= 纯自对弈 + 过去的自己)\n");
            ag.enableMixedOpponentTraining(0.0f, g_cfg.opponentMctsSims, 0);
        }
        snapAgent = std::make_shared<PPOMCTSAgent>(
            board, g_cfg.hidden, 0.99f, 0.001f, 1.414f, g_cfg.expert, 0.1f,
            /*withGrad=*/false, bb, 0, true, g_cfg.seqTok, g_cfg.seqAdapt,
            g_cfg.tokenE, g_cfg.tokenK, g_cfg.tokenLastOnly, g_cfg.tokenAux);
        if (!g_cfg.posKey.empty()) {
            (void)snapAgent->setExpertPosMode(g_cfg.posKey);   /* 失败已在主 agent 那边报过 */
        }
        if (!snapAgent->loadModel(g_cfg.snapshotPrefix)) {
            std::printf("[错误] 快照权重载入失败: %s (与 --backbone=%s 不同构?)\n",
                        g_cfg.snapshotPrefix.c_str(), RL::PPO::backboneName(bb));
            return 2;
        }
        /* 名字取路径最后一段, 报告里要能一眼看出是哪一份快照 */
        std::string base = g_cfg.snapshotPrefix;
        const std::size_t slash = base.find_last_of("/\\");
        if (slash != std::string::npos) { base = base.substr(slash + 1); }
        const int snapSims = (g_cfg.snapshotSims > 0) ? g_cfg.snapshotSims : g_cfg.sims;
        auto snapOpp = std::make_shared<SnapshotPpoOpponent>(*snapAgent, snapSims,
                                                            "SNAP(" + base + ")");
        ag.addFrozenSnapshotOpponent("SNAP(" + base + ")", g_cfg.snapshotShare, snapOpp);
        const int snapParams = (int)(snapAgent->actorParamCount());
        std::printf("  快照对手: %s | 每手 %d sims | 初始占比 %.3f | 参数量 %d (只推理)\n",
                    g_cfg.snapshotPrefix.c_str(), snapSims,
                    (double)g_cfg.snapshotShare, snapParams);
    }

    if (!g_cfg.loadPrefix.empty()) {
        if (ag.loadModel(g_cfg.loadPrefix)) {
            std::printf("  权重   : %s -> 载入成功\n", g_cfg.loadPrefix.c_str());
        } else {
            std::printf("  权重   : %s -> **载入失败** (架构不匹配? 路径错?)\n",
                        g_cfg.loadPrefix.c_str());
            return 1;
        }
    } else {
        std::printf("  权重   : 未指定 (随机初始化 —— 结构/生态指标有效, 棋力类指标无意义)\n");
    }

    RL::Diag::CsvWriter tb;
    if (!g_cfg.csvPrefix.empty()) {
        const std::string p = g_cfg.csvPrefix + "_tb.csv";
        if (tb.open(p, "tag,step,value")) {
            std::printf("  CSV    : %s (TB 长表口径)\n", p.c_str());
        }
    }

    /* ============================================================
     *  [2026-11 D8] 样本库: 口径指纹 + (可选) 读入
     *  ------------------------------------------------------------
     *  必须在训练循环**之前**: 读进来的样本要和本进程新采的样本同池竞争,
     *  池里有什么口径就决定了报告里"数据利用"那几行该怎么读。
     * ============================================================ */
    RL::SampleBank::Meta bankMeta;
    bankMeta.stateDim        = ag.ppo.stateDim;
    bankMeta.actionDim       = ag.ppo.actionDim;
    bankMeta.sims            = g_cfg.sims;
    bankMeta.shapingAlpha    = ag.potentialShaping ? ag.shapingAlphaEffective() : 0.0f;
    bankMeta.tempRoot        = g_cfg.tempRoot;
    bankMeta.tempFinal       = g_cfg.tempFinal;
    bankMeta.maskedTrainHead = ag.ppo.maskedTrainHead ? 1 : 0;
    bankMeta.mirrorAugment   = ag.mirrorAugment ? 1 : 0;
    bankMeta.opponentKind    = 0;   /* trainSelfPlay 固定自对弈 */
    /* [2026-11 M2c] critic 头口径也进指纹: 有界/无界头的 valueTarget 含义不同 */
    bankMeta.boundedHead     = ag.ppo.boundedCriticHead ? 1 : 0;
    std::printf("[配置] 样本库口径: dim=%d/%d sims=%d alpha=%.2f%s temp=%.2f/%.2f"
                " masked=%d mirror=%d head=%s | fp=%016llx\n",
                bankMeta.stateDim, bankMeta.actionDim, bankMeta.sims,
                (double)bankMeta.shapingAlpha, ag.potentialShaping ? "" : "(塑形关)",
                (double)bankMeta.tempRoot, (double)bankMeta.tempFinal,
                bankMeta.maskedTrainHead, bankMeta.mirrorAugment,
                bankMeta.boundedHead ? "tanh" : "linear",
                (unsigned long long)RL::SampleBank::fingerprintOf(bankMeta));
    if (!g_cfg.bankLoad.empty()) {
        std::string err;
        std::deque<RL::PPO::ReplaySample> ext;
        if (!RL::SampleBank::load(g_cfg.bankLoad, ext, bankMeta, &err)) {
            std::printf("  [错误] 样本库读取失败: %s\n  路径: %s\n",
                        err.c_str(), g_cfg.bankLoad.c_str());
            return 1;
        }
        /*
           发号: 池内按文件顺序补成 1..n, 再交给 adoptReplay ——
           它会把 `replayAdds_` 推到 max(addSerial) 并重算 masked/ratio 画像。
           于是"这批样本比本进程新采的**老**"这件事在年龄直方图里是可见的,
           而不是被压进桶 0 假装新鲜 (那是本工程反复踩的静默错口径)。
        */
        for (std::size_t i = 0; i < ext.size(); i++) {
            ext[i].addSerial = (long long)(i + 1);
        }
        const std::size_t n = ext.size();
        ag.ppo.adoptReplay(ext);
        std::printf("  样本库读入: %zu 条 <- %s\n  (池内 masked %lld / 有信任域分母 %lld)\n",
                    n, g_cfg.bankLoad.c_str(),
                    ag.ppo.replayMasked(), ag.ppo.replayWithRatio());
    }

    /* ============================================================
     *  训练循环: 每局一次 trainSelfPlay(1, ...) —— 进程常驻, 零磁盘往返
     * ============================================================ */
    const auto t0 = std::chrono::steady_clock::now();
    double slowest = 0.0;
    for (int g = 0; g < g_cfg.games; g++) {
        const std::size_t before = games.size();
        const auto g0 = std::chrono::steady_clock::now();
        /*
           一局一调 (而不是 trainSelfPlay(games, ...) 一次跑完), 有两个理由:
             * 每局能立刻打印结果 (长跑时看得见进度);
             * 每局的计时能分开 (吞吐是 P0.1 的验收指标)。
           行为与一次跑 N 局等价: trainSelfPlay 每局都会 reset 棋盘 + 清搜索树。
        */
        /*
           [2026-11 Q3 验证] 前 K 局冻结 critic (用于检验 Adam 的 m/v 是否被污染):
           冻结期权重不动, 所以"冻结 K 局 + 学 1 局"的结果必须等于"只学 1 局"。
        */
        if (g_cfg.freezeGames >= 0) {
            ag.ppo.freezeCritic = (g < g_cfg.freezeGames);
        }
        ag.trainSelfPlay(1, g_cfg.sims, g_cfg.moves, false,
                         g_cfg.tempRoot, g_cfg.tempFinal);
        const double sec = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - g0).count();
        slowest = std::max(slowest, sec);

        if (games.size() > before && g_cfg.verbose) {
            const RL::Diag::GameStat &gs = games.back();
            std::printf("  局 %3d: %-4s %3d ply | %-8s | 吃子 红%d 黑%d | %.1fs\n",
                        g + 1, resultName(gs.result), gs.plies,
                        endKindName(gs.endKind), gs.capturesByRed, gs.capturesByBlack,
                        sec);
        }
        if (tb.isOpen() && games.size() > before) {
            const RL::Diag::GameStat &gs = games.back();
            const long long step = g + 1;
            RL::Diag::scalarRow(tb, "game_plies", step, (double)gs.plies);
            RL::Diag::scalarRow(tb, "game_red_win", step,
                                (gs.result == Chess::RESULT_RED_WIN) ? 1.0 : 0.0);
            RL::Diag::scalarRow(tb, "game_black_win", step,
                                (gs.result == Chess::RESULT_BLACK_WIN) ? 1.0 : 0.0);
            RL::Diag::scalarRow(tb, "game_draw", step,
                                (gs.result == Chess::RESULT_DRAW) ? 1.0 : 0.0);
            RL::Diag::scalarRow(tb, "game_end_mate", step,
                                (gs.endKind == RL::Diag::END_MATE) ? 1.0 : 0.0);
            RL::Diag::scalarRow(tb, "game_end_repeat", step,
                                (gs.endKind == RL::Diag::END_DRAW_REPEAT) ? 1.0 : 0.0);
            RL::Diag::scalarRow(tb, "game_end_no_capture60", step,
                                (gs.endKind == RL::Diag::END_DRAW_NO_CAPTURE60) ? 1.0 : 0.0);
            RL::Diag::scalarRow(tb, "game_end_truncated", step,
                                (gs.endKind == RL::Diag::END_TRUNCATED) ? 1.0 : 0.0);
            RL::Diag::scalarRow(tb, "game_captures_red", step, (double)gs.capturesByRed);
            RL::Diag::scalarRow(tb, "game_captures_black", step, (double)gs.capturesByBlack);
            RL::Diag::scalarRow(tb, "game_seconds", step, sec);
        }
    }
    const double total = std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - t0).count();

    /* ============================================================
     *  P0.4: 一次性报告
     * ============================================================ */
    RL::Diag::Aggregates agg;
    double capRedSum = 0.0, capBlackSum = 0.0;
    for (std::size_t i = 0; i < games.size(); i++) {
        agg.addGame(games[i]);
        capRedSum += games[i].capturesByRed;
        capBlackSum += games[i].capturesByBlack;
    }

    std::printf("\n=== 训练报告 ===\n");
    std::printf("  用时: 总 %.1f s | 平均 %.1f s/局 | 最慢 %.1f s | 吞吐 %.1f 局/小时\n",
                total, (games.empty() ? 0.0 : total / (double)games.size()), slowest,
                (total > 0.0) ? 3600.0 * (double)games.size() / total : 0.0);
    std::printf("  累计对局 (agent 自计): %d\n", ag.getTotalEpisodes());
    const double n = (games.empty() ? 1.0 : (double)games.size());
    std::printf("  吃子/局: 红 %.2f | 黑 %.2f (吃子是还敢不敢交换的代理读数)\n",
                capRedSum / n, capBlackSum / n);
    if (std::isfinite((double)ag.getLastTrainLoss())) {
        std::printf("  最近一次 value MSE: %.6f\n", (double)ag.getLastTrainLoss());
    }
    /*
       ---- [2026-09] critic 目标诊断 (夹前分布 + 夹住比例 + 优化器步数) ----
       为什么必须有这一段: `clampValue=2` 的注释声称价值目标不会越界, 而势能塑形让
       |r'| 的上界约 2.34 —— "夹住多少"是可测事实, 不能靠注释断言。优化器步数则回答
       "这次会话到底学了几步" (默认一局一步, 20 局 = 20 步)。
    */
    {
        const RL::PPO::CriticDiag &d = ag.ppo.criticDiag;
        const int steps = ag.ppo.learningSteps - stepsBefore;
        if (d.total > 0) {
            std::printf("  critic 目标: |target| 均值 %.4f, 最大 %.4f, 带符号均值 %+.4f | "
                        "|V| 均值 %.4f\n",
                        d.targetAbsSum / (double)d.total, d.targetAbsMax,
                        d.targetSum / (double)d.total, d.valueAbsSum / (double)d.total);
            std::printf("              被 clampValue=%.2f 夹住 %lld/%lld = **%.1f%%**  "
                        "(夹住 = 该样本的目标退化成常数)\n",
                        (double)ag.ppo.clampValue, d.clamped, d.total,
                        100.0 * (double)d.clamped / (double)d.total);
            /*
               [2026-11 M2c] |V| 侧的两个读数。`sat` 的**含义随口径变**:
                 无界头 ⇒ 输出超出价值应有量程的比例 (与 M2b 的 44.1% 同义);
                 有界头 ⇒ tanh 饱和比例 (饱和处梯度 = 1−V², 会变小)。
               同一个数字在两种口径下读法不同, 所以两行一起打印, 不留猜的空间。
            */
            std::printf("              |V| 最大 %.4f | %s %lld/%lld = **%.1f%%**\n",
                        d.valueAbsMax,
                        ag.ppo.boundedCriticHead ? "tanh 饱和(|V|>0.99)"
                                                 : "输出超量程(|V|>0.99)",
                        d.satCount, d.total,
                        100.0 * (double)d.satCount / (double)d.total);
        }
        /*
           [2026-12-18 §T2-fix] 步数**两个计数器都要读**: `learningSteps` 只由在线
           `applyGradients` 递增, 而 AWR 走的是 BC 那条优化器 (`bcApplyGradients`) ——
           只读前者时 AWR 臂会打出"0 步"而**权重其实已经变了** (哈希不同)。
           读数与事实不一致是本仓库明确禁止的那类事, 所以两个分量都印出来。
        */
        const long long awrStepsDelta = ag.ppo.awrSteps - awrStepsBefore;
        std::printf("  优化器步数: 本轮 %d 步 (在线) + %lld 步 (AWR/BC 路径) = %lld 步 "
                    "(每局 %d 次批学习) | critic/actor 的位移被逐张量 L2 归一化定死成 ~lr, "
                    "所以步数是唯一杠杆\n",
                    steps, awrStepsDelta, (long long)steps + awrStepsDelta,
                    ag.learnStepsPerEpisode);
        /*
           [2026-12-19 §T24] AWR 批读数 —— 回答"训 critic 为什么反而变差":
           w = exp((G − V)/β)，critic 越准 ⇒ |G−V| 越小 ⇒ w 越塌向 1.0 ⇒
           AWR 退化成**无权重** BC（于是学到的是"照着自对弈里那些烂棋抄"）。
           判据: |G−V| 均值 + w 的区间 [min, max]。critic 冻结时 |G−V| 大、区间宽。
        */
        if (ag.ppo.awrLastCount > 0) {
            std::printf("  AWR 权重: 最近一批 N=%lld | w 区间 [%.4f, %.4f] 均值 %.4f | "
                        "|G−V| 均值 %.4f (G 均值 %.4f, V 均值 %.4f)\n",
                        ag.ppo.awrLastCount, ag.ppo.awrLastWMin, ag.ppo.awrLastWMax,
                        ag.ppo.awrLastWMean, ag.ppo.awrLastAdvAbsMean,
                        ag.ppo.awrLastGMean, ag.ppo.awrLastVMean);
        }
        /* [2026-11 验证] 探针 V 的位移: "步数是唯一杠杆"的端到端读数 */
        {
            const double vAfter = ag.ppo.value(probeState);
            /* [§T2-fix] 分母用**两个计数器之和** (AWR 那一支只有 awrSteps 会动) */
            const long long stepsTotal = (long long)steps + awrStepsDelta;
            std::printf("  探针 V    : %.6f -> %.6f (|dV|=%.6f) | 步数 %lld ⇒ 每步平均 |dV|/步 = %.6f\n",
                        vBefore, vAfter, std::fabs(vAfter - vBefore), stepsTotal,
                        (stepsTotal > 0) ? (std::fabs(vAfter - vBefore) / (double)stepsTotal) : 0.0);
            /*
               [2026-11 Q3] critic **优化器状态**规模 Σ|v|+Σ|m|。
               冻结 critic 期间它必须一动不动: 旧实现 (Adam 下把 lr 设成 0) 会让 m/v
               继续被真实梯度推动, 而权重与 |ΔV| 都看不出来 —— 这正是 Q3 钉的那条静默污染。
            */
            std::printf("  critic 优化器状态 Σ|v|+Σ|m| = %.6f%s\n",
                        ag.ppo.criticMomentL1(),
                        (g_cfg.freezeGames >= 0 && g_cfg.freezeGames >= g_cfg.games)
                            ? "  (全程冻结 ⇒ 应当 ≈ 0)" : "");
        }
        /*
           ---- [2026-11 D0.1] 数据利用: 复用因子 R 与池年龄 ----
           R = 抽取次数 / 入池条数。它必须与手算一致: 默认配置（批 64 x 2 epoch、
           每局 1 次批学习、一局 ~120 条样本）= 128/120 ≈ 1.07。
           **如果对不上, 说明"一条样本被学几次"这个口径本身错了**（例如某条路径
           又在别处调了 learnFromReplay / learnSelfPlay）, 应当先查口径再动任何节拍。
           年龄单位是"入池条数"（桶宽 2 倍, 只给上界）: 池 20000 + 每局 120 条时,
           一条样本平均在池里活 ~167 轮 ⇒ 90% 分位会很大, 这正是"复用发生在它很老的时候"。
        */
        std::printf("  数据利用: 入池 %lld 条 / 抽取 %lld 次 => R=%.2f | 池 %zu/%zu | "
                    "年龄(入池条数) 中位<=%.0f, 90%%<=%.0f | 设备批 %lld 次\n",
                    ag.ppo.replayAdds(), ag.ppo.replayDraws(), ag.ppo.reuseFactor(),
                    ag.ppo.replaySize(), ag.ppo.replayCapacity,
                    ag.ppo.ageQuantile(0.5), ag.ppo.ageQuantile(0.9),
                    ag.ppo.gpuLearnSteps());
        /* [2026-11 D3] 近窗抽取份额: 打开保鲜后它应当 ≈ recentShare (这就是"它真的生效了"的证据) */
        std::printf("  抽样      : 近窗抽取 %.1f%% (%lld/%lld)\n",
                    ag.ppo.recentDrawShare() * 100.0, ag.ppo.recentDraws(), ag.ppo.replayDraws());
        /*
           [2026-11 S1/D6/D7] 三个新读数一起打, 因为它们的**含义互相牵连**:
             * 局面重复率 (S1): 池里有 % 的样本是同一局面的复本 —— 它同时是 D6 的
               "加权能不能分散开"与 S2 的"缓存值不值得"的判据;
             * 加权拒绝份额 (D6): 0% ⇒ 要么没开, 要么权重恒等 (那时它等价于没做);
             * 封顶跳过次数 (D7): 0 ⇒ 池里没有样本被抽到上限 ⇒ 上限没起作用。
        */
        std::printf("  池口径    : 局面重复率 %.1f%% (不同 %lld / 入池 %lld) | "
                    "信息量拒绝 %.1f%% (%lld/%lld) | 封顶跳过 %lld 次\n",
                    ag.ppo.duplicateShare() * 100.0, ag.ppo.distinctStates(),
                    ag.ppo.replayAdds(), ag.ppo.infoRejectShare() * 100.0,
                    ag.ppo.infoRejects(), ag.ppo.infoPickAttempts(), ag.ppo.capSkips());
        /* [2026-11 D5] 刷新次数: 打开时必须 ≈ 参与 ratio 的 draw 数 (否则说明某条路没走刷新) */
        if (ag.ppo.refreshOldProb || ag.ppo.refreshes() > 0) {
            std::printf("  p_old 刷新: %lld 次 (refreshOldProb=%d)\n",
                        ag.ppo.refreshes(), (int)ag.ppo.refreshOldProb);
        }
        if (ag.ppo.gpuLearnSteps() > 0) {
            std::printf("              ⚠ 设备批路径没有 legalIdx 掩码、也没有 oldProb ⇒ "
                        "那几步学的是全量 8100 softmax + 纯交叉熵（Q5）\n");
        } else if (ag.ppo.gpuLearningEnabled()) {
            /* [2026-11 Q5] 打开了设备学习却一次都没走设备: 把回退原因打出来。
               生产配置下这是**预期**的（池里有 masked 样本 + oldProb, 设备路径不支持),
               代价是训练慢约 1.9×, 换来的是"两条路学同一件事"。 */
            std::printf("              设备学习已开但 0 次走设备 ⇒ 回退原因: %s\n",
                        ag.ppo.lastGpuBailReason().empty()
                            ? "(没有学习调用)" : ag.ppo.lastGpuBailReason().c_str());
        }
        /* [2026-11 M1] 版本一行的读数: 优化器真的用上了吗 */
        if (ag.ppo.useAdam && ag.ppo.adamSharedTrunkFallbacks() > 0) {
            std::printf("              ⚠ 打开 Adam 但有 %lld 步走了**共享 trunk** (该口径暂不支持 Adam)"
                        " ⇒ 那几步实际是 RMSProp\n",
                        ag.ppo.adamSharedTrunkFallbacks());
        }
        /* [2026-11 M2b] 读侧上界的判据: 有多少次真的被压住了 */
        if (ag.ppo.valueBound > 0.0f) {
            std::printf("  价值上界  : %.3f | 被压住 %lld/%lld = **%.1f%%**\n",
                        (double)ag.ppo.valueBound, ag.ppo.valueBoundHits(),
                        ag.ppo.valueBoundSeen(), ag.ppo.valueBoundHitShare() * 100.0);
        }
        /* [2026-11 D0.3] 信任域: 被裁坐标 / 全裁样本 —— "白花的复用"的唯一度量 */
        std::printf("  信任域   : clip 坐标 %.1f%% | 全裁样本 %.1f%% (参与 ratio %lld 条)\n",
                    ag.ppo.clipFraction() * 100.0, ag.ppo.fullyClippedShare() * 100.0,
                    ag.ppo.ratioSamples());
        /*
           [2026-12] **真 PPO 路径的读数** (只在 `--objective=ppo` 下非零)。
           这三行就是"新口径到底走了没有 / 有多少步被裁 / 优势多大" ——
           没有它们的话,"训练跑起来了"和"策略梯度那一项根本没生效"看起来一模一样
           (本仓库在"旋钮静默"上栽过多次)。
        */
        if (ag.ppo.policyObjective == RL::PPO::PolicyObjective::ClippedPpo) {
            const long long steps = ag.ppo.ppoObjectiveSteps();
            const long long clipped = ag.ppo.ppoClippedActions();
            const long long miss = ag.ppo.ppoMissingAction();
            const long long refused = ag.ppo.ppoRefusedHier();
            const double share = (steps + clipped > 0)
                                     ? (100.0 * (double)clipped / (double)(steps + clipped))
                                     : 0.0;
            std::printf("  真PPO    : 走了梯度 %lld 步 | 被裁/无信号 %lld 步 (%.1f%%) | "
                        "缺 sampledAction %lld | 分层拒绝 %lld\n",
                        steps, clipped, share, miss, refused);
            std::printf("             优势 |A| 均值 %.4f (GAE lambda=%.2f, 局内标准化=%d)\n",
                        ag.ppo.ppoAdvAbsMean(), (double)ag.ppo.ppoGaeLambda,
                        (int)ag.ppo.ppoAdvNormalize);
            /*
               [2026-12-23] 两个优化旋钮的读数 —— 没有它们就分不出"这条优化生效了"
               与"旋钮没接上" (本仓库一贯的纪律)。
            */
            if (ag.ppo.ppoCriticEvery > 1) {
                std::printf("             critic 周期: 更了 %lld 次 / 跳过 %lld 次 (每 %d 步 1 次)\n",
                            ag.ppo.ppoCriticTaken(), ag.ppo.ppoCriticSkipped(),
                            ag.ppo.ppoCriticEvery);
            }
            if (ag.ppo.ppoAdvBeta > 0.0f || ag.ppo.ppoAdvDropBelow > -1.0e29f) {
                std::printf("             AWR 挑选: 丢弃(A<门槛) %lld 条 | 权重均值 %.4f (β=%.3f, 参与 %lld 条)\n",
                            ag.ppo.ppoAdvDropped(), ag.ppo.ppoAdvWeightMean(),
                            (double)ag.ppo.ppoAdvBeta, ag.ppo.ppoWeightCount_);
            }
            /*
               [2026-12-24 P12] 退火读到哪儿了 —— 这一行是"钩子接没接上"的唯一读数:
               末行的 β 若还等于起点, 说明退火根本没推进 (第一版就是这样, 见 rl/ppo.h 注释)。
            */
            if (ag.ppo.ppoAdvBetaAnnealEpisodes > 0) {
                std::printf("             β 退火   : 已推进 %d 局 | 当前 β=%.3f (起点 %.3f -> 终点 %.3f, %d 局)\n",
                            ag.ppo.ppoAdvBetaEpisode(), (double)ag.ppo.ppoAdvBeta,
                            (double)ag.ppo.ppoAdvBetaStart, (double)ag.ppo.ppoAdvBetaTarget,
                            ag.ppo.ppoAdvBetaAnnealEpisodes);
            }
            /*
               [2026-12-24 P11] 批内标准化的读数 (只在开着时印): 批数 / 参与样本数 /
               批均值的均值 / 批标准差的均值。⚠ 没有这行, "批内标准化"与"没生效"
               在日志里完全一样。
            */
            if (ag.ppo.ppoAdvNormalizeBatch) {
                std::printf("             批内标准化: %lld 批, %lld 条参与 | 批均值均值 %.4f | 批sd均值 %.4f\n",
                            ag.ppo.ppoAdvBatchBatches(), ag.ppo.ppoAdvBatchSamples_,
                            ag.ppo.ppoAdvBatchMeanAbs(), ag.ppo.ppoAdvBatchSdMean());
            }
            /* [2026-12-23 N1] 优势基线的口径 + "有多少步其实退回了 critic 的 V" */
            if (ag.ppo.ppoAdvSource == 1) {
                std::printf("             优势基线: **搜索根 Q** (缺读数退回 critic 的步数 = %lld)\n",
                            ag.ppo.ppoSearchQMiss());
            }
            if (steps == 0 && clipped == 0) {
                std::printf("             ⚠ 0 步 ⇒ 新口径**一步都没走** (池里样本缺 sampledAction? "
                            "稀疏头不可用?) —— 别把这次当成 PPO 的读数\n");
            }
        }
    }

    agg.print("train_ppo");

    /*
       [2026-12 A3] **自对弈数据质量闸门** (口径见 Cfg 里那一段注释: 借自 AlphaXiang 的
       `selfplay_run_quality_gate`, 阈值同口径 60% / 25%)。
       位置紧跟 `agg.print` —— 它判的就是那一块已经打出来的数。
       默认**只告警**: 不改训练、不改退出码 (`--quality-gate-strict=1` 才会非零退出)。
    */
    bool qualityGateFailed = false;
    if (g_cfg.qualityGate != 0) {
        const double drawPct = 100.0 * agg.drawRate();
        const double decPct = 100.0 * agg.endMateRate();
        const double truncPct = 100.0 * agg.truncatedRate();
        const bool drawBad = (drawPct > (double)g_cfg.maxDrawRate);
        const bool decBad = (decPct < (double)g_cfg.minDecisiveRate);
        qualityGateFailed = drawBad || decBad;
        std::printf("\n=== 自对弈数据质量闸门 (A3) ===\n");
        std::printf("  和棋率   : %5.1f%%  (要求 <= %d%%)   -> %s\n",
                    drawPct, g_cfg.maxDrawRate, drawBad ? "**超阈**" : "ok");
        std::printf("  分胜负率 : %5.1f%%  (要求 >= %d%%)   -> %s\n",
                    decPct, g_cfg.minDecisiveRate, decBad ? "**不足**" : "ok");
        std::printf("  截断率   : %5.1f%%  (截断局占和棋的 %.0f%%)\n",
                    truncPct, 100.0 * agg.truncationShareOfDraws());
        if (qualityGateFailed) {
            std::printf("  **WARN: 这批自对弈数据不适合当标签** —— 和棋的终局目标恒为 0,\n"
                        "         截断局更是没有终局。先抬高 --moves / 降低 --sims 让对局分得出胜负\n"
                        "         (既有读数: --moves=60 时 70%% 是截断和棋、critic 的 ρ(V,搜索Q)\n"
                        "          0.511 -> 0.097; --moves=200 时 70%% -> 9%%、ρ -> 0.584)。\n"
                        "         本次不中止训练 (闸门默认只告警); 脚本级硬拦请加 --quality-gate-strict=1\n");
        } else {
            std::printf("  判读: 通过 (数据质量足以当标签)\n");
        }
    }

    /* MoE 路由 (只在骨干含稀疏 MoE 时非空) */
    {
        std::vector<long long> usage;
        ag.moeUsage(usage);
        if (!usage.empty()) {
            /*
               ---- 负载读数的口径 (与 bench_gate_moe / 界面 MoE 负载条同一套) ----
               MaxVio = max_i share_i/(1/E) − 1 (0 = 完美均衡; 与 Loss-Free Balancing
                        论文同口径);
               有效专家 = 份额 > 5% 的专家个数;
               **不用 max/min** —— 它对"最弱专家是 1.1% 还是 2.7%"过敏, 容易把噪声当趋势。
               必须**按前向来源拆开**: 搜索每次决策就几十~几百次前向, 数量上压倒训练批,
               只看合计会把"搜索访问到的局面分布"当成"训练批的路由分布", 于是判不出
               均衡机制有没有生效 (见 RL::PPO::moeUsageSplit)。
            */
            struct LoadStat {
                double maxVio = 0.0, minShare = 0.0;
                int effective = 0;
                long long total = 0;
            };
            auto loadOf = [](const std::vector<long long> &counts) {
                LoadStat s;
                const int e = (int)counts.size();
                for (std::size_t i = 0; i < counts.size(); i++) { s.total += counts[i]; }
                if (e <= 0 || s.total <= 0) {
                    return s;
                }
                double mx = 0.0;
                s.minShare = 1.0;
                for (int i = 0; i < e; i++) {
                    const double sh = (double)counts[(std::size_t)i] / (double)s.total;
                    if (sh > mx) { mx = sh; }
                    if (sh < s.minShare) { s.minShare = sh; }
                    if (sh > 0.05) { s.effective++; }
                }
                s.maxVio = mx * (double)e - 1.0;
                return s;
            };

            const LoadStat all = loadOf(usage);
            std::printf("  MoE 专家使用 (合计): E=%d top-%d | MaxVio %.3f | 最小份额 %.1f%% | "
                        "有效专家 %d/%d | 未使用 %d 个\n",
                        ag.moeExpertCount(), ag.moeTopK(), all.maxVio,
                        100.0 * all.minShare, all.effective, (int)usage.size(),
                        [&usage] {
                            int z = 0;
                            for (std::size_t e = 0; e < usage.size(); e++) {
                                if (usage[e] == 0) { z++; }
                            }
                            return z;
                        }());

            std::vector<long long> trainUse, inferUse;
            ag.moeUsageSplit(trainUse, inferUse);
            if (!trainUse.empty()) {
                const LoadStat tr = loadOf(trainUse);
                const LoadStat inf = loadOf(inferUse);
                std::printf("              训练侧前向 %lld 次: MaxVio %.3f | 最小份额 %.1f%% | "
                            "有效专家 %d/%d   <== 判均衡机制看这一列\n",
                            tr.total, tr.maxVio, 100.0 * tr.minShare,
                            tr.effective, (int)trainUse.size());
                std::printf("              推理侧前向 %lld 次: MaxVio %.3f | 最小份额 %.1f%% | "
                            "有效专家 %d/%d   (搜索访问分布, 不是训练批的路由分布)\n",
                            inf.total, inf.maxVio, 100.0 * inf.minShare,
                            inf.effective, (int)inferUse.size());
                if (tr.total == 0 && ag.lossFreeBias) {
                    std::printf("              [警告] 训练侧为 0 —— 偏置回路读的是批统计, 没有训练\n"
                                "                     前向它一步都不会动 (检查 replayBatch=0?)\n");
                }
            }
            std::vector<float> bias;
            ag.moeBiasSnapshot(bias);
            if (!bias.empty()) {
                std::printf("              偏置 b_i:");
                for (std::size_t i = 0; i < bias.size(); i++) {
                    std::printf(" %+.3f", (double)bias[i]);
                }
                std::printf("   (只进 top-k 比较, 不进输出加权; 极差 %.3f)\n",
                            [&bias] {
                                float lo = bias[0], hi = bias[0];
                                for (std::size_t i = 1; i < bias.size(); i++) {
                                    if (bias[i] < lo) { lo = bias[i]; }
                                    if (bias[i] > hi) { hi = bias[i]; }
                                }
                                return (double)(hi - lo);
                            }());
            }
        }
    }

    if (tb.isOpen()) {
        const long long step = (long long)games.size() + 1;
        RL::Diag::scalarRow(tb, "sum_games", step, (double)games.size());
        RL::Diag::scalarRow(tb, "sum_seconds_total", step, total);
        RL::Diag::scalarRow(tb, "sum_games_per_hour", step,
                            (total > 0.0) ? 3600.0 * (double)games.size() / total : 0.0);
        RL::Diag::scalarRow(tb, "sum_draw_rate", step, agg.drawRate());
        RL::Diag::scalarRow(tb, "sum_end_mate_rate", step, agg.endMateRate());
        RL::Diag::scalarRow(tb, "sum_end_repeat_rate", step, agg.drawRepeatRate());
        RL::Diag::scalarRow(tb, "sum_end_no_capture60_rate", step, agg.drawNoCapture60Rate());
        RL::Diag::scalarRow(tb, "sum_end_truncated_rate", step, agg.truncatedRate());
        RL::Diag::scalarRow(tb, "sum_truncation_share_of_draws", step,
                            agg.truncationShareOfDraws());
        RL::Diag::scalarRow(tb, "sum_captures_per_game_red", step, capRedSum / n);
        RL::Diag::scalarRow(tb, "sum_captures_per_game_black", step, capBlackSum / n);
        RL::Diag::scalarRow(tb, "sum_mean_plies", step, agg.meanPlies());
        RL::Diag::scalarRow(tb, "sum_distinct_openings", step, (double)agg.distinctOpenings());
        std::printf("  CSV 汇总行已写入 (step=%lld)\n", step);
    }

    /*
       [2026-10 第四轮] 混合对手的**实测直方图** (读数, 不是自称):
       采样是"每局一次 U(0,1) 落在权重区间", 所以实际抽中的比例要与配置比对 ——
       "以为在用 50/12.5x4, 其实全抽到 MCTS" 这类偏差在损失曲线上看不出来。
       期望值 = 权重 x 总对局数; 报**偏差**比报比例更直接 (小样本下方差本来就有)。
    */
    if (g_cfg.mixedOpponents) {
        const std::vector<PPOMCTSAgent::OpponentUse> pool = ag.trainOpponentUsage();
        const int total = ag.mixedOpponentGames();
        std::printf("=== 混合对手采样直方图 (共 %d 局抽过对手 / 自计对局 %d) ===\n",
                    total, ag.getTotalEpisodes());
        /*
           [2026-12-20 R7] **两列权重分开印**: `初始` = 配置口径（池子建好、PFSP 还没动它
           那一刻的归一化份额）, `当前` = 报告这一刻真正在用的份额（PFSP 每 N 局重排一次）。
           为什么必须这样: 只印一列时读者会把它当成"我配的 50/12.5x4"，
           而 PFSP 一开后那个数每 N 局都变 —— "PFSP 到底把谁压下去/抬起来"就无从归因。
           实测直方图的**期望值**按 `当前` 算（那才是这一场真正用的采样分布）。
        */
        bool anyRescheduled = false;
        for (std::size_t i = 0; i < pool.size(); i++) {
            if (std::fabs((double)pool[i].weight - (double)pool[i].initialWeight) > 1e-6) {
                anyRescheduled = true;
            }
        }
        std::printf("  权重口径: 初始 = 配置(pool 建好时, PFSP 之前) | 当前 = 报告这一刻(%s)\n",
                    ag.pfspOn() ? "PFSP 每 N 局重排" : "未开 PFSP, 两列应当相同");
        for (std::size_t i = 0; i < pool.size(); i++) {
            const double expect = (double)pool[i].weight * (double)total;
            std::printf("  %-6s 初始 %.3f -> 当前 %.3f | 实测 %3d 局 (期望 %.1f, 偏差 %+d)"
                        " | 走了 %4d 手 | 回退 %d 次 | 得分率 %.3f (%d/%d 分)\n",
                        pool[i].name.c_str(), (double)pool[i].initialWeight,
                        (double)pool[i].weight, pool[i].games, expect,
                        pool[i].games - (int)(expect + 0.5), pool[i].plies,
                        pool[i].unmatched, (double)pool[i].scoreRate,
                        pool[i].score2, pool[i].games * 2);
        }
        if (anyRescheduled) {
            std::printf("  ⚠ 两列**不同** ⇒ 这一场的采样分布是被 PFSP 重排过的, "
                        "不要把它当成命令行配的那组份额\n");
        } else if (ag.pfspOn()) {
            std::printf("  (PFSP 开着但两列相同 ⇒ 这一场里统计还不足以让它改权重)\n");
        }
        std::printf("  学习方进轨迹的手数 = %d (对手的手不计, 这就是"
                    "\"对手不进样本\"的读数)\n", ag.learnerPlyCount());
        /*
           [2026-10 第六轮] 两个"开了才看得见"的读数:
             * 样本过滤的入池/丢弃比 —— 它就是"这一批里有多少已决定局面"的读数,
               调 `--filter-top1` 之前必须先看它;
             * PFSP 的开关状态 —— 否则"权重为什么会变"只能靠回看命令行。
        */
        std::printf("  样本: 入池 %lld / 过滤 %lld (%.1f%%) | PFSP %s\n",
                    ag.keptSampleCount(), ag.filteredSampleCount(),
                    (ag.keptSampleCount() + ag.filteredSampleCount()) > 0
                        ? 100.0 * (double)ag.filteredSampleCount()
                              / (double)(ag.keptSampleCount() + ag.filteredSampleCount())
                        : 0.0,
                    ag.pfspOn() ? "开" : "关");
        /*
           π 的 top-1 份额分布 = 过滤阈值的**校准读数**。第一轮实测（8 sims /
           12 局）里 `--filter-top1=0.9` 的过滤率是 0.0% —— 没有这份分布，
           那个"开了但什么都没发生"的开关与"过滤本来就是零收益"看起来一模一样。
        */
        {
            const long long *bins = ag.keptShareBins;
            long long n = 0;
            for (int i = 0; i < 5; i++) { n += bins[i]; }
            if (n > 0) {
                std::printf("  π top-1 份额: <=0.2 %.1f%% | <=0.4 %.1f%% | <=0.6 %.1f%%"
                            " | <=0.8 %.1f%% | >0.8 %.1f%% | 均值 %.3f (n=%lld)\n",
                            100.0 * (double)bins[0] / (double)n,
                            100.0 * (double)bins[1] / (double)n,
                            100.0 * (double)bins[2] / (double)n,
                            100.0 * (double)bins[3] / (double)n,
                            100.0 * (double)bins[4] / (double)n,
                            (double)(ag.keptTop1ShareSum / (double)n), n);
            }
        }
    }

    if (!g_cfg.bankSave.empty()) {
        std::string err;
        if (!RL::SampleBank::save(g_cfg.bankSave, ag.ppo.replay, bankMeta, &err)) {
            std::printf("  [错误] 样本库保存失败: %s\n  路径: %s\n",
                        err.c_str(), g_cfg.bankSave.c_str());
            return 1;
        }
        /*
           体积读数: 稀疏编码的**唯一**验收方式就是"和稠密口径比一比"。
           稠密口径 = 条数 × stateDim × 4B (state 本身), 再加上动作/合法集的开销
           只会更大 —— 所以这里只报下界, 不假装是完整对比。
        */
        long long bytes = -1;
        if (std::FILE *f = std::fopen(g_cfg.bankSave.c_str(), "rb")) {
            if (std::fseek(f, 0, SEEK_END) == 0) { bytes = (long long)std::ftell(f); }
            std::fclose(f);
        }
        const double denseMB = (double)ag.ppo.replay.size()
                             * (double)bankMeta.stateDim * 4.0 / 1048576.0;
        const double fileMB = (bytes >= 0) ? (double)bytes / 1048576.0 : -1.0;
        if (bytes >= 0 && denseMB > 0.0) {
            std::printf("  样本库已保存: %s | %zu 条 | %.2f MB | 稠密 state 口径 %.2f MB"
                        " | %.2fx\n", g_cfg.bankSave.c_str(), ag.ppo.replay.size(),
                        fileMB, denseMB, denseMB / fileMB);
        } else {
            std::printf("  样本库已保存: %s | %zu 条 | %lld 字节\n",
                        g_cfg.bankSave.c_str(), ag.ppo.replay.size(), bytes);
        }
    }

    if (!g_cfg.savePrefix.empty()) {
        if (ag.saveModel(g_cfg.savePrefix)) {
            std::printf("  权重已保存: %s_actor / %s_critic\n",
                        g_cfg.savePrefix.c_str(), g_cfg.savePrefix.c_str());
        } else {
            std::printf("  [错误] 权重保存失败: %s\n", g_cfg.savePrefix.c_str());
            return 1;
        }
    }
    /* [2026-12 A3] 闸门有牙齿的唯一方式: 显式要求 `--quality-gate-strict=1` */
    if (qualityGateFailed && g_cfg.qualityGateStrict != 0) {
        std::printf("  [闸门] 严格模式: 数据质量闸门判不过 -> 退出码 2\n");
        return 2;
    }
    return 0;
}
