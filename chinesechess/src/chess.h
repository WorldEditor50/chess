#ifndef CHESS_H
#define CHESS_H

#include "stone.h"
#include <algorithm>

class Chess
{
public:
    /* 终局判定结果 (Chess::getResult) */
    enum Result {
        RESULT_ONGOING = 0,
        RESULT_RED_WIN,
        RESULT_BLACK_WIN,
        RESULT_DRAW
    };

    /*
     * ====================================================================
     *  和棋原因 (P0.2, 2026-09) —— "判和"要能归因, 否则和棋率治不到点上
     * ====================================================================
     *
     *  为什么需要它: 在本工程当前的台架下, "和棋"至少是三类**性质完全不同**的事件:
     *
     *    * DRAW_REPEAT       —— 三次重复局面。规则结果, 也是唯一"白嫖和棋"的通道
     *                           (本工程没有长将/长捉判负, 见 chinesechess/docs/rl_plan_optimized.md §0.2)。
     *    * DRAW_NO_CAPTURE60 —— 60 回合 (120 半回合) 无吃子 (自然限着)。
     *                           **注意**: GUI 训练一局上限只有 60 ply, 所以这条在
     *                           训练路径上根本不可达, 只有在 --moves>=120 的 bench 里才会出现。
     *    * 截断              —— 走到手数上限。**这不是规则结果, 是台架产物**,
     *                           但它常常是训练里和棋的大头, 所以必须有办法把它单独数出来。
     *                           截断由调用方记录 (见 RL::Diag::END_TRUNCATED), 规则
     *                           引擎这里只负责前两类。
     *
     *  只把 RESULT_DRAW 折成一个数, 就会把上面三类混成一桶, "和棋率高"因此无法判断
     *  该改裁判、该改课程、还是该改手数上限。
     */
    enum DrawReason {
        DRAW_NONE = 0,       /* 不是和棋 (未终局 / 已分胜负) */
        DRAW_REPEAT,         /* 三次重复局面 */
        DRAW_NO_CAPTURE60    /* 60 回合 (120 半回合) 无吃子 — 自然限着 */
    };

    /* 历史记录: 用于三次重复局面判定; halfMoveClock 在同一记录里以便精确回退 */
    struct HistoryRecord {
        unsigned long long hash;
        int halfMoveClock;
        /*
           ================================================================
            [2026-12-24 M4] **长将 / 长捉判负**需要的两条逐手信息 (默认不填 ⇒ 逐位不变)

           背景: 本工程原来**没有**长将/长捉判负 (见下面 DRAW_REPEAT 的注释与
           docs/opt_ledger_2026_12.md §7.5 的 M4) ⇒ 三次重复一律判和, 于是
           "一直将 + 一直重复" 是白嫖和棋的通道。
           要把这条规则做对, 判和那一刻必须知道**这局棋在重复区间里每一手干了什么**,
           而 `history` 原来只记 hash + 半回合钟。所以在记录里补两个字段:
             * `moverGaveCheck`: 这一手的**走子方**落子后是否把对方将住了 (将军);
             * `chasedId`: 这一手落子后, **动的那颗子**攻击到的敌方棋子 id
               (没有就是 -1)。⚠ 只算**动的子**的攻击 (不是"全场所有己方子") ——
               那是为了把代价压到常数级; 这个简化在下面的注释与文档里都写明。
           代价与开关: 两个字段**只在 `longCheckLoses` 打开时才算**
           (`moveForward` 里 if 一次), 默认关 ⇒ 逐位不变、搜索热路径零开销。
           ================================================================
        */
        short moverGaveCheck;   /* 1 = 这一手落子后对方被将军 (只在开关打开时填) */
        short chasedId;         /* 这一手 "动的子" 攻击到的敌方棋子 id; -1 = 没有 */
    };

    /* 棋盘映射 & 棋子数组 (原 static Stone::map / Stone::children) */
    StoneMap<Stone> m_map;
    std::array<Stone*, 32> m_children;

    /* 红方 */
    Che redChe1;
    Ma redMa1;
    Xiang redXiang1;
    Shi redShi1;
    Jiang redJiang;
    Shi redShi2;
    Xiang redXiang2;
    Ma redMa2;
    Che redChe2;
    Pao redPao1;
    Pao redPao2;
    Bing redBing1;
    Bing redBing2;
    Bing redBing3;
    Bing redBing4;
    Bing redBing5;
    /* 黑方 */
    Che blackChe1;
    Ma blackMa1;
    Xiang blackXiang1;
    Shi blackShi1;
    Jiang blackJiang;
    Shi blackShi2;
    Xiang blackXiang2;
    Ma blackMa2;
    Che blackChe2;
    Pao blackPao1;
    Pao blackPao2;
    Bing blackBing1;
    Bing blackBing2;
    Bing blackBing3;
    Bing blackBing4;
    Bing blackBing5;
    /* 棋子集合引用 (保持与 m_children 同步) */
    std::array<Stone*, 32> &stones;
    /* 棋子-位置价值表 (Piece-Square Tables) */
    static const double chePST[10][9];
    static const double maPST[10][9];
    static const double paoPST[10][9];
    static const double bingPST[10][9];
    static const double jiangPST[10][9];
    static const double shiPST[10][9];
    static const double xiangPST[10][9];
    /* 局面价值项开关 (Phase 5): 默认开; 关掉用于 A/B 归因, 见 evaluate() 的说明 */
    static bool g_positionalEvalEnabled;
    /* [2026-12-24 M4] 长将/长捉判负开关: 默认 **关** (打开即改变游戏本身, 见 setter 注释) */
    static bool g_longCheckLoses;
    /*
       [M4] "动的子" 攻击到的敌方棋子 id (在 moveForward 里算好, pushHistory 抄进记录)。
       -1 = 没有; 只在 g_longCheckLoses 打开时才去算。
    */
    short m_pushChasedId = -1;
public:
    Chess();
    Chess(const Chess &other);
    Chess& operator=(const Chess &other);
    ~Chess();
    Stone *get(int id);
    void reset();
    void moveForward(const Step* s, double &totalReward);
    void moveBack(const Step *s, double &totalReward);
    /*
     * sample() 只产生**合法**走法 (伪合法走法再过滤掉"走后自己被将/照面"),
     * 所以所有 agent / GUI / 搜索都能直接用它, 不需要各自再校验一次。
     * samplePseudo() 保留伪合法版本, 仅用于实现 sample() 自身。
     */
    void sample(int color, std::vector<Step *> &steps);
    void samplePseudo(int color, std::vector<Step *> &steps);
    int isGameOver();
    bool isInCheck(int color);
    /* target 是否被 byColor 方的任何棋子攻击 (含飞将规则) */
    bool isAttacked(const Pos &target, int byColor);
    /* 把 s 落到棋盘上再撤销, 判断走后自己是否被将 */
    bool isLegalMove(int color, const Step *s);
    /*
     * ---- 自由走子 (调试, 2026-09 用户口径: "被将军时我希望能移动所有棋子") ----
     *
     * 为 true 时 `applyMove` 跳过棋子的形状校验, 于是任意棋子可以走到棋盘上任意一格
     * (仍不能吃自己的子)。用途: 摆局面 / 让玩家在残局里任意调整子力 —— 形状规则
     * (马走日、兵只前进、仕不出九宫…) 会挡住这类操作。
     *
     * ⚠ 这不是"合法的象棋": 打开之后局面可以走到规则上不存在的状态。
     *   默认 false, 而且**不参与任何搜索/评估路径** —— 只有 GUI 的
     *   "自由走子(调试)" 勾选框会打开它 (见 ChessBoard::setFreeMoveEnabled)。
     */
    bool freeMove = false;

    /*
     * isLegalMove() 的热路径版本: inCheck 由调用方预先算好 (它的值只取决于走之前
     * 的局面, 同一批候选走法共享)。搜索 / 走法生成里应当用这个重载, 避免每个
     * 走法都重算一次 isInCheck()。
     */
    bool isLegalMoveInternal(int color, const Step *s, bool inCheck);
    /* 该方是否还有合法走法 (将杀 / 困毙判定) */
    bool hasLegalMoves(int color);
    /*
     * 三次重复局面 或 60 回合(120 半回合)内无吃子 -> 和棋
     * reason (可选, P0.2): 非空时写回**是哪一类**和棋; 不是和棋时一律置 DRAW_NONE。
     */
    bool isDraw(DrawReason *reason = nullptr);
    /*
     * 完整终局判定 (含将杀/困毙/和棋); colorToMove = 轮到谁走
     * reason (可选, P0.2): 非空时写回和棋原因 (分胜负/未终局 -> DRAW_NONE)。
     */
    int getResult(int colorToMove, DrawReason *reason = nullptr);
    /* 优化: 增强评估函数 */
    double evaluate();
    /*
     * 完整局面价值 = evaluate() (材质+PST) + positionalScore() (将安全/空间/士象)。
     * **刻意与 evaluate() 分开**: evaluate() 是 ABAgent 的叶子评估 (一步 depth-4 要调
     * 约 170 万次, 叠加局面项会让它慢 6.5 倍、把等时间深度吃回去), 而这一路只给 RL 的
     * 势能塑形 Φ 用 (每手两次)。
     */
    double evaluatePositional();
    /*
     * 局面价值项 (Phase 5, 2026-09): 将安全 / 九宫受攻 / 攻击对方将 / 士象完整度。
     * 返回**黑方视角**的加权和 (与 evaluate() 同一口径), 由 evaluate() 在末尾叠加。
     * 它同时是势能 Φ 的原料 —— Φ 把"棋盘局面价值评估"接进 PPO 的训练信号。
     */
    double positionalScore();
    /*
     * ---- [2026-12-19 §T35] 手工评估的**特征向量**（黑方视角，14 维）----
     *
     * 为什么要它：`evaluatePositional()` 是对这 14 个特征的**线性**组合
     *   （材质 6 项 + PST + 被将 + 攻将 + 悬子 + 士象 + 车炮机动 + 马机动 + 空间），
     * 但那些系数全是**手写常数**。而叶子用的就是它（`leafHandBlend=1.0`），
     * 是**目前唯一通道畅通**的可学对象（critic 那条路被 §11.8 否掉：ρ(V,Q)=0.18~0.22）。
     * 有了特征向量就能把权重用最小二乘拟合到 ab-4 的搜索分
     * （见 `test/bench_eval_fit_main.cpp`），再用 `setEvalWeightOverride` 做 A/B。
     *
     * 契约：
     *   * **默认路径逐位不变**：不设覆盖时 `evaluatePositional()` 走的还是原来那两行；
     *   * 默认权重下 `Σ w_i·f_i` 必须与 `evaluatePositional()` 相等（`test_reward_diag`
     *     有一条断言钉住它 —— 否则"拟合出来的权重"与"实际用的权重"就会悄悄错位）。
     */
    static constexpr int kEvalFeatureCount = 14;
    static const char *evalFeatureName(int i);
    void evalFeatureVector(double *out);
    /* 权重覆盖：nullptr = 用代码里的常数（默认，逐位不变）；n 必须 == kEvalFeatureCount */
    static bool setEvalWeightOverride(const double *w, int n);
    static void clearEvalWeightOverride();
    static const double *evalWeightOverride();
    /*
     * 空间 / 机动性 (Phase 5, 黑方视角): 逐子几何地数"可达格数"与"伸进对方半场的
     * 格数" —— 它的意义是让**不吃子的着法也能改变局面价值** (材质要等吃子才动,
     * 而调子/占位/争空间的价值在未来的选择权里)。不用 isAttacked, 因为这里是 AB
     * 叶子热路径。被 positionalScore() 叠加。
     */
    double activityScore();
    /* 单个棋子是否攻击 target (positionalScore 内部用) */
    bool isAttackedOne(const Pos &target, const Stone *s);
    /*
     * 局面价值项的开关: 默认开。留它出来是为了做 A/B —— 改 evaluate() 会同时改掉
     * ABAgent 与 EVAB 的预训练标签, 必须能"关掉再量一遍"才能归因。
     */
    static void setPositionalEvalEnabled(bool on) { g_positionalEvalEnabled = on; }
    static bool positionalEvalEnabled() { return g_positionalEvalEnabled; }
    /* 长将/循环走法检测 */
    void pushHistory();
    bool isRepetition();
    /*
     * ====================================================================
     *  [2026-12-24 M4] **长将 / 长捉判负** (默认关 ⇒ 与改动前逐位相同)
     * ====================================================================
     * 现状 (改动前): 三次重复一律 `RESULT_DRAW` —— 本工程没有长将/长捉判负
     * (见上面 DRAW_REPEAT 那条注释)。于是"一直将、一直追同一个子"是白嫖和棋的通道。
     *
     * 打开之后 (`setLongCheckLoses(true)`):
     *   `isRepetition()` 成立 (同一局面第 3 次出现) 时, 再判一次**是谁在重复**:
     *     * 如果在重复区间里, 某一方**每一步都在将军** ⇒ 那一方**判负** (长将);
     *     * 否则, 如果在重复区间里, 某一方**每一步都在追同一个棋子** ⇒ 那一方**判负** (长捉);
     *     * 都不是 ⇒ 照旧判和。
     *   `getResult` 因此可能给出 `RESULT_RED_WIN/BLACK_WIN` 而不是 `RESULT_DRAW`。
     *
     * **两条刻意写明的简化** (都与"代价必须留在常数级"有关, 别当它是完整规则):
     *   1. "追"只看**动的那颗子**能不能吃到某个敌方棋子 (不是全场所有己方子的攻击),
     *      而且要求**同一个**被追棋子 id 在整个区间里不变;
     *   2. 追**兵/卒** 不计 (兵只能前进, 逼它走不算"捉"—— 这是象棋规则的通行例外);
     *      不判"兑子/受保护子"等细则。
     * ⚠ 这是一个**行为改动**: 打开它 = 改变游戏本身, 训练/评测的旧读数一律不可比。
     *   所以默认关, 读数与影响面见 docs/opt_ledger_2026_12.md §8 (M4)。
     */
    static void setLongCheckLoses(bool on) { g_longCheckLoses = on; }
    static bool longCheckLoses() { return g_longCheckLoses; }
    /*
     * 谁在长将/长捉 (返回 Stone::COLOR_RED / COLOR_BLACK / COLOR_NONE)。
     * 只在 `isRepetition()` 成立时有意义; `outChasedId` 可拿到"被追的棋子 id" (-1 = 无)。
     */
    int repetitionOffender(short *outChasedId = nullptr) const;
    std::vector<HistoryRecord> history;
    unsigned long long computeHash();
    /*
     * ============================================================
     *  ---- 增量 Zobrist 哈希 (2026-10) ----
     * ============================================================
     * 事实: computeHash() 每次都要扫 32 个棋子重算键 (实测 26 ns), 而它在搜索里
     * 每个**节点**至少付两次 (置换表探测 + isRepetition), 每次 moveForward 里的
     * pushHistory() 还要再付一次 —— depth-5 (11 万节点) 光哈希就是百万次量级,
     * 实测约占节点成本的 30~40% (test_evab profile 的 computeHash/isRepetition 读数)。
     *
     * 做法: moveForward/moveBack 用 Zobrist 增量维护 m_hash (一步 = xor 2~4 个键),
     * pushHistory() / isRepetition() / 置换表都读它。**computeHash() 的语义一字不变
     * (仍然是全量重算)** —— 既有调用方不受影响; 需要 O(1) 的新代码读 hashCached()。
     *
     * ⚠ 唯一的新约定: 直接改棋盘 (不走 moveForward/moveBack) 的调用方必须调
     *   refreshHash()。本工程里的这类调用方 (DQN/PG 系的 warmup: 先快照、再原地
     *   恢复) 恢复到的正是 m_hash 描述的那个局面, 所以它自然仍然一致; refreshHash()
     *   是兜底手段, 也是 test_evab [1] 用来构造"直接改棋盘"场景的入口。
     */
    unsigned long long hashCached() const { return m_hash; }
    void refreshHash() { m_hash = computeHashFull(); }
    /* 全量重算 (const): refreshHash 与 "增量值是否还正确" 的断言用 */
    unsigned long long computeHashFull() const;
    /*
     * Zobrist 随机键表 (32 棋子 x 90 格 + 1 个"轮到黑方"键)。
     * computeHash() 用它算置换表键与重复局面键: 随机键之间的相关性远低于原来那种
     * (id | x<<8 | y<<12) 的结构化异或, 因此适合作为 TT 的键。
     */
    static const std::array<unsigned long long, 32*90 + 1> &zobrist();

    /* 当前走棋方 (由 moveForward/moveBack/reset 维护, 参与局面哈希) */
    int sideToMove;
    /* 距上一次吃子的半回合数 */
    int halfMoveClock;

private:
    /* 只改棋盘, 不做 history / sideToMove / 收益记账 (供 moveForward 与 isLegalMove 共用) */
    bool applyMove(const Step *s);
    void undoMove(const Step *s);
    /* 增量维护的 Zobrist 键 (见 hashCached() 的注释) */
    unsigned long long m_hash = 0;
};

/* ====================================================================
 *  终局口径统一 (Phase 6, 2026-09)
 * ====================================================================
 *
 *  把 Chess::getResult() 的结果换算成"**某一步走子方**视角"的终局值。
 *
 *  为什么需要它: 工程里曾经并存**三套**终局定义 ——
 *    * isGameOver()  只看将帅是否存活 (便宜), 于是"被将死""判和"都不是终局;
 *    * getResult()   完整 (将杀/困毙/吃将/三次重复/60 回合无吃子判和);
 *    * trainSelfPlay 里还有一条"没有合法走法"的分支自己算赢家。
 *  各处按各自的口径取 ±1, 于是同一个终局事件在不同路径上含义不同, 而且
 *  **rollout 里的"被将死"根本不终止** —— 截断处一律给 0, 价值目标因此没有信号。
 *
 *  现在统一走 getResult() + 这个换算函数。调用点都在 moveForward **之后**,
 *  所以 getResult 的参数应当是 chess.sideToMove (刚被落子翻转成对手)。
 * ==================================================================== */
inline float outcomeForMover(int chessResult, int moverColor)
{
    if (chessResult == Chess::RESULT_DRAW) {
        return 0.0f;
    }
    if (chessResult == Chess::RESULT_ONGOING) {
        return 0.0f;   /* 未终局; 调用方应当先判 isOngoing */
    }
    const bool redWon = (chessResult == Chess::RESULT_RED_WIN);
    const bool moverIsRed = (moverColor == Stone::COLOR_RED);
    return (redWon == moverIsRed) ? REWARD_TERMINAL : -REWARD_TERMINAL;
}

/* ====================================================================
 *  winnerOfResult: Chess::Result -> 赢家颜色 (和棋 / 未终局 = COLOR_NONE)
 *
 *  为什么需要它: 统计胜负的地方屡次把 **Chess::Result 直接和 Stone::Color 比较**,
 *  而这两个枚举的数值是错位的 ——
 *      RESULT_ONGOING=0, RESULT_RED_WIN=1, RESULT_BLACK_WIN=2, RESULT_DRAW=3
 *      COLOR_RED=0,      COLOR_BLACK=1,   COLOR_NONE=2
 *  于是 `gameResult == Stone::COLOR_BLACK` 实际匹配的是 **RESULT_RED_WIN**
 *  (1 == 1), 红胜被记成黑胜; 而 `== Stone::COLOR_RED` 匹配 RESULT_ONGOING (0),
 *  黑胜(2) 谁都匹配不上 —— 胜率面板因此是错的, 而且不会报任何错。
 *  统计口径一律走这个函数, 不要再手写比较。
 * ==================================================================== */
inline int winnerOfResult(int chessResult)
{
    if (chessResult == Chess::RESULT_RED_WIN) {
        return Stone::COLOR_RED;
    }
    if (chessResult == Chess::RESULT_BLACK_WIN) {
        return Stone::COLOR_BLACK;
    }
    return Stone::COLOR_NONE;   /* 和棋 / 未终局 */
}

#endif // CHESS_H
