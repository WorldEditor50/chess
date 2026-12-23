#include "chess.h"

/* ============================================================
 * 棋子-位置价值表 (Piece-Square Tables)
 * 红方视角 (黑方使用时应镜像翻转)
 * 数值越大表示该位置对该棋子越有利
 * 中心控制、进攻性位置给予更高权重
 * ============================================================ */

/* 车: 控制开放线, 占据中心 */
const double Chess::chePST[10][9] = {
    {0.00, 0.01, 0.02, 0.03, 0.05, 0.03, 0.02, 0.01, 0.00},
    {0.01, 0.05, 0.06, 0.07, 0.08, 0.07, 0.06, 0.05, 0.01},
    {0.02, 0.06, 0.08, 0.10, 0.13, 0.10, 0.08, 0.06, 0.02},
    {0.03, 0.07, 0.10, 0.12, 0.15, 0.12, 0.10, 0.07, 0.03},
    {0.03, 0.07, 0.10, 0.12, 0.18, 0.12, 0.10, 0.07, 0.03},
    {0.03, 0.07, 0.10, 0.12, 0.15, 0.12, 0.10, 0.07, 0.03},
    {0.02, 0.06, 0.08, 0.10, 0.13, 0.10, 0.08, 0.06, 0.02},
    {0.01, 0.05, 0.06, 0.07, 0.08, 0.07, 0.06, 0.05, 0.01},
    {0.01, 0.03, 0.04, 0.05, 0.06, 0.05, 0.04, 0.03, 0.01},
    {0.00, 0.01, 0.02, 0.03, 0.05, 0.03, 0.02, 0.01, 0.00}
};

/* 马: 中心区域价值高, 边角价值低 */
const double Chess::maPST[10][9] = {
    {0.00, 0.00, 0.01, 0.02, 0.02, 0.02, 0.01, 0.00, 0.00},
    {0.00, 0.02, 0.04, 0.05, 0.05, 0.05, 0.04, 0.02, 0.00},
    {0.01, 0.04, 0.08, 0.10, 0.12, 0.10, 0.08, 0.04, 0.01},
    {0.02, 0.05, 0.10, 0.14, 0.16, 0.14, 0.10, 0.05, 0.02},
    {0.02, 0.05, 0.10, 0.14, 0.18, 0.14, 0.10, 0.05, 0.02},
    {0.02, 0.05, 0.10, 0.14, 0.16, 0.14, 0.10, 0.05, 0.02},
    {0.01, 0.04, 0.08, 0.10, 0.12, 0.10, 0.08, 0.04, 0.01},
    {0.00, 0.02, 0.04, 0.05, 0.05, 0.05, 0.04, 0.02, 0.00},
    {0.00, 0.00, 0.01, 0.02, 0.02, 0.02, 0.01, 0.00, 0.00},
    {0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00}
};

/* 炮: 需要灵活位置, 中心及兵线价值高 */
const double Chess::paoPST[10][9] = {
    {0.00, 0.00, 0.02, 0.03, 0.03, 0.03, 0.02, 0.00, 0.00},
    {0.01, 0.02, 0.04, 0.05, 0.06, 0.05, 0.04, 0.02, 0.01},
    {0.02, 0.04, 0.06, 0.08, 0.10, 0.08, 0.06, 0.04, 0.02},
    {0.03, 0.05, 0.08, 0.10, 0.12, 0.10, 0.08, 0.05, 0.03},
    {0.03, 0.05, 0.08, 0.10, 0.14, 0.10, 0.08, 0.05, 0.03},
    {0.03, 0.05, 0.08, 0.10, 0.12, 0.10, 0.08, 0.05, 0.03},
    {0.02, 0.04, 0.06, 0.08, 0.10, 0.08, 0.06, 0.04, 0.02},
    {0.01, 0.02, 0.04, 0.05, 0.06, 0.05, 0.04, 0.02, 0.01},
    {0.00, 0.01, 0.02, 0.03, 0.04, 0.03, 0.02, 0.01, 0.00},
    {0.00, 0.00, 0.02, 0.03, 0.03, 0.03, 0.02, 0.00, 0.00}
};

/* 兵/卒: 过河后价值激增, 中路兵价值更高 */
const double Chess::bingPST[10][9] = {
    {0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00},
    {0.00, 0.01, 0.02, 0.03, 0.04, 0.03, 0.02, 0.01, 0.00},
    {0.01, 0.03, 0.06, 0.08, 0.10, 0.08, 0.06, 0.03, 0.01},
    {0.02, 0.05, 0.08, 0.12, 0.15, 0.12, 0.08, 0.05, 0.02},
    {0.03, 0.07, 0.10, 0.14, 0.20, 0.14, 0.10, 0.07, 0.03},
    {0.04, 0.08, 0.12, 0.16, 0.22, 0.16, 0.12, 0.08, 0.04},
    {0.03, 0.06, 0.09, 0.12, 0.15, 0.12, 0.09, 0.06, 0.03},
    {0.02, 0.04, 0.06, 0.08, 0.10, 0.08, 0.06, 0.04, 0.02},
    {0.01, 0.02, 0.03, 0.04, 0.06, 0.04, 0.03, 0.02, 0.01},
    {0.00, 0.00, 0.01, 0.02, 0.03, 0.02, 0.01, 0.00, 0.00}
};

/* 帅/将: 安全优先, 中路较安全 */
const double Chess::jiangPST[10][9] = {
    {0.00, 0.00, 0.00, 0.01, 0.02, 0.01, 0.00, 0.00, 0.00},
    {0.00, 0.00, 0.00, 0.02, 0.03, 0.02, 0.00, 0.00, 0.00},
    {0.00, 0.00, 0.00, 0.03, 0.05, 0.03, 0.00, 0.00, 0.00},
    {0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00},
    {0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00},
    {0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00},
    {0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00},
    {0.00, 0.00, 0.00, 0.03, 0.05, 0.03, 0.00, 0.00, 0.00},
    {0.00, 0.00, 0.00, 0.02, 0.03, 0.02, 0.00, 0.00, 0.00},
    {0.00, 0.00, 0.00, 0.01, 0.02, 0.01, 0.00, 0.00, 0.00}
};

/* 仕/士: 保护将/帅, 靠内线价值高 */
const double Chess::shiPST[10][9] = {
    {0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00},
    {0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00},
    {0.00, 0.00, 0.00, 0.05, 0.08, 0.05, 0.00, 0.00, 0.00},
    {0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00},
    {0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00},
    {0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00},
    {0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00},
    {0.00, 0.00, 0.00, 0.05, 0.08, 0.05, 0.00, 0.00, 0.00},
    {0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00},
    {0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00}
};

/* 相/象: 防守为主, 靠近将/帅区域价值高 */
const double Chess::xiangPST[10][9] = {
    {0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00},
    {0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00},
    {0.00, 0.00, 0.02, 0.00, 0.00, 0.00, 0.02, 0.00, 0.00},
    {0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00},
    {0.00, 0.00, 0.02, 0.00, 0.00, 0.00, 0.02, 0.00, 0.00},
    {0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00},
    {0.00, 0.00, 0.02, 0.00, 0.00, 0.00, 0.02, 0.00, 0.00},
    {0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00},
    {0.00, 0.00, 0.02, 0.00, 0.00, 0.00, 0.02, 0.00, 0.00},
    {0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00}
};

/* 局面价值项开关 (Phase 5): 定义在这里, 默认开 */
bool Chess::g_positionalEvalEnabled = true;
/*
   [2026-12-24 M4] 长将/长捉判负 —— **默认关** (打开 = 改变游戏本身, 旧读数一律不可比)。
   读数与影响面见 docs/opt_ledger_2026_12.md §8 (M4); test_rules 有两条对照断言
   (关: 三次重复判和; 开: 长将/长捉那一方判负)。
*/
bool Chess::g_longCheckLoses = false;

/*
   [2026-12-19 §T35] 手工评估的**权重覆盖**（默认关 ⇒ evaluatePositional() 逐位不变）。
   放在这里是因为 `evaluatePositional()` 要用到它们；定义见文件靠后的
   `evalFeatureVector` 那一段。
*/
namespace {
constexpr int kEvalFeat = Chess::kEvalFeatureCount;
double g_evalWeightOverrideArr[kEvalFeat];
bool g_evalWeightOverrideOn = false;
} // namespace

/* 位置价值函数 */
static double getPositionValue(int type, int color, int x, int y, const double pst[10][9])
{
    if (color == Stone::COLOR_RED) {
        /* 红方: 使用原表 */
        return pst[x][y];
    } else {
        /* 黑方: 上下镜像 (x -> 9-x) */
        return pst[9 - x][y];
    }
}

/* 增强评估函数: 材质 + 位置 */
double Chess::evaluate()
{
    double score = 0.0;
    for (int i = 0; i < 32; i++) {
        Stone *s = m_children[i];
        if (s == nullptr || s->alive == false) {
            continue;
        }
        double matVal = s->value;
        double posVal = 0.0;
        switch (s->type) {
        case Stone::TYPE_CHE:   posVal = getPositionValue(s->type, s->color, s->pos.x, s->pos.y, chePST);   break;
        case Stone::TYPE_MA:    posVal = getPositionValue(s->type, s->color, s->pos.x, s->pos.y, maPST);    break;
        case Stone::TYPE_PAO:   posVal = getPositionValue(s->type, s->color, s->pos.x, s->pos.y, paoPST);   break;
        case Stone::TYPE_BING:  posVal = getPositionValue(s->type, s->color, s->pos.x, s->pos.y, bingPST);  break;
        case Stone::TYPE_JIANG: posVal = getPositionValue(s->type, s->color, s->pos.x, s->pos.y, jiangPST); break;
        case Stone::TYPE_SHI:   posVal = getPositionValue(s->type, s->color, s->pos.x, s->pos.y, shiPST);   break;
        case Stone::TYPE_XIANG: posVal = getPositionValue(s->type, s->color, s->pos.x, s->pos.y, xiangPST); break;
        }
        /* 返回值从AI(黑方)视角: 正=AI有利 */
        if (s->color == Stone::COLOR_BLACK) {
            score += matVal + posVal;
        } else {
            score -= matVal + posVal;
        }
    }
    /*
       ---- 局面价值项刻意**不**并进这里 ----
       evaluate() 是 ABAgent 的**叶子评估**, 一步 depth-4 搜索要调约 170 万次。实测
       叠加局面项 (将安全/空间/士象) 之后一次评估从 0.10 us 涨到 0.65 us (**6.5 倍**),
       depth-4 单步从约 0.5 s 涨到 1.27 s —— 在等时间对局里等于把搜索深度吃回去,
       是"评估更准"换"搜得更浅"。而局面价值真正该去的地方是 **RL 的势能 Φ**
       (每手只算两次, 开销可以忽略): 见 evaluatePositional()。
    */
    return score;
}

/* ------------------------------------------------------------------
 *  evaluatePositional: 完整局面价值 = 材质 + PST + 局面项 (供 RL 的势能 Φ 用)
 *
 *  与 evaluate() 的分工:
 *    * evaluate()            给 ABAgent / EVAB 的**叶子评估**: 极便宜 (0.10 us), 不能动;
 *    * evaluatePositional()  给 PPO 的**势能塑形** Φ: 每手两次, 可以算得细一点。
 *  把"将安全 / 空间 / 机动性 / 士象完整度"放在后者, 既拿到了局面信息, 又不拖慢 AB。
 *
 *  开关 g_positionalEvalEnabled 只影响这一路 —— 用来做势能塑形的 A/B。
 * ------------------------------------------------------------------ */
double Chess::evaluatePositional()
{
    /*
       [2026-12-19 §T35] 权重覆盖（默认 **不设** ⇒ 走下面原来的两行，逐位不变）。
       设了覆盖就按 `Σ w_i·f_i` 算 —— 那是把手工评估的常数换成"拟合到 ab-4 搜索分"
       的权重用的（见 `evalFeatureVector` 与 `bench_eval_fit`）。
       ⚠ 覆盖生效时**不看** `g_positionalEvalEnabled`（权重里已经含局面项）——
          这一点必须写明，否则"我关了局面项却没生效"会变成又一个哑旋钮。
    */
    const double *ov = evalWeightOverride();
    if (ov != nullptr) {
        double f[kEvalFeatureCount];
        evalFeatureVector(f);
        double s = 0.0;
        for (int i = 0; i < kEvalFeatureCount; i++) {
            s += ov[i] * f[i];
        }
        return s;
    }
    return evaluate() + (g_positionalEvalEnabled ? positionalScore() : 0.0);
}

/* ------------------------------------------------------------------
 *  [2026-12-19 §T35] 手工评估的特征向量 / 权重覆盖
 *
 *  特征下标（全部**黑方视角**，与 evaluate()/positionalScore() 同一口径）：
 *    0..5  材质计数差 (黑−红): 车 / 马 / 炮 / 兵 / 士 / 象   (权 = Stone::value_*)
 *    6     PST 和 (黑−红, 含将的 PST)                        (权 = 1.0)
 *    7     被将: (红被将 ? 1 : 0) − (黑被将 ? 1 : 0)         (权 = 0.50)
 *    8     攻将子数: 攻红将 − 攻黑将                          (权 = 0.09)
 *    9     悬子价值: 红悬子 − 黑悬子 (按 Stone::value 计)     (权 = 0.25)
 *    10    士象完整度: 黑士象数 − 红士象数                    (权 = 0.04)
 *    11    车/炮可达格数差 (黑−红)                            (权 = 0.004)
 *    12    马可走数差 (黑−红)                                 (权 = 0.002)
 *    13    车/炮"在对方半场"可达格数差 (黑−红)                (权 = 0.006)
 *
 *  几何部分刻意**照抄** positionalScore()/activityScore()（而不是重构它们）：
 *  那两条是 AB 叶子热路径，改成"先计数再乘"会改浮点求和顺序 ⇒ 默认路径不再逐位相同。
 *  代价是两处几何要同步 —— `test_reward_diag` 用
 *  `|Σ w_default·f − evaluatePositional()| < 1e-9` 把这条一致性钉住（不同步就会红）。
 * ------------------------------------------------------------------ */
namespace {
/*
   [2026-12-19 §T35] 环境变量 `CHESS_EVAL_WEIGHTS`（14 个逗号分隔的数字）⇒ 权重覆盖。
   为什么走环境变量：拟合出来的权重需要**不改代码**就能做 A/B（40 局配对 vs MCTS-800）。
   不设 / 数量不对 ⇒ **不启用**（默认路径逐位不变），并且**响亮报错**而不是静默半开 ——
   本仓库最贵的一类错就是"设了却没生效"。
   函数内 static ⇒ C++11 保证只初始化一次（evaluatePositional 会在搜索里被高频调用）。
*/
void initEvalWeightOverrideFromEnvOnce()
{
    static const bool once = []() -> bool {
        const char *s = std::getenv("CHESS_EVAL_WEIGHTS");
        if (s == nullptr || *s == '\0') { return false; }
        double w[kEvalFeat];
        int n = 0;
        const char *p = s;
        while (n < kEvalFeat) {
            char *end = nullptr;
            const double v = std::strtod(p, &end);
            if (end == p) { break; }
            w[n++] = v;
            p = end;
            if (*p == ',') { ++p; }
        }
        if (n != kEvalFeat) {
            std::fprintf(stderr,
                         "[Chess] ⚠ CHESS_EVAL_WEIGHTS 解出 %d 个数（需要 %d 个）⇒ "
                         "**不启用**覆盖，仍用手写权重\n", n, kEvalFeat);
            return false;
        }
        const bool ok = Chess::setEvalWeightOverride(w, kEvalFeat);
        if (ok) {
            std::fprintf(stderr, "[Chess] 手工评估权重覆盖: 已启用 CHESS_EVAL_WEIGHTS (%d 维)\n",
                         kEvalFeat);
        }
        return ok;
    }();
    (void)once;
}
} // namespace

const double *Chess::evalWeightOverride()
{
    initEvalWeightOverrideFromEnvOnce();
    return g_evalWeightOverrideOn ? g_evalWeightOverrideArr : nullptr;
}

bool Chess::setEvalWeightOverride(const double *w, int n)
{
    if (w == nullptr || n != kEvalFeat) { return false; }
    for (int i = 0; i < kEvalFeat; i++) { g_evalWeightOverrideArr[i] = w[i]; }
    g_evalWeightOverrideOn = true;
    return true;
}

void Chess::clearEvalWeightOverride()
{
    g_evalWeightOverrideOn = false;
}

const char *Chess::evalFeatureName(int i)
{
    static const char *kNames[kEvalFeat] = {
        "mat_che", "mat_ma", "mat_pao", "mat_bing", "mat_shi", "mat_xiang",
        "pst", "in_check", "attackers_on_king", "hanging_value", "guards",
        "mob_che_pao", "mob_ma", "space_che_pao"
    };
    if (i < 0 || i >= kEvalFeat) { return "?"; }
    return kNames[i];
}

void Chess::evalFeatureVector(double *out)
{
    for (int i = 0; i < kEvalFeat; i++) { out[i] = 0.0; }

    /* ---- 材质计数差 + PST —— 与 evaluate() 同一套取值 ---- */
    for (int i = 0; i < 32; i++) {
        Stone *s = m_children[i];
        if (s == nullptr || s->alive == false) { continue; }
        const double sign = (s->color == Stone::COLOR_BLACK) ? 1.0 : -1.0;
        int idx = -1;
        double pst = 0.0;
        switch (s->type) {
        case Stone::TYPE_CHE:   idx = 0; pst = getPositionValue(s->type, s->color, s->pos.x, s->pos.y, chePST);   break;
        case Stone::TYPE_MA:    idx = 1; pst = getPositionValue(s->type, s->color, s->pos.x, s->pos.y, maPST);    break;
        case Stone::TYPE_PAO:   idx = 2; pst = getPositionValue(s->type, s->color, s->pos.x, s->pos.y, paoPST);   break;
        case Stone::TYPE_BING:  idx = 3; pst = getPositionValue(s->type, s->color, s->pos.x, s->pos.y, bingPST);  break;
        case Stone::TYPE_SHI:   idx = 4; pst = getPositionValue(s->type, s->color, s->pos.x, s->pos.y, shiPST);   break;
        case Stone::TYPE_XIANG: idx = 5; pst = getPositionValue(s->type, s->color, s->pos.x, s->pos.y, xiangPST); break;
        case Stone::TYPE_JIANG: idx = -1; pst = getPositionValue(s->type, s->color, s->pos.x, s->pos.y, jiangPST); break;
        default: break;
        }
        if (idx >= 0) { out[idx] += sign; }
        out[6] += sign * pst;
    }

    /* ---- 被将 / 攻将 / 悬子 / 士象 —— 与 positionalScore() 同一套判定 ---- */
    const Pos blackJiangPos = blackJiang.pos;
    const Pos redJiangPos   = redJiang.pos;
    const bool blackInCheck = (blackJiang.alive && isAttacked(blackJiangPos, Stone::COLOR_RED));
    const bool redInCheck   = (redJiang.alive && isAttacked(redJiangPos, Stone::COLOR_BLACK));
    if (redInCheck)  { out[7] += 1.0; }
    if (blackInCheck) { out[7] -= 1.0; }
    int attOnBlack = 0, attOnRed = 0;
    for (int i = Stone::ID_RED; i < Stone::ID_RED_END; i++) {
        Stone *st = m_children[i];
        if (st != nullptr && st->alive && blackJiang.alive && isAttackedOne(blackJiangPos, st)) {
            attOnBlack++;
        }
    }
    for (int i = Stone::ID_BLACK; i < Stone::ID_BLACK_END; i++) {
        Stone *st = m_children[i];
        if (st != nullptr && st->alive && redJiang.alive && isAttackedOne(redJiangPos, st)) {
            attOnRed++;
        }
    }
    out[8] += (double)attOnRed - (double)attOnBlack;
    for (int i = 0; i < 32; i++) {
        Stone *st = m_children[i];
        if (st == nullptr || st->alive == false) { continue; }
        const int enemy = (st->color == Stone::COLOR_BLACK) ? Stone::COLOR_RED
                                                            : Stone::COLOR_BLACK;
        if (st->type != Stone::TYPE_JIANG && isAttacked(st->pos, enemy)
                && !isAttacked(st->pos, st->color)) {
            const double hv = st->value;
            if (st->color == Stone::COLOR_BLACK) { out[9] -= hv; }
            else                                 { out[9] += hv; }
        }
        if (st->type == Stone::TYPE_SHI || st->type == Stone::TYPE_XIANG) {
            if (st->color == Stone::COLOR_BLACK) { out[10] += 1.0; }
            else                                 { out[10] -= 1.0; }
        }
    }

    /* ---- 机动性 / 空间 —— 与 activityScore() 同一套几何（车炮 / 马分开计数）---- */
    for (int i = 0; i < 32; i++) {
        Stone *st = m_children[i];
        if (st == nullptr || st->alive == false) { continue; }
        const int me = st->color;
        const bool isRed = (me == Stone::COLOR_RED);
        const double sign = isRed ? -1.0 : 1.0;
        auto inEnemyHalf = [isRed](const Pos &p) {
            return isRed ? (p.x <= 4) : (p.x >= 5);
        };
        if (st->type == Stone::TYPE_CHE || st->type == Stone::TYPE_PAO) {
            const bool isPao = (st->type == Stone::TYPE_PAO);
            static const int dirs[4][2] = {{1,0},{-1,0},{0,1},{0,-1}};
            for (int d = 0; d < 4; d++) {
                int x = st->pos.x, y = st->pos.y;
                bool jumped = false;
                while (true) {
                    x += dirs[d][0];
                    y += dirs[d][1];
                    if (x < 0 || x > 9 || y < 0 || y > 8) break;
                    Stone *occ = m_map[Pos(x, y)];
                    if (!isPao) {
                        if (occ == nullptr) {
                            out[11] += sign;
                            if (inEnemyHalf(Pos(x, y))) { out[13] += sign; }
                            continue;
                        }
                        if (occ->color != me) {
                            out[11] += sign;
                            if (inEnemyHalf(Pos(x, y))) { out[13] += sign; }
                        }
                        break;
                    }
                    if (!jumped) {
                        if (occ == nullptr) {
                            out[11] += sign;
                            if (inEnemyHalf(Pos(x, y))) { out[13] += sign; }
                            continue;
                        }
                        jumped = true;
                        continue;
                    }
                    if (occ != nullptr) {
                        if (occ->color != me) {
                            out[11] += sign;
                            if (inEnemyHalf(Pos(x, y))) { out[13] += sign; }
                        }
                        break;
                    }
                }
            }
        } else if (st->type == Stone::TYPE_MA) {
            static const int off[8][2] = {{2,1},{2,-1},{-2,1},{-2,-1},
                                          {1,2},{1,-2},{-1,2},{-1,-2}};
            for (int k = 0; k < 8; k++) {
                const int x = st->pos.x + off[k][0];
                const int y = st->pos.y + off[k][1];
                if (x < 0 || x > 9 || y < 0 || y > 8) continue;
                Pos leg = st->pos;
                if (std::abs(off[k][0]) == 2) leg.x += (off[k][0] > 0) ? 1 : -1;
                else                          leg.y += (off[k][1] > 0) ? 1 : -1;
                if (m_map[leg] != nullptr) continue;   /* 蹩腿 */
                Stone *occ = m_map[Pos(x, y)];
                if (occ == nullptr || occ->color != me) { out[12] += sign; }
            }
        }
    }
}

/* ------------------------------------------------------------------
 *  positionalScore: 局面价值项 (黑方视角, 与 evaluate() 同一口径)
 *
 *  为什么原来只有材质 + PST 不够: 材质差要等到吃子才变化, 而象棋里大量局面的差别
 *  在"将有多危险、攻势有多强、士象是否完整"上。诊断 (test_reward_diag) 已经量出
 *  critic 的价值目标在安静局面几乎全 0, 也就是没有任何位置信息可用 —— 这些项正是
 *  势能 Φ 的原料 (Φ = tanh(走子方视角的 evaluate()/SCALE), 见 stone.h)。
 *
 *  四项, 都刻意取得比材质小一个量级 (材质差最大 ±3.5, 这些合计 ≤1.2):
 *    * 被将军        : ±0.50  —— 被将军是失先手的硬信号 (将的机动性被限)
 *    * 九宫受攻格数  : 每格 0.02 (最多 9 格 -> 0.18)
 *    * 攻击对方将格  : 每个子 0.03 —— 多重攻击比单次攻击危险得多
 *    * 缺士/象       : 每个 0.04 —— 象棋里"士象全"是防守完整度的标准项
 *
 *  成本: 18 次 isAttacked (双方九宫) + 一次 32 子扫描。isAttacked 是按棋子类型做
 *  几何判定 (车同线/炮炮架/马腿/兵方向/飞将), 不去重建走法形状, 本来就是为搜索
 *  热路径写的 —— 实测 depth-4 的一步大约多 3~5% (见 docs 的 Phase 5 实测)。
 * ------------------------------------------------------------------ */
double Chess::positionalScore()
{
    const Pos blackJiangPos = blackJiang.pos;
    const Pos redJiangPos   = redJiang.pos;

    double s = 0.0;

    /* ---- 1) 被将军 (将所在格被对方攻击) ---- */
    const bool blackInCheck = (blackJiang.alive && isAttacked(blackJiangPos, Stone::COLOR_RED));
    const bool redInCheck   = (redJiang.alive && isAttacked(redJiangPos, Stone::COLOR_BLACK));
    if (blackInCheck) s -= 0.50;
    if (redInCheck)   s += 0.50;

    /*
       ---- 2) 将周围受攻: 已去掉 ----
       它要给双方各 4 个将邻格做 isAttacked, 而 isAttacked 每次都要扫一遍敌方棋子
       列表 (车/炮还要数中间有几个子)。实测: 这一项 + 被将军 (10 次 isAttacked) 让
       一次 evaluate() 从 0.10 us 涨到 0.80 us (**8 倍**), 而 AB depth-4 一步要调约
       170 万个叶子 —— 单步从约 0.5 s 涨到 1.34 s, 在等时间对局里等于把搜索深度
       吃回去 (用"评估更准"换"搜得更浅")。所以只保留**被将军**这一项: 它是这份信息
       里最关键、也最便宜 (2 次调用) 的, 而且将"周围"受攻与"被将军"高度重复。
       剩下的预算给了 activityScore (纯数组访问, 便宜) —— 也就是"空间"那一项。
    */

    /*
       ---- 3) 威胁项 (多重攻击 + 悬子) ----
       这一块**只走 evaluatePositional()** (也就是只给 RL 的势能 Φ, 每手只算两次),
       不进 evaluate() —— 实测把它并进 AB 的叶子评估会让一次评估 0.100us -> 0.650us
       (6.5 倍)、depth-4 单步 107ms -> 1269ms。放在 Φ 这一路, 成本无关, 于是可以
       用"贵而准"的判定。
    */
    /* 3a) 攻击对方将格的子数: 多重攻击比单次攻击危险得多 */
    int attackersOnBlackJiang = 0;
    int attackersOnRedJiang = 0;
    for (int i = Stone::ID_RED; i < Stone::ID_RED_END; i++) {
        Stone *st = m_children[i];
        if (st != nullptr && st->alive && blackJiang.alive
                && isAttackedOne(blackJiangPos, st)) {
            attackersOnBlackJiang++;
        }
    }
    for (int i = Stone::ID_BLACK; i < Stone::ID_BLACK_END; i++) {
        Stone *st = m_children[i];
        if (st != nullptr && st->alive && redJiang.alive
                && isAttackedOne(redJiangPos, st)) {
            attackersOnRedJiang++;
        }
    }
    s -= 0.09 * attackersOnBlackJiang;   /* 第二个攻击者权重更高 */
    s += 0.09 * attackersOnRedJiang;

    /*
       3b) 悬子: **被对方攻击且没有己方子保护**的棋子按价值扣分。
       这才是"送子狂魔"的正解 —— 送子在象棋里是**合法**的 (照面/自将才是非法的,
       引擎已经禁掉), 所以只能靠评估函数把它标出来。
    */
    for (int i = 0; i < 32; i++) {
        Stone *st = m_children[i];
        if (st == nullptr || st->alive == false) continue;
        if (st->type == Stone::TYPE_JIANG) continue;   /* 将的处理见 (1)(2) */
        const int enemy = (st->color == Stone::COLOR_BLACK) ? Stone::COLOR_RED
                                                            : Stone::COLOR_BLACK;
        if (!isAttacked(st->pos, enemy)) continue;      /* 没被盯 */
        if (isAttacked(st->pos, st->color)) continue;   /* 有己方子保护 */
        const double hang = 0.25 * st->value;           /* 白送的价值 (按子力折算) */
        if (st->color == Stone::COLOR_BLACK) s -= hang;
        else                                 s += hang;
    }

    /* ---- 4) 士象完整度 ---- */
    int blackGuards = 0, redGuards = 0;
    for (int i = 0; i < 32; i++) {
        Stone *st = m_children[i];
        if (st == nullptr || st->alive == false) continue;
        if (st->type != Stone::TYPE_SHI && st->type != Stone::TYPE_XIANG) continue;
        if (st->color == Stone::COLOR_BLACK) blackGuards++; else redGuards++;
    }
    s -= 0.04 * (4 - blackGuards);
    s += 0.04 * (4 - redGuards);

    /*
       ---- 5) 空间 / 机动性 ----
       这一项的意义是"不吃子的着法也能改变局面价值": 材质要等吃子才动, 而调子/占位/
       争空间的价值在**未来的选择权**里 —— 未来价值藏在空间位置中。势能 Φ 会把这份
       空间价值提前搬进当前的学习目标 (见 stone.h 的 PBRS 推导)。
    */
    s += activityScore();

    return s;
}

/* ------------------------------------------------------------------
 *  activityScore: 空间 / 机动性 (Phase 5, 黑方视角)
 *
 *  为什么要它: **不吃子的着法也必须能改变局面价值**。材质差要等吃子才动, 而象棋里
 *  绝大多数着法是"调子、占位、争空间"——它们的价值不在当下, 而在**未来的选择权**
 *  (能到达的格子越多, 未来的威胁/防守机会越多)。这正是"未来价值藏在空间位置里"。
 *
 *  做法: 逐子几何地数"可达格数"与"伸进对方半场的格数", 不用 isAttacked —— 后者要
 *  扫棋子列表, 而这里是 AB 的叶子热路径 (depth-4 一步约 1600 个叶子)。车/炮走射线、
 *  马查马腿、兵只前进, 都是 O(1)~O(9) 的便宜操作。
 *
 *  两项 (都取得比材质小一个量级 —— 材质差最大 ±3.5):
 *    * 机动性: 每个可达空格 0.004  —— 一车在开阔线路上约 10 格 -> 0.04
 *    * 空间  : 可达格位于**对方半场**时再 +0.006 —— 伸进对方半场才是真正的空间优势
 *
 *  仕/士 与 相/象 不参与: 它们永远出不了己方半场/九宫, 机动性恒为常数, 对"空间"
 *  没有贡献 (它们的作用已经由 positionalScore 的士象完整度项表达)。
 * ------------------------------------------------------------------ */
double Chess::activityScore()
{
    static const double W_MOBILITY = 0.004;   /* 每个可达格 */
    static const double W_SPACE    = 0.006;   /* 可达格在对方半场时的额外权重 */

    double s = 0.0;

    for (int i = 0; i < 32; i++) {
        Stone *st = m_children[i];
        if (st == nullptr || st->alive == false) continue;

        const int me = st->color;
        const bool isRed = (me == Stone::COLOR_RED);
        /* 对方半场: 红方的对方半场是 x<=4, 黑方的对方半场是 x>=5 */
        auto inEnemyHalf = [isRed](const Pos &p) {
            return isRed ? (p.x <= 4) : (p.x >= 5);
        };

        double pieceScore = 0.0;
        /* 累计"这一步可到达的格子"(含被对方子占据的格 —— 那是可吃/可攻击的格) */
        auto addSquare = [&](const Pos &p) {
            pieceScore += W_MOBILITY;
            if (inEnemyHalf(p)) {
                pieceScore += W_SPACE;
            }
        };

        switch (st->type) {
        case Stone::TYPE_CHE:
        case Stone::TYPE_PAO: {
            /*
               只算**车与炮**的空间: 它们是长程子, 可达格数最多、空间优势最明显;
               马/兵/将/仕/相的活动范围小, 其位置价值已经由 PST 表达 (bingPST 里
               过河兵的溢价就是这一项的替代)。少算 4 类子 = 少掉一大半 map 查找 ——
               而这是 AB 的叶子热路径 (每步要走 ~1600 个叶子)。
            */
            const bool isPao = (st->type == Stone::TYPE_PAO);
            static const int dirs[4][2] = {{1,0},{-1,0},{0,1},{0,-1}};
            for (int d = 0; d < 4; d++) {
                int x = st->pos.x, y = st->pos.y;
                bool jumped = false;
                while (true) {
                    x += dirs[d][0];
                    y += dirs[d][1];
                    if (x < 0 || x > 9 || y < 0 || y > 8) break;
                    Stone *occ = m_map[Pos(x, y)];
                    if (!isPao) {
                        /* 车: 沿线路直到被挡住; 空位与可吃的敌子都算可达 */
                        if (occ == nullptr) {
                            addSquare(Pos(x, y));
                            continue;
                        }
                        if (occ->color != me) addSquare(Pos(x, y));
                        break;
                    }
                    /* 炮: 炮架之前可平移, 炮架之后第一个子是可击目标 */
                    if (!jumped) {
                        if (occ == nullptr) {
                            addSquare(Pos(x, y));
                            continue;
                        }
                        jumped = true;
                        continue;
                    }
                    if (occ != nullptr) {
                        if (occ->color != me) addSquare(Pos(x, y));
                        break;
                    }
                }
            }
            break;
        }
        case Stone::TYPE_MA: {
            /* 马的活动范围小, 只给它"有没有被蹩腿"这一个粗信号: 蹩腿 = 机动性损失 */
            static const int off[8][2] = {{2,1},{2,-1},{-2,1},{-2,-1},
                                          {1,2},{1,-2},{-1,2},{-1,-2}};
            for (int k = 0; k < 8; k++) {
                const int x = st->pos.x + off[k][0];
                const int y = st->pos.y + off[k][1];
                if (x < 0 || x > 9 || y < 0 || y > 8) continue;
                Pos leg = st->pos;
                if (std::abs(off[k][0]) == 2) leg.x += (off[k][0] > 0) ? 1 : -1;
                else                          leg.y += (off[k][1] > 0) ? 1 : -1;
                if (m_map[leg] != nullptr) continue;   /* 蹩腿 */
                Stone *occ = m_map[Pos(x, y)];
                if (occ == nullptr || occ->color != me) {
                    pieceScore += 0.002;   /* 只在"能走"这一层给分, 不再分辨远近 */
                }
            }
            break;
        }
        default:
            /* 兵/卒 与 将/帅/仕/士/相/象: 活动范围小或受九宫/半场锁死, 由 PST 表达 */
            break;
        }

        if (isRed) {
            s -= pieceScore;   /* 黑方视角: 红方得空间 -> 对黑不利 */
        } else {
            s += pieceScore;
        }
    }

    return s;
}

/* 单个棋子是否攻击 target (供 positionalScore 的第 3 项用) */bool Chess::isAttackedOne(const Pos &target, const Stone *s)
{
    if (s == nullptr || s->alive == false) return false;
    switch (s->type) {
    case Stone::TYPE_CHE:
        return (s->pos.x == target.x || s->pos.y == target.y)
               && m_map.countStoneOnLine(s->pos, target) == 0;
    case Stone::TYPE_PAO:
        return (s->pos.x == target.x || s->pos.y == target.y)
               && m_map.countStoneOnLine(s->pos, target) == 1;
    case Stone::TYPE_MA: {
        const int dx = std::abs(target.x - s->pos.x);
        const int dy = std::abs(target.y - s->pos.y);
        if (!((dx == 2 && dy == 1) || (dx == 1 && dy == 2))) return false;
        Pos leg = s->pos;
        if (dx == 2) leg.x += (target.x > s->pos.x) ? 1 : -1;
        else         leg.y += (target.y > s->pos.y) ? 1 : -1;
        return m_map[leg] == nullptr;
    }
    case Stone::TYPE_BING:
        if (s->color == Stone::COLOR_RED) {
            if (target.x == s->pos.x - 1 && target.y == s->pos.y) return true;
            return (s->pos.x <= 4 && target.x == s->pos.x
                    && std::abs(target.y - s->pos.y) == 1);
        }
        if (target.x == s->pos.x + 1 && target.y == s->pos.y) return true;
        return (s->pos.x >= 5 && target.x == s->pos.x
                && std::abs(target.y - s->pos.y) == 1);
    case Stone::TYPE_JIANG:
        /* 飞将: 同列且中间无子 */
        return (s->pos.y == target.y && m_map.countStoneOnLine(s->pos, target) == 0);
    default:
        /* 仕/士 与 相/象 永远到不了对方九宫 */
        return false;
    }
}

Chess::Chess():
    stones(m_children),
    redChe1(Stone::ID_RED_CHE1, Stone::COLOR_RED, Pos(9, 0), &m_map, &m_children),
    redMa1(Stone::ID_RED_MA1, Stone::COLOR_RED, Pos(9, 1), &m_map, &m_children),
    redXiang1(Stone::ID_RED_XIANG1, Stone::COLOR_RED, Pos(9, 2), &m_map, &m_children),
    redShi1(Stone::ID_RED_SHI1, Stone::COLOR_RED, Pos(9, 3), &m_map, &m_children),
    redJiang(Stone::ID_RED_JIANG, Stone::COLOR_RED, Pos(9, 4), &m_map, &m_children),
    redShi2(Stone::ID_RED_SHI2, Stone::COLOR_RED, Pos(9, 5), &m_map, &m_children),
    redXiang2(Stone::ID_RED_XIANG2, Stone::COLOR_RED, Pos(9, 6), &m_map, &m_children),
    redMa2(Stone::ID_RED_MA2, Stone::COLOR_RED, Pos(9, 7), &m_map, &m_children),
    redChe2(Stone::ID_RED_CHE2, Stone::COLOR_RED, Pos(9, 8), &m_map, &m_children),
    redPao1(Stone::ID_RED_PAO1, Stone::COLOR_RED, Pos(7, 1), &m_map, &m_children),
    redPao2(Stone::ID_RED_PAO2, Stone::COLOR_RED, Pos(7, 7), &m_map, &m_children),
    redBing1(Stone::ID_RED_BING1, Stone::COLOR_RED, Pos(6, 0), &m_map, &m_children),
    redBing2(Stone::ID_RED_BING2, Stone::COLOR_RED, Pos(6, 2), &m_map, &m_children),
    redBing3(Stone::ID_RED_BING3, Stone::COLOR_RED, Pos(6, 4), &m_map, &m_children),
    redBing4(Stone::ID_RED_BING4, Stone::COLOR_RED, Pos(6, 6), &m_map, &m_children),
    redBing5(Stone::ID_RED_BING5, Stone::COLOR_RED, Pos(6, 8), &m_map, &m_children),
    blackChe1(Stone::ID_BLACK_CHE1, Stone::COLOR_BLACK, Pos(0, 0), &m_map, &m_children),
    blackMa1(Stone::ID_BLACK_MA1, Stone::COLOR_BLACK, Pos(0, 1), &m_map, &m_children),
    blackXiang1(Stone::ID_BLACK_XIANG1, Stone::COLOR_BLACK, Pos(0, 2), &m_map, &m_children),
    blackShi1(Stone::ID_BLACK_SHI1, Stone::COLOR_BLACK, Pos(0, 3), &m_map, &m_children),
    blackJiang(Stone::ID_BLACK_JIANG, Stone::COLOR_BLACK, Pos(0, 4), &m_map, &m_children),
    blackShi2(Stone::ID_BLACK_SHI2, Stone::COLOR_BLACK, Pos(0, 5), &m_map, &m_children),
    blackXiang2(Stone::ID_BLACK_XIANG2, Stone::COLOR_BLACK, Pos(0, 6), &m_map, &m_children),
    blackMa2(Stone::ID_BLACK_MA2, Stone::COLOR_BLACK, Pos(0, 7), &m_map, &m_children),
    blackChe2(Stone::ID_BLACK_CHE2, Stone::COLOR_BLACK, Pos(0, 8), &m_map, &m_children),
    blackPao1(Stone::ID_BLACK_PAO1, Stone::COLOR_BLACK, Pos(2, 1), &m_map, &m_children),
    blackPao2(Stone::ID_BLACK_PAO2, Stone::COLOR_BLACK, Pos(2, 7), &m_map, &m_children),
    blackBing1(Stone::ID_BLACK_BING1, Stone::COLOR_BLACK, Pos(3, 0), &m_map, &m_children),
    blackBing2(Stone::ID_BLACK_BING2, Stone::COLOR_BLACK, Pos(3, 2), &m_map, &m_children),
    blackBing3(Stone::ID_BLACK_BING3, Stone::COLOR_BLACK, Pos(3, 4), &m_map, &m_children),
    blackBing4(Stone::ID_BLACK_BING4, Stone::COLOR_BLACK, Pos(3, 6), &m_map, &m_children),
    blackBing5(Stone::ID_BLACK_BING5, Stone::COLOR_BLACK, Pos(3, 8), &m_map, &m_children)
{
    /*
       必须显式 reset(): StoneMap 的默认构造现在会把整张表清空, 而 32 个棋子
       构造函数只写了各自所在的 32 个格子 —— 不 reset 的话剩余 58 格虽是 nullptr
       (安全), 但棋盘状态没有保证。reset() 同时初始化 sideToMove / halfMoveClock /
       history。
    */
    reset();
}

/* 拷贝构造函数: 深度复制所有棋子的状态 */
Chess::Chess(const Chess &other):
    m_children(),  /* start empty, stones will be filled by stone constructors below */
    stones(m_children),
    redChe1(other.redChe1.id, other.redChe1.color, other.redChe1.pos, &m_map, &m_children),
    redMa1(other.redMa1.id, other.redMa1.color, other.redMa1.pos, &m_map, &m_children),
    redXiang1(other.redXiang1.id, other.redXiang1.color, other.redXiang1.pos, &m_map, &m_children),
    redShi1(other.redShi1.id, other.redShi1.color, other.redShi1.pos, &m_map, &m_children),
    redJiang(other.redJiang.id, other.redJiang.color, other.redJiang.pos, &m_map, &m_children),
    redShi2(other.redShi2.id, other.redShi2.color, other.redShi2.pos, &m_map, &m_children),
    redXiang2(other.redXiang2.id, other.redXiang2.color, other.redXiang2.pos, &m_map, &m_children),
    redMa2(other.redMa2.id, other.redMa2.color, other.redMa2.pos, &m_map, &m_children),
    redChe2(other.redChe2.id, other.redChe2.color, other.redChe2.pos, &m_map, &m_children),
    redPao1(other.redPao1.id, other.redPao1.color, other.redPao1.pos, &m_map, &m_children),
    redPao2(other.redPao2.id, other.redPao2.color, other.redPao2.pos, &m_map, &m_children),
    redBing1(other.redBing1.id, other.redBing1.color, other.redBing1.pos, &m_map, &m_children),
    redBing2(other.redBing2.id, other.redBing2.color, other.redBing2.pos, &m_map, &m_children),
    redBing3(other.redBing3.id, other.redBing3.color, other.redBing3.pos, &m_map, &m_children),
    redBing4(other.redBing4.id, other.redBing4.color, other.redBing4.pos, &m_map, &m_children),
    redBing5(other.redBing5.id, other.redBing5.color, other.redBing5.pos, &m_map, &m_children),
    blackChe1(other.blackChe1.id, other.blackChe1.color, other.blackChe1.pos, &m_map, &m_children),
    blackMa1(other.blackMa1.id, other.blackMa1.color, other.blackMa1.pos, &m_map, &m_children),
    blackXiang1(other.blackXiang1.id, other.blackXiang1.color, other.blackXiang1.pos, &m_map, &m_children),
    blackShi1(other.blackShi1.id, other.blackShi1.color, other.blackShi1.pos, &m_map, &m_children),
    blackJiang(other.blackJiang.id, other.blackJiang.color, other.blackJiang.pos, &m_map, &m_children),
    blackShi2(other.blackShi2.id, other.blackShi2.color, other.blackShi2.pos, &m_map, &m_children),
    blackXiang2(other.blackXiang2.id, other.blackXiang2.color, other.blackXiang2.pos, &m_map, &m_children),
    blackMa2(other.blackMa2.id, other.blackMa2.color, other.blackMa2.pos, &m_map, &m_children),
    blackChe2(other.blackChe2.id, other.blackChe2.color, other.blackChe2.pos, &m_map, &m_children),
    blackPao1(other.blackPao1.id, other.blackPao1.color, other.blackPao1.pos, &m_map, &m_children),
    blackPao2(other.blackPao2.id, other.blackPao2.color, other.blackPao2.pos, &m_map, &m_children),
    blackBing1(other.blackBing1.id, other.blackBing1.color, other.blackBing1.pos, &m_map, &m_children),
    blackBing2(other.blackBing2.id, other.blackBing2.color, other.blackBing2.pos, &m_map, &m_children),
    blackBing3(other.blackBing3.id, other.blackBing3.color, other.blackBing3.pos, &m_map, &m_children),
    blackBing4(other.blackBing4.id, other.blackBing4.color, other.blackBing4.pos, &m_map, &m_children),
    blackBing5(other.blackBing5.id, other.blackBing5.color, other.blackBing5.pos, &m_map, &m_children),
    history(other.history)
{
    sideToMove = other.sideToMove;
    halfMoveClock = other.halfMoveClock;
    /* Sync alive flags from source */
    for (int i = 0; i < 32; i++) {
        Stone *src = other.m_children[i];
        Stone *dst = m_children[i];
        if (src && dst) {
            dst->alive = src->alive;
        }
    }
    /* Rebuild m_map from only alive stones — dead stones may have left
     * stale entries during construction that overlap with alive stones. */
    m_map.clear();
    for (int i = 0; i < 32; i++) {
        Stone *s = m_children[i];
        if (s && s->alive) {
            m_map[s->pos] = s;
        }
    }
    /* 增量哈希跟着复制 (直接全量重算, 与"快照/恢复"路径同一口径) */
    m_hash = computeHashFull();
}

Chess& Chess::operator=(const Chess &other)
{
    if (this == &other) return *this;
    /* Copy state: positions, alive flags */
    for (int i = 0; i < 32; i++) {
        Stone *src = other.m_children[i];
        Stone *dst = m_children[i];
        if (src && dst) {
            dst->pos = src->pos;
            dst->alive = src->alive;
        }
    }
    /* Rebuild m_map */
    m_map.clear();
    for (int i = 0; i < 32; i++) {
        Stone *s = m_children[i];
        if (s && s->alive) {
            m_map[s->pos] = s;
        }
    }
    history = other.history;
    sideToMove = other.sideToMove;
    halfMoveClock = other.halfMoveClock;
    m_hash = computeHashFull();
    return *this;
}

Chess::~Chess()
{
}

Stone *Chess::get(int id)
{
    return m_children[id];
}

void Chess::reset()
{
    m_map.clear();
    history.clear();
    sideToMove = Stone::COLOR_RED;
    halfMoveClock = 0;
    /* 红方 */
    std::vector<Pos> redGroupPos = {{9, 0}, {9, 1}, {9, 2}, {9, 3},
                                    {9, 4}, {9, 5}, {9, 6}, {9, 7},
                                    {9, 8}, {7, 1}, {7, 7}, {6, 0},
                                    {6, 2}, {6, 4}, {6, 6}, {6, 8}};

    for (std::size_t i = 0; i < redGroupPos.size(); i++) {
        const Pos &pos = redGroupPos[i];
        Stone *stone = m_children[i + Stone::ID_RED];
        stone->pos = pos;
        stone->alive = 1;
        m_map[pos] = stone;
    }
    /* 黑方 */
    std::vector<Pos> blackGroupPos = {{0, 0}, {0, 1}, {0, 2}, {0, 3},
                                      {0, 4}, {0, 5}, {0, 6}, {0, 7},
                                      {0, 8}, {2, 1}, {2, 7}, {3, 0},
                                      {3, 2}, {3, 4}, {3, 6}, {3, 8}};
    for (std::size_t i = 0; i < blackGroupPos.size(); i++) {
        Pos &pos = blackGroupPos[i];
        Stone *stone = m_children[i + Stone::ID_BLACK];
        stone->pos = pos;
        stone->alive = 1;
        m_map[pos] = stone;
    }
    /* 增量哈希: 起始局面从零重算一次 (之后全靠 moveForward/moveBack 维护) */
    m_hash = computeHashFull();
    return;
}

/* ============================================================
 *  落子 / 回退
 * ============================================================ */

/*
 * applyMove: 只改棋盘 (m_map + 棋子位置 + 被吃子 alive), 不做任何记账。
 *   返回 false 表示这一步在棋盘上根本无法执行 (棋子已死 / 目标格有己方子),
 *   此时棋盘保持原样。moveForward 与 isLegalMove 共用它, 避免两份"落子"逻辑
 *   走偏。
 */
bool Chess::applyMove(const Step *s)
{
    /*
       先做边界校验, 再看棋子。原来直接 `m_children[s->id]` / `moveTo(s->nextPos)`:
       id 和坐标都是**外部传进来**的 (搜索返回的 Step、回放记录、数据库行), 越界时
       std::array 和 StoneMap::data[10][9] 都是不检查的 —— 一次越界写就落在 Chess
       对象的相邻成员上, 表现出来是"AI 明明有棋可走却说无合法走法"甚至段错误。
       这里把"这一步根本没法在棋盘上执行"变成返回 false (调用方本来就要处理 false)。
    */
    if (s == nullptr || !s->valid) {
        return false;
    }
    if (s->id < 0 || s->id >= (int)m_children.size()) {
        return false;
    }
    if (!m_map.isInner(s->pos) || !m_map.isInner(s->nextPos)) {
        return false;
    }
    Stone *stone = m_children[s->id];
    if (stone == nullptr || stone->alive == false) {
        return false;
    }
    if (!(stone->pos == s->pos)) {
        /* Step 里的起点和棋子当前位置不一致 -> 这是一个过期的走法 */
        return false;
    }
    /*
       moveTo() 自带 tryMoveTo() 形状校验, 并会在目标格是己方子时返回 false。
       freeMove (调试开关, 见 stone.h 的 moveTo 说明): 跳过形状校验, 允许任意子走任意格 ——
       用户口径 "被将军时我希望能移动所有棋子"。默认 false, 只有 GUI 的
       "自由走子(调试)" 勾选框会打开它。
    */
    return stone->moveTo(s->nextPos, freeMove);
}

void Chess::undoMove(const Step *s)
{
    if (s == nullptr || s->id < 0 || s->id >= (int)m_children.size()) {
        return;
    }
    if (!m_map.isInner(s->pos) || !m_map.isInner(s->nextPos)) {
        return;
    }
    Stone *stone = m_children[s->id];
    if (stone == nullptr) {
        return;
    }
    m_map[s->pos] = stone;
    stone->pos = s->pos;
    if (s->nextId != Stone::ID_NONE) {
        Stone *dst = m_children[s->nextId];
        if (dst == nullptr) {
            return;
        }
        m_map[s->nextPos] = dst;
        dst->pos = s->nextPos;
        dst->alive = true;
    } else {
        m_map[s->nextPos] = nullptr;
    }
}

void Chess::moveForward(const Step *s, double &totalReward)
{
    if (s == nullptr) {
        return;
    }
    Stone *stone = m_children[s->id];
    if (stone == nullptr) {
        return;
    }
    const int mover = stone->color;
    /* 落子失败时不做任何记账: 以前的实现无视返回值, 结果 moveBack 会把
     * 一个从未被吃掉的棋子"复活"到终点格, 把棋盘写坏。 */
    if (applyMove(s) == false) {
        return;
    }
    bool captured = (s->nextId != Stone::ID_NONE);
    if (captured) {
        Stone *dst = m_children[s->nextId];
        if (dst->color == Stone::COLOR_RED) {
            totalReward += dst->value;
        } else {
            totalReward -= dst->value;
        }
    }
    /*
       ---- 增量 Zobrist (见 chess.h 里 hashCached 的注释) ----
       起点键 ^ 终点键 ^ (被吃子键) ^ 换手键。与 moveBack 严格对称, 也与
       computeHashFull() 的口径一致 (棋子 id * 90 + 格, 轮到黑方多一个键)。
    */
    {
        const unsigned long long *z = zobrist().data();
        m_hash ^= z[(std::size_t)s->id * 90
                    + (std::size_t)(s->pos.x * 9 + s->pos.y)];
        if (captured) {
            m_hash ^= z[(std::size_t)s->nextId * 90
                        + (std::size_t)(s->nextPos.x * 9 + s->nextPos.y)];
        }
        m_hash ^= z[(std::size_t)s->id * 90
                    + (std::size_t)(s->nextPos.x * 9 + s->nextPos.y)];
        m_hash ^= z[32 * 90];
    }
    sideToMove = (mover == Stone::COLOR_RED) ? Stone::COLOR_BLACK : Stone::COLOR_RED;
    /*
       [2026-12-24 M4] 长将/长捉需要的两条逐手信息 —— **只在开关打开时才算**
       (默认关 ⇒ 搜索热路径一次都不多跑, 逐位不变)。
         * 将军: 此刻 `sideToMove` 已经是"该应手的一方", 所以 `isInCheck(sideToMove)`
           就是"走这一手的人把对方将住了";
         * 追: 只问**动的这颗子** (`stone`) 能不能吃到某个敌方棋子, 逐个用
           `isAttackedOne` 做几何判定 (不生成走法), 取价值最高的那个 id。
           ⚠ 只算动的子 (见 chess.h 的两条简化)。
    */
    m_pushChasedId = -1;
    if (g_longCheckLoses) {
        if (!isInCheck(sideToMove)) {
            int bestId = -1;
            double bestVal = -1.0;
            for (int i = 0; i < 32; i++) {
                Stone *e = m_children[i];
                if (e == nullptr || e->alive == false) { continue; }
                if (e->color == stone->color) { continue; }
                if (e->type == Stone::TYPE_BING) { continue; }   /* 追兵不算 "捉" */
                if (!isAttackedOne(e->pos, stone)) { continue; }
                if (e->value > bestVal) { bestVal = e->value; bestId = e->id; }
            }
            m_pushChasedId = (short)bestId;
        }
    }
    /*
       先在"更新计数之前"记录, HistoryRecord.halfMoveClock 保存的就是走这一步
       **之前**的值, moveBack 才能精确恢复 (否则回退后计数会停在走完后的值上)。
    */
    pushHistory();
    /* 60 回合自然限着: 吃子或走兵/卒才重置计数 */
    if (captured || stone->type == Stone::TYPE_BING) {
        halfMoveClock = 0;
    } else {
        halfMoveClock++;
    }
    return;
}

void Chess::moveBack(const Step *s, double &totalReward)
{
    if (s == nullptr) {
        return;
    }
    Stone *stone = m_children[s->id];
    if (stone == nullptr) {
        return;
    }
    /* 该步没有被真正执行过 (applyMove 失败) -> 什么都不用回退 */
    if (!(stone->pos == s->nextPos)) {
        return;
    }
    undoMove(s);
    /* 增量 Zobrist: 与 moveForward 严格对称 (xor 同一个集合, 顺序无关) */
    {
        const unsigned long long *z = zobrist().data();
        m_hash ^= z[(std::size_t)s->id * 90
                    + (std::size_t)(s->nextPos.x * 9 + s->nextPos.y)];
        if (s->nextId != Stone::ID_NONE) {
            m_hash ^= z[(std::size_t)s->nextId * 90
                        + (std::size_t)(s->nextPos.x * 9 + s->nextPos.y)];
        }
        m_hash ^= z[(std::size_t)s->id * 90
                    + (std::size_t)(s->pos.x * 9 + s->pos.y)];
        m_hash ^= z[32 * 90];
    }
    if (s->nextId != Stone::ID_NONE) {
        Stone *dst = m_children[s->nextId];
        if (dst->color == Stone::COLOR_RED) {
            totalReward -= dst->value;
        } else {
            totalReward += dst->value;
        }
    }
    sideToMove = stone->color;
    if (!history.empty()) {
        /* 恢复到走这一步之前的计数 */
        halfMoveClock = history.back().halfMoveClock;
        history.pop_back();
    }
    return;
}

/* ============================================================
 *  走法生成
 * ============================================================ */

void Chess::samplePseudo(int color, std::vector<Step *> &steps)
{
    int i0 = Stone::ID_RED;
    int in = Stone::ID_RED_END;
    if (color == Stone::COLOR_BLACK) {
        i0 = Stone::ID_BLACK;
        in = Stone::ID_BLACK_END;
    }
    for (int i = i0; i < in; i++) {
        if (m_children[i] != nullptr && m_children[i]->alive) {
            m_children[i]->getPossibleSteps(steps);
        }
    }
    return;
}

/*
 * sample: 伪合法走法 + 合法性过滤。
 *
 * 过滤掉的是"走后自家将/帅被攻击"的走法 —— 包括被将军时不应将、以及走成
 * 两将照面。这是中国象棋的核心规则, 以前完全缺失 (isInCheck() 写好了却从没
 * 被调用过), 于是 AI 和玩家都能自杀 / 不应将 / 主动走出照面。
 */
void Chess::sample(int color, std::vector<Step *> &steps)
{
    std::vector<Step *> pseudo;
    samplePseudo(color, pseudo);
    /* "当前是否被将" 与具体走法无关, 整批只算一次 */
    const bool inCheck = isInCheck(color);
    /* 被拒绝的走法攒起来一次性还回对象池 (逐个 put 会为每个走法分配一次临时
     * vector, 而这是搜索热路径) */
    std::vector<Step *> rejected;
    rejected.reserve(pseudo.size());
    for (std::size_t i = 0; i < pseudo.size(); i++) {
        Step *s = pseudo[i];
        if (isLegalMoveInternal(color, s, inCheck)) {
            steps.push_back(s);
        } else {
            rejected.push_back(s);
        }
    }
    if (!rejected.empty()) {
        Steps::instance().put(rejected);
    }
    return;
}

/* ============================================================
 *  攻击 / 将军 / 合法性
 * ============================================================ */

/*
 * isAttacked: target 是否被 byColor 方的棋子攻击。
 *
 * 按棋子类型做几何判定, 而不是对 16 个敌方棋子逐个调 tryMoveTo() ——
 * 后者每次都要重建走法形状, 而本函数处在一个会被搜索热点反复调用的位置。
 * 仕/士 与 相/象 永远到不了对方九宫, 直接跳过。
 */
bool Chess::isAttacked(const Pos &target, int byColor)
{
    int i0 = (byColor == Stone::COLOR_RED) ? Stone::ID_RED : Stone::ID_BLACK;
    int in = (byColor == Stone::COLOR_RED) ? Stone::ID_RED_END : Stone::ID_BLACK_END;

    for (int i = i0; i < in; i++) {
        Stone *s = m_children[i];
        if (s == nullptr || s->alive == false) {
            continue;
        }
        switch (s->type) {
        case Stone::TYPE_CHE:
            /* 车: 同线且中间无子 */
            if ((s->pos.x == target.x || s->pos.y == target.y)
                    && m_map.countStoneOnLine(s->pos, target) == 0) {
                return true;
            }
            break;
        case Stone::TYPE_PAO:
            /* 炮: 同线且中间恰有一个炮架 */
            if ((s->pos.x == target.x || s->pos.y == target.y)
                    && m_map.countStoneOnLine(s->pos, target) == 1) {
                return true;
            }
            break;
        case Stone::TYPE_MA: {
            /* 马: 日字且马腿无子 */
            int dx = std::abs(target.x - s->pos.x);
            int dy = std::abs(target.y - s->pos.y);
            if ((dx == 2 && dy == 1) || (dx == 1 && dy == 2)) {
                Pos leg = s->pos;
                if (dx == 2) {
                    leg.x += (target.x > s->pos.x) ? 1 : -1;
                } else {
                    leg.y += (target.y > s->pos.y) ? 1 : -1;
                }
                if (m_map[leg] == nullptr) {
                    return true;
                }
            }
            break;
        }
        case Stone::TYPE_BING:
            /* 兵/卒: 只能攻击它自己走得到的那一格 */
            if (byColor == Stone::COLOR_RED) {
                if (target.x == s->pos.x - 1 && target.y == s->pos.y) {
                    return true;
                }
                if (s->pos.x <= 4 && target.x == s->pos.x
                        && std::abs(target.y - s->pos.y) == 1) {
                    return true;
                }
            } else {
                if (target.x == s->pos.x + 1 && target.y == s->pos.y) {
                    return true;
                }
                if (s->pos.x >= 5 && target.x == s->pos.x
                        && std::abs(target.y - s->pos.y) == 1) {
                    return true;
                }
            }
            break;
        case Stone::TYPE_JIANG: {
            /* 飞将: 只有当目标格上是对方将/帅时才是"攻击" */
            Stone *opp = m_map[target];
            if (opp != nullptr && opp->type == Stone::TYPE_JIANG
                    && opp->color != s->color
                    && opp->pos.y == s->pos.y
                    && m_map.countStoneOnLine(s->pos, target) == 0) {
                return true;
            }
            /* 将/帅: 对方九宫内相邻一格 */
            if (std::abs(target.x - s->pos.x) + std::abs(target.y - s->pos.y) == 1
                    && target.y >= 3 && target.y <= 5) {
                if (byColor == Stone::COLOR_RED) {
                    if (target.x >= 7 && target.x <= 9) {
                        return true;
                    }
                } else {
                    if (target.x >= 0 && target.x <= 2) {
                        return true;
                    }
                }
            }
            break;
        }
        default:
            /* 仕/士, 相/象: 活动范围限制在己方, 无法攻击对方将/帅 */
            break;
        }
    }
    return false;
}

int Chess::isGameOver()
{
    if (redJiang.alive == false) {
        return Stone::COLOR_BLACK;
    }
    if (blackJiang.alive == false) {
        return Stone::COLOR_RED;
    }
    return Stone::COLOR_NONE;
}

bool Chess::isInCheck(int color)
{
    Stone *jiang = (color == Stone::COLOR_RED) ? &redJiang : &blackJiang;
    if (jiang->alive == false) {
        return false;
    }
    int enemyColor = (color == Stone::COLOR_RED) ? Stone::COLOR_BLACK : Stone::COLOR_RED;
    return isAttacked(jiang->pos, enemyColor);
}

bool Chess::isLegalMove(int color, const Step *s)
{
    return isLegalMoveInternal(color, s, isInCheck(color));
}

/*
 * isLegalMoveInternal - isLegalMove() 的内部版本。
 *
 * inCheck 由调用方预先算好: 同一次 sample() 里几十个候选走法共享同一个"当前是否
 * 被将"的结论 (它只取决于走之前的局面), 于是热路径上每个走法的成本从"落子 +
 * isAttacked + 回退"降到几次坐标比较。
 *
 * 快速路径的判据: 当"移动的不是将/帅"且"当前没有被将"时, 这一步只可能通过下面
 * 两条途径改变己方将/帅的安全, 其余情况必然合法 ——
 *   (a) 改变某条经过己方将/帅的横线/竖线上的阻挡 (敌方车、炮、以及飞将规则);
 *   (b) 打开或封住某个正对己方将/帅的敌方马的蹩马腿。
 * 敌方兵与敌方将的攻击只取决于几何位置和将/帅自身所在格, 与其它子的阻挡无关,
 * 因此在"没动将/帅"的前提下不会因为这一步而改变。
 */
bool Chess::isLegalMoveInternal(int color, const Step *s, bool inCheck)
{
    if (s == nullptr || s->valid == false) {
        return false;
    }
    Stone *mover = m_children[s->id];
    if (mover == nullptr || mover->alive == false || mover->color != color) {
        return false;
    }
    /* 形状校验 (不改变棋盘) */
    if (mover->tryMoveTo(s->nextPos) == false) {
        return false;
    }
    Stone *dst = m_map[s->nextPos];
    if (dst != nullptr && dst->color == mover->color) {
        return false;
    }

    Stone *jiang = (color == Stone::COLOR_RED) ? &redJiang : &blackJiang;
    if (jiang->alive && mover->type != Stone::TYPE_JIANG && !inCheck) {
        const Pos g = jiang->pos;
        bool affects = (s->pos.x == g.x || s->pos.y == g.y
                        || s->nextPos.x == g.x || s->nextPos.y == g.y);
        if (!affects) {
            const int enemy = (color == Stone::COLOR_RED) ? Stone::COLOR_BLACK
                                                          : Stone::COLOR_RED;
            const int i0 = (enemy == Stone::COLOR_RED) ? Stone::ID_RED : Stone::ID_BLACK;
            const int in = (enemy == Stone::COLOR_RED) ? Stone::ID_RED_END
                                                       : Stone::ID_BLACK_END;
            for (int i = i0; i < in; i++) {
                Stone *e = m_children[i];
                if (e == nullptr || e->alive == false || e->type != Stone::TYPE_MA) {
                    continue;
                }
                const int dx = std::abs(g.x - e->pos.x);
                const int dy = std::abs(g.y - e->pos.y);
                if (!((dx == 2 && dy == 1) || (dx == 1 && dy == 2))) {
                    continue;
                }
                Pos leg = e->pos;
                if (dx == 2) {
                    leg.x += (g.x > e->pos.x) ? 1 : -1;
                } else {
                    leg.y += (g.y > e->pos.y) ? 1 : -1;
                }
                if (leg == s->pos || leg == s->nextPos) {
                    affects = true;
                    break;
                }
            }
        }
        if (!affects) {
            return true;
        }
    }

    if (applyMove(s) == false) {
        return false;
    }
    bool bad = isInCheck(color);
    undoMove(s);
    return !bad;
}

bool Chess::hasLegalMoves(int color)
{
    std::vector<Step *> steps;
    sample(color, steps);
    bool any = !steps.empty();
    Steps::instance().put(steps);
    return any;
}

bool Chess::isRepetition()
{
    /* O(1) 的增量键 (见 chess.h 里 hashCached 的注释); 窗口扫描保持不变 */
    unsigned long long h = hashCached();
    /*
       [2026-11 O16] 零成本前置判据: **`halfMoveClock < 4` 时不可能重复**。

       一个局面要"再次出现", 至少要走满 2 个整回合 (4 个半回合) 才可能回到同一个
       着法/走子方组合; 而窗口正是从"上一次吃子/走兵"那一刻开始计数的
       (半回合钟归零)。所以钟 < 4 的节点上, 窗口里根本装不下两次重复 ⇒ 直接返回
       false, 连循环都不进。
       为什么值得: 本函数在 EVAB 的 `negamax` 与 `quiescence` 里**每个节点各调一次**
       (depth 5 的 11 万节点 ⇒ 数十万次), 而绝大多数节点落在开局/中局的安静区间
       (窗口 0~3), 也就是绝大多数调用现在变成常数时间。
       语义不变: 返回 false 的那些局面本来也走不到下面的 `count >= 3`。
    */
    if (halfMoveClock < 4) {
        return false;
    }
    int count = 0;
    /*
       只需要看最近 halfMoveClock 步: 局面只有在"这段没有吃子、没有走兵"的可逆
       区间内才可能重复。全量扫描在长对局里会把 O(history) 带进每个搜索节点。
    */
    int window = halfMoveClock;
    if (window > (int)history.size()) {
        window = (int)history.size();
    }
    int begin = (int)history.size() - window;
    for (int i = (int)history.size() - 1; i >= begin; i--) {
        if (history[i].hash == h) {
            count++;
        }
    }
    /* 同一局面出现3次判和 */
    return count >= 3;
}

bool Chess::isDraw(DrawReason *reason)
{
    /*
       对外的终局判定入口: 先把增量哈希拉回一致 (26 ns), 再判和。
       理由: isRepetition() 读的是 m_hash 这个缓存, 而"直接改棋盘"的调用方
       (各 agent 的快照/恢复、测试里的摆局面) 不会更新它 —— 它们恢复到的局面
       通常正是 m_hash 描述的那个, 但这里宁可多算一次全量哈希, 也不让"判和"
       依赖这个约定。搜索热路径不走这里 (它逐节点调 isRepetition)。
    */
    refreshHash();
    if (reason != nullptr) {
        *reason = DRAW_NONE;
    }
    if (isGameOver() != Stone::COLOR_NONE) {
        return false;
    }
    /* 三次重复局面 */
    if (isRepetition()) {
        /*
           [2026-12-24 M4] 长将/长捉: 开关打开且查明是某一方在长将/长捉 ⇒ **不是和棋**
           (那一方判负, 由 getResult 给出胜负)。默认关 ⇒ 这一段永远不进。
        */
        if (g_longCheckLoses && repetitionOffender(nullptr) != Stone::COLOR_NONE) {
            return false;
        }
        if (reason != nullptr) {
            *reason = DRAW_REPEAT;
        }
        return true;
    }
    /* 60 回合 (120 半回合) 内双方都没有吃子 */
    if (halfMoveClock >= 120) {
        if (reason != nullptr) {
            *reason = DRAW_NO_CAPTURE60;
        }
        return true;
    }
    return false;
}

int Chess::getResult(int colorToMove, DrawReason *reason)
{
    if (reason != nullptr) {
        *reason = DRAW_NONE;   /* 分胜负 / 未终局时保持 NONE; 判和时由 isDraw 覆写 */
    }
    int win = isGameOver();
    if (win != Stone::COLOR_NONE) {
        return (win == Stone::COLOR_RED) ? RESULT_RED_WIN : RESULT_BLACK_WIN;
    }
    /*
       [2026-12-24 M4] 长将/长捉判负 (默认关 ⇒ 这一段的 if 永远不进)。
       位置必须在 `isDraw` **之前**: 否则 `isDraw` 已经把三次重复判成和棋, 这里读不到。
       口径: 长将/长捉的那一方**输** —— 与象棋规则一致 ("长将作负 / 长捉作负")。
    */
    if (g_longCheckLoses && isRepetition()) {
        const int offender = repetitionOffender(nullptr);
        if (offender != Stone::COLOR_NONE) {
            if (reason != nullptr) { *reason = DRAW_NONE; }
            return (offender == Stone::COLOR_RED) ? RESULT_BLACK_WIN : RESULT_RED_WIN;
        }
    }
    if (isDraw(reason)) {
        return RESULT_DRAW;
    }
    /*
       将杀 / 困毙: 轮到走的一方没有任何合法走法。中国象棋里困毙同样判负,
       所以不需要区分两者。注意 isGameOver() 保持"便宜"的语义 (只看将帅是否
       存活), 这个较贵的判定只给 GUI / 训练循环的终局判断用。
    */
    if (!hasLegalMoves(colorToMove)) {
        return (colorToMove == Stone::COLOR_RED) ? RESULT_BLACK_WIN : RESULT_RED_WIN;
    }
    return RESULT_ONGOING;
}

/*
 * Zobrist 表: 32 个棋子 x 90 个格子 + 1 个"轮到黑方"键。
 *
 * 原来的 computeHash() 是把 (棋子id | x<<8 | y<<12) 直接异或起来, 结构化的键
 * 之间相关性很强 —— 用作重复局面判定勉强够, 但拿去当**置换表**的索引就会频繁
 * 碰撞: 碰撞后 TT 会返回别的局面的分数, 搜索直接出错。
 * 这里换成标准的 Zobrist 随机键 (splitmix64 + 固定种子, 保证每次运行一致)。
 */
const std::array<unsigned long long, 32*90 + 1> &Chess::zobrist()
{
    static const std::array<unsigned long long, 32*90 + 1> table = []() {
        std::array<unsigned long long, 32*90 + 1> t{};
        unsigned long long x = 0x9E3779B97F4A7C15ULL;
        for (std::size_t i = 0; i < t.size(); i++) {
            x += 0x9E3779B97F4A7C15ULL;
            unsigned long long z = x;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            t[i] = z ^ (z >> 31);
        }
        return t;
    }();
    return table;
}

unsigned long long Chess::computeHashFull() const
{
    const std::array<unsigned long long, 32*90 + 1> &z = zobrist();
    unsigned long long h = 0;
    for (int i = 0; i < 32; i++) {
        Stone *s = m_children[(std::size_t)i];
        if (s == nullptr || s->alive == false) {
            continue;
        }
        h ^= z[(std::size_t)i*90 + (std::size_t)(s->pos.x*9 + s->pos.y)];
    }
    if (sideToMove == Stone::COLOR_BLACK) {
        h ^= z[32*90];
    }
    return h;
}

unsigned long long Chess::computeHash()
{
    /* 语义不变: 全量重算. O(1) 的版本是 hashCached() (见 chess.h 的注释). */
    return computeHashFull();
}

void Chess::pushHistory()
{
    HistoryRecord r;
    /* 增量维护的键 (moveForward 在落子后已经更新过它) —— 不再全量重算 */
    r.hash = m_hash;
    /* 记录当前 (即这一步**之前**) 的计数, 供 moveBack 精确恢复 */
    r.halfMoveClock = halfMoveClock;
    /*
       [2026-12-24 M4] 长将/长捉的两条逐手信息。`moverGaveCheck` 的口径:
       本函数在 moveForward 里是**翻完 sideToMove 之后**调的, 所以此刻的 sideToMove
       就是"该应手的一方" ⇒ `isInCheck(sideToMove)` 等价于"走这一手的人将了对方"。
       ⚠ 直接调 pushHistory() 的调用方 (test_sacaz 里"只加手数不动子"那种) 拿到的
         是两个默认值 (不将军 / 没追子) —— 它们不参与重复判定的归因, 没有问题。
    */
    r.moverGaveCheck = (g_longCheckLoses && isInCheck(sideToMove)) ? 1 : 0;
    r.chasedId = g_longCheckLoses ? m_pushChasedId : (short)-1;
    history.push_back(r);
}

/*
 * [2026-12-24 M4] 谁在"长将 / 长捉" (返回 Stone::COLOR_* / COLOR_NONE)
 *
 * 只在 `isRepetition()` 成立时才有意义。判据 (窗口 = 与 isRepetition 同一窗口):
 *   1. 窗口内某一方**每一手都在将军** ⇒ 那一方是长将方;
 *   2. 否则, 窗口内某一方**每一手都在追同一个棋子** ⇒ 那一方是长捉方;
 *   3. 都不是 ⇒ COLOR_NONE (照旧判和)。
 * 每方至少要走过 2 手才算"长" (1 手不可能是重复区间里的"一直")。
 * `outChasedId` 返回被追的那颗棋子的 id (-1 = 不是长捉)。
 */
int Chess::repetitionOffender(short *outChasedId) const
{
    if (outChasedId != nullptr) { *outChasedId = -1; }
    const int n = (int)history.size();
    int window = (halfMoveClock < n) ? halfMoveClock : n;
    if (window < 4) { return Stone::COLOR_NONE; }   /* 四次以内的重复区间: 无从谈"长" */
    const int begin = n - window;
    /*
       每一手是谁走的: history[i] 记的是"走这一手**之前**"的局面, 所以最后一手
       (i = n-1) 的走子方是"现在的对手"; 往前每隔一手换一次方。
    */
    const int nowSide = sideToMove;
    const int lastMover = (nowSide == Stone::COLOR_RED) ? Stone::COLOR_BLACK : Stone::COLOR_RED;
    int movesBy[2] = {0, 0};
    int checksBy[2] = {0, 0};
    int chaseSame[2] = {-1, -1};
    bool chaseOk[2] = {true, true};
    for (int i = n - 1; i >= begin; i--) {
        const int mover = (((n - 1 - i) % 2) == 0) ? lastMover
                                                   : ((lastMover == Stone::COLOR_RED)
                                                          ? Stone::COLOR_BLACK : Stone::COLOR_RED);
        const int idx = (mover == Stone::COLOR_RED) ? 0 : 1;
        movesBy[idx]++;
        if (history[(std::size_t)i].moverGaveCheck != 0) { checksBy[idx]++; }
        const int cid = history[(std::size_t)i].chasedId;
        if (cid < 0) {
            chaseOk[idx] = false;
        } else if (chaseSame[idx] < 0) {
            chaseSame[idx] = cid;
        } else if (chaseSame[idx] != cid) {
            chaseOk[idx] = false;      /* 追的不是同一个子 ⇒ 不是"长捉" */
        }
    }
    for (int idx = 0; idx < 2; idx++) {
        if (movesBy[idx] >= 2 && checksBy[idx] == movesBy[idx]) {
            return (idx == 0) ? Stone::COLOR_RED : Stone::COLOR_BLACK;   /* 长将 */
        }
    }
    for (int idx = 0; idx < 2; idx++) {
        if (movesBy[idx] >= 2 && chaseOk[idx] && chaseSame[idx] >= 0) {
            if (outChasedId != nullptr) { *outChasedId = (short)chaseSame[idx]; }
            return (idx == 0) ? Stone::COLOR_RED : Stone::COLOR_BLACK;   /* 长捉 */
        }
    }
    return Stone::COLOR_NONE;
}
