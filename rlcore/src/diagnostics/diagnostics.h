/*
 * ============================================================================
 *  rlcore/diagnostics/diagnostics.h - 体检记录 + 汇总 + CSV（只读观测层）
 * ============================================================================
 *
 *  与 `metrics.h` 配套：metrics 是标量公式，本文件是"一次诊断是什么形状"以及
 *  "把很多次诊断累加成一张仪表盘"。搬自 `chinesechess/src/rl/diag.h` 的记录与汇总
 *  部分，**去掉全部游戏语义**（旧实现里的"结果码 / 判和原因码"改成调用方定义的整数）
 *  变成调用方定义的整数码）。
 *
 *  三条设计约束（同 metrics.h，且都是实战换来的）:
 *    1. **只累加、不存历史序列** —— 几百万手也不涨内存（`Aggregates` 只有 30 个
 *       long long / double 成员；`openingHashes` 是唯一的容器，用于"开局多样性去重"）。
 *    2. **"无定义"要显式标出** —— `clipFraction = -1` 表示"本管线没有这个概念"，
 *       不是"clip 永远 0"；未分类的终局不进任何桶，而是让"分桶率"自己暴露谁没接上。
 *    3. **仪表盘自带判据** —— 每个红灯阈值都写在同一行输出里（光有数字没有判据，
 *       等于没接仪表盘）。
 *
 *  为什么 DIAG 要单独一层：棋力（Elo/胜率）是**滞后指标**，被"老师上限 / 对手上限 /
 *  协议噪声"三重掩盖；真正能回答"哪一层设计错了"的是中间量（搜索的纠正强度、value
 *  的校准、MoE 的负载、终局的分类）。
 * ============================================================================
 */
#ifndef RLCORE_DIAGNOSTICS_DIAGNOSTICS_H
#define RLCORE_DIAGNOSTICS_DIAGNOSTICS_H

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

#include "diagnostics/metrics.h"

namespace RL {
namespace diagnostics {

/* ---------------------------------------------------------------------------
 *  一次"价值评估"读数
 * ------------------------------------------------------------------------- */
/*
 *  `ok = false` 表示**这一批不该出点**，而原因必须能说清：
 *    * zVar ≈ 0     : 全是和棋（或同一结果）—— EV 按定义无解。**这不是"V 很差"**，
 *                     而是"这一批没有任何胜负可供校准"。
 *    * n < minPairs : 样本太少，EV 的方差大到没有意义。
 */
struct ValueDiag
{
    bool ok = false;
    double ev = 0.0;           /* 解释方差（1 = 完美，0 = 与"永远预测均值"同水平） */
    double calibErr = 0.0;     /* 校准误差（0 = 完美） */
    double zVar = 0.0;         /* Var(z)：== 0 时上面两个都无定义 */
    int n = 0;                 /* 参与统计的 (V, z) 对数 */
    bool enough = false;       /* n >= minPairs */
    bool zHasVariance = false; /* zVar > 1e-9 */
};

inline ValueDiag valueDiagOf(const std::vector<double> &v, const std::vector<double> &z,
                             int minPairs = 64, int nBuckets = 10)
{
    ValueDiag d;
    d.n = (int)((v.size() < z.size()) ? v.size() : z.size());
    d.enough = (d.n >= (minPairs > 0 ? minPairs : 1));
    if (d.n <= 0) {
        return d;
    }
    d.zVar = variance(z);
    d.zHasVariance = (d.zVar > 1e-9);
    if (!d.zHasVariance) {
        return d;   /* ok 保持 false：无定义，不许出点 */
    }
    d.ev = explainedVariance(z, v);
    const std::vector<CalibBucket> bk = calibration(v, z, nBuckets);
    d.calibErr = calibrationError(bk);
    d.ok = d.enough;
    return d;
}

/* ---------------------------------------------------------------------------
 *  2. 逐手搜索诊断（"老师"体检）
 * ------------------------------------------------------------------------- */
struct RootDiag
{
    bool valid = false;
    int children = 0;          /* 已展开的根孩子数 */
    int totalVisits = 0;       /* ΣN */
    double topShare = 0.0;     /* N_max / ΣN：>0.7 说明过早锁定 */
    double visitEntropy = 0.0; /* 访问分布熵（nats） */
    double priorEntropy = 0.0; /* 先验（在已展开集合上重归一）的熵 */
    double priorKl = 0.0;      /* KL(π_visit || π_prior)：搜索纠正网络的程度 */
    int legalCount = 0;        /* 根的完整合法着法数（= 分支数） */
    double expandCoverage = 0.0; /* children / legalCount */

    /* ---- "胆小不吃子" 的核心读数 ---- */
    int captureCount = 0;          /* 已展开的吃子着法数 */
    int captureVisits = 0;         /* 吃子着法拿到的总访问数 */
    double captureVisitShare = 0.0; /* captureVisits / ΣN */
    double qCaptureMax = 0.0;      /* 吃子着法里最大的 Q（根走棋方视角） */
    double qQuietMax = 0.0;        /* 退让着法里最大的 Q */
    int bestIsCapture = 0;         /* 访问最多的着法是不是吃子 */
};

/* ---------------------------------------------------------------------------
 *  3. 逐手行为诊断（"敢不敢做正确交换"）
 * ------------------------------------------------------------------------- */
struct MoveBehavior
{
    double materialDelta = 0.0; /* 走子方视角的材质变化（吃子为正） */
    int isCapture = 0;
    int gaveCheck = 0;
    int wasInCheck = 0;
    double vBefore = 0.0; /* 走之前，走子方视角的网络估值 */
    double vAfter = 0.0;  /* 走之后，仍是走子方视角 */
};

/* ---------------------------------------------------------------------------
 *  4. 逐次训练诊断（"学生"体检）
 * ------------------------------------------------------------------------- */
struct TrainDiag
{
    long long step = 0;
    double policyCe = 0.0;      /* CE(π_target, π_net) */
    double policyKl = 0.0;      /* KL(π_target || π_net) */
    double policyEntropy = 0.0; /* 网络策略熵 —— 秒归零 = 塌了 */
    double valueMse = 0.0;
    double valueEv = 0.0; /* explained variance */
    double moeLoadCv = 0.0; /* MoE 专家负载 CV */
    /*
       clip fraction / ratio **对"纯交叉熵蒸馏"这条管线不适用**（没有 importance
       ratio）。显式标成 -1 而不是填 0，免得看曲线的人以为"clip 永远 0 = 更新停滞"。
       真要用 PPO clip 得先给回放样本存 log π_old。
    */
    double clipFraction = -1.0;
};

/* ---------------------------------------------------------------------------
 *  5. 对局级诊断（自对弈生态）
 * ------------------------------------------------------------------------- */

/*
 *  一局是怎么结束的（训练侧口径，由调用方填充）。
 *
 *  为什么必须分类："和棋率 70%" 这一句话里至少混了三件性质完全不同的事 ——
 *    * END_MATE            : 真的分出了胜负（唯一能产出无偏 z=±1 的终局）
 *    * END_DRAW_REPEAT     : 三次重复。规则结果，且是唯一"白嫖和棋"的通道
 *    * END_DRAW_NO_CAPTURE60: 自然限着（走子数上限）。**训练路径上可能不可达**
 *    * END_TRUNCATED       : 走到手数上限。**不是规则结果，是台架产物**，但在低棋力
 *                            阶段它常常是"和棋"的大头，而且它走的是 critic 自举
 *                            而不是 z。
 *  不分开数，就会把"台架的限制"当成"规则的问题"或"模型的问题"去治。
 */
enum GameEndKind
{
    END_UNKNOWN = 0,
    END_MATE,              /* 将杀 / 困毙 / 吃将 */
    END_DRAW_REPEAT,       /* 三次重复局面 */
    END_DRAW_NO_CAPTURE60, /* 自然限着 */
    END_TRUNCATED          /* 手数上限（台架截断，走 critic 自举） */
};

struct GameStat
{
    long long gameIndex = 0;
    /* 调用方定义的结局码：1 = 先手方胜、2 = 后手方胜、3 = 和（与旧实现同口径） */
    int result = 0;
    int plies = 0;
    unsigned long long openingHash = 0; /* 第 N 手局面的哈希（开局多样性去重） */
    int capturesByFirst = 0;
    int capturesBySecond = 0;
    int endKind = END_UNKNOWN; /* 未填 = END_UNKNOWN，不进分桶 */
    int drawReason = 0;        /* 调用方定义的判和原因；不是和棋为 0 */
};

/* ---------------------------------------------------------------------------
 *  6. 汇总（只累加，不存历史序列）
 * ------------------------------------------------------------------------- */
class Aggregates
{
public:
    void addRoot(const RootDiag &d)
    {
        if (!d.valid) { return; }
        m_rootN++;
        m_topShare += d.topShare;
        m_visitEntropy += d.visitEntropy;
        m_priorEntropy += d.priorEntropy;
        m_priorKl += d.priorKl;
        m_children += (double)d.children;
        m_legalCount += (double)d.legalCount;
        m_coverage += d.expandCoverage;
        m_captureShare += d.captureVisitShare;
        m_qCapMax += d.qCaptureMax;
        m_qQuietMax += d.qQuietMax;
        m_qGapSum += (d.qCaptureMax - d.qQuietMax);
        if (d.captureCount > 0) { m_rootWithCapture++; }
        if (d.bestIsCapture) { m_bestIsCapture++; }
    }

    void addBehavior(const MoveBehavior &b)
    {
        m_behN++;
        m_materialDelta += b.materialDelta;
        if (b.isCapture) { m_captureChosen++; }
        if (b.gaveCheck) { m_gaveCheck++; }
        if (b.wasInCheck) { m_inCheck++; }
        m_vBefore += b.vBefore;
        m_vAfter += b.vAfter;
        /*
           额外累积两个二阶量，用来判断"每手 V 增益"到底该不该当真：
             std(vBefore)          —— V 有没有随局面变化（≈0 = V 是常数）
             corr(vBefore, vAfter) —— ≈ −1 且 std≈0 时，"增益"只是在读常数偏置
           这一条是实测撞出来的：随机权重与 BC 权重下都出现 mean(vAfter) ≈ −mean(vBefore)。
        */
        m_vBefore2 += b.vBefore * b.vBefore;
        m_vAfter2 += b.vAfter * b.vAfter;
        m_vCross += b.vBefore * b.vAfter;
    }

    void addTrain(const TrainDiag &t)
    {
        m_trainN++;
        m_policyCe += t.policyCe;
        m_policyKl += t.policyKl;
        m_policyEntropy += t.policyEntropy;
        m_valueMse += t.valueMse;
        m_valueEv += t.valueEv;
        m_moeLoadCv += t.moeLoadCv;
    }

    void addGame(const GameStat &g)
    {
        m_games++;
        if (g.result == 1) { m_firstWins++; }
        else if (g.result == 2) { m_secondWins++; }
        else if (g.result == 3) { m_draws++; }
        m_plies += (double)g.plies;
        if ((double)g.plies > m_pliesMax) { m_pliesMax = (double)g.plies; }
        m_openingHashes.push_back(g.openingHash);
        /*
           结束方式分桶。旧调用方不填 endKind（保持 END_UNKNOWN），于是 m_endKnown
           不增加 —— "分桶率"因此能自己暴露"谁还没接上"，而不是把未分类的局偷偷
           算进 END_MATE。
        */
        switch (g.endKind) {
        case END_MATE:              m_endMate++;      m_endKnown++; break;
        case END_DRAW_REPEAT:       m_endRep++;       m_endKnown++; break;
        case END_DRAW_NO_CAPTURE60: m_endNoCap60++;   m_endKnown++; break;
        case END_TRUNCATED:         m_endTruncated++; m_endKnown++; break;
        default: break;
        }
    }

    long long rootSamples() const { return m_rootN; }
    long long behaviorSamples() const { return m_behN; }
    long long trainSamples() const { return m_trainN; }
    long long games() const { return m_games; }

    double meanTopShare() const { return div(m_topShare, (double)m_rootN); }
    double meanVisitEntropy() const { return div(m_visitEntropy, (double)m_rootN); }
    double meanPriorEntropy() const { return div(m_priorEntropy, (double)m_rootN); }
    double meanPriorKl() const { return div(m_priorKl, (double)m_rootN); }
    double meanChildren() const { return div(m_children, (double)m_rootN); }
    double meanLegalCount() const { return div(m_legalCount, (double)m_rootN); }
    double meanCoverage() const { return div(m_coverage, (double)m_rootN); }
    double meanCaptureVisitShare() const { return div(m_captureShare, (double)m_rootN); }
    double meanQCaptureMax() const { return div(m_qCapMax, (double)m_rootN); }
    double meanQQuietMax() const { return div(m_qQuietMax, (double)m_rootN); }
    /* **胆小的核心读数**：长期为负 = 搜索认为吃子不如退让 */
    double meanQCaptureMinusQuiet() const { return div(m_qGapSum, (double)m_rootN); }
    double rootWithCaptureRate() const { return div((double)m_rootWithCapture, (double)m_rootN); }
    double bestIsCaptureRate() const { return div((double)m_bestIsCapture, (double)m_rootN); }
    double captureChosenRate() const { return div((double)m_captureChosen, (double)m_behN); }
    double checkRate() const { return div((double)m_gaveCheck, (double)m_behN); }
    double inCheckRate() const { return div((double)m_inCheck, (double)m_behN); }
    double meanMaterialDelta() const { return div(m_materialDelta, (double)m_behN); }
    double meanValueGain() const { return div(m_vAfter - m_vBefore, (double)m_behN); }
    double meanVBefore() const { return div(m_vBefore, (double)m_behN); }

    /* V（走子方视角）的标准差：≈0 说明 critic 基本是常数 */
    double stdVBefore() const
    {
        if (m_behN <= 0) { return 0.0; }
        const double n = (double)m_behN;
        const double m = m_vBefore / n;
        const double v = m_vBefore2 / n - m * m;
        return safe(v > 0.0 ? std::sqrt(v) : 0.0);
    }

    /*
       corr(V_before, V_after)。判读：
         ≈ −1 且 stdVBefore() ≈ 0  -> "每手 V 增益"没有信息（读的是常数偏置）
         ≈ +1                      -> V 认为走子方越走越好
         ≈ −1 但 std 大            -> V 真的认为每手都在变差（值得查奖励塑形/符号）
       分母为 0 时返回 0。
    */
    double corrVBeforeAfter() const
    {
        if (m_behN <= 0) { return 0.0; }
        const double n = (double)m_behN;
        const double mb = m_vBefore / n;
        const double ma = m_vAfter / n;
        const double vb = m_vBefore2 / n - mb * mb;
        const double va = m_vAfter2 / n - ma * ma;
        if (vb <= 1e-12 || va <= 1e-12) { return 0.0; }
        const double cov = m_vCross / n - mb * ma;
        return safe(cov / std::sqrt(vb * va));
    }

    double meanPolicyCe() const { return div(m_policyCe, (double)m_trainN); }
    double meanPolicyKl() const { return div(m_policyKl, (double)m_trainN); }
    double meanPolicyEntropy() const { return div(m_policyEntropy, (double)m_trainN); }
    double meanValueMse() const { return div(m_valueMse, (double)m_trainN); }
    double meanValueEv() const { return div(m_valueEv, (double)m_trainN); }
    double meanMoeLoadCv() const { return div(m_moeLoadCv, (double)m_trainN); }
    double drawRate() const { return div((double)m_draws, (double)m_games); }
    double firstWinRate() const { return div((double)m_firstWins, (double)m_games); }
    double secondWinRate() const { return div((double)m_secondWins, (double)m_games); }
    double meanPlies() const { return div(m_plies, (double)m_games); }
    double maxPlies() const { return m_pliesMax; }

    /*
       ---- 结束方式分桶（P0.4）----
       分母用**已分类的局数**，未分类的局不进任何一桶 —— 否则"没人填 endKind"会被
       读成"全部是将杀终局"，那正是最坏的一种说谎。
    */
    long long gamesClassified() const { return m_endKnown; }
    double endMateRate() const { return div((double)m_endMate, (double)m_endKnown); }
    double drawRepeatRate() const { return div((double)m_endRep, (double)m_endKnown); }
    double drawNoCapture60Rate() const { return div((double)m_endNoCap60, (double)m_endKnown); }
    double truncatedRate() const { return div((double)m_endTruncated, (double)m_endKnown); }
    /*
       和棋里其实属于台架截断的占比。**这是最先要看的一个数**：
         ≈1  -> "和棋多"是手数上限造成的，该动课程/手数，不该动裁判；
         ≈0  -> 才是真的规则和棋（三次重复 / 自然限着），那才轮到裁判与奖励。
    */
    double truncationShareOfDraws() const { return div((double)m_endTruncated, (double)m_draws); }

    long long distinctOpenings() const
    {
        if (m_openingHashes.empty()) { return 0; }
        std::vector<unsigned long long> v = m_openingHashes;
        std::sort(v.begin(), v.end());
        return (long long)(std::unique(v.begin(), v.end()) - v.begin());
    }

    /* 打印仪表盘（每个区块都带红灯判据） */
    void print(const char *tag) const
    {
        std::printf("\n=== 诊断仪表盘 [%s] ===\n", (tag != nullptr) ? tag : "");
        std::printf("  样本: 根 %lld 手, 行为 %lld 手, 训练 %lld 次, 对局 %lld\n", m_rootN, m_behN,
                    m_trainN, m_games);
        if (m_rootN > 0) {
            std::printf("  -- 搜索(老师) --\n");
            std::printf("    分支数 %.1f | 展开覆盖率 %.3f | top1 访问份额 %.3f %s\n",
                        meanLegalCount(), meanCoverage(), meanTopShare(),
                        (meanTopShare() > 0.70) ? "<- >0.70: 过早锁定" : "");
            std::printf("    访问熵 %.3f nats | 先验熵 %.3f nats | KL(visit||prior) %.3f %s\n",
                        meanVisitEntropy(), meanPriorEntropy(), meanPriorKl(),
                        (meanPriorKl() < 0.05) ? "<- ~0: 搜索没纠正网络(白跑)" : "");
            std::printf("    吃子访问份额 %.3f | 吃子最优率 %.3f\n", meanCaptureVisitShare(),
                        bestIsCaptureRate());
            std::printf("    Q(吃子)max %.4f | Q(退让)max %.4f | 差 %.4f %s\n", meanQCaptureMax(),
                        meanQQuietMax(), meanQCaptureMinusQuiet(),
                        (meanQCaptureMinusQuiet() < -0.02) ? "<- 负: 搜索怕吃子!" : "");
        }
        if (m_behN > 0) {
            std::printf("  -- 行为 --\n");
            std::printf("    每手材质变化 %.4f | 选到吃子的比例 %.3f | 叫将率 %.3f | 被将率 %.3f\n",
                        meanMaterialDelta(), captureChosenRate(), checkRate(), inCheckRate());
            std::printf("    每手 V 增益 %.4f (V 均值 %.4f, 标准差 %.4f, corr %.3f)\n",
                        meanValueGain(), meanVBefore(), stdVBefore(), corrVBeforeAfter());
            if (stdVBefore() < 0.02) {
                std::printf("      <- V 标准差 ≈ 0: critic 基本是常数, 上面那个'增益'"
                            "不反映局面好坏 (先修 value 再看)\n");
            }
        }
        if (m_trainN > 0) {
            std::printf("  -- 训练(学生) --\n");
            std::printf("    policy CE %.4f | KL %.4f | 策略熵 %.4f nats | MoE 负载 CV %.4f\n",
                        meanPolicyCe(), meanPolicyKl(), meanPolicyEntropy(), meanMoeLoadCv());
            std::printf("    value MSE %.6f | EV %.4f %s\n", meanValueMse(), meanValueEv(),
                        (meanValueEv() < 0.0) ? "<- <0: value 不如常数, 查符号" : "");
        }
        if (m_games > 0) {
            std::printf("  -- 自对弈生态 --\n");
            std::printf("    先手胜 %.3f | 后手胜 %.3f | 和 %.3f | 平均手数 %.1f (最长 %.0f)\n",
                        firstWinRate(), secondWinRate(), drawRate(), meanPlies(), maxPlies());
            if (m_endKnown > 0) {
                std::printf("    结束方式 (已分类 %lld/%lld 局): 将杀 %.3f | 三次重复 %.3f"
                            " | 自然限着 %.3f | 截断 %.3f\n",
                            m_endKnown, m_games, endMateRate(), drawRepeatRate(),
                            drawNoCapture60Rate(), truncatedRate());
                if (m_draws > 0) {
                    std::printf("    和棋里属于台架截断的占比 %.3f %s\n", truncationShareOfDraws(),
                                (truncationShareOfDraws() > 0.5)
                                    ? "<- 大头是手数上限, 先动课程/台架, 不是动裁判"
                                    : "");
                }
            } else {
                std::printf("    结束方式: 未分类 (调用方没填 GameStat::endKind)\n");
            }
            std::printf("    开局种类 %lld / %lld 局 %s\n", distinctOpenings(), m_games,
                        (m_games >= 10 && distinctOpenings() * 4 < m_games) ? "<- 开局坍塌" : "");
        }
        std::printf("\n");
    }

private:
    static double div(double a, double b) { return (b > 0.0) ? safe(a / b) : 0.0; }

    long long m_rootN = 0, m_behN = 0, m_trainN = 0, m_games = 0;
    double m_topShare = 0.0, m_visitEntropy = 0.0, m_priorEntropy = 0.0;
    double m_priorKl = 0.0, m_captureShare = 0.0, m_qCapMax = 0.0, m_qQuietMax = 0.0;
    double m_qGapSum = 0.0, m_children = 0.0, m_legalCount = 0.0, m_coverage = 0.0;
    long long m_rootWithCapture = 0, m_bestIsCapture = 0;
    double m_materialDelta = 0.0, m_vBefore = 0.0, m_vAfter = 0.0;
    double m_vBefore2 = 0.0, m_vAfter2 = 0.0, m_vCross = 0.0;
    long long m_captureChosen = 0, m_gaveCheck = 0, m_inCheck = 0;
    double m_policyCe = 0.0, m_policyKl = 0.0, m_policyEntropy = 0.0;
    double m_valueMse = 0.0, m_valueEv = 0.0, m_moeLoadCv = 0.0;
    long long m_firstWins = 0, m_secondWins = 0, m_draws = 0;
    double m_plies = 0.0;
    double m_pliesMax = 0.0;
    long long m_endMate = 0, m_endRep = 0, m_endNoCap60 = 0, m_endTruncated = 0;
    long long m_endKnown = 0;
    std::vector<unsigned long long> m_openingHashes;
};

/* ---------------------------------------------------------------------------
 *  7. CSV 输出
 * ---------------------------------------------------------------------------
 *  两种格式：
 *    * 逐手宽表       —— 一行一手，含 RootDiag + MoveBehavior 全部量（pandas 直接看）
 *    * 指标长表(TB)   —— `tag,step,value`。TensorBoard 的 CSV 加载按 tag 分组，与
 *      `add_scalar(tag, value, step)` 语义一一对应。
 *      **不写 protobuf event 文件**：那要引入 protobuf 依赖，与"框架层只依赖 std"
 *      的取舍冲突。
 */
class CsvWriter
{
public:
    CsvWriter() = default;
    CsvWriter(const CsvWriter &) = delete;
    CsvWriter &operator=(const CsvWriter &) = delete;
    ~CsvWriter() { close(); }

    bool open(const std::string &path, const std::string &header)
    {
        close();
        m_fp = std::fopen(path.c_str(), "wb");
        if (m_fp == nullptr) {
            return false;
        }
        if (!header.empty()) {
            std::fprintf(m_fp, "%s\n", header.c_str());
        }
        return true;
    }

    void row(const std::string &line)
    {
        if (m_fp != nullptr) {
            std::fprintf(m_fp, "%s\n", line.c_str());
        }
    }

    void close()
    {
        if (m_fp != nullptr) {
            std::fclose(m_fp);
            m_fp = nullptr;
        }
    }

    bool isOpen() const { return m_fp != nullptr; }

private:
    std::FILE *m_fp = nullptr;
};

/* 指标长表的一行 */
inline void scalarRow(CsvWriter &w, const char *tag, long long step, double value)
{
    char buf[192];
    std::snprintf(buf, sizeof(buf), "%s,%lld,%.6f", tag, step, safe(value));
    w.row(buf);
}

/* 逐手宽表的表头（列数必须与 moveRow 的格式串一致） */
inline const char *moveHeader()
{
    return "game,ply,color,children,legal,coverage,top_share,visit_entropy,"
           "prior_entropy,prior_kl,q_capture_max,q_quiet_max,capture_n,"
           "capture_visits,capture_visit_share,best_is_capture,"
           "material_delta,is_capture,gave_check,was_in_check,v_before,v_after";
}

/* 逐手宽表的一行：列顺序与 moveHeader() 严格一致（22 列） */
inline void moveRow(CsvWriter &w, long long gameIndex, int ply, int color, const RootDiag &r,
                    const MoveBehavior &b)
{
    /*
       snprintf 的参数错位不会报错，只会静默打印垃圾 —— 所以这里把每个参数单独写一行，
       方便肉眼核对格式串与实参的顺序。
    */
    char buf[768];
    std::snprintf(buf, sizeof(buf),
                  "%lld,%d,%d,"          /* game, ply, color */
                  "%d,%d,%.6f,"          /* children, legal, coverage */
                  "%.6f,%.6f,%.6f,%.6f," /* top_share, visit_entropy, prior_entropy, prior_kl */
                  "%.6f,%.6f,"           /* q_capture_max, q_quiet_max */
                  "%d,%d,%.6f,%d,"       /* capture_n, capture_visits, share, best_is_capture */
                  "%.6f,%d,%d,%d,"       /* material_delta, is_capture, gave_check, was_in_check */
                  "%.6f,%.6f",           /* v_before, v_after */
                  gameIndex, ply, color, r.children, r.legalCount, r.expandCoverage, r.topShare,
                  r.visitEntropy, r.priorEntropy, r.priorKl, r.qCaptureMax, r.qQuietMax,
                  r.captureCount, r.captureVisits, r.captureVisitShare, r.bestIsCapture,
                  b.materialDelta, b.isCapture, b.gaveCheck, b.wasInCheck, b.vBefore, b.vAfter);
    w.row(buf);
}

}  // namespace diagnostics
}  // namespace RL

#endif  // RLCORE_DIAGNOSTICS_DIAGNOSTICS_H
