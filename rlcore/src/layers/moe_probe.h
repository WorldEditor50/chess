/*
 * ============================================================================
 *  rlcore/layers/moe_probe.h - "此刻哪个专家在工作"的**无锁**实时读数（D3-a）
 * ============================================================================
 *
 *  来源：`chinesechess/src/rl/moe_route_probe.hpp`（2026-10 第五轮从
 *  `sparse_moe.hpp` 抽出）。D3 评估（`docs/d3_game_side_wiring_eval_2026_12.md` §一）
 *  实测：棋侧 `SparseMoE` 的能力面**严格大于** `layers::Moe`，差的正是这一盏灯 ——
 *  所以"把 `SparseMoE` 换成 `layers::Moe`"的前提是先把探针搬过来（D3-a）。
 *  本步是**纯增量**：框架侧没人开探针时一个字节的数值行为都不变，棋侧这一轮不动。
 *
 *  三个读数回答三个不同的问题（三个都留着，不要合并）:
 *    * `usageSnapshot`      = 生命周期累计          —— 路由坍缩诊断
 *    * `usageSnapshotSplit` = 训练侧/推理侧分别累计 —— 均衡机制有没有生效
 *    * **本探针**           = "**现在**是谁在工作" —— 界面上的呼吸灯靠它
 *
 *  为什么必须无锁（不是"顺手优化"，是唯一可行的路径）:
 *    调用方的整段决策通常持着一把"决策互斥量"（棋侧是 `ChessBoard::m_agentMutex`，
 *    因为试走棋盘是所有 agent 共用的），而"思考中"恰好是唯一想看实时路由的时刻 ——
 *    任何"在锁上读"的界面路径在思考中会一直阻塞。无锁读原子快照既不需要那把锁，
 *    也不会拖慢搜索。
 *
 *  一致性做法（两件事分开，因为容错要求不同）:
 *    1. **最近一次前向**：seqlock（序号奇数 = 写入中）。读侧宁可**这一帧不画**，也不要
 *       画出半条路由 —— 选中下标与门控权重不同源的话，会显示成"另一个专家在工作"，
 *       而这类错读数正是本工程反复栽的坑（见台账 G19/G20/G22 的"别名"系列）。
 *    2. **热度**（呼吸灯强度）：每个专家一个 `atomic<float>`，按**时间**指数衰减
 *       （τ = 1 s）。为什么按时间而不是按前向次数：训练侧/搜索侧/不同骨干的前向频率
 *       差几个数量级（TB 专家 ~5 ms/次 vs MLP 专家 ~0.139 ms/次 vs 训练批），按次数衰减
 *       的话同一个 τ 在一支上是 0.1 s、在另一支上是 10 s。读侧再按"距上次发布过了多久"
 *       补一次衰减，于是**停止计算之后灯会自己灭**（而不是永远停在最后一次的亮度）。
 *
 *  代价：每次 forward 多 n+E 次 relaxed 原子写 + 一次 `steady_clock::now()`
 *  （棋侧实测 ~25 ns），相对最便宜的专家前向（MlpExpert 0.139 ms）是 0.02%。
 *  **不参与任何数值计算**：探针的所有成员都不进 `paramCount`、不进权重文件、不参与
 *  梯度，所以"默认路径逐位不变"这条约束不受影响。
 *
 *  与棋侧原版的关系：语义**逐项相同**（同一份算法搬过来的），差异只有两处、
 *  都是为了让 rlcore 的分层成立:
 *    * 命名空间 `RL` → `RL::layers`（探针放层旁边；棋侧要的是 `RL::MoERouteProbe`，
 *      迁移时在棋侧留一行 `using` 别名即可，D3-b 再做）；
 *    * 时间源从棋侧的匿名函数 `moeProbeNowSec()` 变成 `detail::moeProbeNowSec()`
 *      （不往 `RL::` 里塞新的自由函数名，避免与棋侧的全局名撞车）。
 * ============================================================================
 */
#ifndef RLCORE_LAYERS_MOE_PROBE_H
#define RLCORE_LAYERS_MOE_PROBE_H

#include <atomic>
#include <chrono>
#include <cmath>

namespace RL {
namespace layers {
namespace detail {

/* steady_clock 的秒数（单调时钟：不受系统时间调整影响，差值才有意义） */
inline double moeProbeNowSec()
{
    return std::chrono::duration<double>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace detail

class MoeRouteProbe
{
public:
    /* 本仓库最大 E=8 / top-2；再大也不是"不许"，只是超过的部分不进快照（见 publish） */
    static constexpr int   kMaxExperts = 32;
    static constexpr int   kMaxPicked  = 32;
    static constexpr float kTauSec     = 1.0f;   /* 热度的指数衰减时间常数 */

    /* 最近一次前向的路由（seqlock 保护） */
    struct Snapshot {
        bool     ok = false;          /* false = 没读到稳定快照（或无前向） */
        unsigned serial = 0;          /* 前向序号，每次 forward +1 —— 界面据此判断"是新的" */
        int      experts = 0;
        int      picked = 0;
        int      idx[kMaxPicked];
        float    w[kMaxPicked];       /* 对应的门控概率（**输出加权用的那个**，不是偏置后的） */
        bool     dense = false;       /* TopK >= E: 全算（等算力对照） */
    };

    /* 最近 ~τ 秒里每个专家干活的强度（呼吸灯用） */
    struct Heat {
        bool   ok = false;
        int    experts = 0;
        float  v[kMaxExperts];
        float  total = 0.0f;          /* Σv —— 读侧归一化用 */
        double ageSec = -1.0;         /* 距上一次前向过了多久（<0 = 从来没过） */
    };

    MoeRouteProbe()
    {
        for (int i = 0; i < kMaxExperts; i++) {
            heat_[i].store(0.0f, std::memory_order_relaxed);
        }
        for (int i = 0; i < kMaxPicked; i++) {
            idx_[i].store(-1, std::memory_order_relaxed);
            w_[i].store(0.0f, std::memory_order_relaxed);
        }
        experts_.store(0, std::memory_order_relaxed);
        n_.store(0, std::memory_order_relaxed);
        dense_.store(0, std::memory_order_relaxed);
        serial_.store(0u, std::memory_order_relaxed);
        seq_.store(0u, std::memory_order_relaxed);
        lastSec_.store(0.0, std::memory_order_relaxed);
    }

    void setExperts(int e)
    {
        if (e < 0) { e = 0; }
        if (e > kMaxExperts) { e = kMaxExperts; }
        experts_.store(e, std::memory_order_relaxed);
    }

    /* 一次前向结束后调用（由 layers::Moe / TokenMoEFFN::forward 发布） */
    void publish(const int *idx, const float *w, int n, bool dense)
    {
        if (n < 0) { n = 0; }
        if (n > kMaxPicked) { n = kMaxPicked; }

        /* ---- 1. 瞬时快照（seqlock: 写前奇数, 写后偶数） ---- */
        const unsigned s = seq_.load(std::memory_order_relaxed);
        seq_.store(s + 1u, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        n_.store(n, std::memory_order_relaxed);
        dense_.store(dense ? 1 : 0, std::memory_order_relaxed);
        /*
         *  **全部槽位都写一遍**（不是只写前 n 个）。
         *  只写前 n 个的话，上一次路由是 3 个、这一次是 1 个时，第 2/3 个槽位会留着
         *  上一批的下标与权重 —— 读侧（界面）只能靠 `picked` 判断有效长度，一旦有
         *  任何一处忘了看 `picked` 就会画出"幽灵专家"。这是探针唯一的对外语义，
         *  "读到的一条路由里没有半条旧路由"必须由发布侧保证，不能指望读侧小心。
         *  代价：每次 forward 多 2·(kMaxPicked−n) 次 relaxed 原子写（≤64 次 ≈ 几十 ns），
         *  相对最便宜的专家前向 0.139 ms 仍是 0.0x%。
         */
        for (int k = 0; k < kMaxPicked; k++) {
            const bool live = (k < n);
            idx_[k].store(live ? idx[k] : -1, std::memory_order_relaxed);
            w_[k].store(live ? w[k] : 0.0f, std::memory_order_relaxed);
        }
        serial_.store(s / 2u + 1u, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        seq_.store(s + 2u, std::memory_order_relaxed);

        /* ---- 2. 热度: 先按流逝时间衰减全部, 再给本次选中的 +1 ---- */
        const double now = detail::moeProbeNowSec();
        const double last = lastSec_.load(std::memory_order_relaxed);
        float decay = 1.0f;
        if (last > 0.0) {
            decay = (float)std::exp(-(now - last) / (double)kTauSec);
            if (!(decay >= 0.0f) || decay > 1.0f) { decay = 1.0f; }
        }
        lastSec_.store(now, std::memory_order_relaxed);
        const int e = experts_.load(std::memory_order_relaxed);
        for (int i = 0; i < e; i++) {
            heat_[i].store(heat_[i].load(std::memory_order_relaxed) * decay,
                           std::memory_order_relaxed);
        }
        for (int k = 0; k < n; k++) {
            const int e2 = idx[k];
            if (e2 >= 0 && e2 < kMaxExperts) {
                heat_[e2].store(heat_[e2].load(std::memory_order_relaxed) + 1.0f,
                                std::memory_order_relaxed);
            }
        }
    }

    /* 读"最近一次前向"。失败 = 正在写（或从来没有前向）—— 调用方跳过这一帧即可 */
    bool read(Snapshot &out) const
    {
        for (int attempt = 0; attempt < 4; attempt++) {
            const unsigned s1 = seq_.load(std::memory_order_acquire);
            if ((s1 & 1u) != 0u) {
                continue;                       /* 正在写 */
            }
            out.experts = experts_.load(std::memory_order_relaxed);
            out.picked = n_.load(std::memory_order_relaxed);
            out.dense = dense_.load(std::memory_order_relaxed) != 0;
            out.serial = serial_.load(std::memory_order_relaxed);
            for (int k = 0; k < kMaxPicked; k++) {
                out.idx[k] = idx_[k].load(std::memory_order_relaxed);
                out.w[k] = w_[k].load(std::memory_order_relaxed);
            }
            const unsigned s2 = seq_.load(std::memory_order_acquire);
            if (s1 == s2) {
                out.ok = (out.serial > 0u) && (out.experts > 0);
                return out.ok;
            }
        }
        out.ok = false;
        return false;
    }

    /* 读"最近 τ 秒谁在干活"（补一次衰减 -> 停算之后会自己灭） */
    void readHeat(Heat &out) const
    {
        out.experts = experts_.load(std::memory_order_relaxed);
        const double now = detail::moeProbeNowSec();
        const double last = lastSec_.load(std::memory_order_relaxed);
        float decay = 1.0f;
        if (last > 0.0) {
            const double age = now - last;
            out.ageSec = age;
            decay = (float)std::exp(-age / (double)kTauSec);
            if (!(decay >= 0.0f) || decay > 1.0f) { decay = 1.0f; }
        } else {
            out.ageSec = -1.0;
        }
        out.total = 0.0f;
        for (int i = 0; i < kMaxExperts; i++) {
            float v = 0.0f;
            if (i < out.experts) {
                v = heat_[i].load(std::memory_order_relaxed) * decay;
                if (!(v > 0.0f)) { v = 0.0f; }   /* 顺手挡掉 NaN */
            }
            out.v[i] = v;
            out.total += v;
        }
        out.ok = (out.experts > 0) && (out.total > 0.0f);
    }

    /* 复位（与 resetUsage 同一个语义: 只清读数，不动权重） */
    void clear()
    {
        /*
         *  `seq_` 也归零: 序号（`Snapshot::serial`）的语义是"复位之后第几次前向"，
         *  而它由 seq_/2+1 算出来。只清 serial_ 不清 seq_ 的话，clear 之后第一次
         *  前向的序号会是"复位前的次数+1"—— 界面据此判断"是新的"就会误判
         *  （读数看起来在往前走，其实是旧计数）。棋盘侧那份实现没有 clear 的调用点，
         *  所以这条口径由本闸门 [P3] 钉住。
         */
        const unsigned s = seq_.load(std::memory_order_relaxed);
        seq_.store(s + 1u, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        n_.store(0, std::memory_order_relaxed);
        serial_.store(0u, std::memory_order_relaxed);
        /* 槽位也清干净: 否则 clear 之后 `read()` 虽然 ok=false，但直接看槽位的
           调用方（诊断/测试）会读到复位前的旧路由。与 publish 的"全槽位写"同一纪律。 */
        for (int k = 0; k < kMaxPicked; k++) {
            idx_[k].store(-1, std::memory_order_relaxed);
            w_[k].store(0.0f, std::memory_order_relaxed);
        }
        seq_.store(0u, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        for (int i = 0; i < kMaxExperts; i++) {
            heat_[i].store(0.0f, std::memory_order_relaxed);
        }
        lastSec_.store(0.0, std::memory_order_relaxed);
    }

private:
    std::atomic<unsigned> seq_;        /* seqlock: 偶 = 稳定, 奇 = 写入中 */
    std::atomic<int>      experts_;
    std::atomic<int>      n_;
    std::atomic<int>      dense_;
    std::atomic<int>      idx_[kMaxPicked];
    std::atomic<float>    w_[kMaxPicked];
    std::atomic<unsigned> serial_;
    std::atomic<float>    heat_[kMaxExperts];
    std::atomic<double>   lastSec_;    /* 上一次前向的时刻（steady_clock 秒） */
};

}  // namespace layers
}  // namespace RL

#endif  // RLCORE_LAYERS_MOE_PROBE_H
