/*
 * ============================================================================
 *  rlcore/evaluate/eval_plan.h - 层图的执行计划 (只做布局与缓冲复用)
 * ============================================================================
 *
 *  规则 9 的"装配与执行分离"落在这里: `nn::LayerGraph` 只回答"有哪些层、怎么连",
 *  `evaluate::EvalPlan` 只回答"每层跑在哪块缓冲上、哪些缓冲可以原地复用"。
 *  数值口径一行都不在本类里 —— 计划不认识 `layers::iLayer`, 只认
 *  (层下标, 输入句柄, 输出元素数)。
 *
 *  契约 (见 rlcore/docs/c1_c2_evaluate_loss_policies_plan_2026_12.md §2.1):
 *    * **句柄 (handle)** 代表一块中间量。句柄 0..k-1 是**输入** (外部缓冲, 计划不分配);
 *      `addLayer()` 返回它产出的那个句柄;
 *    * `finalize()` 按"最后一个消费者"算引用计数, 把每个中间量映射到 arena 里的一个槽;
 *    * `keep == false` 的中间量在最后一个消费者跑完之后**归还槽**, 后面的层可以复用
 *      ⇒ `peakBytes() < naiveBytes()`;
 *    * 槽的复用只按**元素数**做保守复用 (不做偏移打包、不做字节级共享)。理由见文档
 *      §4 R5: 不同层形状要能共存, 宁可少省一点也不要设一个"只有线性链才成立"的映射;
 *    * 计划**可复跑**: 同一份计划再次 `finalize()` 时, 若拓扑/形状没变, 缓冲原地重用,
 *      `bufferCount()` 与 `allocationCount()` 都不增长 (这正是 `evaluate/` 存在的理由);
 *    * 槽按 16 个 float (64 字节) 对齐 —— 只为让地址稳定/不跨界, 不做跨槽拼接。
 *
 *  为什么不做"偏移打包"(把两个小中间量塞进一个槽的不同位置): 那要求同时知道
 *  **每层的生命周期** 与 **每层的对齐要求**, 而我们连"层是否原地写输出"都还没约定。
 *  先把"槽级复用"做对, 读数达不到预期就如实记录, 不硬凑 (文档 §4 R5)。
 * ============================================================================
 */
#ifndef RLCORE_EVALUATE_EVAL_PLAN_H
#define RLCORE_EVALUATE_EVAL_PLAN_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace RL {
namespace evaluate {

/* 一个复用槽的**计划读数** (不是缓冲本体: 缓冲在 EvalPlan 私有 arena 里) */
struct Slot
{
    std::size_t bytes = 0;      /* 本次计划里该槽实际需要的字节数 (按 16 元素对齐) */
    std::size_t ringIndex = 0;  /* 该槽在 arena 里的固定下标 (复用的足迹) */
};

class EvalPlan
{
public:
    /* 一步执行: 层下标 + 消费的句柄 + 产出的句柄 */
    struct Step
    {
        int layer = -1;
        std::vector<int> inputs;
        std::vector<int> outputs;
    };

    /* 一个句柄的登记信息 (finalize 之后 slot/lastUse 才有意义) */
    struct Handle
    {
        std::int64_t elems = 0;
        int slot = -1;              /* -1 = 外部输入, 或尚未 finalize */
        bool keep = false;          /* true = 一直留到计划结束 (网络输出/要给 backward 用) */
        bool external = false;      /* true = 外部缓冲 (计划的输入), 不分配槽 */
        std::int64_t lastUse = -1;  /* 最后一个消费者的 step 下标; -1 = 没人消费 */
    };

    EvalPlan() = default;
    /* 建一份带一个输入句柄 (元素数 inputElems) 的计划 */
    explicit EvalPlan(std::int64_t inputElems);

    /* 追加一个额外输入句柄 (参数/掩码/上一轮的状态), 返回句柄号 */
    int addInput(std::int64_t elems);
    /*
     * 按拓扑顺序登记一层, 返回该层输出句柄。
     *   inHandles: 本层要消费的句柄 (必须已经存在);
     *   outElems : 本层输出的元素数 (float 个数);
     *   keep     : true 时该输出一直留到计划结束, 不参与槽复用。
     */
    int addLayer(int layerIndex, std::vector<int> inHandles, std::size_t outElems,
                 bool keep = false);

    /*
     * 算引用计数 → 分配/复用槽 → 给出 peakBytes。
     * 返回 false = 计划非法 (引用了还没产出的句柄), 此时 error() 说明原因。
     * 重复调用是安全的: 拓扑与形状不变时不会新分配 (缓冲原地重用)。
     */
    bool finalize();

    /* 复用后的峰值字节数 (本次 finalize 的结果) */
    std::size_t peakBytes() const { return m_peakBytes; }
    /* 不复用时的峰值字节数 (每个中间量各占一块, 对照通道) */
    std::size_t naiveBytes() const { return m_naiveBytes; }
    /* 当前计划用到的槽数 (= 复用的足迹) */
    std::size_t bufferCount() const { return m_slots.size(); }
    /* 累计**真正发生**的缓冲分配次数 (新建槽 / 扩容); 复跑不应增长 */
    std::size_t allocationCount() const { return m_allocations; }

    std::size_t stepCount() const { return m_steps.size(); }
    const std::vector<Step> &steps() const { return m_steps; }
    const std::vector<Handle> &handles() const { return m_handles; }
    const std::vector<Slot> &slots() const { return m_slots; }
    const std::string &error() const { return m_error; }

    /* 计划的第一个输入句柄 (构造时给的那个) */
    int inputHandle() const { return m_handles.empty() ? -1 : 0; }
    /* 最后一个 keep=true 的输出句柄 (网络输出); 没有则 -1 */
    int outputHandle() const;

    /* ---------------- 执行侧访问缓冲 ---------------- */
    float *slotData(int slotIndex);
    const float *slotData(int slotIndex) const;
    std::int64_t slotElems(int slotIndex) const;
    float *handleData(int handle);              /* 外部输入返回 nullptr */
    const float *handleData(int handle) const;  /* 同上 */

    /* 清空计划 (保留已分配的缓冲, 供下一份同形状计划复用) */
    void reset();

private:
    struct ArenaSlot
    {
        std::vector<float> buf;
        std::int64_t elems = 0;     /* 缓冲容量 (float 个数) */
        std::int64_t freeAt = -1;   /* 从哪一步之后空出来 */
        int owner = -1;             /* 当前占用的句柄 */
        bool used = false;          /* 本次计划是否用到了这个槽 */
        std::int64_t needElems = 0; /* 本次计划需要它放多少 (用于 peakBytes) */
    };

    /* 把元素数按 16 个 float 对齐 (只是地址整齐, 不是跨槽拼接) */
    static std::int64_t alignElems(std::int64_t elems);
    /* 确保 arena 至少有 count 个槽 (新建的槽算一次分配) */
    void ensureArena(std::size_t count);
    void clearAssignment();

    std::vector<Step> m_steps;
    std::vector<Handle> m_handles;
    std::vector<Slot> m_slots;
    std::vector<ArenaSlot> m_arena;

    std::size_t m_peakBytes = 0;
    std::size_t m_naiveBytes = 0;
    std::size_t m_allocations = 0;
    std::string m_error;
};

}  // namespace evaluate
}  // namespace RL

#endif  // RLCORE_EVALUATE_EVAL_PLAN_H
