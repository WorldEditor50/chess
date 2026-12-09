/*
 * ============================================================================
 *  rlcore/evaluate/eval_plan.cpp - 执行计划的槽分配 (见 eval_plan.h 的契约)
 * ============================================================================
 *
 *  finalize() 的三步:
 *    1) 引用计数: 对每个句柄记下**最后一个消费者的 step 下标** (lastUse);
 *    2) naiveBytes: 不复用时的峰值 = Σ 每个中间量的对齐字节数 (对照通道);
 *    3) greedy 槽分配: 每步先把"最后一个消费者已经跑完"的槽放回空闲池, 再给本步输出
 *       挑一个 **best-fit** (容量够、且容量最小的空槽); 没有就不新建。
 *       keep=true 的句柄 (网络输出 / 要给 backward 用的量) 的槽永不归还。
 *
 *  为什么 best-fit 而不是 first-fit: 复用必须在**同一份计划反复 finalize 时给出同一套
 *  分配**, 否则第二遍就会因为"挑到了另一个槽"而需要扩容 —— 那正是"槽复用"要避免的
 *  分配。best-fit 对同一组容量是确定的, 于是复跑不增长 (测试 ③ 钉住这条)。
 * ============================================================================
 */
#include "evaluate/eval_plan.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace RL {
namespace evaluate {

namespace {

constexpr std::int64_t kSlotAlign = 16;   /* 槽按 16 个 float 对齐 (地址整齐, 不跨界) */
constexpr std::int64_t kNever = std::numeric_limits<std::int64_t>::max();

}  // namespace

EvalPlan::EvalPlan(std::int64_t inputElems)
{
    addInput(inputElems);
}

int EvalPlan::addInput(std::int64_t elems)
{
    Handle h;
    h.elems = elems < 0 ? 0 : elems;
    h.external = true;
    m_handles.push_back(h);
    return (int)m_handles.size() - 1;
}

int EvalPlan::addLayer(int layerIndex, std::vector<int> inHandles, std::size_t outElems, bool keep)
{
    Handle h;
    h.elems = (std::int64_t)outElems;
    h.keep = keep;
    const int handle = (int)m_handles.size();
    m_handles.push_back(h);

    Step s;
    s.layer = layerIndex;
    s.inputs = std::move(inHandles);
    s.outputs.push_back(handle);
    m_steps.push_back(std::move(s));
    return handle;
}

std::int64_t EvalPlan::alignElems(std::int64_t elems)
{
    if (elems <= 0) { return 0; }
    return (elems + kSlotAlign - 1) / kSlotAlign * kSlotAlign;
}

void EvalPlan::clearAssignment()
{
    for (std::size_t i = 0; i < m_handles.size(); ++i) {
        m_handles[i].slot = -1;
        m_handles[i].lastUse = -1;
    }
    for (std::size_t i = 0; i < m_arena.size(); ++i) {
        m_arena[i].freeAt = -1;
        m_arena[i].owner = -1;
        m_arena[i].used = false;
        m_arena[i].needElems = 0;
    }
    m_slots.clear();
    m_peakBytes = 0;
    m_naiveBytes = 0;
    m_error.clear();
}

void EvalPlan::ensureArena(std::size_t count)
{
    while (m_arena.size() < count) { m_arena.emplace_back(); }
}

bool EvalPlan::finalize()
{
    clearAssignment();
    if (m_steps.empty()) { return true; }

    /* ---------- 1) 产出点 + 引用计数 (最后一个消费者的 step 下标) ---------- */
    std::vector<std::int64_t> producedAt(m_handles.size(), -1);
    for (std::size_t si = 0; si < m_steps.size(); ++si) {
        for (int h : m_steps[si].outputs) {
            if (h < 0 || (std::size_t)h >= m_handles.size()) {
                m_error = "step " + std::to_string(si) + ": 输出句柄越界";
                return false;
            }
            producedAt[(std::size_t)h] = (std::int64_t)si;
        }
    }
    for (std::size_t si = 0; si < m_steps.size(); ++si) {
        for (int h : m_steps[si].inputs) {
            if (h < 0 || (std::size_t)h >= m_handles.size()) {
                m_error = "step " + std::to_string(si) + ": 输入句柄越界";
                return false;
            }
            const std::int64_t at = producedAt[(std::size_t)h];
            if (at >= (std::int64_t)si) {
                m_error = "step " + std::to_string(si) + ": 消费了尚未产出的句柄 " +
                          std::to_string(h);
                return false;
            }
            Handle &H = m_handles[(std::size_t)h];
            if (H.lastUse < (std::int64_t)si) { H.lastUse = (std::int64_t)si; }
        }
    }

    /* ---------- 2) 不复用的峰值 (对照通道) ---------- */
    for (std::size_t i = 0; i < m_handles.size(); ++i) {
        if (m_handles[i].external) { continue; }
        m_naiveBytes += (std::size_t)alignElems(m_handles[i].elems) * sizeof(float);
    }

    /* ---------- 3) greedy + best-fit 槽分配 ---------- */
    for (std::size_t si = 0; si < m_steps.size(); ++si) {
        /* 先把"最后消费者已经跑完"的槽放回空闲池 */
        for (std::size_t i = 0; i < m_arena.size(); ++i) {
            ArenaSlot &a = m_arena[i];
            if (a.owner >= 0 && a.freeAt != kNever && a.freeAt < (std::int64_t)si) {
                a.owner = -1;
                a.freeAt = -1;
            }
        }
        for (int h : m_steps[si].outputs) {
            const std::int64_t need = alignElems(m_handles[(std::size_t)h].elems);
            int pick = -1;
            std::int64_t pickCap = 0;
            for (std::size_t i = 0; i < m_arena.size(); ++i) {
                const ArenaSlot &a = m_arena[i];
                if (a.owner >= 0 || a.elems < need) { continue; }
                if (pick < 0 || a.elems < pickCap) {
                    pick = (int)i;
                    pickCap = a.elems;
                }
            }
            if (pick < 0) {
                ensureArena(m_arena.size() + 1);
                pick = (int)m_arena.size() - 1;
                ArenaSlot &a = m_arena[pick];
                if (a.elems < need) {
                    a.buf.assign((std::size_t)need, 0.0f);
                    a.elems = need;
                    ++m_allocations;
                }
            }
            ArenaSlot &a = m_arena[pick];
            a.owner = h;
            a.used = true;
            if (a.needElems < need) { a.needElems = need; }   /* 同一槽被复用: 取最大需求 */
            const std::int64_t last = m_handles[(std::size_t)h].lastUse;
            if (m_handles[(std::size_t)h].keep) {
                a.freeAt = kNever;
            } else if (last < 0) {
                a.freeAt = (std::int64_t)si;   /* 没人消费 ⇒ 本步结束即归还 */
            } else {
                a.freeAt = last;
            }
            m_handles[(std::size_t)h].slot = pick;
        }
    }

    /* ---------- 4) 对外读数 ---------- */
    m_slots.clear();
    for (std::size_t i = 0; i < m_arena.size(); ++i) {
        if (!m_arena[i].used) { continue; }
        Slot s;
        s.bytes = (std::size_t)m_arena[i].needElems * sizeof(float);
        s.ringIndex = i;
        m_peakBytes += s.bytes;      /* 峰值 = 同时存活的槽之和 (复用后) */
        m_slots.push_back(s);
    }
    return true;
}

int EvalPlan::outputHandle() const
{
    for (std::size_t i = m_handles.size(); i > 0; --i) {
        if (m_handles[i - 1].keep) { return (int)(i - 1); }
    }
    return -1;
}

float *EvalPlan::slotData(int slotIndex)
{
    if (slotIndex < 0 || (std::size_t)slotIndex >= m_arena.size()) {
        throw std::out_of_range("RL::evaluate::EvalPlan::slotData: 槽下标越界");
    }
    return m_arena[(std::size_t)slotIndex].buf.data();
}

const float *EvalPlan::slotData(int slotIndex) const
{
    if (slotIndex < 0 || (std::size_t)slotIndex >= m_arena.size()) {
        throw std::out_of_range("RL::evaluate::EvalPlan::slotData(const): 槽下标越界");
    }
    return m_arena[(std::size_t)slotIndex].buf.data();
}

std::int64_t EvalPlan::slotElems(int slotIndex) const
{
    if (slotIndex < 0 || (std::size_t)slotIndex >= m_arena.size()) {
        throw std::out_of_range("RL::evaluate::EvalPlan::slotElems: 槽下标越界");
    }
    return m_arena[(std::size_t)slotIndex].elems;
}

float *EvalPlan::handleData(int handle)
{
    if (handle < 0 || (std::size_t)handle >= m_handles.size()) { return nullptr; }
    const int slot = m_handles[(std::size_t)handle].slot;
    if (slot < 0) { return nullptr; }   /* 外部输入: 缓冲在调用方手里 */
    return slotData(slot);
}

const float *EvalPlan::handleData(int handle) const
{
    if (handle < 0 || (std::size_t)handle >= m_handles.size()) { return nullptr; }
    const int slot = m_handles[(std::size_t)handle].slot;
    if (slot < 0) { return nullptr; }
    return slotData(slot);
}

void EvalPlan::reset()
{
    m_steps.clear();
    m_handles.clear();
    clearAssignment();
}

}  // namespace evaluate
}  // namespace RL
