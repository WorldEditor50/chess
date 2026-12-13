/*
 * ============================================================================
 *  rlcore/backends/gpu/encoder.cpp - 设备侧完整 Transformer 编码器（台账 B4）
 * ============================================================================
 *  见 encoder.hpp 的契约说明。这里只做三件事：位置嵌入（vec_add）、N 层堆叠（ping-pong
 *  两个 (T,D) 缓冲，复用 `DeviceTransformer`）、收尾 LayerNorm（A1 的设备常驻 γ/β 版）。
 *  没有新内核。
 * ============================================================================
 */
#include "backends/gpu/encoder.hpp"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

namespace RL {
namespace gpu {

struct DeviceEncoder::Impl
{
    Spec spec;
    bool built = false;
    std::string err;

    std::vector<DeviceTransformer> layers;

    /* 位置嵌入（设备常驻；主机值在 setParams 时给） */
    GpuAct posDev, posGradDev;
    bool hasPos = false;

    /* 收尾 LN */
    GpuAct finalGDev, finalBDev;   /* γ / β 设备副本 */
    GpuAct muDev, sigDev;          /* (T,1) 行统计 */
    GpuAct accGDev, accBDev;       /* γ / β 的梯度累加器（(1,D)） */
    std::vector<float> finalG, finalB;   /* 主机权威值 */
    bool dirtyFinal = true;

    /* 栈缓冲：两个 (T,D)，前向/反向都 ping-pong */
    GpuAct bufA, bufB, dzBuf;

    long long syncCount = 0;

    bool fail(const char *what)
    {
        if (err.empty()) { err = what; }
        return false;
    }
};

DeviceEncoder::DeviceEncoder() : m_impl(new Impl()) {}
DeviceEncoder::~DeviceEncoder() = default;
DeviceEncoder::DeviceEncoder(DeviceEncoder&& other) noexcept = default;
DeviceEncoder& DeviceEncoder::operator=(DeviceEncoder&& other) noexcept = default;

bool DeviceEncoder::available() const { return probe().available; }
bool DeviceEncoder::built() const { return m_impl && m_impl->built; }
const char* DeviceEncoder::last_error() const
{
    return (m_impl && !m_impl->err.empty()) ? m_impl->err.c_str() : "";
}
std::size_t DeviceEncoder::layerCount() const { return m_impl ? m_impl->layers.size() : 0; }
long long DeviceEncoder::vectorSyncCount() const { return m_impl ? m_impl->syncCount : 0; }

std::size_t DeviceEncoder::paramCount() const
{
    Impl& s = *m_impl;
    if (!s.built) { return 0; }
    const std::size_t D = s.spec.dim, T = s.spec.seqLen;
    std::size_t total = s.spec.usePos ? T * D : 0;
    for (const auto& l : s.layers) { total += l.paramCount(); }
    if (s.spec.finalNorm) { total += 2 * D; }
    return total;
}

bool DeviceEncoder::build(const Spec& spec)
{
    Impl& s = *m_impl;
    s.spec = spec;
    s.err.clear();
    s.built = false;
    s.layers.clear();
    s.hasPos = false;
    s.dirtyFinal = true;
    s.syncCount = 0;
    if (!probe().available) { return s.fail("GPU 不可用（probe().available == false）"); }
    if (spec.dim == 0 || spec.heads == 0 || spec.ffnHidden == 0 || spec.seqLen == 0 ||
        spec.layers == 0) {
        return s.fail("Spec 的 dim/heads/ffnHidden/seqLen/layers 都必须 > 0");
    }
    if (!s.bufA.resize(spec.seqLen, spec.dim) || !s.bufB.resize(spec.seqLen, spec.dim) ||
        !s.dzBuf.resize(spec.seqLen, spec.dim)) {
        return s.fail("栈缓冲分配失败");
    }
    if (spec.finalNorm) {
        if (!s.muDev.resize(spec.seqLen, 1) || !s.sigDev.resize(spec.seqLen, 1) ||
            !s.accGDev.resize(1, spec.dim) || !s.accBDev.resize(1, spec.dim)) {
            return s.fail("收尾 LN 的缓冲分配失败");
        }
        s.finalG.assign(spec.dim, 1.0f);
        s.finalB.assign(spec.dim, 0.0f);
    }
    if (spec.usePos) {
        if (!s.posDev.resize(spec.seqLen, spec.dim) || !s.posGradDev.resize(spec.seqLen, spec.dim)) {
            return s.fail("位置嵌入缓冲分配失败");
        }
    }
    DeviceTransformer::Spec ls;
    ls.dim = spec.dim;
    ls.heads = spec.heads;
    ls.ffnHidden = spec.ffnHidden;
    ls.seqLen = spec.seqLen;
    ls.eps = spec.eps;
    ls.causal = spec.causal;
    s.layers.resize(spec.layers);
    for (std::size_t i = 0; i < spec.layers; ++i) {
        if (!s.layers[i].build(ls)) {
            return s.fail(("第 " + std::to_string((long long)i) + " 层 build 失败: " +
                           s.layers[i].last_error()).c_str());
        }
    }
    s.built = true;
    return true;
}

bool DeviceEncoder::setParams(const HostParams& hp)
{
    Impl& s = *m_impl;
    if (!s.built) { return s.fail("setParams 之前要先 build"); }
    if (hp.layers.size() != s.layers.size()) {
        return s.fail("setParams：层数与 build 时的 layers 不符");
    }
    for (std::size_t i = 0; i < s.layers.size(); ++i) {
        if (!s.layers[i].setParams(hp.layers[i])) {
            return s.fail(("第 " + std::to_string((long long)i) + " 层 setParams 失败: " +
                           s.layers[i].last_error()).c_str());
        }
    }
    if (s.spec.usePos) {
        if (hp.pos == nullptr) { return s.fail("setParams：usePos=true 时必须给 pos"); }
        if (!s.posDev.upload(hp.pos)) { return s.fail("位置嵌入上传失败"); }
        s.hasPos = true;
        ++s.syncCount;
    }
    if (s.spec.finalNorm) {
        if (hp.finalGamma == nullptr || hp.finalBeta == nullptr) {
            return s.fail("setParams：finalNorm=true 时必须给 finalGamma/finalBeta");
        }
        std::memcpy(s.finalG.data(), hp.finalGamma, s.spec.dim * sizeof(float));
        std::memcpy(s.finalB.data(), hp.finalBeta, s.spec.dim * sizeof(float));
        s.dirtyFinal = true;      /* 真正的上传推迟到下一次前向/反向（A1 同款纪律） */
    }
    return true;
}

namespace {

/* 收尾 γ/β 的脏标记上传 */
bool syncFinal(DeviceEncoder::Spec& spec, GpuAct& g, GpuAct& b, std::vector<float>& gh,
               std::vector<float>& bh, bool& dirty, long long& count)
{
    if (!dirty) { return true; }
    if (!g.valid() && !g.resize(1, spec.dim)) { return false; }
    if (!b.valid() && !b.resize(1, spec.dim)) { return false; }
    if (!g.upload(gh.data()) || !b.upload(bh.data())) { return false; }
    dirty = false;
    count += 2;
    return true;
}

}  // namespace

bool DeviceEncoder::forwardTo(const GpuAct& x, GpuAct& out)
{
    Impl& s = *m_impl;
    if (!s.built) { return s.fail("forwardTo 之前要先 build"); }
    const std::size_t D = s.spec.dim, T = s.spec.seqLen;
    if (!x.valid() || x.rows() != T || x.cols() != D) {
        return s.fail("forwardTo：x 必须是 (T,D) 的 GpuAct");
    }
    if (!out.valid() && !out.resize(T, D)) { return s.fail("forwardTo：out 分配失败"); }
    if (out.rows() != T || out.cols() != D) { return s.fail("forwardTo：out 必须是 (T,D)"); }

    /* z = x (+ pos) */
    if (!s.bufA.zero() || !vec_add(x, s.bufA)) { return s.fail("forwardTo: 拷贝输入"); }
    if (s.spec.usePos) {
        if (!s.hasPos) { return s.fail("forwardTo：位置嵌入还没设置"); }
        if (!vec_add(s.posDev, s.bufA)) { return s.fail("forwardTo: 加位置嵌入"); }
    }
    /* 逐层（ping-pong） */
    GpuAct* cur = &s.bufA;
    GpuAct* nxt = &s.bufB;
    for (std::size_t i = 0; i < s.layers.size(); ++i) {
        if (!s.layers[i].forwardTo(*cur, *nxt)) {
            return s.fail(("第 " + std::to_string((long long)i) + " 层前向失败: " +
                           s.layers[i].last_error()).c_str());
        }
        std::swap(cur, nxt);
    }
    /* 收尾 LN（γ/β 常驻设备；只在变化时上传） */
    if (s.spec.finalNorm) {
        if (!syncFinal(s.spec, s.finalGDev, s.finalBDev, s.finalG, s.finalB, s.dirtyFinal,
                       s.syncCount)) {
            return s.fail("收尾 LN 的 γ/β 上传失败");
        }
        if (!out.zero() ||
            !layernorm_forward_dev(*cur, s.finalGDev, s.finalBDev, out, s.muDev, s.sigDev,
                                   s.spec.eps)) {
            return s.fail("收尾 LN 前向失败");
        }
        return true;
    }
    if (!out.zero() || !vec_add(*cur, out)) { return s.fail("forwardTo: 输出拷贝"); }
    return true;
}

bool DeviceEncoder::backwardTo(const GpuAct& dOut, GpuAct& dX)
{
    Impl& s = *m_impl;
    if (!s.built) { return s.fail("backwardTo 之前要先 build"); }
    const std::size_t D = s.spec.dim, T = s.spec.seqLen;
    if (!dOut.valid() || dOut.rows() != T || dOut.cols() != D) {
        return s.fail("backwardTo：dOut 必须是 (T,D) 的 GpuAct");
    }
    if (!dX.valid() && !dX.resize(T, D)) { return s.fail("backwardTo：dX 分配失败"); }
    if (dX.rows() != T || dX.cols() != D) { return s.fail("backwardTo：dX 必须是 (T,D)"); }
    if (!s.built || s.layers.empty()) { return s.fail("backwardTo：没有层"); }

    /* 栈的末端缓冲（最后一个块前向的输出）：
       layers 偶数时是 bufA、奇数时是 bufB（forwardTo 里的 swap 次数 = layers） */
    GpuAct* lastOut = (s.layers.size() % 2 == 0) ? &s.bufA : &s.bufB;

    /* 收尾 LN 反向：dz 从零开始累加（k_ln_bwd 是累加语义） */
    if (s.spec.finalNorm) {
        if (!syncFinal(s.spec, s.finalGDev, s.finalBDev, s.finalG, s.finalB, s.dirtyFinal,
                       s.syncCount)) {
            return s.fail("收尾 LN 的 γ/β 上传失败");
        }
        if (!s.dzBuf.zero() ||
            !layernorm_backward_dev(dOut, *lastOut, s.finalGDev, s.muDev, s.sigDev, s.dzBuf,
                                    s.accGDev, s.accBDev)) {
            return s.fail("收尾 LN 反向失败");
        }
    } else {
        if (!s.dzBuf.zero() || !vec_add(dOut, s.dzBuf)) { return s.fail("backwardTo: 拷贝 dOut"); }
    }

    /* 逐层倒序：第 0 层的输入是 (x+pos)，它的 dX 就是 dL/dpos = dL/dx */
    GpuAct* cur = &s.dzBuf;
    if (!s.bufA.zero()) { return s.fail("backwardTo: bufA 清零"); }
    GpuAct* nxt = &s.bufA;
    for (std::size_t k = s.layers.size(); k-- > 0;) {
        if (!s.layers[k].backwardTo(*cur, *nxt)) {
            return s.fail(("第 " + std::to_string((long long)k) + " 层反向失败: " +
                           s.layers[k].last_error()).c_str());
        }
        std::swap(cur, nxt);
        if (!nxt->zero()) { return s.fail("backwardTo: 中间缓冲清零"); }
    }
    /* cur 现在是第 0 层的 dX */
    if (!dX.zero() || !vec_add(*cur, dX)) { return s.fail("backwardTo: 输出拷贝"); }
    if (s.spec.usePos) {
        if (!s.posGradDev.valid() || !s.posGradDev.zero() || !vec_add(*cur, s.posGradDev)) {
            return s.fail("backwardTo: 位置梯度缓存");
        }
    }
    return true;
}

bool DeviceEncoder::trainStepDevice(const GpuAct& x, const GpuAct& dOut, float lr, float rho,
                                    float eps, float decay, bool clip)
{
    Impl& s = *m_impl;
    if (!s.built) { return s.fail("trainStepDevice 之前要先 build"); }
    GpuAct out, dx;
    if (!out.resize(s.spec.seqLen, s.spec.dim) || !dx.resize(s.spec.seqLen, s.spec.dim)) {
        return s.fail("trainStepDevice：临时缓冲");
    }
    /* 栈的前向/反向一次跑完（梯度按层落到各层的设备梯度缓冲），再逐层只做更新 */
    if (!forwardTo(x, out)) { return false; }
    if (!backwardTo(dOut, dx)) { return false; }
    for (std::size_t i = 0; i < s.layers.size(); ++i) {
        if (!s.layers[i].updateWeightsDevice(lr, rho, eps, decay, clip)) {
            return s.fail(("第 " + std::to_string((long long)i) + " 层更新失败: " +
                           s.layers[i].last_error()).c_str());
        }
    }
    return true;
}

bool DeviceEncoder::downloadPosGrad(float* dst) const
{
    Impl& s = *const_cast<Impl*>(m_impl.get());
    if (!s.built || !s.spec.usePos || dst == nullptr) { return false; }
    return s.posGradDev.download(dst);
}

bool DeviceEncoder::downloadLayerWeights(std::size_t i,
                                         DeviceTransformer::HostParams& hp) const
{
    Impl& s = *const_cast<Impl*>(m_impl.get());
    if (!s.built || i >= s.layers.size()) { return false; }
    return s.layers[i].downloadWeights(hp);
}

bool DeviceEncoder::downloadLayerGrads(std::size_t i, DeviceTransformer::HostGrads& hg) const
{
    Impl& s = *const_cast<Impl*>(m_impl.get());
    if (!s.built || i >= s.layers.size()) { return false; }
    return s.layers[i].downloadGrads(hg);
}

bool DeviceEncoder::downloadFinalGrads(float* gg, float* gb) const
{
    Impl& s = *const_cast<Impl*>(m_impl.get());
    if (!s.built || !s.spec.finalNorm) { return false; }
    if (gg != nullptr && !s.accGDev.download(gg)) { return false; }
    if (gb != nullptr && !s.accBDev.download(gb)) { return false; }
    return true;
}

}  // namespace gpu
}  // namespace RL
