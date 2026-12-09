#include "conv_resnet.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "backend.hpp"
#include "backends/simd/im2col.h"   /* im2col2dRows / col2im2d（主机侧布局搬运） */

namespace RL {
namespace gpu {

/* 一个卷积层：权重常驻设备（(O × K) 的 2-D 视图），偏置/偏置梯度在主机；
   布局搬运用的 patch 与前向缓存也在主机（原因见头文件的"不要求性能"段）。
   ⚠ 权重梯度留在**设备**梯度缓冲里（`gemm_batch_t(..., nullptr)`），由
     `downloadGrads` 一次回读 —— 与 `DeviceTransformer` 同一形态。 */
struct ConvDev
{
    GpuMatrix w;                  /* (O × K) */
    std::vector<float> b, gb;     /* 偏置 / 偏置梯度（主机，极小） */
    std::vector<float> patches;   /* (S, K)：本层**输入**的 patch（反向算 dW 用） */
    std::vector<float> pre;       /* (S, O)：卷积输出（tanh / head 之前） */
    std::vector<float> post;      /* (S, O)：tanh 之后（head 层不用） */
};

struct DeviceConvResNet::Impl
{
    Spec spec;
    std::size_t N = 0, H = 0, W = 0, inC = 0, inCh = 0, chans = 0, blocks = 0, stateDim = 0;
    std::size_t S = 0;            /* N·H·W：patch 行数 */
    std::size_t extraCount = 0;
    bool built = false;
    std::string err;

    std::vector<float> coord, extra;
    ConvDev conv1;
    std::vector<ConvDev> blk;
    ConvDev head;

    /* 前向中间量 */
    std::vector<float> img;       /* (N, inCh, H, W) */
    std::vector<float> cur;       /* (N, chans, H, W) */
    std::vector<float> postPlane; /* (N, chans, H, W) 残差用的暂存 */
    std::vector<float> outFlat;   /* (N, stateDim) */

    /* 反向中间量 */
    std::vector<float> dYbuf;     /* (N, stateDim) */
    std::vector<float> dImg;      /* (N, inCh, H, W) */
    std::vector<float> dYp;       /* (S, inC)：dY 的逐位置重排 */
    std::vector<float> dCurPatch; /* (S, chans) */
    std::vector<float> dPre;      /* (S, chans) */
    std::vector<float> dCol;      /* (S, K) */
    std::vector<float> dColT;     /* (K, S)：col2im 要的布局 */
    std::vector<float> dPlane;    /* (N, C, H, W) */
    std::vector<float> dRows;     /* (S, C) 暂存 */
    std::vector<float> dXbuf;     /* (N, stateDim) */

    std::vector<float> wbuf, gbuf;

    bool fail(const char *what)
    {
        if (err.empty()) { err = what; }
        return false;
    }
};

namespace
{
#define REQ(expr)                     \
    do {                              \
        if (!(expr)) {                \
            return s.fail(#expr);     \
        }                             \
    } while (0)

/* (N,C,H,W) 通道平面 → (S,C) 行主序（逐位置的通道向量）。
   kh=kw=1/stride=1/pad=0 的 im2col 正是这个重排，所以直接复用它（同一份下标口径）。 */
void planeToRows(const std::vector<float> &plane, std::size_t N, std::size_t C, std::size_t H,
                 std::size_t Wd, std::vector<float> &rows)
{
    const std::size_t hw = H * Wd;
    rows.assign(N * hw * C, 0.0f);
    for (std::size_t n = 0; n < N; ++n) {
        RL::simdops::im2col2dRows(plane.data() + n * C * hw, (int)C, (int)H, (int)Wd, 1, 1, 1, 0,
                                  (int)H, (int)Wd, rows.data() + n * hw * C);
    }
}

/* (S,C) → (N,C,H,W)（planeToRows 的逆） */
void rowsToPlane(const std::vector<float> &rows, std::size_t N, std::size_t C, std::size_t H,
                 std::size_t Wd, std::vector<float> &plane)
{
    const std::size_t hw = H * Wd;
    plane.assign(N * C * hw, 0.0f);
    for (std::size_t n = 0; n < N; ++n) {
        const float *r = rows.data() + n * hw * C;
        for (std::size_t pos = 0; pos < hw; ++pos) {
            for (std::size_t c = 0; c < C; ++c) {
                plane[(n * C + c) * hw + pos] = r[pos * C + c];
            }
        }
    }
}

/* 每个卷积的偏置梯度：db[o] += Σ_s dY[s][o]（主机归约，O 个数） */
void accumBias(const std::vector<float> &dOut, std::size_t S, std::size_t O,
               std::vector<float> &gb)
{
    for (std::size_t o = 0; o < O; ++o) {
        float acc = 0.0f;
        for (std::size_t r = 0; r < S; ++r) { acc += dOut[r * O + o]; }
        gb[o] += acc;
    }
}

/* (S,K) 里**第 n 个样本**的那 hw 行 → (K, hw)：col2im2d 要的正是 (K, colN)。
   ⚠ 必须**逐样本**转：把整块 (S,K) 一次转成 (K,S) 之后，样本 0/1 的数据在转置布局里
   是交错在每一行里的，用 `data() + n*K*hw` 去切片是错的（N=1 时恰好对 —— 这个坑在
   N=2 的对拍里才暴露）。 */
void transposeSample(const std::vector<float> &in, std::size_t samplesTotal, std::size_t K,
                     std::size_t n, std::size_t hw, std::vector<float> &out)
{
    (void)samplesTotal;
    out.assign(K * hw, 0.0f);
    const std::size_t base = n * hw;
    for (std::size_t pos = 0; pos < hw; ++pos) {
        for (std::size_t k = 0; k < K; ++k) { out[k * hw + pos] = in[(base + pos) * K + k]; }
    }
}
}  // namespace

DeviceConvResNet::DeviceConvResNet() : m_impl(new Impl()) {}
DeviceConvResNet::~DeviceConvResNet() = default;
DeviceConvResNet::DeviceConvResNet(DeviceConvResNet &&other) noexcept = default;
DeviceConvResNet &DeviceConvResNet::operator=(DeviceConvResNet &&other) noexcept = default;

bool DeviceConvResNet::available() const { return probe().available; }
bool DeviceConvResNet::built() const { return m_impl && m_impl->built; }
std::size_t DeviceConvResNet::stateDim() const { return m_impl ? m_impl->stateDim : 0; }
std::size_t DeviceConvResNet::inputChannels() const { return m_impl ? m_impl->inC : 0; }
std::size_t DeviceConvResNet::convInputChannels() const { return m_impl ? m_impl->inCh : 0; }
std::size_t DeviceConvResNet::chans() const { return m_impl ? m_impl->chans : 0; }
std::size_t DeviceConvResNet::blocks() const { return m_impl ? m_impl->blocks : 0; }
std::size_t DeviceConvResNet::batch() const { return m_impl ? m_impl->N : 0; }
const std::vector<float> &DeviceConvResNet::coordPlanes() const { return m_impl->coord; }
const std::vector<float> &DeviceConvResNet::extraPlanes() const { return m_impl->extra; }
const char *DeviceConvResNet::last_error() const
{
    return (m_impl && !m_impl->err.empty()) ? m_impl->err.c_str() : "";
}

std::size_t DeviceConvResNet::paramCount() const
{
    Impl &s = *m_impl;
    if (!s.built) { return 0; }
    std::size_t t = s.chans * s.inCh * 9 + s.chans;
    t += s.blocks * (s.chans * s.chans * 9 + s.chans);
    t += s.inC * s.chans + s.inC;
    return t;
}

std::size_t DeviceConvResNet::forwardMac() const
{
    Impl &s = *m_impl;
    if (!s.built) { return 0; }
    /* ⚠ 与 CPU `ConvResNet::forwardMac` 同口径：**单个样本**的 MAC（不乘 N） */
    const std::size_t cells = s.H * s.W;
    std::size_t mac = s.chans * s.inCh * 9 * cells;
    mac += s.blocks * s.chans * s.chans * 9 * cells;
    mac += s.inC * s.chans * cells;
    return mac;
}

bool DeviceConvResNet::build(const Spec &spec)
{
    Impl &s = *m_impl;
    s.spec = spec;
    s.err.clear();
    s.built = false;
    if (!probe().available) { return s.fail("GPU 不可用（probe().available == false）"); }
    if (spec.stateDim == 0 || spec.rows == 0 || spec.cols == 0 || spec.chans == 0 ||
        spec.batch == 0) {
        return s.fail("Spec 的 stateDim/rows/cols/chans/batch 都必须 > 0");
    }
    const std::size_t cells = spec.rows * spec.cols;
    if (spec.stateDim % cells != 0) {
        return s.fail("stateDim 不能被 rows*cols 整除（状态必须是平面优先的棋盘图像）");
    }
    if (!spec.extraPlanes.empty() && spec.extraPlanes.size() % cells != 0) {
        return s.fail("extraPlanes 的长度不是 rows*cols 的整数倍");
    }
    s.N = spec.batch;
    s.H = spec.rows;
    s.W = spec.cols;
    s.inC = spec.stateDim / cells;
    s.chans = spec.chans;
    s.blocks = spec.blocks;
    s.stateDim = spec.stateDim;
    s.S = s.N * s.H * s.W;
    s.extra = spec.extraPlanes;
    s.extraCount = s.extra.empty() ? 0 : (s.extra.size() / cells);
    s.coord.clear();
    if (spec.coordPlanes) {
        /* 与 `layers::makeCoordPlanes` **逐位同一公式**（行/列 ramp，归一化到 [0,1]） */
        s.coord.assign(2 * cells, 0.0f);
        const float invRows = (spec.rows > 1) ? 1.0f / (float)(spec.rows - 1) : 0.0f;
        const float invCols = (spec.cols > 1) ? 1.0f / (float)(spec.cols - 1) : 0.0f;
        for (std::size_t x = 0; x < s.H; ++x) {
            for (std::size_t y = 0; y < s.W; ++y) {
                s.coord[0 * cells + x * s.W + y] = (float)x * invRows;
                s.coord[1 * cells + x * s.W + y] = (float)y * invCols;
            }
        }
    }
    s.inCh = s.inC + s.coord.size() / cells + s.extraCount;

    /* 权重矩阵按 2-D 收缩矩阵看：(O × C·kh·kw)，展平顺序与 im2col 的行序一致 */
    const std::size_t K1 = s.inCh * 9, Kb = s.chans * 9, Kh = s.chans;
    s.blk.clear();
    s.blk.resize(s.blocks);
    s.conv1.patches.assign(s.S * K1, 0.0f);
    s.conv1.pre.assign(s.S * s.chans, 0.0f);
    s.conv1.post.assign(s.S * s.chans, 0.0f);
    s.conv1.b.assign(s.chans, 0.0f);
    s.conv1.gb.assign(s.chans, 0.0f);
    for (std::size_t i = 0; i < s.blocks; ++i) {
        ConvDev &c = s.blk[i];
        c.patches.assign(s.S * Kb, 0.0f);
        c.pre.assign(s.S * s.chans, 0.0f);
        c.post.assign(s.S * s.chans, 0.0f);
        c.b.assign(s.chans, 0.0f);
        c.gb.assign(s.chans, 0.0f);
    }
    s.head.patches.assign(s.S * Kh, 0.0f);
    s.head.pre.assign(s.S * s.inC, 0.0f);
    s.head.post.clear();
    s.head.b.assign(s.inC, 0.0f);
    s.head.gb.assign(s.inC, 0.0f);

    s.img.assign(s.N * s.inCh * s.H * s.W, 0.0f);
    s.cur.assign(s.N * s.chans * s.H * s.W, 0.0f);
    s.postPlane.assign(s.N * s.chans * s.H * s.W, 0.0f);
    s.outFlat.assign(s.N * s.stateDim, 0.0f);
    s.dYbuf.assign(s.N * s.stateDim, 0.0f);
    s.dImg.assign(s.N * s.inCh * s.H * s.W, 0.0f);
    s.dYp.assign(s.S * s.inC, 0.0f);
    s.dCurPatch.assign(s.S * s.chans, 0.0f);
    s.dXbuf.assign(s.N * s.stateDim, 0.0f);
    s.built = true;
    return true;
}

bool DeviceConvResNet::setParams(const HostParams &p)
{
    Impl &s = *m_impl;
    if (!s.built) { return s.fail("setParams 之前要先 build"); }
    if (p.tensors == nullptr) { return s.fail("setParams：tensors 为空"); }
    const std::size_t need = 2 + 2 * s.blocks + 2;
    if (p.count != need) {
        s.err = "setParams：指针表长度 " + std::to_string(p.count) + " != 2+2·blocks+2 = " +
                std::to_string(need);
        return false;
    }
    const std::size_t K1 = s.inCh * 9, Kb = s.chans * 9, Kh = s.chans;
    if (p.tensors[0] == nullptr || p.tensors[1] == nullptr) {
        return s.fail("setParams：conv1 指针为空");
    }
    if (!s.conv1.w.set(p.tensors[0], s.chans, K1)) { return s.fail("conv1.W set 失败"); }
    s.conv1.b.assign(p.tensors[1], p.tensors[1] + s.chans);
    for (std::size_t i = 0; i < s.blocks; ++i) {
        const float *w = p.tensors[2 + 2 * i], *b = p.tensors[2 + 2 * i + 1];
        if (w == nullptr || b == nullptr) { return s.fail("setParams：块参数指针为空"); }
        if (!s.blk[i].w.set(w, s.chans, Kb)) { return s.fail("块 W set 失败"); }
        s.blk[i].b.assign(b, b + s.chans);
    }
    const std::size_t hi = 2 + 2 * s.blocks;
    if (p.tensors[hi] == nullptr || p.tensors[hi + 1] == nullptr) {
        return s.fail("setParams：head 指针为空");
    }
    if (!s.head.w.set(p.tensors[hi], s.inC, Kh)) { return s.fail("head.W set 失败"); }
    s.head.b.assign(p.tensors[hi + 1], p.tensors[hi + 1] + s.inC);
    return true;
}

bool DeviceConvResNet::downloadWeights(const HostParams &p)
{
    Impl &s = *m_impl;
    if (!s.built) { return s.fail("downloadWeights 之前要先 build"); }
    if (p.tensors == nullptr || p.count != 2 + 2 * s.blocks + 2) {
        return s.fail("downloadWeights：指针表长度不对");
    }
    auto matOut = [&s](GpuMatrix &m, const float *dst, std::size_t rows, std::size_t cols) {
        if (dst == nullptr) { return true; }
        s.wbuf.assign(rows * cols, 0.0f);
        if (!m.read_weights(s.wbuf.data())) { return false; }
        std::copy(s.wbuf.begin(), s.wbuf.begin() + (long)(rows * cols), const_cast<float *>(dst));
        return true;
    };
    const std::size_t K1 = s.inCh * 9, Kb = s.chans * 9;
    if (!matOut(s.conv1.w, p.tensors[0], s.chans, K1)) { return s.fail("读 conv1.W 失败"); }
    if (p.tensors[1] != nullptr) {
        std::copy(s.conv1.b.begin(), s.conv1.b.end(), const_cast<float *>(p.tensors[1]));
    }
    for (std::size_t i = 0; i < s.blocks; ++i) {
        if (!matOut(s.blk[i].w, p.tensors[2 + 2 * i], s.chans, Kb)) {
            return s.fail("读块 W 失败");
        }
        if (p.tensors[2 + 2 * i + 1] != nullptr) {
            std::copy(s.blk[i].b.begin(), s.blk[i].b.end(),
                      const_cast<float *>(p.tensors[2 + 2 * i + 1]));
        }
    }
    const std::size_t hi = 2 + 2 * s.blocks;
    if (!matOut(s.head.w, p.tensors[hi], s.inC, s.chans)) { return s.fail("读 head.W 失败"); }
    if (p.tensors[hi + 1] != nullptr) {
        std::copy(s.head.b.begin(), s.head.b.end(), const_cast<float *>(p.tensors[hi + 1]));
    }
    return true;
}

bool DeviceConvResNet::downloadGrads(const HostGrads &g)
{
    Impl &s = *m_impl;
    if (!s.built) { return s.fail("downloadGrads 之前要先 build"); }
    if (g.tensors == nullptr || g.count != 2 + 2 * s.blocks + 2) {
        return s.fail("downloadGrads：指针表长度不对");
    }
    auto mat = [&s](GpuMatrix &m, float *dst, std::size_t rows, std::size_t cols) {
        if (dst == nullptr) { return true; }
        s.gbuf.assign(rows * cols, 0.0f);
        if (m.read_grad(s.gbuf.data())) {
            std::copy(s.gbuf.begin(), s.gbuf.begin() + (long)(rows * cols), dst);
        } else {
            std::fill(dst, dst + rows * cols, 0.0f);
        }
        return true;
    };
    const std::size_t K1 = s.inCh * 9, Kb = s.chans * 9;
    if (!mat(s.conv1.w, g.tensors[0], s.chans, K1)) { return s.fail("读 conv1.W 梯度失败"); }
    if (g.tensors[1] != nullptr) { std::copy(s.conv1.gb.begin(), s.conv1.gb.end(), g.tensors[1]); }
    for (std::size_t i = 0; i < s.blocks; ++i) {
        if (!mat(s.blk[i].w, g.tensors[2 + 2 * i], s.chans, Kb)) {
            return s.fail("读块 W 梯度失败");
        }
        if (g.tensors[2 + 2 * i + 1] != nullptr) {
            std::copy(s.blk[i].gb.begin(), s.blk[i].gb.end(), g.tensors[2 + 2 * i + 1]);
        }
    }
    const std::size_t hi = 2 + 2 * s.blocks;
    if (!mat(s.head.w, g.tensors[hi], s.inC, s.chans)) { return s.fail("读 head.W 梯度失败"); }
    if (g.tensors[hi + 1] != nullptr) {
        std::copy(s.head.gb.begin(), s.head.gb.end(), g.tensors[hi + 1]);
    }
    return true;
}

/* 状态 (N, stateDim) → 图像 (N, inCh, H, W)：输入平面 + 坐标平面 + 额外平面 */
bool DeviceConvResNet::fillImage(const float *xHost)
{
    Impl &s = *m_impl;
    const std::size_t cells = s.H * s.W;
    const std::size_t coordPlanes = s.coord.size() / cells;
    for (std::size_t n = 0; n < s.N; ++n) {
        for (std::size_t c = 0; c < s.inC; ++c) {
            std::memcpy(&s.img[(n * s.inCh + c) * cells], xHost + (n * s.inC + c) * cells,
                        cells * sizeof(float));
        }
        std::size_t base = n * s.inCh + s.inC;
        if (coordPlanes > 0) {
            std::memcpy(&s.img[base * cells], s.coord.data(), s.coord.size() * sizeof(float));
            base += coordPlanes;
        }
        if (s.extraCount > 0) {
            std::memcpy(&s.img[base * cells], s.extra.data(), s.extra.size() * sizeof(float));
        }
    }
    return true;
}

bool DeviceConvResNet::forward(const float *xHost, float *outHost)
{
    Impl &s = *m_impl;
    if (!s.built) { return s.fail("forward 之前要先 build"); }
    if (xHost == nullptr || outHost == nullptr) { return s.fail("forward 的空指针参数"); }
    REQ(fillImage(xHost));
    REQ(forwardCore());
    std::memcpy(outHost, s.outFlat.data(), s.outFlat.size() * sizeof(float));
    return true;
}

bool DeviceConvResNet::forwardCore()
{
    Impl &s = *m_impl;
    const std::size_t K1 = s.inCh * 9, Kb = s.chans * 9;
    const std::size_t hw = s.H * s.W;

    /* --- conv1: im2col(主机) → gemm(设备) → +bias → tanh(设备) --- */
    {
        ConvDev &c = s.conv1;
        for (std::size_t n = 0; n < s.N; ++n) {
            RL::simdops::im2col2dRows(s.img.data() + n * s.inCh * hw, (int)s.inCh, (int)s.H,
                                      (int)s.W, 3, 3, 1, 1, (int)s.H, (int)s.W,
                                      c.patches.data() + n * hw * K1);
        }
        std::fill(c.pre.begin(), c.pre.end(), 0.0f);
        if (!c.w.gemm_batch(c.patches.data(), s.S, c.pre.data())) {
            return s.fail("conv1 gemm_batch 失败");
        }
        for (std::size_t r = 0; r < s.S; ++r) {
            for (std::size_t o = 0; o < s.chans; ++o) { c.pre[r * s.chans + o] += c.b[o]; }
        }
        if (!c.w.tanh_forward(c.pre.data(), c.post.data(), c.pre.size())) {
            return s.fail("conv1 tanh 失败");
        }
        rowsToPlane(c.post, s.N, s.chans, s.H, s.W, s.cur);
    }

    /* --- 残差块: out = in + tanh(conv(in)) --- */
    for (std::size_t bi = 0; bi < s.blocks; ++bi) {
        ConvDev &c = s.blk[bi];
        for (std::size_t n = 0; n < s.N; ++n) {
            RL::simdops::im2col2dRows(s.cur.data() + n * s.chans * hw, (int)s.chans, (int)s.H,
                                      (int)s.W, 3, 3, 1, 1, (int)s.H, (int)s.W,
                                      c.patches.data() + n * hw * Kb);
        }
        std::fill(c.pre.begin(), c.pre.end(), 0.0f);
        if (!c.w.gemm_batch(c.patches.data(), s.S, c.pre.data())) {
            return s.fail("块 gemm_batch 失败");
        }
        for (std::size_t r = 0; r < s.S; ++r) {
            for (std::size_t o = 0; o < s.chans; ++o) { c.pre[r * s.chans + o] += c.b[o]; }
        }
        if (!c.w.tanh_forward(c.pre.data(), c.post.data(), c.pre.size())) {
            return s.fail("块 tanh 失败");
        }
        /* cur ← cur + post（post 先重排回平面布局） */
        rowsToPlane(c.post, s.N, s.chans, s.H, s.W, s.postPlane);
        for (std::size_t i = 0; i < s.cur.size(); ++i) { s.cur[i] += s.postPlane[i]; }
    }

    /* --- head: 1×1（逐位置重排）→ gemm(设备) → +bias → 展平 --- */
    {
        ConvDev &c = s.head;
        planeToRows(s.cur, s.N, s.chans, s.H, s.W, c.patches);
        std::fill(c.pre.begin(), c.pre.end(), 0.0f);
        if (!c.w.gemm_batch(c.patches.data(), s.S, c.pre.data())) {
            return s.fail("head gemm_batch 失败");
        }
        for (std::size_t r = 0; r < s.S; ++r) {
            for (std::size_t o = 0; o < s.inC; ++o) { c.pre[r * s.inC + o] += c.b[o]; }
        }
        /* (S, inC) → (N, inC, H, W) → 展平 (N, stateDim)；顺序与 CPU 一致 */
        rowsToPlane(c.pre, s.N, s.inC, s.H, s.W, s.dPlane);
        std::memcpy(s.outFlat.data(), s.dPlane.data(), s.outFlat.size() * sizeof(float));
    }
    return true;
}

bool DeviceConvResNet::backward(const float *dYHost, float *dXHost)
{
    Impl &s = *m_impl;
    if (!s.built) { return s.fail("backward 之前要先 build"); }
    if (dYHost == nullptr) { return s.fail("backward 的空指针参数"); }
    std::memcpy(s.dYbuf.data(), dYHost, s.dYbuf.size() * sizeof(float));
    if (!backwardCore()) { return false; }
    if (dXHost != nullptr) {
        std::memcpy(dXHost, s.dXbuf.data(), s.dXbuf.size() * sizeof(float));
    }
    return true;
}

bool DeviceConvResNet::backwardCore()
{
    Impl &s = *m_impl;
    const std::size_t K1 = s.inCh * 9, Kb = s.chans * 9;
    const std::size_t hw = s.H * s.W;

    /* --- dY 的平面布局 → (S,inC) 逐位置重排 ---
       ⚠ dYbuf 本身已经是**平面布局**（状态向量是平面优先的），只剩一次逐位置重排。
       早先版本在这里多做了一次 rowsToPlane（把平面当 (S,C) 再转一次），结果是一个
       "总和不变、通道被打乱"的排列 —— 由测试里「head.b 必须等于逐平面 ΣdY」抓出来的。 */
    planeToRows(s.dYbuf, s.N, s.inC, s.H, s.W, s.dYp);

    /* --- head 反向：dW = dOutᵀ·patches（设备梯度缓冲）；dcur = dOut·W --- */
    {
        ConvDev &c = s.head;
        std::fill(c.gb.begin(), c.gb.end(), 0.0f);
        /* dw=nullptr ⇒ 梯度只留在设备端（与 DeviceTransformer 同形态） */
        if (!c.w.gemm_batch_t(s.dYp.data(), s.S, c.patches.data(), nullptr)) {
            return s.fail("head gemm_batch_t 失败");
        }
        accumBias(s.dYp, s.S, s.inC, c.gb);
        std::fill(s.dCurPatch.begin(), s.dCurPatch.end(), 0.0f);
        if (!c.w.gemm_batch_x(s.dYp.data(), s.S, s.dCurPatch.data())) {
            return s.fail("head gemm_batch_x 失败");
        }
    }

    /* --- 残差块反向：dPre = tanh'(pre)⊙dcur → dW / db / dcur += convᵀ(...) --- */
    for (std::size_t ii = s.blocks; ii-- > 0;) {
        ConvDev &c = s.blk[ii];
        s.dPre.assign(s.S * s.chans, 0.0f);
        if (!c.w.tanh_backward(c.post.data(), s.dCurPatch.data(), s.dPre.data(), s.dPre.size())) {
            return s.fail("块 tanh 反向失败");
        }
        std::fill(c.gb.begin(), c.gb.end(), 0.0f);
        if (!c.w.gemm_batch_t(s.dPre.data(), s.S, c.patches.data(), nullptr)) {
            return s.fail("块 gemm_batch_t 失败");
        }
        accumBias(s.dPre, s.S, s.chans, c.gb);
        s.dCol.assign(s.S * Kb, 0.0f);
        if (!c.w.gemm_batch_x(s.dPre.data(), s.S, s.dCol.data())) {
            return s.fail("块 gemm_batch_x 失败");
        }
        /* (S,K) → 逐样本 (K,hw)，再 col2im 回平面；然后把逐位置重排加进 dCurPatch（残差直通） */
        s.dPlane.assign(s.N * s.chans * hw, 0.0f);
        for (std::size_t n = 0; n < s.N; ++n) {
            transposeSample(s.dCol, s.S, Kb, n, hw, s.dColT);
            RL::simdops::col2im2d(s.dColT.data(), (int)s.chans, (int)s.H, (int)s.W, 3, 3, 1, 1,
                                  (int)s.H, (int)s.W, s.dPlane.data() + n * s.chans * hw);
        }
        planeToRows(s.dPlane, s.N, s.chans, s.H, s.W, s.dRows);
        for (std::size_t i = 0; i < s.dCurPatch.size(); ++i) { s.dCurPatch[i] += s.dRows[i]; }
    }

    /* --- conv1 反向 --- */
    {
        ConvDev &c = s.conv1;
        s.dPre.assign(s.S * s.chans, 0.0f);
        if (!c.w.tanh_backward(c.post.data(), s.dCurPatch.data(), s.dPre.data(), s.dPre.size())) {
            return s.fail("conv1 tanh 反向失败");
        }
        std::fill(c.gb.begin(), c.gb.end(), 0.0f);
        if (!c.w.gemm_batch_t(s.dPre.data(), s.S, c.patches.data(), nullptr)) {
            return s.fail("conv1 gemm_batch_t 失败");
        }
        accumBias(s.dPre, s.S, s.chans, c.gb);
        s.dCol.assign(s.S * K1, 0.0f);
        if (!c.w.gemm_batch_x(s.dPre.data(), s.S, s.dCol.data())) {
            return s.fail("conv1 gemm_batch_x 失败");
        }
        s.dImg.assign(s.N * s.inCh * hw, 0.0f);
        for (std::size_t n = 0; n < s.N; ++n) {
            transposeSample(s.dCol, s.S, K1, n, hw, s.dColT);
            RL::simdops::col2im2d(s.dColT.data(), (int)s.inCh, (int)s.H, (int)s.W, 3, 3, 1, 1,
                                  (int)s.H, (int)s.W, s.dImg.data() + n * s.inCh * hw);
        }
        /* 只回传前 inC 个平面（坐标/额外平面没有上游梯度） */
        for (std::size_t n = 0; n < s.N; ++n) {
            for (std::size_t c2 = 0; c2 < s.inC; ++c2) {
                std::memcpy(&s.dXbuf[(n * s.inC + c2) * hw], &s.dImg[(n * s.inCh + c2) * hw],
                            hw * sizeof(float));
            }
        }
    }
    return true;
}

bool DeviceConvResNet::forwardTo(const GpuAct &x, GpuAct &out)
{
    Impl &s = *m_impl;
    if (!s.built) { return s.fail("forwardTo 之前要先 build"); }
    if (!x.valid() || x.rows() != s.N || x.cols() != s.stateDim) {
        return s.fail("forwardTo：x 必须是 (N,stateDim) 的 GpuAct");
    }
    if (!out.valid() || out.rows() != s.N || out.cols() != s.stateDim) {
        return s.fail("forwardTo：out 必须是 (N,stateDim) 的 GpuAct");
    }
    /* 回读一次做 im2col（设备侧没有 im2col 内核，见头文件） */
    std::vector<float> xh(s.N * s.stateDim, 0.0f);
    if (!x.download(xh.data())) { return s.fail("forwardTo：回读 x 失败"); }
    if (!forward(xh.data(), s.outFlat.data())) { return false; }
    return out.upload(s.outFlat.data());
}

bool DeviceConvResNet::backwardTo(const GpuAct &dY, GpuAct &dX)
{
    Impl &s = *m_impl;
    if (!s.built) { return s.fail("backwardTo 之前要先 build"); }
    if (!dY.valid() || dY.rows() != s.N || dY.cols() != s.stateDim) {
        return s.fail("backwardTo：dY 必须是 (N,stateDim) 的 GpuAct");
    }
    std::vector<float> dyh(s.N * s.stateDim, 0.0f);
    if (!dY.download(dyh.data())) { return s.fail("backwardTo：回读 dY 失败"); }
    if (!backward(dyh.data(), s.dXbuf.data())) { return false; }
    if (dX.valid()) { return dX.upload(s.dXbuf.data()); }
    return true;
}

#undef REQ

}  // namespace gpu
}  // namespace RL
