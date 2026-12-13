#ifndef RL_GPU_BACKEND_HPP
#define RL_GPU_BACKEND_HPP
/*
   ============================================================
    [2026-11] GPU 张量后端的最小骨架（OpenCL，运行时加载，可选）
   ============================================================
   定位（见 chinesechess/docs/gpu_acceleration_recommendations_2026_11.md P2）:
     * 这不是"把训练路径搬上 GPU"——那是 P1/P2 的接线工作，本轮**没有**做；
       这里交付的是**被验证过的基础件**：
         - 设备探测（opencl_dyn.hpp 运行时加载，无 SDK 依赖）
         - 权重/激活的设备驻留缓冲（GpuMatrix，权重只上传一次）
         - 两个与 RL 语义对齐的内核：GEMV（`gemv_ikkj` 的对应物）与
           批量 GEMM（`mm_ikjk` 的对应物，批量维 = 样本/token）
     * 语义与 `simdops` 一致：**累加到目标**（`+=`），不是覆盖；调用方先清零。
     * 设备不可用（无 OpenCL 运行时 / 无 GPU / kernel 编译失败）时所有入口返回
       false，调用方必须回退 CPU —— 与 `simdops` 的"不可用就返回 false"同一条纪律。
     * 线程模型：**单线程使用**（与 RL 训练路径一致）。多线程调用同一 GpuMatrix
       不在本层的承诺范围内（本工程训练路径是单线程的；测试/基准也是）。
   ============================================================
*/
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace RL {
namespace gpu {

struct DeviceInfo
{
    bool available = false;
    std::string name;      /* 设备名（如 "NVIDIA GeForce RTX 4060"） */
    std::string vendor;    /* 厂商字符串 */
    std::string version;   /* OpenCL 设备版本（如 "OpenCL 3.0 CUDA"） */
    std::uint32_t compute_units = 0;
    std::uint32_t clock_mhz = 0;
    std::uint32_t max_workgroup = 0;
    std::uint64_t global_mem = 0;   /* 显存，字节 */
    const char* error = nullptr;    /* available==false 时的原因（静态字符串） */
};

/* 探测一次并缓存（第一次调用会加载运行时、枚举设备、编译内核字符串）。 */
const DeviceInfo& probe();

/* GEMM 的 work-group 调优在个别情况下会被驱动拒绝（偶发 CL_OUT_OF_RESOURCES），
   那时会**退回** 16×16 的老组合；这个计数就是"退回了几次"，0 表示一直走的调优路径。 */
unsigned gemm_fallback_count();

/* ---- 权重上传计数器（台账 A3：把"训练循环只在开头 set 一次"变成可断言的读数）----
   `GpuMatrix::set()` 每次成功都会把主机权重整块重传到设备（一次 1710² ≈ 11.7 MB）。
   纪律是：一条训练循环只在**开头** set 一次，之后靠 `rmsprop_update` 在设备侧更新——
   否则每步多一次上传，A2 量到的"内核启动 10–19 µs"之外还要再叠一笔 100+ µs 的搬运。
   计数器而不是读代码推断：`test_rlcore_gputransformer` 的 [训练步] 节连跑两步，
   断言第二步的上传计数增量为 0（规则 7 的同类做法）。 */
std::size_t weight_upload_count();
void reset_weight_upload_count();

/* ---- 小向量上传计数器（台账 A1：γ/β 与 FFN bias 不再每次调用重传）----
   `layernorm_forward/layernorm_backward/add_bias` 的**主机指针版**每次调用都要
   `CreateBuffer + COPY_HOST_PTR` 一份 cols 个 float（1710 列 ≈ 6.8 KB，一个 TB
   每步 4 次 LN + 2 次 bias ⇒ 6 次创建+拷贝）。设备常驻版（`*_dev`）直接吃设备缓冲，
   一次都不创建；这个计数器统计"还在走主机指针老路"的次数。
   纪律与 A3 相同：一步训练的后半段应该增量 0。 */
std::size_t host_vector_upload_count();
void reset_host_vector_upload_count();

/* ---- 设备缓冲复用池的统计（诊断用；借鉴 MetaNN 的 Allocator<Device>）----
   liveBytes = 当前取自池且未归还的字节数；peakBytes = 历史峰值；
   hits/misses = 复用命中 / 真的 CreateBuffer 的次数。 */
void pool_stats(std::size_t* liveBytes, std::size_t* peakBytes, std::size_t* hits,
                std::size_t* misses);
/* ---- 调用点自检（仅调试用，生产零开销）----
   `CHESS_GPU_DEBUG=1` 时，gemm_batch_t_acc 每次调用都会把**当时的参数**与
   "输入前 kCols 列 / 结果前 kCols 列"钉在设备回读出来的快照里，
   供 probe 判定"设备看到的输入"是否等于事后回读到的输入（文档 ㉗ 的定位手段）。 */
namespace dbg {
constexpr std::size_t kCols = 28;
struct Snapshot
{
    bool valid = false;
    int M4 = 0, K4 = 0, M = 0, K = 0, KPAD = 0, S = 0, g0 = 0, g1 = 0;
    std::size_t rows = 0, cols = 0, rpad = 0, kpad = 0;
    std::vector<float> dY;   /* S × cols_pad */
    std::vector<float> X;    /* S × kCols */
    std::vector<float> dW;   /* rows × kCols */
};
std::vector<Snapshot> &gemmTLog();   /* 每次调用的现场快照（保留最近 64 次） */
std::vector<float> &gateSnap();      /* 小矩阵（门控 wg）的**整块**梯度现场快照 */
}  // namespace dbg

/* 一个驻留设备端的激活矩阵 [rows][cols]（行主序，行补齐到 64 的倍数，补齐列为 0）。
   GEMM 链的中间量放在这里：链内没有主机往返，只在链的入口 upload、出口 download。 */
class GpuAct
{
public:
    GpuAct();
    ~GpuAct();
    GpuAct(GpuAct&& other) noexcept;
    GpuAct& operator=(GpuAct&& other) noexcept;
    GpuAct(const GpuAct&) = delete;
    GpuAct& operator=(const GpuAct&) = delete;

    /* 分配 rows × ceil(cols/64)*64 的设备缓冲（**内容未定义**，通常随后 upload/zero）。 */
    bool resize(std::size_t rows, std::size_t cols);
    bool zero();                       /* 全零（含补齐列） */
    bool upload(const float* x);       /* 主机 [rows][cols] 行主序 → 设备补齐布局 */
    bool download(float* x) const;     /* 设备补齐布局 → 主机 [rows][cols] */
    bool valid() const;
    std::size_t rows() const;
    std::size_t cols() const;
    std::size_t cols_pad() const;
    const char* last_error() const;

    /* 设备缓冲句柄（仅供 RL::gpu 内部的自由算子使用，例如 attention 的小矩阵核）。
       类型是 void*：本头文件刻意不暴露 OpenCL 的类型，调用方不要把它外传。 */
    void* native_handle() const;

private:
    friend class GpuMatrix;
    struct State;
    std::unique_ptr<State> m_state;
};

/* 一个驻留设备端、行主序 float 矩阵 [m][k]（权重）。
   行会按 64/float4 对齐补零，供 batch-GEMM 的 workgroup 分块使用；
   内部缓冲常驻显存，重复 set() 相同形状时复用。 */
class GpuMatrix
{
public:
    GpuMatrix();
    ~GpuMatrix();
    GpuMatrix(GpuMatrix&& other) noexcept;
    GpuMatrix& operator=(GpuMatrix&& other) noexcept;
    GpuMatrix(const GpuMatrix&) = delete;
    GpuMatrix& operator=(const GpuMatrix&) = delete;

    /* 上传 w[m][k]（行主序）。返回 false 表示设备不可用（见 last_error()）。 */
    bool set(const float* w, std::size_t m, std::size_t k);
    bool valid() const { return m_state != nullptr; }
    std::size_t rows() const;
    std::size_t cols() const;

    /* y[i] += sum_k w[i][k] * x[k]      （对应 simdops::gemv_ikkj，累计语义） */
    bool gemv(const float* x, float* y);

    /* y[s][m] += sum_k x[s][k] * w[m][k]  （对应 simdops::mm_ikjk 的批量版；
       y 的布局是 [samples][rows] 行主序，行跨距 = rows()） */
    bool gemm_batch(const float* x, std::size_t samples, float* y);

    /* dW[m][k] += sum_s dY[s][m] * X[s][k]   （对应 simdops::mm_kikj 的批量版，
       即 FC 反向的"权重梯度累加"；dY 布局 [samples][rows]，X 布局 [samples][cols]）。
       dW == nullptr 时**不回读**（梯度留在设备端的梯度缓冲里，供 rmsprop_update 用）——
       这是 P1 接线要的形态：梯度常驻，优化器在设备侧。 */
    bool gemm_batch_t(const float* dY, std::size_t samples, const float* x, float* dW);

    /* dX[s][k] += sum_m dY[s][m] * W[m][k]   （FC 反向的"输入梯度"；dY 布局
       [samples][rows]，输出 dX 布局 [samples][cols] 行主序） */
    bool gemm_batch_x(const float* dY, std::size_t samples, float* dX);

    /* 把设备端的权重 / 梯度缓冲读回主机（行主序 [rows][cols]；内部是补齐布局）。
       梯度缓冲只有在 gemm_batch_t(..., nullptr) 之后才有意义。 */
    bool read_weights(float* w);
    bool read_grad(float* g);

    /* 设备侧 RMSProp：v = rho*v + (1-rho)*g^2；w -= lr*g/(sqrt(v)+eps)
       （与 rl/optimize.h 的 RMSProp 同一公式；v 缓冲常驻设备，首次用 v0 初始化：
       v0=0 就是标准的冷启动。验证时给一个与 |g| 同量级的 v0（例如 1e4）能让
       "g≈0 的格子符号抖动" 不再是判定噪声——这是 RMSProp 冷启动的固有现象，
       不是内核错误）。要求：先 gemm_batch_t(dY, S, X, nullptr) 写入梯度缓冲。 */
    /* 生产口径可选的 **逐张量单位范数裁剪 + 权重衰减**：
         Optimize::RMSProp(w, v, dw, lr, rho, gamma, clipGrad=true) 做的是
           dw /= ‖dw‖ + 1e-8;  v = rho·v + (1-rho)·dw²;  w = (1-gamma)·w − lr·dw/(√v + eps)
         裁剪开着时，设备上会先跑两段归约算本张量的 ‖dw‖²（pad 区是 0，不影响）。
         默认(0,false) 就是原来的裸 RMSProp，老调用点行为不变。 */
    bool rmsprop_update(float lr, float rho, float eps, float v0 = 0.0f, float decay = 0.0f,
                        bool clip = false);

    /* **辅助负载损失**的权重梯度：dW[m][k] += dz[m]·xBar[k]（累加进设备梯度缓冲）。
       `dz` 形状 (rows,1)、`xBar` 形状 (1,cols)。要在 `gemm_batch_t_acc`（覆盖语义）**之后**调。 */
    bool aux_outer_add(const GpuAct& dz, const GpuAct& xBar);

    /* 逐元素激活（设备侧，P1 层链接线用）：y = tanh(x)；dy = g·(1 - y²)（y 是 tanh 之后）。
       小数据（batch×hidden）按调用分配设备缓冲；失败返回 false。 */
    bool tanh_forward(const float* x, float* y, std::size_t n);
    bool tanh_backward(const float* y, const float* g, float* dy, std::size_t n);

    /* 平坦 softmax（与 RL::Softmax::f 同一公式：max 减除后 exp/Σ）与其反向
       （Softmax::jacobian_transpose_mul：out_i = y_i·(v_i − Σ_k y_k v_k)）。
       N 个元素按**平坦**处理（与生产实现一致；attention 的 dk² 矩阵也是平坦的）。 */
    bool softmax_forward(const float* x, float* y, std::size_t n);
    bool softmax_backward(const float* y, const float* v, float* out, std::size_t n);

    /* 行式 softmax（生产形态）：x/y/v 布局 [rows][cols]，**每行独立**归一化
       （对应逐样本的 Layer<Softmax>）。rows 个 workgroup 各处理一行，一次往返；
       比逐行调用 flat 版本少 rows 次上传/回读（probe 实测 64×8100：28 ms → 亚毫秒级）。 */
    bool softmax_rows_forward(const float* x, float* y, std::size_t rows, std::size_t cols);
    bool softmax_rows_backward(const float* y, const float* v, float* out,
                               std::size_t rows, std::size_t cols);

    /* ---- 设备常驻链（GpuAct 之间，无主机往返；语义仍是**累加**，调用方先 zero()）----
       要求：x.cols() == cols()（GEMM 的 K），y.cols() == rows()（GEMM 的 M）。
       布局由 GpuAct 统一补齐（列补齐到 64 的倍数），与权重缓冲的补齐口径一致。 */
    bool gemm_batch_acc(const GpuAct& x, GpuAct& y);          /* y += x·Wᵀ */
    /* dW = dYᵀ·X（覆盖语义）；`accumulate=true` 时改成 **+=**（多 epoch 逐批累加用）。 */
    bool gemm_batch_t_acc(const GpuAct& dY, const GpuAct& x, bool accumulate = false);
    /* 把设备梯度缓冲清零（配合 accumulate=true 使用；一次训练步开头调用一次）。 */
    bool zero_grad();
    bool gemm_batch_x_acc(const GpuAct& dY, GpuAct& dX);      /* dX += dY·W */

    /* 设备常驻逐元素激活（形状必须一致；补齐列按 0 → tanh(0)=0，不污染后续 GEMM） */
    bool tanh_act(const GpuAct& x, GpuAct& y);
    bool tanh_grad_act(const GpuAct& y, const GpuAct& g, GpuAct& dy);

    /* TanhNorm<Sigmoid>（rl/layer.h:911）的逐元素两段，与 W·x 的 GEMM 解耦：
       x 是 W·x（由 gemm_batch_acc 算）的**未缩放**结果；r = 1 - 1/outputDim。
         act: o2 = tanh(r·x)；o = sigmoid(o2 + bias)   （bias 逐列广播，长度 = x.cols()）
         grad: d1 = 1.702·o·(1-o)·e（= bias 梯度）；dL = r·(1-o2²)·d1（= 权重/输入梯度的上游）
       col_sum: acc_host[j] += Σ_r src[r][j]（bias 梯度跨样本累加，acc_host 由调用方清零） */
    bool tanhnorm_act(const GpuAct& x, const float* bias, GpuAct& o2, GpuAct& o, float r);
    bool tanhnorm_grad(const GpuAct& o2, const GpuAct& o, const GpuAct& e,
                       GpuAct& dL, GpuAct& d1, float r);
    bool col_sum(const GpuAct& src, float* acc_host);

    const char* last_error() const;

private:
    struct State;
    std::unique_ptr<State> m_state;
};

/* ---- 小矩阵算子（attention 用；输入输出都是 GpuAct，布局 [S][cols]，列补齐到 64）----
   每样本一个 N×N 切片（N = d_k，TB 专家是 114）和一个 N 维向量：
     outer      : OUT[s][i·N+j] = scale·A[s][i]·B[s][j]         （q·kᵀ、e·vᵀ）
     matvec     : OUT[s][i]     = scale·Σ_j M[s][i·N+j]·X[s][j] （z·v、dz·k）
     matvec_t   : OUT[s][j]     = scale·Σ_i M[s][i·N+j]·X[s][i] （zᵀ·e、dzᵀ·q）
     copy_cols  : DST[s][doff+c] = scale·SRC[s][soff+c]         （head 输出 ↔ 拼接缓冲）
   所有这些都只启动内核、不做主机往返；配合 softmax_rows_act 就能一整条 attention 留在设备上。 */
bool outer_device(const GpuAct& a, const GpuAct& b, GpuAct& out, float scale = 1.0f);
bool matvec_device(const GpuAct& m, const GpuAct& x, GpuAct& out, float scale = 1.0f);
bool matvec_t_device(const GpuAct& m, const GpuAct& x, GpuAct& out, float scale = 1.0f);
bool copy_cols_device(const GpuAct& src, GpuAct& dst, std::size_t soff, std::size_t doff,
                      std::size_t cols, float scale = 1.0f);

/* 设备侧行式 softmax（GpuAct 版；每行独立归一化，行内元素数 = x.cols()）。
   attention 的 z 是 d_k×d_k 的矩阵，按**整块**做 softmax（与 `RL::softmax(Tensor&)`
   同口径）⇒ 直接把 z 当成 cols = d_k² 的一行。 */
bool softmax_rows_act(const GpuAct& x, GpuAct& y);
bool softmax_rows_bwd_act(const GpuAct& y, const GpuAct& v, GpuAct& out);

/* tanh 的自由函数版（与权重无关；`GpuMatrix` 的同名成员只是转调它们）。
   y = tanh(x)；dy = g·(1 − y²)，其中 y 是 **tanh 之后**的值。 */
bool tanh_device(const GpuAct& x, GpuAct& y);
bool tanh_grad_device(const GpuAct& y, const GpuAct& g, GpuAct& dy);

/* ReLU（B6：TokenMoE 的专家激活可配）。口径与 `RL::linalg::reluTo` /
   `reluBackwardTo` 逐字相同：x > 0 才通过（0 处取 0），反向判据也用**输出** y。 */
bool relu_forward(const GpuAct& x, GpuAct& y);
bool relu_backward(const GpuAct& y, const GpuAct& g, GpuAct& dy);

/* ---- 训练用的两个小算子（PPO 的 CE 损失 + 目标降维）---- */
/* out[r] = Σ_c x[r][c]（out 形状 (rows,1)；用来把稀疏目标降成"目标行和"） */
bool row_sum(const GpuAct& x, GpuAct& out);
/* d = p·(Σ_k t[r][k]) − t。
   ⚠ 这是生产 `Loss::CrossEntropy::df`（`e = −t/p`）喂进 `Layer<Softmax>::backward`
   的雅可比转置之后**复合出来的**结果；稀疏目标时 Σ_k t < 1，不是 p − t。 */
bool ce_logit_grad(const GpuAct& p, const GpuAct& t, const GpuAct& sumT, GpuAct& d);
/* d = −t/p（生产 `CrossEntropy::df` 的逐字口径）——喂给"最后一层是 Softmax"的头，
   由那一层的雅可比转置再复合出 p·Σt − t。**不要**再传 ce_logit_grad 的复合结果。 */
bool ce_raw_grad(const GpuAct& p, const GpuAct& t, GpuAct& d);
/* out = a − b（逐元素，同形状） */
bool sub_device(const GpuAct& a, const GpuAct& b, GpuAct& out);

/* ---- MoE 辅助负载损失（Switch Transformer 的 L_aux）的梯度 ----
   与生产 `SparseMoE::addAuxGradient` 同一口径（线性门控 + Softmax）：
     pBar_i = Σ_{s: idx_s==i} gate[s][i] / S，  f_i = cnt_i / S，  dP_i = coef·E·f_i
     dz_i   = pBar_i·(dP_i − ⟨pBar, dP⟩)        （Softmax 的雅可比转置）
     wg 的梯度 += dz ⊗ xBar，其中 xBar = (Σ_s x_s)/S
   `wg` 的梯度缓冲是**累加**（要在 gemm_batch_t_acc 的覆盖语义之后调）。
   dzHost（可空）回读 dz 的 E 个数 —— 生产侧 g_bg 是主机数组。 */
bool moe_aux_grad(GpuMatrix& wg, const GpuAct& gate, const GpuAct& idx, const GpuAct& counts,
                  const GpuAct& xin, std::size_t experts, float coef, float* dzHost);

/* ---- MoE 路由与 gather/scatter（每样本一行；E 个专家、top-1）----
   与生产 `SparseMoE<Expert,E,1>` 同口径：gate = softmax(wg·x + bg)，
   argmax 并列取**第一个**（`bestV=-1, gate[i] > bestV`）。
   下标/计数一律用 **GpuAct 的 float 缓冲**（值是小整数，精确可表示），
   不引入新的缓冲类型；需要"批大小"这类控制信息时才把它们回读主机（E+S 个数，不是激活）。

   典型用法（前向）：
     gl = wg·x + bg（gemm_batch_acc + add_bias）→ ga = softmax_rows_act(gl)（cols = E）
     route(ga → idx, val) → order(idx → order, count) → slot(idx → slot)
     每个专家 e：gather(x → subX) → expert(subX → subOut) → scatter(subOut → raw, EXPERT=e)
     o = scale_rows(raw, val)
   反向：
     dgate = put_indexed(row_dot(e, raw)) → dlogit = softmax_rows_bwd_act(ga, dgate)
     ei += wgᵀ·dlogit / g_wg += dlogit·xᵀ / g_bg += Σ_row dlogit
     每个专家 e：gather(e → subGrad, rowScale=val) → expert 反向 → scatter(dX → ei) */
bool add_bias(GpuAct& x, const float* bias);
/* [A1] 设备常驻 bias 版（biasDev 形状 [1][cols]，逐行广播）；与上面同口径 */
bool add_bias_dev(GpuAct& x, const GpuAct& biasDev);
bool moe_route(const GpuAct& gate, GpuAct& idx, GpuAct& val, std::size_t experts);
bool moe_order(const GpuAct& idx, GpuAct& order, GpuAct& count);
bool moe_slot(const GpuAct& idx, GpuAct& slot);
bool moe_gather(const GpuAct& src, GpuAct& dst, const GpuAct& order, std::size_t count,
                std::size_t orderOffset, const GpuAct* rowScale = nullptr);
bool moe_scatter(const GpuAct& src, GpuAct& dst, const GpuAct& slot, const GpuAct& idx,
                 std::size_t expert, const GpuAct* rowScale = nullptr);
bool scale_rows(const GpuAct& x, const GpuAct& rowScale, GpuAct& y);
bool row_dot(const GpuAct& a, const GpuAct& b, GpuAct& out);
bool put_indexed(GpuAct& out, const GpuAct& idx, const GpuAct& vals, std::size_t experts);

/* ---- 设备侧 top-k 选择（**现有内核的组合**，没有新增内核）----
   `moe_route` 只做 top-1（argmax）。top-k 用"选一次 → 把已选列掩成大负数 → 再选"
   的循环实现，与 `layers::Moe::selectTopK` / `layers::TokenMoEFFN::selectTopK` 同口径：
     * 严格 `>`（并列取**小下标**）；
     * 第 k 实用 `gate[s] + selectBias`（loss-free 偏置）比较，但**输出的 val 是 gate 本身**
       （偏置只进选择、不进加权 —— 与 CPU 层一致）。
   每槽的内核序列（k 槽、S 行、E 列）:
     route → idx/val（route 的 val 带偏置，所以不用它）
     copy_cols(idx → idxOut 第 k 列)
     ohe = put_indexed(0, idx, 1)；val = row_dot(gate, ohe) → copy_cols 到 valOut 第 k 列
     mask = put_indexed(0, idx, 1e30)；score = sub(score, mask)   （最后一槽不做）
   ⚠ 口径边界（route 内核的既有语义，不是本函数引入的）：`moe_route` 的 argmax 初值是
     **−1.0f**，所以要求 `gate + selectBias` 每一项都 > −1。门控是 softmax 概率（∈[0,1]），
     loss-free 偏置量级 ≪ 1，实际路径满足；若将来偏置能到 −1 以下，必须换内核而不是靠
     本函数调参。
   scratch 由调用方持有（`MoETopKScratch::resize` 一次，之后每次前向复用）:
     score/mask/ohe (S,E)、idx1/val1/dot (S,1)、ones(S,1)=1、big(S,1)=1e30。
   idxOut/valOut 都是 (S,k)（cols ≥ topK，多余列不动）。 */
struct MoETopKScratch
{
    GpuAct score, mask, ohe, idx1, val1, dot, ones, big;
    bool resize(std::size_t rows, std::size_t experts);
};
bool moe_topk_device(const GpuAct& gate, const float* selectBias, std::size_t topK,
                     GpuAct& idxOut, GpuAct& valOut, MoETopKScratch& scratch);

/* ---- LayerNorm / GeLU / 逐元素相加（拼 TransformerBlock 用）----
   LayerNorm 与 `rl/transformer.hpp` 里 `TransformerBlock::forward` 的内联实现同口径：
   mu = Σx/N；var = Σ(x−mu)²/N（**有偏**）；sig = sqrt(var + 1e-9)；
   y = gamma ⊙ (x−mu)/sig + beta。mu/sig 按行缓存（[S][1]），反向直接用。
   反向：dx += gamma·inv_sig·(dNorm − mean(dNorm) − x_hat·mean(dNorm·x_hat))，
         gGamma/gBeta 跨样本累加（形状 [1][cols]，调用方清零后累加）。

   GeLU 反向 ⚠ 与生产 `Layer<Gelu>::backward` 一致：`Layer<Gelu>` 是**特化类**，它缓存
   pre-activation（`op`）并求 `Gelu::df(op)` —— 所以 `gelu_backward` 的第一个参数是
   **gelu 的输入**（W·x+b），不是 gelu 的输出。

   `eps`: sig = sqrt(var + eps)。默认 1e-9 是老棋工程 `TransformerBlock` 的内联口径
   （rlcore/src/layers/layernorm.h 的新栈用 1e-5）—— 要和 `layers::LayerNorm` 对拍就显式传。 */
bool layernorm_forward(const GpuAct& x, const float* gamma, const float* beta, GpuAct& y,
                       GpuAct& mu, GpuAct& sig, float eps = 1e-9f);
bool layernorm_backward(const GpuAct& dNorm, const GpuAct& x, const float* gamma,
                        const GpuAct& mu, const GpuAct& sig, GpuAct& dx,
                        GpuAct& gGammaAcc, GpuAct& gBetaAcc);

/* ---- [A1] 设备常驻的 γ/β 版本 ----
   与上面两个主机指针版**逐项同口径**（同一个内核、同一组参数），唯一差别是 γ/β 以
   `GpuAct` 的设备缓冲传进来（形状 [1][cols]：单行、逐行广播），不再每次
   `CreateBuffer + COPY_HOST_PTR`。`DeviceTB` 用它把 γ/β 留在显存里（主机侧仍保有
   一份权威值，优化器在主机侧更新，改动时置脏再上传一次）。 */
bool layernorm_forward_dev(const GpuAct& x, const GpuAct& gammaDev, const GpuAct& betaDev,
                           GpuAct& y, GpuAct& mu, GpuAct& sig, float eps = 1e-9f);
bool layernorm_backward_dev(const GpuAct& dNorm, const GpuAct& x, const GpuAct& gammaDev,
                            const GpuAct& mu, const GpuAct& sig, GpuAct& dx,
                            GpuAct& gGammaAcc, GpuAct& gBetaAcc);
bool gelu_forward(const GpuAct& x, GpuAct& y);
bool gelu_backward(const GpuAct& xPre, const GpuAct& g, GpuAct& dx);
bool vec_add(const GpuAct& src, GpuAct& dst);          /* dst += src（残差连接） */

/* ---- 通用 GEMM：GpuAct × GpuAct（**累加**语义，调用方先 zero() 目标）----
   给"token 级 attention"（`layers::Transformer`）用的直通算子：矩阵形状随 seq_len 变，
   不能走 `GpuMatrix`（那个是给权重用的、形状固定）。三个变体只差操作数是否转置，
   口径与 `RL::linalg` 的 gemm_nn/nt/tn 一致：
     mm_nt: C(M,N) += scale·A(M,K)·B(N,K)ᵀ   （Q·Kᵀ、dAo·Vᵀ、dS·K）
     mm_nn: C(M,N) += scale·A(M,K)·B(K,N)    （P·V）
     mm_tn: C(M,N) += scale·A(K,M)ᵀ·B(K,N)   （Pᵀ·dAo、dSᵀ·Q） */

enum class MmKind
{
    Nt = 0,   /* C = A·Bᵀ */
    Nn = 1,   /* C = A·B  */
    Tn = 2    /* C = Aᵀ·B */
};

/* 底层入口：**显式给 M/N/K**（逐头 attention 用偏移切头块时必须显式给 K，
   因为 a.cols() 是整个拼接缓冲的宽度 D，不是 d_k）。语义仍是 C += scale·op(A,B)。 */
bool mm_device(MmKind kind, const GpuAct& a, const GpuAct& b, GpuAct& c, int M, int N, int K,
               float scale = 1.0f, std::size_t aoff = 0, std::size_t boff = 0,
               std::size_t coff = 0);

/* 便捷版：K 由操作数形状推出（只在"整块"参与运算时可用，传偏移请改用 `mm_device`）。
   ⚠ 设备的 fp32 顺序累加可能被 FMA 融合 ⇒ 对拍用 1e-6 相对容差，不是逐位相等。 */
bool mm_nt_device(const GpuAct& a, const GpuAct& b, GpuAct& c, float scale = 1.0f,
                  std::size_t aoff = 0, std::size_t boff = 0, std::size_t coff = 0);
bool mm_nn_device(const GpuAct& a, const GpuAct& b, GpuAct& c, float scale = 1.0f,
                  std::size_t aoff = 0, std::size_t boff = 0, std::size_t coff = 0);
bool mm_tn_device(const GpuAct& a, const GpuAct& b, GpuAct& c, float scale = 1.0f,
                  std::size_t aoff = 0, std::size_t boff = 0, std::size_t coff = 0);

/* 因果掩码：c(r,c) = −1e30 for c > r（与 `layers::MHA::setCausal` 同口径）。
   在 scores 的 GEMM **之后**、行 softmax **之前**调用。 */
bool mask_causal_device(GpuAct& c);

/* 融合内核：`s = softmax(scale·Q_h·K_hᵀ [+ 因果掩码])`，**一次启动**。
   q/k 是拼接的 (T,D) 缓冲，头 h 的块在列 [qoff, qoff+dk) / [koff, koff+dk)；
   s 是 (T,T)，**调用前必须清零**（打分是累加语义），出口处里面是概率 p。
   与"mm_nt + mask + softmax_rows"三连相比：每个头少 2 次内核启动
   （本机实测单次启动 ~10–19 µs，所以这一步直接决定 attention 的耗时）。
   ⚠ 与 `softmax_rows_act` 是同一公式（max 减除、exp、归一），不是新的软化口径。 */
bool attn_scores_softmax_device(const GpuAct& q, const GpuAct& k, GpuAct& s, std::size_t dk,
                                float scale, bool causal, std::size_t qoff = 0,
                                std::size_t koff = 0);

}  // namespace gpu
}  // namespace RL

#endif  // RL_GPU_BACKEND_HPP
