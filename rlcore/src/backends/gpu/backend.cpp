#include "backend.hpp"
#include "opencl_dyn.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

/*
   ============================================================
    [2026-11] GPU 张量后端（OpenCL，运行时加载）的实现
   ============================================================
   设计要点（为什么长这样，见 chinesechess/docs/gpu_acceleration_recommendations_2026_11.md §3 P2）:

   1. **不依赖 OpenCL SDK/头文件**：用 `opencl_dyn.hpp` 的运行时加载层，
      构建期零依赖；设备不可用时所有入口返回 false，调用方回退 CPU。
      这对应 FluidX3D 封装里的"先探测再选设备"，但把 Khronos 头换成了本地
      的函数指针表（见 chinesechess/docs/gpu_opencl_port_feasibility_2026_11.md §2.2）。

   2. **权重驻留设备**：`GpuMatrix` 把 W 按 float4 行（K4 = ceil(K/4) 个 float4）
      补零后一次性上传；同一矩阵的后续调用只传激活（X），不再传权重。
      这是本机探针的结论：主机→设备只有 ~5.4 GB/s，权重每步重传会吃掉全部收益。

   3. **两个内核**，与 `simdops` 的语义一一对应：
        - `rl_gemv_row`: y[i] += Σ_k W[i,k]·x[k]（对应 `gemv_ikkj`，每行一个 dot）
        - `rl_gemm_batch`: Y[s,m] += Σ_k X[s,k]·W[m,k]（对应 `mm_ikjk` 的批量版；
          批量维 s = 样本/token，WG 16×16、每线程 4×4 寄存器分块）
      内核**只写有效格**；W 行 / X 行补到 64 的倍数，越界读都落在补零区里。

   4. **累加语义在主机侧对齐**：内核写的是 `Y[...] = acc`（覆盖），随后在主机把
      结果 `+=` 进调用方缓冲。这样 `simdops` 的"累加"契约不变，设备缓冲也可以
      安全复用（不会把上一次的残值加进来）。代价是一趟回读与加法（本机实测
      64×1710 的 Y 约 0.1 ms），已在注释里标明。
   ============================================================
*/

namespace RL {
namespace gpu {

using namespace ocl;

namespace {

const char* const kKernelSource = R"CLC(
/* 一行一个 work-item 的 GEMV：y[i] = sum_k W[i,k] * x[k]
   W 的行已按 K4 个 float4 补零（K4 = ceil(K/4)），x 同样补到 K4 个 float4。 */
__kernel void rl_gemv_row(__global const float4* W, __global const float4* x,
                          __global float* y, const int K4, const int M)
{
    const int i = get_global_id(0);
    if (i >= M) return;
    float4 a = (float4)(0.0f);
    for (int k = 0; k < K4; k++) a += W[i * K4 + k] * x[k];
    y[i] = a.x + a.y + a.z + a.w;
}

/* 批量 GEMM：Y[s][m] = sum_k X[s][k] * W[m][k]
   workgroup 16x16，每个线程算 4x4 个输出。
   W 的行补齐到 64 的倍数（K4 个 float4/行），X 的行同样补齐到 64 的倍数，
   于是越界读都落在补零区里，只有写回需要边界判断。 */
__kernel void rl_gemm_batch(__global const float4* W, __global const float4* X,
                            __global float* Y, const int K4, const int M, const int S)
{
    const int tx = get_local_id(0), ty = get_local_id(1);
    const int m0 = (get_group_id(0) * get_local_size(0) + tx) * 4;
    const int s0 = (get_group_id(1) * get_local_size(1) + ty) * 4;
    float4 acc[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] = (float4)(0.0f);
    /* ⚠ 行号要**夹到 S-1**：一个线程覆盖 4 行，而 S 常常不是 4 的倍数（子批更常见，如 15/20 行），
       不夹的话 s0+3 会读出缓冲末尾（越界读）。被夹出来的行只进"被守卫丢弃"的 acc，不影响结果。 */
    const int sA = min(s0 + 0, S - 1);
    const int sB = min(s0 + 1, S - 1);
    const int sC = min(s0 + 2, S - 1);
    const int sD = min(s0 + 3, S - 1);
    for (int k = 0; k < K4; k++) {
        const float4 x0 = X[sA * K4 + k];
        const float4 x1 = X[sB * K4 + k];
        const float4 x2 = X[sC * K4 + k];
        const float4 x3 = X[sD * K4 + k];
        const float4 w0 = W[(m0 + 0) * K4 + k];
        const float4 w1 = W[(m0 + 1) * K4 + k];
        const float4 w2 = W[(m0 + 2) * K4 + k];
        const float4 w3 = W[(m0 + 3) * K4 + k];
        acc[0][0] += x0 * w0; acc[0][1] += x0 * w1; acc[0][2] += x0 * w2; acc[0][3] += x0 * w3;
        acc[1][0] += x1 * w0; acc[1][1] += x1 * w1; acc[1][2] += x1 * w2; acc[1][3] += x1 * w3;
        acc[2][0] += x2 * w0; acc[2][1] += x2 * w1; acc[2][2] += x2 * w2; acc[2][3] += x2 * w3;
        acc[3][0] += x3 * w0; acc[3][1] += x3 * w1; acc[3][2] += x3 * w2; acc[3][3] += x3 * w3;
    }
    for (int i = 0; i < 4; i++) {
        const int s = s0 + i;
        if (s >= S) continue;
        for (int j = 0; j < 4; j++) {
            const int m = m0 + j;
            if (m >= M) continue;
            Y[s * M + m] = acc[i][j].x + acc[i][j].y + acc[i][j].z + acc[i][j].w;
        }
    }
}

/* 权重梯度累加（mm_kikj 的 GPU 版）：dW[m][k] = sum_s dY[s][m] * X[s][k]
   与 rl_gemm_batch 对称 —— 收缩维从 K 换成样本维 s（<=64），
   dY 的行按 rows_pad/4 个 float4 补齐（rows_pad = ceil(M/64)*64），
   X 的行按 cols_pad/4 个 float4 补齐（cols_pad = ceil(K/64)*64），
   写回**补齐布局** dW[m*KPAD + k]（KPAD = cols_pad，与权重/优化器缓冲同一套布局；
   宿主侧由 gemm_batch_t 的读回做去补齐）。越界格由 m/k 守卫。 */
__kernel void rl_gemm_batch_t(__global const float4* dY, __global const float4* X,
                              __global float* dW, const int M4, const int K4,
                              const int M, const int K, const int KPAD, const int S,
                              const int ACC)
{
    const int tx = get_local_id(0), ty = get_local_id(1);
    const int m0 = (get_group_id(0) * get_local_size(0) + tx) * 4;
    const int k0 = (get_group_id(1) * get_local_size(1) + ty) * 4;
    float acc[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;
    for (int s = 0; s < S; s++) {
        const float4 y = dY[s * M4 + (m0 >> 2)];
        const float4 x = X[s * K4 + (k0 >> 2)];
        const float yv[4] = { y.x, y.y, y.z, y.w };
        const float xv[4] = { x.x, x.y, x.z, x.w };
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                acc[i][j] += yv[i] * xv[j];
    }
    for (int i = 0; i < 4; i++) {
        const int m = m0 + i;
        if (m >= M) continue;
        for (int j = 0; j < 4; j++) {
            const int k = k0 + j;
            if (k >= K) continue;
            if (ACC != 0) { dW[m * KPAD + k] += acc[i][j]; } else { dW[m * KPAD + k] = acc[i][j]; }
        }
    }
}

/* 输入梯度（FC 反向的 dX）：dX[s][k] = sum_m dY[s][m] * W[m][k]
   dY 的行按 M4 个 float4 补齐，W 行按 K4 个 float4 补齐；
   输出 dX 写 [samples][cols] 行主序（K 未补齐；越界格由 s/k 守卫）。 */
__kernel void rl_gemm_batch_x(__global const float4* dY, __global const float4* W,
                              __global float* dX, const int M4, const int K4,
                              const int M, const int K, const int S)
{
    const int tx = get_local_id(0), ty = get_local_id(1);   /* tx -> k, ty -> s */
    const int k0 = (get_group_id(0) * get_local_size(0) + tx) * 4;
    const int s0 = (get_group_id(1) * get_local_size(1) + ty) * 4;
    float acc[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;
    const int sA = min(s0 + 0, S - 1);
    const int sB = min(s0 + 1, S - 1);
    const int sC = min(s0 + 2, S - 1);
    const int sD = min(s0 + 3, S - 1);
    for (int m4 = 0; m4 < M4; m4++) {
        const float4 y0 = dY[sA * M4 + m4];
        const float4 y1 = dY[sB * M4 + m4];
        const float4 y2 = dY[sC * M4 + m4];
        const float4 y3 = dY[sD * M4 + m4];
        const float4 w0 = W[(m4 * 4 + 0) * K4 + (k0 >> 2)];
        const float4 w1 = W[(m4 * 4 + 1) * K4 + (k0 >> 2)];
        const float4 w2 = W[(m4 * 4 + 2) * K4 + (k0 >> 2)];
        const float4 w3 = W[(m4 * 4 + 3) * K4 + (k0 >> 2)];
        acc[0][0] += y0.x*w0.x + y0.y*w1.x + y0.z*w2.x + y0.w*w3.x;
        acc[0][1] += y0.x*w0.y + y0.y*w1.y + y0.z*w2.y + y0.w*w3.y;
        acc[0][2] += y0.x*w0.z + y0.y*w1.z + y0.z*w2.z + y0.w*w3.z;
        acc[0][3] += y0.x*w0.w + y0.y*w1.w + y0.z*w2.w + y0.w*w3.w;
        acc[1][0] += y1.x*w0.x + y1.y*w1.x + y1.z*w2.x + y1.w*w3.x;
        acc[1][1] += y1.x*w0.y + y1.y*w1.y + y1.z*w2.y + y1.w*w3.y;
        acc[1][2] += y1.x*w0.z + y1.y*w1.z + y1.z*w2.z + y1.w*w3.z;
        acc[1][3] += y1.x*w0.w + y1.y*w1.w + y1.z*w2.w + y1.w*w3.w;
        acc[2][0] += y2.x*w0.x + y2.y*w1.x + y2.z*w2.x + y2.w*w3.x;
        acc[2][1] += y2.x*w0.y + y2.y*w1.y + y2.z*w2.y + y2.w*w3.y;
        acc[2][2] += y2.x*w0.z + y2.y*w1.z + y2.z*w2.z + y2.w*w3.z;
        acc[2][3] += y2.x*w0.w + y2.y*w1.w + y2.z*w2.w + y2.w*w3.w;
        acc[3][0] += y3.x*w0.x + y3.y*w1.x + y3.z*w2.x + y3.w*w3.x;
        acc[3][1] += y3.x*w0.y + y3.y*w1.y + y3.z*w2.y + y3.w*w3.y;
        acc[3][2] += y3.x*w0.z + y3.y*w1.z + y3.z*w2.z + y3.w*w3.z;
        acc[3][3] += y3.x*w0.w + y3.y*w1.w + y3.z*w2.w + y3.w*w3.w;
    }
    for (int i = 0; i < 4; i++) {
        const int s = s0 + i;
        if (s >= S) continue;
        for (int j = 0; j < 4; j++) {
            const int k = k0 + j;
            if (k >= K) continue;
            dX[s * K + k] = acc[i][j];
        }
    }
}

)CLC" R"CLC(
/* 设备侧 RMSProp（与 rl/optimize.h 同一公式）：逐元素更新**补齐布局**的
   W/G/V 缓冲：v = rho*v + (1-rho)*g^2; w -= lr*g/(sqrt(v)+eps)。 */
__kernel void rl_rmsprop(__global float* W, __global const float* G, __global float* V,
                         const float lr, const float rho, const float eps, const int N)
{
    const int i = get_global_id(0);
    if (i >= N) return;
    const float g = G[i];
    const float v = rho * V[i] + (1.0f - rho) * g * g;
    V[i] = v;
    W[i] -= lr * g / (sqrt(v) + eps);
}

)CLC" R"CLC(
/* ---- 生产口径的 RMSProp：逐张量单位范数裁剪 + 权重衰减 ----
   `Optimize::RMSProp(w, v, dw, lr, rho, gamma, clipGrad=true)` 做的是：
       dw /= ‖dw‖ + 1e-8;  v = rho*v + (1-rho)*dw²;  w = (1-gamma)*w − lr*dw/(√v + 1e-9)
   所以在设备上要先算 **每张量** 的 ‖dw‖²（两段归约），再由 rmsprop 核自己取倒数。
   裁剪关掉时 NORM2 传空（核里不解引用），公式退化成裸 RMSProp。 */

/* 一段：每个 workgroup 算一部分平方和 → PART[group] */
__kernel void rl_norm2_part(__global const float* G, __global float* PART, const int N)
{
    const int lid = get_local_id(0);
    const int L = get_local_size(0);
    const int gid = get_group_id(0);
    const int stride = L * get_num_groups(0);
    __local float red[256];
    float s = 0.0f;
    for (int i = gid * L + lid; i < N; i += stride) { s += G[i] * G[i]; }
    red[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = L / 2; st > 0; st >>= 1) {
        if (lid < st) red[lid] += red[lid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) PART[gid] = red[0];
}

/* 二段：把 G 个部分和合成一个（单 workgroup；G ≤ 256 一趟就够，否则循环） */
__kernel void rl_norm2_final(__global const float* PART, __global float* OUT, const int NG)
{
    const int lid = get_local_id(0);
    const int L = get_local_size(0);
    __local float red[256];
    float s = 0.0f;
    for (int i = lid; i < NG; i += L) s += PART[i];
    red[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = L / 2; st > 0; st >>= 1) {
        if (lid < st) red[lid] += red[lid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) OUT[0] = red[0];
}

/* 生产口径的 RMSProp：CLIP != 0 时 g *= 1/(√NORM2[0] + 1e-8) 再走公式 */
__kernel void rl_rmsprop_clip(__global float* W, __global const float* G, __global float* V,
                              const float lr, const float rho, const float eps,
                              const float decay, const int CLIP, __global const float* NORM2,
                              const int N)
{
    const int i = get_global_id(0);
    if (i >= N) return;
    float g = G[i];
    if (CLIP != 0) { g *= 1.0f / (sqrt(NORM2[0]) + 1e-8f); }
    const float v = rho * V[i] + (1.0f - rho) * g * g;
    V[i] = v;
    W[i] = (1.0f - decay) * W[i] - lr * g / (sqrt(v) + eps);
}

)CLC" R"CLC(
/* ---- MoE 辅助负载损失（Switch Transformer 的 L_aux）的梯度 ----
   与生产 `SparseMoE::addAuxGradient` 同一口径（线性门控 + Softmax）：
     pBar_i = probSum_i / S            probSum_i = Σ_{s: idx_s==i} gate[s][i]
     f_i    = cnt_i / S                dP_i = coef · E · f_i
     dz_i   = pBar_i · (dP_i − ⟨pBar, dP⟩)      （= Softmax 雅可比转置）
     g_wg  += dz ⊗ xBar                g_bg += dz                xBar = (Σ_s x_s)/S
   ⚠ 梯度是**累加**进 g_wg 的，所以要在 `gemm_batch_t_acc`（覆盖语义）之后调用。 */

/* probSum[e]（E 个）与 xBar[j] = (Σ_s x[s][j])/S（D 个）在一发里算完。
   ⚠ probSum 是**对所有样本累加该专家的门控概率**（生产 `probSumBatch[i] += gate[i]`，
   与"只累加被选中那次"不同 —— 这是 Switch 的 P_i = 平均门控概率）。
   参数 IDX 仅为接口稳定保留（辅助损失不按路由筛样本）。 */
__kernel void rl_aux_stats(__global const float* GATE, const int GSTRIDE,
                           __global const float* IDX, const int IST, const int E, const int S,
                           __global float* PROBSUM, const int PSSTR,
                           __global const float* X, const int XSTRIDE, __global float* XBAR,
                           const int D)
{
    const int gid = get_global_id(0);
    (void)IDX;
    (void)IST;
    if (gid < E) {
        float p = 0.0f;
        for (int s = 0; s < S; s++) { p += GATE[(size_t)s * GSTRIDE + gid]; }
        PROBSUM[(size_t)gid * (size_t)PSSTR] = p;
    }
    if (gid < D) {
        float x = 0.0f;
        for (int s = 0; s < S; s++) { x += X[(size_t)s * XSTRIDE + gid]; }
        XBAR[gid] = x / (float)S;
    }
}

/* dz = pBar ∘ (dP − ⟨pBar,dP⟩)；一个 workgroup 就够（E ≤ 64） */
__kernel void rl_aux_dz(__global float* DZ, const int DZSTR,
                        __global const float* PROBSUM, const int PSSTR,
                        __global const float* CNT, const int CNTSTR,
                        const int E, const int S, const float coef)
{
    const int i = get_local_id(0);
    __local float pbar[64];
    __local float red[64];
    float p = 0.0f;
    float dp = 0.0f;
    if (i < E) {
        p = PROBSUM[(size_t)i * (size_t)PSSTR] / (float)S;
        dp = coef * (float)E * (CNT[(size_t)i * (size_t)CNTSTR] / (float)S);
    }
    pbar[i] = p;
    red[i] = p * dp;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = 32; st > 0; st >>= 1) {
        if (i < st) red[i] += red[i + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float dot = red[0];
    if (i < E) { DZ[(size_t)i * (size_t)DZSTR] = pbar[i] * (dp - dot); }
}

/* g_wg[m][k] += dz[m]·xBar[k]（辅助损失的权重梯度，累加语义） */
__kernel void rl_aux_outer(__global float* GWG, const int GSTRIDE,
                           __global const float* DZ, const int DZSTR,
                           __global const float* XBAR, const int XSTRIDE,
                           const int M, const int K)
{
    const int gid = get_global_id(0);
    if (gid >= M * K) return;
    const int m = gid / K;
    const int k = gid % K;
    GWG[(size_t)m * (size_t)GSTRIDE + k] += DZ[(size_t)m * (size_t)DZSTR] * XBAR[(size_t)k * (size_t)XSTRIDE];
}

/* 逐元素激活：y = tanh(x) */
__kernel void rl_tanh(__global float* Y, __global const float* X, const int N)
{
    const int i = get_global_id(0);
    if (i >= N) return;
    Y[i] = tanh(X[i]);
}

/* tanh 的导数：dy = g * (1 - y*y)（Y 是 tanh 之后的输出） */
__kernel void rl_tanh_grad(__global float* OUT, __global const float* Y, __global const float* G, const int N)
{
    const int i = get_global_id(0);
    if (i >= N) return;
    const float y = Y[i];
    OUT[i] = G[i] * (1.0f - y * y);
}

/* 平坦 softmax 的统计量（一个 workgroup: 64 线程）：out[0] = max(x)，out[1] = Σ exp(x-max) */
__kernel void rl_softmax_stats(__global const float* X, const int N, __global float* OUT)
{
    const int lid = get_local_id(0);
    const int L = get_local_size(0);
    __local float red[64];
    float m = -INFINITY;
    for (int i = lid; i < N; i += L) m = fmax(m, X[i]);
    red[lid] = m;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = L / 2; s > 0; s >>= 1) {
        if (lid < s) red[lid] = fmax(red[lid], red[lid + s]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float mx = red[0];
    float sm = 0.0f;
    for (int i = lid; i < N; i += L) sm += exp(X[i] - mx);
    red[lid] = sm;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = L / 2; s > 0; s >>= 1) {
        if (lid < s) red[lid] += red[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) { OUT[0] = mx; OUT[1] = red[0]; }
}

__kernel void rl_softmax_apply(__global float* Y, __global const float* X, const int N,
                               __global const float* STATS)
{
    const int i = get_global_id(0);
    if (i >= N) return;
    Y[i] = exp(X[i] - STATS[0]) / STATS[1];
}

/* softmax 反向的标量：dot = Σ y·v（一个 workgroup: 64 线程） */
__kernel void rl_softmax_dot(__global const float* Y, __global const float* V, const int N,
                             __global float* OUT)
{
    const int lid = get_local_id(0);
    const int L = get_local_size(0);
    __local float red[64];
    float d = 0.0f;
    for (int i = lid; i < N; i += L) d += Y[i] * V[i];
    red[lid] = d;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = L / 2; s > 0; s >>= 1) {
        if (lid < s) red[lid] += red[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) OUT[0] = red[0];
}

__kernel void rl_softmax_bwd(__global float* OUT, __global const float* Y, __global const float* V,
                             const int N, __global const float* DOT)
{
    const int i = get_global_id(0);
    if (i >= N) return;
    OUT[i] = Y[i] * (V[i] - DOT[0]);
}

/* ===== 行式 softmax：rows 行 × cols 列，每行独立归一化（生产形态：batch × actionDim） ===== */
__kernel void rl_smax_rows_stats(__global const float* X, const int COLS, const int STRIDE,
                                 __global float* ST)
{
    const int lid = get_local_id(0);
    const int L = get_local_size(0);
    const int r = get_group_id(0);
    const size_t base = (size_t)r * (size_t)STRIDE;
    __local float red[64];
    float m = -INFINITY;
    for (int i = lid; i < COLS; i += L) m = fmax(m, X[base + i]);
    red[lid] = m;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = L / 2; s > 0; s >>= 1) {
        if (lid < s) red[lid] = fmax(red[lid], red[lid + s]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float mx = red[0];
    float sm = 0.0f;
    for (int i = lid; i < COLS; i += L) sm += exp(X[base + i] - mx);
    red[lid] = sm;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = L / 2; s > 0; s >>= 1) {
        if (lid < s) red[lid] += red[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) { ST[2 * r] = mx; ST[2 * r + 1] = red[0]; }
}

/* ⚠ 全局尺寸补到 64 后多出的 work-item 会算出 r == ROWS（越界一行），必须拦住。 */
__kernel void rl_smax_rows_apply(__global float* Y, __global const float* X, const int COLS,
                                 const int STRIDE, __global const float* ST, const int ROWS)
{
    const int gid = get_global_id(0);
    if (gid >= ROWS * COLS) return;
    const int r = gid / COLS;
    const int c = gid % COLS;
    const size_t i = (size_t)r * (size_t)STRIDE + (size_t)c;
    Y[i] = exp(X[i] - ST[2 * r]) / ST[2 * r + 1];
}

/* 每行的 dot = Σ y·v（一个 workgroup 一行，64 线程） */
__kernel void rl_smax_rows_dot(__global const float* Y, __global const float* V, const int COLS,
                               const int STRIDE, __global float* DOT)
{
    const int lid = get_local_id(0);
    const int L = get_local_size(0);
    const int r = get_group_id(0);
    const size_t base = (size_t)r * (size_t)STRIDE;
    __local float red[64];
    float d = 0.0f;
    for (int i = lid; i < COLS; i += L) d += Y[base + i] * V[base + i];
    red[lid] = d;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = L / 2; s > 0; s >>= 1) {
        if (lid < s) red[lid] += red[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) DOT[r] = red[0];
}

__kernel void rl_smax_rows_bwd(__global float* OUT, __global const float* Y, __global const float* V,
                               const int COLS, const int STRIDE, __global const float* DOT,
                               const int ROWS)
{
    const int gid = get_global_id(0);
    if (gid >= ROWS * COLS) return;
    const int r = gid / COLS;
    const int c = gid % COLS;
    const size_t i = (size_t)r * (size_t)STRIDE + (size_t)c;
    OUT[i] = Y[i] * (V[i] - DOT[r]);
}

/* ===== 设备常驻激活用的"累加式"GEMM（X/Y 都在设备上，布局补齐，行跨距可指定） =====
   Y[s*MPAD + m] += Σ_k X[s][k]·W[m][k]；X 行跨距 K4（=K 补齐后的 float4 数），
   W 行跨距 K4，Y 行跨距 MPAD（未补齐时就是 M —— 与 rl_gemm_batch 的写法仅差 MPAD）。 */
__kernel void rl_gemm_batch_acc(__global const float4* W, __global const float4* X,
                                __global float* Y, const int K4, const int M, const int S,
                                const int MPAD)
{
    const int tx = get_local_id(0), ty = get_local_id(1);
    const int m0 = (get_group_id(0) * get_local_size(0) + tx) * 4;
    const int s0 = (get_group_id(1) * get_local_size(1) + ty) * 4;
    float4 acc[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] = (float4)(0.0f);
    /* ⚠ 行号要**夹到 S-1**：一个线程覆盖 4 行，而 S 常常不是 4 的倍数（子批更常见，如 15/20 行），
       不夹的话 s0+3 会读出缓冲末尾（越界读）。被夹出来的行只进"被守卫丢弃"的 acc，不影响结果。 */
    const int sA = min(s0 + 0, S - 1);
    const int sB = min(s0 + 1, S - 1);
    const int sC = min(s0 + 2, S - 1);
    const int sD = min(s0 + 3, S - 1);
    for (int k = 0; k < K4; k++) {
        const float4 x0 = X[sA * K4 + k];
        const float4 x1 = X[sB * K4 + k];
        const float4 x2 = X[sC * K4 + k];
        const float4 x3 = X[sD * K4 + k];
        const float4 w0 = W[(m0 + 0) * K4 + k];
        const float4 w1 = W[(m0 + 1) * K4 + k];
        const float4 w2 = W[(m0 + 2) * K4 + k];
        const float4 w3 = W[(m0 + 3) * K4 + k];
        acc[0][0] += x0 * w0; acc[0][1] += x0 * w1; acc[0][2] += x0 * w2; acc[0][3] += x0 * w3;
        acc[1][0] += x1 * w0; acc[1][1] += x1 * w1; acc[1][2] += x1 * w2; acc[1][3] += x1 * w3;
        acc[2][0] += x2 * w0; acc[2][1] += x2 * w1; acc[2][2] += x2 * w2; acc[2][3] += x2 * w3;
        acc[3][0] += x3 * w0; acc[3][1] += x3 * w1; acc[3][2] += x3 * w2; acc[3][3] += x3 * w3;
    }
    for (int i = 0; i < 4; i++) {
        const int s = s0 + i;
        if (s >= S) continue;
        for (int j = 0; j < 4; j++) {
            const int m = m0 + j;
            if (m >= M) continue;
            Y[s * MPAD + m] += acc[i][j].x + acc[i][j].y + acc[i][j].z + acc[i][j].w;
        }
    }
}

/* 设备常驻输入梯度：dX[s*KPAD + k] += Σ_m dY[s][m]·W[m][k]（dY 行跨距 M4，W 行跨距 K4） */
__kernel void rl_gemm_batch_x_acc(__global const float4* dY, __global const float4* W,
                                  __global float* dX, const int M4, const int K4,
                                  const int M, const int K, const int S, const int KPAD)
{
    const int tx = get_local_id(0), ty = get_local_id(1);
    const int k0 = (get_group_id(0) * get_local_size(0) + tx) * 4;
    const int s0 = (get_group_id(1) * get_local_size(1) + ty) * 4;
    float acc[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;
    const int sA = min(s0 + 0, S - 1);
    const int sB = min(s0 + 1, S - 1);
    const int sC = min(s0 + 2, S - 1);
    const int sD = min(s0 + 3, S - 1);
    for (int m4 = 0; m4 < M4; m4++) {
        const float4 y0 = dY[sA * M4 + m4];
        const float4 y1 = dY[sB * M4 + m4];
        const float4 y2 = dY[sC * M4 + m4];
        const float4 y3 = dY[sD * M4 + m4];
        const float4 w0 = W[(m4 * 4 + 0) * K4 + (k0 >> 2)];
        const float4 w1 = W[(m4 * 4 + 1) * K4 + (k0 >> 2)];
        const float4 w2 = W[(m4 * 4 + 2) * K4 + (k0 >> 2)];
        const float4 w3 = W[(m4 * 4 + 3) * K4 + (k0 >> 2)];
        acc[0][0] += y0.x*w0.x + y0.y*w1.x + y0.z*w2.x + y0.w*w3.x;
        acc[0][1] += y0.x*w0.y + y0.y*w1.y + y0.z*w2.y + y0.w*w3.y;
        acc[0][2] += y0.x*w0.z + y0.y*w1.z + y0.z*w2.z + y0.w*w3.z;
        acc[0][3] += y0.x*w0.w + y0.y*w1.w + y0.z*w2.w + y0.w*w3.w;
        acc[1][0] += y1.x*w0.x + y1.y*w1.x + y1.z*w2.x + y1.w*w3.x;
        acc[1][1] += y1.x*w0.y + y1.y*w1.y + y1.z*w2.y + y1.w*w3.y;
        acc[1][2] += y1.x*w0.z + y1.y*w1.z + y1.z*w2.z + y1.w*w3.z;
        acc[1][3] += y1.x*w0.w + y1.y*w1.w + y1.z*w2.w + y1.w*w3.w;
        acc[2][0] += y2.x*w0.x + y2.y*w1.x + y2.z*w2.x + y2.w*w3.x;
        acc[2][1] += y2.x*w0.y + y2.y*w1.y + y2.z*w2.y + y2.w*w3.y;
        acc[2][2] += y2.x*w0.z + y2.y*w1.z + y2.z*w2.z + y2.w*w3.z;
        acc[2][3] += y2.x*w0.w + y2.y*w1.w + y2.z*w2.w + y2.w*w3.w;
        acc[3][0] += y3.x*w0.x + y3.y*w1.x + y3.z*w2.x + y3.w*w3.x;
        acc[3][1] += y3.x*w0.y + y3.y*w1.y + y3.z*w2.y + y3.w*w3.y;
        acc[3][2] += y3.x*w0.z + y3.y*w1.z + y3.z*w2.z + y3.w*w3.z;
        acc[3][3] += y3.x*w0.w + y3.y*w1.w + y3.z*w2.w + y3.w*w3.w;
    }
    for (int i = 0; i < 4; i++) {
        const int s = s0 + i;
        if (s >= S) continue;
        for (int j = 0; j < 4; j++) {
            const int k = k0 + j;
            if (k >= K) continue;
            dX[s * KPAD + k] += acc[i][j];
        }
    }
}

/* 逐元素 tanh 于设备缓冲（含补齐列：0 的 tanh 仍是 0，不污染后续 GEMM） */
__kernel void rl_tanh_into(__global float* OUT, __global const float* X, const int N)
{
    const int i = get_global_id(0);
    if (i >= N) return;
    OUT[i] = tanh(X[i]);
}

__kernel void rl_tanh_grad_into(__global float* OUT, __global const float* Y, __global const float* G,
                                const int N)
{
    const int i = get_global_id(0);
    if (i >= N) return;
    const float y = Y[i];
    OUT[i] = G[i] * (1.0f - y * y);
}

/* TanhNorm<Sigmoid>（rl/layer.h:911）的逐元素两段：
   o2 = tanh(R·x)；o = sigmoid(o2 + b)，其中 x 是 W·x 的结果（由 gemm_batch_acc 算），
   R = 1 - 1/outputDim，sigmoid 用的是仓库里的 1/(1+exp(-1.702x))。
   补齐列写 0（不污染后续 GEMM 的补零区）。 */
__kernel void rl_tanhnorm_act(__global float* O2, __global float* O, __global const float* X,
                              __global const float* B, const float R, const int COLS,
                              const int STRIDE)
{
    const int i = get_global_id(0);
    const int c = i % STRIDE;
    if (c >= COLS) { O2[i] = 0.0f; O[i] = 0.0f; return; }
    const float t = tanh(R * X[i]);
    O2[i] = t;
    O[i] = 1.0f / (1.0f + exp(-1.702f * (t + B[c])));
}

/* TanhNorm 反向的两个逐元素量：
   d1 = Sigmoid'(o)·e = 1.702·o·(1-o)·e   （这是 bias 梯度 dy）
   dL = R·tanh'(o2)·d1 = R·(1-o2²)·d1     （这是权重梯度/输入梯度的上游） */
__kernel void rl_tanhnorm_grad(__global float* DL, __global float* D1, __global const float* O2,
                               __global const float* O, __global const float* E,
                               const float R, const int COLS, const int STRIDE)
{
    const int i = get_global_id(0);
    const int c = i % STRIDE;
    if (c >= COLS) { DL[i] = 0.0f; D1[i] = 0.0f; return; }
    const float o = O[i];
    const float d1 = 1.702f * o * (1.0f - o) * E[i];
    const float t = O2[i];
    D1[i] = d1;
    DL[i] = R * (1.0f - t * t) * d1;
}

/* 列和：ACC[c] += Σ_r SRC[r*STRIDE + c]（bias 梯度按样本累加） */
__kernel void rl_col_sum(__global float* ACC, __global const float* SRC, const int ROWS,
                         const int COLS, const int STRIDE)
{
    const int c = get_global_id(0);
    if (c >= COLS) return;
    float s = 0.0f;
    for (int r = 0; r < ROWS; r++) s += SRC[r * STRIDE + c];
    ACC[c] += s;
}

/* ===== 小矩阵算子（attention：每样本一个 N×N 切片，N = d_k = 114） ===== */

)CLC" R"CLC(
/* 外积（q·kᵀ / e·vᵀ）：OUT[s][i*N+j] = SCALE·A[s][i]·B[s][j] */
__kernel void rl_small_outer(__global float* OUT, const int OSTRIDE,
                             __global const float* A, const int ASTRIDE,
                             __global const float* B, const int BSTRIDE,
                             const int N, const int S, const float SCALE)
{
    const int gid = get_global_id(0);
    const int per = N * N;
    const int s = gid / per;
    if (s >= S) return;
    const int k = gid % per;
    const int i = k / N;
    const int j = k % N;
    OUT[(size_t)s * OSTRIDE + k] = SCALE * A[(size_t)s * ASTRIDE + i] * B[(size_t)s * BSTRIDE + j];
}

/* 矩阵×向量（z·v / dz·k）：OUT[s][i] = SCALE·Σ_j M[s][i*N+j]·X[s][j] */
__kernel void rl_small_matvec(__global float* OUT, const int OSTRIDE,
                              __global const float* M, const int MSTRIDE,
                              __global const float* X, const int XSTRIDE,
                              const int N, const int S, const float SCALE)
{
    const int gid = get_global_id(0);
    const int s = gid / N;
    if (s >= S) return;
    const int i = gid % N;
    const size_t base = (size_t)s * MSTRIDE + (size_t)i * N;
    float acc = 0.0f;
    for (int j = 0; j < N; j++) acc += M[base + j] * X[(size_t)s * XSTRIDE + j];
    OUT[(size_t)s * OSTRIDE + i] = SCALE * acc;
}

/* 转置矩阵×向量（zᵀ·e / dzᵀ·q）：OUT[s][j] = SCALE·Σ_i M[s][i*N+j]·X[s][i] */
__kernel void rl_small_matvec_t(__global float* OUT, const int OSTRIDE,
                                __global const float* M, const int MSTRIDE,
                                __global const float* X, const int XSTRIDE,
                                const int N, const int S, const float SCALE)
{
    const int gid = get_global_id(0);
    const int s = gid / N;
    if (s >= S) return;
    const int j = gid % N;
    float acc = 0.0f;
    for (int i = 0; i < N; i++) {
        acc += M[(size_t)s * MSTRIDE + (size_t)i * N + j] * X[(size_t)s * XSTRIDE + i];
    }
    OUT[(size_t)s * OSTRIDE + j] = SCALE * acc;
}

/* 列搬运（head 输出 ↔ 拼接缓冲）：DST[s][DOFF+c] = SCALE·SRC[s][SOFF+c] */
__kernel void rl_copy_cols(__global float* DST, const int DSTRIDE, const int DOFF,
                           __global const float* SRC, const int SSTRIDE, const int SOFF,
                           const int COLS, const int S, const float SCALE)
{
    const int gid = get_global_id(0);
    const int s = gid / COLS;
    if (s >= S) return;
    const int c = gid % COLS;
    DST[(size_t)s * DSTRIDE + DOFF + c] = SCALE * SRC[(size_t)s * SSTRIDE + SOFF + c];
}

)CLC" R"CLC(
/* ===== MoE 路由 / gather-scatter（每样本一行；E 个专家、top-1）=====
   下标一律存成 **float**（值是小整数，精确可表示）：这样不必再引入一种"整型缓冲"
   类型，gather/scatter 在核里 `(int)` 转一下即可。 */

/* X[s][j] += B[j]（行广播加偏置：门控偏置、专家偏置共用） */
__kernel void rl_add_bias(__global float* X, const int STRIDE, __global const float* B,
                          const int COLS, const int S)
{
    const int gid = get_global_id(0);
    const int s = gid / COLS;
    if (s >= S) return;
    const int j = gid % COLS;
    X[(size_t)s * STRIDE + j] += B[j];
}

/* 路由：每样本 argmax。并列时取**第一个**（与生产 `SparseMoE::forward` 的
   `bestV = -1.0f; for i: if (gate[i] > bestV)` 同口径）；best<0 时 IDX=-1。
   ⚠ 下标/值缓冲都是 [S][1] 的 GpuAct，行跨距 = 64（补齐），必须显式传 IST，
   否则写进去的是"第 0 行的前 S 个格子"—— 这是第一次跑这个探针时路由全错的根因。 */
__kernel void rl_moe_route(__global const float* GATE, const int GSTRIDE,
                           __global float* IDX, __global float* VAL, const int IST,
                           const int E, const int S)
{
    const int s = get_global_id(0);
    if (s >= S) return;
    int best = -1;
    float bestV = -1.0f;
    for (int i = 0; i < E; i++) {
        const float v = GATE[(size_t)s * GSTRIDE + i];
        if (v > bestV) { bestV = v; best = i; }
    }
    IDX[(size_t)s * IST] = (float)best;
    VAL[(size_t)s * IST] = (best >= 0) ? bestV : 0.0f;
}

/* 专家分组表：每个专家一个 work-item，顺序扫全部样本 ⇒ ORDER[e][n] / COUNT[e]。
   刻意**不用原子**：样本在组内的顺序因此是确定的，与 CPU 参考逐项可比。 */
__kernel void rl_moe_order(__global float* ORDER, const int OSTR,
                           __global float* COUNT, const int CSTR,
                           __global const float* IDX, const int IST, const int S)
{
    const int e = get_global_id(0);
    int n = 0;
    for (int s = 0; s < S; s++) {
        if ((int)IDX[(size_t)s * IST] == e) { ORDER[(size_t)e * OSTR + n] = (float)s; n++; }
    }
    COUNT[(size_t)e * CSTR] = (float)n;
}

/* 反向映射：SLOT[s] = 样本 s 在自己专家表里的位置（-1 = 未被选中） */
__kernel void rl_moe_slot(__global float* SLOT, const int SLT,
                          __global const float* IDX, const int IST, const int S)
{
    const int s = get_global_id(0);
    if (s >= S) return;
    const int e = (int)IDX[(size_t)s * IST];
    if (e < 0) { SLOT[(size_t)s * SLT] = -1.0f; return; }
    int n = 0;
    for (int t = 0; t < s; t++) {
        if ((int)IDX[(size_t)t * IST] == e) n++;
    }
    SLOT[(size_t)s * SLT] = (float)n;
}

/* gather：DST[slot][j] = SCALE?[s]·SRC[s][j]，s = ORDER 的第 (row, slot) 项。
   SCALE 传 NULL 表示"不缩放"（OpenCL 允许空缓冲实参，只要核里不解引用）。 */
__kernel void rl_moe_gather(__global float* DST, const int DSTRIDE,
                            __global const float* SRC, const int SSTRIDE,
                            __global const float* ORDER, const int OSTR, const int ROW,
                            __global const float* SCALE, const int SCLR, const int COLS,
                            const int ROWS)
{
    const int gid = get_global_id(0);
    /* 同 rl_smax_rows_*：多出的 work-item 会算出 slot == ROWS，越界写。 */
    if (gid >= ROWS * COLS) return;
    const int slot = gid / COLS;
    const int j = gid % COLS;
    const int s = (int)ORDER[(size_t)ROW * OSTR + slot];
    float v = SRC[(size_t)s * SSTRIDE + j];
    if (SCALE != 0) { v *= SCALE[(size_t)s * SCLR]; }
    DST[(size_t)slot * DSTRIDE + j] = v;
}

/* scatter（**累加**）：只处理 IDX[s]==EXPERT 的样本；
   DST[s][j] += SCALE?[s]·SRC[SLOT[s]][j]（前向合成与反向 dX 归并共用）。 */
__kernel void rl_moe_scatter(__global float* DST, const int DSTRIDE,
                             __global const float* SRC, const int SSTRIDE,
                             __global const float* SLOT, const int SLT,
                             __global const float* IDX, const int IST,
                             __global const float* SCALE, const int SCLR, const int EXPERT,
                             const int COLS, const int S)
{
    const int gid = get_global_id(0);
    const int s = gid / COLS;
    if (s >= S) return;
    const int j = gid % COLS;
    if ((int)IDX[(size_t)s * IST] != EXPERT) return;
    const int slot = (int)SLOT[(size_t)s * SLT];
    if (slot < 0) return;
    float v = SRC[(size_t)slot * SSTRIDE + j];
    if (SCALE != 0) { v *= SCALE[(size_t)s * SCLR]; }
    DST[(size_t)s * DSTRIDE + j] += v;
}

/* 行缩放：Y[s][j] = SCL[s]·X[s][j]（前向合成 Σ gate_i·expert_out_i） */
__kernel void rl_scale_rows(__global float* Y, const int YSTRIDE,
                            __global const float* X, const int XSTRIDE,
                            __global const float* SCL, const int SCLR,
                            const int COLS, const int S)
{
    const int gid = get_global_id(0);
    const int s = gid / COLS;
    if (s >= S) return;
    const int j = gid % COLS;
    Y[(size_t)s * YSTRIDE + j] = SCL[(size_t)s * SCLR] * X[(size_t)s * XSTRIDE + j];
}

/* 行求和：OUT[r] = Σ_c X[r][c]（一个 workgroup 一行；把稀疏目标降成 Σt） */
__kernel void rl_row_sum(__global float* OUT, __global const float* X, const int COLS,
                         const int STRIDE)
{
    const int lid = get_local_id(0);
    const int L = get_local_size(0);
    const int r = get_group_id(0);
    const size_t base = (size_t)r * (size_t)STRIDE;
    __local float red[64];
    float d = 0.0f;
    for (int i = lid; i < COLS; i += L) d += X[base + i];
    red[lid] = d;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = L / 2; s > 0; s >>= 1) {
        if (lid < s) red[lid] += red[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) OUT[r] = red[0];
}

/* 交叉熵的**原始**梯度 e = −t/p（生产 `Loss::CrossEntropy::df` 的逐字口径）。
   ⚠ 这条 e 要喂给"最后一层是 Softmax"的头，由那个层的**雅可比转置**再复合一次：
       out_i = p_i(e_i − Σ_k p_k e_k) = p_i·Σ_k t_k − t_i
   所以不要把复合后的结果再喂进去（会多乘一次雅可比）。 */
__kernel void rl_ce_grad_raw(__global float* D, __global const float* P, __global const float* T,
                             const int COLS, const int STRIDE, const int ROWS)
{
    const int gid = get_global_id(0);
    if (gid >= ROWS * COLS) return;
    const int r = gid / COLS;
    const int c = gid % COLS;
    const size_t i = (size_t)r * (size_t)STRIDE + (size_t)c;
    const float t = T[i];
    D[i] = (t == 0.0f) ? 0.0f : (-t / P[i]);
}

/* 交叉熵对 **logits** 的梯度。生产口径是 `Loss::CrossEntropy::df` 给 `e = -t/p`，
   再进 `Layer<Softmax>::backward` 的雅可比转置（out_i = p_i(v_i − Σ_k p_k v_k)），
   两者复合的结果是  d[r][c] = P[r][c]·Σ_k t[r][k] − t[r][c]。
   ⚠ 注意 Σ_k t 是**目标行和**：稀疏目标（只填几个合法走法的概率）时它 <1，不是 1。
   （这一版把复合结果直接算出来，只适合"下游不再做 softmax 雅可比"的场合；
    走设备链训练时用 rl_ce_grad_raw。） */
__kernel void rl_ce_logit_grad(__global float* D, __global const float* P, __global const float* T,
                               __global const float* SUMT, const int COLS, const int STRIDE,
                               const int SUMSTR, const int ROWS)
{
    const int gid = get_global_id(0);
    if (gid >= ROWS * COLS) return;
    const int r = gid / COLS;
    const int c = gid % COLS;
    const size_t i = (size_t)r * (size_t)STRIDE + (size_t)c;
    D[i] = P[i] * SUMT[(size_t)r * (size_t)SUMSTR] - T[i];
}

/* 把缓冲清零（**在设备上**）：比"主机造一块零 + 阻塞写"快一个数量级 ——
   实测 390 次阻塞写的清零要 ~1.5 s，390 次核发射只要 ~20 ms。 */
__kernel void rl_fill_zero(__global float* OUT, const int N)
{
    const int i = get_global_id(0);
    if (i >= N) return;
    OUT[i] = 0.0f;
}

/* 逐元素相减：OUT[i] = A[i] − B[i]（两行主序、同样补零布局） */
__kernel void rl_sub_into(__global float* OUT, __global const float* A, __global const float* B,
                          const int N)
{
    const int i = get_global_id(0);
    if (i >= N) return;
    OUT[i] = A[i] - B[i];
}

/* 行点积：OUT[s] = Σ_j A[s][j]·B[s][j]（门控梯度 dL/dgate_i = e·expert_out_i） */
__kernel void rl_row_dot(__global float* OUT, const int OSTR,
                         __global const float* A, const int ASTRIDE,
                         __global const float* B, const int BSTRIDE,
                         const int COLS, const int S)
{
    const int s = get_global_id(0);
    if (s >= S) return;
    float acc = 0.0f;
    const size_t a = (size_t)s * ASTRIDE;
    const size_t b = (size_t)s * BSTRIDE;
    for (int j = 0; j < COLS; j++) { acc += A[a + j] * B[b + j]; }
    OUT[(size_t)s * OSTR] = acc;
}

/* 把逐样本值写进"被选中那一列"：OUT[s][(int)IDX[s]] = VALS[s]（其余列由调用方清零） */
__kernel void rl_put_indexed(__global float* OUT, const int OSTR,
                             __global const float* IDX, const int IST,
                             __global const float* VALS, const int VSTR,
                             const int E, const int S)
{
    const int s = get_global_id(0);
    if (s >= S) return;
    const int e = (int)IDX[(size_t)s * IST];
    if (e < 0 || e >= E) return;
    OUT[(size_t)s * OSTR + e] = VALS[(size_t)s * VSTR];
}
)CLC" R"CLC(
/* ===== LayerNorm / GeLU / 逐元素相加（拼 TransformerBlock 用） ===== */

/* LayerNorm（与 rl/transformer.hpp 里 TransformerBlock::forward 的内联实现同口径）：
   mu = Σx/N；var = Σ(x-mu)²/N（**有偏**，除以 N）；sig = sqrt(var + 1e-9)；
   o = gamma ⊙ (x-mu)/sig + beta。一个 workgroup 处理一行，顺带把 mu/sig 写出去（反向要用）。 */
__kernel void rl_ln_fwd(__global float* OUT, __global const float* X, __global const float* GAMMA,
                        __global const float* BETA, __global float* MU, __global float* SIG,
                        const int MSTRIDE, const int COLS, const int STRIDE, const float EPS)
{
    const int lid = get_local_id(0);
    const int L = get_local_size(0);
    const int r = get_group_id(0);
    const size_t base = (size_t)r * STRIDE;
    __local float red[64];
    float s = 0.0f;
    for (int i = lid; i < COLS; i += L) { s += X[base + i]; }
    red[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int q = L / 2; q > 0; q >>= 1) {
        if (lid < q) { red[lid] += red[lid + q]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float mu = red[0] / (float)COLS;
    float ss = 0.0f;
    for (int i = lid; i < COLS; i += L) {
        const float d = X[base + i] - mu;
        ss += d * d;
    }
    red[lid] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int q = L / 2; q > 0; q >>= 1) {
        if (lid < q) { red[lid] += red[lid + q]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float var = red[0] / (float)COLS;
    const float sig = sqrt(var + EPS);
    if (lid == 0) {
        MU[(size_t)r * MSTRIDE] = mu;
        SIG[(size_t)r * MSTRIDE] = sig;
    }
    const float inv = 1.0f / sig;
    for (int i = lid; i < COLS; i += L) {
        OUT[base + i] = GAMMA[i] * (X[base + i] - mu) * inv + BETA[i];
    }
    /* 补齐列写 0：后面会被 GEMM 以 0 权重读到，留着残值不安全 */
    for (int i = COLS + lid; i < STRIDE; i += L) { OUT[base + i] = 0.0f; }
}

/* LayerNorm 反向的两条行和：ST[r][0] = Σ dNorm，ST[r][1] = Σ dNorm·x_hat */
__kernel void rl_ln_stats(__global float* ST, __global const float* DNORM,
                          __global const float* X, __global const float* MU,
                          __global const float* SIG, const int MSTRIDE, const int SST,
                          const int COLS, const int STRIDE)
{
    const int lid = get_local_id(0);
    const int L = get_local_size(0);
    const int r = get_group_id(0);
    const size_t base = (size_t)r * STRIDE;
    const float mu = MU[(size_t)r * MSTRIDE];
    const float inv = 1.0f / SIG[(size_t)r * MSTRIDE];
    __local float r1[64];
    __local float r2[64];
    float s1 = 0.0f, s2 = 0.0f;
    float k1 = 0.0f, k2 = 0.0f;   /* Kahan 补偿（这两个和随后要减掉均值，噪声会被放大） */
    for (int i = lid; i < COLS; i += L) {
        const float xh = (X[base + i] - mu) * inv;
        {
            const float y = DNORM[base + i] - k1;
            const float t = s1 + y;
            k1 = (t - s1) - y;
            s1 = t;
        }
        {
            const float y = DNORM[base + i] * xh - k2;
            const float t = s2 + y;
            k2 = (t - s2) - y;
            s2 = t;
        }
    }
    r1[lid] = s1;
    r2[lid] = s2;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int q = L / 2; q > 0; q >>= 1) {
        if (lid < q) { r1[lid] += r1[lid + q]; r2[lid] += r2[lid + q]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        ST[(size_t)r * SST + 0] = r1[0];
        ST[(size_t)r * SST + 1] = r2[0];
    }
}

/* LayerNorm 反向的输入梯度（**累加**；与生产同式：
   dx += gamma·inv_sig·(dNorm − mean(dNorm) − x_hat·mean(dNorm·x_hat))） */
__kernel void rl_ln_bwd(__global float* DX, __global const float* DNORM, __global const float* X,
                        __global const float* GAMMA, __global const float* MU,
                        __global const float* SIG, __global const float* ST,
                        const int MSTRIDE, const int SST, const int COLS, const int STRIDE,
                        const int S)
{
    const int gid = get_global_id(0);
    const int r = gid / COLS;
    if (r >= S) return;
    const int i = gid % COLS;
    const size_t base = (size_t)r * STRIDE;
    const float mu = MU[(size_t)r * MSTRIDE];
    const float inv = 1.0f / SIG[(size_t)r * MSTRIDE];
    const float mean_dy = ST[(size_t)r * SST + 0] / (float)COLS;
    const float mean_dy_xh = ST[(size_t)r * SST + 1] / (float)COLS;
    const float xh = (X[base + i] - mu) * inv;
    DX[base + i] += GAMMA[i] * inv * (DNORM[base + i] - mean_dy - xh * mean_dy_xh);
}

/* LayerNorm 的 gamma/beta 梯度（跨样本累加）：一个线程管一列，SUM over rows。
   ⚠ 用 **Kahan 补偿求和**：这两个梯度是"几十项相消后剩下 ~4e-5"的量，
   朴素的 fp32 累加会让末位噪声涨到 1e-6 量级（相对 5e-2），表现为"同一输入重复跑
   结果不逐位相同"。Kahan 只多两次浮点运算，却把这部分噪声压到接近机器精度。 */
__kernel void rl_ln_wgrad(__global float* GGAM, __global float* GBETA,
                          __global const float* DNORM, __global const float* X,
                          __global const float* MU, __global const float* SIG,
                          const int MSTRIDE, const int COLS, const int STRIDE, const int S)
{
    const int c = get_global_id(0);
    if (c >= COLS) return;
    float sg = 0.0f, sb = 0.0f;      /* 累加和 */
    float cg = 0.0f, cb = 0.0f;      /* 补偿项（Neumaier） */
    for (int r = 0; r < S; r++) {
        const size_t base = (size_t)r * STRIDE;
        const float inv = 1.0f / SIG[(size_t)r * MSTRIDE];
        const float xh = (X[base + c] - MU[(size_t)r * MSTRIDE]) * inv;
        {
            const float y = DNORM[base + c] * xh;
            const float tt = sg + y;
            cg += (fabs(sg) >= fabs(y)) ? ((sg - tt) + y) : ((y - tt) + sg);
            sg = tt;
        }
        {
            const float y = DNORM[base + c];
            const float tt = sb + y;
            cb += (fabs(sb) >= fabs(y)) ? ((sb - tt) + y) : ((y - tt) + sb);
            sb = tt;
        }
    }
    GGAM[c] += sg + cg;
    GBETA[c] += sb + cb;
}

/* GeLU（tanh 近似，常数与 rl/activate.h 的 Gelu 逐位一致） */
__kernel void rl_gelu_fwd(__global float* OUT, __global const float* X, const int N)
{
    const int i = get_global_id(0);
    if (i >= N) return;
    const float x = X[i];
    const float t = tanh(0.79788456080287f * (x + 0.044715f * x * x * x));
    OUT[i] = 0.5f * x * (1.0f + t);
}

/* GeLU 反向。⚠ 与生产 `Layer<Gelu>::backward` 同口径：`Layer<Gelu>` 是**特化类**
   （rl/layer.h:404），它把 pre-activation 缓存在 `op` 里，反向导数是 `Gelu::df(op)`
   —— 也就是对**激活前**的输入求导（不是通用模板里的 `Fn::df(o)`）。
   所以这里的 X 参数传的是 **gelu 的输入**（W·x+b），不是 gelu 的输出。 */
__kernel void rl_gelu_bwd(__global float* OUT, __global const float* X, __global const float* G,
                          const int N)
{
    const int i = get_global_id(0);
    if (i >= N) return;
    const float y = X[i];
    const float t = tanh(0.79788456080287f * (y + 0.044715f * y * y * y));
    const float d = 0.5f * (1.0f + t +
                            y * (0.79788456080287f * (1.0f + 3.0f * 0.044715f * y * y) * (1.0f - t * t)));
    OUT[i] = d * G[i];
}

/* 逐元素累加：DST += SRC（残差连接与"把上游梯度拷进累加缓冲"共用） */
__kernel void rl_vec_add(__global float* DST, __global const float* SRC, const int N)
{
    const int i = get_global_id(0);
    if (i >= N) return;
    DST[i] += SRC[i];
}

/* ReLU 与其反向（B6：TokenMoE 的专家激活可配）。
   口径与 `RL::linalg::reluTo` / `reluBackwardTo` 逐字相同：x > 0 才通过（0 处取 0），
   反向判据也用**输出** y（与 CPU 的 `Relu::applyBackward` 读 m_y 同源）。 */
__kernel void rl_relu_fwd(__global float* OUT, __global const float* X, const int N)
{
    const int i = get_global_id(0);
    if (i >= N) return;
    OUT[i] = (X[i] > 0.0f) ? X[i] : 0.0f;
}

__kernel void rl_relu_bwd(__global float* OUT, __global const float* Y, __global const float* G,
                          const int N)
{
    const int i = get_global_id(0);
    if (i >= N) return;
    OUT[i] = (Y[i] > 0.0f) ? G[i] : 0.0f;
}
)CLC" R"CLC(
/* ===== 通用 GEMM：GpuAct × GpuAct（token 级 attention 直通 `layers::Transformer`）=====
   A/B/C 都是 GpuAct 的补齐布局（行跨距 = cols_pad，补齐列内容未定义）。
   累加语义 C += SCALE·op(A,B)；只按**逻辑列** K 累加，所以 A/B 的补齐列不参与，
   C 的补齐列也不写（调用方保持为 0）。
   一个 workitem 一个输出点：T×T / T×dk 这类小矩阵够用；大矩阵走 GpuMatrix 的分块版本。
   ⚠ fp32 顺序累加，与 CPU `matmulAcc` 的 k 升序累加**同序**但可能被 FMA 融合，
   所以对拍用 1e-6 相对容差（不是逐位相等）。 */

/* C(M,N) += SCALE·A(M,K)·B(N,K)ᵀ   （Q·Kᵀ、dAo·Vᵀ、dS·K）
   AOFF/BOFF/COFF 是**元素偏移**：让调用方直接指向拼接缓冲里的"头块"（列偏移）
   或行块（行偏移 ×行跨距），于是逐头 attention 完全不需要 copy_cols。 */
__kernel void rl_mm_nt(__global float* C, __global const float* A, __global const float* B,
                       const int M, const int N, const int K,
                       const int ASTR, const int BSTR, const int CSTR, const float SCALE,
                       const int AOFF, const int BOFF, const int COFF)
{
    const int m = (int)get_global_id(0);
    const int n = (int)get_global_id(1);
    if (m >= M || n >= N) return;
    __global const float* a = A + AOFF + (size_t)m * ASTR;
    __global const float* b = B + BOFF + (size_t)n * BSTR;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) { acc += a[k] * b[k]; }
    C[COFF + (size_t)m * CSTR + n] += SCALE * acc;
}

/* C(M,N) += SCALE·A(M,K)·B(K,N)   （P·V） */
__kernel void rl_mm_nn(__global float* C, __global const float* A, __global const float* B,
                       const int M, const int N, const int K,
                       const int ASTR, const int BSTR, const int CSTR, const float SCALE,
                       const int AOFF, const int BOFF, const int COFF)
{
    const int m = (int)get_global_id(0);
    const int n = (int)get_global_id(1);
    if (m >= M || n >= N) return;
    __global const float* a = A + AOFF + (size_t)m * ASTR;
    __global const float* b = B + BOFF;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) { acc += a[k] * b[(size_t)k * BSTR + n]; }
    C[COFF + (size_t)m * CSTR + n] += SCALE * acc;
}

/* C(M,N) += SCALE·A(K,M)ᵀ·B(K,N)   （Pᵀ·dAo、dSᵀ·Q） */
__kernel void rl_mm_tn(__global float* C, __global const float* A, __global const float* B,
                       const int M, const int N, const int K,
                       const int ASTR, const int BSTR, const int CSTR, const float SCALE,
                       const int AOFF, const int BOFF, const int COFF)
{
    const int m = (int)get_global_id(0);
    const int n = (int)get_global_id(1);
    if (m >= M || n >= N) return;
    const __global float* a0 = A + AOFF + m;
    const __global float* b0 = B + BOFF + n;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) { acc += a0[(size_t)k * ASTR] * b0[(size_t)k * BSTR]; }
    C[COFF + (size_t)m * CSTR + n] += SCALE * acc;
}

/* 因果掩码：C(r,c) = −1e30 for c > r（与 `layers::MHA` 的 `setCausal` 同口径，
   软化后这些位置严格为 0，所以反向不需要额外处理） */
__kernel void rl_mask_causal(__global float* C, const int M, const int N, const int CSTR)
{
    const int m = (int)get_global_id(0);
    const int n = (int)get_global_id(1);
    if (m >= M || n >= N) return;
    if (n > m) { C[(size_t)m * CSTR + n] = -1e30f; }
}

/* 融合内核：scores = SCALE·Q_h·K_hᵀ →（可选）因果掩码 → **行 softmax**，一次启动。
   每行一个 workgroup（local size 64），Q/K 是拼接的 (T,D) 缓冲，头 h 的块在列
   [OFF, OFF+DK)。S 必须**先清零**（打分是累加语义，与 mm_nt 一致），
   出口处 S 里放的就是概率 p（因此前向/反向都不需要单独的打分缓冲与 softmax 调用）。
   与分开做三件事相比：每个头少 2 次内核启动。 */
__kernel void rl_attn_sm(__global float* S, __global const float* Q, __global const float* K,
                         const int T, const int DK, const int QSTR, const int KSTR,
                         const int SSTR, const int QOFF, const int KOFF,
                         const float SCALE, const int CAUSAL)
{
    const int r = get_group_id(0);
    const int lid = get_local_id(0);
    const int L = get_local_size(0);
    __local float red[64];
    __global const float* qrow = Q + QOFF + (size_t)r * QSTR;
    __global float* srow = S + (size_t)r * SSTR;
    for (int n = lid; n < T; n += L) {
        __global const float* krow = K + KOFF + (size_t)n * KSTR;
        float acc = 0.0f;
        for (int d = 0; d < DK; ++d) { acc += qrow[d] * krow[d]; }
        srow[n] += SCALE * acc;
    }
    barrier(CLK_GLOBAL_MEM_FENCE);
    if (CAUSAL) {
        for (int n = lid; n < T; n += L) {
            if (n > r) { srow[n] = -1e30f; }
        }
        barrier(CLK_GLOBAL_MEM_FENCE);
    }
    float mx = -1e30f;
    for (int n = lid; n < T; n += L) { mx = fmax(mx, srow[n]); }
    red[lid] = mx;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int q = L / 2; q > 0; q >>= 1) {
        if (lid < q) { red[lid] = fmax(red[lid], red[lid + q]); }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float m = red[0];
    float s = 0.0f;
    for (int n = lid; n < T; n += L) {
        const float e = exp(srow[n] - m);
        srow[n] = e;
        s += e;
    }
    red[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int q = L / 2; q > 0; q >>= 1) {
        if (lid < q) { red[lid] += red[lid + q]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float inv = 1.0f / red[0];
    for (int n = lid; n < T; n += L) { srow[n] *= inv; }
}
)CLC";

struct Ctx
{
    bool tried = false;
    bool ok = false;
    std::string error;
    DeviceInfo info;

    cl_platform_id platform = nullptr;
    cl_device_id device = nullptr;
    cl_context context = nullptr;
    cl_command_queue queue = nullptr;
    cl_program program = nullptr;
    cl_kernel k_gemv = nullptr;
    cl_kernel k_gemm = nullptr;
    cl_kernel k_gemmt = nullptr;
    cl_kernel k_gemmx = nullptr;
    cl_kernel k_rmsprop = nullptr;
    cl_kernel k_norm2_part = nullptr;
    cl_kernel k_norm2_final = nullptr;
    cl_kernel k_rmsprop_clip = nullptr;
    cl_kernel k_aux_stats = nullptr;
    cl_kernel k_aux_dz = nullptr;
    cl_kernel k_aux_outer = nullptr;
    cl_kernel k_tanh = nullptr;
    cl_kernel k_tanhg = nullptr;
    cl_kernel k_smax_stats = nullptr;
    cl_kernel k_smax_apply = nullptr;
    cl_kernel k_smax_dot = nullptr;
    cl_kernel k_smax_bwd = nullptr;
    cl_kernel k_smax_rows_stats = nullptr;
    cl_kernel k_smax_rows_apply = nullptr;
    cl_kernel k_smax_rows_dot = nullptr;
    cl_kernel k_smax_rows_bwd = nullptr;
    cl_kernel k_gemm_acc = nullptr;
    cl_kernel k_tn_act = nullptr;
    cl_kernel k_tn_grad = nullptr;
    cl_kernel k_col_sum = nullptr;
    cl_kernel k_gemmx_acc = nullptr;
    cl_kernel k_tanh_into = nullptr;
    cl_kernel k_tanhg_into = nullptr;
    cl_kernel k_small_outer = nullptr;
    cl_kernel k_small_matvec = nullptr;
    cl_kernel k_small_matvec_t = nullptr;
    cl_kernel k_copy_cols = nullptr;
    cl_kernel k_add_bias = nullptr;
    cl_kernel k_moe_route = nullptr;
    cl_kernel k_moe_order = nullptr;
    cl_kernel k_moe_slot = nullptr;
    cl_kernel k_moe_gather = nullptr;
    cl_kernel k_moe_scatter = nullptr;
    cl_kernel k_scale_rows = nullptr;
    cl_kernel k_row_dot = nullptr;
    cl_kernel k_row_sum = nullptr;
    cl_kernel k_ce_grad = nullptr;
    cl_kernel k_ce_raw = nullptr;
    cl_kernel k_sub = nullptr;
    cl_kernel k_zero = nullptr;
    cl_kernel k_put_indexed = nullptr;
    cl_kernel k_ln_fwd = nullptr;
    cl_kernel k_ln_stats = nullptr;
    cl_kernel k_ln_bwd = nullptr;
    cl_kernel k_ln_wgrad = nullptr;
    cl_kernel k_gelu_fwd = nullptr;
    cl_kernel k_gelu_bwd = nullptr;
    cl_kernel k_relu_fwd = nullptr;
    cl_kernel k_relu_bwd = nullptr;
    cl_kernel k_vec_add = nullptr;
    cl_kernel k_mm_nt = nullptr;
    cl_kernel k_mm_nn = nullptr;
    cl_kernel k_mm_tn = nullptr;
    cl_kernel k_mask_causal = nullptr;
    cl_kernel k_attn_sm = nullptr;
    cl_mem scratch = nullptr;          /* 复用小缓冲（softmax 的行统计/点积等） */
    std::size_t scratch_cap = 0;
    /* RMSProp 的逐张量范数归约：部分和缓冲 + 最终范数²（1 个 float） */
    cl_mem norm_parts = nullptr;
    std::size_t norm_parts_cap = 0;
    cl_mem norm_one = nullptr;
};

Ctx& ctx()
{
    static Ctx c;
    return c;
}

std::string query_string(PFN_clGetDeviceInfo get, cl_device_id d, cl_uint name)
{
    std::size_t n = 0;
    if (get(d, name, 0, nullptr, &n) != CL_SUCCESS || n == 0) { return std::string(); }
    std::string s(n, '\0');
    if (get(d, name, n, &s[0], nullptr) != CL_SUCCESS) { return std::string(); }
    while (!s.empty() && (s.back() == '\0' || s.back() == ' ')) { s.pop_back(); }
    return s;
}

bool init_ctx(Ctx& c)
{
    if (c.tried) { return c.ok; }
    c.tried = true;

    Api& a = api();
    if (!a.ok()) {
        c.error = "OpenCL 运行时不可用（找不到 OpenCL.dll / libOpenCL.so）";
        return false;
    }
    cl_uint np = 0;
    if (a.GetPlatformIDs(0, nullptr, &np) != CL_SUCCESS || np == 0) {
        c.error = "没有 OpenCL 平台（驱动未安装？）";
        return false;
    }
    std::vector<cl_platform_id> plats(np, nullptr);
    a.GetPlatformIDs(np, plats.data(), nullptr);

    cl_device_id dev = nullptr;
    for (cl_uint i = 0; i < np && dev == nullptr; i++) {
        cl_uint nd = 0;
        if (a.GetDeviceIDs(plats[i], CL_DEVICE_TYPE_GPU, 0, nullptr, &nd) == CL_SUCCESS && nd > 0) {
            cl_device_id d0 = nullptr;
            if (a.GetDeviceIDs(plats[i], CL_DEVICE_TYPE_GPU, 1, &d0, nullptr) == CL_SUCCESS && d0 != nullptr) {
                c.platform = plats[i];
                dev = d0;
            }
        }
    }
    if (dev == nullptr) {
        c.error = "没有 GPU 型 OpenCL 设备（只有 CPU 运行时？）";
        return false;
    }
    c.device = dev;

    c.info.name = query_string(a.GetDeviceInfo, dev, CL_DEVICE_NAME);
    c.info.vendor = query_string(a.GetDeviceInfo, dev, CL_DEVICE_VENDOR);
    c.info.version = query_string(a.GetDeviceInfo, dev, CL_DEVICE_VERSION);
    cl_uint cu = 0, mhz = 0;
    cl_ulong gmem = 0;
    std::size_t wg = 0;
    a.GetDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cu), &cu, nullptr);
    a.GetDeviceInfo(dev, CL_DEVICE_MAX_CLOCK_FREQUENCY, sizeof(mhz), &mhz, nullptr);
    a.GetDeviceInfo(dev, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(gmem), &gmem, nullptr);
    a.GetDeviceInfo(dev, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(wg), &wg, nullptr);
    c.info.compute_units = cu;
    c.info.clock_mhz = mhz;
    c.info.global_mem = (std::uint64_t)gmem;
    c.info.max_workgroup = (std::uint32_t)wg;

    cl_int err = 0;
    cl_context_properties props[] = { (cl_context_properties)CL_CONTEXT_PLATFORM, (cl_context_properties)c.platform, 0 };
    c.context = a.CreateContext(props, 1, &dev, nullptr, nullptr, &err);
    if (c.context == nullptr || err != CL_SUCCESS) {
        c.error = "创建 OpenCL 上下文失败";
        return false;
    }
    c.queue = a.CreateCommandQueue(c.context, dev, 0, &err);
    if (c.queue == nullptr || err != CL_SUCCESS) {
        c.error = "创建 OpenCL 命令队列失败";
        return false;
    }
    const char* src = kKernelSource;
    c.program = a.CreateProgramWithSource(c.context, 1, &src, nullptr, &err);
    if (c.program == nullptr || err != CL_SUCCESS) {
        c.error = "创建 OpenCL 程序失败";
        return false;
    }
    err = a.BuildProgram(c.program, 1, &dev, nullptr, nullptr, nullptr);
    if (err != CL_SUCCESS) {
        std::size_t n = 0;
        if (a.GetProgramBuildInfo(c.program, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &n) == CL_SUCCESS && n > 0) {
            std::string log(n, '\0');
            a.GetProgramBuildInfo(c.program, dev, CL_PROGRAM_BUILD_LOG, n, &log[0], nullptr);
            std::fprintf(stderr, "[gpu] OpenCL 内核编译失败:\n%s\n", log.c_str());
        }
        c.error = "OpenCL 内核编译失败";
        return false;
    }
    c.k_gemv = a.CreateKernel(c.program, "rl_gemv_row", &err);
    c.k_gemm = a.CreateKernel(c.program, "rl_gemm_batch", &err);
    c.k_gemmt = a.CreateKernel(c.program, "rl_gemm_batch_t", &err);
    c.k_gemmx = a.CreateKernel(c.program, "rl_gemm_batch_x", &err);
    c.k_rmsprop = a.CreateKernel(c.program, "rl_rmsprop", &err);
    c.k_norm2_part = a.CreateKernel(c.program, "rl_norm2_part", &err);
    c.k_norm2_final = a.CreateKernel(c.program, "rl_norm2_final", &err);
    c.k_rmsprop_clip = a.CreateKernel(c.program, "rl_rmsprop_clip", &err);
    c.k_aux_stats = a.CreateKernel(c.program, "rl_aux_stats", &err);
    c.k_aux_dz = a.CreateKernel(c.program, "rl_aux_dz", &err);
    c.k_aux_outer = a.CreateKernel(c.program, "rl_aux_outer", &err);
    c.k_tanh = a.CreateKernel(c.program, "rl_tanh", &err);
    c.k_tanhg = a.CreateKernel(c.program, "rl_tanh_grad", &err);
    c.k_smax_stats = a.CreateKernel(c.program, "rl_softmax_stats", &err);
    c.k_smax_apply = a.CreateKernel(c.program, "rl_softmax_apply", &err);
    c.k_smax_dot = a.CreateKernel(c.program, "rl_softmax_dot", &err);
    c.k_smax_bwd = a.CreateKernel(c.program, "rl_softmax_bwd", &err);
    c.k_smax_rows_stats = a.CreateKernel(c.program, "rl_smax_rows_stats", &err);
    c.k_smax_rows_apply = a.CreateKernel(c.program, "rl_smax_rows_apply", &err);
    c.k_smax_rows_dot = a.CreateKernel(c.program, "rl_smax_rows_dot", &err);
    c.k_smax_rows_bwd = a.CreateKernel(c.program, "rl_smax_rows_bwd", &err);
    c.k_gemm_acc = a.CreateKernel(c.program, "rl_gemm_batch_acc", &err);
    c.k_gemmx_acc = a.CreateKernel(c.program, "rl_gemm_batch_x_acc", &err);
    c.k_tn_act = a.CreateKernel(c.program, "rl_tanhnorm_act", &err);
    c.k_tn_grad = a.CreateKernel(c.program, "rl_tanhnorm_grad", &err);
    c.k_col_sum = a.CreateKernel(c.program, "rl_col_sum", &err);
    c.k_tanh_into = a.CreateKernel(c.program, "rl_tanh_into", &err);
    c.k_tanhg_into = a.CreateKernel(c.program, "rl_tanh_grad_into", &err);
    c.k_small_outer = a.CreateKernel(c.program, "rl_small_outer", &err);
    c.k_small_matvec = a.CreateKernel(c.program, "rl_small_matvec", &err);
    c.k_small_matvec_t = a.CreateKernel(c.program, "rl_small_matvec_t", &err);
    c.k_copy_cols = a.CreateKernel(c.program, "rl_copy_cols", &err);
    c.k_add_bias = a.CreateKernel(c.program, "rl_add_bias", &err);
    c.k_moe_route = a.CreateKernel(c.program, "rl_moe_route", &err);
    c.k_moe_order = a.CreateKernel(c.program, "rl_moe_order", &err);
    c.k_moe_slot = a.CreateKernel(c.program, "rl_moe_slot", &err);
    c.k_moe_gather = a.CreateKernel(c.program, "rl_moe_gather", &err);
    c.k_moe_scatter = a.CreateKernel(c.program, "rl_moe_scatter", &err);
    c.k_scale_rows = a.CreateKernel(c.program, "rl_scale_rows", &err);
    c.k_row_dot = a.CreateKernel(c.program, "rl_row_dot", &err);
    c.k_row_sum = a.CreateKernel(c.program, "rl_row_sum", &err);
    c.k_ce_grad = a.CreateKernel(c.program, "rl_ce_logit_grad", &err);
    c.k_ce_raw = a.CreateKernel(c.program, "rl_ce_grad_raw", &err);
    c.k_sub = a.CreateKernel(c.program, "rl_sub_into", &err);
    c.k_zero = a.CreateKernel(c.program, "rl_fill_zero", &err);
    c.k_put_indexed = a.CreateKernel(c.program, "rl_put_indexed", &err);
    c.k_ln_fwd = a.CreateKernel(c.program, "rl_ln_fwd", &err);
    c.k_ln_stats = a.CreateKernel(c.program, "rl_ln_stats", &err);
    c.k_ln_bwd = a.CreateKernel(c.program, "rl_ln_bwd", &err);
    c.k_ln_wgrad = a.CreateKernel(c.program, "rl_ln_wgrad", &err);
    c.k_gelu_fwd = a.CreateKernel(c.program, "rl_gelu_fwd", &err);
    c.k_gelu_bwd = a.CreateKernel(c.program, "rl_gelu_bwd", &err);
    c.k_relu_fwd = a.CreateKernel(c.program, "rl_relu_fwd", &err);
    c.k_relu_bwd = a.CreateKernel(c.program, "rl_relu_bwd", &err);
    c.k_vec_add = a.CreateKernel(c.program, "rl_vec_add", &err);
    c.k_mm_nt = a.CreateKernel(c.program, "rl_mm_nt", &err);
    c.k_mm_nn = a.CreateKernel(c.program, "rl_mm_nn", &err);
    c.k_mm_tn = a.CreateKernel(c.program, "rl_mm_tn", &err);
    c.k_mask_causal = a.CreateKernel(c.program, "rl_mask_causal", &err);
    c.k_attn_sm = a.CreateKernel(c.program, "rl_attn_sm", &err);
    if (c.k_gemv == nullptr || c.k_gemm == nullptr || c.k_gemmt == nullptr ||
        c.k_gemmx == nullptr || c.k_rmsprop == nullptr || c.k_tanh == nullptr ||
        c.k_tanhg == nullptr || c.k_smax_stats == nullptr || c.k_smax_apply == nullptr ||
        c.k_smax_dot == nullptr || c.k_smax_bwd == nullptr || c.k_smax_rows_stats == nullptr ||
        c.k_smax_rows_apply == nullptr || c.k_smax_rows_dot == nullptr ||
        c.k_smax_rows_bwd == nullptr || c.k_gemm_acc == nullptr || c.k_gemmx_acc == nullptr ||
        c.k_tanh_into == nullptr || c.k_tanhg_into == nullptr || c.k_tn_act == nullptr ||
        c.k_small_outer == nullptr || c.k_small_matvec == nullptr || c.k_add_bias == nullptr ||
        c.k_moe_route == nullptr || c.k_moe_order == nullptr || c.k_moe_slot == nullptr ||
        c.k_moe_gather == nullptr || c.k_moe_scatter == nullptr || c.k_scale_rows == nullptr ||
        c.k_row_dot == nullptr || c.k_row_sum == nullptr || c.k_ce_grad == nullptr ||
        c.k_norm2_part == nullptr || c.k_norm2_final == nullptr || c.k_rmsprop_clip == nullptr ||
        c.k_aux_stats == nullptr || c.k_aux_dz == nullptr || c.k_aux_outer == nullptr ||
        c.k_ce_raw == nullptr ||
        c.k_sub == nullptr || c.k_zero == nullptr || c.k_put_indexed == nullptr || c.k_ln_fwd == nullptr ||
        c.k_ln_stats == nullptr || c.k_ln_bwd == nullptr || c.k_ln_wgrad == nullptr ||
        c.k_gelu_fwd == nullptr || c.k_gelu_bwd == nullptr || c.k_vec_add == nullptr ||
        c.k_relu_fwd == nullptr || c.k_relu_bwd == nullptr ||
        c.k_mm_nt == nullptr || c.k_mm_nn == nullptr || c.k_mm_tn == nullptr ||
        c.k_mask_causal == nullptr || c.k_attn_sm == nullptr ||
        c.k_small_matvec_t == nullptr || c.k_copy_cols == nullptr ||
        c.k_tn_grad == nullptr || c.k_col_sum == nullptr || err != CL_SUCCESS) {
        c.error = "创建 OpenCL 内核失败";
        return false;
    }
    c.info.available = true;
    c.info.error = nullptr;
    c.ok = true;
    return true;
}

std::size_t roundup(std::size_t v, std::size_t m)
{
    return ((v + m - 1) / m) * m;
}

/* GEMM 的 work-group 在"样本维"上的并行度按**实际行数**选：
   每线程算 4 行，所以 localY 个线程覆盖 4*localY 行。以前一律 local=16（覆盖 64 行），
   而 MoE 的子批只有 ~16 行 ⇒ 4 倍无效计算。现在按行数挑 4/8/16，无效比降到 <1.1×。 */
std::size_t pick_local_y(std::size_t rows)
{
    if (rows <= 16) { return 4; }
    if (rows <= 32) { return 8; }
    return 16;
}

/* 启动一个 2D GEMM 核：先按"实际行数"挑 work-group（省掉子批补齐的浪费）；
   如果驱动拒绝这个组合（偶发 CL_OUT_OF_RESOURCES / INVALID_WORK_GROUP_SIZE，
   实测在 4 路专家 + 上千个小矩阵常驻时出现过），**退回** 16×16 的老组合，
   并记一次计数（`gpu::fallback_count()` 可读）。正确性不受影响，只是那一发不省。 */
std::atomic<unsigned> g_gemm_fallback{0u};

/* 权重上传计数（台账 A3）。只在 `GpuMatrix::set()` 成功之后加一 —— 它正是
   "把主机权重整块重传到设备"的唯一入口；训练循环若在每步都调它，这个计数每步 +1，
   测试据此断言"第二步不再上传"（规则 7：数计数器，不读代码推断）。 */
std::atomic<std::size_t> g_weight_uploads{0u};

/* 小向量上传计数（台账 A1）。`layernorm_forward/layernorm_backward/add_bias` 的
   主机指针版每次调用都要 CreateBuffer + COPY_HOST_PTR 一份 cols 个 float；
   设备常驻版（`*_dev`）不创建任何缓冲。这个计数器就是"还在走老路"的次数。
   （读取器在匿名命名空间外，见 `host_vector_upload_count()`。） */
std::atomic<std::size_t> g_hostVecUploads{0u};

cl_int launch_gemm2d(cl_kernel k, cl_command_queue q, std::size_t mRows, std::size_t nRows)
{
    Api& a = api();
    const std::size_t ly = pick_local_y(nRows);
    std::size_t g[2] = {(roundup(mRows, 64) / 64) * 16,
                        roundup((nRows + 4 * ly - 1) / (4 * ly), 1) * ly};
    std::size_t l[2] = {16, ly};
    cl_int err = a.EnqueueNDRangeKernel(q, k, 2, nullptr, g, l, 0, nullptr, nullptr);
    if (err == CL_SUCCESS) { return CL_SUCCESS; }
    g_gemm_fallback.fetch_add(1u, std::memory_order_relaxed);
    std::size_t g2[2] = {(roundup(mRows, 64) / 64) * 16, (roundup(nRows, 64) / 64) * 16};
    std::size_t l2[2] = {16, 16};
    return a.EnqueueNDRangeKernel(q, k, 2, nullptr, g2, l2, 0, nullptr, nullptr);
}

bool write_buf(cl_mem b, std::size_t bytes, const void* host)
{
    return api().EnqueueWriteBuffer(ctx().queue, b, CL_TRUE, 0, bytes, host, 0, nullptr, nullptr) == CL_SUCCESS;
}

bool read_buf(cl_mem b, std::size_t bytes, void* host)
{
    return api().EnqueueReadBuffer(ctx().queue, b, CL_TRUE, 0, bytes, host, 0, nullptr, nullptr) == CL_SUCCESS;
}

/* 复用 Ctx 的小缓冲（行式 softmax 的统计量 / 点积）：容量不够就重建。
   一次重建之后所有 head 的 softmax 都复用它 —— attention 有 15 个 head × 2 次
   softmax，每次现建 cl_mem 会把"每头 0.44 ms 的往返成本"再加一笔分配费。 */
cl_mem ctx_scratch(std::size_t bytes)
{
    Ctx& c = ctx();
    if (c.scratch != nullptr && bytes <= c.scratch_cap) { return c.scratch; }
    if (c.scratch != nullptr) {
        api().ReleaseMemObject(c.scratch);
        c.scratch = nullptr;
        c.scratch_cap = 0;
    }
    cl_int err = 0;
    cl_mem b = api().CreateBuffer(c.context, CL_MEM_READ_WRITE, bytes, nullptr, &err);
    if (b == nullptr || err != CL_SUCCESS) { return nullptr; }
    c.scratch = b;
    c.scratch_cap = bytes;
    return b;
}

/* 逐张量 ‖dw‖² 归约的两块复用缓冲：部分和（NG 个 float）与最终值（1 个 float）。
   由 rmsprop_update 的 clip 分支使用；in-order 队列 ⇒ 两块缓冲不会互相踩。 */
cl_mem norm_part_scratch(std::size_t floats)
{
    Ctx& c = ctx();
    const std::size_t bytes = floats * sizeof(float);
    if (c.norm_parts != nullptr && bytes <= c.norm_parts_cap) { return c.norm_parts; }
    if (c.norm_parts != nullptr) {
        api().ReleaseMemObject(c.norm_parts);
        c.norm_parts = nullptr;
        c.norm_parts_cap = 0;
    }
    cl_int err = 0;
    cl_mem b = api().CreateBuffer(c.context, CL_MEM_READ_WRITE, bytes, nullptr, &err);
    if (b == nullptr || err != CL_SUCCESS) { return nullptr; }
    c.norm_parts = b;
    c.norm_parts_cap = bytes;
    return b;
}

cl_mem norm_final_slot()
{
    Ctx& c = ctx();
    if (c.norm_one != nullptr) { return c.norm_one; }
    cl_int err = 0;
    c.norm_one = api().CreateBuffer(c.context, CL_MEM_READ_WRITE, sizeof(float), nullptr, &err);
    if (err != CL_SUCCESS) { c.norm_one = nullptr; return nullptr; }
    return c.norm_one;
}

/* ---- 设备缓冲的**分桶复用池**（借鉴 MetaNN 的 `Allocator<TDevice>`）----
   驱动每次 CreateBuffer / ReleaseMemObject 都有实打实的开销，而训练回路每步都有几十块
   缓冲"取-放"（子批激活、临时结果、归约部分和…）。池按 2 的幂分桶（下限 4 KB），
   归还时不真的 clReleaseMemObject，下一次同尺寸的申请直接复用。

   两条约定（调用点都要守）：
   ① **取出的块内容未定义** —— 需要零起点的调用方自己清零（`zero_init` 开关就是干这个的）；
   ② 归还后块由池持有、不立即销毁。因为命令队列是 in-order，之后对这块的重写一定排在
      此前使用它的内核之后，所以不会跟前序内核抢数据。
   实测（`probe_gpu_learn_ab`）：训练步里的缓冲取放命中率 ~ 99%，`cl_mem` 创建次数
   从"每步几十次"降到"只在尺寸换桶时"。 */
std::size_t pool_bucket(std::size_t bytes)
{
    std::size_t v = bytes < 4096 ? 4096 : bytes;
    std::size_t b = 1;
    while (b < v) { b <<= 1; }
    return b;
}

struct DevPool
{
    std::unordered_map<std::size_t, std::vector<cl_mem>> freelist;
    std::size_t peakBytes = 0;
    std::size_t liveBytes = 0;
    std::size_t hits = 0;
    std::size_t misses = 0;
};

DevPool &dev_pool()
{
    static DevPool p;
    return p;
}

cl_mem pool_acquire(std::size_t bytes, std::size_t *actualBytes)
{
    Ctx &c = ctx();
    DevPool &p = dev_pool();
    const std::size_t bk = pool_bucket(bytes);
    if (actualBytes != nullptr) { *actualBytes = bk; }
    std::vector<cl_mem> &vec = p.freelist[bk];
    if (!vec.empty()) {
        cl_mem m = vec.back();
        vec.pop_back();
        p.hits++;
        p.liveBytes += bk;
        return m;
    }
    cl_int err = 0;
    cl_mem m = api().CreateBuffer(c.context, CL_MEM_READ_WRITE, bk, nullptr, &err);
    if (m == nullptr || err != CL_SUCCESS) { return nullptr; }
    p.misses++;
    p.liveBytes += bk;
    if (p.liveBytes > p.peakBytes) { p.peakBytes = p.liveBytes; }
    return m;
}

void pool_release(cl_mem m, std::size_t capBytes)
{
    if (m == nullptr) { return; }
    DevPool &p = dev_pool();
    const std::size_t bk = pool_bucket(capBytes == 0 ? 4096 : capBytes);
    p.liveBytes -= bk;
    p.freelist[bk].push_back(m);
}

/* 把池里所有空闲块真正释放（不改变仍在使用的块） */
void pool_clear()
{
    DevPool &p = dev_pool();
    if (!api().ok()) { p.freelist.clear(); return; }
    for (auto &kv : p.freelist) {
        for (cl_mem m : kv.second) { api().ReleaseMemObject(m); }
        kv.second.clear();
    }
    p.freelist.clear();
}

}  // namespace
namespace dbg {
std::vector<Snapshot> &gemmTLog()
{
    static std::vector<Snapshot> g_log;
    return g_log;
}
std::vector<float> &gateSnap()
{
    static std::vector<float> g_snap;
    return g_snap;
}
}  // namespace dbg

/* GpuMatrix 的私有状态。定义必须落在 RL::gpu 作用域（成员类型的定义不能写进
   匿名命名空间里），所以它放在上面那组辅助函数之后。 */
struct GpuMatrix::State
{
    std::size_t rows = 0, cols = 0, k4 = 0, rows_pad = 0;
    cl_mem wbuf = nullptr;

    /* GEMV 的小缓冲（x 补零后最多 K4*4 个 float；y 为 rows 个 float） */
    cl_mem xsbuf = nullptr;
    std::size_t xscap = 0;
    cl_mem ysbuf = nullptr;
    std::size_t yscap = 0;

    /* batch-GEMM 的复用缓冲 */
    cl_mem xbuf = nullptr;
    std::size_t xcap = 0;
    cl_mem ybuf = nullptr;
    std::size_t ycap = 0;

    /* gemm_batch_t（权重梯度累加）的复用缓冲 */
    cl_mem dybuf = nullptr;
    std::size_t dycap = 0;
    cl_mem xgtbuf = nullptr;
    std::size_t xgtcap = 0;
    cl_mem dwbuf = nullptr;      /* 梯度：**补齐布局** rows_pad*kpad */
    std::size_t dwcap = 0;
    cl_mem vbuf = nullptr;       /* RMSProp 的二阶矩：补齐布局，首次用 v0 初始化 */
    std::size_t vcap = 0;
    std::size_t vready_cap = 0;  /* 已用 v0 初始化过的 vbuf 容量（0 = 还没初始化） */
    cl_mem dxbuf = nullptr;      /* gemm_batch_x 的输出缓冲（samples*cols） */
    std::size_t dxcap = 0;

    std::string error;

    bool ensure_mem(cl_mem& mem, std::size_t& cap, std::size_t bytes, bool zero_init = false)
    {
        if (mem != nullptr && bytes <= cap) { return true; }
        if (mem != nullptr) { pool_release(mem, cap); mem = nullptr; cap = 0; }
        /* 走分桶复用池：尺寸不变时不再 CreateBuffer；池块内容未定义，需要零起点的
           调用方用 zero_init 显式清（顺带把桶尾也清掉）。 */
        std::size_t got = 0;
        mem = pool_acquire(bytes, &got);
        if (mem == nullptr) {
            error = "创建设备缓冲失败";
            return false;
        }
        cap = got;
        if (zero_init) {
            std::vector<float> z(got / sizeof(float), 0.0f);
            if (!write_buf(mem, got, z.data())) { error = "初始化设备缓冲失败"; return false; }
        }
        return true;
    }

    ~State()
    {
        if (!api().ok()) { return; }
        Api& a = api();
        if (wbuf != nullptr) { a.ReleaseMemObject(wbuf); }   /* 权重是一次性分配的，不进池 */
        /* 以下这些走分桶池（容量记在各自的 *cap 里），归还而不是销毁 */
        if (xsbuf != nullptr) { pool_release(xsbuf, xscap); }
        if (ysbuf != nullptr) { pool_release(ysbuf, yscap); }
        if (xbuf != nullptr) { pool_release(xbuf, xcap); }
        if (ybuf != nullptr) { pool_release(ybuf, ycap); }
        if (dybuf != nullptr) { pool_release(dybuf, dycap); }
        if (xgtbuf != nullptr) { pool_release(xgtbuf, xgtcap); }
        if (dwbuf != nullptr) { pool_release(dwbuf, dwcap); }
        if (vbuf != nullptr) { pool_release(vbuf, vcap); }
        if (dxbuf != nullptr) { pool_release(dxbuf, dxcap); }
    }
};

const DeviceInfo& probe()
{
    Ctx& c = ctx();
    if (!c.tried) { init_ctx(c); }
    return c.info;
}

GpuMatrix::GpuMatrix() = default;

GpuMatrix::~GpuMatrix() = default;

GpuMatrix::GpuMatrix(GpuMatrix&& other) noexcept : m_state(std::move(other.m_state)) {}

GpuMatrix& GpuMatrix::operator=(GpuMatrix&& other) noexcept
{
    if (this != &other) { m_state = std::move(other.m_state); }
    return *this;
}

bool GpuMatrix::set(const float* w, std::size_t m, std::size_t k)
{
    m_state.reset();
    auto st = std::make_unique<State>();
    Ctx& c = ctx();
    if (!init_ctx(c) || !c.ok) {
        st->error = c.error.empty() ? "GPU 不可用" : c.error;
        m_state = std::move(st);
        return false;
    }
    if (w == nullptr || m == 0 || k == 0) {
        st->error = "set(): 形状或数据为空";
        m_state = std::move(st);
        return false;
    }

    st->rows = m;
    st->cols = k;
    /* 统一的列补齐口径：cols_pad = ceil(k/64)*64（不是只补到 float4！）。
       gemm_batch_t / gemm_batch_x / read_weights / rmsprop 都按 cols_pad 走；
       若这里只补到 4 的倍数，wbuf 的每行长度会小于那些函数的假设（曾导致
       read_weights 越界读与 rmsprop 越界写）。 */
    st->k4 = roundup(k, 64) / 4;
    st->rows_pad = roundup(m, 64);
    const std::size_t kpad = st->k4 * 4;

    std::vector<float> wp(st->rows_pad * kpad, 0.0f);
    for (std::size_t i = 0; i < m; i++) {
        std::memcpy(&wp[i * kpad], w + i * k, k * sizeof(float));
    }
    cl_int err = 0;
    st->wbuf = api().CreateBuffer(c.context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                  wp.size() * sizeof(float), wp.data(), &err);
    if (st->wbuf == nullptr || err != CL_SUCCESS) {
        st->error = "上传权重失败";
        m_state = std::move(st);
        return false;
    }
    g_weight_uploads.fetch_add(1u, std::memory_order_relaxed);
    m_state = std::move(st);
    return true;
}

std::size_t GpuMatrix::rows() const { return m_state ? m_state->rows : 0u; }
std::size_t GpuMatrix::cols() const { return m_state ? m_state->cols : 0u; }

const char* GpuMatrix::last_error() const
{
    if (!m_state) { return ""; }
    return m_state->error.empty() ? nullptr : m_state->error.c_str();
}

bool GpuMatrix::gemv(const float* x, float* y)
{
    State* s = m_state.get();
    if (!s || s->wbuf == nullptr || x == nullptr || y == nullptr) { return false; }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    const std::size_t kpad = s->k4 * 4;
    const std::size_t xbytes = kpad * sizeof(float);
    const std::size_t ybytes = s->rows * sizeof(float);
    if (!s->ensure_mem(s->xsbuf, s->xscap, xbytes) || !s->ensure_mem(s->ysbuf, s->yscap, ybytes)) {
        return false;
    }

    std::vector<float> xp(kpad, 0.0f);
    std::memcpy(xp.data(), x, s->cols * sizeof(float));
    if (!write_buf(s->xsbuf, xbytes, xp.data())) { return false; }

    int k4 = (int)s->k4, m = (int)s->rows;
    a.SetKernelArg(c.k_gemv, 0, sizeof(cl_mem), &s->wbuf);
    a.SetKernelArg(c.k_gemv, 1, sizeof(cl_mem), &s->xsbuf);
    a.SetKernelArg(c.k_gemv, 2, sizeof(cl_mem), &s->ysbuf);
    a.SetKernelArg(c.k_gemv, 3, sizeof(int), &k4);
    a.SetKernelArg(c.k_gemv, 4, sizeof(int), &m);
    std::size_t global = roundup(s->rows, 64);
    std::size_t local = 64;
    cl_int err = a.EnqueueNDRangeKernel(c.queue, c.k_gemv, 1, nullptr, &global, &local, 0, nullptr, nullptr);
    if (err != CL_SUCCESS) { return false; }

    std::vector<float> tmp(s->rows, 0.0f);
    if (!read_buf(s->ysbuf, ybytes, tmp.data())) { return false; }
    for (std::size_t i = 0; i < s->rows; i++) { y[i] += tmp[i]; }
    return true;
}

bool GpuMatrix::gemm_batch(const float* x, std::size_t samples, float* y)
{
    State* s = m_state.get();
    if (!s || s->wbuf == nullptr || x == nullptr || y == nullptr || samples == 0) { return false; }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    const std::size_t kpad = s->k4 * 4;
    const std::size_t rows_pad_x = roundup(samples, 64);
    const std::size_t xbytes = rows_pad_x * kpad * sizeof(float);
    const std::size_t ybytes = samples * s->rows * sizeof(float);
    if (!s->ensure_mem(s->xbuf, s->xcap, xbytes) || !s->ensure_mem(s->ybuf, s->ycap, ybytes)) {
        return false;
    }

    std::vector<float> xp(rows_pad_x * kpad, 0.0f);
    for (std::size_t i = 0; i < samples; i++) {
        std::memcpy(&xp[i * kpad], x + i * s->cols, s->cols * sizeof(float));
    }
    if (!write_buf(s->xbuf, xbytes, xp.data())) { return false; }

    int k4 = (int)s->k4, m = (int)s->rows, ns = (int)samples;
    a.SetKernelArg(c.k_gemm, 0, sizeof(cl_mem), &s->wbuf);
    a.SetKernelArg(c.k_gemm, 1, sizeof(cl_mem), &s->xbuf);
    a.SetKernelArg(c.k_gemm, 2, sizeof(cl_mem), &s->ybuf);
    a.SetKernelArg(c.k_gemm, 3, sizeof(int), &k4);
    a.SetKernelArg(c.k_gemm, 4, sizeof(int), &m);
    a.SetKernelArg(c.k_gemm, 5, sizeof(int), &ns);
    std::size_t global[2] = { (s->rows_pad / 64) * 16, (rows_pad_x / 64) * 16 };
    std::size_t local[2] = { 16, 16 };
    cl_int err = a.EnqueueNDRangeKernel(c.queue, c.k_gemm, 2, nullptr, global, local, 0, nullptr, nullptr);
    if (err != CL_SUCCESS) { return false; }

    std::vector<float> tmp(samples * s->rows, 0.0f);
    if (!read_buf(s->ybuf, ybytes, tmp.data())) { return false; }
    for (std::size_t i = 0; i < tmp.size(); i++) { y[i] += tmp[i]; }
    return true;
}

bool GpuMatrix::gemm_batch_t(const float* dy, std::size_t samples, const float* x, float* dw)
{
    State* s = m_state.get();
    if (!s || s->wbuf == nullptr || dy == nullptr || x == nullptr || samples == 0) {
        return false;
    }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    const std::size_t rows = s->rows, cols = s->cols;
    const std::size_t rows_pad = roundup(rows, 64);   /* dY 的每行长度（补到 64 的倍数） */
    const std::size_t M4 = rows_pad / 4;
    const std::size_t cols_pad = roundup(cols, 64);   /* X 的每行长度（补到 64 的倍数） */
    const std::size_t K4 = cols_pad / 4;
    const std::size_t kpad = cols_pad;
    const std::size_t spad = roundup(samples, 64);
    const std::size_t dybytes = spad * rows_pad * sizeof(float);
    const std::size_t xbytes = spad * cols_pad * sizeof(float);
    const std::size_t gbytes = rows_pad * kpad * sizeof(float);   /* 梯度：补齐布局 */
    if (!s->ensure_mem(s->dybuf, s->dycap, dybytes) ||
        !s->ensure_mem(s->xgtbuf, s->xgtcap, xbytes) ||
        !s->ensure_mem(s->dwbuf, s->dwcap, gbytes, true)) {
        return false;
    }

    std::vector<float> dyp(spad * rows_pad, 0.0f);
    for (std::size_t i = 0; i < samples; i++) {
        std::memcpy(&dyp[i * rows_pad], dy + i * rows, rows * sizeof(float));
    }
    std::vector<float> xp(spad * cols_pad, 0.0f);
    for (std::size_t i = 0; i < samples; i++) {
        std::memcpy(&xp[i * cols_pad], x + i * cols, cols * sizeof(float));
    }
    if (!write_buf(s->dybuf, dybytes, dyp.data()) || !write_buf(s->xgtbuf, xbytes, xp.data())) {
        return false;
    }

    int M4i = (int)M4, K4i = (int)K4, Mi = (int)rows, Ki = (int)cols;
    int KPADi = (int)kpad, Si = (int)samples;
    a.SetKernelArg(c.k_gemmt, 0, sizeof(cl_mem), &s->dybuf);
    a.SetKernelArg(c.k_gemmt, 1, sizeof(cl_mem), &s->xgtbuf);
    a.SetKernelArg(c.k_gemmt, 2, sizeof(cl_mem), &s->dwbuf);
    a.SetKernelArg(c.k_gemmt, 3, sizeof(int), &M4i);
    a.SetKernelArg(c.k_gemmt, 4, sizeof(int), &K4i);
    a.SetKernelArg(c.k_gemmt, 5, sizeof(int), &Mi);
    a.SetKernelArg(c.k_gemmt, 6, sizeof(int), &Ki);
    a.SetKernelArg(c.k_gemmt, 7, sizeof(int), &KPADi);
    a.SetKernelArg(c.k_gemmt, 8, sizeof(int), &Si);
    const int acclHost = 0;      /* 主机版沿用原来的覆盖语义 */
    a.SetKernelArg(c.k_gemmt, 9, sizeof(int), &acclHost);
    std::size_t global[2] = { (rows_pad / 64) * 16, (cols_pad / 64) * 16 };
    std::size_t local[2] = { 16, 16 };
    cl_int err = a.EnqueueNDRangeKernel(c.queue, c.k_gemmt, 2, nullptr, global, local, 0, nullptr, nullptr);
    if (err != CL_SUCCESS) { return false; }
    if (dw == nullptr) { return true; }   /* 梯度留在设备端（供 rmsprop_update） */

    /* 去补齐回读：补齐布局 → 宿主 [rows][cols] */
    std::vector<float> tmp(rows_pad * kpad, 0.0f);
    if (!read_buf(s->dwbuf, gbytes, tmp.data())) { return false; }
    for (std::size_t m = 0; m < rows; m++) {
        for (std::size_t k = 0; k < cols; k++) { dw[m * cols + k] += tmp[m * kpad + k]; }
    }
    return true;
}

bool GpuMatrix::gemm_batch_x(const float* dy, std::size_t samples, float* dx)
{
    State* s = m_state.get();
    if (!s || s->wbuf == nullptr || dy == nullptr || dx == nullptr || samples == 0) {
        return false;
    }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    const std::size_t rows = s->rows, cols = s->cols;
    const std::size_t rows_pad = roundup(rows, 64);
    const std::size_t M4 = rows_pad / 4;
    const std::size_t cols_pad = roundup(cols, 64);
    const std::size_t K4 = cols_pad / 4;
    const std::size_t spad = roundup(samples, 64);
    const std::size_t dybytes = spad * rows_pad * sizeof(float);
    const std::size_t dxbytes = samples * cols * sizeof(float);
    if (!s->ensure_mem(s->dybuf, s->dycap, dybytes) ||
        !s->ensure_mem(s->dxbuf, s->dxcap, dxbytes)) {
        return false;
    }

    std::vector<float> dyp(spad * rows_pad, 0.0f);
    for (std::size_t i = 0; i < samples; i++) {
        std::memcpy(&dyp[i * rows_pad], dy + i * rows, rows * sizeof(float));
    }
    if (!write_buf(s->dybuf, dybytes, dyp.data())) { return false; }

    int M4i = (int)M4, K4i = (int)K4, Mi = (int)rows, Ki = (int)cols, Si = (int)samples;
    a.SetKernelArg(c.k_gemmx, 0, sizeof(cl_mem), &s->dybuf);
    a.SetKernelArg(c.k_gemmx, 1, sizeof(cl_mem), &s->wbuf);
    a.SetKernelArg(c.k_gemmx, 2, sizeof(cl_mem), &s->dxbuf);
    a.SetKernelArg(c.k_gemmx, 3, sizeof(int), &M4i);
    a.SetKernelArg(c.k_gemmx, 4, sizeof(int), &K4i);
    a.SetKernelArg(c.k_gemmx, 5, sizeof(int), &Mi);
    a.SetKernelArg(c.k_gemmx, 6, sizeof(int), &Ki);
    a.SetKernelArg(c.k_gemmx, 7, sizeof(int), &Si);
    std::size_t global[2] = { (cols_pad / 64) * 16, (spad / 64) * 16 };
    std::size_t local[2] = { 16, 16 };
    cl_int err = a.EnqueueNDRangeKernel(c.queue, c.k_gemmx, 2, nullptr, global, local, 0, nullptr, nullptr);
    if (err != CL_SUCCESS) { return false; }

    std::vector<float> tmp(samples * cols, 0.0f);
    if (!read_buf(s->dxbuf, dxbytes, tmp.data())) { return false; }
    for (std::size_t i = 0; i < tmp.size(); i++) { dx[i] += tmp[i]; }
    return true;
}

bool GpuMatrix::read_weights(float* w)
{
    State* s = m_state.get();
    if (!s || s->wbuf == nullptr || w == nullptr) { return false; }
    const std::size_t rows = s->rows, cols = s->cols;
    const std::size_t rows_pad = roundup(rows, 64);
    const std::size_t kpad = roundup(cols, 64);
    std::vector<float> tmp(rows_pad * kpad, 0.0f);
    if (!read_buf(s->wbuf, tmp.size() * sizeof(float), tmp.data())) { return false; }
    for (std::size_t m = 0; m < rows; m++) {
        std::memcpy(w + m * cols, &tmp[m * kpad], cols * sizeof(float));
    }
    return true;
}

bool GpuMatrix::read_grad(float* g)
{
    State* s = m_state.get();
    if (!s || s->dwbuf == nullptr || g == nullptr) { return false; }
    const std::size_t rows = s->rows, cols = s->cols;
    const std::size_t rows_pad = roundup(rows, 64);
    const std::size_t kpad = roundup(cols, 64);
    std::vector<float> tmp(rows_pad * kpad, 0.0f);
    if (!read_buf(s->dwbuf, tmp.size() * sizeof(float), tmp.data())) { return false; }
    for (std::size_t m = 0; m < rows; m++) {
        std::memcpy(g + m * cols, &tmp[m * kpad], cols * sizeof(float));
    }
    return true;
}

bool GpuMatrix::zero_grad()
{
    State* s = m_state.get();
    if (!s || s->dwbuf == nullptr) { return true; }   /* 还没产生过梯度：等价于"已经是 0" */
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    const std::size_t n = roundup(s->rows, 64) * roundup(s->cols, 64);
    const int Ni = (int)n;
    cl_mem buf = s->dwbuf;
    Api& a = api();
    a.SetKernelArg(c.k_zero, 0, sizeof(cl_mem), &buf);
    a.SetKernelArg(c.k_zero, 1, sizeof(int), &Ni);
    std::size_t g = roundup(n, 64), l = 64;
    return a.EnqueueNDRangeKernel(c.queue, c.k_zero, 1, nullptr, &g, &l, 0, nullptr, nullptr) == CL_SUCCESS;
}

bool GpuMatrix::aux_outer_add(const GpuAct& dz, const GpuAct& xBar)
{
    if (m_state == nullptr || !dz.valid() || !xBar.valid()) { return false; }
    if (dz.rows() != rows() || xBar.cols() != cols()) { return false; }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    const std::size_t kpad = roundup(cols(), 64);
    if (!m_state->ensure_mem(m_state->dwbuf, m_state->dwcap, roundup(rows(), 64) * kpad * sizeof(float),
                             true)) {
        return false;
    }
    /* ⚠ xBar 约定成**单行** (1 × cols)：第 k 列就在扁平下标 k 处，所以这里跨距是 1
       （不是 cols_pad —— 那样会读越界，实测表现为"隔一个数才正确"）。 */
    const int GSTRIDE = (int)kpad, XSTRIDE = 1;
    const int M = (int)rows(), K = (int)cols();
    if (xBar.rows() != 1) { return false; }
    cl_mem gw = m_state->dwbuf, dzb = (cl_mem)dz.native_handle(), xb = (cl_mem)xBar.native_handle();
    const int DZS = (int)dz.cols_pad();
    a.SetKernelArg(c.k_aux_outer, 0, sizeof(cl_mem), &gw);
    a.SetKernelArg(c.k_aux_outer, 1, sizeof(int), &GSTRIDE);
    a.SetKernelArg(c.k_aux_outer, 2, sizeof(cl_mem), &dzb);
    a.SetKernelArg(c.k_aux_outer, 3, sizeof(int), &DZS);
    a.SetKernelArg(c.k_aux_outer, 4, sizeof(cl_mem), &xb);
    a.SetKernelArg(c.k_aux_outer, 5, sizeof(int), &XSTRIDE);
    a.SetKernelArg(c.k_aux_outer, 6, sizeof(int), &M);
    a.SetKernelArg(c.k_aux_outer, 7, sizeof(int), &K);
    std::size_t g = roundup((std::size_t)M * (std::size_t)K, 64), l = 64;
    return a.EnqueueNDRangeKernel(c.queue, c.k_aux_outer, 1, nullptr, &g, &l, 0, nullptr, nullptr) == CL_SUCCESS;
}

bool GpuMatrix::rmsprop_update(float lr, float rho, float eps, float v0, float decay, bool clip)
{
    State* s = m_state.get();
    if (!s || s->wbuf == nullptr || s->dwbuf == nullptr) { return false; }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    const std::size_t rows_pad = roundup(s->rows, 64);
    const std::size_t kpad = roundup(s->cols, 64);
    const std::size_t n = rows_pad * kpad;
    if (!s->ensure_mem(s->vbuf, s->vcap, n * sizeof(float))) {
        return false;
    }
    if (s->vready_cap != s->vcap) {   /* v 缓冲新建过 ⇒ 用 v0 播种（v0=0 即冷启动） */
        std::vector<float> seed(n, v0);
        if (!write_buf(s->vbuf, n * sizeof(float), seed.data())) { return false; }
        s->vready_cap = s->vcap;
    }
    int Ni = (int)n;
    if (!clip && decay == 0.0f) {
        a.SetKernelArg(c.k_rmsprop, 0, sizeof(cl_mem), &s->wbuf);
        a.SetKernelArg(c.k_rmsprop, 1, sizeof(cl_mem), &s->dwbuf);
        a.SetKernelArg(c.k_rmsprop, 2, sizeof(cl_mem), &s->vbuf);
        a.SetKernelArg(c.k_rmsprop, 3, sizeof(float), &lr);
        a.SetKernelArg(c.k_rmsprop, 4, sizeof(float), &rho);
        a.SetKernelArg(c.k_rmsprop, 5, sizeof(float), &eps);
        a.SetKernelArg(c.k_rmsprop, 6, sizeof(int), &Ni);
        std::size_t global = roundup(n, 64);
        std::size_t local = 64;
        cl_int err = a.EnqueueNDRangeKernel(c.queue, c.k_rmsprop, 1, nullptr, &global, &local, 0, nullptr, nullptr);
        return err == CL_SUCCESS;
    }

    /* ---- 生产口径：先算本张量的 ‖dw‖²（两段归约），再由核自己取 1/(‖dw‖+1e-8) ---- */
    cl_mem normOne = nullptr;
    if (clip) {
        const std::size_t L = 256;
        std::size_t NG = (n + L - 1) / L;
        if (NG > 1024) { NG = 1024; }
        if (NG == 0) { NG = 1; }
        cl_mem parts = norm_part_scratch(NG);
        if (parts == nullptr) { return false; }
        normOne = norm_final_slot();
        if (normOne == nullptr) { return false; }
        int NGi = (int)NG;
        a.SetKernelArg(c.k_norm2_part, 0, sizeof(cl_mem), &s->dwbuf);
        a.SetKernelArg(c.k_norm2_part, 1, sizeof(cl_mem), &parts);
        a.SetKernelArg(c.k_norm2_part, 2, sizeof(int), &Ni);
        std::size_t g1 = NG * L, l1 = L;
        if (a.EnqueueNDRangeKernel(c.queue, c.k_norm2_part, 1, nullptr, &g1, &l1, 0, nullptr, nullptr) != CL_SUCCESS) {
            return false;
        }
        a.SetKernelArg(c.k_norm2_final, 0, sizeof(cl_mem), &parts);
        a.SetKernelArg(c.k_norm2_final, 1, sizeof(cl_mem), &normOne);
        a.SetKernelArg(c.k_norm2_final, 2, sizeof(int), &NGi);
        std::size_t g2 = L, l2 = L;
        if (a.EnqueueNDRangeKernel(c.queue, c.k_norm2_final, 1, nullptr, &g2, &l2, 0, nullptr, nullptr) != CL_SUCCESS) {
            return false;
        }
    }
    int clipFlag = clip ? 1 : 0;
    a.SetKernelArg(c.k_rmsprop_clip, 0, sizeof(cl_mem), &s->wbuf);
    a.SetKernelArg(c.k_rmsprop_clip, 1, sizeof(cl_mem), &s->dwbuf);
    a.SetKernelArg(c.k_rmsprop_clip, 2, sizeof(cl_mem), &s->vbuf);
    a.SetKernelArg(c.k_rmsprop_clip, 3, sizeof(float), &lr);
    a.SetKernelArg(c.k_rmsprop_clip, 4, sizeof(float), &rho);
    a.SetKernelArg(c.k_rmsprop_clip, 5, sizeof(float), &eps);
    a.SetKernelArg(c.k_rmsprop_clip, 6, sizeof(float), &decay);
    a.SetKernelArg(c.k_rmsprop_clip, 7, sizeof(int), &clipFlag);
    a.SetKernelArg(c.k_rmsprop_clip, 8, sizeof(cl_mem), &normOne);
    a.SetKernelArg(c.k_rmsprop_clip, 9, sizeof(int), &Ni);
    std::size_t global = roundup(n, 64);
    std::size_t local = 64;
    return a.EnqueueNDRangeKernel(c.queue, c.k_rmsprop_clip, 1, nullptr, &global, &local, 0, nullptr, nullptr) == CL_SUCCESS;
}

bool GpuMatrix::tanh_forward(const float* x, float* y, std::size_t n)
{
    if (x == nullptr || y == nullptr || n == 0) { return false; }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    cl_int err = 0;
    cl_mem xb = a.CreateBuffer(c.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                               n * sizeof(float), (void*)x, &err);
    cl_mem yb = a.CreateBuffer(c.context, CL_MEM_READ_WRITE, n * sizeof(float), nullptr, &err);
    if (xb == nullptr || yb == nullptr || err != CL_SUCCESS) {
        if (xb != nullptr) { a.ReleaseMemObject(xb); }
        if (yb != nullptr) { a.ReleaseMemObject(yb); }
        return false;
    }
    int Ni = (int)n;
    a.SetKernelArg(c.k_tanh, 0, sizeof(cl_mem), &yb);
    a.SetKernelArg(c.k_tanh, 1, sizeof(cl_mem), &xb);
    a.SetKernelArg(c.k_tanh, 2, sizeof(int), &Ni);
    std::size_t global = roundup(n, 64);
    std::size_t local = 64;
    err = a.EnqueueNDRangeKernel(c.queue, c.k_tanh, 1, nullptr, &global, &local, 0, nullptr, nullptr);
    if (err == CL_SUCCESS) {
        err = a.EnqueueReadBuffer(c.queue, yb, CL_TRUE, 0, n * sizeof(float), y, 0, nullptr, nullptr);
    }
    a.ReleaseMemObject(xb);
    a.ReleaseMemObject(yb);
    return err == CL_SUCCESS;
}

bool GpuMatrix::tanh_backward(const float* y, const float* g, float* dy, std::size_t n)
{
    if (y == nullptr || g == nullptr || dy == nullptr || n == 0) { return false; }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    cl_int err = 0;
    cl_mem yb = a.CreateBuffer(c.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                               n * sizeof(float), (void*)y, &err);
    cl_mem gb = a.CreateBuffer(c.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                               n * sizeof(float), (void*)g, &err);
    cl_mem ob = a.CreateBuffer(c.context, CL_MEM_READ_WRITE, n * sizeof(float), nullptr, &err);
    if (yb == nullptr || gb == nullptr || ob == nullptr || err != CL_SUCCESS) {
        if (yb != nullptr) { a.ReleaseMemObject(yb); }
        if (gb != nullptr) { a.ReleaseMemObject(gb); }
        if (ob != nullptr) { a.ReleaseMemObject(ob); }
        return false;
    }
    int Ni = (int)n;
    a.SetKernelArg(c.k_tanhg, 0, sizeof(cl_mem), &ob);
    a.SetKernelArg(c.k_tanhg, 1, sizeof(cl_mem), &yb);
    a.SetKernelArg(c.k_tanhg, 2, sizeof(cl_mem), &gb);
    a.SetKernelArg(c.k_tanhg, 3, sizeof(int), &Ni);
    std::size_t global = roundup(n, 64);
    std::size_t local = 64;
    err = a.EnqueueNDRangeKernel(c.queue, c.k_tanhg, 1, nullptr, &global, &local, 0, nullptr, nullptr);
    if (err == CL_SUCCESS) {
        err = a.EnqueueReadBuffer(c.queue, ob, CL_TRUE, 0, n * sizeof(float), dy, 0, nullptr, nullptr);
    }
    a.ReleaseMemObject(yb);
    a.ReleaseMemObject(gb);
    a.ReleaseMemObject(ob);
    return err == CL_SUCCESS;
}

bool GpuMatrix::softmax_forward(const float* x, float* y, std::size_t n)
{
    if (x == nullptr || y == nullptr || n == 0) { return false; }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    cl_int err = 0;
    cl_mem xb = a.CreateBuffer(c.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                               n * sizeof(float), (void*)x, &err);
    cl_mem yb = a.CreateBuffer(c.context, CL_MEM_READ_WRITE, n * sizeof(float), nullptr, &err);
    cl_mem sb = a.CreateBuffer(c.context, CL_MEM_READ_WRITE, 2 * sizeof(float), nullptr, &err);
    if (xb == nullptr || yb == nullptr || sb == nullptr || err != CL_SUCCESS) {
        if (xb != nullptr) { a.ReleaseMemObject(xb); }
        if (yb != nullptr) { a.ReleaseMemObject(yb); }
        if (sb != nullptr) { a.ReleaseMemObject(sb); }
        return false;
    }
    int Ni = (int)n;
    a.SetKernelArg(c.k_smax_stats, 0, sizeof(cl_mem), &xb);
    a.SetKernelArg(c.k_smax_stats, 1, sizeof(int), &Ni);
    a.SetKernelArg(c.k_smax_stats, 2, sizeof(cl_mem), &sb);
    std::size_t g1 = 64, l1 = 64;
    err = a.EnqueueNDRangeKernel(c.queue, c.k_smax_stats, 1, nullptr, &g1, &l1, 0, nullptr, nullptr);
    if (err == CL_SUCCESS) {
        a.SetKernelArg(c.k_smax_apply, 0, sizeof(cl_mem), &yb);
        a.SetKernelArg(c.k_smax_apply, 1, sizeof(cl_mem), &xb);
        a.SetKernelArg(c.k_smax_apply, 2, sizeof(int), &Ni);
        a.SetKernelArg(c.k_smax_apply, 3, sizeof(cl_mem), &sb);
        std::size_t g2 = roundup(n, 64), l2 = 64;
        err = a.EnqueueNDRangeKernel(c.queue, c.k_smax_apply, 1, nullptr, &g2, &l2, 0, nullptr, nullptr);
    }
    if (err == CL_SUCCESS) {
        err = a.EnqueueReadBuffer(c.queue, yb, CL_TRUE, 0, n * sizeof(float), y, 0, nullptr, nullptr);
    }
    a.ReleaseMemObject(xb);
    a.ReleaseMemObject(yb);
    a.ReleaseMemObject(sb);
    return err == CL_SUCCESS;
}

bool GpuMatrix::softmax_backward(const float* y, const float* v, float* out, std::size_t n)
{
    if (y == nullptr || v == nullptr || out == nullptr || n == 0) { return false; }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    cl_int err = 0;
    cl_mem yb = a.CreateBuffer(c.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                               n * sizeof(float), (void*)y, &err);
    cl_mem vb = a.CreateBuffer(c.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                               n * sizeof(float), (void*)v, &err);
    cl_mem ob = a.CreateBuffer(c.context, CL_MEM_READ_WRITE, n * sizeof(float), nullptr, &err);
    cl_mem db = a.CreateBuffer(c.context, CL_MEM_READ_WRITE, sizeof(float), nullptr, &err);
    if (yb == nullptr || vb == nullptr || ob == nullptr || db == nullptr || err != CL_SUCCESS) {
        if (yb != nullptr) { a.ReleaseMemObject(yb); }
        if (vb != nullptr) { a.ReleaseMemObject(vb); }
        if (ob != nullptr) { a.ReleaseMemObject(ob); }
        if (db != nullptr) { a.ReleaseMemObject(db); }
        return false;
    }
    int Ni = (int)n;
    a.SetKernelArg(c.k_smax_dot, 0, sizeof(cl_mem), &yb);
    a.SetKernelArg(c.k_smax_dot, 1, sizeof(cl_mem), &vb);
    a.SetKernelArg(c.k_smax_dot, 2, sizeof(int), &Ni);
    a.SetKernelArg(c.k_smax_dot, 3, sizeof(cl_mem), &db);
    std::size_t g1 = 64, l1 = 64;
    err = a.EnqueueNDRangeKernel(c.queue, c.k_smax_dot, 1, nullptr, &g1, &l1, 0, nullptr, nullptr);
    if (err == CL_SUCCESS) {
        a.SetKernelArg(c.k_smax_bwd, 0, sizeof(cl_mem), &ob);
        a.SetKernelArg(c.k_smax_bwd, 1, sizeof(cl_mem), &yb);
        a.SetKernelArg(c.k_smax_bwd, 2, sizeof(cl_mem), &vb);
        a.SetKernelArg(c.k_smax_bwd, 3, sizeof(int), &Ni);
        a.SetKernelArg(c.k_smax_bwd, 4, sizeof(cl_mem), &db);
        std::size_t g2 = roundup(n, 64), l2 = 64;
        err = a.EnqueueNDRangeKernel(c.queue, c.k_smax_bwd, 1, nullptr, &g2, &l2, 0, nullptr, nullptr);
    }
    if (err == CL_SUCCESS) {
        err = a.EnqueueReadBuffer(c.queue, ob, CL_TRUE, 0, n * sizeof(float), out, 0, nullptr, nullptr);
    }
    a.ReleaseMemObject(yb);
    a.ReleaseMemObject(vb);
    a.ReleaseMemObject(ob);
    a.ReleaseMemObject(db);
    return err == CL_SUCCESS;
}

bool GpuMatrix::softmax_rows_forward(const float* x, float* y, std::size_t rows, std::size_t cols)
{
    if (x == nullptr || y == nullptr || rows == 0 || cols == 0) { return false; }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    cl_int err = 0;
    const std::size_t n = rows * cols;
    cl_mem xb = a.CreateBuffer(c.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                               n * sizeof(float), (void*)x, &err);
    cl_mem yb = a.CreateBuffer(c.context, CL_MEM_READ_WRITE, n * sizeof(float), nullptr, &err);
    cl_mem sb = a.CreateBuffer(c.context, CL_MEM_READ_WRITE, rows * 2 * sizeof(float), nullptr, &err);
    if (xb == nullptr || yb == nullptr || sb == nullptr || err != CL_SUCCESS) {
        if (xb != nullptr) { a.ReleaseMemObject(xb); }
        if (yb != nullptr) { a.ReleaseMemObject(yb); }
        if (sb != nullptr) { a.ReleaseMemObject(sb); }
        return false;
    }
    const int Ci = (int)cols, R = (int)rows;
    a.SetKernelArg(c.k_smax_rows_stats, 0, sizeof(cl_mem), &xb);
    a.SetKernelArg(c.k_smax_rows_stats, 1, sizeof(int), &Ci);
    a.SetKernelArg(c.k_smax_rows_stats, 2, sizeof(int), &Ci);
    a.SetKernelArg(c.k_smax_rows_stats, 3, sizeof(cl_mem), &sb);
    std::size_t g1 = rows * 64, l1 = 64;
    err = a.EnqueueNDRangeKernel(c.queue, c.k_smax_rows_stats, 1, nullptr, &g1, &l1, 0, nullptr, nullptr);
    if (err == CL_SUCCESS) {
        a.SetKernelArg(c.k_smax_rows_apply, 0, sizeof(cl_mem), &yb);
        a.SetKernelArg(c.k_smax_rows_apply, 1, sizeof(cl_mem), &xb);
        a.SetKernelArg(c.k_smax_rows_apply, 2, sizeof(int), &Ci);
        a.SetKernelArg(c.k_smax_rows_apply, 3, sizeof(int), &Ci);
        a.SetKernelArg(c.k_smax_rows_apply, 4, sizeof(cl_mem), &sb);
    a.SetKernelArg(c.k_smax_rows_apply, 5, sizeof(int), &R);
        std::size_t g2 = rows * cols, l2 = 64;
        err = a.EnqueueNDRangeKernel(c.queue, c.k_smax_rows_apply, 1, nullptr, &g2, &l2, 0, nullptr, nullptr);
    }
    if (err == CL_SUCCESS) {
        err = a.EnqueueReadBuffer(c.queue, yb, CL_TRUE, 0, n * sizeof(float), y, 0, nullptr, nullptr);
    }
    a.ReleaseMemObject(xb);
    a.ReleaseMemObject(yb);
    a.ReleaseMemObject(sb);
    return err == CL_SUCCESS;
}

bool GpuMatrix::softmax_rows_backward(const float* y, const float* v, float* out,
                                      std::size_t rows, std::size_t cols)
{
    if (y == nullptr || v == nullptr || out == nullptr || rows == 0 || cols == 0) { return false; }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    cl_int err = 0;
    const std::size_t n = rows * cols;
    cl_mem yb = a.CreateBuffer(c.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                               n * sizeof(float), (void*)y, &err);
    cl_mem vb = a.CreateBuffer(c.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                               n * sizeof(float), (void*)v, &err);
    cl_mem ob = a.CreateBuffer(c.context, CL_MEM_READ_WRITE, n * sizeof(float), nullptr, &err);
    cl_mem db = a.CreateBuffer(c.context, CL_MEM_READ_WRITE, rows * sizeof(float), nullptr, &err);
    if (yb == nullptr || vb == nullptr || ob == nullptr || db == nullptr || err != CL_SUCCESS) {
        if (yb != nullptr) { a.ReleaseMemObject(yb); }
        if (vb != nullptr) { a.ReleaseMemObject(vb); }
        if (ob != nullptr) { a.ReleaseMemObject(ob); }
        if (db != nullptr) { a.ReleaseMemObject(db); }
        return false;
    }
    const int Ci = (int)cols, R = (int)rows;
    a.SetKernelArg(c.k_smax_rows_dot, 0, sizeof(cl_mem), &yb);
    a.SetKernelArg(c.k_smax_rows_dot, 1, sizeof(cl_mem), &vb);
    a.SetKernelArg(c.k_smax_rows_dot, 2, sizeof(int), &Ci);
    a.SetKernelArg(c.k_smax_rows_dot, 3, sizeof(int), &Ci);
    a.SetKernelArg(c.k_smax_rows_dot, 4, sizeof(cl_mem), &db);
    std::size_t g1 = rows * 64, l1 = 64;
    err = a.EnqueueNDRangeKernel(c.queue, c.k_smax_rows_dot, 1, nullptr, &g1, &l1, 0, nullptr, nullptr);
    if (err == CL_SUCCESS) {
        a.SetKernelArg(c.k_smax_rows_bwd, 0, sizeof(cl_mem), &ob);
        a.SetKernelArg(c.k_smax_rows_bwd, 1, sizeof(cl_mem), &yb);
        a.SetKernelArg(c.k_smax_rows_bwd, 2, sizeof(cl_mem), &vb);
        a.SetKernelArg(c.k_smax_rows_bwd, 3, sizeof(int), &Ci);
        a.SetKernelArg(c.k_smax_rows_bwd, 4, sizeof(int), &Ci);
        a.SetKernelArg(c.k_smax_rows_bwd, 5, sizeof(cl_mem), &db);
        a.SetKernelArg(c.k_smax_rows_bwd, 6, sizeof(int), &R);
        std::size_t g2 = rows * cols, l2 = 64;
        err = a.EnqueueNDRangeKernel(c.queue, c.k_smax_rows_bwd, 1, nullptr, &g2, &l2, 0, nullptr, nullptr);
    }
    if (err == CL_SUCCESS) {
        err = a.EnqueueReadBuffer(c.queue, ob, CL_TRUE, 0, n * sizeof(float), out, 0, nullptr, nullptr);
    }
    a.ReleaseMemObject(yb);
    a.ReleaseMemObject(vb);
    a.ReleaseMemObject(ob);
    a.ReleaseMemObject(db);
    return err == CL_SUCCESS;
}

unsigned gemm_fallback_count() { return g_gemm_fallback.load(std::memory_order_relaxed); }

std::size_t weight_upload_count() { return g_weight_uploads.load(std::memory_order_relaxed); }
void reset_weight_upload_count() { g_weight_uploads.store(0u, std::memory_order_relaxed); }

std::size_t host_vector_upload_count()
{
    return g_hostVecUploads.load(std::memory_order_relaxed);
}
void reset_host_vector_upload_count()
{
    g_hostVecUploads.store(0u, std::memory_order_relaxed);
}

void pool_stats(std::size_t* liveBytes, std::size_t* peakBytes, std::size_t* hits,
                std::size_t* misses)
{
    DevPool& p = dev_pool();
    if (liveBytes != nullptr) { *liveBytes = p.liveBytes; }
    if (peakBytes != nullptr) { *peakBytes = p.peakBytes; }
    if (hits != nullptr) { *hits = p.hits; }
    if (misses != nullptr) { *misses = p.misses; }
}

/* ================== 设备常驻激活（GpuAct）+ 链式 GEMM ================== */

struct GpuAct::State
{
    std::size_t rows = 0, cols = 0, cols_pad = 0;
    std::size_t capBytes = 0;      /* 池给的块大小（分桶后），归还时用 */
    cl_mem buf = nullptr;
    std::string error;

    ~State()
    {
        if (buf != nullptr && api().ok()) { pool_release(buf, capBytes); }
    }
};

GpuAct::GpuAct() = default;
GpuAct::~GpuAct() = default;
GpuAct::GpuAct(GpuAct&& other) noexcept : m_state(std::move(other.m_state)) {}
GpuAct& GpuAct::operator=(GpuAct&& other) noexcept
{
    m_state = std::move(other.m_state);
    return *this;
}

bool GpuAct::resize(std::size_t rows, std::size_t cols)
{
    if (rows == 0 || cols == 0) { return false; }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    const std::size_t cols_pad = roundup(cols, 64);
    if (m_state != nullptr && m_state->buf != nullptr &&
        m_state->rows == rows && m_state->cols_pad == cols_pad) {
        m_state->rows = rows;
        m_state->cols = cols;
        m_state->cols_pad = cols_pad;   /* 复用，只要容量够 */
        return true;
    }
    auto st = std::make_unique<State>();
    st->rows = rows;
    st->cols = cols;
    st->cols_pad = cols_pad;
    const std::size_t bytes = rows * cols_pad * sizeof(float);
    std::size_t cap = 0;
    st->buf = pool_acquire(bytes, &cap);
    st->capBytes = cap;
    if (st->buf == nullptr) {
        st->error = "创建设备激活缓冲失败";
        return false;
    }
    /* **新建的缓冲一律清零**：补齐列如果不初始化，就会带着上一块内存的残值进入
       "按扁平下标遍历"的核（vec_add / tanh / gelu 等），再经 GEMM 的补齐列参与累加 ——
       实测这让"同一输入重复前向"不再逐位相同（MoE 层差 ~5e-5，单 TB 不受影响）。
       清一次的成本是 rows*cols_pad*4 字节的写，只在分配时发生。 */
    {
        /* 池里的块可能比需要的更大（分桶），这里整块清零，避免桶尾的残值被误读 */
        std::vector<float> zeros(cap / sizeof(float), 0.0f);
        if (!write_buf(st->buf, cap, zeros.data())) {
            pool_release(st->buf, cap);
            st->error = "初始化设备激活缓冲失败";
            return false;
        }
    }
    m_state = std::move(st);
    return true;
}

bool GpuAct::zero()
{
    if (m_state == nullptr || m_state->buf == nullptr) { return false; }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    const std::size_t n = m_state->rows * m_state->cols_pad;
    const int Ni = (int)n;
    cl_mem buf = m_state->buf;
    Api& a = api();
    a.SetKernelArg(c.k_zero, 0, sizeof(cl_mem), &buf);
    a.SetKernelArg(c.k_zero, 1, sizeof(int), &Ni);
    std::size_t g = roundup(n, 64), l = 64;
    return a.EnqueueNDRangeKernel(c.queue, c.k_zero, 1, nullptr, &g, &l, 0, nullptr, nullptr) == CL_SUCCESS;
}

bool GpuAct::upload(const float* x)
{
    if (m_state == nullptr || m_state->buf == nullptr || x == nullptr) { return false; }
    const std::size_t rows = m_state->rows, cols = m_state->cols, pad = m_state->cols_pad;
    if (cols != pad) {
        /* 补齐布局：行间与行尾都补 0，kernel 读补齐区不会读到垃圾 */
        std::vector<float> tmp(rows * pad, 0.0f);
        for (std::size_t r = 0; r < rows; r++) {
            std::copy(x + r * cols, x + r * cols + cols, tmp.begin() + r * pad);
        }
        return write_buf(m_state->buf, tmp.size() * sizeof(float), tmp.data());
    }
    return write_buf(m_state->buf, rows * cols * sizeof(float), x);
}

bool GpuAct::download(float* x) const
{
    if (m_state == nullptr || m_state->buf == nullptr || x == nullptr) { return false; }
    const std::size_t rows = m_state->rows, cols = m_state->cols, pad = m_state->cols_pad;
    if (cols != pad) {
        std::vector<float> tmp(rows * pad, 0.0f);
        if (!read_buf(m_state->buf, tmp.size() * sizeof(float), tmp.data())) { return false; }
        for (std::size_t r = 0; r < rows; r++) {
            std::copy(tmp.begin() + r * pad, tmp.begin() + r * pad + cols, x + r * cols);
        }
        return true;
    }
    return read_buf(m_state->buf, rows * cols * sizeof(float), x);
}

bool GpuAct::valid() const { return m_state != nullptr && m_state->buf != nullptr; }
std::size_t GpuAct::rows() const { return m_state ? m_state->rows : 0; }
std::size_t GpuAct::cols() const { return m_state ? m_state->cols : 0; }
std::size_t GpuAct::cols_pad() const { return m_state ? m_state->cols_pad : 0; }
const char* GpuAct::last_error() const { return m_state ? m_state->error.c_str() : "GpuAct 未初始化"; }
void* GpuAct::native_handle() const { return m_state ? (void*)m_state->buf : nullptr; }

bool GpuMatrix::gemm_batch_acc(const GpuAct& x, GpuAct& y)
{
    if (m_state == nullptr || !x.valid() || !y.valid()) { return false; }
    if (x.cols() != cols() || y.cols() != rows() || y.rows() != x.rows()) { return false; }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    const std::size_t kpad = roundup(cols(), 64);
    const int K4 = (int)(kpad / 4);
    const int M = (int)rows(), MPAD = (int)y.cols_pad(), Si = (int)x.rows();
    cl_mem wb = m_state->wbuf, xb = x.m_state->buf, yb = y.m_state->buf;
    a.SetKernelArg(c.k_gemm_acc, 0, sizeof(cl_mem), &wb);
    a.SetKernelArg(c.k_gemm_acc, 1, sizeof(cl_mem), &xb);
    a.SetKernelArg(c.k_gemm_acc, 2, sizeof(cl_mem), &yb);
    a.SetKernelArg(c.k_gemm_acc, 3, sizeof(int), &K4);
    a.SetKernelArg(c.k_gemm_acc, 4, sizeof(int), &M);
    a.SetKernelArg(c.k_gemm_acc, 5, sizeof(int), &Si);
    a.SetKernelArg(c.k_gemm_acc, 6, sizeof(int), &MPAD);
    return launch_gemm2d(c.k_gemm_acc, c.queue, rows(), x.rows()) == CL_SUCCESS;
}

bool GpuMatrix::gemm_batch_t_acc(const GpuAct& dY, const GpuAct& x, bool accumulate)
{
    if (m_state == nullptr || !dY.valid() || !x.valid()) { return false; }
    if (dY.cols() != rows() || x.cols() != cols() || dY.rows() != x.rows()) { return false; }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    const std::size_t kpad = roundup(cols(), 64);
    const std::size_t rpad = roundup(rows(), 64);
    if (!m_state->ensure_mem(m_state->dwbuf, m_state->dwcap,
                             rpad * kpad * sizeof(float), true)) {
        return false;
    }
    Api& a = api();
    const int M4 = (int)(dY.cols_pad() / 4);
    const int K4 = (int)(kpad / 4);
    const int M = (int)rows(), K = (int)cols();
    const int KPAD = (int)kpad, Si = (int)dY.rows();
    cl_mem dyb = dY.m_state->buf, xb = x.m_state->buf, dwb = m_state->dwbuf;
    const int accl = accumulate ? 1 : 0;
    a.SetKernelArg(c.k_gemmt, 0, sizeof(cl_mem), &dyb);
    a.SetKernelArg(c.k_gemmt, 1, sizeof(cl_mem), &xb);
    a.SetKernelArg(c.k_gemmt, 2, sizeof(cl_mem), &dwb);
    a.SetKernelArg(c.k_gemmt, 3, sizeof(int), &M4);
    a.SetKernelArg(c.k_gemmt, 4, sizeof(int), &K4);
    a.SetKernelArg(c.k_gemmt, 5, sizeof(int), &M);
    a.SetKernelArg(c.k_gemmt, 6, sizeof(int), &K);
    a.SetKernelArg(c.k_gemmt, 7, sizeof(int), &KPAD);
    a.SetKernelArg(c.k_gemmt, 8, sizeof(int), &Si);
    a.SetKernelArg(c.k_gemmt, 9, sizeof(int), &accl);
    /* dim1 是 K（列）维，dim0 是 M（行）维；这里只有 dim0 与"行"无关，
       真正随样本数变化的是矩阵 M 的大小，沿用 16 即可。 */
    std::size_t g[2] = {(roundup(rows(), 64) / 64) * 16, (roundup(cols(), 64) / 64) * 16};
    std::size_t l[2] = {16, 16};
    cl_int cerr = a.EnqueueNDRangeKernel(c.queue, c.k_gemmt, 2, nullptr, g, l, 0, nullptr, nullptr);
    /* 调用点自检（CHESS_GPU_DEBUG=1）：把**这一次**调用的参数、输入前几列、结果前几列钉在现场。
       用来判定"设备看到的输入"与"事后回读到的输入"是否同一份。 */
    if (std::getenv("CHESS_GPU_DEBUG") != nullptr) {
        std::vector<gpu::dbg::Snapshot> &log = gpu::dbg::gemmTLog();
        if (log.size() >= 64) { log.erase(log.begin()); }
        log.emplace_back();
        gpu::dbg::Snapshot &sn = log.back();
        sn.valid = (cerr == CL_SUCCESS);
        sn.M4 = M4; sn.K4 = K4; sn.M = M; sn.K = K; sn.KPAD = KPAD; sn.S = Si;
        sn.g0 = (int)g[0]; sn.g1 = (int)g[1];
        sn.rows = rows(); sn.cols = cols(); sn.rpad = rpad; sn.kpad = kpad;
        /* 全部 dY（Si 行 × cols_pad 列） */
        sn.dY.assign((std::size_t)Si * (std::size_t)(M4 * 4), 0.0f);
        if (!read_buf(dY.m_state->buf, sn.dY.size() * sizeof(float), sn.dY.data())) { sn.valid = false; }
        /* X 的前 kCols 列（按真实行跨距逐行取） */
        const std::size_t xstride = x.cols_pad();
        sn.X.assign((std::size_t)Si * gpu::dbg::kCols, 0.0f);
        {
            std::vector<float> xall(xstride * (std::size_t)Si, 0.0f);
            if (read_buf(x.m_state->buf, xall.size() * sizeof(float), xall.data())) {
                for (int s2 = 0; s2 < Si; s2++) {
                    for (std::size_t k2 = 0; k2 < gpu::dbg::kCols; k2++) {
                        sn.X[(std::size_t)s2 * gpu::dbg::kCols + k2] = xall[(std::size_t)s2 * xstride + k2];
                    }
                }
            } else {
                sn.valid = false;
            }
        }
        /* 结果的前 kCols 列 */
        sn.dW.assign((std::size_t)rows() * gpu::dbg::kCols, 0.0f);
        {
            std::vector<float> wall(rpad * kpad, 0.0f);
            if (read_buf(m_state->dwbuf, wall.size() * sizeof(float), wall.data())) {
                for (std::size_t m2 = 0; m2 < rows(); m2++) {
                    for (std::size_t k2 = 0; k2 < gpu::dbg::kCols; k2++) {
                        sn.dW[m2 * gpu::dbg::kCols + k2] = wall[m2 * kpad + k2];
                    }
                }
                /* 小矩阵（门控 wg：E 行）额外留一份**整块**梯度快照，用来刻画"事后被谁改了多少格" */
                if (rows() <= 8) { gpu::dbg::gateSnap() = wall; }
            } else {
                sn.valid = false;
            }
        }
    }
    return cerr == CL_SUCCESS;
}

bool GpuMatrix::gemm_batch_x_acc(const GpuAct& dY, GpuAct& dX)
{
    if (m_state == nullptr || !dY.valid() || !dX.valid()) { return false; }
    if (dY.cols() != rows() || dX.cols() != cols() || dY.rows() != dX.rows()) { return false; }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    const int M4 = (int)(dY.cols_pad() / 4);
    const int K4 = (int)(roundup(cols(), 64) / 4);
    const int M = (int)rows(), K = (int)cols();
    const int KPAD = (int)dX.cols_pad(), Si = (int)dY.rows();
    cl_mem dyb = dY.m_state->buf, wb = m_state->wbuf, dxb = dX.m_state->buf;
    a.SetKernelArg(c.k_gemmx_acc, 0, sizeof(cl_mem), &dyb);
    a.SetKernelArg(c.k_gemmx_acc, 1, sizeof(cl_mem), &wb);
    a.SetKernelArg(c.k_gemmx_acc, 2, sizeof(cl_mem), &dxb);
    a.SetKernelArg(c.k_gemmx_acc, 3, sizeof(int), &M4);
    a.SetKernelArg(c.k_gemmx_acc, 4, sizeof(int), &K4);
    a.SetKernelArg(c.k_gemmx_acc, 5, sizeof(int), &M);
    a.SetKernelArg(c.k_gemmx_acc, 6, sizeof(int), &K);
    a.SetKernelArg(c.k_gemmx_acc, 7, sizeof(int), &Si);
    a.SetKernelArg(c.k_gemmx_acc, 8, sizeof(int), &KPAD);
    return launch_gemm2d(c.k_gemmx_acc, c.queue, cols(), dY.rows()) == CL_SUCCESS;
}

/* tanh 的两段式算子既是 GpuMatrix 的成员（历史 API），也是**自由函数** —— 它们与权重
   无关，DeviceMLP 这类"手上没有权重"的调用方要的正是自由函数。成员只是转调。 */
bool tanh_device(const GpuAct& x, GpuAct& y)
{
    if (!x.valid() || !y.valid()) { return false; }
    if (x.rows() != y.rows() || x.cols() != y.cols()) { return false; }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    const int N = (int)(x.rows() * x.cols_pad());
    cl_mem xb = (cl_mem)x.native_handle(), yb = (cl_mem)y.native_handle();
    a.SetKernelArg(c.k_tanh_into, 0, sizeof(cl_mem), &yb);
    a.SetKernelArg(c.k_tanh_into, 1, sizeof(cl_mem), &xb);
    a.SetKernelArg(c.k_tanh_into, 2, sizeof(int), &N);
    std::size_t g = roundup((std::size_t)N, 64), l = 64;
    return a.EnqueueNDRangeKernel(c.queue, c.k_tanh_into, 1, nullptr, &g, &l, 0, nullptr, nullptr) == CL_SUCCESS;
}

bool tanh_grad_device(const GpuAct& y, const GpuAct& g, GpuAct& dy)
{
    if (!y.valid() || !g.valid() || !dy.valid()) { return false; }
    if (y.rows() != g.rows() || y.cols() != g.cols() ||
        y.rows() != dy.rows() || y.cols() != dy.cols()) { return false; }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    const int N = (int)(y.rows() * y.cols_pad());
    cl_mem yb = (cl_mem)y.native_handle(), gb = (cl_mem)g.native_handle(),
           db = (cl_mem)dy.native_handle();
    a.SetKernelArg(c.k_tanhg_into, 0, sizeof(cl_mem), &db);
    a.SetKernelArg(c.k_tanhg_into, 1, sizeof(cl_mem), &yb);
    a.SetKernelArg(c.k_tanhg_into, 2, sizeof(cl_mem), &gb);
    a.SetKernelArg(c.k_tanhg_into, 3, sizeof(int), &N);
    std::size_t gs = roundup((std::size_t)N, 64), l = 64;
    return a.EnqueueNDRangeKernel(c.queue, c.k_tanhg_into, 1, nullptr, &gs, &l, 0, nullptr, nullptr) == CL_SUCCESS;
}
bool GpuMatrix::tanh_act(const GpuAct& x, GpuAct& y) { return tanh_device(x, y); }

bool GpuMatrix::tanh_grad_act(const GpuAct& y, const GpuAct& g, GpuAct& dy)
{
    return tanh_grad_device(y, g, dy);
}


bool GpuMatrix::tanhnorm_act(const GpuAct& x, const float* bias, GpuAct& o2, GpuAct& o, float r)
{
    if (!x.valid() || !o2.valid() || !o.valid() || bias == nullptr) { return false; }
    if (x.rows() != o2.rows() || x.cols() != o2.cols() ||
        x.rows() != o.rows() || x.cols() != o.cols()) { return false; }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    cl_int err = 0;
    const std::size_t cols = x.cols(), stride = x.cols_pad(), rows = x.rows();
    cl_mem bb = a.CreateBuffer(c.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                               cols * sizeof(float), (void*)bias, &err);
    if (bb == nullptr || err != CL_SUCCESS) {
        if (bb != nullptr) { a.ReleaseMemObject(bb); }
        return false;
    }
    const int COLS = (int)cols, STRIDE = (int)stride;
    cl_mem xb = x.m_state->buf, o2b = o2.m_state->buf, ob = o.m_state->buf;
    const float R = r;
    a.SetKernelArg(c.k_tn_act, 0, sizeof(cl_mem), &o2b);
    a.SetKernelArg(c.k_tn_act, 1, sizeof(cl_mem), &ob);
    a.SetKernelArg(c.k_tn_act, 2, sizeof(cl_mem), &xb);
    a.SetKernelArg(c.k_tn_act, 3, sizeof(cl_mem), &bb);
    a.SetKernelArg(c.k_tn_act, 4, sizeof(float), &R);
    a.SetKernelArg(c.k_tn_act, 5, sizeof(int), &COLS);
    a.SetKernelArg(c.k_tn_act, 6, sizeof(int), &STRIDE);
    std::size_t g = roundup(rows * stride, 64), l = 64;
    err = a.EnqueueNDRangeKernel(c.queue, c.k_tn_act, 1, nullptr, &g, &l, 0, nullptr, nullptr);
    a.ReleaseMemObject(bb);
    return err == CL_SUCCESS;
}

bool GpuMatrix::tanhnorm_grad(const GpuAct& o2, const GpuAct& o, const GpuAct& e,
                              GpuAct& dL, GpuAct& d1, float r)
{
    if (!o2.valid() || !o.valid() || !e.valid() || !dL.valid() || !d1.valid()) { return false; }
    if (o2.rows() != o.rows() || o2.cols() != o.cols() ||
        o2.rows() != e.rows() || o2.cols() != e.cols() ||
        o2.rows() != dL.rows() || o2.cols() != dL.cols() ||
        o2.rows() != d1.rows() || o2.cols() != d1.cols()) { return false; }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    const int COLS = (int)o2.cols(), STRIDE = (int)o2.cols_pad();
    const float R = r;
    cl_mem o2b = o2.m_state->buf, ob = o.m_state->buf, eb = e.m_state->buf;
    cl_mem dlb = dL.m_state->buf, d1b = d1.m_state->buf;
    a.SetKernelArg(c.k_tn_grad, 0, sizeof(cl_mem), &dlb);
    a.SetKernelArg(c.k_tn_grad, 1, sizeof(cl_mem), &d1b);
    a.SetKernelArg(c.k_tn_grad, 2, sizeof(cl_mem), &o2b);
    a.SetKernelArg(c.k_tn_grad, 3, sizeof(cl_mem), &ob);
    a.SetKernelArg(c.k_tn_grad, 4, sizeof(cl_mem), &eb);
    a.SetKernelArg(c.k_tn_grad, 5, sizeof(float), &R);
    a.SetKernelArg(c.k_tn_grad, 6, sizeof(int), &COLS);
    a.SetKernelArg(c.k_tn_grad, 7, sizeof(int), &STRIDE);
    std::size_t g = roundup(o2.rows() * o2.cols_pad(), 64), l = 64;
    return a.EnqueueNDRangeKernel(c.queue, c.k_tn_grad, 1, nullptr, &g, &l, 0, nullptr, nullptr) == CL_SUCCESS;
}

bool GpuMatrix::col_sum(const GpuAct& src, float* acc_host)
{
    if (!src.valid() || acc_host == nullptr) { return false; }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    cl_int err = 0;
    const std::size_t cols = src.cols();
    cl_mem ab = a.CreateBuffer(c.context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                               cols * sizeof(float), (void*)acc_host, &err);
    if (ab == nullptr || err != CL_SUCCESS) {
        if (ab != nullptr) { a.ReleaseMemObject(ab); }
        return false;
    }
    const int ROWS = (int)src.rows(), COLS = (int)cols, STRIDE = (int)src.cols_pad();
    cl_mem sb = src.m_state->buf;
    a.SetKernelArg(c.k_col_sum, 0, sizeof(cl_mem), &ab);
    a.SetKernelArg(c.k_col_sum, 1, sizeof(cl_mem), &sb);
    a.SetKernelArg(c.k_col_sum, 2, sizeof(int), &ROWS);
    a.SetKernelArg(c.k_col_sum, 3, sizeof(int), &COLS);
    a.SetKernelArg(c.k_col_sum, 4, sizeof(int), &STRIDE);
    std::size_t g = roundup(cols, 64), l = 64;
    err = a.EnqueueNDRangeKernel(c.queue, c.k_col_sum, 1, nullptr, &g, &l, 0, nullptr, nullptr);
    if (err == CL_SUCCESS) {
        err = a.EnqueueReadBuffer(c.queue, ab, CL_TRUE, 0, cols * sizeof(float), acc_host, 0, nullptr, nullptr);
    }
    a.ReleaseMemObject(ab);
    return err == CL_SUCCESS;
}


/* ===================== 小矩阵算子 + 设备侧行式 softmax =====================
   这些不进 GpuMatrix（与权重无关），是 attention 的逐 head 小算子：
   每样本一个 N×N 切片（N = d_k = 114）、一个 N 维向量三件套。 */

bool outer_device(const GpuAct& a, const GpuAct& b, GpuAct& out, float scale)
{
    if (!a.valid() || !b.valid() || !out.valid()) { return false; }
    const std::size_t n = a.cols();
    if (a.rows() != b.rows() || a.rows() != out.rows()) { return false; }
    if (b.cols() != n || out.cols() != n * n) { return false; }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a2 = api();
    const int N = (int)n, S = (int)a.rows();
    const int OSTRIDE = (int)out.cols_pad(), ASTRIDE = (int)a.cols_pad(), BSTRIDE = (int)b.cols_pad();
    const float SC = scale;
    cl_mem ob = (cl_mem)out.native_handle(), ab = (cl_mem)a.native_handle(), bb = (cl_mem)b.native_handle();
    a2.SetKernelArg(c.k_small_outer, 0, sizeof(cl_mem), &ob);
    a2.SetKernelArg(c.k_small_outer, 1, sizeof(int), &OSTRIDE);
    a2.SetKernelArg(c.k_small_outer, 2, sizeof(cl_mem), &ab);
    a2.SetKernelArg(c.k_small_outer, 3, sizeof(int), &ASTRIDE);
    a2.SetKernelArg(c.k_small_outer, 4, sizeof(cl_mem), &bb);
    a2.SetKernelArg(c.k_small_outer, 5, sizeof(int), &BSTRIDE);
    a2.SetKernelArg(c.k_small_outer, 6, sizeof(int), &N);
    a2.SetKernelArg(c.k_small_outer, 7, sizeof(int), &S);
    a2.SetKernelArg(c.k_small_outer, 8, sizeof(float), &SC);
    std::size_t g = roundup((std::size_t)a.rows() * n * n, 64), l = 64;
    return a2.EnqueueNDRangeKernel(c.queue, c.k_small_outer, 1, nullptr, &g, &l, 0, nullptr, nullptr) == CL_SUCCESS;
}

bool matvec_device(const GpuAct& m, const GpuAct& x, GpuAct& out, float scale)
{
    if (!m.valid() || !x.valid() || !out.valid()) { return false; }
    const std::size_t n = x.cols();
    if (m.rows() != x.rows() || m.rows() != out.rows() || out.cols() != n || m.cols() != n * n) {
        return false;
    }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a2 = api();
    const int N = (int)n, S = (int)x.rows();
    const int OSTRIDE = (int)out.cols_pad(), MSTRIDE = (int)m.cols_pad(), XSTRIDE = (int)x.cols_pad();
    const float SC = scale;
    cl_mem ob = (cl_mem)out.native_handle(), mb = (cl_mem)m.native_handle(), xb = (cl_mem)x.native_handle();
    a2.SetKernelArg(c.k_small_matvec, 0, sizeof(cl_mem), &ob);
    a2.SetKernelArg(c.k_small_matvec, 1, sizeof(int), &OSTRIDE);
    a2.SetKernelArg(c.k_small_matvec, 2, sizeof(cl_mem), &mb);
    a2.SetKernelArg(c.k_small_matvec, 3, sizeof(int), &MSTRIDE);
    a2.SetKernelArg(c.k_small_matvec, 4, sizeof(cl_mem), &xb);
    a2.SetKernelArg(c.k_small_matvec, 5, sizeof(int), &XSTRIDE);
    a2.SetKernelArg(c.k_small_matvec, 6, sizeof(int), &N);
    a2.SetKernelArg(c.k_small_matvec, 7, sizeof(int), &S);
    a2.SetKernelArg(c.k_small_matvec, 8, sizeof(float), &SC);
    std::size_t g = roundup((std::size_t)x.rows() * n, 64), l = 64;
    return a2.EnqueueNDRangeKernel(c.queue, c.k_small_matvec, 1, nullptr, &g, &l, 0, nullptr, nullptr) == CL_SUCCESS;
}

bool matvec_t_device(const GpuAct& m, const GpuAct& x, GpuAct& out, float scale)
{
    if (!m.valid() || !x.valid() || !out.valid()) { return false; }
    const std::size_t n = x.cols();
    if (m.rows() != x.rows() || m.rows() != out.rows() || out.cols() != n || m.cols() != n * n) {
        return false;
    }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a2 = api();
    const int N = (int)n, S = (int)x.rows();
    const int OSTRIDE = (int)out.cols_pad(), MSTRIDE = (int)m.cols_pad(), XSTRIDE = (int)x.cols_pad();
    const float SC = scale;
    cl_mem ob = (cl_mem)out.native_handle(), mb = (cl_mem)m.native_handle(), xb = (cl_mem)x.native_handle();
    a2.SetKernelArg(c.k_small_matvec_t, 0, sizeof(cl_mem), &ob);
    a2.SetKernelArg(c.k_small_matvec_t, 1, sizeof(int), &OSTRIDE);
    a2.SetKernelArg(c.k_small_matvec_t, 2, sizeof(cl_mem), &mb);
    a2.SetKernelArg(c.k_small_matvec_t, 3, sizeof(int), &MSTRIDE);
    a2.SetKernelArg(c.k_small_matvec_t, 4, sizeof(cl_mem), &xb);
    a2.SetKernelArg(c.k_small_matvec_t, 5, sizeof(int), &XSTRIDE);
    a2.SetKernelArg(c.k_small_matvec_t, 6, sizeof(int), &N);
    a2.SetKernelArg(c.k_small_matvec_t, 7, sizeof(int), &S);
    a2.SetKernelArg(c.k_small_matvec_t, 8, sizeof(float), &SC);
    std::size_t g = roundup((std::size_t)x.rows() * n, 64), l = 64;
    return a2.EnqueueNDRangeKernel(c.queue, c.k_small_matvec_t, 1, nullptr, &g, &l, 0, nullptr, nullptr) == CL_SUCCESS;
}

bool copy_cols_device(const GpuAct& src, GpuAct& dst, std::size_t soff, std::size_t doff,
                      std::size_t cols, float scale)
{
    if (!src.valid() || !dst.valid() || src.rows() != dst.rows()) { return false; }
    if (soff + cols > src.cols() || doff + cols > dst.cols()) { return false; }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a2 = api();
    const int DSTRIDE = (int)dst.cols_pad(), SSTRIDE = (int)src.cols_pad();
    const int DOFF = (int)doff, SOFF = (int)soff, COLS = (int)cols, S = (int)src.rows();
    const float SC = scale;
    cl_mem db = (cl_mem)dst.native_handle(), sb = (cl_mem)src.native_handle();
    a2.SetKernelArg(c.k_copy_cols, 0, sizeof(cl_mem), &db);
    a2.SetKernelArg(c.k_copy_cols, 1, sizeof(int), &DSTRIDE);
    a2.SetKernelArg(c.k_copy_cols, 2, sizeof(int), &DOFF);
    a2.SetKernelArg(c.k_copy_cols, 3, sizeof(cl_mem), &sb);
    a2.SetKernelArg(c.k_copy_cols, 4, sizeof(int), &SSTRIDE);
    a2.SetKernelArg(c.k_copy_cols, 5, sizeof(int), &SOFF);
    a2.SetKernelArg(c.k_copy_cols, 6, sizeof(int), &COLS);
    a2.SetKernelArg(c.k_copy_cols, 7, sizeof(int), &S);
    a2.SetKernelArg(c.k_copy_cols, 8, sizeof(float), &SC);
    std::size_t g = roundup(src.rows() * cols, 64), l = 64;
    return a2.EnqueueNDRangeKernel(c.queue, c.k_copy_cols, 1, nullptr, &g, &l, 0, nullptr, nullptr) == CL_SUCCESS;
}

/* 设备侧行式 softmax（GpuAct 版）：整块留在显存，只有调用方显式 download 才回主机。 */
bool softmax_rows_act(const GpuAct& x, GpuAct& y)
{
    if (!x.valid() || !y.valid()) { return false; }
    if (x.rows() != y.rows() || x.cols() != y.cols()) { return false; }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a2 = api();
    const int COLS = (int)x.cols(), STRIDE = (int)x.cols_pad(), S = (int)x.rows();
    cl_mem st = ctx_scratch(x.rows() * 2 * sizeof(float));
    if (st == nullptr) { return false; }
    cl_mem xb = (cl_mem)x.native_handle(), yb = (cl_mem)y.native_handle();
    a2.SetKernelArg(c.k_smax_rows_stats, 0, sizeof(cl_mem), &xb);
    a2.SetKernelArg(c.k_smax_rows_stats, 1, sizeof(int), &COLS);
    a2.SetKernelArg(c.k_smax_rows_stats, 2, sizeof(int), &STRIDE);
    a2.SetKernelArg(c.k_smax_rows_stats, 3, sizeof(cl_mem), &st);
    std::size_t g1 = (std::size_t)S * 64, l1 = 64;
    cl_int err = a2.EnqueueNDRangeKernel(c.queue, c.k_smax_rows_stats, 1, nullptr, &g1, &l1, 0, nullptr, nullptr);
    if (err != CL_SUCCESS) { return false; }
    a2.SetKernelArg(c.k_smax_rows_apply, 0, sizeof(cl_mem), &yb);
    a2.SetKernelArg(c.k_smax_rows_apply, 1, sizeof(cl_mem), &xb);
    a2.SetKernelArg(c.k_smax_rows_apply, 2, sizeof(int), &COLS);
    a2.SetKernelArg(c.k_smax_rows_apply, 3, sizeof(int), &STRIDE);
    a2.SetKernelArg(c.k_smax_rows_apply, 4, sizeof(cl_mem), &st);
    a2.SetKernelArg(c.k_smax_rows_apply, 5, sizeof(int), &S);
    std::size_t g2 = roundup(x.rows() * x.cols(), 64), l2 = 64;
    return a2.EnqueueNDRangeKernel(c.queue, c.k_smax_rows_apply, 1, nullptr, &g2, &l2, 0, nullptr, nullptr) == CL_SUCCESS;
}

bool softmax_rows_bwd_act(const GpuAct& y, const GpuAct& v, GpuAct& out)
{
    if (!y.valid() || !v.valid() || !out.valid()) { return false; }
    if (y.rows() != v.rows() || y.cols() != v.cols() ||
        y.rows() != out.rows() || y.cols() != out.cols()) { return false; }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a2 = api();
    const int COLS = (int)y.cols(), STRIDE = (int)y.cols_pad(), S = (int)y.rows();
    cl_mem dt = ctx_scratch(y.rows() * sizeof(float));
    if (dt == nullptr) { return false; }
    cl_mem yb = (cl_mem)y.native_handle(), vb = (cl_mem)v.native_handle(), ob = (cl_mem)out.native_handle();
    a2.SetKernelArg(c.k_smax_rows_dot, 0, sizeof(cl_mem), &yb);
    a2.SetKernelArg(c.k_smax_rows_dot, 1, sizeof(cl_mem), &vb);
    a2.SetKernelArg(c.k_smax_rows_dot, 2, sizeof(int), &COLS);
    a2.SetKernelArg(c.k_smax_rows_dot, 3, sizeof(int), &STRIDE);
    a2.SetKernelArg(c.k_smax_rows_dot, 4, sizeof(cl_mem), &dt);
    std::size_t g1 = (std::size_t)S * 64, l1 = 64;
    cl_int err = a2.EnqueueNDRangeKernel(c.queue, c.k_smax_rows_dot, 1, nullptr, &g1, &l1, 0, nullptr, nullptr);
    if (err != CL_SUCCESS) { return false; }
    a2.SetKernelArg(c.k_smax_rows_bwd, 0, sizeof(cl_mem), &ob);
    a2.SetKernelArg(c.k_smax_rows_bwd, 1, sizeof(cl_mem), &yb);
    a2.SetKernelArg(c.k_smax_rows_bwd, 2, sizeof(cl_mem), &vb);
    a2.SetKernelArg(c.k_smax_rows_bwd, 3, sizeof(int), &COLS);
    a2.SetKernelArg(c.k_smax_rows_bwd, 4, sizeof(int), &STRIDE);
    a2.SetKernelArg(c.k_smax_rows_bwd, 5, sizeof(cl_mem), &dt);
    a2.SetKernelArg(c.k_smax_rows_bwd, 6, sizeof(int), &S);
    std::size_t g2 = roundup(y.rows() * y.cols(), 64), l2 = 64;
    return a2.EnqueueNDRangeKernel(c.queue, c.k_smax_rows_bwd, 1, nullptr, &g2, &l2, 0, nullptr, nullptr) == CL_SUCCESS;
}


/* ===================== MoE 路由 / gather-scatter ===================== */

/* [A1] bias 的设备常驻版与主机指针版共用一个内核发起路径 */
namespace {

bool addBiasImpl(GpuAct& x, cl_mem bb)
{
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    const int STRIDE = (int)x.cols_pad(), COLS = (int)x.cols(), S = (int)x.rows();
    cl_mem xb = (cl_mem)x.native_handle();
    a.SetKernelArg(c.k_add_bias, 0, sizeof(cl_mem), &xb);
    a.SetKernelArg(c.k_add_bias, 1, sizeof(int), &STRIDE);
    a.SetKernelArg(c.k_add_bias, 2, sizeof(cl_mem), &bb);
    a.SetKernelArg(c.k_add_bias, 3, sizeof(int), &COLS);
    a.SetKernelArg(c.k_add_bias, 4, sizeof(int), &S);
    std::size_t g = roundup(x.rows() * COLS, 64), l = 64;
    return a.EnqueueNDRangeKernel(c.queue, c.k_add_bias, 1, nullptr, &g, &l, 0, nullptr,
                                  nullptr) == CL_SUCCESS;
}

}  // namespace

bool add_bias(GpuAct& x, const float* bias)
{
    if (!x.valid() || bias == nullptr) { return false; }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    cl_int err = 0;
    const std::size_t cols = x.cols();
    g_hostVecUploads.fetch_add(1u, std::memory_order_relaxed);
    cl_mem bb = a.CreateBuffer(c.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                               cols * sizeof(float), (void*)bias, &err);
    if (bb == nullptr || err != CL_SUCCESS) {
        if (bb != nullptr) { a.ReleaseMemObject(bb); }
        return false;
    }
    const bool ok = addBiasImpl(x, bb);
    a.ReleaseMemObject(bb);
    return ok;
}

bool add_bias_dev(GpuAct& x, const GpuAct& biasDev)
{
    if (!x.valid() || !biasDev.valid() || biasDev.cols() != x.cols()) { return false; }
    return addBiasImpl(x, (cl_mem)biasDev.native_handle());
}

bool moe_route(const GpuAct& gate, GpuAct& idx, GpuAct& val, std::size_t experts)
{
    if (!gate.valid() || !idx.valid() || !val.valid()) { return false; }
    if (idx.rows() != gate.rows() || val.rows() != gate.rows()) { return false; }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    const int GSTRIDE = (int)gate.cols_pad(), IST = (int)idx.cols_pad();
    const int E = (int)experts, S = (int)gate.rows();
    cl_mem gb = (cl_mem)gate.native_handle(), ib = (cl_mem)idx.native_handle(),
           vb = (cl_mem)val.native_handle();
    a.SetKernelArg(c.k_moe_route, 0, sizeof(cl_mem), &gb);
    a.SetKernelArg(c.k_moe_route, 1, sizeof(int), &GSTRIDE);
    a.SetKernelArg(c.k_moe_route, 2, sizeof(cl_mem), &ib);
    a.SetKernelArg(c.k_moe_route, 3, sizeof(cl_mem), &vb);
    a.SetKernelArg(c.k_moe_route, 4, sizeof(int), &IST);
    a.SetKernelArg(c.k_moe_route, 5, sizeof(int), &E);
    a.SetKernelArg(c.k_moe_route, 6, sizeof(int), &S);
    std::size_t g = roundup(gate.rows(), 64), l = 64;
    return a.EnqueueNDRangeKernel(c.queue, c.k_moe_route, 1, nullptr, &g, &l, 0, nullptr, nullptr) == CL_SUCCESS;
}

bool moe_order(const GpuAct& idx, GpuAct& order, GpuAct& count)
{
    if (!idx.valid() || !order.valid() || !count.valid()) { return false; }
    if (order.rows() != count.rows() || order.cols() < idx.rows()) { return false; }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    const int OSTR = (int)order.cols_pad(), CSTR = (int)count.cols_pad();
    const int IST = (int)idx.cols_pad(), S = (int)idx.rows();
    cl_mem ob = (cl_mem)order.native_handle(), cb = (cl_mem)count.native_handle(),
           ib = (cl_mem)idx.native_handle();
    a.SetKernelArg(c.k_moe_order, 0, sizeof(cl_mem), &ob);
    a.SetKernelArg(c.k_moe_order, 1, sizeof(int), &OSTR);
    a.SetKernelArg(c.k_moe_order, 2, sizeof(cl_mem), &cb);
    a.SetKernelArg(c.k_moe_order, 3, sizeof(int), &CSTR);
    a.SetKernelArg(c.k_moe_order, 4, sizeof(cl_mem), &ib);
    a.SetKernelArg(c.k_moe_order, 5, sizeof(int), &IST);
    a.SetKernelArg(c.k_moe_order, 6, sizeof(int), &S);
    std::size_t g = order.rows(), l = order.rows();
    return a.EnqueueNDRangeKernel(c.queue, c.k_moe_order, 1, nullptr, &g, &l, 0, nullptr, nullptr) == CL_SUCCESS;
}

bool moe_slot(const GpuAct& idx, GpuAct& slot)
{
    if (!idx.valid() || !slot.valid() || slot.rows() != idx.rows()) { return false; }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    const int SLT = (int)slot.cols_pad(), IST = (int)idx.cols_pad(), S = (int)idx.rows();
    cl_mem sb = (cl_mem)slot.native_handle(), ib = (cl_mem)idx.native_handle();
    a.SetKernelArg(c.k_moe_slot, 0, sizeof(cl_mem), &sb);
    a.SetKernelArg(c.k_moe_slot, 1, sizeof(int), &SLT);
    a.SetKernelArg(c.k_moe_slot, 2, sizeof(cl_mem), &ib);
    a.SetKernelArg(c.k_moe_slot, 3, sizeof(int), &IST);
    a.SetKernelArg(c.k_moe_slot, 4, sizeof(int), &S);
    std::size_t g = roundup(idx.rows(), 64), l = 64;
    return a.EnqueueNDRangeKernel(c.queue, c.k_moe_slot, 1, nullptr, &g, &l, 0, nullptr, nullptr) == CL_SUCCESS;
}

bool moe_gather(const GpuAct& src, GpuAct& dst, const GpuAct& order, std::size_t count,
                std::size_t orderOffset, const GpuAct* rowScale)
{
    if (!src.valid() || !dst.valid() || !order.valid()) { return false; }
    if (count == 0) { return true; }
    if (dst.rows() < count || dst.cols() != src.cols()) { return false; }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    const int DSTRIDE = (int)dst.cols_pad(), SSTRIDE = (int)src.cols_pad();
    const int ROWSg = (int)count;
    const int OSTR = (int)order.cols_pad(), ROW = (int)orderOffset, COLS = (int)src.cols();
    const int SCLR = rowScale != nullptr ? (int)rowScale->cols_pad() : 1;
    cl_mem db = (cl_mem)dst.native_handle(), sb = (cl_mem)src.native_handle(),
           ob = (cl_mem)order.native_handle();
    cl_mem scb = rowScale != nullptr ? (cl_mem)rowScale->native_handle() : nullptr;
    a.SetKernelArg(c.k_moe_gather, 0, sizeof(cl_mem), &db);
    a.SetKernelArg(c.k_moe_gather, 1, sizeof(int), &DSTRIDE);
    a.SetKernelArg(c.k_moe_gather, 2, sizeof(cl_mem), &sb);
    a.SetKernelArg(c.k_moe_gather, 3, sizeof(int), &SSTRIDE);
    a.SetKernelArg(c.k_moe_gather, 4, sizeof(cl_mem), &ob);
    a.SetKernelArg(c.k_moe_gather, 5, sizeof(int), &OSTR);
    a.SetKernelArg(c.k_moe_gather, 6, sizeof(int), &ROW);
    a.SetKernelArg(c.k_moe_gather, 7, sizeof(cl_mem), &scb);
    a.SetKernelArg(c.k_moe_gather, 8, sizeof(int), &SCLR);
    a.SetKernelArg(c.k_moe_gather, 9, sizeof(int), &COLS);
    a.SetKernelArg(c.k_moe_gather, 10, sizeof(int), &ROWSg);
    std::size_t g = roundup(count * src.cols(), 64), l = 64;
    return a.EnqueueNDRangeKernel(c.queue, c.k_moe_gather, 1, nullptr, &g, &l, 0, nullptr, nullptr) == CL_SUCCESS;
}

bool moe_scatter(const GpuAct& src, GpuAct& dst, const GpuAct& slot, const GpuAct& idx,
                 std::size_t expert, const GpuAct* rowScale)
{
    if (!src.valid() || !dst.valid() || !slot.valid() || !idx.valid()) { return false; }
    if (dst.cols() != src.cols() || idx.rows() != dst.rows() || slot.rows() != dst.rows()) {
        return false;
    }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    const int DSTRIDE = (int)dst.cols_pad(), SSTRIDE = (int)src.cols_pad();
    const int SLT = (int)slot.cols_pad(), IST = (int)idx.cols_pad();
    const int SCLR = rowScale != nullptr ? (int)rowScale->cols_pad() : 1;
    const int EXPERT = (int)expert, COLS = (int)src.cols(), S = (int)dst.rows();
    cl_mem db = (cl_mem)dst.native_handle(), sb = (cl_mem)src.native_handle(),
           slb = (cl_mem)slot.native_handle(), ib = (cl_mem)idx.native_handle();
    cl_mem scb = rowScale != nullptr ? (cl_mem)rowScale->native_handle() : nullptr;
    a.SetKernelArg(c.k_moe_scatter, 0, sizeof(cl_mem), &db);
    a.SetKernelArg(c.k_moe_scatter, 1, sizeof(int), &DSTRIDE);
    a.SetKernelArg(c.k_moe_scatter, 2, sizeof(cl_mem), &sb);
    a.SetKernelArg(c.k_moe_scatter, 3, sizeof(int), &SSTRIDE);
    a.SetKernelArg(c.k_moe_scatter, 4, sizeof(cl_mem), &slb);
    a.SetKernelArg(c.k_moe_scatter, 5, sizeof(int), &SLT);
    a.SetKernelArg(c.k_moe_scatter, 6, sizeof(cl_mem), &ib);
    a.SetKernelArg(c.k_moe_scatter, 7, sizeof(int), &IST);
    a.SetKernelArg(c.k_moe_scatter, 8, sizeof(cl_mem), &scb);
    a.SetKernelArg(c.k_moe_scatter, 9, sizeof(int), &SCLR);
    a.SetKernelArg(c.k_moe_scatter, 10, sizeof(int), &EXPERT);
    a.SetKernelArg(c.k_moe_scatter, 11, sizeof(int), &COLS);
    a.SetKernelArg(c.k_moe_scatter, 12, sizeof(int), &S);
    std::size_t g = roundup(dst.rows() * src.cols(), 64), l = 64;
    return a.EnqueueNDRangeKernel(c.queue, c.k_moe_scatter, 1, nullptr, &g, &l, 0, nullptr, nullptr) == CL_SUCCESS;
}

bool scale_rows(const GpuAct& x, const GpuAct& rowScale, GpuAct& y)
{
    if (!x.valid() || !rowScale.valid() || !y.valid()) { return false; }
    if (x.rows() != y.rows() || x.cols() != y.cols() || rowScale.rows() != x.rows()) { return false; }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    const int YSTRIDE = (int)y.cols_pad(), XSTRIDE = (int)x.cols_pad();
    const int SCLR = (int)rowScale.cols_pad();
    const int COLS = (int)x.cols(), S = (int)x.rows();
    cl_mem yb = (cl_mem)y.native_handle(), xb = (cl_mem)x.native_handle(),
           sb = (cl_mem)rowScale.native_handle();
    a.SetKernelArg(c.k_scale_rows, 0, sizeof(cl_mem), &yb);
    a.SetKernelArg(c.k_scale_rows, 1, sizeof(int), &YSTRIDE);
    a.SetKernelArg(c.k_scale_rows, 2, sizeof(cl_mem), &xb);
    a.SetKernelArg(c.k_scale_rows, 3, sizeof(int), &XSTRIDE);
    a.SetKernelArg(c.k_scale_rows, 4, sizeof(cl_mem), &sb);
    a.SetKernelArg(c.k_scale_rows, 5, sizeof(int), &SCLR);
    a.SetKernelArg(c.k_scale_rows, 6, sizeof(int), &COLS);
    a.SetKernelArg(c.k_scale_rows, 7, sizeof(int), &S);
    std::size_t g = roundup(x.rows() * x.cols(), 64), l = 64;
    return a.EnqueueNDRangeKernel(c.queue, c.k_scale_rows, 1, nullptr, &g, &l, 0, nullptr, nullptr) == CL_SUCCESS;
}

bool row_dot(const GpuAct& a0, const GpuAct& b0, GpuAct& out)
{
    if (!a0.valid() || !b0.valid() || !out.valid()) { return false; }
    if (a0.rows() != b0.rows() || a0.cols() != b0.cols() || out.rows() != a0.rows()) { return false; }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    const int OSTR = (int)out.cols_pad(), ASTRIDE = (int)a0.cols_pad(), BSTRIDE = (int)b0.cols_pad();
    const int COLS = (int)a0.cols(), S = (int)a0.rows();
    cl_mem ob = (cl_mem)out.native_handle(), ab = (cl_mem)a0.native_handle(),
           bb = (cl_mem)b0.native_handle();
    a.SetKernelArg(c.k_row_dot, 0, sizeof(cl_mem), &ob);
    a.SetKernelArg(c.k_row_dot, 1, sizeof(int), &OSTR);
    a.SetKernelArg(c.k_row_dot, 2, sizeof(cl_mem), &ab);
    a.SetKernelArg(c.k_row_dot, 3, sizeof(int), &ASTRIDE);
    a.SetKernelArg(c.k_row_dot, 4, sizeof(cl_mem), &bb);
    a.SetKernelArg(c.k_row_dot, 5, sizeof(int), &BSTRIDE);
    a.SetKernelArg(c.k_row_dot, 6, sizeof(int), &COLS);
    a.SetKernelArg(c.k_row_dot, 7, sizeof(int), &S);
    std::size_t g = roundup(a0.rows(), 64), l = 64;
    return a.EnqueueNDRangeKernel(c.queue, c.k_row_dot, 1, nullptr, &g, &l, 0, nullptr, nullptr) == CL_SUCCESS;
}

/* OUT[r] = Σ_c x[r][c]（行和；out 的形状是 (rows, 1)） */
bool row_sum(const GpuAct& x, GpuAct& out)
{
    if (!x.valid() || !out.valid() || out.rows() != x.rows() || out.cols() != 1) { return false; }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    const int COLS = (int)x.cols(), STRIDE = (int)x.cols_pad();
    cl_mem ob = (cl_mem)out.native_handle(), xb = (cl_mem)x.native_handle();
    a.SetKernelArg(c.k_row_sum, 0, sizeof(cl_mem), &ob);
    a.SetKernelArg(c.k_row_sum, 1, sizeof(cl_mem), &xb);
    a.SetKernelArg(c.k_row_sum, 2, sizeof(int), &COLS);
    a.SetKernelArg(c.k_row_sum, 3, sizeof(int), &STRIDE);
    std::size_t g = (std::size_t)x.rows() * 64, l = 64;
    return a.EnqueueNDRangeKernel(c.queue, c.k_row_sum, 1, nullptr, &g, &l, 0, nullptr, nullptr) == CL_SUCCESS;
}

/* d = −t/p（生产 CrossEntropy::df 的逐字口径；喂给"最后一层是 Softmax"的头） */
bool ce_raw_grad(const GpuAct& p, const GpuAct& t, GpuAct& d)
{
    if (!p.valid() || !t.valid() || !d.valid()) { return false; }
    if (p.rows() != t.rows() || p.cols() != t.cols() || d.rows() != p.rows() || d.cols() != p.cols()) {
        return false;
    }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    const int COLS = (int)p.cols(), STRIDE = (int)p.cols_pad();
    const int ROWS = (int)p.rows();
    cl_mem db = (cl_mem)d.native_handle(), pb = (cl_mem)p.native_handle(),
           tb = (cl_mem)t.native_handle();
    a.SetKernelArg(c.k_ce_raw, 0, sizeof(cl_mem), &db);
    a.SetKernelArg(c.k_ce_raw, 1, sizeof(cl_mem), &pb);
    a.SetKernelArg(c.k_ce_raw, 2, sizeof(cl_mem), &tb);
    a.SetKernelArg(c.k_ce_raw, 3, sizeof(int), &COLS);
    a.SetKernelArg(c.k_ce_raw, 4, sizeof(int), &STRIDE);
    a.SetKernelArg(c.k_ce_raw, 5, sizeof(int), &ROWS);
    std::size_t g = roundup((std::size_t)ROWS * (std::size_t)COLS, 64), l = 64;
    return a.EnqueueNDRangeKernel(c.queue, c.k_ce_raw, 1, nullptr, &g, &l, 0, nullptr, nullptr) == CL_SUCCESS;
}

/* d[r][c] = p[r][c]·Σ_k t[r][k] − t[r][c]（= 生产 CE::df + Softmax 雅可比转置的复合） */
bool ce_logit_grad(const GpuAct& p, const GpuAct& t, const GpuAct& sumT, GpuAct& d)
{
    if (!p.valid() || !t.valid() || !sumT.valid() || !d.valid()) { return false; }
    if (p.rows() != t.rows() || p.cols() != t.cols() || d.rows() != p.rows() || d.cols() != p.cols()) {
        return false;
    }
    if (sumT.rows() != p.rows()) { return false; }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    const int COLS = (int)p.cols(), STRIDE = (int)p.cols_pad();
    const int ROWS = (int)p.rows();
    const int SUMSTR = (int)sumT.cols_pad();
    cl_mem db = (cl_mem)d.native_handle(), pb = (cl_mem)p.native_handle(),
           tb = (cl_mem)t.native_handle(), sb = (cl_mem)sumT.native_handle();
    a.SetKernelArg(c.k_ce_grad, 0, sizeof(cl_mem), &db);
    a.SetKernelArg(c.k_ce_grad, 1, sizeof(cl_mem), &pb);
    a.SetKernelArg(c.k_ce_grad, 2, sizeof(cl_mem), &tb);
    a.SetKernelArg(c.k_ce_grad, 3, sizeof(cl_mem), &sb);
    a.SetKernelArg(c.k_ce_grad, 4, sizeof(int), &COLS);
    a.SetKernelArg(c.k_ce_grad, 5, sizeof(int), &STRIDE);
    a.SetKernelArg(c.k_ce_grad, 6, sizeof(int), &SUMSTR);
    a.SetKernelArg(c.k_ce_grad, 7, sizeof(int), &ROWS);
    std::size_t g = roundup((std::size_t)ROWS * (std::size_t)COLS, 64), l = 64;
    return a.EnqueueNDRangeKernel(c.queue, c.k_ce_grad, 1, nullptr, &g, &l, 0, nullptr, nullptr) == CL_SUCCESS;
}

/* MoE 辅助负载损失的梯度：dz 与 xBar 都在设备上算，dz⊗xBar 累加进门控权重梯度。 */
bool moe_aux_grad(GpuMatrix& wg, const GpuAct& gate, const GpuAct& idx, const GpuAct& counts,
                  const GpuAct& xin, std::size_t experts, float coef, float* dzHost)
{
    if (!gate.valid() || !idx.valid() || !counts.valid() || !xin.valid()) { return false; }
    if (!(coef > 0.0f)) { return true; }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    const std::size_t E = experts, S = gate.rows(), D = xin.cols();
    if (E == 0 || S == 0 || D == 0) { return false; }

    /* 三块小缓冲：probSum(E)、xBar(1×D)、dz(E)。都走分桶池，反复调用不产生新分配。 */
    GpuAct probSum, xBar, dz;
    if (!probSum.resize(E, 1) || !xBar.resize(1, D) || !dz.resize(E, 1)) { return false; }

    const int GSTRIDE = (int)gate.cols_pad(), IST = (int)idx.cols_pad();
    const int XSTRIDE = (int)xin.cols_pad(), Ei = (int)E, Si = (int)S, Di = (int)D;
    cl_mem gateb = (cl_mem)gate.native_handle(), idxb = (cl_mem)idx.native_handle();
    cl_mem xb = (cl_mem)xin.native_handle();
    cl_mem psb = (cl_mem)probSum.native_handle(), bxb = (cl_mem)xBar.native_handle(),
           dzb = (cl_mem)dz.native_handle(), cntb = (cl_mem)counts.native_handle();

    a.SetKernelArg(c.k_aux_stats, 0, sizeof(cl_mem), &gateb);
    a.SetKernelArg(c.k_aux_stats, 1, sizeof(int), &GSTRIDE);
    a.SetKernelArg(c.k_aux_stats, 2, sizeof(cl_mem), &idxb);
    a.SetKernelArg(c.k_aux_stats, 3, sizeof(int), &IST);
    a.SetKernelArg(c.k_aux_stats, 4, sizeof(int), &Ei);
    a.SetKernelArg(c.k_aux_stats, 5, sizeof(int), &Si);
    const int PSSTR = (int)probSum.cols_pad();
    a.SetKernelArg(c.k_aux_stats, 6, sizeof(cl_mem), &psb);
    a.SetKernelArg(c.k_aux_stats, 7, sizeof(int), &PSSTR);
    a.SetKernelArg(c.k_aux_stats, 8, sizeof(cl_mem), &xb);
    a.SetKernelArg(c.k_aux_stats, 9, sizeof(int), &XSTRIDE);
    a.SetKernelArg(c.k_aux_stats, 10, sizeof(cl_mem), &bxb);
    a.SetKernelArg(c.k_aux_stats, 11, sizeof(int), &Di);
    std::size_t g1 = roundup(D > E ? D : E, 64), l1 = 64;
    if (a.EnqueueNDRangeKernel(c.queue, c.k_aux_stats, 1, nullptr, &g1, &l1, 0, nullptr, nullptr) !=
        CL_SUCCESS) {
        return false;
    }

    const float coefF = coef;
    const int DZSTR = (int)dz.cols_pad(), CNTSTR = (int)counts.cols_pad();
    a.SetKernelArg(c.k_aux_dz, 0, sizeof(cl_mem), &dzb);
    a.SetKernelArg(c.k_aux_dz, 1, sizeof(int), &DZSTR);
    a.SetKernelArg(c.k_aux_dz, 2, sizeof(cl_mem), &psb);
    a.SetKernelArg(c.k_aux_dz, 3, sizeof(int), &PSSTR);
    a.SetKernelArg(c.k_aux_dz, 4, sizeof(cl_mem), &cntb);
    a.SetKernelArg(c.k_aux_dz, 5, sizeof(int), &CNTSTR);
    a.SetKernelArg(c.k_aux_dz, 6, sizeof(int), &Ei);
    a.SetKernelArg(c.k_aux_dz, 7, sizeof(int), &Si);
    a.SetKernelArg(c.k_aux_dz, 8, sizeof(float), &coefF);
    std::size_t g2 = 64, l2 = 64;
    if (a.EnqueueNDRangeKernel(c.queue, c.k_aux_dz, 1, nullptr, &g2, &l2, 0, nullptr, nullptr) !=
        CL_SUCCESS) {
        return false;
    }

    if (!wg.aux_outer_add(dz, xBar)) { return false; }
    if (dzHost != nullptr) { return dz.download(dzHost); }
    return true;
}

/* out = a − b（逐元素；两者必须是同形状的 GpuAct，补零布局一致） */
bool sub_device(const GpuAct& a0, const GpuAct& b0, GpuAct& out)
{
    if (!a0.valid() || !b0.valid() || !out.valid()) { return false; }
    if (a0.rows() != b0.rows() || a0.cols() != b0.cols()) { return false; }
    if (out.rows() != a0.rows() || out.cols() != a0.cols()) { return false; }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& api2 = api();
    const int N = (int)(a0.rows() * a0.cols_pad());
    cl_mem ob = (cl_mem)out.native_handle(), ab = (cl_mem)a0.native_handle(),
           bb = (cl_mem)b0.native_handle();
    api2.SetKernelArg(c.k_sub, 0, sizeof(cl_mem), &ob);
    api2.SetKernelArg(c.k_sub, 1, sizeof(cl_mem), &ab);
    api2.SetKernelArg(c.k_sub, 2, sizeof(cl_mem), &bb);
    api2.SetKernelArg(c.k_sub, 3, sizeof(int), &N);
    std::size_t g = roundup((std::size_t)N, 64), l = 64;
    return api2.EnqueueNDRangeKernel(c.queue, c.k_sub, 1, nullptr, &g, &l, 0, nullptr, nullptr) == CL_SUCCESS;
}

bool put_indexed(GpuAct& out, const GpuAct& idx, const GpuAct& vals, std::size_t experts)
{    if (!out.valid() || !idx.valid() || !vals.valid()) { return false; }
    if (idx.rows() != out.rows() || vals.rows() != out.rows()) { return false; }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    const int OSTR = (int)out.cols_pad(), IST = (int)idx.cols_pad(), VSTR = (int)vals.cols_pad();
    const int E = (int)experts, S = (int)out.rows();
    cl_mem ob = (cl_mem)out.native_handle(), ib = (cl_mem)idx.native_handle(),
           vb = (cl_mem)vals.native_handle();
    a.SetKernelArg(c.k_put_indexed, 0, sizeof(cl_mem), &ob);
    a.SetKernelArg(c.k_put_indexed, 1, sizeof(int), &OSTR);
    a.SetKernelArg(c.k_put_indexed, 2, sizeof(cl_mem), &ib);
    a.SetKernelArg(c.k_put_indexed, 3, sizeof(int), &IST);
    a.SetKernelArg(c.k_put_indexed, 4, sizeof(cl_mem), &vb);
    a.SetKernelArg(c.k_put_indexed, 5, sizeof(int), &VSTR);
    a.SetKernelArg(c.k_put_indexed, 6, sizeof(int), &E);
    a.SetKernelArg(c.k_put_indexed, 7, sizeof(int), &S);
    std::size_t g = roundup(out.rows(), 64), l = 64;
    return a.EnqueueNDRangeKernel(c.queue, c.k_put_indexed, 1, nullptr, &g, &l, 0, nullptr, nullptr) == CL_SUCCESS;
}

/* ===================== top-k 选择（现有内核的组合） ===================== */

/* 常量行 bes 的初始化：先清零（GpuAct 新建时也是零），再用 add_bias 把同一个标量加到
   每一行的第 0 列 —— 于是 ones/big 每行都是同一个值，不需要新的广播内核。 */
bool MoETopKScratch::resize(std::size_t rows, std::size_t experts)
{
    if (rows == 0 || experts == 0) { return false; }
    const bool ok = score.resize(rows, experts) && mask.resize(rows, experts) &&
                    ohe.resize(rows, experts) && idx1.resize(rows, 1) &&
                    val1.resize(rows, 1) && dot.resize(rows, 1) && ones.resize(rows, 1) &&
                    big.resize(rows, 1);
    if (!ok) { return false; }
    const float one = 1.0f;
    if (!ones.zero() || !add_bias(ones, &one)) { return false; }
    const float huge = 1e30f;
    return big.zero() && add_bias(big, &huge);
}

/* 逐槽 argmax + 掩码 = top-k（口径见 backend.hpp 的注释块）。 */
bool moe_topk_device(const GpuAct& gate, const float* selectBias, std::size_t topK,
                     GpuAct& idxOut, GpuAct& valOut, MoETopKScratch& s)
{
    if (!gate.valid() || !idxOut.valid() || !valOut.valid()) { return false; }
    const std::size_t S = gate.rows(), E = gate.cols();
    if (S == 0 || E == 0 || topK == 0 || topK > E) { return false; }
    if (idxOut.rows() != S || idxOut.cols() < topK || valOut.rows() != S ||
        valOut.cols() < topK) {
        return false;
    }
    if (!s.score.valid() || s.score.rows() != S || s.score.cols() != E) { return false; }
    if (!s.mask.valid() || !s.ohe.valid() || !s.idx1.valid() || !s.dot.valid() ||
        !s.ones.valid() || !s.big.valid() || !s.val1.valid()) {
        return false;
    }
    /* score 的初值 = gate（+ loss-free 偏置）；sub_device 是"出参可别名入参"的逐元素核 */
    if (!copy_cols_device(gate, s.score, 0, 0, E)) { return false; }
    if (selectBias != nullptr && !add_bias(s.score, selectBias)) { return false; }
    for (std::size_t k = 0; k < topK; ++k) {
        if (!moe_route(s.score, s.idx1, s.val1, E)) { return false; }
        if (!copy_cols_device(s.idx1, idxOut, 0, k, 1)) { return false; }
        /* val 取**门控概率**：one-hot(idx) 与 gate 的行点积（route 的 VAL 含偏置，不能用） */
        if (!s.ohe.zero() || !put_indexed(s.ohe, s.idx1, s.ones, E)) { return false; }
        if (!row_dot(gate, s.ohe, s.dot)) { return false; }
        if (!copy_cols_device(s.dot, valOut, 0, k, 1)) { return false; }
        if (k + 1 < topK) {
            /* 掩码：score −= 1e30·1[idx] ⇒ 已选列变成 −1e30，下一槽不会再被选中 */
            if (!s.mask.zero() || !put_indexed(s.mask, s.idx1, s.big, E)) { return false; }
            if (!sub_device(s.score, s.mask, s.score)) { return false; }
        }
    }
    return true;
}

/* ===================== LayerNorm / GeLU / 逐元素相加 ===================== */

/* [A1] 内核发起的公共实现：γ/β 已经是**设备缓冲**（不创建、不释放）。
   主机指针版只负责"造缓冲 + 数一次上传 + 释放"，`_dev` 版直接把调用方的缓冲递进来。 */
namespace {

void bumpHostVectorUpload()
{
    g_hostVecUploads.fetch_add(1u, std::memory_order_relaxed);
}

bool lnForwardImpl(const GpuAct& x, cl_mem gb, cl_mem bb, GpuAct& y, GpuAct& mu, GpuAct& sig,
                   float eps)
{
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    cl_int err = 0;
    const int MSTRIDE = (int)mu.cols_pad(), COLS = (int)x.cols(), STRIDE = (int)x.cols_pad();
    cl_mem ob = (cl_mem)y.native_handle(), xb = (cl_mem)x.native_handle();
    cl_mem mub = (cl_mem)mu.native_handle(), sgb = (cl_mem)sig.native_handle();
    a.SetKernelArg(c.k_ln_fwd, 0, sizeof(cl_mem), &ob);
    a.SetKernelArg(c.k_ln_fwd, 1, sizeof(cl_mem), &xb);
    a.SetKernelArg(c.k_ln_fwd, 2, sizeof(cl_mem), &gb);
    a.SetKernelArg(c.k_ln_fwd, 3, sizeof(cl_mem), &bb);
    a.SetKernelArg(c.k_ln_fwd, 4, sizeof(cl_mem), &mub);
    a.SetKernelArg(c.k_ln_fwd, 5, sizeof(cl_mem), &sgb);
    a.SetKernelArg(c.k_ln_fwd, 6, sizeof(int), &MSTRIDE);
    a.SetKernelArg(c.k_ln_fwd, 7, sizeof(int), &COLS);
    a.SetKernelArg(c.k_ln_fwd, 8, sizeof(int), &STRIDE);
    const float EPS = eps;
    a.SetKernelArg(c.k_ln_fwd, 9, sizeof(float), &EPS);
    std::size_t g = x.rows() * 64, l = 64;
    err = a.EnqueueNDRangeKernel(c.queue, c.k_ln_fwd, 1, nullptr, &g, &l, 0, nullptr, nullptr);
    return err == CL_SUCCESS;
}

}  // namespace

bool layernorm_forward(const GpuAct& x, const float* gamma, const float* beta, GpuAct& y,
                       GpuAct& mu, GpuAct& sig, float eps)
{
    if (!x.valid() || !y.valid() || !mu.valid() || !sig.valid() || gamma == nullptr || beta == nullptr) {
        return false;
    }
    if (x.rows() != y.rows() || x.cols() != y.cols() ||
        mu.rows() != x.rows() || sig.rows() != x.rows()) {
        return false;
    }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    cl_int err = 0;
    const std::size_t cols = x.cols();
    bumpHostVectorUpload();
    cl_mem gb = a.CreateBuffer(c.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                               cols * sizeof(float), (void*)gamma, &err);
    cl_mem bb = a.CreateBuffer(c.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                               cols * sizeof(float), (void*)beta, &err);
    if (gb == nullptr || bb == nullptr || err != CL_SUCCESS) {
        if (gb != nullptr) { a.ReleaseMemObject(gb); }
        if (bb != nullptr) { a.ReleaseMemObject(bb); }
        return false;
    }
    const bool ok = lnForwardImpl(x, gb, bb, y, mu, sig, eps);
    a.ReleaseMemObject(gb);
    a.ReleaseMemObject(bb);
    return ok;
}

bool layernorm_forward_dev(const GpuAct& x, const GpuAct& gammaDev, const GpuAct& betaDev,
                           GpuAct& y, GpuAct& mu, GpuAct& sig, float eps)
{
    if (!x.valid() || !y.valid() || !mu.valid() || !sig.valid() || !gammaDev.valid() ||
        !betaDev.valid()) {
        return false;
    }
    if (x.rows() != y.rows() || x.cols() != y.cols() || mu.rows() != x.rows() ||
        sig.rows() != x.rows() || gammaDev.cols() != x.cols() || betaDev.cols() != x.cols()) {
        return false;
    }
    return lnForwardImpl(x, (cl_mem)gammaDev.native_handle(), (cl_mem)betaDev.native_handle(), y,
                         mu, sig, eps);
}

namespace {

bool lnBackwardImpl(const GpuAct& dNorm, const GpuAct& x, cl_mem gb, const GpuAct& mu,
                    const GpuAct& sig, GpuAct& dx, GpuAct& gGammaAcc, GpuAct& gBetaAcc)
{
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    cl_int err = 0;
    const std::size_t cols = x.cols();
    /* 行统计：ST[r][0] = Σ dNorm，ST[r][1] = Σ dNorm·x_hat */
    cl_mem st = ctx_scratch(x.rows() * 2 * sizeof(float));
    if (st == nullptr) { return false; }
    const int MSTRIDE = (int)mu.cols_pad(), SST = 2;
    const int COLS = (int)cols, STRIDE = (int)x.cols_pad(), S = (int)x.rows();
    cl_mem xb = (cl_mem)x.native_handle(), mub = (cl_mem)mu.native_handle(),
           sgb = (cl_mem)sig.native_handle(), dnb = (cl_mem)dNorm.native_handle();
    a.SetKernelArg(c.k_ln_stats, 0, sizeof(cl_mem), &st);
    a.SetKernelArg(c.k_ln_stats, 1, sizeof(cl_mem), &dnb);
    a.SetKernelArg(c.k_ln_stats, 2, sizeof(cl_mem), &xb);
    a.SetKernelArg(c.k_ln_stats, 3, sizeof(cl_mem), &mub);
    a.SetKernelArg(c.k_ln_stats, 4, sizeof(cl_mem), &sgb);
    a.SetKernelArg(c.k_ln_stats, 5, sizeof(int), &MSTRIDE);
    a.SetKernelArg(c.k_ln_stats, 6, sizeof(int), &SST);
    a.SetKernelArg(c.k_ln_stats, 7, sizeof(int), &COLS);
    a.SetKernelArg(c.k_ln_stats, 8, sizeof(int), &STRIDE);
    std::size_t g1 = (std::size_t)S * 64, l1 = 64;
    err = a.EnqueueNDRangeKernel(c.queue, c.k_ln_stats, 1, nullptr, &g1, &l1, 0, nullptr, nullptr);
    if (err == CL_SUCCESS) {
        cl_mem dxb = (cl_mem)dx.native_handle();
        a.SetKernelArg(c.k_ln_bwd, 0, sizeof(cl_mem), &dxb);
        a.SetKernelArg(c.k_ln_bwd, 1, sizeof(cl_mem), &dnb);
        a.SetKernelArg(c.k_ln_bwd, 2, sizeof(cl_mem), &xb);
        a.SetKernelArg(c.k_ln_bwd, 3, sizeof(cl_mem), &gb);
        a.SetKernelArg(c.k_ln_bwd, 4, sizeof(cl_mem), &mub);
        a.SetKernelArg(c.k_ln_bwd, 5, sizeof(cl_mem), &sgb);
        a.SetKernelArg(c.k_ln_bwd, 6, sizeof(cl_mem), &st);
        a.SetKernelArg(c.k_ln_bwd, 7, sizeof(int), &MSTRIDE);
        a.SetKernelArg(c.k_ln_bwd, 8, sizeof(int), &SST);
        a.SetKernelArg(c.k_ln_bwd, 9, sizeof(int), &COLS);
        a.SetKernelArg(c.k_ln_bwd, 10, sizeof(int), &STRIDE);
        a.SetKernelArg(c.k_ln_bwd, 11, sizeof(int), &S);
        std::size_t g2 = roundup(x.rows() * cols, 64), l2 = 64;
        err = a.EnqueueNDRangeKernel(c.queue, c.k_ln_bwd, 1, nullptr, &g2, &l2, 0, nullptr, nullptr);
    }
    if (err == CL_SUCCESS) {
        cl_mem gg = (cl_mem)gGammaAcc.native_handle(), gbe = (cl_mem)gBetaAcc.native_handle();
        a.SetKernelArg(c.k_ln_wgrad, 0, sizeof(cl_mem), &gg);
        a.SetKernelArg(c.k_ln_wgrad, 1, sizeof(cl_mem), &gbe);
        a.SetKernelArg(c.k_ln_wgrad, 2, sizeof(cl_mem), &dnb);
        a.SetKernelArg(c.k_ln_wgrad, 3, sizeof(cl_mem), &xb);
        a.SetKernelArg(c.k_ln_wgrad, 4, sizeof(cl_mem), &mub);
        a.SetKernelArg(c.k_ln_wgrad, 5, sizeof(cl_mem), &sgb);
        a.SetKernelArg(c.k_ln_wgrad, 6, sizeof(int), &MSTRIDE);
        a.SetKernelArg(c.k_ln_wgrad, 7, sizeof(int), &COLS);
        a.SetKernelArg(c.k_ln_wgrad, 8, sizeof(int), &STRIDE);
        a.SetKernelArg(c.k_ln_wgrad, 9, sizeof(int), &S);
        std::size_t g3 = roundup(cols, 64), l3 = 64;
        err = a.EnqueueNDRangeKernel(c.queue, c.k_ln_wgrad, 1, nullptr, &g3, &l3, 0, nullptr, nullptr);
    }
    return err == CL_SUCCESS;
}

}  // namespace

bool layernorm_backward(const GpuAct& dNorm, const GpuAct& x, const float* gamma,
                        const GpuAct& mu, const GpuAct& sig, GpuAct& dx,
                        GpuAct& gGammaAcc, GpuAct& gBetaAcc)
{
    if (!dNorm.valid() || !x.valid() || !mu.valid() || !sig.valid() || !dx.valid() ||
        !gGammaAcc.valid() || !gBetaAcc.valid() || gamma == nullptr) {
        return false;
    }
    if (dNorm.rows() != x.rows() || dNorm.cols() != x.cols() ||
        dx.rows() != x.rows() || dx.cols() != x.cols()) {
        return false;
    }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    cl_int err = 0;
    const std::size_t cols = x.cols();
    bumpHostVectorUpload();
    cl_mem gb = a.CreateBuffer(c.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                               cols * sizeof(float), (void*)gamma, &err);
    if (gb == nullptr || err != CL_SUCCESS) {
        if (gb != nullptr) { a.ReleaseMemObject(gb); }
        return false;
    }
    const bool ok = lnBackwardImpl(dNorm, x, gb, mu, sig, dx, gGammaAcc, gBetaAcc);
    a.ReleaseMemObject(gb);
    return ok;
}

bool layernorm_backward_dev(const GpuAct& dNorm, const GpuAct& x, const GpuAct& gammaDev,
                            const GpuAct& mu, const GpuAct& sig, GpuAct& dx,
                            GpuAct& gGammaAcc, GpuAct& gBetaAcc)
{
    if (!dNorm.valid() || !x.valid() || !mu.valid() || !sig.valid() || !dx.valid() ||
        !gGammaAcc.valid() || !gBetaAcc.valid() || !gammaDev.valid()) {
        return false;
    }
    if (dNorm.rows() != x.rows() || dNorm.cols() != x.cols() || dx.rows() != x.rows() ||
        dx.cols() != x.cols() || gammaDev.cols() != x.cols()) {
        return false;
    }
    return lnBackwardImpl(dNorm, x, (cl_mem)gammaDev.native_handle(), mu, sig, dx, gGammaAcc,
                          gBetaAcc);
}

bool gelu_forward(const GpuAct& x, GpuAct& y)
{
    if (!x.valid() || !y.valid() || x.rows() != y.rows() || x.cols() != y.cols()) { return false; }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    const int N = (int)(x.rows() * x.cols_pad());
    cl_mem xb = (cl_mem)x.native_handle(), yb = (cl_mem)y.native_handle();
    a.SetKernelArg(c.k_gelu_fwd, 0, sizeof(cl_mem), &yb);
    a.SetKernelArg(c.k_gelu_fwd, 1, sizeof(cl_mem), &xb);
    a.SetKernelArg(c.k_gelu_fwd, 2, sizeof(int), &N);
    std::size_t g = roundup((std::size_t)N, 64), l = 64;
    return a.EnqueueNDRangeKernel(c.queue, c.k_gelu_fwd, 1, nullptr, &g, &l, 0, nullptr, nullptr) == CL_SUCCESS;
}

bool gelu_backward(const GpuAct& xPre, const GpuAct& g, GpuAct& dx)
{
    if (!xPre.valid() || !g.valid() || !dx.valid()) { return false; }
    if (xPre.rows() != g.rows() || xPre.cols() != g.cols() ||
        xPre.rows() != dx.rows() || xPre.cols() != dx.cols()) {
        return false;
    }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    const int N = (int)(xPre.rows() * xPre.cols_pad());
    cl_mem yb = (cl_mem)xPre.native_handle(), gb = (cl_mem)g.native_handle(),
           db = (cl_mem)dx.native_handle();
    a.SetKernelArg(c.k_gelu_bwd, 0, sizeof(cl_mem), &db);
    a.SetKernelArg(c.k_gelu_bwd, 1, sizeof(cl_mem), &yb);
    a.SetKernelArg(c.k_gelu_bwd, 2, sizeof(cl_mem), &gb);
    a.SetKernelArg(c.k_gelu_bwd, 3, sizeof(int), &N);
    std::size_t gs = roundup((std::size_t)N, 64), l = 64;
    return a.EnqueueNDRangeKernel(c.queue, c.k_gelu_bwd, 1, nullptr, &gs, &l, 0, nullptr, nullptr) == CL_SUCCESS;
}

/* ReLU（B6）：y = max(0,x)（0 处取 0）；反向 dy = (y > 0) ? g : 0，用**输出**判据 ——
   与 `RL::linalg::reluTo` / `reluBackwardTo` 及 `layers::Relu` 逐字相同。 */
bool relu_forward(const GpuAct& x, GpuAct& y)
{
    if (!x.valid() || !y.valid() || x.rows() != y.rows() || x.cols() != y.cols()) { return false; }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    const int N = (int)(x.rows() * x.cols_pad());
    cl_mem xb = (cl_mem)x.native_handle(), yb = (cl_mem)y.native_handle();
    a.SetKernelArg(c.k_relu_fwd, 0, sizeof(cl_mem), &yb);
    a.SetKernelArg(c.k_relu_fwd, 1, sizeof(cl_mem), &xb);
    a.SetKernelArg(c.k_relu_fwd, 2, sizeof(int), &N);
    std::size_t g = roundup((std::size_t)N, 64), l = 64;
    return a.EnqueueNDRangeKernel(c.queue, c.k_relu_fwd, 1, nullptr, &g, &l, 0, nullptr, nullptr) ==
           CL_SUCCESS;
}

bool relu_backward(const GpuAct& y, const GpuAct& g, GpuAct& dy)
{
    if (!y.valid() || !g.valid() || !dy.valid()) { return false; }
    if (y.rows() != g.rows() || y.cols() != g.cols() || y.rows() != dy.rows() ||
        y.cols() != dy.cols()) {
        return false;
    }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    const int N = (int)(y.rows() * y.cols_pad());
    cl_mem yb = (cl_mem)y.native_handle(), gb = (cl_mem)g.native_handle(),
           db = (cl_mem)dy.native_handle();
    a.SetKernelArg(c.k_relu_bwd, 0, sizeof(cl_mem), &db);
    a.SetKernelArg(c.k_relu_bwd, 1, sizeof(cl_mem), &yb);
    a.SetKernelArg(c.k_relu_bwd, 2, sizeof(cl_mem), &gb);
    a.SetKernelArg(c.k_relu_bwd, 3, sizeof(int), &N);
    std::size_t gs = roundup((std::size_t)N, 64), l = 64;
    return a.EnqueueNDRangeKernel(c.queue, c.k_relu_bwd, 1, nullptr, &gs, &l, 0, nullptr, nullptr) ==
           CL_SUCCESS;
}

bool vec_add(const GpuAct& src, GpuAct& dst)
{
    if (!src.valid() || !dst.valid() || src.rows() != dst.rows() || src.cols() != dst.cols()) {
        return false;
    }
    Ctx& c = ctx();
    if (!c.ok) { return false; }
    Api& a = api();
    const int N = (int)(src.rows() * src.cols_pad());
    cl_mem sb = (cl_mem)src.native_handle(), db = (cl_mem)dst.native_handle();
    a.SetKernelArg(c.k_vec_add, 0, sizeof(cl_mem), &db);
    a.SetKernelArg(c.k_vec_add, 1, sizeof(cl_mem), &sb);
    a.SetKernelArg(c.k_vec_add, 2, sizeof(int), &N);
    std::size_t g = roundup((std::size_t)N, 64), l = 64;
    return a.EnqueueNDRangeKernel(c.queue, c.k_vec_add, 1, nullptr, &g, &l, 0, nullptr, nullptr) == CL_SUCCESS;
}

/* ---- 通用 GEMM（GpuAct × GpuAct）：C += scale·op(A,B) ----
   三者的校验口径：C 的逻辑形状决定 M/N，K 由操作数的剩余维度推出；
   C 的补齐列不写（保持调用方给的 0），所以不会把补齐区污染成非零。 */
namespace
{
bool mm_launch(cl_kernel k, const GpuAct& a, const GpuAct& b, GpuAct& c,
               int M, int N, int K, float scale, std::size_t aoff, std::size_t boff,
               std::size_t coff)
{
    Ctx& ctx_ = ctx();
    if (!ctx_.ok) { return false; }
    Api& api_ = api();
    const int ASTR = (int)a.cols_pad(), BSTR = (int)b.cols_pad(), CSTR = (int)c.cols_pad();
    const float SC = scale;
    const int AO = (int)aoff, BO = (int)boff, CO = (int)coff;
    cl_mem cb = (cl_mem)c.native_handle(), ab = (cl_mem)a.native_handle(), bb = (cl_mem)b.native_handle();
    api_.SetKernelArg(k, 0, sizeof(cl_mem), &cb);
    api_.SetKernelArg(k, 1, sizeof(cl_mem), &ab);
    api_.SetKernelArg(k, 2, sizeof(cl_mem), &bb);
    api_.SetKernelArg(k, 3, sizeof(int), &M);
    api_.SetKernelArg(k, 4, sizeof(int), &N);
    api_.SetKernelArg(k, 5, sizeof(int), &K);
    api_.SetKernelArg(k, 6, sizeof(int), &ASTR);
    api_.SetKernelArg(k, 7, sizeof(int), &BSTR);
    api_.SetKernelArg(k, 8, sizeof(int), &CSTR);
    api_.SetKernelArg(k, 9, sizeof(float), &SC);
    api_.SetKernelArg(k, 10, sizeof(int), &AO);
    api_.SetKernelArg(k, 11, sizeof(int), &BO);
    api_.SetKernelArg(k, 12, sizeof(int), &CO);
    std::size_t g[2] = {(std::size_t)M, (std::size_t)N};
    return api_.EnqueueNDRangeKernel(ctx_.queue, k, 2, nullptr, g, nullptr, 0, nullptr, nullptr) == CL_SUCCESS;
}
}  // namespace

bool mm_device(MmKind kind, const GpuAct& a, const GpuAct& b, GpuAct& c, int M, int N, int K,
               float scale, std::size_t aoff, std::size_t boff, std::size_t coff)
{
    if (!a.valid() || !b.valid() || !c.valid()) { return false; }
    if (M <= 0 || N <= 0 || K <= 0) { return false; }
    cl_kernel k = nullptr;
    switch (kind) {
    case MmKind::Nt: k = ctx().k_mm_nt; break;
    case MmKind::Nn: k = ctx().k_mm_nn; break;
    case MmKind::Tn: k = ctx().k_mm_tn; break;
    default: return false;
    }
    return mm_launch(k, a, b, c, M, N, K, scale, aoff, boff, coff);
}

bool mm_nt_device(const GpuAct& a, const GpuAct& b, GpuAct& c, float scale, std::size_t aoff,
                  std::size_t boff, std::size_t coff)
{
    if (!a.valid() || !b.valid() || !c.valid()) { return false; }
    if (a.cols() != b.cols() || c.rows() != a.rows() || c.cols() != b.rows()) { return false; }
    return mm_launch(ctx().k_mm_nt, a, b, c, (int)c.rows(), (int)c.cols(), (int)a.cols(), scale,
                     aoff, boff, coff);
}

bool mm_nn_device(const GpuAct& a, const GpuAct& b, GpuAct& c, float scale, std::size_t aoff,
                  std::size_t boff, std::size_t coff)
{
    if (!a.valid() || !b.valid() || !c.valid()) { return false; }
    if (a.cols() != b.rows() || c.rows() != a.rows() || c.cols() != b.cols()) { return false; }
    return mm_launch(ctx().k_mm_nn, a, b, c, (int)c.rows(), (int)c.cols(), (int)a.cols(), scale,
                     aoff, boff, coff);
}

bool mm_tn_device(const GpuAct& a, const GpuAct& b, GpuAct& c, float scale, std::size_t aoff,
                  std::size_t boff, std::size_t coff)
{
    if (!a.valid() || !b.valid() || !c.valid()) { return false; }
    if (a.rows() != b.rows() || c.rows() != a.cols() || c.cols() != b.cols()) { return false; }
    return mm_launch(ctx().k_mm_tn, a, b, c, (int)c.rows(), (int)c.cols(), (int)a.rows(), scale,
                     aoff, boff, coff);
}

bool attn_scores_softmax_device(const GpuAct& q, const GpuAct& k, GpuAct& s, std::size_t dk,
                                float scale, bool causal, std::size_t qoff, std::size_t koff)
{
    if (!q.valid() || !k.valid() || !s.valid()) { return false; }
    if (q.rows() != s.rows() || k.rows() != s.rows() || s.cols() < s.rows()) { return false; }
    if (qoff + dk > q.cols() || koff + dk > k.cols()) { return false; }
    Ctx& ctx_ = ctx();
    if (!ctx_.ok) { return false; }
    Api& api_ = api();
    const int T = (int)s.rows();
    const int DK = (int)dk;
    const int QSTR = (int)q.cols_pad(), KSTR = (int)k.cols_pad(), SSTR = (int)s.cols_pad();
    const int QO = (int)qoff, KO = (int)koff, CAU = causal ? 1 : 0;
    const float SC = scale;
    cl_mem sb = (cl_mem)s.native_handle(), qb = (cl_mem)q.native_handle(),
           kb = (cl_mem)k.native_handle();
    api_.SetKernelArg(ctx_.k_attn_sm, 0, sizeof(cl_mem), &sb);
    api_.SetKernelArg(ctx_.k_attn_sm, 1, sizeof(cl_mem), &qb);
    api_.SetKernelArg(ctx_.k_attn_sm, 2, sizeof(cl_mem), &kb);
    api_.SetKernelArg(ctx_.k_attn_sm, 3, sizeof(int), &T);
    api_.SetKernelArg(ctx_.k_attn_sm, 4, sizeof(int), &DK);
    api_.SetKernelArg(ctx_.k_attn_sm, 5, sizeof(int), &QSTR);
    api_.SetKernelArg(ctx_.k_attn_sm, 6, sizeof(int), &KSTR);
    api_.SetKernelArg(ctx_.k_attn_sm, 7, sizeof(int), &SSTR);
    api_.SetKernelArg(ctx_.k_attn_sm, 8, sizeof(int), &QO);
    api_.SetKernelArg(ctx_.k_attn_sm, 9, sizeof(int), &KO);
    api_.SetKernelArg(ctx_.k_attn_sm, 10, sizeof(float), &SC);
    api_.SetKernelArg(ctx_.k_attn_sm, 11, sizeof(int), &CAU);
    std::size_t g = (std::size_t)T * 64, l = 64;
    return api_.EnqueueNDRangeKernel(ctx_.queue, ctx_.k_attn_sm, 1, nullptr, &g, &l, 0, nullptr,
                                     nullptr) == CL_SUCCESS;
}

bool mask_causal_device(GpuAct& c)
{
    if (!c.valid()) { return false; }
    Ctx& ctx_ = ctx();
    if (!ctx_.ok) { return false; }
    Api& api_ = api();
    const int M = (int)c.rows(), N = (int)c.cols(), CSTR = (int)c.cols_pad();
    cl_mem cb = (cl_mem)c.native_handle();
    api_.SetKernelArg(ctx_.k_mask_causal, 0, sizeof(cl_mem), &cb);
    api_.SetKernelArg(ctx_.k_mask_causal, 1, sizeof(int), &M);
    api_.SetKernelArg(ctx_.k_mask_causal, 2, sizeof(int), &N);
    api_.SetKernelArg(ctx_.k_mask_causal, 3, sizeof(int), &CSTR);
    std::size_t g[2] = {(std::size_t)M, (std::size_t)N};
    return api_.EnqueueNDRangeKernel(ctx_.queue, ctx_.k_mask_causal, 2, nullptr, g, nullptr, 0,
                                     nullptr, nullptr) == CL_SUCCESS;
}

}  // namespace gpu
}  // namespace RL
