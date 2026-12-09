# 卷积的 SIMD / GPU 加速评估（2026-12）

> 规则 10 的四段：现状测绘 / 落点与契约 / 分阶段验收 / 风险与待决策。
> 数据来自 `rlcore/test/probe_conv_cost.cpp`（同一轮内测量，规则 3）。

---

## 0. 一句话结论

**能，而且第一步就有 8.5–15.5×**：把"朴素三重循环"换成 **im2col + 现有的 AVX2 GEMM**
（`linalg::matmulAcc` → `mm_ikkj` → `matMul64` 6×16 分块内核），生产形状实测：

| 形状（来自 `ConvResNetExpert`） | 朴素 | im2col | GEMM | 合计 | **加速** |
|---|---:|---:|---:|---:|---:|
| conv1 23→32 3×3 pad1 @10×9 | 1.008 ms | 0.0246 | 0.0918 | 0.116 ms | **8.65×** |
| block 32→32 3×3 pad1 @10×9 | 1.394 ms | 0.0341 | 0.1289 | 0.163 ms | **8.55×** |
| head 32→19 1×1 @10×9 | 0.175 ms | 0.0042 | 0.0106 | 0.015 ms | **11.79×** |
| 放大 32→32 3×3 @20×18 | 5.893 ms | 0.0980 | 0.2815 | 0.379 ms | **15.53×** |
| 批 16 32→32 3×3 | 22.449 ms | 0.5462 | 1.0699 | 1.616 ms | **13.89×** |
| 批 64 32→32 3×3 | 89.427 ms | 2.2022 | 5.2823 | 7.484 ms | **11.95×** |

朴素实现（`layers::Conv2d` 与 chess `conv2d.hpp::conv2d` 同形状）只有 **0.31–0.59 GF/s**
（≈1.7–3.2 ns/MAC）；im2col+GEMM 的 GEMM 段是 **5.2–12.4 GF/s**。

**但 GEMM 段离峰值还很远**（单核 AVX2 float 峰值约 50–100 GF/s）：瓶颈是**输出行数 M 太小**
（通道 19–32，而 `matMul64` 的 tile 是 6×16 ⇒ M=32 只够 5 个整 tile + 2 行余数）。
这一点决定了第二阶段该往哪走（见 §3 的 C3/G1）。

---

## 1. 现状测绘

| 事实 | 读数 / 出处 |
|---|---|
| chess 侧唯一的生产卷积 | `ConvResNetExpert`（`conv_resnet.hpp`）：conv1 `23→C 3×3 p1`、Blocks `C→C 3×3 p1` 残差、head `C→19 1×1`，C 默认 32，输入 10×9（CELLS=90） |
| chess 侧的卷积**已经**走 im2col + `MM::ikjk` | `conv_resnet.hpp` 头注明确写过：朴素三重循环 ~10 ns/MAC ⇒ 4 M MAC/前向 ≈ 40 ms，"直接不可用" |
| rlcore 现状 | `layers::Conv2d/Conv1d` 是**朴素循环**，且**只支持 stride=1、无 padding**（8×7 输出），实测 0.97 GF/s |
| rlcore 现成可复用的内核 | SIMD：`mm_ikkj`（`matMul64` 6×16 分块，AVX2）、`mm_ikjk`（2×4 输出并行）、`gemv_ikkj`、批量 `MM` 系列；`matmulAcc/matmulNtAcc/gemvAcc` 已按形状分派 |
| GPU 后端现成内核 | `rlcore/src/backends/gpu/backend.cpp` 的 `rl_gemm_batch`（`Y[s,m] += Σ_k X[s,k]·W[m,k]`）、`rl_gemm_batch_t`、`rl_gemm_batch_x`、`rl_rmsprop`、`rl_softmax_*`、`rl_norm2_*` 等 |
| GPU 带宽实测 | device 测试里 4 MB 往返 2.20 ms ≈ **4.0 GB/s**（PCIe 往返是硬约束） |
| im2col 的搬运成本占比 | 小形状（batch=1）20–30%，batch 64 时 2.20 / 7.48 = **29%** |

---

## 2. 落点与契约

按 AGENTS 规则 9：**内核只进 `backends/`（只认 `float*` + 显式形状），层只做编排**。

| 新增 | 位置 | 契约 |
|---|---|---|
| `im2col` / `col2im` | `backends/simd/im2col.h`（纯 C++，逐元素，不依赖 Tensor） | `im2col(x, N,Cin,H,W, K,K, stride, pad, Ho,Wo, col)`；`col` 布局 `(Cin·K·K, N·Ho·Wo)`，行序 `(c,u,v)` 与权重一致；`col2im` 是它的伴随（反向用，`+=` 语义） |
| 快速卷积前端 | `layers/conv.h` 内部实现替换 | `Conv2d/Conv1d` 增 `stride`/`padding`；内部走 `im2col + linalg::matmulAcc`；保留 `setNaive(bool)` 作为**参考实现**（同轮 A/B 与逐位对拍用） |
| 反向 | 同上 | `dW += dOut·colᵀ`（`matmulNtAcc`）、`dCol = Wᵀ·dOut`（`matmulTnAcc`）、`dX = col2im(dCol)`（累加 + 裁剪 padding） |
| GPU 编排（可选） | `backends/gpu/conv.h` | 复用 `rl_gemm_batch`：im2col 结果按"每行一个 patch"上传，权重 `(Cout, K)` 一次上传后复用；仅在 batch 大且多层复用时启用 |

---

## 3. 分阶段计划 + 验收

| 阶段 | 内容 | 验收（可复跑读数） |
|---|---|---|
| **C1** ✅ | `Conv2d/Conv1d` 补 `stride`/`padding`（含反向裁剪）；朴素实现保留为参考 | `test_rlcore_conv [A1][A2]`：与 chess `conv2d()` 参考在 p1/s1、p0/s2、p2/s2、K=1 四组 2-D 形状 + 三组 1-D 形状上，**前向 y 与反向 dX/dW/db 全部 memcmp 逐位相同**（7 组 × 4 项，全部"是"） |
| **C2** ✅ | im2col + `matmulAcc` 接进 `Conv2d/Conv1d`；`setNaive(bool)` 做同轮 A/B | ① `[B]` 与朴素路径容差对拍（atol 1e-5 / rel 1e-4）：y 最坏 **0.00e+00 tol**，dX 7.91e-03、dW 6.20e-03、db 4.86e-03 tol；② `[C]` 两条路径各过 FD 闸门（朴素 dX 4.67e-02 / im2col dX 4.31e-02 tol，dW 抽样 4.16e-03 / 2.37e-03 tol）；③ `[D]` 同轮 A/B 见下表 |
| **C3** | 3×3 s1 p1 专用 direct kernel（免 im2col，AVX2） | 目标 GEMM 段 ≥ 25 GF/s（现在 6–12）；与前两阶段**同轮**三方对比 |
| **C4**（可选） | Winograd F(2×2,3×3)（MAC 降 2.25×） | 精度闸门（变换本身引入误差，需打印最坏点）+ 同轮计时 |
| **G1**（可选） | GPU：im2col + `rl_gemm_batch` 编排 | 端到端 vs CPU 同轮对比；**必须先量** PCIe 往返（4.0 GB/s ⇒ batch 64 的 im2col 6.6 MB ≈ 3.3 ms 单程往返，而 CPU 全流程 7.48 ms） |

### 3.1 C1/C2 实测（`test_rlcore_conv [D]`，同一轮内，层级端到端含分配）

| 形状 | 朴素 fwd+bwd | im2col fwd+bwd | 加速 | 朴素 fwd | im2col fwd | 前向加速 |
|---|---:|---:|---:|---:|---:|---:|
| conv1 23→32 3×3 p1 @10×9 | 1.6032 ms | 0.3502 ms | **4.58×** | 0.6380 | 0.1163 | **5.49×** |
| block 32→32 3×3 p1 @10×9 | 2.2063 ms | 0.4854 ms | **4.55×** | 0.8784 | 0.1580 | **5.56×** |
| head 32→19 1×1 @10×9 | 0.3833 ms | 0.0460 ms | **8.34×** | 0.1613 | 0.0152 | **10.60×** |

⇒ 层级端到端 4.5–8.3×（比 §0 探针的 8.5–15.5× 低，因为探针只量"一次 conv 的数学"，
而层还要分配输出张量、反向还要多跑一次 im2col + 两个 GEMM + col2im）。**前向 5.4–10.6×**
这一列才是与探针同口径的对比。

---

## 4. 风险与待决策点

| # | 风险/决策 | 说明 | 建议 |
|---|---|---|---|
| D1 | **先做哪一阶段** | C1 是硬前提（现在根本没有 stride/padding，接不了 ConvResNet）；C2 是 8–15× 的主体 | 建议 C1+C2 一起做，C3 再看读数 |
| D2 | `M` 太小的结构性瓶颈 | 通道数 19–32 与 6×16 tile 不匹配，GEMM 只有峰值的 10–20% | C2 后先量"把 batch 的样本铺进行（NT 方向）"能不能吃掉这个余数，再决定是否写 C3 |
| D3 | im2col 的搬运占比 20–30% | 大 batch 时 2.2/7.5 ms | 先做 C2，量"im2col 与 GEMM 的占比"再决定是否要 C3（direct 免搬运） |
| D4 | GPU 是否值得 | PCIe 4.0 GB/s 是硬约束；本工程的卷积形状都小 | **默认不启用**；只在"整网一次上传、batch ≥32、多层复用"时 A/B 验证后再开 |
| D5 | 精度口径 | im2col+GEMM 走 SIMD dot，与朴素标量**非逐位**（口径 C3） | 用容差闸门 + 打印最坏点（规则 4），不要用 memcmp |
| D6 | 是否顺带改 chess | chess 已有自己的 im2col 路径 | 本轮只在 rlcore 落地；chess 接线等 `ConvResNetExpert` 迁进 `layers/` 时再做 |

---

## 5. 探针里踩到的两个坑（记下来省下一次调试）

1. **NT 的 B 必须是 `(N, K)`**：`matmulNtAcc(C(M,N), A(M,K), B(N,K))`。探针第一版把 im2col 的
   `(K, N)` 直接喂给 NT，`K 不匹配` 一路抛到未捕获 ⇒ 进程以 `0xC0000409`（abort）结束，
   看上去像内核崩了。改用 `matmulAcc`（`C += A·B`，`A(M,K)·B(K,N)`）后一次通过 ——
   这也正是 im2col 的自然形状。
2. **改探针的批量支持时 `replace` 误伤**：把 `im2col` 函数内的 `colN = Ho*Wo` 一起替换成了
   `N*Ho*Wo`（两处同名），batch>1 时写出缓冲区 ⇒ `0xC0000005`。教训：改常量名要按
   **所处函数**核对，替换后必须跑一次 batch>1 的用例。
