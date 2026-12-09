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
| **C3** ⚠ | 3×3 s1 p1 专用 direct kernel（免 im2col，AVX2） | **做完了，但结论是"不划算"**：direct 15–17 GF/s，im2col 的 GEMM 段 28–38 GF/s ⇒ 生产形状上前向慢 1.57–1.58×、宽特征图慢 1.89–2.15×。默认**关闭**（`setDirect3x3(false)`），保留以实现+同轮 A/B 证据。详见 §3.2 |
| **C4** ⚠ | Winograd F(2×2,3×3) | **做完了，但同样不划算**：生产形状上前向比 im2col 慢 2.55–3.4×（`fwd+bwd` 慢 2.1–2.7×）。默认**关闭**（`setWinograd(false)`）。正确性已用三条独立闸门钉住（见 §3.4） |
| **G1** ⚠ | GPU：im2col + `rl_gemm_batch` 编排 | **做完了（正确性通过），但实测比 CPU 慢 1.9–3.9×**：batch 1 慢 ~3.9×，batch 64 慢 ~1.9×。默认**关闭**（`setGpu(false)`）。读数与原因见 §3.6 |

### 3.1 C1/C2 实测（`test_rlcore_conv [D]`，同一轮内，层级端到端含分配）

| 形状 | 朴素 fwd+bwd | im2col fwd+bwd | 加速 | 朴素 fwd | im2col fwd | 前向加速 |
|---|---:|---:|---:|---:|---:|---:|
| conv1 23→32 3×3 p1 @10×9 | 1.7047 ms | 0.1442 ms | **11.82×** | 0.6943 | 0.0452 | **15.35×** |
| block 32→32 3×3 p1 @10×9 | 2.3575 ms | 0.1956 ms | **12.05×** | 0.9550 | 0.0590 | **16.20×** |
| head 32→19 1×1 @10×9 | 0.4129 ms | 0.0195 ms | **21.2×** | 0.1687 | 0.0060 | **28.31×** |

> ⚠ 这组数字比 §3.1 上一版（4.5–8.3×）高得多，原因见 §3.3：**测试目标此前没有 /arch:AVX2**，
> 头文件里的 SIMD 内核在测试 TU 里退化成 SSE2（甚至标量）。修好编译开关后 GEMM 段从
> 5–12 GF/s 升到 28–38 GF/s。

### 3.2 C3 的结论：direct kernel 被 im2col+GEMM 打败（同轮，AVX2）

| 形状 | 朴素 fwd | im2col fwd | direct fwd | im2col/朴素 | direct/im2col |
|---|---:|---:|---:|---:|---:|
| conv1 23→32 3×3 p1 @10×9 | 0.6943 | **0.0452** | 0.0710 | 15.35× | 0.64×（慢 1.57×） |
| block 32→32 3×3 p1 @10×9 | 0.9550 | **0.0590** | 0.0862 | 16.20× | 0.68×（慢 1.47×） |

宽特征图上（只比"direct 内核 vs 等价 GEMM 数学"，同轮）：

| 形状 | direct | GEMM | direct/GEMM |
|---|---:|---:|---:|
| 32×32 C32→O32 | 0.5622 ms（**16.8 GF/s**） | 0.2616 ms（**36.1 GF/s**） | 2.15× |
| 64×64 C32→O32 | 2.5318 ms（14.9 GF/s） | 1.3418 ms（28.1 GF/s） | 1.89× |

**为什么 direct 输**（三条都是实测出来的，写在内核头注里）：
1. MAC:load 比例是 1:1（每个抽头都要重新载入被移位的输入向量），而 GEMM 的 6×16 tile
   能让同一份权重/输入被复用 6 次 / 16 次 —— im2col 那 20–30% 的搬运代价，被这个复用
   优势盖过去了。
2. 单累加器 → 依赖链长 9·C（C=23 时 207 次 fma ≈ 1000 拍才出 8 个输出，实测 0.52 ms）；
   改成 4 条静态累加器链才降到 0.071 ms。但**动态轮转（`switch(slot)`）等于没改** ——
   每拍一次间接跳转会把分支预测打崩。
3. 宽度尾巴若逐像素标量跑，W=9 时那 1 个像素的开销与整个 8 宽向量相当 ⇒ 必须改成
   "右对齐再算一遍 8 宽向量"（重算重叠像素，结果不变）。

⇒ 结论: **不启用 direct**。留下它是因为它把上面三条量化了，将来若出现"超大通道数 +
很窄特征图 + 不支持 GEMM tile"的场景可以再拿出来比。

### 3.4 C4：Winograd F(2×2,3×3)—— 又是"算法更省乘数、但实测更慢"

实现：`backends/simd/winograd3x3.h`（6 个 4×4 变换）+ `layers/conv.h` 的编排
（`V: [16][C][T]`、`U: [16][O][C]`、`M: [16][O][T]`，每个变换位置一次连续的
`(O,C)·(C,T)` 矩阵乘，直接复用 `linalg::matmul*`）。开关 `setWinograd(bool)`，默认关。

**正确性（三条独立闸门，`test_rlcore_conv` 里常驻）**：

| 闸门 | 读数 |
|---|---|
| 单 tile 恒等式：`Aᵀ(GgGᵀ ⊙ BᵀdB)A` == 直接 2×2 相关 | `max\|Δ\|=1.19e-07` |
| 分段对照：实现 vs 显式矩阵 | V `0.000e+00`、U `0.000e+00`、Y `1.458e-07` |
| **伴随恒等式** `⟨BᵀdB, V⟩ == ⟨d, B V Bᵀ⟩` | `\|Δ\|=2.38e-07` |
| 与朴素路径容差对拍（y/dX/dW/db） | y 7.02e-03、dX 1.82e-01、dW 1.89e-02、db 3.96e-03 tol |
| 有限差分闸门 | dX err=1.82e-01 tol、dW 抽样 8.29e-03 tol |

**性能（同轮四路，规则 3）**：

| 形状 | 朴素 fwd | im2col | direct | **winograd** | winograd/im2col |
|---|---:|---:|---:|---:|---:|
| conv1 23→32 3×3 p1 @10×9 | 0.6737 ms | **0.0446 ms** | 0.0704 ms | 0.1137 ms | **慢 2.55×** |
| block 32→32 3×3 p1 @10×9 | 0.9311 ms | **0.0588 ms** | 0.0864 ms | 0.1992 ms | **慢 3.39×** |

`fwd+bwd`：conv1 0.3151 vs im2col 0.1511（慢 2.1×）、block 0.5229 vs 0.1944（慢 2.7×）。

**为什么**：Winograd 省的是**乘法次数**（36→16，2.25×），但我们的形状里
1. 特征图只有 10×9 ⇒ tile 数 T = 5×5 = 25，于是 16 次 GEMM 每条的 N 只有 25
   （`matMul64` 是 6×16 tile，N=25 只够 1 个整 tile + 9 行余数）；
2. 变换本身的加减是纯顺序代码，量级是 4×4×4×2 次/（通道·tile）；
3. 省下的乘法 < 新增的变换 + 变差的分块效率。

⇒ 与 C3 同一个结论：**在这些小图上，im2col + AVX2 GEMM 是最优的可用路径**。
Winograd 只在"特征图大（tile 数足够填满 6×16 tile）+ 通道多"时才可能翻盘；仓库当前
没有任何这样的形状，所以默认关、读数留档。

**这一轮抓到的两个真 bug（都已修，且都加了永久闸门）**：
1. `winoInputTransform` 第一段按**行内**组合（等于右乘 B），而 Bᵀ 必须**跨行**组合
   （B ≠ Bᵀ）⇒ V 全错（分段差 2.67），但 U/Y 都是对的，只看输出会以为写对了。
2. `winoInputTransformT` 第二段抄成了前向的系数（应该用 B 的行而不是 B 的列）⇒
   **dX 符号翻转**（0.862 vs −0.846），而 y/dW/db 全对。
   第 2 条正是"伴随恒等式"这条闸门存在的理由：单看前向/参数梯度永远发现不了它。

### 3.5 与 §3.3 的关系：这次的四种路径同轮对比

| 路径 | conv1 前向 | 相对 im2col | 相对朴素 | 默认启用 |
|---|---:|---:|---:|---|
| 朴素（参考实现） | 0.6737 ms | 15.1× 慢 | 1× | 仅对拍用 |
| **im2col + GEMM** | **0.0446 ms** | **1×** | **15.1×** | ✅ |
| direct 3×3 | 0.0704 ms | 1.58× 慢 | 9.6× | ❌（`setDirect3x3`） |
| Winograd F(2,3) | 0.1137 ms | 2.55× 慢 | 5.9× | ❌（`setWinograd`） |
| GPU（im2col + `rl_gemm_batch`） | 0.1950 ms | 4.4× 慢 | 3.5× | ❌（`setGpu`） |

### 3.6 G1：GPU 前向（im2col + 现有 `rl_gemm_batch`）—— 又是"能跑，但更慢"

实现：`backends/gpu/conv.h`（`convIm2colForward` / 可复用的 `ConvGemmCache`）+
`layers/conv.h` 的 `setGpu(bool)` 编排。**没有写新的 GPU 内核**：卷积 im2col 之后就是
`y[patch][o] = Σ_k patch[patch][k]·W[o][k]`，正是后端已有的 `rl_gemm_batch`
（`Y[s,m] += Σ_k X[s,k]·W[m,k]`）。唯一适配是布局 —— 新增
`simdops::im2col2dRows` 生成 (S, K)（行 = patch），与 CPU 侧 GEMM 用的 (K, S) 相反。

正确性（`test_rlcore_conv [F]`，与 CPU im2col 逐元素对拍，容差 1e-4+1e-4·|·|）：
四组形状全部"结果一致"，最坏 err 4.55e-03–8.32e-03 tol。设备不可用时
`gpuUsedLast()==false` 且**静默回退 CPU**（测试在无 GPU 机器上跳过而不失败）。

性能（同轮，规则 3；RTX 4060 + OpenCL 3.0）：

| 形状 | CPU im2col | GPU | CPU/GPU |
|---|---:|---:|---:|
| conv1 23→32 3×3 p1 @10×9 (batch 1) | 0.0441 ms | 0.2000 ms | **4.5× 慢** |
| block 32→32 3×3 p1 @10×9 (batch 1) | 0.0585 ms | 0.2316 ms | 4.0× 慢 |
| block (batch 16) | 1.0286 ms | 1.9536 ms | 1.9× 慢 |
| block (batch 64) | 3.7696 ms | 7.1527 ms | 1.9× 慢 |

PCIe 量级（按 4.0 GB/s 实测）：batch 1 = 109.9 KB ≈ 0.028 ms；batch 64 = 7 236 KB ≈ 1.852 ms。

**为什么 GPU 反而慢**（两条都能量出来）：
1. **固定开销**：batch 1 只传 110 KB（0.028 ms），实测整次 0.195 ms ⇒ 其余 ~0.17 ms 是
   设备侧启动/同步的固定成本。把 `GpuMatrix` 换成跨调用复用的 `ConvGemmCache`（只省
   分配、权重仍每次上传）后 0.200 → 0.195 ms，说明分配不是主因。
2. **形状太瘦**：`rl_gemm_batch` 的输出行数 = O = 32，而它是给 FC 层设计的
   （M = hidden，512 起、samples 很大）。batch 64 时 kernel 本身 7.23 ms 里传输只占
   1.85 ms，剩下的 5.38 ms 对应 53 M MAC ⇒ 9.8 GF/s，而 CPU AVX2 是 14 GF/s。

⇒ **结论：逐个 conv 走 GPU 不划算**。GPU 在这类网络里唯一可能划算的形态是
"整网驻留设备"（一次上传、多层复用、权重常驻），那是 P1/PPO 的 GPU 通路要做的事，
不是单层卷积能解决的。所以本条路径默认关、读数留档，等整网设备侧方案再说。

**顺带确认的一件事**：`rl_gemm_batch` 是**累加**语义（`+=`），所以 GPU 路径的出参必须先
清零 —— 这一条与 CPU 的 `matmulAcc` 同口径，写进注释了。

### 3.3 一个更重要的发现：测试/探针目标此前**没有 /arch:AVX2**

`rlcore/CMakeLists.txt` 原来写的是 `target_compile_options(rlcore PRIVATE /arch:AVX2)` ——
只作用于库目标。可是 SIMD 内核（`simd_ops.hpp` / `conv3x3.h` / `im2col.h`）全部是**头文件里
的 inline 函数**，测试与探针这些目标自己就要编译它们：库目标之外的 TU 里 `__AVX2__`
未定义 ⇒ 静默退到 SSE2/标量分支。

后果（本轮实测）：direct 内核在测试里只量到 **1.1 GF/s**（那是纯标量路径），我据此差点把
"direct 慢"写成"算法选择错误"；而同一份代码在 `/arch:AVX2` 下是 15–17 GF/s。
现在改成目录级 `add_compile_options(/arch:AVX2)`（GNU 侧 `-mavx2 -mfma`），并在 CMake 里
写了注释说明为什么不能只给库目标加。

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
