# 借鉴 llm.asm 的优化方案（2026-12）

本文把 2026-12-01 那次"通读 `E:\home\github\llm.asm` + 同机配对实测"的结论定稿成一份可执行
方案：每条都带**落点（`文件:行`）**、**依据**、**验收**与**风险**，并显式列出**不做**的项。
执行进度记在 Part 9「执行台账」——**没有实测数字的改动视为未完成**（与
`docs/tensor_optimization_plan.md` 的规矩一致）。

> 行文标记（沿用 `docs/tensor_optimization_plan.md`）：
> **【实测】** 本机跑出来的读数（i5-10400F 6C/12T + RTX 4060 8 GB，探针见 Part 10）；
> **【代码事实】** 引用 `文件:行`；
> **【外部·llm.asm】** 来自 `alesha-pro/llm.asm` 的代码/文档，**不是本仓库的实测**；
> **【推理】** 尚未量测的推断与算式。

---

## Part 0 · 一句话结论

读了 llm.asm 的 6 个子工程（`shared/` 3,857 行汇编核心 + 01..06 六个目标），结论是
**值得借鉴的只有 2.5 条，而且最强的那条不是"纯汇编内核"，是"权重存储位宽"**；
`src/rl/gpu` 侧则**不存在**任何意义的"汇编优化"，但有一个按形状分派就能白捡 2–3× 的开关。

| # | 手段 | 一句话判据 | 收益 | 成本 | 结论 |
|---|---|---|---|---|---|
| **A** | **权重位宽 FP16 → Q8_0** | 撞的正是 `agents_design.md:2568-2577` 记的那堵带宽墙 | GEMV **2.83×**(2.4 MB) / **7.13×**(16 MB)；纯 FP16 存储 **1.63×**（`probe_fp16`，1710²） | 1–2 周（先 FP16） | **做**，但必须过数值门槛 |
| **B1** | 4 个独立累加器 + 循环外一次水平归约 | `dot()` 是**单**累加器且每个输出付一次 `hadd` | **1.38×**（L1/L2 常驻）～**2.24×**（长点积） | 0.5 天 | **做**（动 golden 值） |
| **B2** | **6×16 寄存器分块（12 累加器）** | 与现装 `matMul64` **逐位相同** | **1.31×–2.06×** | 1 天 | **做**（零数值风险） |
| **B3** | 单调流式软件预取 | 位置比开关重要（我踩过一次） | ~0（带宽饱和时无意义） | — | 顺手，不单独立项 |
| **C** | 零 libc 线程池（clone+futex） | 你已多 worker + 带宽墙 | **负收益** | — | **不做**，只抄"区间划分⇒逐位可复现"的语义 |
| **D** | INT8 定点 + **0-LSB parity** 验证方法论 | 抄流程不抄代码 | 让 A 可验收 | 跟 A 一起 | **做** |
| **E** | GPU 侧"汇编优化" | 三层里只有第三层有意义 | GEMV 按 K 分派 **1.96×–3.08×**；`__local` 分块 **0.89×**；fp16 GEMM **0.54×** | 0.5–2 天 | 只做"按 K4 分派"，其余**不做** |

**最反直觉的一条**：`src/rl/gpu` 的 `__local` 分块与 fp16 权重**实测都是负收益**
（0.89× / 0.54×），而 `docs/gpu_acceleration_recommendations_2026_11.md:72` 里
"真实可优化空间 3–7×"的假设对 `rl_gemm_batch` **不成立**——它已经到 894–1021 GFLOP/s，
且**不是带宽受限**（若受限，fp16 至少该持平而不是慢一半）。

---

## Part 1 · 为什么这两个工程可比

| | `llm.asm` | 本仓库（chess） |
|---|---|---|
| 计算形态 | decode = GEMV（M×K 大权重 × 单列），prefill 也是逐 token GEMV | GEMV 主导：`gemv_ikkj` 是 `Layer::forward`、注意力 q/k/v、MoE gate、策略头的**共同形状** |
| 上限 | 内存带宽（峰值 tok/s 在 40 线程饱和） | 内存带宽（`agents_design.md:2568-2577` 的流量账 + `:2553-2560`：2→8 worker 每线程 ms/sim 退化 **6.56×**） |
| 框架 | 零 libc、零运行时依赖、纯 NASM | 零外部依赖、纯 C++/SIMD（无 BLAS、无 OpenMP） |
| 差异 | 单进程单 forward 跑满 32 核；权重 600 MB 级 | 4–6 worker 各跑一棵树；权重 3.75–5.81 MB/sim；无 KV-cache |

⇒ 可迁移的是**手法**（布局 / 分块 / 位宽 / 归约形态），不是代码；而"线程池把单次 forward
打满"这类**架构级**做法因两侧并行模型不同而不可迁移（Part 4）。

---

## Part 2 · 手段 A：权重位宽（唯一能突破带宽墙的一条）

### 2.1 【实测】同机配对（`test/probe_llm_asm_cpu_main.cpp`）

GEMV（`o = W·x`，MSVC `/O2 /arch:AVX2 /fp:precise`，best-of-5）：

| 形状（权重大小） | 现装 `dot()` 单累加器 | 4 累加器 | **Q8_0 int8×int8** | 4acc | **Q8** | 备注 |
|---|---:|---:|---:|---:|---:|---|
| 90×360（130 KB） | 0.0030 ms | 0.0022 | 0.0015 | 1.38× | 1.99× | L1/L2 常驻 |
| 360×1710（2.4 MB） | 0.0760 ms | 0.0686 | 0.0269 | 1.11× | **2.83×** | fp32 已达 **32.4 GB/s** |
| 192×64 | 0.0010 | 0.0009 | 0.0011 | 1.10× | 0.89× | K 太小，int8 有固定开销 |
| 64×192 | 0.0010 | 0.0008 | 0.0007 | 1.17× | 1.46× | |
| **1024×4096（16 MB）** | 1.813 ms | 1.877 | **0.2542** | 0.97× | **7.13×** | fp32 只有 **9.25 GB/s** |
| **2048×2048（16 MB）** | 1.851 | 1.762 | **0.2412** | 1.05× | **7.67×** | 同上 |

数值：Q8_0×Q8_0 的 `max|err|` = **0.2225**（输出量级 ~100 ⇒ 相对 **~0.2%**）；这是**真的改数值**，
不是舍入噪声。

### 2.2 两个读数（这堵墙的两种形态）

1. **L3 常驻区**（≤ 2–3 MB）：fp32 已跑到 **32.4 GB/s**，是这台 i5 单线程的实际可达带宽 ⇒
   **加累加器只有 1.11×**，只有减字节有效。
2. **DRAM 区**（16 MB > 12 MB L3）：fp32 掉到 **9.25 GB/s**，4 累加器**完全无效（0.97×）**，
   Q8 直接 **7.13×**。

本仓库每 sim 权重流量 **3.75–5.81 MB**（`docs/training_optimization.md:561-566` 的流量台账），
正好卡在 12 MB L3 的边界上、且 4–6 个 worker 互相挤 L3 ⇒ **落在最难受的区间**，
`probe_fp16` 的既有读数（`docs/gpu_acceleration_recommendations_2026_11.md:113`：CPU 带宽
**1710² 1.63×、小形状 0.8–1.3×**）正好印证这个形状依赖 —— 应当是**下限**而不是上限。

### 2.3 可抄的六个细节（【外部·llm.asm】）

1. **每行 split 布局，行跨距强制 64 B 对齐**：`row_stride = K + (K/32)*2`（fp16 scale）或
   `K + (K>>3)`（fp32 scale），`shared/matmul.asm:1-12` ⇒ 每行起点都落 cache line 边界，
   流预取器不跨行重启。
2. **scale 用 FP16 存**：`.asmbin` v2 = 613.66 MiB vs v1 = 649.18 MiB，光这一项省 **5.5%** 带宽
   （`01-qwen3-inference/README.md:158-167`）。本仓库连 fp16 都还没接线（`grep _cvtph2ps` = 0）。
3. **块内 int8×int8 用 abs/sign 消掉 widen**：`vpabsb`(激活) + `vpsignb`(权重×sign) +
   `vpmaddubsw` + `vpmaddwd`，32 B 块、一次循环吃 **4 块 = 128 B**、**4 个独立 fp32 累加器**
   （`shared/matmul.asm:277-330`）。
4. **scale 合并到 fp32 累加侧**：`[s0·xs0 … s3·xs3]` 用 `vpermilps` 广播，整段 int32 精确累加、
   只在最后乘一次（`shared/matmul.asm:306-329`）——这是"量化但不积累漂移"的纪律。
5. **激活每层只量化一次**（`quantize_x_q8_0`，`shared/matmul.asm:136-232`），结果 32 B 对齐塞 L1。
6. **双路径 + 运行时格式自动检测**（`FAST_Q8=0/1` 编译期开关；v1 fp32/v2 fp16 scale 由 header
   flags 自动识别，`shared/matmul.asm:74-80`）。

### 2.4 风险与前置条件

| 风险 | 后果 | 缓解 |
|---|---|---|
| 数值变了（相对 ~0.2%） | `test_transformer` 的 FNV 指纹、`netDigest`、`test_weights` 的 49 条断言、`bench_policy_agreement` 的选点一致率**全部会红** | **先只做 FP16 存储**（误差 1e-4 级），确认链路与对拍口径；INT8 另立一档 |
| 量化权重与 `weightio.hpp` 的 v2 字节格式冲突 | 存量权重文件读不了 | **不碰现有格式**：新增"推理专用量化副本"（旁挂文件），存量 `.wgt` 原样保留 |
| MoE 每专家形状小（如 64×192） | int8 反而慢（实测 0.89×） | 按 `M·K` 大小分派：`M·K < ~32k` 走 fp32，否则走 Q8 |

### 2.5 落地顺序

1. **FP16 存储 + `_mm256_cvtph2ps`**（只改读取侧与一个 GEMV 内核；`probe_fp16` 已有骨架）。
2. 用 Part 5 的 parity 门槛评估 INT8。
3. 只有前两步都量出正收益，才动 `Layer::forward` 的分派。

---

## Part 3 · 手段 B：三个内核手法（B2 逐位无损）

落点都在两个文件里：`src/rl/simd/avx2func.hpp`、`src/rl/simd_ops.hpp`。

### B1 · `dot()` 换 4 个独立累加器 + 循环外一次归约

* **【代码事实】** `avx2func.hpp:1073-1095` 是**单** `__m256` 累加；`:40-47` 的 `reduce()`
  是"两次 `vhaddps` + `storeu` + 两次标量加"，**每个输出元素付一次**（`dot` / `ikjk` / 方差全用它）。
* **【外部·llm.asm】** 全程 4 个累加器：`shared/matmul.asm:281` 明写 "4 independent f32
  accumulators (hides FMA latency!)"。
* **【实测】** 1.38×（90×360）/ 1.11×（360×1710，此时已带宽饱和）/ 长点积上限 2.24×。
* **风险**：舍入顺序变（实测 `max|err|` 从 7.6e-6 档变到 1.4e-5 档），**会动 golden 值** ⇒
  需要一次统一的重新基线（与 B2 一起做，只做一次）。

### B2 · `matMul64` → 6×16 寄存器分块（**建议先做这条**）

* **【代码事实】** `avx2func.hpp:1303-1379`：1 行 × 8 k × 8 j、**单**累加器 8 深依赖链、
  `z` 每 8 个 k 读+写一次；而且入口被 `simd_ops.hpp:436-439` 的 `useBlocked()`
  （`zRow*zCol*xCol >= 128³ = 2.10M MAC`）挡着 —— 本仓库实际形状
  `90×64×192 = 1.10M`、`90×48×48 = 0.39M` **全部低于门槛，分块内核几乎从不生效**。
* **【外部·llm.asm】** `03-minigpt-train/sgemm.asm:734-855`：12 个 YMM 累加器、k 循环**零栈访问**、
  `z` 每 tile 只读一次写一次；`:857-960` 的 edge tile 覆盖任意 `mr∈1..6 / nr∈1..16`
  （连 vocab=65 这种尾数都吃得下）⇒ **可以直接删掉那个 128³ 门槛**。
* **【实测】** 1.87×（90×64·64×192，52.2→97.6 GFLOP/s）/ 2.06×（90×192·192×64，46.7→96.3）/
  1.76×（90×1710·1710×360，32.0→56.3）/ 1.31×（90×192·192×90）。
* **【实测】逐位相同**：5 个形状上两内核的 `max|err| vs fp64` **每一位都一致**
  （3.466e-06 / 3.466e-06 ……）—— 因为每个输出元素仍按 **k 升序**累积同样的乘积，
  只是同时维护 12 个互不相交的 tile 累加器。**在这套"可复现/逐位"纪律下这是最安全的一条。**
* **验收**：`test_grad` 的 ns/MAC + `test_transformer` 的指纹必须**不变**（预期不变）。

### B3 · 单调流式软件预取（顺手，不单独立项）

* **【外部·llm.asm】** 预取点在**行内块循环里**，目标是 `[w + K + offset]`，即"当前行的 scale 区
  → 下一行的权重"，全程单调，不跨页、不打断硬件流预取器（`shared/matmul.asm:284-289`）。
* **【实测·踩坑】** 我第一版把 `_mm_prefetch` 放在**每行开头**预取一次，360×1710 只拿到 1.11×；
  根本原因是该形状**已经带宽饱和**，预取没有余量。本仓库 0 处 `_mm_prefetch`，
  但工作集大头在 DRAM、硬件预取器已经够用 ⇒ **不要为它单独改代码**，跟着 B1/B2 顺手加。

---

## Part 4 · 手段 C：确定性线程池 —— 只抄语义，不抄实现

* **【外部·llm.asm】** `shared/threads.asm:1-14` / `03-minigpt-train/sgemm.asm:52-712`：
  4 行对齐的静态行区间划分 ⇒ **1T..64T 逐位一致**；64 B cache-line 隔离的完成槽避免跨 CCX
  原子争用；自旋→futex 混合等待（`:30-36` 的 `SPIN_LIMIT_*`）。
* **【代码事实】** 本仓库 `src/rl/` 内**完全没有** intra-op 并行（`std::thread` / `#pragma omp` /
  `hardware_concurrency` 在 `src/rl` 命中 0）；并行只在游戏级（`ppo_selfplay_mt.hpp:168-169`，
  1 learner + W workers，各自私有 `withGrad=false` 网络）。
* **【实测·外部】** `agents_design.md:2539-2560`：2→8 worker 每线程 ms/sim 退化 **6.56×**
  ⇒ **已经饱和的是内存带宽，不是核**；对搜索热路径再加 intra-op 并行是**负收益**。
* **结论：不做。** 唯一值得记下的是它的**可复现语义**：将来若要在**单线程场景**
  （GUI 单步思考 / BC 推理 / 离线评测）加并行，就用"输出行区间静态划分 + 每个输出元素仍按 k 升序"，
  这样能保住逐位一致的承诺。

---

## Part 5 · 手段 D：INT8 定点 + "0-LSB parity" 的验证方法论

* **【外部·llm.asm】** `05-ebpf-jev/ml/fixed_point.py` + `ml/parity.py`：全整数推理
  （`i8` 权重 / `i32` 偏置 / shift 重量化 / 256 项 sigmoid LUT，**0 浮点**），配一套
  **500 条确定性 golden 向量**，要求 Python 参考实现与编译产物 **500/500 0-LSB 一致**
  （`05-ebpf-jev/README.md:10`）。
* **为什么抄**：本仓库的纪律是"每处数值变化都要对拍"，但量化是**第一类会静默改变
  策略选点**的改动。现成的 `bench_policy_agreement` / `test_transformer` 指纹是**逐位**门槛，
  一旦量化就全红；更需要一条"**允许改数值、但不许改结论**"的门槛。
* **建议口径**（【推理】，需先拍板）：
  1. 用当前 fp32 网络在固定开局集上生成 `parity_vectors`（状态 → 动作概率 / value）；
  2. 量化路径的验收 = `max|Δlogit|` 与 **argmax 一致率**双阈值（例如 ≥ 99.9%）；
  3. 与 `bench_anchor` 的 Elo 置信区间联用，确认"没有统计上可分辨的棋力差"。

---

## Part 6 · `src/rl/gpu` 的结论：没有"汇编优化"，但有一个白捡的开关

### 6.1 三层"汇编"逐层判定

| 层 | 是什么 | 判定 |
|---|---|---|
| L1 x86-64 汇编（llm.asm 那种） | 宿主侧 `clEnqueue*` / `clFinish` / 打包/读回 | ❌ 固定成本。`gpu_acceleration_recommendations_2026_11.md:64` 量的是 **10.4 µs/enqueue、16.5–18.4 µs/+fence**（驱动+PCIe），写机器码改不动 |
| L2 GPU ISA（PTX/SASS/GCN） | 手写 PTX / 内联 SASS | ❌ 内核是运行时从字符串编译（`backend.cpp:48` `kKernelSource`），本来已过 `ptxas`；且离 roofline 远，瓶颈不在指令选择（见 6.2 的 fp16 反证） |
| L3 "等价于汇编"的底层手法 | 线程↔数据映射、归约形态、tile 形状、寄存器预算、存储位宽 | ✅ **唯一有收益的一层** |

### 6.2 【实测】配对读数（`test/probe_llm_asm_gpu_main.cpp`）

GEMV（K1 = 现装 `rl_gemv_row`，`backend.cpp:51-59`）：

| 形状 | 现装（us） | 一行一 WG + `__local` 归约 | 加速 | +fp16 权重 | 再加速 |
|---|---:|---:|---:|---:|---:|
| 60×64（tanh/head） | 16.50 | 11.52 | 1.43× | – | – |
| **360×1710（FFN）** | 30.37 | **9.87** | **3.08×** | 9.57 | 1.03× |
| **1710×1710（Wq/Wk/Wv/Wo）** | 31.99 | **16.32** | **1.96×** | 14.19 | **1.15×** |
| **8100×64（策略头）** | 10.21 | 32.48 | **0.31×（慢 3.2 倍）** | – | – |

GEMM（K3 = 现装 `rl_gemm_batch`，`backend.cpp:65-102`）：

| 形状 | 现装 | `__local` 分块版 | 加速 | fp16 权重版 | 加速 |
|---|---:|---:|---:|---:|---:|
| 64×64×64 | 11.02 µs | 11.10 | 0.99× | – | – |
| **64×1710×1710** | **418 µs（894 GFLOP/s）** | 452 | **0.93×** | **679 µs** | **0.54×** |
| 32×360×1710 | 183 µs | 199 | 0.92× | – | – |
| 8×90×64 | 10.06 µs | 11.36 | 0.89× | – | – |

对拍：wg 版 vs fp64 rel err `2.1e-05`；两个 GEMM 版都 `1.1e-07`；fp16 版 rel diff `1.6e-04–2.4e-04`。

### 6.3 三个结论

1. **GEMV 的真杠杆是"归约形态"，不是位宽**：把"一行一个 work-item"换成"一行一个 workgroup +
   `__local` 树归约"，长 K 形状 **1.96–3.08×**。这与 CPU 侧 `dot()` 单累加器是**同一类错误**，
   但落地写法完全不同。
2. **收益强烈依赖 K**：策略头 K4=16 用 wg 版**慢 3.2 倍**（8100 个 workgroup 各干 16 个 float4）。
   ⇒ **按 K4 分派**，不要全局替换。**这是当前唯一能白捡的 2–3×，且只影响推理路径。**
3. **"3–7× 空间"的假设对 `rl_gemm_batch` 不成立**：`__local` 分块 0.89–0.99×（NVIDIA 的 L1/L2
   已经把 16× 冗余读吃掉，加的 barrier 反而亏）；fp16 **0.54×（更慢）**——**反证它不是带宽受限**，
   而是**发射/寄存器**受限（4×4 tile + 16 个 `float4` 累加器 = 64 个 float 寄存器）。
   894 GFLOP/s ≈ 4060 峰值 15 TFLOP/s 的 6%，理论有空间，但**不在分块与位宽这两条路上**，
   在 tile 形状（4×4 → 8×4/8×8）与寄存器预算上。

### 6.4 建议

| # | 动作 | 预期 | 成本 | 风险 |
|---|---|---|---|---|
| 1 | **GEMV 按 K4 分派**：`K4 ≥ ~64`（K ≥ 256）走 wg 归约，否则保留 `rl_gemv_row` | 长 K 层 **2–3×** | 0.5–1 天 | 低（求和顺序变，rel 2e-5；过 `test_gpu` 等价门槛即可） |
| 2 | GEMM tile 形状实验：4×4 → 8×4 / 8×8，配 `reqd_work_group_size` + `vec_type_hint`，用 `clGetKernelWorkGroupInfo(CL_KERNEL_PRIVATE_MEM_SIZE)` 查溢出 | 未知，可能是剩下唯一 1.5–2× | 1–2 天 | 中：8×8 大概率溢出，看读数说话 |
| 3 | 你已列的 P3 融合内核 / 减少 enqueue 次数 | 60×64、8100×64 这类形状**完全被 10.4 µs 启动开销主导**（实测 10–16 µs 即"算完就走"） | 3–5 周 | 口径要先拍板（`gpu_acceleration_recommendations_2026_11.md:1172`） |
| ❌ | 手写 PTX/SASS | 现在离 roofline 远，ISA 是最后 10% | — | — |
| ❌ | `__local` 分块 | **实测 0.89–0.99×** | — | — |
| ❌ | fp16 权重用于 GEMM | **实测 0.54×** | — | — |

**什么时候手写 GPU 汇编才值得**（判据，供以后引用）：当某内核已到 roofline 的 70–80%，
且瓶颈是寄存器分配/指令调度，或必须用专用指令（`dp4a` / `mma` / `cp.async`）时才考虑。
前者正确的做法不是手写 ISA，而是给编译器喂提示（`reqd_work_group_size`、`vec_type_hint`、
`-cl-nv-maxrregcount`）；后者在 OpenCL 里也**不是写汇编**，而是启用扩展
（`cl_khr_integer_dot_product` / `cl_khr_subgroups`）。

---

## Part 7 · 先做的核对：profile 优先（一个反常读数）

在动 Part 2/3 之前必须先坐实一件事。**【实测】** 在已构建产物上量端到端
（`bench_ppo_sims.exe`，默认骨干、随机权重、本机）：

| 配置 | ms/模拟 |
|---|---:|
| `--sims=10` | 25.5 |
| `--sims=80` | 33.5 |
| 线性拟合 | 斜率 **34.7 ms/sim**，截距 ≈ 0（几乎全是 per-sim） |

三个数对不上：

* 本机实测 ≈ **35 ms/sim**；
* `docs/mcts_sims_scaling.md:36-38` 记的是 **6–9 ms/sim**（另一台机器 / 另一骨干）；
* 按带宽模型 `3.75 MB/sim ÷ 8 GB/s` ≈ **0.5 ms/sim**。

⇒ **在这个默认骨干下，矩阵乘占不到 2%**。扣得上量级的嫌疑项：

| 嫌疑 | 落点 | 依据 |
|---|---|---|
| `encodeStateFor` 每 sim **90 次** `Chess::isAttacked()` + 1710 浮点 `zero()` + ~35 次分散单浮点写 | `src/ppomcts_agent.cpp:285-343`（`isAttacked` 循环 `:314-320`，注释自述"90 次调用/次编码"） | 【代码事实】 |
| 每个 forward **32,400 次标量 `std::exp`**（4 头 × 90×90），三趟标量循环；而向量化 Cephes exp 躺在 `avx2func.hpp:699-770`（`exp256_ps` / `exp()`）无人使用 | `src/rl/seq_transformer.hpp:1866-1887`（`std::exp` 在 `:1877`；该文件 `std::exp` 命中数 = 1） | 【代码事实】 |
| `reduce()` 被**每个输出元素**付一次 | `avx2func.hpp:40-47` | 【代码事实】 |

**执行顺序因此是**：先 `probe_seq_cost` / `probe_attn_matrix` 把 profile 坐实 →
再决定往 Part 2/3 投。若确认 encode/softmax 占大头，那 llm.asm 里对应的**不是内核**而是
`06-README.md:76-88` 的 **142.8×**：那是靠 **LCP 前缀 KV-cache 复用**（13.3 s → 93 ms）拿到的，
对应到本仓库就是 **`encodeStateFor` 的增量更新**（只改动的棋子 + 2 个 attack 平面），而不是整块重建。

---

## Part 8 · 不做清单

| 项 | 理由 |
|---|---|
| **零 libc 线程池（clone + futex）** | 本仓库已 4–6 worker 且撞在带宽墙上（`agents_design.md:2553-2560`，每线程 ms/sim 退化 6.56×）⇒ 负收益 |
| **2 MiB 大页 identity map** | 只有裸机成立（`02-baremetal-os/README.md:191`）；Linux 下 llm.asm 自己也只能靠 `tmpfs huge=always` 提示（`01-qwen3-inference/README.md:123-132`） |
| **AVX1/SSE2 双实现宏体系** | 本仓库已有 SSE2 回退（`src/rl/simd/sse2func.hpp`） |
| **15 KB / 33 KB 体积目标、零 libc、BPE tokenizer、futex/syscall 封装** | 与 chess 无关（体积目标反而会限制后面的分块/量化） |
| **把 llm.asm 的 x86 内核搬进 GPU 路径** | ISA 不同；可迁移的只有"布局 / 分块 / 位宽"三个概念 |
| **GPU 侧 `__local` 分块、fp16 GEMM** | **实测负收益**（0.89–0.99× / 0.54×） |
| **INT8 训练路径** | GPU GEMM 不是带宽受限（fp16 反证），量化只会引入噪声；量化只在**纯推理**路径有意义 |
| **用 x86 汇编优化宿主侧 enqueue** | 10.4 µs 是驱动+PCIe 固定成本 |

---

## Part 9 · 执行台账与验收

| 序 | 项 | 落点 | 预期 | 验收 | 状态 |
|---|---|---|---|---|---|
| 0 | profile 核对（Part 7） | `probe_seq_cost` / `probe_attn_matrix` | 定位 35 ms/sim 的去向 | 两份探针读数写回本文 Part 7 | **待做（前置）** |
| 1 | B2：6×16 分块 + 删 128³ 门槛 | `avx2func.hpp:1303` / `simd_ops.hpp:436` | 1.3–2.1× | `test_transformer` 指纹**不变** + `test_grad` ns/MAC | 待做 |
| 2 | B1：4 累加器 + 树形 `reduce()` | `avx2func.hpp:1073, :40` | 1.4–2.2× | golden 值统一重新基线（与 1 一起，只做一次） | 待做 |
| 3 | A-1：FP16 权重存储（CPU） | `layer.h` 只读侧 + 一个新 GEMV 内核 | **1.63×**（1710²）/ 小形状 0.8–1.3× | `probe_fp16` 口径；数值 ≤ 1e-4 | 待做 |
| 4 | D：parity 门槛 | `test/` + `bench_policy_agreement` | — | ≥99.9% argmax 一致 + `bench_anchor` Elo 无统计差 | 待做（3 之后） |
| 5 | A-2：Q8_0 推理副本 | 旁挂权重文件，不碰 v2 格式 | 2.8–7×（按 L3 驻留） | 过第 4 项的门槛 | **等 0/3/4** |
| 6 | E-1：GEMV 按 K4 分派 | `backend.cpp:51` + 一个 `gemv_wg` | 长 K 层 2–3× | `test_gpu` 等价性 + 新探针配对 | 待做 |
| 7 | E-2：GEMM tile 形状实验 | `backend.cpp:65` | 未知（1.5–2×?） | 同上 + `CL_KERNEL_PRIVATE_MEM_SIZE` 无溢出 | 待做（可选） |

---

## Part 10 · 产出物与复现

### 10.1 探针

| 文件 | 内容 | 编译（**未接 CMake**，手动） |
|---|---|---|
| `test/probe_llm_asm_cpu_main.cpp` | 现装 `gemv_ikkj`/`dot()` vs 4 累加器 vs Q8_0；现装 `matMul64` vs 6×16 | `cl /nologo /O2 /arch:AVX2 /fp:precise /EHsc /MD probe_llm_asm_cpu_main.cpp /Fe:probe_llm_asm_cpu.exe` |
| `test/probe_llm_asm_gpu_main.cpp` | 现装 `rl_gemv_row`/`rl_gemm_batch` vs wg 归约 / `__local` 分块 / fp16 | `cl /nologo /O2 /arch:AVX2 /EHsc /MD probe_llm_asm_gpu_main.cpp /Fe:probe_llm_asm_gpu.exe`（运行时 `LoadLibrary("OpenCL.dll")`，不需要 Qt、不需要 `OpenCL.lib`） |

两者都**故意不接 CMake**：它们不依赖 `RL_CORE`，接进去只会给 3,217 行的 `CMakeLists.txt`
再加一个永不被 ctest 执行的目标。要接的话按 `probe_gpu_*` 的口径另立阶段。

### 10.2 本次探针自身的错误与更正（记账）

按本仓库惯例，把自己引入的问题也记下来：

1. **CPU 探针 v1**：`_mm_prefetch` 放在每行开头而不是块循环里 ⇒ 360×1710 只拿到 1.11×，
   一度误判"4 累加器无用"。更正后才看清：那个形状**已经带宽饱和**（32.4 GB/s）。
2. **CPU 探针 v2**：Q8_0 路径要求 `K % 32 == 0`，而 1710/90/360 都不是 ⇒ 首版按行跨距读写
   越界，`STATUS_HEAP_CORRUPTION`（`0xC0000374`）。更正：按 `Kp = ceil(K/32)*32` 零补齐，
   在对拍里说明用的是补零区。
3. **CPU 探针 v3**：计时循环里 `z` 是累加的，直接拿 `z` 做对拍 ⇒ `max|err|` 全是 `1e+4` 量级
   的假读数。更正：对拍前单独清零重跑一次。
4. **GPU 探针 v1**：`gemm_local` 写回时漏了线程在 tile 内的偏移（`rowA`/`rowW`）⇒ 16 个线程写
   同一批格子，`rel|err| = 1.0`，一度得出"`__local` 无收益"的**错误**结论。更正后才得到
   真实读数 0.89–0.99×（结论不变，但理由变了：不是"算错"而是"barrier 抵掉了复用收益"）。
5. **GPU 探针 v2**：`rl_gemv_row` 用 `local=64` 启动而 `global=60`（不是 64 的整数倍）⇒
   `CL_INVALID_WORK_GROUP_SIZE`，enqueue 静默失败，读数是 **0.03 µs** 的假值。更正：shipped
   内核不指定 local size，由驱动决定。
6. **GPU 探针 v3**：缓冲区按"精确 M 行"分配，而生产内核假定 `rows_pad = ceil(M/64)*64`
   （`backend.cpp:1658,1729`）⇒ 尾部 group 读到补齐区之外。更正：按仓库布局补齐后再比。
   **这不是内核缺陷**，是探针没照抄生产的内存契约。

### 10.3 外部参考（【外部·llm.asm】，本地路径 `E:\home\github\llm.asm`）

| 主题 | 位置 |
|---|---|
| Q8_0 布局 / FP16 scale / INT8 内核 / 4 累加器 / 预取 | `shared/matmul.asm:1-34, 136-232, 277-330, 394-449, 460-500` |
| 6×16 SGEMM / edge tile / tile 划分 | `03-minigpt-train/sgemm.asm:52-712, 734-960` |
| 零 libc 线程池 | `shared/threads.asm:1-14` |
| 推理基准与数值对拍表 | `01-qwen3-inference/README.md:204` |
| 大页提示（Linux 侧） | `01-qwen3-inference/README.md:123-132` |
| INT8 定点 + 0-LSB parity | `05-ebpf-jev/ml/fixed_point.py`、`ml/parity.py`、`05-ebpf-jev/README.md:10` |
| 前缀 KV-cache 复用 **142.8×** | `06-zero-app-os/README.md:76-88` |



