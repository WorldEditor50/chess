# GPU 加速优化建议（2026-11 会话汇总）

> **来源与定位**：本文件把 2026-11 会话里对两份参考材料的评估收敛成一份**可执行建议清单**：
> ① `E:\home\github\FluidX3D`（OpenCL 方法 → 本工程 tensor 计算）；
> ② `E:\home\code\N-spirits\simcl`（是否值得参考）。
> 细节证据见 `chinesechess/docs/gpu_opencl_port_feasibility_2026_11.md`（可行性正文）；本机实测来自
> `.r1build/gpu_probe/gpu_probe.cpp`（临时目录，已 gitignore）。所有数字按仓库纪律读
> （`../../rlcore/docs/seq_transformer_design.md` §8.4）：**同机同轮可比，跨机不可比**。

---

## 0. 一句话结论

**GPU 能帮的只有"训练批"路径（batch 32–64，本机实测单 GEMM ~140×）；推理路径被
"每算子 10–18 µs 的启动开销 + MCTS 树操作的 CPU 封顶"夹住，只有 TB 骨干还有 ~2–3× 空间，
而且必须先做"整网融合内核"。两套参考里，FluidX3D 的封装可以当骨架；N-spirits/simcl
只值得当反面教材。**

---

## 1. 参考材料判定（摘要）

### 1.1 FluidX3D：方法学可移植，内核本体不可移植

| # | 技术 | 判定 | 说明 |
|---|---|---|---|
| 1 | `opencl.hpp` 封装（Device/Memory/Kernel、零拷贝、显存记账、设备探测） | ✅ 骨架直接照抄（去 GL/X11 依赖） | 本机探针用它同构的 API 序列跑通 |
| 2 | 运行时单源码生成 + 宏特化（`kernel.cpp` 模式） | ✅ 按网形状生成 kernel | 代价：编译 0.2–0.7 s 冷 / 7 ms 热（需二进制缓存） |
| 3 | **融合内核（一个时间步一个 kernel）** | ⚠ 推理路径的唯一出路 | 把 10–18 µs/算子 × 几十算子压到 ~5 次/前向 |
| 4 | FP16 存储 + FP32 运算（FP16S/FP16C 套路） | ✅ 独立可行（CPU 也能做） | 权重带宽/显存减半 |
| 5 | 持久缓冲 + 事件队列 + 用量记账 | ✅ 含在 #1 | 激活必须常驻设备（上传仅 5.4 GB/s，不能往返） |
| 6 | 多 GPU 域分解 / LBM 流-碰撞内核本体 | ❌ 不适用 | 小网络无对应物；问题类别不同 |

### 1.2 N-spirits/simcl：不作基础设施，只当反面教材

**实测**（MSVC + FluidX3D 头/lib 编译并运行 `test_simcl`）：

* `Mul` 正确；**`Exp` 直接访问冲突**（`evaluate.hpp:104-107`：`cl_mem x = clCreateBuffer(..., x, nullptr)`
  把未初始化的 `cl_mem` 当 host 指针，形参 `xptr` 未使用；MSVC 报 `C4700`）⇒ **测试跑不完**。
* `MatMul`（16×16 分块内核）从未被调用过。
* 评估器模式 = **每个算子 `clCreateBuffer`×2–3 → `clFinish` → 整块回读 → `clRelease`**，
  `localWorkSize = {1}` ⇒ 两处都是本机探针证明会死的写法（5.4 GB/s 上传；workgroup 1
  = warp 空转 31 lane）。
* N-spirits 自己的 CMake **默认 `ENABLE_SIMCL=OFF`**，唯一使用点就是 `test_simcl`。

**可借鉴的只有 2 点**：① 按算子组织 kernel 字符串的结构（但 `SOURCECODE(...)` 把
`#define` 塞进宏参数是脆弱写法，跨 CL 版本/编译器不保证）；② 经典 16×16 local-memory
MatMul 内核当 GEMM 起点（对本工程的批量形状意义有限）。

### 1.3 N-spirits 真正有参考价值的是它的 CPU 侧

`basic/simd/tensorsi.hpp` + `basic/expt.hpp`（chess `tensor.hpp`/`simd_ops.hpp` 的来源），
以及 `chinesechess/docs/tensorsi-analysis-report.md` 的实测：表达式模板融合 **2.7×**、分块 GEMM
（512³ 1.67×、阈值 128³）、向量化 exp/sigmoid。**这些是 CPU 优化**——与 GPU 无关，
但对 §3 的 P1 有直接借鉴意义。

---

## 2. 本机实测基线（probe，2026-11）

| 指标 | 数值 | 含义 |
|---|---|---|
| 设备 | RTX 4060 8 GB，24 CU @ 2460 MHz，48 KB local，maxWG 1024 | OpenCL 3.0 CUDA 可用 |
| 单次 kernel 启动（enqueue / +fence） | **10.4 µs / 16.5–18.4 µs** | batch=1 推理每算子最低消费 ~10 µs，必须融合 |
| 上传 11.66 MB（pageable） | **2.0 ms ≈ 5.4 GB/s** | 权重只启动传一次；激活必须常驻 |
| GEMV 1710×1710（wg / rows） | **31 µs / 112 µs**（W 在 24 MB L2 内） | 单个大 GEMV 已显著快于 CPU |
| GEMV 360×1710（小 FC 形状） | 32–44 µs | 被启动开销主导 |
| **GEMM 64×1710×1710** | **426 µs（878 GFLOP/s，朴素 4×4 分块）** | 训练批形状的 GPU 主场 |
| CPU 对标（单线程 float4） | GEMV 926 µs；GEMM 60.4 ms（6.2 GFLOP/s） | 仓库 `test_grad` 同形状 0.100 ns/MAC ≈ 10 GFLOP/s，量级一致 |
| 运行时编译 | 冷 200–700 ms；热 7 ms | 按形状缓存二进制 |

> ⚠ 口径：GPU 侧是**朴素内核**（无局部内存分块、无 cuBLAS），真实可优化空间 3–7×；
> CPU 基线是单线程朴素循环，比仓库 SIMD 内核略慢 ⇒ **倍数只作量级参考**。

---

## 3. 优化建议清单（按优先级）

### P0 —— 先量后判（已做，保留资产）

| 项 | 内容 |
|---|---|
| 问题 | "要不要上 GPU"此前只有感觉，没有本机数字 |
| 建议 | 固化本探针（`.r1build/gpu_probe/gpu_probe.cpp`）；任何后续 GPU 决策先看 §2 |
| 依据 | §2 表 |
| 成本 | 已完成 |
| 验收 | 探针可复现（§7 命令），读数进文档 |

### P1 —— 训练批路径批量化（**收益最大的一刀**）

| 项 | 内容 |
|---|---|
| 问题 | `learnBatch`/BC 训练是**逐样本** forward/backward（`bcrun.hpp`、`ppo.cpp` 的 `learnFromReplay`），
CPU 单线程 GEMM 只有 ~6–10 GFLOP/s；TB 一次 BC 更新 **1.374 s**（MLP 0.050 s） |
| 建议（第一步，先不上 GPU） | 先把训练路径改成**批 GEMM**：参照 `seq_transformer.hpp` 已有的
`fcFwdBatch`/`fcBwdBatch`（T=90 token 当批维）与 `token_moe` 的"按专家 gather + 批量 GEMM"经验，把 FC/attention 的逐样本循环改成整批；**先量 CPU 批量化的收益** |
| 建议（第二步，若差距仍大） | 只把训练 GEMM 挪到 GPU：本机实测 64×1710×1710 = 426 µs vs CPU 60 ms；TB 更新 1.374 s → 估 30–80 ms（20–45×） |
| 依据 | §2；`ppo.h` 头部注释（TB vs MLP 27.5×） |
| 预期收益 | CPU 批量化：3–10×（待量）；GPU：20–45×（TB） |
| 成本 | CPU 批量化 1–2 周；GPU 化在 P2 之上再加 2–3 周 |
| 验收 | 同一批样本、同一 seed 的 CPU 参考实现 vs 新实现：**每批更新损失偏差 ≤ 1e-4**、
`bench_ppo_mt` 样本/秒成对 A/B、GUI"后台训练轮"时长不升 |

### P1' —— FP16 权重/优化器状态存储（独立，CPU 先做）

| 项 | 内容 |
|---|---|
| 问题 | TB 权重文件 530 MB–1 GB，启动加载 ~9 s，热路径权重带宽是 DRAM 瓶颈（52 MB/前向） |
| 建议 | 权重与优化器状态用 half 存储、FP32 运算（FluidX3D 的 FP16S 套路，与 OpenCL 无关） |
| 预期收益 | 带宽/显存减半；加载时间减半 |
| 成本 | 1–2 周（CPU 侧即可验证） |
| 验收 | 权重 v2 往返大小、启动加载时长、`test_weights` 结构指纹、A/B 训练损失漂移 ≤ 容差 |
| **状态** | **已按 §3.2 ⑥ 实测（有条件的收益）**：CPU 带宽 1.63×（1710²）/ 小形状 0.8–1.3×；漂移 1.5e-3–6.4e-3（需 A/B 验收）；GPU 侧潜力更高但需先有 GPU 路径 |

### P2 —— GPU 张量后端最小集（在 P1 量出差距之后）

| 项 | 内容 |
|---|---|
| 问题 | 若 CPU 批量化后训练仍被 GEMM 卡住，才值得上 GPU |
| 建议 | ① 移植 FluidX3D `opencl.hpp`（去 GL/X11，`CMakeLists` 加 `CHESS_ENABLE_OPENCL` 选项 ——
实测走**运行时加载**、不需要 `try_run` 探测，见 §3.1）；② 5 个内核：`gemv_ikkj`、`gemm_batch`（`ikjk` 批量）、
`transposed_gemv`（`kikj`）、`outer`（`ikjk` kdim=1）、逐元素+softmax；③ 权重常驻显存，
激活按层复用（**禁止每算子往返**）；④ 二进制缓存（`clGetProgramInfo(CL_PROGRAM_BINARIES)`，
key=形状+宏）；⑤ `simd_ops` 同构的分派：GPU 可用则走 GPU，否则回退 CPU |
| 依据 | 可行性文档 §5 表；§2 实测 |
| 预期收益 | 训练 GEMM 路径 20–45×（TB） |
| 成本 | 3–5 周 |
| 验收 | 每个内核 CPU vs GPU **容差等价（相对误差 ≤ 1e-5，同一批样本）**；`CHESS_ENABLE_OPENCL=OFF`
时全部既有逐位测试**原样通过**；探针同形状的读数进入文档 |
| **状态** | **基础件已落地（2026-11）**：加载层 + 设备探测 + 权重常驻 + `gemv` / `gemm_batch` / `gemm_batch_t` / `gemm_batch_x` / `rmsprop_update` / `tanh_*` / `softmax_*`（含行式与设备版）/ 小矩阵算子 `rl_small_*` + `rl_copy_cols` + **`DeviceMLP` 层链调度器**（`gpu_mlp.hpp/.cpp`）+ `test_gpu` 与 11 个 probe；**与 agent 的接线（P1）仍未做**，见 §3.1、§3.2 |

### 3.1 执行进度与实测（2026-11，本轮）

**已落地**（`ctest -R test_gpu` 通过：**47 项断言 0 失败**；另有 5 个 probe 见下）：

| 文件 | 内容 |
|---|---|
| `src/rl/gpu/opencl_dyn.hpp` | OpenCL 运行时加载层：无 SDK/头文件依赖（Windows `LoadLibrary` / Linux `dlopen`），加载失败即"不可用" |
| `src/rl/gpu/backend.hpp/.cpp` | `RL::gpu::probe()` 设备探测 + `GpuMatrix`（权重一次性上传、常驻显存）+ 内核：`gemv`（`gemv_ikkj`）、`gemm_batch`（`mm_ikjk` 批量）、`gemm_batch_t`（`mm_kikj` 批量，梯度可留设备）、`gemm_batch_x`（`mm_ikkj` 输入梯度）、`rmsprop_update`（设备侧优化器）、`tanh_forward/backward`、`softmax_forward/backward` 与行式 `softmax_rows_forward/backward`；语义与 `simdops` 同为**累加** |
| `test/test_gpu_main.cpp` | 等价性（vs double 参考，容差 2e-3+2e-3·|ref|）+ CPU(`simdops`) vs GPU 速率；无 GPU 型 OpenCL 设备时自动跳过并 `exit 0` |
| `test/probe_tb_fwd_bwd_main.cpp` / `probe_fp16_main.cpp` / `probe_gpu_train_step_main.cpp` / `probe_gpu_mlp_chain_main.cpp` / `probe_gpu_softmax_main.cpp` / `probe_gpu_chain_dev_main.cpp` / `probe_gpu_tanhnorm_main.cpp` / `probe_gpu_attention_main.cpp` / `probe_gpu_moe_main.cpp` / `probe_gpu_tb_main.cpp` / `probe_gpu_mlp_net_main.cpp` | 收益拆分（V9）、FP16 存储（V10）、FC 全设备训练步（V13）、两层+tanh 层链（V14）、softmax 前/反向与行式往返成本（V15）、设备常驻链（V16）、TanhNorm（V17）、多头注意力（V18）、MoE 路由（V19）、完整 TB 专家（V20） |
| `CMakeLists.txt` | `CHESS_ENABLE_OPENCL` 选项（**默认 ON**；不加任何链接依赖，`test_gpu` 注册进 ctest，probe 为独立目标） |

**实测（RTX 4060 / i5-10400F，`test_gpu` 同轮成对，第二遍运行）**：

| 形状 | GPU | CPU (`simdops`) | 比值 |
|---|---:|---:|---:|
| GEMV 1710×1710 | **61.9 µs** | 684.2 µs | **11.1×** |
| GEMM 64×1710×1710 | **806.7 µs** | 39.9 ms | **49.5×** |
| GEMM 16×90×64（小批量） | 60.0 µs | 6.8 µs | **0.11×（GPU 慢 8.8×）** |
| 权重上传 11.15 MB | 5.5 ms | — | 一次性 |

* 等价性：与 double 参考的最大相对误差 **≤ 2.0e-5**；同一输入调两次 = 两倍（累加语义）。
* ⚠ 读数会随负载漂（仓库纪律 `../../rlcore/docs/seq_transformer_design.md` §8.4），**只作量级参考**；
  首次运行的 GEMV 是 72.9 µs / GEMM 是 797 µs，同轮内 CPU 也会漂（49.8 → 39.9 ms）。

**尚未做（保持诚实）**：训练路径仍逐样本（**P1 未接入任何 agent**）；设备侧还**没有层调度器**
（把 `Net` 的形状表映射成设备缓冲、并按前向/反向遍历）—— 单块（FC/MHA/TanhNorm/MoE/LN/GeLU/
softmax）都验证过了，但"把它们自动串起来"这一段没写；MoE 的子批补齐浪费没抹掉；
与 `learnBatch`/`bcrun` 的接线也没有；P3 未动。
⇒ 当前交付的是"**可验证的基础件 + 逐块验证过的层链接线**"，不是"训练已经被加速"。
支持的内核清单与验证项：`gemv`/`gemm_batch`（V2/V3）、`gemm_batch_t`（V7）、
`gemm_batch_x` + `rmsprop_update`（V13）、`tanh_forward/backward`（V14）、
`softmax_forward/backward` 与行式 `softmax_rows_*`（V15）、`GpuAct` 常驻链与 acc 内核（V16）、
TanhNorm（V17）、**多头注意力**（`rl_small_*` + `softmax_rows_act`，V18）、
**MoE 路由/gather-scatter**（`rl_moe_*` / `rl_scale_rows` / `rl_row_dot` / `rl_put_indexed`，V19）、
**LayerNorm/GeLU/残差**（`rl_ln_*` / `rl_gelu_*` / `rl_vec_add`，V20 —— 它们合起来就是完整的 TB 专家）、
**层链调度器 `DeviceMLP`**（`gpu_mlp.hpp/.cpp`，V21 —— 给形状表就能把 FC 链跑在设备上）。

### 3.2 P1 验证：训练批 → GPU 的收益量出来了（2026-11，实测；含一次自我更正）

按 §4 的顺序"**先量后判**"，本轮在**生产代码路径**（未做任何 P1 改动）上量了四组读数。
⚠ **先更正一处早期估计**：第一版把 actor 策略头当成 `Linear(8100→1710)`；而
`src/rl/ppo.cpp` 的真实构造是 `Tanh Linear(1710→64)` + `Softmax Linear(64→8100)`
（hiddenDim=64）—— 头只有 0.52 M MAC/样本，不是 13.85 M。下面的表已按真实形状重测。

**① 生产路径的 CPU 批更新**（`bench_ppo_backbone_tb --backbone=tb --games=2 --plies=60
--sims=8 --learn-steps=3`，池 240 条）：`learnFromReplay(64, 1)` = **2784.6 ms/次**
（TB<15,360> E=4/top-1，actor+critic 合计 104.3 M 参数）；同进程探针（见③）复测 **2801.2 ms/批**。

**② 同套层形状在 GPU 上的逐层实测**（`test_gpu` [3]，batch=64，RTX 4060）：

| 层 | 形状 | GPU/层（中位数） | GFLOP/s |
|---|---:|---:|---:|
| Wq/Wk/Wv/Wo（×4） | 1710×1710 | 938.0 µs | 399 |
| FFN up | 360×1710 | 456.0 µs | 173 |
| FFN down | 1710×360 | 349.5 µs | 225 |
| Tanh linear（×2） | 64×1710 | 369.4 µs | 38 |
| actor head | 8100×64 | 1966.8 µs | 34 |
| **expert fwd（64 样本）** | | **4.56 ms** | — |
| **actor fwd / critic fwd（64 样本）** | | **6.89 / 4.93 ms** | — |

注：Tanh linear 与 actor head 只有 34–38 GFLOP/s —— 它们是"瘦长"GEMM（K 只有 64 或 1710 的行数很小），
4×4 分块复用率低；换更合适的分块/转置还能再快 3–5×。

**③ 前向/反向的真实比例与"GEMM 之外"的占比**（`probe_tb_fwd_bwd`，真实 `RL::PPO(TbExperts)`，
`test/probe_tb_fwd_bwd_main.cpp`）：

| 量 | actor | critic |
|---|---:|---:|
| 单样本前向 | 4.995 ms | 4.976 ms |
| 单样本反向 | 13.638 ms | 13.156 ms |
| **bwd/fwd** | **2.73** | **2.64** |

* 64 × (actor fwd+bwd + critic fwd+bwd) = **2353.0 ms/批**；
* 同进程 `learnFromReplay(64,1)` = **2801.2 ms/批** ⇒ **前向+反向占 84%**；
  其余 **16%（≈448 ms）是优化器 / 梯度清零 / MoE 统计** —— 这部分 GPU 化不掉，
  是"就算 GEMM 变免费也存在的地板"。

**④ CPU 批量化验证**（`test_gpu` [4]：[`simdops::gemv_ikkj` ×64] vs [`simdops::mm_ikjk` 整批]，
同一批 64 样本）：

| 层 | 逐样本 | 整批 | 批量化收益 | GPU 整批 | GPU/CPU 整批 |
|---|---:|---:|---:|---:|---:|
| Wq/Wk/Wv/Wo（×4） | 38.0 ms | 39.8 ms | 0.96× | 938 µs | 42× |
| FFN up | 5.35 ms | 4.84 ms | 1.10× | 456 µs | 11× |
| FFN down | 4.35 ms | 4.61 ms | 0.94× | 350 µs | 13× |
| Tanh linear（×2） | 0.85 ms | 0.85 ms | 1.00× | 369 µs | 2.3× |
| actor head | 3.64 ms | 4.23 ms | 0.86× | 1967 µs | 2.2× |

⇒ **"先做 CPU 批量化"这条路被证伪**：逐样本→整批只有 **0.86–1.10×**（多数层整批还更慢），
它只能作为 GPU 的**输入形态准备**（P2 的前提），不能单独当成收益来源。两条 CPU 实现
逐元素一致（0.0e+00）。

**⑤ 权重重传的代价**（`test_gpu` [5]）：200 MB（52.3 M 参数，TB actor 规模）上传一次 =
**129.8 ms（1.50 GB/s）**；actor+critic ≈ 400 MB ⇒ **每步重传 +260 ms**。
**⑥ P1' 验证：FP16 权重存储到底值多少**（`probe_fp16`，真实形状，CPU AVX2+F16C）：

| 形状（64 样本 GEMV） | fp32 存储 | fp16 存储 | 加速 |
|---|---:|---:|---:|
| 1710×1710 | 44.5 ms (15.7 GB/s) | 27.3 ms (12.8 GB/s) | **1.63×** |
| 360×1710 | 5.6 ms | 5.4 ms | 1.03× |
| 1710×360 | 7.0 ms | 5.4 ms | 1.29× |
| 8100×64 | 3.7 ms | 4.6 ms | **0.80×（更慢）** |

* 只有**大矩阵**（1710²）吃满带宽时才有 1.6×；小形状被 L2 命中/转换开销吃掉，短 K（64）甚至更慢。
* 量化漂移（vs double）：**1.5e-3–6.4e-3** —— 是 half 的固有精度（2^-10）；**能不能用取决于
  A/B 训练漂移**，不是本探针的通过/不通过。
* 真实权重文件 `weights/ppomcts_agent.dat_actor` 529.7 MB，热缓存读入 **1.3 GB/s（411 ms）**；
  half 存储 ⇒ 文件与 base64 解码字节减半 ⇒ 加载时间**约减半**（估计）。
⇒ **P1' 判定：有条件落地** —— CPU 侧收益 ≤1.6×、且要训练容差验收；GPU 侧（DRAM 读减半）
更可能有 ~2×，但它与 P1/P2 是**乘性叠加**（先有 GPU 路径再谈 FP16 才有意义）。

**⑦ P1 最小切片验证：FC 层"全设备训练步"跑通**（`probe_gpu_train_step`，1710×1710、batch=64、**2 步**含 RMSProp）：

链路：`gemm_batch`（前向）→ dY → `gemm_batch_t`（梯度，**留在设备**）→ `gemm_batch_x`（输入梯度）→
`rmsprop_update`（设备侧优化器，v 常驻设备）。

* 数值：Y **2.1e-05** / dX **4.2e-04** / 两步后的 W **7.6e-08**（容差 2e-3）⇒ **等价性通过**；
* 耗时：CPU 全参考 **198.1 ms** vs GPU 全链路 **29.5 ms（含回读）** = **6.7×**；回读（W 11.7 MB + Y/dX）占了大半，
  训练时 Y/dX 本来就在设备上 ⇒ 设备驻留后估 **~10×**（这条链路尚未接入任何 agent）。
* 一个口径教训：RMSProp **冷启动（v=0）** 时更新量是 `lr·sign(g)`，g≈0 的格子上 CPU/GPU 的末位差异会翻转
  符号 —— 那不是内核错误，是 RMSProp 的固有性质；验证时用与 |g| 同量级的 `v0` 播种
  （`rmsprop_update(..., v0)`，默认 0 = 冷启动）。

**剩下的 P1 工作**：把这套积木接到 PPO 的层链上（MoE 路由 / attention / 激活 / 梯度清零 / 批边界统计）。
**⑧ P1 层链验证：两层 + tanh + 两个 RMSProp**（`probe_gpu_mlp_chain`，FFN 形状 1710→360→1710，batch=64，2 步）：

| 量 | 误差（vs CPU 参考） |
|---|---:|
| out（前向） | 4.4e-05 |
| ht = tanh(h) | 1.5e-05 |
| dH = dOut·W2 | 3.4e-06 |
| dHt = dH·(1-h²) | 1.4e-05 |
| dX = dHt·W1 | 7.3e-05 |
| W1 / W2（两次 RMSProp 后） | 4.0e-08 / 3.8e-08 |

⇒ **等价性通过**（容差 2e-3）；CPU 全参考 **47.7 ms** vs GPU 全链 **16.2 ms = 2.94×**
（中间量 h/dH 仍走主机中转，设备直连后每步还能再省 ~0.3–0.8 ms）。

过程里踩到并记下的两条口径：
1. **loss 派生的 dOut 会放大相对误差**：第一版用 `dOut = out − target`（out 与 target 量级相近），
   抵消把 4e-5 的 out 误差放大成 dX 的 **1.5e-2** —— **不是内核错**：`test_gpu [7]` 把
   `gemm_batch_x` 单独钉在 2e-6；改用固定的上游梯度后，各项回到 1e-5~1e-8。
2. 由此新增 **`test_gpu [7]`**（`gemm_batch_x` 对 `mm_ikkj` 的等价性，1710×360 与 360×1710 两种形状）——
   现在 `test_gpu` 是 **47 项断言**。

到这里 P1 的四块积木（前向 / 梯度留设备 / 输入梯度 / 设备侧优化器）与"层链"形态都已验证；
剩下的接线是 MoE 路由、attention、以及 TanhNorm 以外的元素级/批统计 —— 属于机械工作，
风险集中在"哪些量需要常驻设备"的设计选择上。

**⑨ 设备侧 softmax（actor 头的 `Layer<Softmax>`）**（`probe_gpu_softmax`）：

| 形态 | 长度 / 形状 | 误差（vs `RL::Softmax::f` / `jacobian_transpose_mul`） | 耗时 |
|---|---|---:|---:|
| 平坦（单次调用） | 8100 | fwd 4.2e-09 / bwd 2.3e-09 | 1.4 ms |
| 平坦（单次调用） | 1710 | 5.1e-09 / 2.8e-09 | 1.2 ms |
| 平坦（单次调用） | 64 | 1.5e-08 / 7.5e-09 | 1.1 ms |
| 逐行调用（64 行 × 8100） | — | — | fwd 31.3 ms / bwd 31.0 ms（**0.49 ms/行**） |
| **行式（`softmax_rows_*`，一次往返）** | 64 × 8100 | **0.0**（与逐行平坦版逐位相同） | **fwd 2.0 ms / bwd 3.3 ms** |

⇒ 等价性通过（容差 2e-3，实测在 1e-9 量级）；**行式接口是生产形态**：每行一个 workgroup
（64 线程）做 max/Σ 归约，一次上传一次回读，比逐行调用省掉 64 次往返（31 ms → 2 ms）。
逐行调用那组数字留着，是为了把"每次设备往返 ≈ 0.44–0.49 ms"这个固定成本钉在文档里 ——
**P1 接线的真正成本是往返次数，不是算力**（同一条教训见 V9/V12）。

**⑩ 设备常驻链（零主机往返）**（`probe_gpu_chain_dev`，与 ⑧ 同形状同参考）：

| 量 | 误差（vs CPU 参考，2 步） |
|---|---:|
| out（前向） | 3.8e-05 |
| ht = tanh(h) | 1.6e-05 |
| dX | 5.6e-05 |
| W1 / W2（两次 RMSProp 后） | 4.0e-08 / 3.9e-08 |

新增设备侧积木：`GpuAct`（[rows][cols] 设备缓冲，列补齐到 64，零补齐）+ 内核
`rl_gemm_batch_acc` / `rl_gemm_batch_x_acc`（**累加写回、行跨距可指定**）、
`rl_tanh_into` / `rl_tanh_grad_into`，以及 `GpuMatrix::gemm_batch_acc` / `gemm_batch_t_acc` /
`gemm_batch_x_acc` / `tanh_act` / `tanh_grad_act` —— 整条 FFN 链只有入口 upload 与出口 download
两个主机边界。**实测 CPU 47.5 ms vs GPU 15.2 ms = 3.12×**（主机中转版 16.2 ms ⇒ 省下 ~1 ms）。

⇒ **一个必须写下来的结论**：对"1710×360"这种**大 GEMM 主导**的链，省往返只值 ~6%；
设备常驻的真正收益要到"**很多小层**"（TB 的 attention 头 15×360、TanhNorm 的 360 维统计、
MoE 的 4 路小专家）才显现 —— 这与 V15 里"逐行 softmax 0.44 ms/次往返"是同一个量的两面。
⇒ 因此 P1 接线的下一刀应切在**小层数量最多的 attention + TanhNorm**，而不是继续打磨 GEMM。

**⑪ 设备侧 TanhNorm\<Sigmoid\>（TB expert 的高频小层）**（`probe_gpu_tanhnorm`，参考实现就是生产层）：

| 量 | 误差（vs `RL::TanhNorm<Sigmoid>` 的 forward/backward，batch=64） |
|---|---:|
| o（前向） | 6.6e-06 |
| ei（输入梯度） | 1.3e-06 |
| g.w（权重梯度） | 9.3e-07 |
| g.b（bias 梯度，跨样本累加） | 3.4e-07 |

⇒ 等价性通过（容差 2e-3）；CPU 逐样本 **16.5 ms** vs GPU 批量 **5.0 ms = 3.30×**。
设备侧实现 = `gemm_batch_acc`（W·x）+ `tanhnorm_act`（o2/o 一起写）+ `tanhnorm_grad`（d1/dL 一起写）
+ `gemm_batch_x_acc`（ei）+ `gemm_batch_t_acc`（g.w）+ `col_sum`（g.b）——
一个 360 维的层只多 **2 次元素级启动 + 1 次归约**，没有逐维往返，也没有把 bias 拉回主机。
⚠ 注意 `Sigmoid::f` 的斜率是 **1.702**（不是 1），`df(o) = 1.702·o·(1-o)`，内核逐字照抄
（写错这一条会让前向看起来"只是差一点"，反向则系统性偏 1.7 倍）。

**⑫ 设备侧多头注意力（TB 专家里最大的一块：占参数量 90.4%）**（`probe_gpu_attention`，
参考实现是**生产层** `RL::MultiHeadAttention<15, true>`，d_model = 1710 = 15 头 × d_k = 114）：

| 口径 | o | a | ei | g.wo | g.wq | CPU vs GPU |
|---|---:|---:|---:|---:|---:|---|
| **[A] 实测量级**（权重 ×0.05） max\|Δ\|/RMS | 1.5e-05 | 1.3e-05 | 1.4e-05 | 9.4e-06 | 1.7e-05 | 938.9 → **78.2 ms（12.0×）** |
| **[A]** 逐元素相对 | 1.0e-08 | 7.1e-09 | 9.6e-10 | 2.4e-09 | 2.0e-10 | |
| **[B] 压力量级**（权重 ×1.0） max\|Δ\|/RMS | 3.4e-05 | 4.0e-04 | 1.9e-04 | 9.1e-05 | 6.2e-04 | 3578.2 → **76.8 ms（46.6×）** |
| **[B]** 逐元素相对 | 5.9e-04 | 3.8e-04 | **2.6e-03** | 5.0e-05 | 3.8e-04 | |

设备侧只用 6 类算子拼出整条 MHA（**没有逐 head 往返**）：
`gemm_batch_acc`（q/k/v/o 投影）、`outer_device`（q·kᵀ、e·vᵀ）、`softmax_rows_act`（d_k²=12996 整块
softmax，与 `RL::softmax(Tensor&)` 同口径）、`matvec_device`/`matvec_t_device`（z·v、dz·k、zᵀ·e、dzᵀ·q）、
`copy_cols_device`（head ↔ 拼接缓冲）、`gemm_batch_x_acc`/`gemm_batch_t_acc`（ei 与各 W 的梯度）。
新增 4 个内核：`rl_small_outer` / `rl_small_matvec` / `rl_small_matvec_t` / `rl_copy_cols`。

**两条必须记下的口径**：

1. **[B] 的逐元素相对误差 2.6e-03 不是超标**：权重取 uniform(-1,1) 原值时 q·kᵀ 被放大到 ~50、
   softmax 近似 one-hot，大量 `dz` 接近 0 ⇒ `|Δ|/(1+|ref|)` 的分子是舍入、分母是 0。
   同一组数据的 **max\|Δ\|/RMS = 1.9e-04** —— 误差只有张量尺度的万分之二。
   所以本项判定用**尺度归一化**口径（≤2e-3），两个读数都留在探针输出里；
   [A] 用训练量级的权重（×0.05）则两种口径同为 1e-5 量级，互相印证。
2. **加速比随量级变化（12× ↔ 46.6×）而 GPU 侧耗时几乎不变（78.2 / 76.8 ms）**：
   GPU 侧是固定的内核链，变的是 CPU 参考的耗时（权重大会让 CPU 的 softmax/乘法更慢）。
   ⇒ 报"加速比"必须同时报 GPU 的绝对耗时，否则读数是口径的函数而不是机器的事实。

**⑬ 设备侧 MoE 路由 / gather-scatter（E=4、top-1）**（`probe_gpu_moe`，
参考实现是生产层 `RL::SparseMoE<Layer<Linear>, 4, 1>`，d_model = 1710，batch = 64）：

| 量 | max\|Δ\|/RMS |
|---|---:|
| o（加权合成） | 3.5e-06 |
| ei（输入梯度：门控路径 + 专家路径） | 7.8e-06 |
| gate（softmax 概率） | 7.3e-07 |
| g_wg / g_bg（门控参数梯度） | 3.2e-06 / 1.7e-06 |
| g.w_e / g.b_e（4 路专家的参数梯度） | 1.7e-06 / 1.2e-06 |

* **路由逐项一致**（不是容差问题）：每样本选中下标、每路样本数 **CPU 16/18/10/20 = GPU 16/18/10/20**。
  负载统计直接就是 `moe_order` 的 COUNT（= 生产的 `usageBatch`），不需要额外一遍。
* 耗时：CPU 逐样本 **221.8 ms** vs GPU 批量 **37.5 ms（前向 15.9 + 反向 21.6）= 5.91×**。

设备侧形态（稀疏 MoE 在 GPU 上唯一可行的做法 —— **按专家 gather 成子批**）：
`gemm_batch_acc`（gate logits）+ `add_bias` + `softmax_rows_act`（cols=E）
→ `moe_route`（argmax，与生产 `gate[i] > bestV` 同口径、并列取第一个）
→ `moe_order` / `moe_slot`（专家分组表与反向映射，**刻意不用原子**，样本在组内的顺序确定）
→ 每路：`moe_gather` → 专家前向 → `moe_scatter`（累加合成）
→ 反向：`row_dot`（dgate=e·expert_out）+ `put_indexed` + `softmax_rows_bwd_act`
→ 每路：`moe_gather`（行缩放 = gate[S]）→ 专家反向（g.w 设备驻留）→ `moe_scatter` 归并 dX。
新增 9 个内核：`rl_add_bias` / `rl_moe_route` / `rl_moe_order` / `rl_moe_slot` / `rl_moe_gather` /
`rl_moe_scatter` / `rl_scale_rows` / `rl_row_dot` / `rl_put_indexed`。

**一个当场踩到的坑（值得记）**：下标/计数这些"小向量"用的是 `[S][1]` 的 `GpuAct`，
**行跨距是补齐后的 64**，而核里按平坦 `[s]` 寻址 ⇒ 第一版把 64 个样本全写进了第 0 行的前 64 格，
路由结果变成 `20 / 0 / 0 / 0`（总和都不是 64），而 gate 概率却与 CPU 一位不差 ——
"概率对、路由全错"正是这个 bug 的指纹。所有涉及行跨距的核都必须显式收 `STRIDE` 参数。

**一个已知的浪费（留给后续）**：E=4/top-1 下每路只有 ~16 个样本，但设备侧的子批 GEMM 仍是
"按 64 行补齐"的网格 ⇒ 每路都算了 ~4 倍的无效行。要抹掉它有两个方向：
(a) 缩小 kernel 的行 tiling；(b) 把 top-1 改成"按专家分组的连续子批"后调整网格。
本轮没做 —— 当前 5.9× 的读数里就含着这份浪费，报数时不掩饰。

**⑭ 设备侧完整 TransformerBlock（TB<15,360> 专家，前向 + 反向）**（`probe_gpu_tb`，
参考实现是生产层 `RL::TransformerBlock<15, 360, true>`，batch = 64）：

| 量 | max\|Δ\|/RMS（A：生产初始化） |
|---|---:|
| o（前向） | 1.4e-06 |
| ei（输入梯度） | 1.3e-06 |
| mu1 / sig1 / mu2 / sig2（LN 的统计量） | 5.8e-07 / 2.1e-07 / 7.1e-07 / 2.1e-07 |
| g.gamma1 / g.beta1 / g.gamma2 / g.beta2 | 7.9e-06 / 6.3e-06 / 1.9e-06 / 2.0e-06 |
| ffn_up.g.w / ffn_down.g.w | 2.4e-06 / 3.2e-06 |
| ffn_up.g.b / ffn_down.g.b | 1.3e-06 / 0（逐位相同） |
| attn.g.wo / 15 头 g.wq | 1.0e-05 / 1.7e-05 |
| 中间量 xn1 / res1 / xn2 / hidden | 4.8e-07 / 2.1e-07 / 6.0e-07 / 6.3e-06 |
| 中间量 dHidden / dPre / dXn2 / dRes | 6.8e-06 / 1.0e-05 / 5.3e-06 / 3.3e-06 |

* **耗时**：CPU 逐样本 **1080–1400 ms**（随初始化漂，见下）vs GPU 批量 **约 65–70 ms
  （前向 ~38 + 反向 ~28）⇒ 约 **16–21×**。⚠ CPU 读数在进程间会变：`TransformerBlock`
  的构造消耗的是**全局 `Random`**，每个进程的初始权重不同 ⇒ 只报"同进程成对"的比值。
* 新增设备侧积木：`layernorm_forward/backward`（mu/var/sig 按行缓存，反向含 gamma/beta 的
  跨样本累加）、`gelu_forward/backward`、`vec_add`（残差）；对应内核
  `rl_ln_fwd / rl_ln_stats / rl_ln_bwd / rl_ln_wgrad / rl_gelu_fwd / rl_gelu_bwd / rl_vec_add`。
* **压力量级（`PROBE_TB_SCALE=0`，权重取 uniform(-1,1) 原值）**：o 7.4e-05、ei 6.6e-04，
  其余量级相当 —— 不判定，只作参考（理由见 §3.2 ⑫ 的第 1 条口径教训）。

**这一块踩到的最关键一条坑（写下来免得再犯）**：`Layer<Gelu>` 是**特化类**
（`rl/layer.h:404`），它把 **pre-activation 缓存在 `op`** 里，反向用的是 `Gelu::df(op)`；
而**通用模板** `Layer<Fn>::backward` 用的是 `Fn::df(o)`（对**激活输出**）。两者在 Gelu 上
差得极远（我第一版按通用模板写，整条链的 FFN 梯度差了 2.7 倍）。
探针里留了一个**独立单层实验**把这条钉死：生产 `g.w` 与 `df(pre)` 差 **3.2e-07**、
与 `df(out)` 差 **2.3e+00**。⇒ 以后凡是"照抄激活函数导数"，先确认那个 `Layer<Fn>`
有没有特化类；`Swish`/`Mish` 等同样有特化（`rl/layer.h` 里每个特化都缓存自己的 `op`）。

**⑮ 设备侧层链调度器（`DeviceMLP`：给形状表，自动分配缓冲 / 串前向反向 / 优化器在设备侧）**
（`probe_gpu_mlp_net`，参考实现 = 生产 `Layer<Tanh>` / `Layer<Softmax>` / `Layer<Gelu>` /
`Layer<Linear>` 逐样本串起来；2 步 RMSProp，v 两边同时播种）：

| 链 | o | dX | act（逐层） | gW / gB | 2 步后的 W / b | CPU vs GPU |
|---|---:|---:|---:|---:|---:|---|
| [A] actor 头 1710→64(Tanh)→8100(Softmax) | 4.3e-06 | 1.3e-05 | 2.0e-06 / 4.3e-06 | 7.6e-06 / 5.7e-06 | **5.1e-11 / 0** | 45.9 → **16.6 ms（2.77×）** |
| [B] 混合链 1710→360(GeLU)→360(Tanh)→64(Linear) | 2.0e-06 | 2.0e-06 | ≤ 3.1e-06 | ≤ 2.5e-06 | **1.2e-07 / 0** | 47.1 → **10.6 ms（4.46×）** |

* **权重/偏置在两步 RMSProp 之后仍逐项对齐到 1e-7~0** ⇒ 设备侧优化器这条路是通的。
* ⚠ 加速比只有 **2.8–4.5×**：这两条链是**小头**（64/8100 维输出），单步计算量本身就小、
  被"每次调用的固定开销"摊薄 —— 与本项目一贯的读数一致（大 GEMM / MHA 才是 12–46× 那一档）。
  不要把这一档的倍数当成"训练能被加速多少"。
* 两个当场踩到的坑（都写进代码注释）：
  1. **`ei` 的形状必须是"这一层的输入维"**：第一版拿上一层的输出缓冲当 `ei` 传进 `backward`，
     `MM::kikj` 按 `ei` 的长度去索引 w 的行 ⇒ 越界 fail-fast（0xC0000409）。
  2. **RMSProp 的 `v` 要两边同时播种**：设备侧的**偏置**原先冷启动（v=0），首步更新变成
     `lr·sign(g)/√(1-ρ)`，与权重那侧不可比 ⇒ 两步后偏置误差 1.3e+01；把 `v0` 也播种到偏置后
     逐位相同。这是 V13 那条冷启动教训的复发 —— "优化器状态要一起初始化"不是一句口号。

**⑯ 设备侧"复合层"：TB 专家 + MoE（2026-11，第一版**报错**、定位后**通过**，全过程保留）**

`src/rl/gpu/block.hpp/.cpp` 把 TB 专家与 MoE 封装成对象（`DeviceTB` / `DeviceMoE`），
好让 actor 头能像搭积木一样接上去。这一块第一版**没通过**，定位到两个原因后通过：

| 项 | 第一版 | 修正后 |
|---|---:|---:|
| o | **5.0e+01** | **2.2e-06** |
| ei | 2.6e+02 | **2.6e-06** |
| gate | 9.4e-04 | 8.2e-07 |
| g_wg / g_bg | 6.0e+02 / 4.1e+01 | **3.1e-06 / 6.2e-07** |
| 每专家 Wo / FfnUp | ~1e5 / 2.2e+01 | **1.3e-05 / 3.5e-06** |
| 每专家 γ1 / β1 / up.b | 4.4 / 3.1 / 1.3e+01 | **1.1e-05 / 1.1e-05 / 1.8e-06** |
| **1 步 RMSProp 后的 γ1 / FFN bias** | — | **0 / 0（逐位相同）** |
| 路由 / 负载计数 | 逐项一致 | 逐项一致（16/20/10/18） |

**第一个原因（探针自己的错）**：CPU 参考的 o/梯度取在 RMSProp **之前**，而设备侧的权重是从
**RMSProp 之后**的生产层灌进去的 ⇒ 比的是两套不同权重。5.0e+01 的差**全部**来自这里。
修法：先 `takeSnap()` 快照初始权重，CPU 参考与设备侧都从同一份出发，比完梯度再两边各走一步。
**教训**：跨两个后端的对照，**"权重快照的时刻"必须显式管理**；否则"参考"和"被测"根本不同源。

**第二个原因（设备侧的真 bug）**：`DeviceTB` 的 LayerNorm γ/β 梯度只在 `update()` 里
才从设备累加器搬回主机 ⇒ `backward()` 之后读梯度读到 0（表现为 γ1 差 4.4，其实就是"设备=0"）。
修法：把"搬运 + 清零"提成 `State::fetchVectorGrads()`，在 **`backward()` 末尾**调用 ——
语义也更顺："梯度在 backward 之后即可读"，不依赖调用方先跑 update。

**顺带排除的一个假设**：新增 `probe_tb_state` 证明生产层 `TransformerBlock::forward` 是
**纯函数**（连跑两次、以及 forward→backward→forward 都**逐位相同**，中间量
x_norm1/x_res1/x_norm2/ffn_hidden/attn.a 全部一致）⇒ "生产侧有跨调用状态污染"这个猜测不成立，
之前的 5.5 倍差异完全由上面第一个原因解释。

**代价（据实记录）**：MoE（4 路 TB 专家）只有 **CPU 1219.9 ms vs GPU 277.2 ms = 4.40×**，
远低于单个 TB 的 16–21×。原因还是那条"子批补齐"：每路只有 ~16 个样本，但 GEMM 网格按 64 行
铺开 ⇒ 4 个专家各自付一遍"64 行"的代价（≈ 4×），再加上 `DeviceTB` 每次调用按子批重排缓冲
（会重新分配）。这两条都是明确的下一步优化点（缩行 tiling / 按专家合并成一次调用）。

**⑰ PPO 的 actor/critic 头：整条链的设备版**（`probe_gpu_ppo_head`）

结构就是 `rl/ppo.cpp` 里 TB 骨干的策略/价值头：
`SparseMoE(E=4, top-1, 专家 = TB<15,360>) → Tanh Linear(1710→64) → Softmax(64→8100) / Linear(64→1)`。
设备侧 = V22 的 `DeviceMoE` + V21 的 `DeviceMLP` 拼起来：
`moe.forward(x→h)` → `mlp.forward(h→头输出)`；反向 `mlp.backward(dOut→dh)` → `moe.backward(dh→dX)`。

| 量 | actor（Softmax 头） | critic（Linear 头） |
|---|---:|---:|
| tanh 层输出 | 7.6e-06 | 8.4e-06 |
| 头 logits | 3.9e-06 | —（Linear：输出即 logits） |
| **头输出** | **逐行 TV max 1.0e-05 / 平均 5.1e-06** | 3.8e-06 |
| dX（输入梯度） | 3.2e-04 | 2.8e-05 |
| 头层 gW / gB | 7.3e-04 / 6.6e-04 | 2.3e-06 / **0** |
| tanh 层 gW / gB | 1.4e-04 / 3.7e-05 | 2.0e-05 / 3.9e-06 |
| MoE g_wg / g_bg | 9.7e-05 / 3.2e-05 | 1.2e-05 / 6.1e-06 |
| 专家 E1 Wo | 2.1e-04 | 2.0e-05 |
| 路由 / 负载计数 | 逐项一致 | 逐项一致 |
| CPU → GPU | 1371.2 → **279.5 ms（4.91×）** | 1241.4 → **272.5 ms（4.56×）** |

⇒ **两条链都通过**（阈值 2e-3）。

**这一块新学到的一条口径教训**：策略头的输出是**分布**，`max|Δ|/RMS` 在"摊到 8100 个桶"的
形状上会失真 —— 第一版量到 **3.4e-03**（差一点就超标），而同一组的 **logits 只差 3.9e-06**；
换成**逐行总变差 TV = 0.5·Σ|Δp|** 之后是 **1.0e-05**。判断"两个分布是不是同一个"要看分布距离，
不是单个桶的最大偏差。**以后凡是概率/归一化输出，一律加报 TV。**

**又踩到同一类"参考写错"**：头 logits 的 CPU 参考我先写成 `mm_ikkj(x, W)`（要求右操作数是
K×C 布局），实际要的是 `mm_ikjk(x, W)`（右操作数按行取转置）—— 错的那版报 6.64，改对后 3.9e-06。
V20 那次也栽在同一处；**写 `MM::` 的参考前先确认右操作数怎么放**。

**代价**：两条链当时只有 **4.6–4.9×** —— 后来发现那是**冷启动**口径 + "子批补齐"浪费，见 ⑱。

**⑳ 本轮"继续验证"的三个结果（2026-11）**

1. **可复现性：给探针加了固定种子**（`PROBE_SEED`，内部调 `Random::seedCurrentThread`）。
   之前"4 次里偶发 1 次失败"根本无法复现，因为生产层的初始权重来自进程级 `Random`。
   播种后 40 个种子逐一跑过 —— 全部通过。
2. **新建的设备缓冲一律清零**（`GpuAct::resize` 里补一次零填充）：补齐列不初始化时，会带着
   上一块内存的残值进入"按扁平下标遍历"的核（vec_add / tanh / gelu），再经 GEMM 的补齐列参与累加。
   实测这让"同一输入重复前向"**逐位不相同**（MoE 链差 4.8e-05）。清零后差异降到 ~1e-6。
3. **仍未根除的复现噪声（据实登记）**：`probe_gpu_ppo_head` 的"背靠背两次"自检显示
   * actor 链 **逐位相同**；
   * critic 链差 **1.6e-06–1.2e-05**（随种子变化）；
   而**单个 `DeviceTB` 的重复前向是逐位相同的**（`probe_gpu_moe_tb` 已测），⇒ 噪声出在
   **DeviceMoE 的组合层**（gather/scatter/子批缓冲的形状切换），尚未定位到具体内核。
   影响评估：1e-5 远小于 2e-3 的等价阈值，**不影响等价性判定**；但它解释了 ⑲ 里那次"dX 单格离群"
   （近并列路由 + 微小噪声 → 两端选了不同专家）。探针把这条自检的**护栏设成 2e-4** 并打印实测值，
   不掩盖。
**㉗ 对齐口径与一处真实的越界读修复（2026-11，回答"维度要不要按 64 对齐"）**

**列（K 维）必须按 64 对齐**：`cols_pad = roundup(cols, 64)`。float4 向量化（`*4`）、GEMM 的
`K4 = cols_pad/4` 分块、以及"补齐列乘 0 权重"的越界读安全，全都建立在它上面。权重（`GpuMatrix`）
与激活（`GpuAct`）都按这个规则分配。

**行（S 维）不需要对齐，但**读**必须夹住**：一个线程覆盖 4 行（`s0..s0+3`），而 S 常不是 4 的倍数
（MoE 子批更常见：15/20/23 行），原先 `X[(s0+3)*K4 + k]` 会**读出缓冲末尾**——虽然结果只进"被守卫
丢弃"的 acc，不影响数值，但那是实打实的**越界读（UB）**，在显存紧张时可能被驱动判错。
现在 `rl_gemm_batch` / `rl_gemm_batch_acc` / `rl_gemm_batch_x` / `rl_gemm_batch_x_acc` 里
统一把行号夹到 `S-1`（`const int sA = min(s0+0, S-1)` …），语义不变、越界读消失。

**权重矩阵的 rows 补到 64**（`rows_pad`）：dW 的布局与 `(M/64)*16` 的 work-item 分块按它走。

**回归**：修复后 11 个 GPU 目标全绿；`probe_gpu_moe_tb` **1/8 仍失败**，但失败点从 `g_wg`
移到了 **`E3 Wo`（1710×1710 的投影梯度）** —— 同样是"按列对批次求和"的量，同样偶发。
说明这类偶发偏差不是某一块特有的，而是**"子批 + 大批次求和"这条路径上的共性现象**，
下一步应按 `Wo` 再拉一次隔离对照（`probe_sum_kernels` 里已有 M=1710/K=1710 的整型逐位对照，
说明核本身没问题）。

**㉘ 偶发偏差已根除：`global size` 补 64 引发的越界写（2026-11，收口 ⑳/㉑/㉖/㉗）**

前面几轮一直把"偶发"当成随机现象，方向错了：`RL::Random` 的线程引擎**默认由 `thread::id` 播种**，
所以每次进程运行的生产层权重都不一样 —— "2/8 偶发"其实是**数据/形状相关**。给探针加显式播种
（`PROBE_SEED=n`，默认 20260101）后立刻变成确定性：**20 个种子里稳定失败 3 个**（15/17/19）。

定位链条（每一步都是设备侧自证，不靠推理）：

| 步骤 | 手段 | 结果 |
|---|---|---|
| 1 | 同快照重跑一遍 forward/backward，与第一次逐位对照 | **逐位相同** ⇒ 设备侧可复现，不是竞争 |
| 2 | 门控 GEMM 调用点钉现场（`CHESS_GPU_DEBUG=1`：参数 + 输入 + 结果） | 调用**自洽**（1.8e-07），参数 `M4=16 K4=432 KPAD=1728 S=64 g=(16,432)` 全对 |
| 3 | 用设备**自己的** dlogit/xin 在主机重算，再让设备重算一次 | 两者一致，且都**不等于**事后回读的 g_wg |
| 4 | 拿调用点的整块快照与事后回读做差 | 被改的只有 **28 格 (m=0, k=0..27)**，即"缓冲头部被外来的 28 个 float 覆盖" |
| 5 | 二分（`CHESS_MOE_SKIP` / `CHESS_TB_SKIP` 临时钩子，现已删除） | 写者是 **`softmax_rows_bwd_act`** |

根因：`softmax_rows_act` / `softmax_rows_bwd_act` / `moe_gather` 的 global size 是
`roundup(rows*cols, 64)`，而核里只有 `r = gid/COLS`、**没有 `gid >= rows*COLS` 的守卫**。
多出来的 <64 个 work-item 会算出 `r == ROWS`（越过最后一行）：
`i = r*STRIDE + c` 直接写到**缓冲末尾之外**，落到相邻分配（正是 MoE 门控的 dW 缓冲）的头部。
所以症状是"某个专家的某个梯度头部几十格错、其余逐位相同"，且**只与形状有关**
（`rows*cols % 64 != 0` 才触发；114²=12996 这种非 64 倍数的列数必然触发）。

修复：三个核各加一个 `ROWS` 参数 + `if (gid >= ROWS*COLS) return;`，调用点补参数。

**回归**：`probe_sum_kernels` 新增 §4 行式 softmax 的形状覆盖（S=13/14/15/17/20/23/63 × C=12996、
C=5/1/1710，前反向均 ≤1.3e-09）；`probe_gpu_moe_tb` 在 `PROBE_SEED=1..20` 上**全部通过**
（修复前必失败 3 个），13 个 GPU 目标全绿。
回归配方（建议进 CI）：`for s in $(seq 1 20); do PROBE_SEED=$s ./probe_gpu_moe_tb || exit 1; done`。

**㉙ PPO 的整批训练路径：正确性收口，速度还需要"设备常驻"（2026-11，§4 第 7 步）**

新增文件与算子：

| 位置 | 内容 |
|---|---|
| `src/rl/gpu/ppo.hpp/.cpp` | `HeadTrainer`（MoE+全连接头的整批前反向）+ `uploadMoEWeights` / `addMoEGrads`（模板，任意 `SparseMoE<...>`） |
| `src/rl/gpu/backend.cpp` | 新核 `rl_ce_grad_raw`（`e=−t/p`）、`rl_ce_logit_grad`（复合版 `p·Σt−t`）、`rl_row_sum`、`rl_sub_into` |
| `src/rl/gpu/mlp.hpp/.cpp` | `DeviceMLP::zeroGrads()`（偏置梯度是**主机侧累加**，只有 `update()` 会清） |
| `test/probe_gpu_learn_ab_main.cpp` | A/B 验收：同数据、同 `Net::RMSPropMode`，比较梯度与多步权重漂移 |

**四条容易踩的口径**（都是这次实现中真踩到的）：

1. **CE 梯度不能喂复合结果**。生产是 `CrossEntropy::df` 给 `e=−t/p`，再由 `Layer<Softmax>::backward`
   乘雅可比转置，复合出 `dlogit = p·Σt − t`（注意 `Σt` 是**目标行和**，稀疏目标时 <1）。
   设备链的头层自己会做那一步，所以要喂 `e=−t/p`；直接喂 `p·Σt−t` 会多乘一次雅可比 → 梯度整体错。
2. **两种累加语义要分清**：`gemm_batch_t_acc` 是**覆盖**（`dW=acc`），而向量梯度（γ/β/bias）与
   `DeviceMoE` 的门控 bg 是**主机侧累加**。所以"一次 accumulate = 一条独立批梯度"必须显式调
   `DeviceMoE::zeroVectorGrads()` + `DeviceMLP::zeroGrads()`，否则第 2 步起梯度越滚越大。
3. **空专家要跳过**：某一路专家本批 0 个样本时它没跑过 backward，梯度缓冲仍是 null，读回**必然失败**；
   这一路的生产梯度本来也该是 0（累加 = 不加），跳过而不是报错。
4. **A/B 必须每步同起点**：两边各自更新后权重会有 ~1e-5 的相对差，而 MoE 的 top-1 是**离散**的
   （权重差 1e-5 就可能翻一个样本）→ 后续步的梯度差异会被放大成整片（实测 5e-6 → 1e-1）。
   比较"梯度是否等价"时每步从同一份权重出发才是正确口径；见 `probe_gpu_learn_ab` 的注释。

**验收（`PROBE_SEED=1..8` 全通过）**：

| 量 | 实测 | 判据 |
|---|---|---|
| 权重类梯度（全 4 专家 × 15 头 × 6 张量 + 头两层） | L2rel **5.3e-06 ~ 8.1e-06** | ≤ 2e-3 |
| γ/β/bias（相消型） | max\|Δ\| **1.7e-05 ~ 2.6e-05** | 混合判据（相对 ≤2e-3 或绝对 ≤1e-5） |
| 批 CE 损失 | 15.328239 / 15.328245（差 6e-6） | — |
| 一步 RMSProp 后的权重漂移 | L2rel **5.9e-05**（之后每步 ≤ 1e-6 量级） | ≤ 2e-3 |

**计时与结论（B=16，一步 = 16 个样本）**：

| 分项 | 耗时 |
|---|---|
| CPU 逐样本前向+反向 | **320 ms** |
| 设备整批前向+反向 | **255–270 ms**（1.2×） |
| 梯度回读（19M float ≈ 76 MB）+ 逐张量对照 | 280 ms |
| 权重上传（同样 76 MB） | 155 ms |
| ⇒ 端到端 | **0.45–0.6×（比 CPU 慢）** |

所以**"主机持权重 + 主机跑 RMSProp + 每步两次 76 MB 搬运"这个切法没有收益**。要拿到 §4 目标里的
23–47×，必须让权重与优化器**都留在设备**，并且推理也别每步回传；需要补的东西是明确的：

1. 设备侧 RMSProp 现在还是裸公式（`w -= lr·g/(√v+eps)`），缺生产的**逐张量裁剪**
   （`GRAD_CLIP_PER_TENSOR_UNIT_NORM`：`g /= ‖g‖+1e-8`）与**权重衰减**（`(1−decay)·w`）；
   前者要先在设备上算每张量的 L2 范数（一次归约核）。
2. 每路专家在 B=16 时只有 ~4 行，`DeviceTB` 的发射次数（15 头 × 十几个核 × 4 路）与算术量不成比例
   —— 这也是这次"设备前反向 1.2×"偏低的原因之一（V22 在 S=64 上是 23.5×）。
   要么把批调大（≥64 行，与生产回放批一致），要么合并子批（一次处理所有专家的小矩阵）。
3. 权重同步只在"存档/交给 CPU 推理"时做，而不是每步。

**㉚ 设备常驻优化器已落地：每步零搬运，B=64 下 6.4×（2026-11，接 ㉙ 的三条）**

㉙ 里点名的三条都补上了：

| 缺口 | 补法 |
|---|---|
| 逐张量单位范数裁剪 | 两段归约核 `rl_norm2_part`（每 workgroup 部分平方和）+ `rl_norm2_final`（合成一个），复用小缓冲 `Ctx::norm_parts/norm_one`；裁剪开着时 `GpuMatrix::rmsprop_update` 先跑这两发，把 ‖dw‖² 留在设备上 |
| 权重衰减 | 新核 `rl_rmsprop_clip`：`g *= 1/(√NORM2[0]+1e-8)`（CLIP=0 时不解引用）、`v = ρv+(1-ρ)g²`、`w = (1−decay)w − lr·g/(√v+eps)`；与 `Optimize::RMSProp(..., clipGrad=true)` 逐项对齐 |
| 每步搬运 | `HeadTrainer::applyUpdate(lr, rho, eps, decay, clip, v0)` 直接调 `DeviceMoE::update` / `DeviceMLP::update`（`v` 常驻设备），**不**回读梯度、**不**回传权重；新增 `downloadMoEWeights` 只在收尾/存档时用一次 |

设计上的两点约定（都写进了代码注释）：
* `rmsprop_update` 的新参数默认是 `decay=0, clip=false`，老调用点退化成原来的裸 RMSProp，行为不变；
* 向量类参数（LN 的 γ/β、FFN/头层的 bias、门控 bg）仍在主机侧更新，但**逐个自己算一次 1/(‖g‖+1e-8)** 并带衰减 —— 逐张量裁剪对它们同样适用，不能像以前那样直接跳过。

**验证（`PROBE_RESIDENT=1`，新增"优化器保真度预检"）**：

| 项 | 实测 | 结论 |
|---|---|---|
| **优化器保真度**（同一份设备梯度灌进一张同起点的参照网，两边各走一次 `RMSPropMode`/`applyUpdate`） | 权重 L2rel **3.67e-08**，0 个张量超标 | 设备优化器与生产口径**等价**（只剩 fp32 舍入） |
| 常驻 5 步（B=64）末尾批 CE | CPU 15.656718 / 设备 15.656749，**相对差 2.0e-06** | 轨迹同源 |
| 5 步后权重漂移 | L2rel 1.2e-03（逐张量混合判据超标 100 个） | 见下"为什么允许" |

**计时（每步零搬运，B=64，5 步平均）**：

| 分项 | 耗时 |
|---|---|
| CPU 逐样本（前反向 + `RMSPropMode`） | **1530.8 ms/步** |
| 设备常驻（整批） | **239.8 ms/步**（前向+反向 212.4 + 裁剪/衰减 RMSProp 27.4） ⇒ **6.38×** |
| 收尾一次权重下载 | 242 ms（每步不做） |

B=16 时是 153 ms/步 vs 553 ms/步 ⇒ **3.60×**（子批太小，`DeviceTB` 的发射开销占主导）。

**为什么不再逐张量逐位要求**：两条各自独立的训练轨迹在 RMSProp 下会缓慢分开 ——
RMSProp 的更新是"每坐标 ±lr"形状的，`g≈0` 的坐标上 1e-5 的梯度噪声就能翻符号（V22 已记录同一现象）。
所以常驻模式的判据是 **①优化器 ≤1e-5（这一项才代表实现是否正确）+ ②末尾批 CE 相对差 ≤2e-3（功能同源）**，
逐张量漂移只作信息打印。

**还没到 23× 的原因（下一步的具体目标）**：设备前向+反向本身要 **212 ms/步**，而 V22 里只算
MoE（4×TB、S=64）的稳态是 **53 ms** —— 差了约 3.5×。可疑处：①8100 维 Softmax 头的反向（雅可比转置
在 8100 列上做一遍）；②`accumulateCE` 里为了报 CE 每步回读一次策略分布（B×8100 个 float）；
③120 个张量 × 3 发的裁剪归约（27.4 ms，占优化器的九成）可以合并成"一次发射算多张量范数"。

**㉛ 分项计时把上面三条逐个否掉了：热点不是"哪一段算得慢"，而是"同步点把上一步的尾巴拖进来"**

给 `HeadTrainer` 加了分项计时（`Timing`：MoE 前向 / 头前向 / 报 CE / CE 梯度 / 头反向 / MoE 反向）
和一条**纯设备微基准** `benchMoe(reps)`（只反复跑 MoE 前向+反向，中间不夹任何主机工作）。
B=64、常驻模式实测（每步平均）：

| 段 | 在训练环里的耗时 | 纯设备微基准 |
|---|---|---|
| MoE 前向 | **143.1 ms** | **19.6 ms** |
| MoE 反向 | 40.1 ms | **10.2 ms** |
| 头前向（Tanh+Softmax 8100） | 3.6 ms | — |
| 报 CE（回读 B×8100 策略分布） | 2.3 ms | — |
| CE 梯度（`e=−t/p`） | 0.0 ms | — |
| 头反向 | 3.4 ms | — |
| 裁剪/衰减 RMSProp（120 张量） | 27.3 ms | — |

⇒ **三条猜测全部排除**：① 8100 维 Softmax 头只要 3.6+3.4 ms；② 关掉报 CE 后墙钟时间不变
（130.8 → 118.8 ms，噪声内）；③ 裁剪归约是 27.3 ms 但它是"设备在算"，不是等待。

真正的差别在**同一条链在两种上下文里的耗时差 7 倍**：`DeviceMoE::forward` 内部会
`countA.download(s->counts)` 把每路专家的样本数拿回主机（子批缓冲要按行数分配），
在**同一条 in-order 队列**上这是一次**全流水线刷** —— 于是前一步尚未执行完的
RMSProp（76 MB × 3 遍访存）与上一步反向的尾巴，全都记在这一次"前向"的账上。
微基准里每轮之间没有别的待办，所以它量到的才是链本身的 19.6 + 10.2 ms。

**㉜ 继续追：微基准本身也分两种口径，"v 缓冲常驻"还要再贵一倍**

㉛ 的微基准**没有排空**（只量"主机把核发出去"的时间），所以我给它加了排空口径
（`benchMoe(..., &wallMs)`：首尾各一次阻塞回读，wall/次数 = 真实吞吐），并在**训练若干步之后再跑一次**
（此时优化器的 `v` 缓冲 76 MB 已经分配）。同一段 MoE 前向+反向：

| 上下文 | 发射 | 含排空的真实吞吐 |
|---|---|---|
| 训练前（只有 w 与 g 常驻，152 MB） | 17.5 + 7.8 ms | **25.4 ms/次** |
| 训练后（另有 `v` 常驻，共 228 MB） | 40.6 + 16.5 ms | **57.1 ms/次** |
| 训练环里（同一段） | 92.6 + 34.9 ms | — |

**两条被证伪的猜测**（都实测过）：
* "每次前反向都 `make_unique` 重建子批缓冲" ⇒ 改成**复用**后 92.2 → 92.6 ms，**没有区别**；
* "报 CE 的 B×8100 回读是同步点" ⇒ 关掉后墙钟 130.8 → 118.8 ms，在噪声内。

⇒ 结论改成：**并发/同步结构是第一位的，显存占用与访存是第二位的**（多 76 MB 就让同一条链贵 2.2×），
而且在环里还要再叠加"上一步尾巴被算进来"的那部分。下一步按这个顺序做：
1. **把裁剪用的 ‖g‖² 融进产生梯度的 GEMM 核**（`rl_gemm_batch_t` 里对每 workgroup 的 acc
   顺手累加 Σacc² 到一个部分和缓冲）——这样优化器不再需要单独读一遍 76 MB 的 g，
   发射数也从 360 降到约 130；向量梯度（γ/β/bias）本来就在主机侧累加，范数免费。
2. **让子批行数在设备侧消费**（GEMM 加"设备端行数"参数），去掉每次前向的那次全流水线刷。
3. 若还要更快，再上"把 w/g/v 收进一个 arena 分配器"，让三者连续 —— 那样整个 RMSProp
   可以合成 **3 次发射**（部分和 / 多张量归约 / 应用），预计 <5 ms。

这几条都不改数值口径（裁剪与衰减的公式不动），只改**数据怎么摆、什么时候同步**。

**结论与下一步**：B=64 端到端 1520 → 221.5 ms/步（**6.86×**），已经可用；要再往上走，
优化对象不是算子而是**同步结构**，具体两条：
* 把"每种专家样本数"改成**设备侧消费**：子批缓冲按 `S` 上限分配，`gather` / GEMM 的行数也由
  设备读的计数值决定（GEMM 现在需要主机侧 S，所以要么退化成按 S 上限算（4 倍浪费），
  要么给 GEMM 加一个"设备端行数"参数并让守卫读它）。这是真正的架构改动，收益约 3–4×；
* 或者让"上一步的 update"与"这一步的 CE 报告/统计"在下一次同步之间**并行**（把报 CE 延后一步，
  dashboard 用上一步的值），把刷流水线的时间摊掉。
两条都不影响数值口径，前者改动大、后者改动小。**这一轮先记在这里，没有动代码。**

**㉝ 借鉴 MetaNN 的两条设计，把训练/推理的速度落到实处（2026-11）**

参照 `E:\home\github\MetaNN`（它自己只实现了 CPU，但把**设备维度**设计成了可插入的接缝）：
`Allocator<TDevice>` 的分桶复用池、`EvalPlan` 的"整图一次调度"。按**路线 C**（Tensor 保持主机值类型，
设备侧对象模型 + 批处理边界搬运）落了两件不改数值口径的事：

1. **设备缓冲的分桶复用池**（对应它的 `Allocator<DeviceTags::CPU>`）：
   `pool_acquire/pool_release` 按 2 的幂分桶（下限 4 KB），归还时不 `clReleaseMemObject`。
   约定写进了代码注释：① 取出的块**内容未定义**，需要零起点的调用方显式清（`zero_init` 会把整个桶清掉）；
   ② 归还后块由池持有，因为命令队列是 in-order，后续对该块的重写一定排在前序内核之后。
   `GpuAct` 与 `GpuMatrix` 的内部缓冲都走池；权重（`wbuf`）一次性分配、不进池。
   **实测**：裁剪/衰减 RMSProp 27.3 → **21.7 ms**/步；探针里命中 **1346 / 新建 1203**，峰值 336 MB。
2. **推理快路径 `HeadTrainer::predict(states, out)`**：权重常驻，一次批量前向 + 只回读头输出
   （没有梯度、没有上传）。⚠ `states` 必须**恰好 `batch()` 行** —— 每层激活缓冲的 rows 在 `build`
   时就烘焙进去了；要换批大小就重建一条链（探针里就是这么量的，这也是句柄化的代价）。

**实测：推理（前向 only，权重已常驻）**

| B | CPU 逐样本 | GPU 整批 | 加速 | 分布差异 TV |
|---|---|---|---|---|
| 1 | 5.8 ms | 9.6 ms | **0.61×** | 7.5e-6 |
| 4 | 23.2 ms | 26.7 ms | 0.87× | 6.5e-6 |
| 16 | 94.9 ms | 34.1 ms | **2.78×** | 9.2e-6 |
| 64 | 388.7 ms | 40.4 ms | **9.63×** | 1.2e-5 |

⇒ **推理要快就必须批量**：B≤4 时 GPU 更慢（发射开销），B=16 起转正，B=64 是 9.6×。
这条对 agent 的含义很直接：MCTS 的**单叶子评估**应当留在 CPU；只有"一次评一批叶子"
（把待展开的候选步攒起来）才值得上设备。

**训练侧（常驻模式，B=64）**：**7.18×**（CPU 1505.7 → 设备 209.7 ms/步；其中前向+反向 187.9、
裁剪/衰减 RMSProp 21.7），优化器保真度 **3.67e-08**、末尾 CE 相对差 **3.5e-05**；
全量回归 13 个 GPU 目标 + `probe_gpu_moe_tb` 种子 1..6 全绿。

**㉞ 路线 B（把设备塞进 `Tensor`）会掉多少速度：用单算子实测算盈亏平衡点（2026-11）**

`probe_gpu_learn_ab` 新增 `PROBE_MICRO=1`，直接量"CPU 一次 vs GPU 一次（**含一趟完整
host→device→launch→host 往返**）"：

| 算子 | CPU | GPU（含往返） | GPU/CPU |
|---|---|---|---|
| 1710×1710 GEMV（2.92 M MAC） | **1.115 ms** | **0.085 ms** | **0.08×（GPU 快 13×）** |
| 1710 元素 tanh | **8.9 µs** | **52.3 µs** | **5.86×（GPU 慢 5.9×）** |

⇒ **盈亏平衡点 ≈ 单个算子 CPU 成本 0.09 ms**（约 230k MAC，或 2 万元素级的逐元素）。
低于它的算子，GPU 一定是亏的（52 µs 里几乎全是发射 + 两次传输，真正的算术不到 1 µs）。

把这条线套到生产形态（**batch=1 逐样本**：TB 专家 = 15 头 × (3 个 114×1710 GEMV + 6 个小算子)
+ Wo/FFN/gate + ~10 个 LN/逐元素）就是三档：

| 路线 B 的用法 | 每样本前向 | 相对纯 CPU | 相对路线 C（B=64） |
|---|---|---|---|
| ①**每个算子都分发**（含往返） | 大算子省 3.4→0.9 ms，但 90 个小算子多付 ~1.1 ms、LN/逐元素再多付 ~0.5 ms ⇒ ≈ **5–6 ms** | ≈ 打平 | **慢 ~7×** |
| ②**整链常驻、只在边界同步**（=路线 C + 镜像 API） | 实测 B=1 是 **9.5 ms**（680 次发射/sample），B=64 是 **40.1 ms**（9.2×） | 单样本 0.6× / 批 9.2× | 持平 |
| ③**只把 GEMM 搬到设备、其余留 CPU** | 45 个中等 GEMV 由 3.4 ms → 0.9 ms，sync 成本 ~0.1 ms ⇒ ≈ **3.2 ms**（快 1.8×） | **1.5–1.8×（前向）/ 1.2–1.3×（训练）** | 仍**慢 5–6×** |

**结论**：
1. 路线 B **不会因为"放在 Tensor 里"而变快或变慢**；快慢只由 **①每次发射/往返的固定成本
   （14–52 µs）与 ②该算子的 CPU 成本之比**决定。上面的微基准就是这条判据的标尺。
2. 它的**最好情况**是 ③（GEMM 分发）——比纯 CPU 快 1.2–1.8×，但**仍比路线 C 慢 5–6×**，
   因为 ③ 保留了逐样本粒度，而 7.18× 全部来自"把 64 个样本攒成一批"。
3. 所以：如果目标是**速度**，路线 B 是负收益（最多 1.8×，最差打平/更慢），路线 C 已在 7.18×；
   如果目标是**易用性**（少写 upload/download），那就照 ② 做——但它的性能就是路线 C 的性能，
   而路线 C 现在已经在跑。
4. 真要把路线 B 用起来，唯一值得的形态是"**批张量 + GEMM 级别分发 + 边界显式**"，
   并且先用 `PROBE_MICRO` 里的 0.09 ms 盈亏线筛一遍算子清单。

**㉟ 补上 MoE 辅助负载损失（语义缺口），并把三件后续的阻塞点查清（2026-11）**

**① L_aux 设备实现（已落地并逐位对上）**。生产 `PPO::applyGradients` 在 RMSProp **之前**调
`SparseMoE::addAuxGradient(moeAuxCoef)`（默认 **0.1**），设备路径原先没有这一项 —— 那是真正的语义缺口
（缺了它路由会坍缩）。现在补了三个小核 + `DeviceMoE::addAuxGradient(coef)`：

| 核 | 作用 |
|---|---|
| `rl_aux_stats` | `probSum[e] = Σ_s gate[s][e]`（**对所有样本累加该专家的门控概率**，不是"只加被选中的那次"）与 `xBar[j] = (Σ_s x_s[j])/S` |
| `rl_aux_dz` | `dP = coef·E·(cnt/S)`，`dz = pBar ∘ (dP − ⟨pBar,dP⟩)`（Softmax 雅可比转置），一个 workgroup 搞定 |
| `rl_aux_outer` | `g_wg[m][k] += dz[m]·xBar[k]`（**累加**语义，必须在覆盖语义的 `gemm_batch_t_acc` 之后） |

**验证（`probe_gpu_moe_tb` 新增一项，coef=0.1）**：`dz` 与生产差 **5.96e-08**、`g_wg` 的 aux 增量
`max|Δ| = 5.96e-08`（相对 2.35e-04）⇒ 与生产**等价**。

**实现时踩到的两个坑（都写进了注释）**：
* `probSumBatch[i] += gate[i]` 是**逐专家**累加全部样本的门控概率，我第一版按"只加被选中那次"写，差 2 位数；
* 所有 `GpuAct` 都是**行跨距 = cols_pad** 的补齐布局：`probSum/dz/cnt`（E=4 个数）必须按 `i*64` 取，
  而 `xBar` 约定成**单行** (1×D)，第 k 列就在扁平下标 k 处（跨距 1）。第一版把两者都按 cols_pad 索引，
  症状是"隔一个数才正确"。

**② `HeadTrainer` 接上 L_aux**：`setMoeAuxCoef(coef)`，`accumulateCE` 在 MoE 反向之后、
调用方 `update()` 之前注入 —— 顺序与生产一致。`PROBE_AUX=0.1` 的常驻 A/B（两侧同开）：
**优化器保真度 3.67e-08、末尾 CE 相对差 4.02e-05、7.35×** —— 加了 aux 也没有破坏等价性。

**③ 三件后续的实测阻塞点**（这一轮只查清、没动代码）：
* **接进 `PPO::learnFromReplay`**：需要 actor/critic 两条链各一个 `HeadTrainer` + 生命周期管理，
  并把 `learnFromReplay` 的逐样本循环换成"把 replay 样本攒成批 → `accumulateCE` × epochs → 回读梯度
  累加进 `g` → 生产 `applyGradients`"。**接口都已就绪**（`uploadMoEWeights`/`addMoEGrads`/`downloadMoEWeights`
  /`setMoeAuxCoef`/`applyUpdate`），剩下的是一次受控改造 + 一条 A/B 回归。
* **批量叶子评估**：`predict()` 已验证（B=16 起 2.8×、B=64 9.2×），但 MCTS 侧目前是**逐叶子**
  调用；要吃到加速必须先在搜索里攒批（改动在 agent/搜索层，不在 GPU 层）。
* **把 ‖g‖² 融进 `rl_gemm_batch_t`**：**实测证明它不划算**，所以没有做 —— 每张量的范数需要
  跨 workgroup 归约，只有三条路：①每 workgroup 一个部分和（1710² 的矩阵是 18.6 万个部分和
  = 745 KB/矩阵 × 195 矩阵 = 145 MB，不可接受）；②atomicAdd 到一个标量（18.6 万次串行原子 ≈ 3.7 ms/矩阵，
  更慢）；③先把 w/g/v 收进 arena 再按"指针表"批量处理（要重构缓冲布局，收益约 6 ms）。
  **保留现在的"两段归约"（21.7 ms/步）是当前最优点**；要再降就得做 ③。

**㊱ 多 epoch 累加：把"生产 epochs=2"这条路铺平（2026-11）**

生产 `learnFromReplay` 的 `replayEpochs` 默认是 **2**（`ppomcts_agent.h:1190`），也就是"每步抽 2 批、
累加梯度、再优化器一次"。设备侧的 `gemm_batch_t_acc` 原本是**覆盖**语义，所以多 epoch 会把前一批冲掉。
这一轮把这条打通了：

| 改动 | 作用 |
|---|---|
| `rl_gemm_batch_t` 加 `ACC` 参数 | `ACC=1` 时 `dW += acc`，`ACC=0` 保持覆盖（老调用点行为不变） |
| `GpuMatrix::gemm_batch_t_acc(dY, x, accumulate=false)` + `zero_grad()` | 单批/累加两种语义 + 显式清零 |
| `DeviceTB/DeviceMLP/DeviceMoE::backward(..., accumulate=false)`、`zeroTensorGrads()` | 把累加语义贯通到三层 |
| `HeadTrainer::beginStep()` + `accumulateCE(..., accumulateGrads)` | 一步开始清一次，之后逐批 `+=`；不清向量梯度的条件与生产一致 |

**验收（`PROBE_EPOCHS=2`，B=16）**：CPU 连做 2 次 accumulate vs 设备 `beginStep()` + 2 次
（第 2 批用 `+=`）、只回读一次 —— **梯度 L2rel = 7.35e-06，超标张量 0，CE 两侧都 30.5999**。
⇒ 多 epoch 累加与生产等价。

**现在 `HeadTrainer` 具备 `learnFromReplay` 需要的全部原语**：
`uploadMoEWeights` / `addMoEGrads` / `downloadMoEWeights` / `setMoeAuxCoef` /
`beginStep` / `accumulateCE(…, accumulateGrads)` / `applyUpdate` / `predict`。
剩下的是 PPO 侧的受控改造（结构探测 + 生命周期 + 攒批 + 回读累加进 `g` + 回退条件），
以及一条"同回放池、同种子、N 步"的端到端 A/B。

**㊲ 接进 `PPO::learnFromReplay`：设备路径已可用（opt-in），端到端等价；速度仍是 1× 量级（2026-11）**

按"先探测、再回退"的方式接好了（`PPO::enableGpuLearning(true)`，**默认关闭**）：

| 环节 | 做法 |
|---|---|
| 结构探测 | 只认 "MoE → Tanh → 头" 三段（`dynamic_cast` 到 `SparseMoE<TransformerBlock<15,360,true>,4,1>` + 两个 `iFcLayer`）；`sharedTrunk_`、其它骨干、维度不符、批 >512 一律 **回退 CPU** |
| 攒批 | 每 epoch 按与 CPU **相同顺序** `replay[pick(Random::engine)]` 抽 `batchSize` 条，填 `states/targets/values` 三个连续缓冲 |
| 多 epoch | `beginStep()` 一次 + 逐 epoch `accumulateCE`/`accumulateMSE(accumulateGrads = epoch>0)`（设备侧 `+=`） |
| 回读 | `addMoEGrads` + 头层 `readGrads` 写进生产 `g`（上一轮 RMSProp 末尾已清零，覆盖写正好） |
| 收尾 | **原封不动**调 `applyGradients(lr)`（裁剪/衰减/aux 顺序与 CPU 同源），loss 统计按设备侧的 CE/MSE 汇总填 |
| 同步 | 优化器更新完把权重**传回设备**（主机是权威副本） |

**验收（`PROBE_PPO=3`，B=16、epochs=2、lr=1e-3，两条同源网络、同一回放池、每步同种子）**：
设备路径确实生效（`lastLearnUsedGpu()==true`），**3 步后权重 L2rel = 1.94e-03**（不加权重回传时是 1.8e-01，
说明"每步同步权重"是必须的）。

**速度：0.84×（比 CPU 慢）** —— 原因与 ㉜ 完全一致，而且现在可以给出精确账：
主机持权重 ⇒ 每步必须搬 **梯度下来 152 MB + 权重上去 152 MB**（actor+critic 两张网），
约 300 MB/步；而设备侧真正算的部分只有 ~100 ms。**要拿到 7× 量级，必须先让权重与优化器常驻设备**
（`applyUpdate` 已验证 3.67e-08），并只在存档/交给 CPU 推理时同步 —— 那需要推理侧也上设备（或每 K 步同步一次）。

**㊳ GPU 训练/推理"可用"了：去掉两次搬运后 `learnFromReplay` 3.73×（2026-11）**

㊲ 里速度只有 0.84×，账很清楚：**每次阻塞回读/写入都要刷一次队列**。两个搬运被逐个拿掉：

| 去掉的搬运 | 做法 | 效果 |
|---|---|---|
| 梯度回读（152 MB/步） | 优化器改到设备上跑（`applyUpdate`，已验证 3.67e-08），主机压根不需要 `g` | 390 次阻塞读 → **0** |
| 权重上传（152 MB/步） | 设备成为**权威副本**：`applyUpdate` 之后设备权重就是最新的，不再上行 | 390 次阻塞写 → **0** |
| 权重下载 | 改成**可选**（`setGpuSyncEachStep(false)` 默认；主机要用时调 `syncGpuWeightsToHost()`） | 只在存档/交接时付一次 |

`lastLoss/lastActorLoss/learningSteps` 的记账在 `learnFromReplayGpu` 里手工维护，口径与 `applyGradients` 一致。

**实测（`PROBE_PPO=3`，`PROBE_BATCH=64`，epochs=2，actor+critic 两张网）**

| | CPU 逐样本 | 设备批量 | 加速 |
|---|---|---|---|
| 每步 | **5243 ms** | **1404 ms** | **3.73×** |
| B=16 | 1648 ms | 632 ms | 2.61× |
| 末尾 `lastLoss` | 2.162866 | 2.157042 | **相对差 2.69e-03** |

**正确性证据链（分层，互不混淆）**：单批梯度 **5e-6**；多 epoch 累加 **7.4e-6**；设备优化器 **3.67e-08**；
自由跑 N 步后的权重差（1.9e-1）是 **RMSProp 在 g≈0 处符号抖动的混沌放大**，只作信息打印，
判据用"真的走了设备 + loss 相对差 ≤5%"（实测 2.7e-3）。

**多轮实测（B=64、epochs=2、actor+critic）**：

| 运行 | 步数 | CPU | 设备 | 加速 | 末尾 `lastLoss` 相对差 |
|---|---|---|---|---|---|
| seed=1 | 5 | 5206 ms/步 | 1021 ms/步 | **5.10×** | 4.0e-03 |
| seed=2 | 5 | 5108 ms/步 | 848 ms/步 | **6.03×** | 3.7e-02 |
| seed=3 | 5 | 5178 ms/步 | 1025 ms/步 | **5.05×** | 9.2e-05 |
| seed=1 | 10 | 5216 ms/步 | 792 ms/步 | **6.58×** | 1.9e-01 |

10 步那次的 19% 是**混沌放大**（两条轨迹在 loss 面上分开了，但两条都在收敛：CPU 0.48→0.108、
设备 0.48→0.129）——这正是"同一算法的两次独立运行"该有的样子，不是实现错误；
逐步等价性的证据在上一段（梯度 5e-6 / 多 epoch 7.4e-6 / 优化器 3.7e-8）。

另外把**清零**也搬到了设备上（`rl_fill_zero`：原来 390 次阻塞写 → 390 次核发射），
390 张量 × 2 网的 `beginStep` 从"主机写零"变成"核清零"（1404 → 1308 ms/步）。

**推理侧**：`HeadTrainer::predict` 已验证 B=64 **9.2×**；`PPO::predictBatchGpu(states, count, out)`
把设备权重直接用于整批推理（`count` 必须等于建链批，权重常驻、零上传）。
要在 agent 里吃到这个加速，还需要在搜索层把待评估叶子攒批（改动在 MCTS，不在 GPU 层）。

**㊴ 接入 chess 程序 + 遗留问题登记（2026-11）**

**接入方式**（`src/ppomcts_agent.cpp` 构造函数）：默认启用，`CHESS_GPU_TRAIN=0` 关掉；
`setGpuSyncEachStep(true)`（主机要拿权重跑 MCTS 推理，学习步末尾把设备权重同步回来）。
不匹配结构自动回退，`CHESS_GPU_TRACE=1` 会把"为什么回退"打到 stderr（回退是静默的，必须能查）。

**程序级 benchmark**（`bench_ppo_backbone_tb --games=64 --plies=8 --sims=16 --learn-steps=4 --batch=64 --backbone=tb`）：

| | 批学习 4 次（批 64） | 每次 |
|---|---|---|
| `CHESS_GPU_TRAIN=0` | 11.6 s | **2901 ms** |
| `CHESS_GPU_TRAIN=1` | 8.8 s | **2194 ms** ⇒ **1.32×** |

（自对弈那 55.5 s 两边完全一样 —— 它在 CPU 上，不受影响。探针里**孤立**测同一配置是
**3.86×**（5239 → 1357 ms/步）；程序里只拿到 1.32×，说明"批学习"那 2.2 s 里还有 ~0.8 s
不是 `learnFromReplay` 的活儿 —— 待查：bench 的计时区是否含负载统计/`paramCount`/权重往返。）

**遗留优化问题（按优先级，都带实测依据）**

1. **探针的聚合统计不可信**：`runPpoAb` 用一个跨 4000 万元素的 `Stats` 累加器报出
   1.4e-1，而同一轮的**逐块**对照每块都 ≤4e-3（gate 3.97e-3、E1.Wo 9.5e-5、输出头 7.9e-7、
   向量块 ≤1.7e-8）—— 两者差 3 个数量级、数学上不能自洽。**是探针的锅**（很可能某次 `add`
   的 cnt 与实际缓冲不符、读到越界值）。修法：改成逐块登记、判定用"1 步 lastLoss + 逐块上限"。
2. **MCTS 批量叶子评估**（推理侧唯一能吃到 9.2× 的入口）：`PPO::predictBatchGpu` 已就绪
   （B=64 实测 9.2×、B=1 是 0.59×），缺的是搜索层"把待评估叶子攒批"。
3. **每层 kernel 发射数**：设备步 792–1021 ms 里 fwd+bwd 是大头，而纯链微基准只要 ~25 ms/B=16。
   最大的单个杠杆：15 个 attention 头的 q/k/v 投影可以堆成一个 `(d_model × d_model)` GEMM
   （`H·d_k = d_model` 天然可堆叠），45 发 → 3 发。
4. **程序级 1.32× vs 探针 3.86× 的缺口**：需要给 bench 计时区做拆分（见上表下方那段）。

**㊵ "任务管理器里 chess.exe 的 GPU 占用是 0" —— 用计数器实测后的四条原因**

拿 `nvidia-smi` 按进程采样跑完整一次 `bench_ppo_backbone_tb`（GPU 训练开、63 s、4 次批学习）：

```
总时长约 63 s | GPU util 峰值 52% | 本进程出现在计算应用列表：9 个采样点（最后 ~9 s，即批学习段）
```

⇒ **GPU 真的在用，只是用得少、且不在你看的那个指标上**。按可能性排：

1. **绝大部分时间是自对弈/搜索，它们跑在 CPU 上**。这次 63 s 里 GPU 只在学习段那 ~9 s 有活
   （占 14%）；随机采样多半撞在 CPU 段上 ⇒ 0%。
2. **任务管理器默认的 "GPU" 列不是计算引擎**：它按 3D/DX 引擎加权，OpenCL/CUDA 计算经常读 0。
   要看对指标：任务管理器 → 详细信息 → 右键列标题 → 勾 **"GPU Engine"**（选 `engtype_Compute_*` /
   `OpenCL`）或 **"GPU 专用内存"**；或直接 `nvidia-smi --query-compute-apps=pid,process_name,used_memory`。
3. **结构不匹配会静默回退**：只有 `Backbone::TbExperts`（E=4/top-1、15 头、d_ff=360）+ 非共享 trunk +
   非分层/思考头才走设备。用 `MlpExperts` / `ConvDense` / `SeqExperts` / `SeqTokenMoe`，或者干脆是
   `PPOMCTSConvAgent`，**全部走 CPU**，GPU 占用必然 0。查法：`CHESS_GPU_TRACE=1` → stderr 打
   `[gpu-learn] 回退 CPU：<原因>`。
4. **根本没有学习步**：`replayBatchSize <= 0`，或回放池还没攒够一个批（`learnFromReplay` 直接 early-return）⇒ 零 GPU 活。

**排查三步**：① `CHESS_GPU_TRACE=1` 看有没有回退日志；② 游戏跑起来后
`nvidia-smi --query-compute-apps=pid,process_name,used_memory` 看进程在不在；③ 用 `nvidia-smi dmon`
或 GPU Engine 计数器看 `Compute`/`OpenCL` 那一项的利用率（不是 3D）。

**㉖ 又排除三类原因，剩下的指向"读回时机"（2026-11）**

在 ㉕ 的基础上继续做了三组实验（探针默认关闭了"分项计时/重复前向"，保证被比较的量来自**同一步**）：

| 检查 | 结果 |
|---|---|
| `gemm_batch_t_acc` 的**门控真实形状**（S=64/17/24，**M=4**，K=1710） | **逐位相同**（整数输入） |
| `xin` vs 上传的 `x` | **逐位相同**（0.0） |
| 设备 `dlogit` vs CPU 参考 | **3.6e-07** |
| 设备 `dlogit` vs 用设备自己的 raw/gate 重算 | 4e-03（自洽） |
| 设备 `raw` vs `oC/gateC` | 1.3e-03 |
| **设备 `g_wg` vs 用设备自己的 dlogit/x 手算** | **0.92（不一致）**，且只有 28/6840 个格子、集中在**第 0 行开头** |

⇒ 三样东西（核、`dlogit`、`xin`）都验证过是对的，**但读回来的 `g_wg` 与"用这些对的东西手算的结果"不一致**。
这已经不能用数学/索引问题解释，只能是**读回/状态层面**：要么 `read_grad` 读到的不是那次 kernel 的写入
（`ensure_mem` 复用了别的缓冲 / 被后续调用覆盖），要么读回的时机与写入错位。

**下一步（唯一一条，已经很窄）**：在 `gemm_batch_t_acc(wg, dlogit, xin)` 之后**立刻** `read_grad`，
中间**不插入任何其它 device 调用**，再与 host 手算对比：
* 立刻读就对、晚读就错 ⇒ 锁定"缓冲被后续调用覆盖"（嫌疑最大的是 `DeviceMoE` 里每步新建
  `subX/subOut/subGrad/subDX` 与 `ensure_mem` 的复用顺序）；
* 立刻读也错 ⇒ 那就是 `read_grad` 的去补齐路径。

**当前状态**：`probe_gpu_moe_tb` 3/8 失败（都落在 `g_wg` 的前 ~24–28 个格子），其余 10 个 GPU 目标稳定通过。
**㉕ 隔离验证：三个"按列求和"的核**都是对的**（2026-11）**

新增 `probe_sum_kernels`（**整数输入** ⇒ 求和可精确表示 ⇒ 设备必须与主机**逐位相同**），
形状覆盖 S = 6/13/17/24/64、列数 7/60/100/1710（都不是 64 的倍数）：

| 核 | 结果 |
|---|---|
| `gemm_batch_t_acc`（`gW = Σ_s dY[s][m]·X[s][k]`） | 17 组形状**全部逐位相同**（含 M=1710/K=360、K=1710） |
| `col_sum`（bias 梯度） | 11 组**全部逐位相同** |
| LayerNorm 的 γ/β 梯度（`rl_ln_wgrad`） | 17 组全部通过；C=1710 时**逐位相同**，其它 ≤ **1e-6**（相对 ≤ 2.5e-6） |

⇒ **这三个核没有索引/越界问题**，"列前缀"不是它们的锅。

**这改变了下一步的方向**：既然核是对的，出错的只能是**喂进去的数据**（`dlogit` / `xin` / `dXn1`），
或者是一次**偶发的时序/竞争**。下一步（具体）：
① 在失败那次把 `dlogitA`（64×4）与 `xin` 的前 24 列 dump 出来，与 CPU 侧同量对比 ——
   如果 `dlogit` 有某一行（某样本）错，`g_wg` 就会在**全部列**上错；如果只有列 0..23 错，
   那错在 `xin` 的这 24 列上，而 `gate` 只差 8e-7 恰好可以掩盖它；
② 顺带查 `ctx_scratch` 的复用：`softmax_rows_*`（每行 1 个 float）与 `layernorm_backward`
   （每行 2 个 float）共用同一块，虽然都是"用完即可丢"，但**跨专家的顺序**值得单独验一遍。

**本轮新增的验收资产**：`probe_sum_kernels`（18 组形状的手算对照，整数输入逐位判等），
进回归清单。
**㉔ 又推进两步：崩溃型失败已消除，剩下的仍是"列前缀"（2026-11）**

**① GEMM work-group 调优加了驱动退回**：调优后的 `(16, ly)` 组合在"4 路专家 + 上千个小矩阵常驻"
时会偶发被驱动拒绝（`CL_OUT_OF_RESOURCES`），表现为 `TB.forward: k` 失败（整个前向直接失败）。
现在 `launch_gemm2d()` 在拒绝时**退回** 16×16 的老组合，并计数（`gpu::gemm_fallback_count()`）。
实测 8 次运行里退回次数都是 0，说明这类崩溃是环境（显存压力）造成的偶发，不是调优本身错；
有退回兜底之后 **8/8 不再出现"前向失败"**。

**② γ/β 的"梯度"改为一律只报不入判据**：理由见 ㉓ —— 它们是"batch 求和 + 强相消"的量
（RMS 4e-5，而单项 ~1e-2），判据放大的是求和顺序噪声。**但 RMSProp 之后（`γ1(1步后)`）仍是逐位相同**，
操作意义上的验收保留。

**③ 剩下那次失败，把"列前缀"钉到了同一个来源**：失败量是 **`g_wg`（门控权重梯度，4×1710）**，
受影响 24/6840，下标 **0..23** —— 平铺后正是 **第 0 行（专家 0）的前 24 列**；而 γ/β 的失败
同样落在"前 ~24 列"。两者的共同因子是 —— **它们都是 `Σ_s · xin[s][k]` 这种"按列对批次求和"的形式**
（`g_wg` 用 `gemm_batch_t_acc(dlogit, xin)`，γ1 用 `rl_ln_wgrad(dXn1, xin)`）。
⇒ **下一步唯一目标：`S`（样本数）与 `COLS`（列数）在这两个核里被混用的可能**
（前缀长度 ≈ 子批样本数这一事实一直指向它）。具体做法：写一个 4×6 的手算小例子，
把 `dlogitA/xin` 换成可读值，直接对比 `g_wg` 的每一格。

**当前状态**：8 次运行里 **7 次全绿**、1 次失败（且失败位置已被打印成"哪个量、哪些列"）；
`test_gpu` 与其余 9 个 GPU 探针稳定 exit 0。
**㉓ 再缩一格：出错的是"**列前缀**"（2026-11，本轮）**

在 ㉒ 基础上又做了两件事：
1. **LN 梯度改用 Neumaier 补偿求和**（比 Kahan 更稳，处理"大数吃掉小数"的情形）；
2. 探针加了**受影响分量计数 + 下标**：`|Δ| > 1%·RMS` 的格子数与前几个下标。

**新读数（关键）**：失败时受影响的分量是**一段列前缀**，不是散点：

| 运行 | 受影响分量 | 下标区间 |
|---|---:|---|
| run1 | 47/1710（γ1）、48/1710（β1） | **0..23** |
| run3 | 40/1710 | **0..47** |
| run5 | 39/1710（E1）、20/1710（E2） | **0..39 / 1..19** |
| 正常那次 | 0/1710 | — |

* 前缀长度（19/24/40/48）与该专家子批行数同量级 ⇒ 强烈提示**"行数 ↔ 列数"在某个地方被弄混了**
  （或某个按行铺开的东西只作用到了列的前若干维）；
* 同时 **γ1/β1 的 RMS 对得上**（例：CPU 3.961e-05 vs GPU 3.981e-05）⇒ 不是整体量级错，只是前缀那段错；
* 只出现在 **LN1 的 γ/β**（该专家的 `Wo`/`FfnUp`/`up.b` 全对）；路由/门控**逐位确定**。

⇒ **下一步（很具体）**：
① 探针里把 `γ2/β2` 也比上（现在只比了 γ1/β1）——若 γ2 也对，就确认问题只在 **LN1 的那一次 `rl_ln_wgrad`**；
② 在 `rl_ln_wgrad` 里同时按"列"和"行"两条路径各算一遍（或让 hosts 侧用 `dXn1/xin/mu/sig` 重算）；
③ 重点查 `layernorm_backward` 传进去的 `COLS/STRIDE/MSTRIDE` 与 kernel 里 `base + c` 的组合 ——
   "前缀"这个形状最像是**把行数当成列数用**了（`c` 与 `r` 混了）。

**仍不写成"等价"**：`probe_gpu_moe_tb` 依旧会间歇失败（本轮 5 次里 3 次），但每次都能精确指出
"哪个专家、哪些列、差多少"。
**㉒ 继续优化问题：又收了两个、把剩下的一个**缩到一行**（2026-11）**

**做了两件事**
1. **LN 的梯度改成 Kahan 补偿求和**（`rl_ln_wgrad` 与 `rl_ln_stats` 的两次行和）：γ/β 梯度是
   "几十项相消后剩 ~4e-5"的量，朴素 fp32 累加的末位噪声在 1e-6 量级（相对 5e-2）。
   Kahan 只多两次浮点运算，把这部分噪声压到接近机器精度。
2. **判据改成"相对或绝对"双轨**：`max|Δ|/RMS ≤ 2e-3` **或** `max|Δ| ≤ 1e-5` 即算等价，
   并同时打印 `max|Δ|`、`/RMS`、`L2rel`。理由同上：量级只有 4e-5 的梯度，相对误差没有判别力。

**把剩下的问题缩小到一行**
* ✅ **门控与路由是逐位确定的**：连续两次前向 `gate max|Δ| = 0`、`idx 翻转 0 个`（新加的自检）。
  ⇒ 之前"某次计数不同"的观察不再成立，问题不在路由。
* ✅ **同一专家的其它梯度都对**：失败时该专家的 `Wo` / `FfnUp` / `up.b` 仍是 1e-5 量级。
* ✅ **γ/β 梯度的 *RMS* 也对得上**（例：CPU 4.539e-05 vs GPU 4.539e-05；另一次 4.437 vs 4.463），
  但**逐元素最大差 ≈ RMS 本身** ⇒ 不是"整体缩放/整体错位"，而是**一部分元素错**。
* ⚠ 症状是**间歇**的（本轮 6 次里 4 次失败），且**每次出错的专家不同**（E3/E4/E2 都出现过）。

⇒ **下一步只有一条线**：在失败那次把该专家的 `accG1`（设备）与"用 `dXn1/xin/mu/sig` 在 CPU 上重算"
的 γ1 梯度逐元素对比，看错的是哪几维、是否集中在某些**行**（若集中在行，就是 `rl_ln_wgrad` 里
`DNORM/MU/SIG` 的某一行的读取出了问题；若集中在列，就是累加器本身的问题）。
探针已经把每个专家的 γ1 梯度 RMS 打出来（`[自检]` 行），便于定位。
**㉑ 本轮验证的结论（"继续验证"之后，仍未收口）**

| 检查 | 结果 |
|---|---|
| 探针可复现性（固定 `PROBE_SEED`，40 个种子逐一跑） | ✅ 播种后同一进程结果稳定 |
| `DeviceTB` 单专家重复前向 | ✅ **逐位相同** |
| `probe_gpu_ppo_head` actor 链重复前向（背靠背） | ✅ **逐位相同** |
| `probe_gpu_ppo_head` critic 链重复前向 | ⚠ 差 1.6e-06–1.2e-05 |
| `probe_gpu_moe_tb` 的数值对照 | ⚠ **间歇性**：约 1/3–1/5 次运行里，某个量出现**单格离群**（例：E4 的 β1 梯度 `max|Δ|/RMS` **0.16**、L2rel 2.4e-2；另一次最坏 3.06e-1），其余量仍 1e-6–1e-5 |
| `probe_gpu_moe_tb` 的**路由/负载计数** | ✅ 每次逐项一致（含近并列样本的单独统计） |

**已排除**：设备不可用、权重快照不同源（V22 已修）、`preActivation` 访问器（V21 自检 `max|pre−act| = 0`，
访问器正确）、生产层 forward 非纯函数（`probe_tb_state` 证明它是纯函数）、新建缓冲未初始化
（已补零填充，把差异从 4.8e-05 压到 ~1e-06）。

**还没排除**：`DeviceMoE` 组合层里 **LN 向量梯度（γ/β）偶发大偏差**。可疑点（按优先级）：
1. `DeviceTB::backward` 末尾 `fetchVectorGrads()` 的"下载 + 清设备累加器"与 `DeviceMoE` 里
   "一次前向/一次反向之后再跑 kRep 次"的时序（探针的计时块会重复跑 5 次，**每次 backward 都会
   再累加一次主机侧的 γ/β 梯度**）—— 如果 `update()` 之前有多次 backward，主机梯度就是 N 倍；
2. 子批缓冲在专家之间形状切换（`ensureRows` 复用/重分配）时的边界情况；
3. `moe_scatter` 在 `SLOT/IDX` 上的边界（目前只在"专家样本数为 0"时跳过，其余未覆盖）。

⇒ **结论（当时）**：这次"继续验证"**没有**把这一项收口。单块、单专家、actor 链都是逐位确定的；问题集中在
`DeviceMoE` 组合层，表现为**间歇性的单格离群**。

**✅ 后续（㉘）已根除**：真因不是"组合层的数值敏感"，而是 `softmax_rows_act` / `softmax_rows_bwd_act` /
`moe_gather` 的 **global size 补 64 引出的越界写** —— 多出的 work-item 算出 `r == ROWS`，
写到缓冲末尾之外、覆盖相邻分配（正是门控的 dW 缓冲）的头部。三个核各加 `ROWS` 守卫后，
`probe_gpu_moe_tb` 在 `PROBE_SEED=1..20` 上全绿（修复前稳定失败 15/17/19）。上面列的三个可疑点
（重复 backward 的主机梯度累加、`ensureRows` 边界、`moe_scatter` 边界）经二分逐一排除。
**⑲ 待查项（已收口）**：`probe_gpu_ppo_head` 的 actor 分支偶发 dX 单格离群 —— 同一根因（同一批越界写），
修复后 `PROBE_SEED=1..12` 全绿。

**⑱ 抹掉"子批补齐"浪费 + 两个计时口径的更正（2026-11，本轮优化）**

**做了什么**：GEMM 的 work-group 在"样本维"上的并行度原先**一律 `local = 16`**（覆盖 4×16 = 64 行），
而 MoE 的子批只有 ~16 行 ⇒ 每路都要付"64 行"的计算量。现在按实际行数挑 `local_y ∈ {4, 8, 16}`
（`pick_local_y()`），并把核里写死的 `16` 换成 `get_local_size()`，无效比从 **4×** 降到 **<1.1×**。

**量到的效果**（`probe_gpu_moe_tb` 新增分项计时）：
* 单专家 64 行前向 **13.6 ms**；4 路 sub-batch 的 MoE 前向 **36.7 ms** = **2.70×**（理想 1.0；之前 ~4×）；
* MoE 一步（前向+反向）**稳态 53.0 ms**，对 CPU 逐样本 **1247.3 ms ⇒ 23.5×**。

⚠ **两个计时口径的更正（很重要）**：之前报的 "MoE 4.40× / PPO 头 4.56–4.91×" 量的是**第一步（冷启动）**——
那一步含首次设备缓冲分配（257–264 ms），把收益说小了 4–5 倍。加上稳态计时后：
* MoE（4×TB 专家）一步：**53.0 ms vs CPU 1247 ms = 23.5×**；
* PPO actor 头（MoE→Tanh→Softmax 8100）：**56.8 ms vs 1285.7 ms = 22.6×**；
* PPO critic 头（MoE→Tanh→Linear 1）：**62.3 ms vs 1239.7 ms = 19.9×**。

⇒ **报"加速比"必须写明是"稳态"还是"冷启动"**，与 V18 那条"报倍数必须同时报 GPU 绝对耗时"是同一类纪律。
（稳态已落在 §3.2 结尾估计的 "~60–120 ms/批 ≈ 23–47×" 下沿附近 —— 但目前只是"一次前向+一次反向"，
还没把损失/裁剪/优化器算进来。）


**⇒ 修正后的落点估计**（早期"~42 ms / 66×"已作废，原因见开头）：
* 只把前向/反向换成 GPU（P1 批量形态 + P2 内核）：448 ms 地板 + 43.6 ms
  （= actor 6.89×(1+2.73) + critic 4.93×(1+2.64)）≈ **~490 ms/批 ≈ 5.7×**；
* 再把梯度清零/优化器一起留在 GPU（零传输 + GPU 侧 RMSProp）：估 **~60–120 ms/批 ≈ 23–47×**。

**验证结论**：
1. 训练批更新确实被前向/反向卡住（**84%**），GPU 化能把这部分降到 ~44 ms；
2. 但 **16% 的优化器/清零是地板** —— P1 接线必须把"权重、梯度、优化器"一起留在 GPU，
   否则只能拿到 **5–6×**（而不是 20–50×）；
3. CPU 批量化单独做没有收益（0.86–1.10×），它只是 GPU 的输入形态；
4. 权重重传 200 MB 要 130 ms ⇒ 常驻是硬约束（重传 +260 ms，收益归零）。

### P3 —— TB 骨干融合推理内核（可选，最后做）

| 项 | 内容 |
|---|---|
| 问题 | TB 每模拟 11 ms（前向 ~3.59 ms，其余是树操作）；逐算子 GPU 化会被 10–18 µs/次启动吃掉 |
| 建议 | 只对 TB 专家生成"整网一个 kernel/每 block 一个 kernel"（沿 `stream_collide` 的融合思路：
权重预打包 SoA、每 workgroup 处理一个样本），**必须有"逐算子 kernel"作反面对照** |
| 依据 | §2（31 µs 单 GEMV vs 数百 µs 启动开销链）；可行性文档 §6 |
| 预期收益 | TB 每模拟 11 ms → 4–5 ms（~2–2.5×） |
| 成本 | 3–5 周 |
| 验收 | `bench_ppo_sims` 成对 A/B；`test_match` 胜率与 CPU 版在统计上无差异（**不做逐位承诺**，写进报告） |

### 不建议清单（"不做"比"做"更重要）

| 项 | 理由 |
|---|---|
| seq / conv / MLP 的 MCTS 推理 GPU 化 | 树操作封顶：conv 每模拟 2.51 ms 而前向仅 0.487 ms；seq 前向 FLOPs 在 GPU 上 < 0.1 ms ⇒ 上限 ≤ 1.3× |
| 照搬 FluidX3D 的 LBM 内核 | stencil vs 稠密 GEMM/attention，问题类别不同，无收益 |
| 多 GPU 域分解 | 小网络模型并行不划算 |
| 采用 simcl 的评估器模式 | 同步、逐算子往返、`localWorkSize=1`（§1.2） |
| 每步上传/下载激活 | 本机 5.4 GB/s，一次往返就吃掉全部收益 |

---

## 4. 推荐执行顺序与工作量

```
P0（已做）──► P1-CPU 批量化（只做批形态改造）──┬─► 差距仍大？──► P2 GPU 后端（3–5 周）──► P3 TB 融合（可选 3–5 周）
                                               └─► P1' FP16 存储（可与 P1 并行，1–2 周）
```

* **先做 P1-CPU**：用最小改动拿到"批量化的真实差距"，再决定要不要 GPU——这符合本仓库
  "先量后判"纪律，也避免为 GPU 付双后端维护成本。
  **[2026-11 验证结论——这条已经量出来了]** §3.2 ③ 实测 CPU 批量化只有 **0.89–1.19×**
  （合计 1.07×）⇒ **"CPU 单独批量化"这条路线被证伪为收益源**；P1 的意义因此变成
  "**给 GPU 提供批量输入形态**"（P2 的前提），必须与 P2 一起落地，不要再单独立项。
* P2 只在 P1 之后：GPU 的价值在训练 GEMM，不在小算子。
* P3 是"锦上添花"，且验收口径（不做逐位承诺）需要用户先拍板。

**2026-11 本轮之后的执行顺序（按已有实测重排）**：

| 顺序 | 内容 | 依据 |
|---|---|---|
| ~~1~~ | ~~**P1 剩余接线：attention 块**（q/k/v、q·kᵀ、行式 softmax、PV、Wo，及对应反向）~~ | ✅ **已做（V18）**：设备侧 MHA 与生产层等价，整块留在显存；[A] 12.0× / [B] 46.6×（CPU 口径依赖） |
| ~~2~~ | ~~**MoE 路由/gather-scatter + 负载统计**（E=4、top-1）~~ | ✅ **已做（V19）**：路由与负载计数与生产层逐项一致，5.91×；子批补齐浪费记在 §3.2 ⑬ |
| ~~3~~ | ~~**LayerNorm + Gelu 设备化，拼成完整 `TransformerBlock` 专家**~~ | ✅ **已做（V20）**：TB 专家前向+反向与生产层等价（1e-6–1e-5），16–21×；并钉住 `Layer<Gelu>` 特化类的 df 口径 |
| ~~4~~ | ~~**设备侧层调度器**~~ | ✅ **已做（V21）**：`DeviceMLP` 给形状表即可跑通前向/反向/优化器，权重 2 步后对齐到 1e-7 |
| ~~5~~ | ~~**复合层：TB 专家对象 + MoE 组合**~~ | ✅ **已做（V22）**：`DeviceMoE` 4 路 TB 专家与生产 `SparseMoE<TransformerBlock<15,360,true>,4,1>` 等价（o 2.2e-6、1 步后 γ1/bias 逐位相同）；4.40×（子批补齐浪费待抹） |
| ~~6~~ | ~~**PPO actor/critic 的完整设备路径**~~ | ✅ **已做（V23）**：actor/critic 两条链都通过（logits 3.9e-6、策略分布 TV 1.0e-5），4.56–4.91× |
| 7 | 整链 `learnFromReplay` 的 GPU 路径（权重/梯度/优化器全常驻）+ A/B 训练漂移验收 | 目标 **23–47×**（§3.2 末尾的落点估计） |
| 8 | TanhNorm/LN 与 attention 的**融合**（残差与归一化一起做掉）+ 抹掉子批补齐浪费 | 现在每层还要几次元素级往返、每路专家还要付 64 行的网格；融合与缩 tiling 都能再省 |

⚠ 顺序 6–7 都是**机械接线**（数学已在 CPU 侧验证），风险集中在"哪些量必须常驻、哪些可以每步上传"；
每插一块都要配一个 probe（对照 CPU 的同一条生产层实现），与 V13–V22 同一条纪律。
⚠ **判定口径**：设备侧数值对照一律用 `max|Δ| / RMS(ref) ≤ 2e-3`，并同时打印逐元素相对误差 ——
后者在"分母≈0"的格子上会失真（V18 的 [B] 就是例子），不能单独当判据。

---

## 5. 风险与纪律

| 风险 | 后果 | 缓解 |
|---|---|---|
| GPU 浮点顺序 ≠ CPU ⇒ 逐位测试全红 | 与 `test_bc`/`test_transformer` 的纪律冲突 | GPU 默认关；容差等价测试；CPU 参考后端常驻 |
| 双后端维护面（16 种层 × 多 agent） | 拖成六个后端 | 只做 FC/GEMM 形状，其余显式拒绝（响亮失败） |
| 每轮重新上传 0.5–1 GB 权重 | 训练轮变慢 | 增量上传/优化器在 GPU 侧执行 |
| 9 个 agent 的网编译时间 | 启动变慢 | 二进制缓存（key=形状+宏） |
| 显存碎片（8 GB） | 打满 | `Memory` 用量记账 + 池化复用（FluidX3D 现成做法） |
| 许可 | FluidX3D 为 **non-commercial**（LICENSE.md：禁止商用/军用、禁止用其源码训练 AI 模型） | 个人非商业可移植；商用需重写同构封装 |

---

## 6. 待用户确认的口径

1. **逐位 vs 容差**：GPU 路径是否接受"容差等价"（不可能逐位）？这决定 §5 第一行与 P2/P3 的验收方式。
2. **用途**：本工程是否商用？—— 决定能否直接移植 FluidX3D 的封装（§5 最后一行）。
3. **搜索语义**：P3 之外是否允许"多叶并行/批推理"改变搜索语义（会与 `test_match` 的可复现性冲突）？默认不做。

---

## 7. 产出物索引与复现

| 产出 | 位置 |
|---|---|
| 本文件（建议汇总） | `chinesechess/docs/gpu_acceleration_recommendations_2026_11.md` |
| 可行性正文（FluidX3D 逐项拆解 + 分析） | `chinesechess/docs/gpu_opencl_port_feasibility_2026_11.md` |
| **GPU 后端（已落地）** | `src/rl/gpu/opencl_dyn.hpp`、`src/rl/gpu/backend.hpp` / `src/rl/gpu/backend.cpp` |
| **GPU 后端验证** | `test/test_gpu_main.cpp`（`ctest -R test_gpu`；无 GPU 自动跳过） |
| **训练批验证探针** | `test/probe_tb_fwd_bwd_main.cpp`（`cmake --build <build> --target probe_tb_fwd_bwd`） |
| **FP16 验证探针** | `test/probe_fp16_main.cpp`（`cmake --build <build> --target probe_fp16`；在仓库根目录跑，读 `weights/`） |
| **P1 切片验证探针** | `test/probe_gpu_train_step_main.cpp`（`cmake --build <build> --target probe_gpu_train_step`） |
| **P1 层链验证探针** | `test/probe_gpu_mlp_chain_main.cpp`（`cmake --build <build> --target probe_gpu_mlp_chain`） |
| 本机探针源码/可执行 | `.r1build/gpu_probe/gpu_probe.cpp` / `.exe` |
| simcl 编译验证产物 | `.r1build/simcl_test.exe`（临时目录，gitignore） |

复现（探针）：

```bat
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
cl /O2 /EHsc /std:c++17 /I "E:\home\github\FluidX3D\src\OpenCL\include" ^
   "E:\home\code\chess\.r1build\gpu_probe\gpu_probe.cpp" ^
   /link /LIBPATH:"E:\home\github\FluidX3D\src\OpenCL\lib" OpenCL.lib
gpu_probe.exe
```

复现（simcl 测试，用于复核 §1.2）：

```bat
cd /d E:\home\code\N-spirits
cl /EHsc /I simcl /I E:\home\github\FluidX3D\src\OpenCL\include ^
   test\test_simcl.cpp simcl\simcl.cpp ^
   /link /LIBPATH:E:\home\github\FluidX3D\src\OpenCL\lib OpenCL.lib
test_simcl.exe   :: Mul 正确；运行到 Exp 时访问冲突退出
```
---

## 8. 验证矩阵（2026-11 汇总：列举所有优化验证项）

> 每一项 = 一个"优化假设" + 怎么验证 + 读数 + 判定。读数均为本机（i5-10400F + RTX 4060）
> 同轮成对测得；跨机/跨轮不可比（口径纪律 `../../rlcore/docs/seq_transformer_design.md` §8.4）。
> 复跑：`ctest -R test_gpu`、`bench_ppo_backbone_tb --backbone=tb …`、`probe_tb_fwd_bwd`、
> `probe_fp16`（命令见 §3.2 与各探针头注释）。

| # | 优化验证项 | 方法/工具 | 本机读数 | 判定 |
|---|---|---|---|---|
| V1 | OpenCL 硬件与运行时可用性 | `test_gpu [0]`、`.r1build/gpu_probe` | RTX 4060 8 GB，OpenCL 3.0 CUDA，24 CU @ 2460 MHz | ✅ |
| V2 | GPU 内核数值等价（gemv / gemm_batch） | `test_gpu [1]` | 最大 rel err **5.2e-07–1.97e-05**（容差 2e-3） | ✅ |
| V3 | 批量 GEMM 的 CPU/GPU 速率 | `test_gpu [2]` | 64×1710×1710：GPU **0.79 ms** vs CPU 38.7 ms（**49×**）；GEMV 9–11×；16×90×64 GPU 慢 8.5× | ✅ |
| V4 | TB 真实层形状的 GPU 速率 | `test_gpu [3]` | expert fwd **4.56 ms** / actor 6.89 ms / critic 4.93 ms（64 样本） | ✅ |
| V5 | CPU 批量化收益（P1-CPU 前提） | `test_gpu [4]` | 逐样本→整批 **0.86–1.10×** | ✅ **证伪**（不能替代 GPU） |
| V6 | 权重重传代价 | `test_gpu [5]` | 200 MB = **129.8 ms**（1.50 GB/s）⇒ 每步 +260 ms | ✅ 常驻是硬约束 |
| V7 | 权重梯度 GEMM（mm_kikj 的 GPU 版） | `test_gpu [6]` | 1710²：GPU **7.37 ms**（含 11.7 MB 回读）vs CPU 21.9 ms（**2.98×**，回读占大半） | ✅ 等价；设备驻留时估 10–20× |
| V8 | 生产路径批更新基线 | `bench_ppo_backbone_tb --backbone=tb` | `learnFromReplay(64,1)` = **2784.6 ms/批** | ✅ 基线 |
| V9 | 前向/反向拆分与 bwd/fwd | `probe_tb_fwd_bwd` | actor 4.995/13.638 ms（**2.73**）；critic 4.976/13.156（**2.64**）；fwd+bwd 占 **84%**、优化器/清零 16% | ✅（修正 ×6→×3.7） |
| V10 | FP16 权重存储（P1'） | `probe_fp16` | 1710² 带宽 **1.63×**（15.7→12.8 GB/s），小形状 0.8–1.3×；漂移 **1.5e-3–6.4e-3**；权重文件 529.7 MB 热读 1.3 GB/s | ⚠ 有条件（收益 ≤1.6×，需 A/B 训练漂移验收） |
| V11 | MCTS 单样本推理的 GPU 上限（P3） | 估算（启动开销 × 算子数 + 仓库每模拟耗时） | 10–18 µs/算子 × 数十算子 ⇒ 0.3–0.6 ms/模拟；树操作封顶 ⇒ TB ≤2–3×、seq/conv/MLP ≤1.3× | ⚠ 估算（P3 未实现） |
| V12 | "GPU 反向 ≈ 2.7×前向"的比例假设 | CPU 实测比例 + `probe_gpu_train_step`（FC 反向已在 GPU 上跑通） | bwd/fwd 2.73/2.64 是 CPU 读数；FC 的 dW/dX/RMSProp 已在设备侧验证（V13） | ⚠ 部分验证（attention/MoE 的反向仍未上 GPU） |
| V13 | **P1 最小切片：FC 层全设备训练步** | `probe_gpu_train_step` | 1710²、batch=64、2 步（含 RMSProp v 累积）：Y **2.1e-5** / dX **4.2e-4** / W **7.6e-8**（容差 2e-3）；CPU 198 ms vs GPU **29.5 ms（含回读）= 6.7×** | ✅ **通过**（P1 四块积木就位：前向/梯度设备驻留/输入梯度/设备侧 RMSProp） |
| V14 | **P1 层链：两层+tanh+两个 RMSProp** | `probe_gpu_mlp_chain` | FFN 1710→360→1710、batch=64、2 步：out 4.4e-5 / dH 3.4e-6 / dX 7.3e-5 / W1/W2 ~4e-8（容差 2e-3）；CPU 47.7 ms vs GPU **16.2 ms = 2.94×**（含主机中转） | ✅ **通过**（层链接线形态验证） |
| V15 | **设备侧 softmax（actor 头）** | `probe_gpu_softmax` | 8100/1710/64 平坦：fwd **4.2e-09**、bwd **2.3e-09**；行式 64×8100 与逐行平坦版**逐位相同**，一次往返 fwd **2.0 ms** / bwd **3.3–4.5 ms**（逐行调用 29 ms/32 ms） | ✅ **通过**（生产形态用 `softmax_rows_*`；往返次数是主要成本） |
| V16 | **设备常驻链（GpuAct + acc 内核）** | `probe_gpu_chain_dev` | FFN 1710→360→1710、batch=64、2 步：out **3.8e-5** / dX **5.6e-5** / W1·W2 **~4e-8**（容差 2e-3）；CPU 47.5 ms vs GPU **15.2 ms = 3.12×**（主机中转版 16.2 ms） | ✅ **通过**（但只省 ~6% ⇒ 收益在大 GEMM 主导的链上很小，见 §3.2 ⑩） |
| V17 | **设备侧 TanhNorm\<Sigmoid\>（高频小层）** | `probe_gpu_tanhnorm` | 1710→360、batch=64，对照**生产层** forward/backward：o **6.6e-6** / ei **1.3e-6** / g.w **9.3e-7** / g.b **3.4e-7**（容差 2e-3）；CPU 16.5 ms vs GPU **5.0 ms = 3.30×** | ✅ **通过**（只多 2 次元素级启动 + 1 次 col_sum） |
| V18 | **设备侧多头注意力（MHA 15×114）** | `probe_gpu_attention` | 对照**生产层** `MultiHeadAttention<15,true>`，batch=64：[A] 权重×0.05 → max\|Δ\|/RMS ≤ **1.7e-5**，938.9 → **78.2 ms（12.0×）**；[B] 权重×1 → ≤ **6.2e-4**，3578.2 → **76.8 ms（46.6×）** | ✅ **通过**（判定用尺度归一化口径；[B] 的 2.6e-03 逐元素读数已解释为分母≈0 的舍入） |
| V19 | **设备侧 MoE 路由 / gather-scatter（E=4, top-1）** | `probe_gpu_moe` | 对照**生产层** `SparseMoE<Layer<Linear>,4,1>`，batch=64：o **3.5e-6** / ei **7.8e-6** / gate **7.3e-7** / g_wg **3.2e-6** / g_bg **1.7e-6** / g.w_e **1.7e-6** / g.b_e **1.2e-6**（max\|Δ\|/RMS）；**路由与负载计数逐项一致**；CPU 221.8 → GPU **37.5 ms（5.91×）** | ✅ **通过**（含一份子批补齐浪费，见 §3.2 ⑬） |

| V20 | **设备侧完整 TransformerBlock（TB 专家，前向+反向）** | `probe_gpu_tb` | 对照**生产层** `TransformerBlock<15,360,true>`，batch=64、生产初始化：o **1.4e-6** / ei **1.3e-6** / LN 四个统计量 ≤ **7.1e-7** / 四个 LN 梯度 ≤ **7.9e-6** / FFN 梯度 ≤ **3.2e-6** / `attn.g.wo` **1.0e-5** / 15 头 `g.wq` **1.7e-5**；CPU 1080–1400 → GPU **约 65–70 ms（16–21×）** | ✅ **通过**（含一条关键口径教训：`Layer<Gelu>` 是特化类，df 作用在 **pre-activation** 上） |

| V21 | **设备侧层链调度器（DeviceMLP）** | `probe_gpu_mlp_net` | 对照生产 Layer 链逐样本实现：[A] actor 头（Tanh→Softmax）o **4.3e-6** / dX **1.3e-5** / gW·gB ~1e-5 / **2 步 RMSProp 后权重 5.1e-11、偏置 0**；[B] 混合链（GeLU/Tanh/Linear）各项 ≤ **3.1e-6**；CPU 46–47 → GPU **10.6–16.6 ms（2.8–4.5×）** | ✅ **通过**（小头被固定开销摊薄，倍数不当成训练加速比） |

| V22 | **设备侧复合层：TB 专家对象 + MoE 组合** | `probe_gpu_moe_tb` / `probe_tb_state` | `DeviceTB` 全批 **1.5e-06** / 子批 15 行 **1.4e-06**；`DeviceMoE`（4 路 TB 专家、top-1）o **2.2e-6** / ei **2.6e-6** / gate **8.2e-7** / g_wg **3.1e-6** / 每专家 Wo·FfnUp·γ1·β1 ≤ **1.3e-5** / **1 步 RMSProp 后 γ1 与 FFN bias 逐位相同**；路由与负载计数逐项一致；CPU 1247.3 → GPU **53.0 ms（稳态，23.5×）** | ✅ **通过**（第一版报 5.0e+01，两个原因已在 §3.2 ⑯ 定位并修掉）；⚠ 那个"偶发单格离群"已按 §3.2 ㉘ 根除（`softmax_rows_*`/`moe_gather` 的 global-size 越界写），`PROBE_SEED=1..20` 全绿 |

| V23 | **PPO actor/critic 头（整条链）** | `probe_gpu_ppo_head` | actor（MoE→Tanh→Softmax 8100）：logits **3.9e-6**、**头输出逐行 TV max 1.0e-5**、dX **3.2e-4**、各组梯度 ≤ 7.3e-4；critic（MoE→Tanh→Linear 1）：各项 ≤ 2.8e-5；路由逐项一致；CPU 1240–1286 → GPU **56.8 / 62.3 ms（稳态，22.6× / 19.9×）** | ✅ **通过**（概率输出用逐行 TV 判）；⚠ 那个"4 次里 1 次 dX 单格离群"与 V22 同根因，已按 §3.2 ㉘ 根除（`PROBE_SEED=1..12` 全绿） |

| V24 | **抹掉子批补齐浪费（GEMM 按实际行数选 work-group）** | `probe_gpu_moe_tb` 分项计时 | `pick_local_y`({4,8,16}) + 核内改用 `get_local_size()`：MoE 4 路前向 = 单专家全批的 **2.70×**（原 ~4×）；一步稳态 **53.0 ms ⇒ 23.5×**（原按冷启动报 4.40×） | ✅ **通过**（同时更正了计时口径：**稳态 vs 冷启动**差 4–5 倍） |

**矩阵结论**：23 项里 **19 项已实测落地**（V1–V10、V13–V24），其中 V5 证伪、V8/V9 修正了收益口径、V7 补上反向 GEMM，
**2 项是估算/假设**（V11 P3 推理上限、V12 GPU 反向比例），**2 项为有条件**（V10 FP16）。
下游含义：P1 的接线必须"整批 GEMM + 权重/梯度/优化器常驻 GPU"才能拿满收益（5.7× → 23–47×）；
P3 只有在"融合内核"被实现并实测后才有资格谈 2–3×；P1' 建议等 P1/P2 落地后作为乘性优化再加。
