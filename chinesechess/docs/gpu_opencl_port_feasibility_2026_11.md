# GPU（OpenCL）加速的可行性评估 —— 移植 FluidX3D 的方法到 chess tensor 计算

> 配套的可执行建议清单（P0–P3 优先级、执行顺序、验收口径）见
> `chinesechess/docs/gpu_acceleration_recommendations_2026_11.md`；本文件是它的**证据来源/细节展开**。
> 2026-11 已按 P2 落地基础件（`src/rl/gpu/opencl_dyn.hpp`、`src/rl/gpu/backend.hpp/.cpp`、
> `test/test_gpu_main.cpp`），实测读数见建议清单 §3.1。

> 评估日期：2026-11。评估对象：
> * `E:\home\github\FluidX3D`（v3.x，C++17 + OpenCL 1.2–3.0 的 LBM 求解器）
> * 本工程 `src/rl/`（纯 C++/AVX2 张量库 + 十几个层类型 + 多个 agent 的骨干）
>
> 本机的实测读数来自 `.r1build/gpu_probe/gpu_probe.cpp`（2026-11 新增的探针，见 §4 复现命令；
> `.r1build/` 在 .gitignore 里，是临时产物目录）。所有数字都标了出处：**probe = 本次探针实测**、
> **仓库文档 = `chinesechess/docs/` 或 README 里的实测读数**、**估算 = 由两者的算术推出来的**。
> 按本仓库纪律（`../../rlcore/docs/seq_transformer_design.md` §8.4）：**跨机读数不可比**，这里是同一台机
> （i5-10400F + RTX 4060，Win10 x64）同轮测的；量级结论可以引用，具体数字不要搬去别处。

---

## 0. 结论（TL;DR）

1. **"把 FluidX3D 的 OpenCL 加速方法移植到 tensor 计算"：方法学与基础设施可以移植，内核本体不可移植。**
   FluidX3D 的 kernel 是"每个格点一个 work-item 的流-碰撞 stencil"，与本工程的 GEMV/GEMM/
   attention/MoE 路由不是同一类问题；把 `stream_collide` 之类的代码搬过来没有意义。
   但它有 6 条**与问题无关的工程方法**，其中 4 条对本工程直接有效（见 §5）。

2. **收益高度依赖路径，而且是"训练路径有肉、推理路径只有骨头"**（本机实测 + 仓库读数推算）：

   | 路径 | 现状（仓库读数） | GPU 化后（估） | 倍数 | 判定 |
   |---|---|---|---|---|
   | **后台训练批**（BC/PPO learnBatch=64，TB 专家） | **1.374 s / 更新**（TB vs MLP 0.050 s，`docs`） | 30–80 ms | **20–45×** | ✅ **优先做**（实测 64×1710×1710 GEMM：CPU 60 ms → GPU 0.43 ms） |
   | 后台训练批（seq/MLP 专家） | 0.050 s / 更新 | 5–20 ms | 5–10× | ⚠ 收益中等，工作量同 TB |
   | **MCTS 单样本推理（TB 专家）** | 11 ms/模拟（17.6 s / 1600） | ~4–5 ms/模拟 | **~2–2.5×** | ⚠ 必须"整网融合内核"，否则被 launch 开销吃掉 |
   | MCTS 单样本推理（seq / conv / MLP 专家） | 3.71 / 2.51 / 0.24 ms/模拟 | 不降或微降 | ≤1.3×（树操作封顶） | ❌ 不值得做 |

3. **推荐的第一刀：只做"训练路径 + FC/GEMM 形状"的 GPU 后端**（Phase 1–2，约 4–7 周），
   把后台训练/BC 的吞吐提高一个量级；推理路径保持 CPU 参考后端不动。TB 骨干的 MCTS 推理
   若要再进一步，必须先做"整网融合内核"（Phase 3），且预期上限只有 2–3×。

4. **硬约束**：本仓库的验收纪律是"逐位相同"与成对 A/B（`test_bc` 逐行 0 差异、
   `test_transformer` FNV 指纹、`chinesechess/docs/tensor_optimization_plan.md` Part 6 台账）。GPU 浮点
   加法顺序不同 ⇒ **永远做不到逐位相同**，所以 GPU 必须是一个**可选、可回退、带容差等价测试**
   的构建开关（照 `CHESS_ENABLE_AVX2` 的先例），不能替换默认路径。

---

## 1. 评估对象与依据

### 1.1 FluidX3D 侧（只读，不修改）

| 文件 | 内容 | 与本评估的关系 |
|---|---|---|
| `src/opencl.hpp` | OpenCL-Wrapper：`Device_Info`（设备能力探测）、`Device`（Context/Program/Queue）、`Memory<T>`（主机/设备镜像、零拷贝）、`Kernel`（NDRange 封装） | **可移植的基础设施本体**（§5.1） |
| `src/kernel.cpp` | 全部 OpenCL C 内核，以**一个字符串**程序在运行时编译；宏 `#ifdef` 特化扩展 | 方法学样本（融合内核、SoA、halo） |
| `src/kernel.hpp` / `src/defines.hpp` | 编译期开关（velocity set / FP16S/FP16C / 扩展）、`fpxx` 类型选择 | FP16 存储压缩的先例（§2.4） |
| `src/lbm.cpp` / `src/lbm.hpp` | 每时间步 1–2 个 kernel 的调度、事件/屏障、多 GPU 域分解（halo 交换走 PCIe） | 调度与内存驻留策略的先例 |
| `src/makefile` / `make.sh` | 无外部依赖的构建方式 | 本工程 CMake 可对标 |

### 1.2 chess 侧

| 文件 | 内容 |
|---|---|
| `src/rl/tensor.hpp` | `Tensor_` + `MM` 四内核（`ikkj/kikj/ikjk/kijk`，全部"累加"语义）+ 统计/序列化 |
| `src/rl/simd_ops.hpp` + `src/rl/simd/{sse2,avx2}func.hpp` | 逐元素/归约/GEMM 的 SIMD 分派层 |
| `src/rl/layer.h`、`conv2d.hpp`、`attention.hpp`、`transformer.hpp`、`seq_transformer.hpp`、`sparse_moe.hpp`、`token_moe.hpp`、`shared_trunk.hpp` | 层族（`ilayer.h` 里 **16 个 LAYER_ 类型**） |
| `src/rl/ppo.h`、`ppo.cpp`、`sac.cpp`、`dqn.cpp`、`bcrun.hpp`、`ppo_selfplay_mt.hpp` | 骨干定义、学习循环、批大小 |
| `chinesechess/docs/` | 已有实测口径（`test_grad` 的 ns/MAC、各 agent 每模拟耗时、启动时间） |

---

## 2. FluidX3D 的 OpenCL 方法拆解（"它凭什么快"）

### 2.1 运行时"单字符串"编译 + 宏特化 + vendor patch

* 所有 kernel 拼成**一个 OpenCL C 字符串**，`Device` 构造时一次性 `clBuildProgram`
  （`opencl.hpp:328-352`），编译选项带 `-cl-mad-enable -cl-finite-math-only -cl-no-signed-zeros`。
* `enable_device_capabilities()`（`opencl.hpp:308-325`）在源码前注入**按设备打补丁**的宏：
  Nvidia 缺 `cl_khr_fp16` 报告时补 `#define cl_khr_fp16`、老 GPU 把 `fma` 换成 `a*b+c`、
  注入 `cl_amd_compute_capability` / `cl_nv_compute_capability` 供内核内联 PTX 用、`dp4a` 假报告修正。
* 编译期开关（`defines.hpp`：D2Q9/D3Q15/D3Q19/D3Q27、SRT/TRT、FP16S/FP16C、各扩展）靠
  `#ifdef` 在字符串里生效 —— **同一份 C++ 代码，不同的 kernel 源码**。

**移植含义**：本工程的每个网/骨干形状固定，可以照这个模式在 `Net::build()` 时**生成**
（不是手写全部）OpenCL C 源码：把 (T, D, heads, dff, 层序列) 作为模板参数注入，运行时编译一次。
FluidX3D 证明这条路可行；代价是**编译时间**（见 §4：本机 200–700 ms 冷启动、7 ms 命中驱动缓存）。

### 2.2 Device / Memory / Kernel 封装（本工程最该照抄的部分）

* `Memory<T>`（`opencl.hpp:362-634`）：主机缓冲 + 设备缓冲**成对存在**，`enqueue_read/write_to_device`
  偏移/区间读写、2D/3D 切片；CPU/iGPU 上自动 `CL_MEM_USE_HOST_PTR` **零拷贝**（主机与设备
  融合成一块内存，没有 PCIe 往返）；主机缓冲按 64 B（CPU enqueue）或 4096 B（零拷贝）对齐；
  设备显存用量**自记账**（`memory_used`，超限直接报错）。
* `Kernel`（`opencl.hpp:636-711`）：变参模板 `set_parameters` 绑定参数；`set_ranges(N, workgroup)`
  把 global range 向上取整到 workgroup 整数倍（`((N+w-1)/w)*w`）；`enqueue_run` 只入队、
  `run` 入队后 flush —— 这正是"多 kernel 一条队列、事件依赖"的写法。
* `Device_Info`（`opencl.hpp:92-207`）：**每个厂商的核数/频率/显存报告都有修正**，并估算 TFLOPS，
  这套"先探测再选设备"的做法可以整段照抄（本机实测它报告 RTX 4060 为 24 CUs @ 2460 MHz，
  与我们探针一致）。
* `WORKGROUP_SIZE 64`（`opencl.hpp:3`）：AMD GPU 的 warp=wavefront 需要 64 才是整批；
  Nvidia 上 32 的倍数即可 —— 这也是本工程需要做**按厂商调 workgroup** 的依据。

### 2.3 融合内核 + SoA/halo 内存布局（"一个时间步 = 一个 kernel"）

* `stream_collide`（`kernel.cpp:1491-1695`）：**每格点一个 work-item**，把邻居 DDF 读进来做
  碰撞、再把结果写回相邻格点（`load_f`/`store_f`，`kernel.cpp:861` 附近注明 **SoA ">2x faster on GPUs"**）。
* 网格四周加 halo 层、邻居下标预计算（`def_N`、`is_halo`、`neighbors()`）；
  整步只发**一次** `enqueueNDRangeKernel` —— launch 开销被巨大的 grid 摊薄到可忽略。
* 内存布局按**方向优先的 SoA**（`f0..f18` 拆成 19 个数组）—— 这恰好也是 GPU 上随机访问少的布局。

**移植含义**：这就是本工程推理路径最需要的东西 ——"**整网一个 kernel**"（或每个 block 一个
kernel），把 batch=1 时几十次 kernel 启动（每次 ~10–16 µs，见 §4）压到个位数。

### 2.4 FP16S / FP16C 存储压缩（2× 带宽、2× 显存，运算仍在 FP32）

* `defines.hpp:71-75`：`#define fpxx ushort`（FP16S 用范围平移的 IEEE half 存 DDF，
  硬件转换）、FP16C 是自定义格式（软件转换，更准）。
* 效果（README 表格，RTX 4060 行）：**1614 MLUPS (FP32) → 3052 MLUPS (FP16S)**，即 91%→86%
  带宽利用率下的 1.9× 提速。**这本质上是"把数据搬一半"，不是"算快一倍"。**

**移植含义**：本工程的瓶颈之一就是权重带宽（TB 专家 52 MB/前向，E=4 top-1 时每模拟只跑 1 个专家）。
权重存为 half、kernel 里 `vload_half` 转 float 再 FMA —— 与 FluidX3D 的 FP16S 是同一个套路，
且**对 CPU 也适用**（`__fp16`/`half` 存储 + FP32 运算），不依赖 OpenCL。

### 2.5 多 GPU 域分解

* `lbm.cpp` 的 `transfer_*` kernel：每域加 halo，步间只交换**边界薄层**（走 PCIe）。
  对 compute-bound 的 LBM 是合理的；对本工程的小网络没有对应物（模型并行不划算），跳过。

### 2.6 FluidX3D 自己的性能数字（RTX 4060 这一行，README）

| 项目 | 值 |
|---|---|
| FP32 TFlops/s | 15.11 |
| 带宽 GB/s | 272 |
| FP32/FP32 MLUPS | 1614（91% 带宽利用率） |
| FP32/FP16S MLUPS | 3052（86%） |

解读：**FluidX3D 的快，快在"带宽打满"** —— 每 cell 一次读写、无冗余、无 launch 开销。
本工程的小张量不可能带宽打满（权重才几百 KB~几十 MB），所以"照搬 FluidX3D 的优化节奏"时，
**能移植的是它的工程骨架**（内核生成、缓冲管理、融合、FP16 存储、按厂商调参），
**不能移植的是它的"带宽就是一切"的取舍**。

---

## 3. 当前 tensor 计算的画像

### 3.1 四个 MM 内核 = 两种访问模式

* `MM::ikkj`：`z(i,j) += Σ_k x1(i,k)·x2(k,j)` —— 前向 FC（`o = w·x`），另有列向量快路径 `gemv_ikkj`。
* `MM::kikj`：`z(i,j) += Σ_k x1(k,i)·x2(k,j)` —— 反向 GEMV（`ei = wᵀ·e`）。
* `MM::ikjk`：`z(i,j) += Σ_k x1(i,k)·x2(j,k)` —— 外积 / 免转置的批量前向（`mm_ikjk`）。
* `MM::kijk`：`z(k,c) += Σ_k x1(k,r)^T·x2(c,r)^T` —— 免转置的批量反向。

全部**累加语义**（梯度累加依赖它，`tensor.hpp:1720` 附近有专门说明），实现为"行主序 float 数组 + 手写 stride"。
`simd_ops.hpp` 在 `contiguous2d` + 维度 ≥ 8 时派发 AVX2 内核，否则标量回退 —— 这是个很干净的分派层，
**GPU 后端可以照抄它的结构**（判据 → 派发 → 兜底）。

### 3.2 工作负载规模（仓库实测）

| 量 | 值 | 出处 |
|---|---|---|
| seq 专家前向 | 9.67 M MAC（T=90, D=64, H=4, dff=192） | `../../rlcore/docs/seq_transformer_design.md` §5.1 |
| conv 专家前向 | 3.97 M MAC（19ch×10×9） | `chinesechess/docs/conv_resnet_agent_2026_10.md` |
| TB 专家前向 | 13.3 M MAC（d_model=1710, heads=15, dff=360） | `ppo.h` 头部注释 |
| MLP 专家前向 | 2.92 M MAC | `ppo.h` 头部注释 |
| 每个 MCTS 模拟 | TB 11 ms / seq 3.71 ms / conv 2.51 ms / MLP 0.15–0.25 ms | README 每 agent 表 |
| 单次 BC 更新 | TB 1.374 s vs MLP 0.050 s（batch=64） | `ppo.h` 头部注释 |
| CPU MM 吞吐 | `ikkj (90×360)` 0.100 ns/MAC、`kikj` 0.067 ns/MAC | 本机 `test_grad` 本次实跑 |
| 后台训练轮 | PG/DQN 秒级，SAC+AZ-MoE / DQN+AB 分钟级 | README §后台持续训练 |

### 3.3 负载分成两类（这是全部结论的支点）

* **A 类：batch=1 的顺序推理**（MCTS 每次模拟一次前向，1600 次/手）。小张量、**每次只有几十 µs
  的有用计算**，被层调度/内存分配/tree 操作包围。
* **B 类：batch=32–64 的训练**（BC `batch=64`、`PPO::learnFromReplay(batchSize)`、SAC learnBatch）。
  同一张网对一批样本做**真 GEMM**，FLOPs 大、单次调用值钱 —— GPU 的主场。

两类之外还有一个 B'：**共享 trunk/多专家**的批量前向（`seq_transformer` 的 `fcFwdBatch` 已经把
T=90 个 token 当批维做过，`token_moe` 有按专家 gather 的批量 GEMM）—— 说明"批"的脚手架**部分已在**。

### 3.4 硬纪律：逐位相同

`test_bc` 的"逐行 0 差异"、`test_transformer` 的 FNV 指纹、`chinesechess/docs/tensor_optimization_plan.md`
Part 6 的等价改写台账 —— 这些测试**按二进制逐字节比**。GPU 浮点加法顺序不同、`-cl-mad-enable`
会改舍入 ⇒ GPU 实现**不可能**通过它们。所以：

* GPU 路径必须默认关闭、可选开启（照 `CHESS_ENABLE_AVX2` 的 `try_run` 探测先例）；
* 验收口径改为"同一批样本上 CPU 与 GPU 的**梯度相对误差 ≤ 1e-5**"（FD 测试 `test_grad`
  已有 1e-4~1e-3 的口径可以对齐），并对"只走 CPU 的构建"保持全部逐位测试原样通过。

---

## 4. 本机实测（探针 `gpu_probe.cpp`）

探针做的事 = **FluidX3D 的 API 序列**（枚举平台 → 建 Context/Queue → 运行时编译 kernel 字符串 →
`Memory`/`Kernel` 式调用），用本工程**真实的张量形状**测四件事。机器：i5-10400F（6P+4E，单线程
RL 路径）+ RTX 4060 8 GB（驱动 617.14，OpenCL 3.0 CUDA）。

```
device: NVIDIA GeForce RTX 4060 (NVIDIA Corporation)
  OpenCL 3.0 CUDA | C=OpenCL C 1.2 | CUs=24 @ 2460 MHz | global=8187 MB | local=48 KB | max WG=1024
program build time: 200 ms（冷）/ 7.18 ms（命中 Nvidia shader 磁盘缓存）
write 11.66 MB host->device: 2047–2182 us/call = 5.4 GB/s（pageable，CL_MEM_COPY_HOST_PTR）
kernel launch (enqueue only): 10.4 us
kernel launch + finish      : 16.5–18.4 us
GEMV 1710x1710 rows（每调用+finish）: 112 us   [与 CPU double 参考逐位吻合]
GEMV 1710x1710 wg（每调用+finish） : 26.5–31 us（W 在 24 MB L2 里；冷态 ~43 us）
GEMV 360x1710（小 FC 形状）       : 32–44 us
GEMM 64x1710x1710（187M MAC, 374 MFLOP）:
  per-call+fence : 426 us = 878 GFLOP/s
  enqueue N, 1 fence: 440 us = 850 GFLOP/s
  max |gpu-cpu| = 0.000
CPU GEMV 1710x1710（单线程 float4）: 926 us
CPU GEMM 64x1710x1710（单线程 float4）: 60.4 ms = 6.2 GFLOP/s
```

**解读（这是本评估的核心证据）**：

| 事实 | 数 | 含义 |
|---|---|---|
| 单次 kernel 启动 + 同步 | **10–18 µs** | batch=1 推理里，**每个算子**最低消费 ~10 µs；一次前向几十个算子 ⇒ **0.3–0.6 ms 的纯启动开销**，必须靠融合把它压下去（= FluidX3D 的"单 kernel/步"）。 |
| 单次 GEMV 1710²（权重常驻） | **31 µs vs CPU 926 µs（~30×）** | 即使 batch=1，GPU 对**单个大 GEMV** 也已显著更快（权重常驻 L2/VRAM 时）。 |
| 批 GEMM 64×1710×1710 | **0.43 ms vs CPU 60 ms（~140×）**，且这只是**朴素 4×4 分块内核**（878 GFLOP/s ≈ 峰值的 5.8%） | 训练路径是 GPU 的绝对主场；用 cuBLAS/局部内存分块再快 3–7× 不奇怪。 |
| 主机→设备 11.66 MB | **2.0 ms = 5.4 GB/s**（pageable 拷贝） | 权重只在**启动时上传一次**还行（500 MB ≈ 0.1 s）；**任何"每步传激活"的设计都会死** ⇒ 激活必须常驻设备。 |
| 运行时编译 | 冷 200–700 ms，热 7 ms（驱动 shader cache） | 与 FluidX3D 一样"启动编译一次"，但本工程有 ~9 个 agent 的网 ⇒ 必须**按 shaped 源码缓存二进制**，否则启动变慢。 |

复现命令（`.r1build/gpu_probe/` 是临时目录，已在 .gitignore）：

```bat
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
cl /O2 /EHsc /std:c++17 /I "E:\home\github\FluidX3D\src\OpenCL\include" ^
   "E:\home\code\chess\.r1build\gpu_probe\gpu_probe.cpp" ^
   /link /LIBPATH:"E:\home\github\FluidX3D\src\OpenCL\lib" OpenCL.lib
gpu_probe.exe
```

⚠ 口径：本探针的 CPU 基线是**单线程、朴素 float4 循环**，比仓库自己的 `simd_ops` 内核略慢
（仓库 `test_grad` 同一形状是 0.10 ns/MAC ≈ 10 GFLOP/s，探针 6.2 GFLOP/s）⇒ 上表里
**CPU 的绝对耗时偏向保守**，倍数只应作量级参考。GPU 侧同理是**朴素内核**（无局部内存分块、
无 cuBLAS），真实可优化空间在 3–7× 量级。

---

## 5. 技术映射：逐项可移植性判定

| # | FluidX3D 技术 | 对 chess tensor 计算的适用性 | 预期收益 | 工作量 | 判定 |
|---|---|---|---|---|---|
| 1 | **OpenCL-Wrapper**（Device/Memory/Kernel/设备探测，`opencl.hpp`） | 完全通用；只需去掉 X11/GL 分支。本探针已用它同构的 API 序列跑通 | 基础设施 | 2–3 天（去依赖 + 接入 CMake） | ✅ 照抄 |
| 2 | **运行时源码生成 + 宏特化**（`kernel.cpp` 的结构） | 每张网形状固定 ⇒ 按 (T,D,heads,dff,层序) 生成 kernel 源码，一次编译 | 避免"手写几十个形状"的维护量 | 1–2 周（含二进制缓存 key） | ✅ 照抄 |
| 3 | **融合内核 / 一个时间步一个 kernel**（`stream_collide`） | batch=1 推理的**唯一出路**：整网/每 block 一个 kernel，把 10–18 µs/算子 的启动开销压到 2–5 次/前向 | 推理路径从"加不动"变成"能加 2–3×" | 3–5 周（按骨干分） | ⚠ 条件性 |
| 4 | **FP16 存储 + FP32 运算**（FP16S/FP16C） | 权重存 half：VRAM/带宽减半；**CPU 侧也能做**（与 OpenCL 无关） | TB 骨干 1.5–2×（带宽项） | 1–2 周（CPU 先做，GPU 顺手） | ✅ 独立可行 |
| 5 | **持久缓冲 + 事件队列 + 用量记账**（`Memory`/`enqueue_*`） | 激活/权重常驻设备；每模拟只回读几 KB（策略/值/梯度）——上表 5.4 GB/s 说明"不驻留就死" | 避免 PCIe 往返 | 含在 #1 | ✅ 照抄 |
| 6 | **多 GPU 域分解**（`transfer_*`） | 小网络没有对应物（模型并行不划算）；除非将来训大 MoE 且多卡 | — | — | ❌ 不适用 |
| 7 | LBM 流-碰撞内核本体 | stencil vs 稠密 GEMM/attention，问题类别不同 | — | — | ❌ 不搬 |
| 8 | 厂商补丁（Nvidia fp16/PTX、AMD wavefront=64） | 本机只有 Nvidia；跨厂商可移植性保留价值，但需实测 | 可移植 | 1–2 天 | ✅ 保留开关 |

**一句话**：FluidX3D 为 chess 提供的是"**怎样把一组小 kernel 组织成一个大 kernel + 常驻显存 +
按形状特化**"的模板（#1/#2/#3/#5），不是它的数学。

---

## 6. 边界分析（为什么说"推理路径只有骨头"）

### 6.1 训练路径（B 类）：实打实的 20–45×

* TB 一次 BC 更新 = 1.374 s：其中绝大部分是 FC+attention 的 GEMM 链（forward ~13.3 M MAC/样本
  + backward ~2×，batch 64 ⇒ 总 FLOPs ≈ 5 GFLOP 量级）。
* 本机实测单条 64×1710×1710 GEMM：CPU 60 ms → GPU 0.43 ms（≈140×，且 GPU 内核还很粗糙）。
* 风险大头**不在 GEMM**，在"把逐样本的 `learnBatch` 循环改成整批 GEMM"：`layer.h` 的所有层、
  `attention.hpp`、`sparse_moe.hpp` 的路由统计、优化器状态都要成批；这是**结构性改造**，
  不是加个后端开关。若只在 FC/MLP 骨干上做（BC 的 `bcrun` + `update()` 路径），范围可控。

### 6.2 推理路径（A 类）：三座墙

1. **启动开销墙**：10–18 µs/算子 × 几十个算子 = 0.3–0.6 ms/模拟 —— 与 seq 专家的整个前向
   （3.71 ms/sim 里大部分）同量级。**不融合就没戏**（这就是 #3 必须做的原因）。
2. **权重带宽墙**：TB 专家每模拟要读 ~50 MB 权重（E=4 top-1 只跑 1 个专家），272 GB/s ⇒ ~185 µs。
   L2 只有 24 MB（本机），一个 TB 专家的 52 MB 权重**装不进 L2**，只能吃 DRAM。
3. **树操作墙**：每模拟的 PUCT 选择、棋盘拷贝/走法生成、回放等都在 CPU 上，**GPU 加不了速**。
   实测读数支持这一点：conv 专家每模拟 2.51 ms 而单次前向只要 0.487 ms ⇒ **约 80% 是树开销**；
   seq 每模拟 3.71 ms 而 19.3 MFLOP 在 GPU 上不到 0.1 ms ⇒ 即使前向归零，每模拟也只降到 ~2 ms。
   所以 **seq/conv/MLP 的推理加速上限 ≤ 1.3×**（树封顶），不值得动。

### 6.3 那 TB 为什么还有 2–3×？

TB 前向占每模拟的 ~1/3（~3.59 ms / 11 ms），而它恰好是**大 GEMV**（1710² 量级）。
"权重常驻 + 融合内核"能把前向压到 0.5–1 ms，每模拟从 11 ms → 4–5 ms。
再想往上，只能"多叶并行"（virtual loss 批处理）—— 但**那会改变搜索语义**，
与 `test_match` 的"同种子逐位可复现"纪律直接冲突，属于 Phase 4 才该碰的东西。

---

## 7. 建议路线图（分阶段，附验收口径）

> 原则：**CPU 永远是参考后端**；GPU 是可选加速器；每一阶段先做"成对 A/B"再谈收益。
> 工作量按"一个熟悉本仓库的人、全职"估。

### Phase 0（1–2 天，本次已完成一半）

* 用探针在**真实形状**上确认：启动开销、GEMV/GEMM 加速比、上传带宽、编译时间（§4 已做）。
* 验收：把 §4 的数字补进本文件；确认 `OpenCL 3.0 CUDA` 平台可用（已完成，见探针）。

### Phase 1（3–5 周）：GPU 张量后端的最小集

* 移植 `opencl.hpp` 的 `Device/Memory/Kernel`（去 GL/X11 依赖，`CMakeLists` 加 `CHESS_ENABLE_OPENCL`
  的 `try_run` 探测，照 `CHESS_ENABLE_AVX2` 先例）。
* 实现 5 个内核：`gemv`（对应 `ikkj` 列向量路径）、`gemm_batch`（对应 `ikjk` 批量前向）、
  `transposed_gemv`（`kikj`）、`outer`（`ikjk` kdim=1）、`add/mul/softmax`。
* `Tensor` 加"设备驻留"镜像（可选 `device_buffer`），权重常驻显存，激活按层复用。
* 验收：对每个内核做**CPU vs GPU 容差等价**（相对误差 ≤ 1e-5，同一批样本），外加
  `test_grad` 的 FD 口径（1e-3）；`CHESS_ENABLE_OPENCL=OFF` 时**全部既有逐位测试不得有任何变化**。

### Phase 2（2–3 周）：训练路径批量化（**收益最大的一刀**）

* 先只改 `bcrun` 的 `update()` 与 `PPO::learnFromReplay` 的**TB/MLP/FC 骨干**：把逐样本
  forward/backward 换成整批 GEMM（`fcFwdBatch`/`fcBwdBatch` 已有 seq 版可参照，但要从
  `std::vector<float>` 张量搬到 GPU 缓冲）。
* **测量目标**：TB 的 BC 更新 1.374 s → ≤ 100 ms（保守 10×）；MLP/seq 骨干不退化。
* 验收：同一批样本上 CPU 参考实现的更新损失曲线与 GPU 的偏差 ≤ 1e-4；`bench_ppo_mt` 的
  吞吐（样本/秒）成对 A/B 报告；GUI"后台训练轮"时长不升反降。

### Phase 3（3–5 周，可选）：TB 骨干的融合推理内核

* 为 TB 专家生成"一个 kernel 一次前向"的 OpenCL C（沿 `stream_collide` 的融合思路：
  权重预打包成 SoA、每 workgroup 处理一个样本）。
* **测量目标**：TB 每模拟 11 ms → ≤ 5 ms（≥2×）；**必须证明**"不融合"的对照（逐算子 kernel）
  更慢，否则这条路线不成立。
* 验收：`test_match` 对 TB 的胜率读数与 CPU 版在统计上无差异（不做逐位承诺，明确写进报告）。

### Phase 4（不排期，仅记录）

* 多叶并行 / virtual-loss 批推理（改变搜索语义，需用户口径确认）；多 GPU；CUDA 后端。

**不做的**：seq/conv/MLP 的 MCTS 推理 GPU 化（树操作封顶，收益 ≤ 1.3×，见 §6.2）；
LBM 内核本体移植；多 GPU 域分解。

---

## 8. 风险清单

| 风险 | 后果 | 缓解 |
|---|---|---|
| 浮点顺序不同 ⇒ 逐位测试全红 | 本仓库最大的纪律冲突 | GPU 默认关；容差等价测试；CPU 参考后端常驻 |
| 20 个 agent / 16 种层的维护面 | "一个后端"拖成六个 | 只做 FC/GEMM 形状，其余显式拒绝（响亮失败） |
| 驱动/运行时依赖（本机是 Nvidia OpenCL 3.0 CUDA；AMD/Intel 未测） | 换机不可用 | 探测失败自动回退 CPU（`select_device` 照 FluidX3D 的 `get_devices` 写） |
| 每次改权重都要重新上传 0.5–1 GB | 训练轮变慢 | 增量上传：只传被优化器改过的层；或优化器在 GPU 侧执行 |
| 编译时间 ×9 个 agent | 启动变慢 | 二进制缓存（`clGetProgramInfo(CL_PROGRAM_BINARIES)` 存盘，key=形状+宏） |
| 长时间运行显存碎片 | 8 GB 被 1 GB 权重 + 激活占满 | `Memory` 的 `memory_used` 记账（FluidX3D 现成做法）+ 池化复用 |
| 许可：FluidX3D 是 **non-commercial**（LICENSE.md 第 2 条；第 1 条要求标注来源；第 4 条禁止"用其源码训练 AI 模型"） | 若工程商用/对外发布，**不能直接搬它的代码** | 本工程若为个人非商业用途可搬；稳妥做法是**重写同构的封装**（接口思想不构成侵权），并在文件头注明参考来源 |

---

## 9. 替代方案（如果目标只是"训练更快"）

1. **CUDA + cuBLAS（只做训练 GEMM）**：本机 RTX 4060、驱动 617.14 支持 CUDA 12；cuBLAS 的
   64×1710×1710 GEMM 预计 3–5 TFLOPS（本探针朴素内核 0.88 TFLOPS）⇒ 比 OpenCL 路线再快 3–6×。
   代价：丢便携性、丢"复用 FluidX3D 封装"这个理由。若项目只在本机跑，**这是更省力的实现载体**。
2. **只做 FP16 权重存储（CPU 侧）**：不动任何计算路径，把权重/优化器状态换成 half 存储
   （FP32 运算），TB 权重带宽减半、启动加载时间减半 —— 一周内可验证，且与 GPU 无关。
3. **CPU 侧批量化**：本仓库已有 `fcFwdBatch` 的批量 GEMM 路径（seq 骨干），把 BC/PPO 的
   逐样本更新也改成批量 GEMM（不入 GPU）—— 先量一遍 CPU 批量化的收益，很可能已省掉
   一半的 GPU 理由（类比 `token_moe` 的"按专家 gather + 批量 GEMM"那次改动）。

---

## 10. 许可约束（必须读）

* `E:\home\github\FluidX3D\LICENSE.md`：仅限**公共研究、教育、个人用途**；**禁止商用**；
  **禁止军用**；**禁止用其源码训练 AI 模型**；修改版需标注；发布衍生二进制需同时发布源码。
* 若本工程是个人非商业项目：可直接移植 `opencl.hpp`（保留版权声明与来源标注），
  但**不要**把 FluidX3D 源码喂给任何模型自动改写后声称原创。
* 若要商用：走 §9.1/§9.3 的"重写同构封装"路线（接口与模式是通用的，实现自己写）；
  若要找可商用许可的独立 OpenCL 封装，需自行核对候选仓库的许可证（本评估未核对，
  不要想当然照抄）。

---

## 11. 总结

* **能不能移植？** 能——但移植的是**方法学**（单源编译特化、缓冲封装、融合内核、FP16 存储、
  常驻显存），不是 FluidX3D 的 kernel；它的 LBM 代码对本工程没有价值。
* **值不值得？** 取决于路径：训练路径（batch 32–64）实测 **~140×** 的单 GEMM 加速，值得做；
  MCTS 推理只有 TB 骨干有 ~2–3× 空间且要靠融合内核硬啃；seq/conv/MLP 推理被树操作封顶（≤1.3×）。
* **怎么做？** Phase 1 迁封装 + 5 个张量内核 → Phase 2 训练批量化（先 BC/TB）→ 可选 Phase 3
  TB 融合推理。每阶段以成对 A/B 与容差等价验收，CPU 参考后端永远保留。
* **冒险点**：本仓库"逐位相同"的验证纪律与 GPU 浮点本质上冲突——这是**必须事先和用户确认
  口径**的第一件事，不是实现细节。
