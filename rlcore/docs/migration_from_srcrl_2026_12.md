# chinesechess/src/rl → rlcore 迁移方案再评估（2026-12）

> 需求口径（用户）：**把 GPU、SIMD 的优化迁移过来**；算法实现要**层次化**——
> PPO 等 RL 算法一个类、Transformer/MLP/conv 一个类、计算图 Net 一个类、
> Linear/LayerNorm/Concat/MHA/conv2d 等基础组件一个类、激活函数一类（含本体与一阶微分）、
> 损失与优化器也一类；有变体就新增/扩展类。目标是**可任意组装、便于维护**。
> 目标架构与硬性契约见 `architecture.md`（`AGENTS.md` 规则 9 的展开）。
> 目录骨架参考 `E:\home\github\MetaNN`：`data / data_copy / evaluate / facilities /
> operation / layers / policies / model` 分区，`operation/` 与 `layers/` 用同一套
> （math/nn/tensor/conv/moe/recurrent/composite）子树 —— 即本文件 P1–P5 迁移完成后
> 代码应当落到的位置。

---

## 0. 结论先行

| 问题 | 结论 |
|---|---|
| GPU 能不能整体搬 | **能，且风险最低** —— `gpu/` 9 个文件 5 401 行**自包含**（只 include 自身头文件与 `<std*>`；`RL::` 只出现在 4 处注释里，无类型依赖）。可直接平移到 `rlcore/src/backends/gpu` |
| SIMD 能不能整体搬 | **能** —— `simd/avx2func.hpp` + `sse2func.hpp` 是纯 intrinsics；唯一的耦合是 `simd_ops.hpp` 引 `alignallocator.hpp`（`RL::isAlignedTo` / 对齐分配），随 L1 一起搬即可 |
| 但能不能"先搬内核、不动 Tensor" | **不能** —— 两者都要宿主张量类型。`rlcore` 目前有一套自己的 `nn_tensor`，`src/rl` 有另一套 `tensor.hpp`（1 677 行、含分派）。**先统一张量，后端才有家** |
| 算法能不能一步到位搬进 rlcore | **不建议** —— `ppo.h` 1 953 + `ppo.cpp` 2 782 行，动作维度（`8100`，44 处 / 12 文件）与合法性掩码（105 处 / 7 文件）仍硬编码，需先把 `ActionSpace` 抽象出来 |
| 建议节奏 | P1 后端（simd+gpu）→ P2 张量统一 → P3 组件类化（优化器/损失）→ P4 骨干 + Net 组装 → P5 算法与动作空间抽象。**每一步默认路径逐位不变** |

---

## 1. 现状测绘（2026-12 实测）

| 对象 | 规模 | 备注 |
|---|---|---|
| `chinesechess/src/rl` 合计 | **81 文件 / 36 995 行** | 生产 RL 内核 + 组件 + 骨干 + 算法 + 后端 |
| ├ `gpu/` | 9 文件 / 5 401 行 | OpenCL，运行期 `LoadLibrary`/`dlopen` 加载，**无 SDK 依赖** |
| ├ `simd/` | 2 文件 / 3 485 行 | AVX2 + SSE2 内核 |
| ├ `tensor.hpp` + `simd_ops.hpp` | 1 677 + 758 行 | 张量与分派 |
| ├ `layer.h` / `concat.hpp` / `attention.hpp` / `conv2d.hpp` | 1 019 / 1 184 / 1 047 / 569 | 组件类 |
| ├ 骨干：`seq_transformer` / `transformer` / `conv_resnet` / `shared_trunk` / `token_moe` / `sparse_moe` / `moe` / `expert` | 2 070 / 417 / 573 / 834 / 925 / 982 / 305 / 254 | 组合层 |
| ├ 算法：`ppo.h`+`ppo.cpp` / `sac` / `dqn` / `bc` / `dp*`·`mpg`·`convpg` | 4 735 / 785 / 435 / 255 / 约 700 | 算法类 |
| └ `optimize.h` / `loss.h` / `activate.h` | 153 / 65 / 199 | **优化器是自由函数**；损失与激活已是类 |
| `rlcore/src` 合计 | 13 文件 / 4 230 行 | `nn_tensor` / `nn_simd` / `nn_layers` / `nn_net` + `mcts` + `selfplay` + `ienv` |

**耦合实测（决定迁移难度）**

| 检查 | 结果 | 含义 |
|---|---|---|
| Qt 依赖（`QString`/`QDir`/`qInfo`/`QFile`） | **0 命中** | RL 层本来就是纯 C++，可整体脱离 Qt |
| `#include "../`（引游戏头） | **0 命中** | 没有直接越过 RL 边界 |
| 游戏类型引用（`Board`/`xiangqi`/`Stone`） | 15 处 | 少量泄漏，集中在算法/编码边界 |
| 动作维度 `8100` | **44 处 / 12 文件** | 迁移前必须参数化 |
| 合法性掩码 `legalIdx`/`legalMoves`/`isInCheck` | **105 处 / 7 文件** | 需 `ActionSpace` + mask 入参化 |
| `gpu/` 对 `RL::` 类型依赖 | 0（仅 4 处注释提及） | **可独立平移** |
| `simd/` 外部依赖 | 1（`alignallocator.hpp`） | 随张量层搬 |
| `optimize.h` | 8 个 `inline void`（SGD/SGDM/Adagrad/AdaDelta/RMSProp/Adam/…） | 需类化 |

---

## 2. 逐层可行性

### 2.1 L0 后端（SIMD / GPU）—— 先搬，风险最低
- **SIMD**：`simd_ops.hpp` 是"分派 + 内核"的组合体（758 行），依赖 `alignallocator` 与
  `RL::Tensor` 的步长约定。拆成 `backends/simd/{dispatch,avx2,sse2}`，`alignallocator` 并入
  L1 的 allocator。
- **GPU**：`backend.hpp` 对外给的是"设备缓冲句柄 + 自由算子"（`gemm`/`gemv`/`attention`/
  `softmax`/`rmsprop` …），只看 float* 与形状 ⇒ **按现在的位置整体搬到
  `rlcore/src/backends/gpu` 即可**，连 `opencl_dyn.hpp` 一起。
- 验收：一份**逐位对拍**（GEMM/GEMV/tanh/gelu/softmax 的 f 与 df，标量 vs AVX2 vs GPU），
  与迁移前同一二进制读数一致（AGENTS 规则 3：同轮内比较）。

### 2.2 L1 张量 —— 必须先统一，否则上面无处落脚
- 现状是**两套并存**：`chinesechess/src/rl/tensor.hpp`（生产用，带 SIMD/GPU 分派、fp16/Q8、
  `MatMul::kikj/ikjk` 等 40+ 形状的最优核）与 `rlcore/src/nn/nn_tensor.*`（clean-room 简化版）。
- 建议：**以 `tensor.hpp` 为基底**迁进 `rlcore/src/tensor/`，`nn_*` 逐步降级为薄封装或退役
  （它现在支撑 `rlcore` 自己的 4 个单测与 `intlchess`，不能直接删）。
- 风险：`tensor.hpp` 的 ABI 假设（步长、对齐、`#deps` 头文件依赖）被大量代码隐式依赖；
  迁移后必须跑既有 42 项 ctest 兜底。

### 2.3 L2 组件 —— 结构基本已达标，主要是"位置"与"接口统一"
- 已具备：`iLayer`/`iFcLayer` 抽象、`Layer<Fn>` 模板、`LayerNorm`/`RMSNorm`/`TanhNorm`、
  `Concat`/`ScaledConcat`、`Attention`/`MultiHeadAttention`、`Conv2d`/池化、激活 struct 带 `f`/`df`。
- 待补（用户口径的"层次化"缺口）：
  1. `optimize.h` 的自由函数 → `iOptimizer` 类（状态放对象里）；
  2. 算法类里的内联损失（PPO 裁剪、KL、MoE 均衡）→ Loss 类；
  3. 组件接口从"模板 + 具体签名"收敛为"类 + 统一 forward/backward/param"，
     让 `Net` 能按描述装配。

### 2.4 L3 骨干 + Net
- 骨干已是类（`SeqTransformerExpert`/`ConvResNet`/`SharedTrunk`/`TokenMoe`…），但**装配是手写**的
  （`net.hpp` 819 行里逐层 new）。
- 目标：`Net` = 组装器（按层描述表建图、参数注册、前反向编排、存盘），骨干类只声明结构。

### 2.5 L4 算法 + 动作空间 —— 最后一刀，且必须参数化
- 算法类已存在（PPO/SAC/DQN/DPG/DDPG/DRPG/MPG/ConvPG），但 `ppo.h/.cpp` 承担了
  网络构造、损失、编排、日志、以及"动作 8100 + 合法列掩码"的口径知识。
- 迁移顺序：`ActionSpace` 抽象（动作维度 / 合法掩码 / 双射映射）→ 算法类只吃
  `(stateEnc, actionSpace, net, loss, optimizer)` → 游戏侧只提供 `ActionSpace` 实现。

---

## 3. 分阶段计划与验收

| 阶段 | 内容 | 验收（必须可复跑） | 预估 |
|---|---|---|---|
| **P0** | 目录/命名：`rlcommon` → `rlcore`、建 `rlcore/docs`、写契约与规则 | 构建 + 既有 42 项 ctest 全绿 | 本轮完成 |
| **P1** | 迁 L0：`backends/simd` + `backends/gpu` + `allocator` | 逐位对拍（标量 vs AVX2 vs GPU）；`probe_*` 读数与迁移前同轮一致 | 1–2 轮 |
| **P1-gpu** ✅ | **GPU 后端已迁**（2026-12 T3）：`gpu/` 9 文件 5.4 k 行 → `rlcore/src/backends/gpu`（`rlcore::gpu`），象棋侧 `rl/gpu/*.hpp` 兼容 shim 保持 `RL::gpu` 调用点零改动；配套 `data_copy/device_buffer` + `Tensor::to(Device)` / `deviceHandle()` | `test_rlcore_device` 5851 断言 0 失败（真机往返逐位相同）；`probe_gpu_softmax` PASS；chinesechess ctest 42 项不变 | ✅ 完成 |
| **P1-simd** ✅ | 迁 `simd/`（avx2func + sse2func + dispatch）与 `alignallocator` | **已完成 (2026-12)**：`simd/*.hpp` → `rlcore/src/backends/simd/`，`simd_ops.hpp` → 同目录，`alignallocator.hpp` → `rlcore/src/data/align_allocator.h`；象棋侧 `rl/simd/*.hpp` / `rl/simd_ops.hpp` / `rl/alignallocator.hpp` 均为转发 shim（命名空间保留 `RL::simdops`，随 T2 统一）。验收：`probe_matmul64_bitexact` 40+ 形状逐位相同 + 全量构建 | ✅ 完成 |
| **P2** | 迁 L1：统一 `Tensor`（含 fp16/Q8 内核与 `MatMul` 三个内核） | 42 项 ctest + `probe_matmul64_bitexact` 逐位相同 | 2–3 轮 |
| **P3** | L2 组件类化：`iOptimizer` / Loss 类 / 组件接口收敛 | 每类一个有限差分单测；默认路径逐位不变 | 2–3 轮 |
| **P4** | L3 骨干 + `Net` 组装器；消灭硬编码维度 | 骨干参数数与迁移前逐位相同；`test_ppo_backbone`/`test_transformer` 全绿 | 2–3 轮 |
| **P5** | L4 算法 + `ActionSpace` 抽象落地；chinesechess 改接线 | 42 项 ctest + 关键读数（每模拟耗时 / 参数量）不劣化 | 3–5 轮 |
| **T4** ✅ | 旧 `Tensor_` 弃用；张量只剩一个 `RL::Tensor` | **已完成 (2026-12, 用户口径)**：v1（`tensor_v1.hpp`，2 000 行值语义 + MM 内核 + codec）**删除**；新张量命名还原为 `RL::Tensor` / `RL::Shape` / `RL::Stride` / `RL::Storage` / `RL::Block`，rlcore 全部命名空间统一到 `RL`（旧调用点靠 `namespace rlcore = RL;` 别名）。**代价（已确认）**：`chinesechess` 的 `rl/` 层目前编译不过 —— 86 处 `Tensor_` 与全家调用点要换成新 API，属 chess 侧重接（T2 之后）。rlcore 自身 ctest 6/6 通过 | ✅ 完成（rlcore） |

**做法纪律**：一次一项、逐项编译、默认路径逐位不变、没有读数不算完成（仓库既有约定）。

---

## 4. 风险与对策

| 风险 | 证据 | 对策 |
|---|---|---|
| 迁移期间两套代码漂移 | 已存在两套 Tensor/层体系 | `chinesechess/src/rl` 保留为**转发 shim**（`#include` 到 rlcore），不做"一次性大改" |
| 逐位不一致 | `matMul64`/`kikj`/`ikjk` 的舍入顺序、fp16/Q8 内核 | P1/P2 强制"逐位对拍 + 同轮读数"；`probe_*_bitexact` 作闸门 |
| 模板膨胀拖慢编译 | `seq_transformer.hpp` 2 070 行全是模板 | 组件接口先值类化（消模板），再组装 |
| 动作维度耦合深 | `8100` 44 处 | P5 前先做 `ActionSpace` 抽象；`src/rl` 内先只允许"一处常量" |
| `rlcore` 现有用户（intlchess/象棋 env）被打破 | `intlchess` 直接链 `rlcore` | 兼容层 + 两个工程各自构建验证（intlchess 独立 CMake） |

---

## 5. 已拍板的 3 项决策（2026-12，用户确认）

| 决策项 | 结论 | 对方案的影响 |
|---|---|---|
| **张量基底** | **以 `src/rl/tensor.hpp` 为唯一实现，`nn_*` 逐步退役** | P2 把 `tensor.hpp`（含 SIMD/GPU 分派、fp16/Q8、`MatMul` 三内核）迁进 `rlcore/data`；`nn_tensor` 降级为薄封装保 `intlchess` 现有单测，随后删除。**P2 验收加一条**：`rlcore` 内 `nn_*` 仅剩封装壳（不含独立实现） |
| **命名空间** | **统一 `rlcore::`**（`rlcore::nn` → 并入新分层） | 迁移时把 `RL::` 批量改为 `rlcore::`；对拍/回归不变（只改名不改语义），改完按既有 42 项 ctest 收口 |
| **`src/rl` 归宿** | **保留为"象棋适配 + 转发 shim"** | 迁移完成后 `chinesechess/src/rl` 只留：编码器、`ActionSpace`、奖励与接线；其余实现以转发头（`#include` 到 rlcore）形式过渡，最后删实现体。**不做一次性删除**，避免砸既有 ctest |

> 由此 P5 的收尾定义改为：`src/rl` 内不再有张量/层/算法实现体，只剩转发头 + 象棋适配；
> 这也是"默认路径逐位不变"能在迁移期持续成立的前提。

---

## 6. 明确不做

- 不把象棋规则、编码器、GUI 接线搬进 `rlcore`（它们留在 `chinesechess/`）。
- 不在迁移的同时改算法语义（一次一项）。
- 不为了"整齐"重命名既有生产内核的对外 API（先搬家、后收敛接口）。
