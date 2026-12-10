# rlcore 分层架构与类契约（2026-12，参考 MetaNN 的组织方式）

> 这是 **rlcore 的目标架构与硬性契约**，也是 `AGENTS.md` 规则 9 的展开。
> 目录骨架参考 `E:\home\github\MetaNN`（C++17 模板 DL 框架）的组织方式，
> 但**只借组织与策略化分层，不照搬其模板元编程深度**（理由见 §4）。
> 迁移路线与可行性评估见同目录 `migration_from_srcrl_2026_12.md`。

---

## 0. 一句话目标（用户口径）

**可任意组装、便于维护。** GPU / SIMD 这类"内核级优化"收拢到 rlcore；
算法、骨干、组件、激活、损失、优化器**各自都有类实现**；实现细节不许糅在一起；
有变体就新增类或扩展类，而不是在同一条代码路径里堆分支。

---

## 1. 目录组织（骨架取自 MetaNN）

MetaNN 的分区是 `data / data_copy / evaluate / facilities / operation / layers / policies / model`，
外加一个 umbrella 头 `meta_nn.h`。rlcore 按同一思路组织：

```
rlcore/
├── include/rlcore/rlcore.h      # umbrella: 一个 include 拿到全部公开接口 (MetaNN: meta_nn.h)
├── data/                        # 数据表示 (只描述数据, 不做计算)
│   ├── shape.h                  #   Shape / Stride (std::array + rank; 超秩响亮失败) ✅ T1
│   ├── storage.h                #   Block / Storage (引用计数 + version + 32B 对齐分配) ✅ T1
│   ├── tensor.{h,cpp}           #   张量: shape / strides / storage / 视图 ✅ T1 (设计见 tensor_design_2026_12.md)
│   ├── tensor_codec.h           #   文本格式的底层件 (parseLine/crc32/base64)
│   ├── tensor_io.h              #   权重 save/load: v2(`shape|b64:<crc>:<b64>`) 无损 / v1 十进制兼容 ✅
│   └── facilities/              #   allocator(对齐) / category_tags / device_tags / traits
├── data_copy/                   # 拷贝路径: host<->device (MetaNN: data_copy/) ✅ T3
│   └── device_buffer.{h,cpp}    #   设备缓冲分配/释放/上传/回读 (OpenCL 运行期加载)
├── evaluate/                    # 惰性求值: eval_plan / eval_item / eval_group / eval_handle
│   │                            #   (MetaNN: evaluate/ —— 把"层图"编成计划再执行, buffer 复用)
├── operation/                   # 张量级算子 (前向 + 反向), 与 layers 同构子树
│   ├── math/                    #   add/multiply/exp/sigmoid/tanh/... (逐元素)
│   ├── tensor/                  #   dot/permute/reshape/slice/tile/...
│   ├── nn/                      #   softmax/relu/nll_loss/...
│   └── facilities/              #   operation_frame / organizer / tags / tail_calculator
├── backends/                    # ★ 应用户要求收拢进来的优化内核 (MetaNN 只有 CPU, 我们用 device tag)
│   ├── simd/                    #   avx2func / sse2func / simd_ops(dispatch) ✅ P1-simd
│   └── gpu/                     #   OpenCL 运行期加载: backend/block/mlp/ppo + opencl_dyn ✅ T3
│                                #   (namespace rlcore::gpu; 象棋侧 rl/gpu/*.hpp 是兼容 shim)
├── facilities/                  # 通用工具: traits / type_id / var_type_dict / cont_metafuns
├── policies/                    # 编译期策略标签 ✅ C2 (policies.h: 激活4/门控2/归约2/裁剪3)
├── evaluate/                    # ★ 执行计划 ✅ C1 (EvalPlan: 引用计数 + 槽复用, 只做布局不管数值)
├── layers/                      # ★ 组件类: 每个实现一个类, 与 operation/ 同构
│   ├── math/                    #   Act 类 (含 f 与 df): Sigmoid/Tanh/Relu/Gelu/Swish/Mish/Selu/Softplus/...
│   ├── nn/                      #   Linear / LayerNorm / RMSNorm / TanhNorm / Dropout / Softmax-head
│   ├── tensor/                  #   Concat / ScaledConcat / Attention / MultiHeadAttention / PositionalEncoder
│   ├── conv/                    #   Conv2d / MaxPool2d / AvgPool2d / ConvResNet 块
│   ├── moe/                     #   SparseMoE / TokenMoE / 专家池
│   ├── composite/               # ✅ 骨干组装: policy_value.h（MLP）+ seq_policy_value.h（Transformer/MoE）
│   └── recurrent/               # ✅ C9: GRU / LSTM / Mamba / SSM（单元 + 序列层 + BPTT）
├── model/                       # 参数与训练状态 (MetaNN: model/)
│   ├── param_initializer/       #   constant / uniform / gaussian / var_scale 初始化器
│   ├── weight_cont/             #   grad_collector / load_buffer / weight_buffer (存盘与载入)
│   └── optimizer/               #   ★ Optimizer 类: SGD/SGDM/Adagrad/AdaDelta/RMSProp/Adam/GradClip
├── loss/                        # ★ Loss 类 ✅ C2: MSE / Huber / CrossEntropy / SoftmaxCE / 熵 / KL
├── alg/                         # ★ 算法类: PPO / SAC(AZ) / DQN / PG 家族(DPG·DDPG·DRPG·MPG·ConvPG) / BC
├── search/                      # 游戏无关 PUCT 骨架 (已有)
├── env/                         # IEnv / IGameEnv (已有)
├── actions/                     # ★ ActionSpace 抽象: 动作维度 / 合法掩码 / 双射映射 (游戏侧实现)
├── docs/                        # 本目录
└── test/                        # 与各层一一对应的测试
```

**为什么 `operation/` 与 `layers/` 用同一套子树**（MetaNN 的关键做法）：
一个组件类必然对应一组算子（`Conv2d` ↔ `conv` 前向/反向；`MultiHeadAttention` ↔ `dot/softmax/permute`）。
目录同构 ⇒ 改一个组件时，算子与层在同样的位置各找得到，不会一个在 `nn/`、一个在 `math/`。

---

## 2. 分层：依赖只能自上而下

```
L5 应用接线   chinesechess / intlchess 各自的 ActionSpace / 编码器 / agent / GUI
──────────────────────────────────────────────────────────────
L4 算法与训练 alg/ (PPO/SAC/DQN/PG/BC) + loss/ + model/optimizer/ + env/ + search/
──────────────────────────────────────────────────────────────
L3 组合与骨干 layers/composite (MLP/SeqTransformer/ConvResNet/SharedTrunk) + evaluate/ (Net 计算图)
──────────────────────────────────────────────────────────────
L2 组件类     layers/{math,nn,tensor,conv,moe,recurrent} —— 每类一个实现, Act 自带 f + df
──────────────────────────────────────────────────────────────
L1 数据与调度 data/ + data_copy/ + backend 分派 (标量 / AVX2 / GPU 由 device tag 决定)
──────────────────────────────────────────────────────────────
L0 后端内核   backends/{simd,gpu} —— 只认 float* + 显式形状 + 布局约定, 不依赖 Tensor 类型
```

铁律：**L0–L4 任何一层都不许 include 游戏头文件、不许依赖 Qt**。游戏侧只实现
`IEnv`、状态编码器与 `ActionSpace`。

---

## 3. 类契约

### 3.1 一个实现 = 一个类
- 算法：PPO / SAC / DQN / 各 PG 变体 / BC，各自一个类（**现状已大体满足**）。
- 骨干：MLP / ConvResNet / Transformer(Seq) / LoopTransformer / SharedTrunk / TokenMoE 各自一个类。
- 组件：Linear / LayerNorm / Concat / MHA / Conv2d / MoE 等各自一个类，实现统一
  `iLayer` 风格接口（`forward` / `backward` / `paramCount` / 参数与超参自描述）。
- **变体**：新增类或派生扩展。禁止 `#ifdef` 堆成"一个类里 8 条路径"，
  禁止用模式字符串在运行期散落分支（这类分支交给 `policies/`）。

### 3.2 激活类必须自带解析一阶微分
- 每个激活类同时提供 `f(x)` 与 `df(x)`；**生产路径禁止数值差分**；
  正确性由有限差分闸门把关（AGENTS 规则 4：打印最坏点自变量与两侧值）。
- 现状是既有资产：`activate.h` 的 13 个 struct 均已带 `f`/`df`，迁移时保持形状。

### 3.3 损失与优化器必须是类
- Loss：`MSE`/`CrossEntropy`/`BCE` 已是 struct；PPO 裁剪目标、KL 正则、MoE 均衡损失
  都要以类出现，不得内联在算法类里。
- Optimizer：目前是 `optimize.h` 的 **8 个自由函数** → 统一 `iOptimizer`
  （`step(param, grad)` + 自身状态一阶/二阶矩），算法类只持有 `iOptimizer&`。

### 3.4 Net 是组装器，求值交给 evaluate
- `Net`（或 `LayerGraph`）只负责"按描述装配 + 参数注册 + 存盘/载入"；
  前反向的执行顺序由 `evaluate/` 编成计划执行（MetaNN 的 `eval_plan` 思路），
  buffer 复用、避免每步重建。
- 维度、层数、专家数一律来自配置对象；**动作维度由 `ActionSpace` 注入**
  （现状 `8100` 在 `src/rl` 仍有 44 处 / 12 文件 —— 迁移必须消灭）。

### 3.5 后端可切换，上层无感
- 组件/算法只调张量算子；走标量、AVX2 还是 GPU 由 device tag + 分派表决定
  （运行期开关沿用 `RLCORE_NO_SIMD` 之类环境变量）。
- 新增后端 = `backends/` 加一份内核 + 分派表加一项，**不改组件与算法**。

### 3.6 成员边界：Tensor 管表示，linalg 管计算（2026-12 定）

- `Tensor` 成员**只保留表示与布局**：`shape/stride/numel/view/reshape/transpose/permute/
  slice/squeeze/unsqueeze/broadcastTo/contiguous/clone/fill/at/data/to/deviceHandle`。
- 数值算子一律是 `RL::linalg` 的**自由函数**（累加到出参）：`matmulAcc/NtAcc/TnAcc`、
  `gemvAcc`；`addTo/subTo/mulTo/divTo/scaleTo/lerpTo/lerpInPlace/copyTo`；
  `columnMean/columnVariance/dot/cosine/distL1/distL2`；`eye/upTriangle/lowTriangle/
  trace/diag/exchangeRow/exchangeCol/selectRow/copyRowInto`；采样
  `bernoulliInto/gaussianInto/dropoutMaskInto`（rng 由调用方传入；模板化，不依赖 `nn`）。
- 三条理由：① v1（已弃用）就是 2 000 行"Tensor 里塞 MM/激活/codec"的教训；
  ② `data/` 一旦 include `simdops` 就绑死后端，换 GPU/SIMD 内核要改类内部；
  ③ 多操作数/出参语义下"接收者是谁"没有好写法（`C.matmulAcc(A,B)` 还是 `A.matmulAcc(B,C)`）。
- 想要 `t.sum()` 的手感就加**薄 sugar 头**（只转发，不进 Tensor 本体、不进 `data/`）。

### 3.7 默认路径逐位不变
- 任何重组/迁移/类化，默认路径必须与迁移前**逐位相同**（可回归对拍）。
- 新增能力走显式开关或新类；"顺手改语义"与"搬家"不许混在一次改动里。

---

## 4. 从 MetaNN 借鉴什么、不借鉴什么

**借鉴（组织与思想）**

| MetaNN 的做法 | rlcore 的对应 |
|---|---|
| `data/` 只描述数据，计算在别处 | `data/` 只有 Tensor/形状/分配器/标签 |
| `evaluate/` 把层图编成 `eval_plan` 再执行 | `evaluate/` 负责 Net 的执行计划与 buffer 复用 |
| `operation/` 与 `layers/` 同构子树（math/nn/tensor/recurrent/composite） | 同名同构，改组件时算子与层位置可预期 |
| `policies/` 用编译期标签（IsFeedbackOutput / IsResetOutput / IsInplaceOperation…） | 变体与开关走标签类，替换 `#ifdef` 与散落分支 |
| `model/` 集中参数初始化 / grad_collector / weight_buffer | `model/{param_initializer,weight_cont,optimizer}` |
| `data_copy/` 单独一条拷贝路径 | host↔device 拷贝独立（GPU 迁移的关键接缝） |
| `meta_nn.h` umbrella | `include/rlcore/rlcore.h` |
| `DeviceTags::CPU/GPU` 作为模板参数 | backend tag（标量 / AVX2 / GPU），上层无感 |

**不借鉴（明确理由）**

1. **不照搬模板元编程深度**：MetaNN 用 category/expression 模板在编译期消解整个图，
   代价是编译时间与报错可读性（其 readme 自己也承认只在 g++/clang 特定版本实测）。
   我们的内核已有明确的 AVX2/GPU 后端与逐位不变的硬要求，**值语义类 + 显式接口**更可控。
2. **不做多设备/多精度模板矩阵**：MetaNN 为扩展性把 elem/device 都做成模板参数；
   我们只保留 backend 一维（fp16/Q8 是后端内核的存储格式，不是类型维度）。

---

## 5. 现状 vs 目标（2026-12 扫描）

| 目标 | 现状 | 差距 |
|---|---|---|
| L0 后端独立于 Tensor | `gpu/` 自包含（只 include 自身头文件 + `<std*>`；`RL::` 仅 4 处注释） | 位置还在 `chinesechess/src/rl` |
| 组件类化 | `iLayer`/`iFcLayer` 抽象已有；Linear/LayerNorm/RMSNorm/TanhNorm/Concat/MHA/Conv2d/MoE/Net 已是类 | 未迁入 `layers/`，未按 MetaNN 子树分类 |
| 激活 f + df | 13 个激活 struct 均带 `f`/`df` | 已达标 |
| Loss 类化 | MSE/CE/BCE 是 struct | 算法内联部分要抽类 |
| Optimizer 类化 | **8 个自由函数**（`optimize.h`） | 需改 class + 状态对象 |
| 算法一类一实现 | PPO/SAC/DQN/DPG/DDPG/DRPG/MPG/ConvPG 已是类 | `ppo.h/.cpp` 合计 4.7 k 行，组件/损失/编排仍混 |
| 动作维度可注入 | `8100` 硬编码 44 处 / 12 文件；合法性掩码 105 处 / 7 文件 | 需 `ActionSpace` + mask 参数化 |
| 单一 Tensor | `src/rl/tensor.hpp`（1 677 行，含分派）与 `rlcore/src/nn/nn_tensor.*` 两套并存 | 必须二选一 |
| 无 Qt / 无游戏头 | Qt 命中 0、`#include "../` 命中 0、游戏类型引用 15 处 | 游戏耦合集中在算法层少量点位 |

---

## 6. layers/ 首批组件（2026-12 已落地）

组件类全部继承 `iLayer`（`name/paramCount/forward/backward/params/grads/zeroGrad`），
数值全走 `RL::linalg` 自由函数，**类里不做矩阵乘**（§3.6 成员边界）：

| 类 | 形状约定 | 前向 | 反向 |
|---|---|---|---|
| `layers::Linear` | x (B,in) → (B,out) | `matmulNtAcc` (x·Wᵀ) + b | `matmulAcc` dX、`matmulTnAcc` dW、逐列求和 db |
| `layers::LayerNorm` | x (B,D) → (B,D) | 逐行 (x−μ)/σ·γ+β，σ 用**有偏**方差 | `dX=(γ/σ)⊙(dY−mean dY−x̂·mean(dY·x̂))` |
| `layers::Conv1d` | x (N,C,L) → (N,O,L−k+1) | 朴素三循环 | `dX += g·W`、`dW += g·x`（先读后写） |
| `layers::Conv2d` | x (N,C,H,W) → (N,O,H−kh+1,W−kw+1) | 朴素四循环 | 同上 |
| `layers::RoPE` | x (B,T,D)，D 偶数 | 相邻维对 (2i,2i+1) 旋转 | 转置旋转（逆）；paramCount=0 |
| `layers::MultiHeadAttention` | x (B,T,D) → (B,T,D) | q/k/v Linear → 逐头 `matmulNtAcc` 打分/√dk → 行 softmax → `matmulAcc` p·v → 输出投影 | `dP=dOut·vᵀ`、`dV=pᵀ·dOut`、`dS=p·(dP−Σp·dP)`、`dQ=dS·k/√dk`、`dK=dSᵀ·q/√dk`，再穿 3 个 Linear + dX 求和 |
| `layers::GRUCell` / `layers::GRU` | 单步 x (B,in)+h (B,H)；序列 **(T,B,in) → (T,B,H)** | 3 门（r/z/n）逐时刻递推，序列层一次 forward 内做完整 BPTT | `dz=dh⊙(h−n)⊙σ'(z)`、`dn=dh⊙(1−z)⊙(1−n²)`、`dr=(dn·Un)⊙h⊙σ'(r)`、`dh_prev=dh⊙z+(dn·Un)⊙r+dr·Ur+dz·Uz` |
| `layers::LSTMCell` / `layers::LSTM` | 同上，状态是 (h,c) | i/f/g/o 四门 + cell 递推，`forwardFromState` 支持跨段续跑 | `dc=dc_next+dh⊙o⊙(1−tanh²(c))`，再分派到四门；`dh_prev=Σ di·U·` |
| `layers::SSMCell` / `layers::SSM` | (T,B,in) → (T,B,out) | `h=A·h+B·x`、`y=tanh(C·h+b)`（A 是**完整矩阵**） | `δh=Cᵀδy+Aᵀδh_next`；`dA/dB/dC/db` + **dX=Bᵀδh**（旧实现缺 dX） |
| `layers::MambaCell` / `layers::Mamba` | (T,B,in) → (T,B,out)，in≠H 时自带输入投影 | 对角 A + 输入相关 `B(x)=σ(W_B x)`、`Δ(x)=softplus(W_Δ x)`；`Ā=exp(−Δ(1−A))`、`B̄=Δ⊙B`、`h=Ā⊙h+B̄⊙x_proj`、`y=tanh(C·h+b)` | `dA=dĀ⊙Ā⊙Δ`、`dΔ=dĀ⊙(−Ā(1−A))+dB̄⊙B`，再经 `softplus'=标准 logistic` 与 `σ'`；dX 三路（投影 + W_B + W_Δ） |

**验收方式**：`test/test_rlcore_layers.cpp` 对每一层做**有限差分闸门**
（L=0.5·Σy²，中心差分 eps=1e-3，atol=2e-4 / rel=2e-2），输入梯度与首个参数梯度全量对拍，
按规则 4 打印最坏点的 idx / 解析值 / 差分值。当前读数（24 项全绿，最坏 err 均 ≤ 1 tol）：
| 层 | 输入梯度 err | 参数梯度 err |
|---|---|---|
| Linear(3,5,bias) 20 参数 | 1.31e-03 tol | 9.49e-04 tol |
| Linear(3,5,无 bias) 15 参数 | 8.17e-04 tol | 7.07e-04 tol |
| LayerNorm(4) 8 参数 | 7.80e-03 tol | 1.54e-03 tol |
| Conv1d(2,3,3) 21 参数 | 1.75e-04 tol | 1.75e-04 tol |
| Conv2d(1,2,3,3) 20 参数 | 8.71e-04 tol | 6.69e-04 tol |
| RoPE(4) 0 参数 | 6.20e-04 tol | （无参数） |
| MultiHeadAttention(4,2) 68 参数 | 2.04e-04 tol | 2.79e-04 tol |

**踩过的坑（写下来省下一次调试）**：`params()` 是**按值返回** `std::vector<Tensor*>`，
写 `v.insert(v.end(), l->params().begin(), l->params().end())` 会取到**两个不同临时对象**的
迭代器（UB，MSVC 下表现为 `0xC0000409` fastfail，且**与构建有关、时而复发**）；
必须先绑局部变量再取 `begin/end`。MHA 构造器就是这个坑，现已修好并复跑 5 次稳定 24/24。

### 6.0 循环单元（`layers/recurrent/`，C9 已收口，2026-12）

四个单元各有独立测试文件；总 **139 项闸门**（76 + 63）：

| 套件 | 覆盖 | 读数 |
|---|---|---|
| `test_rlcore_recurrent.cpp`（76） | GRU / LSTM（单元 + 序列 + BPTT） | 前向 vs 独立 double 参考 GRU 2.95e-03 tol / LSTM 1.77e-03 tol；FD 全参数 GRU 1.68e-03 / LSTM 7.65e-04 tol |
| `test_rlcore_ssm_mamba.cpp`（63） | SSM（完整 A）/ Mamba（对角 A + 输入相关 B、Δ） | SSM 前向 2.04e-05 tol、FD 3.71e-06 tol；Mamba 前向 ≤1.12e-02 tol、FD ≤2.65e-03 tol；另加 `Ā` 纯衰减与"零输入零初态"不变量 |

共性口径：序列布局 **(T,B,in)**（理由见 `gru.h` 文件头）；`forward` 恒从零状态开始、跨段用
`forwardFromState`；状态对初态的梯度**不回传**（边界条件）。

**与 `chinesechess/src/rl` 的有意差异**（每条都在对应文件头写明理由）：
GRU/LSTM 的 `b` 用一维 (H,) 且 Xavier 初始化、forward 无隐式状态；SSM **补了 dX**（旧实现没有，
只能当第一层）；Mamba **门控用标准 logistic**（旧实现是 1.702 斜率的 `Sigmoid::f`）、
**补全 dX**、softplus 用数值稳定写法、初始化确定性（保留旧实现的分布比例，含"C 取 ±1.0"那条实测结论）。

**GRU/LSTM 闸门的结构（76 项，SSM/Mamba 同构）**：

| 闸门 | 内容 | 读数 |
|---|---|---|
| 前向 vs **独立 double 标量参考** | 测试里另写一份逐元素三循环递推（与被测代码零共享） | GRU 最坏 **2.95e-03 tol**、LSTM **1.77e-03 tol**（含无 bias 两种） |
| 有限差分（含**全部**参数张量） | L=0.5·Σy²，eps=1e-3；输入梯度 + 9/12/6/8 个参数张量逐个元素 | GRU **1.68e-03 tol**、LSTM **7.65e-04 tol** |
| 结构与退化 | T=1 序列与单元单步**逐位**相同；批各行独立（与逐行单跑逐位）；`forwardFromState` 与手工步进逐位；全零参数输出恒 0；6 路响亮失败 | 全绿 |

**本轮踩到并写进代码注释的两个坑**（都是"看起来对、只有某维度大于 1 才炸"）：

1. **`linalg::mulTo/subTo/addTo` 是累加语义**（`out += a op b`），拿它当"赋值"用会多叠一项：
   `subTo(hNext, ones, z)` 之后 `mulTo(hNext, hNext, n)` 得到的是 `(1−z) + (1−z)⊙n`。
   于是 `recurrent_detail` 里新增 **赋值语义** 的 `mulInto/subInto`（名字带 Into 的是赋值，
   带 To 的是累加），H=1 的探针**绿着**、H>1 立刻 0.5 而不是 0 —— 全零参数退化闸门就是为此设的。
2. **反向经过 `U` 一侧要乘 `U` 本身，不是 `Uᵀ`**：前向是 `pre = h·Uᵀ`，所以
   `∂pre/∂h = U`。写成 `matmulNtAcc` 在 H=1 时与 `matmulAcc` 完全相同（标量），
   H>1 才分叉 —— 单步 H=1 的探针全绿、H=2 立刻错。**FD 闸门必须至少有一个 H>1 的配置**。

### 6.0b 骨干组装类（`layers/composite/`，D2' 完成，2026-12）

国际象棋保留的 8 个 agent 里有 4 种曾走 `nn/legacy` 的 `INet`（deprecated，**已删除** —— 见 C8）。
`nn::INet` 现在是**适配层**：配置 → 组装 + 扁平参数桥 + 序列化，数值全在 composite 类里。
规格见 `composite_backbones_spec_2026_12.md`（939 行，含三骨干的层表 / 参数顺序 / 存盘格式 / 风险）。

| 新增 | 契约 | 读数（夹具 `test/data/golden_*` 由旧实现在删除前生成） |
|---|---|---|
| `layers::iPolicyValueNet` | 多输出网络契约（policy logits / value / promo）；**不用 `iLayer`**：它的 forward 是单输入单输出，装不下三头 | — |
| `layers::MlpPolicyValue` | `Linear+GeluErf ×2 → 三头`，参数顺序 = l1,l2,policy,value,[promo] | 参数 6729 float **逐字节相同**；前向 policy rel **6.99e-10**；反向对 FD **≤1e-4** |
| `layers::TransformerPolicyValue`（`SeqPolicyValueBase<TransformerBlockGeluErf>`） | token 嵌入（**只吃前 tokFeat=13 个平面**）→ +位置 → ⊕CLS → N 层 pre-LN（双向注意力、erf-GELU FFN）→ 最终 LN → 池化 CLS 行 → 三头 | 参数 1325 float **逐字节相同**；前向 rel **1.40e-09**；反向对 FD **6.6e-4** |
| `layers::MoePolicyValue`（`SeqPolicyValueBase<MoeBlockGeluErf>`） | 同上，但 FFN 是 top-k 路由：**门控权重按 legacy 重归一化** `g/Σg`；带 `moeAuxLoss()` 与**逐 token 精确**的 `backwardMoeAux(w)` | 参数 1851 float **逐字节相同**；前向 rel **1.86e-09**；路由直方图**逐项相同**；L_aux 与旧实现同值；aux 梯度 vs 旧实现 **5.96e-8**；专家路径反向对 FD **4.7e-4** |
| `layers::GeluErf`（+`linalg::{geluErfF,geluErfDeriv}`） | legacy 用**精确 erf** GELU，框架原有的是 tanh 近似 —— 两者差 **4.73e-4 @x=2.7**，直接复用会把对拍容差撑到 1e-3 | 与旧实现口径同源（同常数） |
| 扁平参数桥 `flattenParamsInto` / `loadParamsFromFlat` / `flatParamCount` | 旧 checkpoint 与 `INet::parameters()` 是**裸 float 串**（无张量名）⇒ 只能靠顺序搬 | 往返 memcmp 相同；`INet::save` 的二进制格式**逐字节兼容旧文件** |

**为什么不能要求逐位**（规格 §5.2）：旧实现的 `dotF` 是 **double 累加**（AVX2 4 路）、rlcore 全
float；三个头都是 1 行输入会命中 `gemv_ikkj` 快路径；LayerNorm 是"乘倒数"vs"除"；softmax 分母
double vs float。⇒ 可逐位的只有：参数字节、`paramCount`、路由集合/直方图、`maskedArgmax` 下标。

**MoE 的两条 FD 例外**（写进测试注释，免得后人误判成 bug）：①路由是**离散**的 ⇒ 任何"能影响
门控输入"的参数（attention / LN / 前面各层的专家权重）微扰后可能翻转路由，中心差分不成立；
②L_aux 本身经路由直方图离散依赖 gate 权重 ⇒ 它的梯度改用"与旧实现逐项对拍"来验（旧实现的
aux 梯度是逐 token 解析式，且与实现无关）。

### 6.1 设备侧对应物（`backends/gpu/`）设备直通**不在** `layers/` 里实现（规则 9：GPU/SIMD 只进 `backends/`），而是与层一一对应的
平行类，由测试逐项对拍：

| 设备类 | 对齐的层 | 输入几何 | 权重顺序 |
|---|---|---|---|
| `gpu::DeviceTB` / `gpu::DeviceMoE` | 老棋 `TransformerBlock` / `SparseMoE` | 每样本一条 d_model 向量 | `TbTensor`/`TbVector` 枚举 |
| `gpu::DeviceTransformer`（2026-12） | `layers::Transformer`（attnBias=false） | **(T,D)** 逐 token | 13 项 = `params()` 顺序 |
| `gpu::DeviceMoe`（2026-12） | `layers::Moe`（top-k + aux + loss-free bias） | 每样本一条 d_model 向量 | 门控 wg/bg + 每专家 (up/down) |
| `gpu::DeviceTokenMoe`（2026-12） | `layers::TokenMoEFFN` | **(T,D)**，每 token 各自路由 | 门控 wg/bg + 每专家 (up/down) |
| `gpu::DeviceConvResNet`（2026-12） | `layers::ConvResNet` | (N,C,H,W) 坐标平面 + 卷积块 + 头 | conv1 + 每块 (W,b) + head |

`DeviceTransformer` 用的是本轮新增的三个**形状弹性**设备 GEMM
（`mm_nt/mm_nn/mm_tn_device` + 底层 `mm_device(MmKind,…,M,N,K,…,aoff,boff,coff)`，
偏移可直接切"头块"）+ 融合内核 `attn_scores_softmax_device`（打分+掩码+行 softmax 一次启动）。
`DeviceMoe/DeviceTokenMoe` 的 top-k 用**算子组合**（`moe_topk_device` + `MoETopKScratch`），
没有新增内核。对拍与计时读数见
`docs/gpu_transformer_g1_2026_12.md`（Transformer：38/38 全绿）与
`docs/backlog_2026_12.md` §B（MoE 230 项 / TokenMoE 162 项 / ConvResNet 143 项全绿）。
共同的性能结论：**目前这些设备路径都比 CPU 慢**（小形状几十到百倍、ConvResNet 生产量级 2.7–2.9 倍），
所以默认不启用 —— 它们是"数值直通 + 以后的加速落点"，不是已生效的加速。

---

## 7. 装配 / 执行 / 损失 / 策略标签（2026-12 C1+C2 落地）

规则 9 的三条此前是空条款（`evaluate/`、`loss/`、`policies/` 目录都不存在），现已补齐。
评估与逐阶段读数见 `docs/c1_c2_evaluate_loss_policies_plan_2026_12.md`。

| 新增 | 文件 | 契约 | 读到的数 |
|---|---|---|---|
| `evaluate::EvalPlan` | `evaluate/eval_plan.{h,cpp}` | **只做布局与缓冲复用**：登记层→引用计数→归还槽；不持有权重、不做数值 | 8 层线性链 `peak/naive = 1024/4096 = **0.2500**`，`bufferCount=2`，复跑 100 次不增长；计划执行 vs 手工逐层 **max\|Δ\|=0** |
| `nn::LayerGraph` | `nn/layer_graph.{h,cpp}`、`layers/sequential.h` | **只做装配**：挂层/连边/参数登记/形状推导/生成 EvalPlan；工厂 `makeMlp`/`makeTransformerStack` | `paramCount` 808=808、1152=1152 逐项相等；前后向 max\|Δ\|=0；**反例闸门**（源串扫 4096/1280/64/8100）命中 0 |
| `loss::iLoss` | `loss/{loss,cross_entropy,softmax_cross_entropy,mse,huber,entropy,kl}.h` | `value` 与 `grad` **分离**；mask/稀疏目标显式支持 | 值 vs `diag.h` 的 double 标量参考 ≤ **9.6e-8**；梯度 vs 中心差分 ≤ **3.9e-8**；稀疏 Σt<1 闸门对 `p·Σt−t` 差 0、对错口径 `p−t` 差 **1.38e-1** |
| `policies::*` | `policies/policies.h`、`layers/policy_layers.h` | 空类型 + `static f/df` + `constexpr name()`（激活4/门控2/归约2/裁剪3） | 每个标签 60 采样点与 `linalg` **位模式不同 0**；标签版 `FeedForward`/`Transformer` 与 `ActKind` 版 max\|Δ\|=0；裁剪三标签与 `optim::clipGrads` 逐位相同 |

**装配与执行分离的落法**：`LayerGraph` 只回答"有哪些层、参数怎么摊平、吞吐什么形状"，
`EvalPlan` 只回答"缓冲怎么复用、什么时候能归还"；两者都不做数值，数值仍全在 `layers::iLayer`。
`EvalPlan` 目前只到**槽级复用**：线性链能压到 0.25×，但"两分支都活到合并步"的图 `peak==naive`
（要再压得做偏移打包或显式建分支/合并，见评估文档 R5）。

**方法论（新增，写进规则执行口径）**：差分闸门必须在 **double 域扰动、并对 double 参考值函数求差分**。
在 float 张量上扰动时，log 类损失会因 `(eps/p)²/3` 截断给出 2e-3 假差、eps 再小时 softmax 的
float 舍入又给出 1.3e-3 假差 —— 两次都是**差分的错**，不是实现的错；换口径后同一批梯度降到 1e-8 量级。

**仍未做（待决策）**：~~`nn/nn_net.*`、`nn/nn_layers.*` 的处置~~ —— 已定并执行：`nn/legacy/`
**整体删除**（2 163 行），`nn::INet` 改为 `layers/composite` 的适配层（见 §6.0b 与台账 C8）。

**范围裁定（2026-12，用户口径）**：`alg/` 不再追求"唯一权威算法实现" —— **RL 算法留在各游戏**
（深度绑定场景），rlcore 只做共用框架；国际象棋只保留 PPO / MCTS / AlphaZero / MoE /
SeqTransformer 与 MLP / mcts / alpha-beta / **evab**。**这 9 项现在全部就位**：前 6 项走
`nn::INet`（composite 三骨干），`mcts`/`alpha-beta` 走 `intl::Engine` 与 `MctsPlayer`，
`evab` 走 `EvabPlayer`（搜索 + 学到的叶子评估，`test_intl_evab` 21 项闸门）。全部依据与重排见
`docs/scope_decision_2026_12_algorithms_stay_per_game.md`。

