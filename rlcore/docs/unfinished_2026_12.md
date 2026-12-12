# 未完成项与遗留问题（2026-12 收口快照）

> 本文是"接下来还有哪些事"的唯一入口，配套台账 `backlog_2026_12.md`：
> 状态读数看 **G30**（第一档 A3/B5/B6 三项全部关闭）、**G31**（第二档两块 FD 闸门关闭，
> 并抓到 `mamba.cpp` 的零填充生产 bug）、**G27/G28**（FD 缺口的核实记录）、**G29**（slow 测试读数）。

## 一、执行顺序（已与用户确认，按此顺序做）

### ~~第一档 · 小改动可对拍~~（✅ 全部完成，见台账 G30）

| # | 项 | 现状 | 读数 |
|---|---|---|---|
| 1 | **A3** | ✅ **已完成** | `gpu::weight_upload_count()` 计数器 + `test_rlcore_gputransformer` 的"连跑两步 `trainStepDevice`，上传计数增量 = **0**"闸门（规则 7）；该套 40 通过 / 0 失败 |
| 2 | **B5** | ✅ **已完成** | `DeviceMoe::Spec` 的 `gateActivation` / `gateStructure` / `gateHidden`；logistic 与 MLP 门控的前向/反向/aux 全部实现，非法配置 build 失败；`test_rlcore_gpu_moe` **384 通过 / 0 失败**（Logistic/Linear 的 gate 概率**逐位相同**，Softmax/Mlp 的 `gWg1` 5.59e-09、`gWg2` 1.49e-08） |
| 3 | **B6** | ✅ **已完成** | `Spec.activation`（0=Tanh 1=Relu 2=Gelu）+ 新设备内核 `rl_relu_fwd/bwd`；`test_rlcore_gpu_token_moe` **290 通过 / 0 失败**（Tanh forward out 5.96e-08、Relu 3.73e-08；三条激活的 forward out 各不相同 ⇒ 分派真的换路） |

### ~~第二档 · 两块 FD 闸门~~（✅ 全部完成，见台账 G31）

| # | 项 | 现状 | 读数 |
|---|---|---|---|
| 4 | **SAC critic 的 FD** | ✅ **已完成** | `rl/sac.h` 加只读访问器 `gammaValue()` / `alphaData()` / `targetEntropy()`，差分损失与 `accumulateGrad` 完全同口径；只对 not-router 的头做差分。`test_sac` **49/0**：`head.w[8]` \|Δ\|=1.39e-06、`head.w[10]` 2.14e-06、`head.b[1]` 1.22e-06，最坏比值 0.00 |
| 5 | **`test_mamba_fd`** | ✅ **已完成**（新目标 + CMake + ctest） | 9 个参数张量的 BPTT 中心差分 ≤1.46e-04（最坏比值 0.02）；另有"零输入零初态（无输入投影）⇒ y=tanh(b)"（1.04e-09）、"T=1 时 `g_A_diag` 恰好 0 / `g_C`、`g_b` 手工复算 1.2e-08、2.1e-08"，共 21 项 / 0 失败。**闸门当场抓到生产 bug**：`mamba.cpp` 9 处 `Tensor(a,b)` 被当成 `matmulAcc` 的累加目标（v2 不填充 ⇒ 前向 loss 直接 NaN），已全部改 `Tensor::zeros` |

### 第三档 · 结构性重构（单独排期）

- **C5** `layers/` 切 `policies/` 标签（切换点见台账 C5 行：`activation.h:31/113/123`、`transformer.h:56/110/134`、`token_moe.h:62`）
- **C6** `loss` 的归约标签接入（会动 6 个 loss 头）
- **C7** `EvalPlan` 偏移打包 / 分支合并建模
- **A1** LayerNorm 的 γ/β 与 3 个 bias 仍在主机标量
- **A2** 内核启动 10–19 µs 偏高（已 −29%，再压需大内核或命令缓冲）
- **A5** `EvalPlan` 只到槽级复用
- **B4** 设备侧 `TransformerEncoder` / `SeqTransformer` 的组装与对拍（B5/B6 已完成，见 G30）
- **D2''** 口径差异清单余项（GELU 已补 `layers::GeluErf`）
- **D3** 棋侧接线试点：`SparseMoE` → `layers::Moe`、`ConvResNetExpert` → `layers::ConvResNet`
- **D1b** `ppo.cpp` / `seq_transformer.hpp` 改走"只在编译不过处最小改动"

## 二、待验证 / 未收口（不是代码问题，但没有读数不能关）

| 项 | 现状 |
|---|---|
| `test_ppomcts` | **未收口**：1660 CPU 秒后 CPU 时间停滞（较长时间内仅增 9 s），已人工终止。需加节级输出定位停滞点；不能确认"本来就慢"还是"切到 Seq 后真的有等待" |
| `test_sacaz` | **已跑，红的**（台账 G32）：`[4] critic 学习` **3 项失败**（`Q 朝目标方向移动` / `误差下降` / `误差降到 0.25 以内`），`[12]` 直接 **AV 崩溃**。崩溃点已用 cdb + 临时 `/Zi` 定位到 `SACAZMoETbAgent::getLegalActions`（`sacazmoetbagent.cpp:856` 的 `actionMask[aidx] = 1.0f`），根因是 G21 之后 `SACAZMoETbAgent::ALIGNED_REPR = true`（8100 列）而测试仍用 `SACAZAgent::ACTION_DIM`（128）建掩码 ⇒ 越界写。修复方向与行号范围写在 G32 行（约 20 处改用 `decltype(agent)::ACTION_DIM/STATE_DIM`）。`[4]` 那 3 项是**独立缺陷**，需单独查 |
| `test_match` | ✅ **已复跑**：单独跑 **390 项断言 / 0 失败 / exit 0**（46.5 分钟），覆盖 `copyTo` 与 `ScaledConcat` 置零之后的代码状态 |
| 权重兼容 / 棋力 | 默认专家 TB→Seq 后旧 TB 权重会被结构指纹拒载；**未做棋力回归**（只能证明梯度与更新数值正确） |
| **E2** | 已实测但**未修**：调阈值会在 5 个"引用乱码样例"的文档上误报 ⇒ 需"只统计源码行 / 排除示例块"的规则 |
| Mamba 修复的影响面 | `MambaLayer` 的唯一消费者 `MPG` 全仓无调用点（`mpg.h/.cpp` 只被自己引用）⇒ 零填充 bug 的修复不影响任何现存 agent；但它同时说明"MPG 这条算法路径从未被跑过"（若将来启用，需要单独一轮数值验证） |

## 三、需要人拍板

| 项 | 说明 |
|---|---|
| **C12** | "RL 算法只留游戏"这条判据是否成立：实测 `rlcore/src/alg/` 2448 行里 **772 行（`selfplay.h/.cpp`）就是 PPO/AZ 算法本体**，且 intlchess 在消费。**只做评估、不改代码** |
| `TransformerBlock` 类 | 默认已换 Seq，但 TB 类仍作为组件 + `test_transformer` 闸门 + `bench_ppo_backbone_tb` 的 A/B 对照存在。是否连类带测试/bench 删除 |

## 四、流程教训（每条都对应一次真实返工）

1. **补零 / 替换必须带上下文锚点**：`m.bg = Tensor(Units, 1);` 这类文本在 `concat.hpp` 出现 4 次，按文本匹配补 `zero()` 会补到别的类（G25）。
2. **探针必须 `Random::setSeed`**：不播种时 `RL::Random` 用线程 id 哈希当种子，两次运行权重都不同（G14）。
3. **ctest 的 Passed 可能来自迁移前的陈旧 exe**：报读数前核对目标 exe 的 mtime；漏配 `chess_add_header_deps` 的 4 个目标已补（G16/G18）。
4. **`abort()` 的退出码是 3**：自定义"不适用"哨兵值不能用 3，已改用 42。
5. **台账文本走 PowerShell 字符串时要防转义**：`\u201c`、`\t` 曾被写坏（G23/G27 修过）。
6. **规则 4 说的"两侧的值"是给**断言**用的，不只是给读数**：`test_mamba_fd` 的"零输入零初态 ⇒ y=tanh(b)"第一版按"有输入投影"的形状写，读数 1.015 是**断言错**而不是层算错 —— 印出 `tanh(b)` 与 `y` 两侧才发现 `x_proj = W_in·0 + b_in = b_in ≠ 0`。断言前先确认不变量在**这个形状**下成立。
7. **新闸门的第一个读数可能是 NaN**：`test_mamba_fd` 第一次运行整条序列 loss = `-nan(ind)`，根因是 `Tensor(a,b)` 被当累加目标（G13 的陷阱 A 在 `mamba.cpp` 还漏了 9 处）。"从没被任何测试引用过的代码"要按"很可能已经坏了"来对待，而不是按"大概是对的、只是没人测"。

## 五、当前可复跑的基线（任何改动后按此对照）

| 工程 | 读数 |
|---|---|
| chinesechess 全量构建 | **FAILED 0 / error 0** |
| chinesechess `ctest -j 4 -E "test_ppomcts\|test_dqnmcts$\|test_sacaz\|test_match"` | **40/40**（新增 `test_mamba_fd`） |
| rlcore `ctest` | **44/44**（10.96 s，含 GPU 四条：Transformer 40 / MoE 384 / TokenMoE 290 / ConvResNet 143 项） |
| `ctest -L slow -j1` | test_pg 105 s / test_dqn 497 s / **test_dqnmcts 960 s** / test_evab 402 s 全通过；`test_ppomcts` 未收口 |
| 棋侧 FD 闸门 | `test_sac` **49/0**（含 critic 差分）、`test_mamba_fd` **21/0**（BPTT 差分） |
| 编码闸门 | 810 文件全绿 |
