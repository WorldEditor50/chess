# rlcore 未完成项台账（2026-12 更新）

> 规则 2 的配套：每轮结束把"还没做的"写下来，避免下一轮从零回想。
> 状态口径：✅ 已完成并入主干 / 🟡 部分完成 / ⬜ 未开始 / ⏸ 按用户指示延后。
> 读数一律是**实测**的，来源写在各条后面。

## A. GPU 直通（G1）剩余边界

| # | 项 | 状态 | 说明 |
|---|---|---|---|
| A1 | LN 的 γ/β 与 3 个 bias 仍是**主机标量** | 🟡 | `trainStepDevice` 只更新 6 个权重矩阵；内核已逐列广播，把 4 类小向量做成设备缓冲即可，但还要把它们的梯度累加搬上设备 |
| A2 | 单次内核启动 10–19 µs 偏高 | 🟡 | 已从 ~90 次/步降到 ~40 次/步（融合 `rl_attn_sm` + 头块偏移）；再压需 LN+GEMM+GeLU 大内核或命令缓冲，见 `gpu_transformer_g1_2026_12.md` §7.4 |
| A3 | `GpuMatrix::set()` 每步重传权重 | ⬜ | 训练循环应开头 `set` 一次，之后靠设备侧 `rmsprop_update`；目前测试里每次都 set |
| A4 | **性能结论是"直通 ≠ 加速"** | ✅ 已量 | 小形状 27.96×/35.33×、大形状 7.42×/13.50× 慢于 CPU，默认不启用（`gpu_transformer_g1_2026_12.md` §7.2） |

## B. 设备后端仍缺的对应物

| # | 层（CPU 侧） | 设备侧 | 状态 | 读数 |
|---|---|---|---|---|
| B1 | `layers::Moe`（top-k 门控 + aux 负载损失 + loss-free bias） | `gpu::DeviceMoe`（`backends/gpu/moe.{hpp,cpp}`） | ✅ | 230 项闸门全绿；最坏比值 0.00–0.02（1e-8 级）；计时 124×/162×（单样本层，无收益） |
| B2 | `layers::TokenMoEFFN`（每 token 各自路由） | `gpu::DeviceTokenMoe`（`token_moe.{hpp,cpp}`） | ✅ | 162 项全绿；topK=1/2/4 ≤0.01；计时 130×/106×（小）/ 37×/25×（大） |
| B3 | `layers::ConvResNet` | `gpu::DeviceConvResNet`（`conv_resnet.{hpp,cpp}`） | ✅ | 143 项全绿；生产量级 ≤0.21（1e-7 级）；计时 2.9×/2.7×（比 CPU 慢，如实记录） |
| B4 | `layers::TransformerEncoder` / `layers::SeqTransformer` | 无设备版；可用 `gpu::DeviceTransformer` 的栈拼（位置嵌入/多层/最终 LN）+ `DeviceTokenMoe` 做 FFN | ⬜ | —— |

> B1–B3 的设备侧 top-k 全部用**现有内核组合**（`moe_topk_device` + `MoETopKScratch`），
> 没有新增 OpenCL 内核。三层的"必须同步"点：B1 回读 K 个下标 + K 个门控值，
> B2 回读每槽 E 个样本数；其余路由/聚合都在显存里。
>
> 未实现/边界（做 B4 前需要知道）：B1 的 `GateActivation::Logistic` 与 `GateStructure::Mlp`
> 门控（build 明确返回 false），B2 激活固定 GeLU；B1/B2 梯度是**覆盖**语义（可传
> `accumulate=true`）；topK≥E 时设备按门控降序、CPU 按下标升序（集合相同、累加顺序不同）。
> 门控 bg、各偏置、loss-free 偏置与其梯度仍在主机（与 A1 同一个边界）。

## C. 框架级待办

| # | 项 | 状态 | 说明 |
|---|---|---|---|
| C1 | `nn/` 骨干装配 + `evaluate/` 执行计划 | ✅ | `evaluate::EvalPlan`（引用计数+槽复用，8 层链 peak/naive=**0.2500**、bufferCount=2、复跑 100 次不增长）+ `nn::LayerGraph`/`makeMlp`/`makeTransformerStack`（paramCount 逐项相等、前后向 max\|Δ\|=0、源串反例闸门 4096/1280/64/8100 命中 0）。22+49 项闸门全绿 |
| C2 | `loss/`、`policies/` 类化 | ✅ | `loss::iLoss` 六个类（值 vs `diag.h` double 参考 ≤9.6e-8、梯度 vs 差分 ≤3.9e-8、稀疏 Σt<1 区分度 1.38e-1）+ `policies/` 11 个编译期标签（与 `linalg`/`optim::clipGrads` 位模式 0 差、标签版层与 `ActKind` 版 max\|Δ\|=0）。50+67 项全绿 |
| C3 | `alg/`（PPO/SAC/DQN/PG）与 `search/` 现代化 | 🟡 | `alg/` 只有迁移来的 `selfplay`；PPO 仍在 `chinesechess/src/rl/ppo.{h,cpp}`（≈4.7k 行）未迁。**迁入时应直接改用 `loss/` 与 `policies/` 的标签**（不要再抄内联损失） |
| C4 | 动作维度注入（`8100` 这类常量） | 🟡 | rlcore 新代码已不硬编码（`LayerGraph` 有源串反例闸门）；老棋 Net（`stateDim=1280/actionDim=4096/boardSquares=64`）已移入 `nn/legacy/` 并标 deprecated，随 C3 一起删 |
| C5 | `layers/` 全面切 `policies/` 标签 | ⬜ | 标签已就绪、标签版层已验证；切换点：`activation.h:31/113/123`、`transformer.h:56/110/134`（`m_act` 需模板化）、`token_moe.h:62`、`transformer_encoder.h:65`、`seq_transformer.h:77`、`moe.h:70/71`+8 处 switch、`optim/optimizer.h:131`。生产侧 `makeActivation` 只有 2 个调用点。**改完必须重跑 GPU 三条对拍闸门** |
| C6 | `loss` 的归约标签接入（`template<class Reduction> Mse`） | ⬜ | 会动 6 个 loss 头，建议与 C3 同轮做（评估文档 R3） |
| C7 | `EvalPlan` 偏移打包 / 分支合并建模 | ⬜ | 现在只到槽级复用：双分支图 `peak==naive`；再压峰值需偏移打包或显式建分支/合并（评估文档 R5） |
| C8 | 删除 `nn/legacy/`（老棋 Net） | ⬜ | 已按方案①移入并标 `[[deprecated]]`（C4996 在 legacy 头内关闭，避免 184 条噪音淹没新告警）；当前使用者：`search/mcts.h`、`alg/selfplay.h`、`test_rlcore_alg`、`test_rlcore_nn`。**C3 迁完 PPO 后即可删** |

## D. 工程接线与遗留破损

| # | 项 | 状态 | 说明 |
|---|---|---|---|
| D1 | **`chinesechess` 编译不过** | ⬜ 🔴 | `RL::Tensor` 改名（TensorV2→Tensor）未同步；这是**当前主干唯一的破损**，优先级最高 |
| D2 | `intlchess` 未接 rlcore | ⬜ | 独立构建，仍用旧框架 |
| D3 | 棋侧接线试点 | ⬜ | `SparseMoE` → `layers::Moe` 薄包装、`ConvResNetExpert` → `layers::ConvResNet` |
| D4 | P-A3 稀疏状态 | ⏸ | 按用户指示延后评估 |
| D5 | docs 台账补齐 | 🟡 | `architecture.md` §6 组件表还缺 `token_moe / conv_resnet / seq_transformer / optim` 行；`migration_from_srcrl_2026_12.md` 进度表未随 C1–C8 更新 |

## 建议顺序

1. **D1**（修回可编译）—— 唯一"主干坏了"的项。
2. **B1/B2**（设备侧 MoE 对齐）—— 与 A1 一起做最划算（都动设备侧的"小向量/门控"）。
3. **C3**（PPO 迁入 `alg/`）—— 决定框架能否真正替代旧实现。
4. **C1/C2**（`evaluate/` + `policies/`）—— 结构收口。
5. 余下按 A → B4 → D2/D3 → D5。
