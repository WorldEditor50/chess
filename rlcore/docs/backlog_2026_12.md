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

| # | 层（CPU 侧已有） | 设备侧现状 | 状态 |
|---|---|---|---|
| B1 | `layers::Moe`（top-k 门控 + aux 负载损失 + loss-free bias） | `gpu::DeviceMoE` 是**老棋 top-1 口径**，未对齐新栈 | ⬜ |
| B2 | `layers::TokenMoEFFN`（每 token 各自路由） | 无设备版（路由内核 `rl_moe_*` 有，但只支持 top-1 且未封装） | ⬜ |
| B3 | `layers::ConvResNet` | 无设备版；`backends/gpu/conv.h` 的 im2col+GEMM 路径实测比 CPU **慢 4.5×/1.9×**，默认关闭 | ⬜ |
| B4 | `layers::TransformerEncoder` / `layers::SeqTransformer` | 无设备版；可用 `gpu::DeviceTransformer` 的栈拼出来（位置嵌入/多层/最终 LN） | ⬜ |

## C. 框架级待办

| # | 项 | 状态 | 说明 |
|---|---|---|---|
| C1 | `nn/` 骨干装配 + `evaluate/` 执行计划 | ⬜ | 规则 9 要求装配与执行分离（MetaNN 的 eval_plan）；`rlcore/src/nn/` 目前只有 `nn_net.cpp` 最小实现 |
| C2 | `loss/`、`policies/` 类化 | ⬜ | loss 仍散在算法侧；编译期策略标签未落地（规则 9 要求变体走 `policies/` 标签而非 `#ifdef`） |
| C3 | `alg/`（PPO/SAC/DQN/PG）与 `search/` 现代化 | 🟡 | `alg/` 只有迁移来的 `selfplay`；PPO 仍在 `chinesechess/src/rl/ppo.{h,cpp}`（≈4.7k 行）未迁 |
| C4 | 动作维度注入（`8100` 这类常量） | 🟡 | rlcore 侧已不硬编码；游戏侧仍需接 `ActionSpace`（原 44 处 / 12 文件） |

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
