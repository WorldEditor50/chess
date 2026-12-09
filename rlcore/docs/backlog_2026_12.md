# rlcore 未完成项与遗留问题台账（2026-12 全面刷新）

> **这是唯一台账**。状态口径：✅ 已完成并入主干 / 🟡 部分完成 / ⬜ 未开始 / ⏸ 按用户指示延后。
> 读数一律**实测**，来源写在条目里；凡"声称完成"必须附可复跑读数，否则视为未完成。
> 相关细化文档：
> - `architecture.md` §6/§7（层与设备对应物、装配/执行/损失/策略标签）
> - `gpu_transformer_g1_2026_12.md`（设备直通全部读数）
> - `c1_c2_evaluate_loss_policies_plan_2026_12.md`（装配/执行/损失/标签的评估与 R1 执行记录）
> - `c3_alg_replication_plan_2026_12.md`（算法复刻的 A1–A5 计划）
> - `tensor_v1_to_v2_semantic_breaks_2026_12.md`（v1→v2 的 7 条静默错误陷阱）

---

## A. GPU 设备直通（G1 系列）剩余边界

| # | 项 | 状态 | 读数 / 说明 |
|---|---|---|---|
| A1 | LayerNorm 的 γ/β 与 3 个 bias 仍在**主机标量** | 🟡 | `trainStepDevice` 只更新 6 个权重矩阵；`DeviceMoe/DeviceTokenMoe/DeviceConvResNet` 的偏置同样在主机。内核已逐列广播，改造案是把 4 类小向量做成设备缓冲并让梯度也留在设备 |
| A2 | 单次内核启动 **10–19 µs** 偏高 | 🟡 | 已用"融合 `rl_attn_sm` + 头块元素偏移"把每头启动 7→2 / 9→5，步时 2571→1821 µs（−29%）；再压需 LN+GEMM+GeLU 大内核或命令缓冲 |
| A3 | `GpuMatrix::set()` 每步重传权重 | ⬜ | 训练循环应开头 `set` 一次，之后只靠设备侧 `rmsprop_update`；测试里仍每次 set |
| A4 | "直通 ≠ 加速" | ✅ 已量 | 小形状 27.96×/35.33×、大形状 7.42×/13.50× 慢于 CPU（G1c 后）；默认不启用 |
| A5 | `EvalPlan` 只到槽级复用 | ⬜ | 线性链 peak/naive=0.2500，但"两分支都活到合并步"的图 peak==naive；再压需偏移打包或显式建分支合并（见 C7） |

## B. 设备侧对应物（CPU 层已有 → 设备版）

| # | CPU 层 | 设备侧 | 状态 | 读数 |
|---|---|---|---|---|
| B1 | `layers::Moe` | `gpu::DeviceMoe` | ✅ | 230 闸门全绿；最坏比值 0.00–0.02；计时 124×/162×（单样本层无收益） |
| B2 | `layers::TokenMoEFFN` | `gpu::DeviceTokenMoe` | ✅ | 162 闸门；topK=1/2/4 ≤0.01；130×/106×（小）、37×/25×（大） |
| B3 | `layers::ConvResNet` | `gpu::DeviceConvResNet` | ✅ | 143 闸门；≤0.21（1e-7 级）；2.9×/2.7×（生产量级，比 CPU 慢） |
| B4 | `layers::TransformerEncoder` / `SeqTransformer` | — | ⬜ | 积木已齐（`DeviceTransformer` + `DeviceTokenMoe`），差"位置嵌入/N 层/最终 LN"的组装与对拍 |
| B5 | `layers::Moe` 的 Logistic / MLP 门控 | 设备侧未实现 | ⬜ | `DeviceMoe::build` 明确返回 false；aux 设备内核只支持 softmax 线性门控 |
| B6 | `layers::TokenMoEFFN` 的激活 | 设备侧固定 GeLU | ⬜ | 参数化后才能对齐 Tanh/Relu 配置 |

## C. 框架级（规则 9 的目录与契约）

| # | 项 | 状态 | 读数 / 说明 |
|---|---|---|---|
| C1 | `nn/` 装配 + `evaluate/` 执行计划 | ✅ | `EvalPlan` 8 层链 peak/naive=**0.2500**、bufferCount=2、复跑 100 次不增长、与手工逐层 max\|Δ\|=0；`LayerGraph` paramCount 808=808/1152=1152、源串反例闸门命中 0（22+49 闸门） |
| C2 | `loss/`、`policies/` 类化 | ✅ | 6 个 loss 类：值 vs `diag.h` double 参考 ≤9.6e-8、梯度 vs 差分 ≤3.9e-8、稀疏 Σt<1 对 `p·Σt−t` 差 0 而对 `p−t` 差 1.38e-1；11 个策略标签与 `linalg`/`clipGrads` 位模式 0 差（50+67 闸门） |
| C3 | RL 算法复刻（A1–A5） | 🟡 | **A1** ✅（`iAlgorithm`+`Sample`+`Batch`+`BC`，89 闸门，`3cc15da`）；**A2** ✅（`Dqn`+`DoubleDqn`，154 闸门，`48570e1`，Polyak τ=0.5 相对误差 **0.000e+00**、Double 与 DQN \|Δy\|=8.01507）；**A3 PG 家族 / A4 SAC / A5 PPO 未开始**；**A5b**（与旧实现直接对拍）待 chinesechess 能编 |
| C3-pre | A3 的前置缺口 | ⬜ | ①`iAlgorithm` 缺 `addSample/clearBatch` 进契约、**参数分组**（actor/critic）、确定性 `actGreedy()`、save/load；②`batch.h` 缺 `ret/adv/oldLogp`（A5 ratio 必需）与逐行权重；③回放池应独立成 `alg/replay.h`（别塞进 Batch）；④`makeTdTarget` 缺"bootstrap 值外置"重载 |
| C4 | 动作维度注入（`8100` 这类常量） | 🟡 | 新代码已不硬编码（`alg/*` 有反例闸门，`selfplay.h` 命中 4 为既有基线）；老棋 Net 的 `stateDim=1280/actionDim=4096/boardSquares=64` 已隔离到 `nn/legacy/` |
| C5 | `layers/` 全面切 `policies/` 标签 | ⬜ | 切换点：`activation.h:31/113/123`、`transformer.h:56/110/134`（`m_act` 需模板化）、`token_moe.h:62`、`transformer_encoder.h:65`、`seq_transformer.h:77`、`moe.h:70/71`+8 处 switch、`optim/optimizer.h:131`；生产侧 `makeActivation` 只有 2 个调用点。**改完必须重跑 GPU 四条对拍闸门** |
| C6 | `loss` 的归约标签接入 | ⬜ | `template<class Reduction> ...` 会动 6 个 loss 头；建议与 C3 同轮做 |
| C7 | `EvalPlan` 偏移打包 / 分支合并建模 | ⬜ | 同 A5 |
| C8 | 删除 `nn/legacy/`（老棋 Net） | ⬜ | 已移入并标 `[[deprecated]]`（C4996 在 legacy 头内关闭，避免 184 条噪音）；使用者：`search/mcts.h`、`alg/selfplay.h`、`test_rlcore_alg`、`test_rlcore_nn`。**C3 完成即可删** |
| C9 | 循环单元 `layers/recurrent/` | ⬜ | 旧码 mamba 707 / gru 312 / lstm 614 / ssm 470 = **2103 行**，rlcore 尚无对应类（规则 9 目录树里留了 `recurrent/`） |
| C10 | 回放池与 PER | ⬜ | `alg/replay.h`（capacity 淘汰 + 均匀/按下标采样）+ `Batch` 逐行权重（优先回放、重要性采样、BC 降权都要用） |
| C11 | 诊断读数迁移 | ⬜ | 旧 `diag.h` 884 行（熵/CE/KL/覆盖率/负载 CV）尚未有 rlcore 对应物；`BatchStats` 只覆盖了很小一部分 |

## D. 工程接线与遗留破损

| # | 项 | 状态 | 读数 / 说明 |
|---|---|---|---|
| D1 | **`chinesechess` 编译不过** | 🟡 分批中 | 批次1-3 已清零 18 个文件（门面 1140→0、`layer.h` 816→0、8 个小文件 36→0）。**剩余 13 文件**：`attention.hpp` 336、`net.hpp` 198、`conv2d.hpp` 104、`lstm.cpp` 99、`mamba.cpp` 87、`gru.cpp` 64、`bcq.cpp` 26、六个小头 ≤9。`RL_CORE` 未到 0（可见错误行 1340→**938**，唯一 file:line 去重 160→**430**）。**M2/M3/M4 未测**（CHESS_CORE/chess/test 都静态依赖 RL_CORE） |
| D1a | v1→v2 的两条语义断裂 | ✅ 口径已定 | ①构造：v1 零填充、新 Tensor 的 `init()` **不填零** ⇒ 一律 `zeros`；②拷贝：v1 深拷贝、新 Tensor 共享 Storage ⇒ 一律 `clone()`。7 条具体陷阱见 `tensor_v1_to_v2_semantic_breaks_2026_12.md`（最狠：`convdqn.cpp:97` 的 TD 目标写进前向输出 ⇒ **梯度恒 0 且不报错**） |
| D1b | D1 的推进策略 | 🟡 | `ppo.cpp`(2782 行) 与 `seq_transformer.hpp`(2070 行) **不在 D1 里逐行改名**，随 C3/A5 重写；其余按"≤26 条的小文件 → `net.hpp`（codec 前缀）→ `conv2d.hpp` → `attention.hpp`（需单独设计，v1 就地 reshape）"清 |
| D2 | `intlchess` 未接 rlcore | ⬜ | 独立构建，仍用旧框架 |
| D3 | 棋侧接线试点 | ⬜ | `SparseMoE` → `layers::Moe`、`ConvResNetExpert` → `layers::ConvResNet` 的薄包装与对拍 |
| D4 | P-A3 稀疏状态 | ⏸ | 按用户指示延后评估 |
| D5 | 文档台账同步 | 🟡 | `architecture.md` §6/§6.1/§7 已更；`migration_from_srcrl_2026_12.md` 的进度表未随 C1–C8 更新 |

## E. 工程质量与流程遗留（本轮新增，均为真实教训）

| # | 项 | 状态 | 说明 |
|---|---|---|---|
| E1 | **flaky 测试** | ✅ 已修 + 流程升级 | `rlcore_gpu_token_moe` 约 15% 概率失败，根因 `layers/token_moe.h` 首分配 `m_xSum` **只 allocate 未清零** → aux 门控梯度带垃圾（读数 `参考=8.89e+30`）。修：一行 `fill(0.0f)`，失败率 **3/20 → 0/20**，判据未动。**流程升级：验收必须 `ctest` 连跑 3 轮逐轮报**，单次全绿不算数 |
| E2 | 编码闸门放过**双编码乱码**文件 | ⬜ | `chinesechess/src/rl/tensor.hpp` 等历史文件是"UTF-8 里装了 GBK 乱码"，闸门仍报 OK（如"銆愬凡鐭ョ牬鍧?…"）。需单独一轮看清闸门判定逻辑再清，否则容易把 700+ 文件卷进来 |
| E3 | **规则 1 违规记录**（本会话两次） | 已记录 | ①父 agent 用 `Set-Content` 改 `test_rlcore_gpu_transformer.cpp` → 中文注释双编码 + 破坏一个引号，已用 `write` 重写恢复；②子代理用 `python -c` 原地改写 `test_rlcore_dqn.cpp` 做重命名（违反），事后核验完好（1775 行/结构齐全/零告警/154 闸门全绿）。**后续只允许 `edit`/`write`/`safe_replace.py`** |
| E4 | 差分闸门必须在 **double 域**扰动 | ✅ 已入档 | float 域扰动对 log 类损失会给 2e-3（`(eps/p)²/3` 截断）、softmax 会给 1.3e-3（float 舍入）的**假差**；换 double 域 + 对 double 参考值函数求差分后同批梯度降到 1e-8 量级（已写进 `architecture.md` §7） |
| E5 | 旧实现口径差异待补对拍 | ⬜ | 已量到的三处：`bc`：旧 logits 梯度 `π−t` **只在 Σt=1 成立**，一般式是 `π·Σt−t`（差 **2.44e-02**）；`dqn`：旧码在**全部 actionDim** 上 argmax bootstrap（128 槽位开局只覆盖 38 个合法格）；旧 `convdqn.cpp` **其实已是 Double DQN 形态**（与旧 `dqn.cpp` 口径分叉）。三者都要等 chinesechess 能编后补直接对拍（A5b） |
| E6 | 工程陷阱：`layers::Linear` 的 bias **零初始化** | ✅ 已记录 | 配 tanh 时"把全部参数取反"输出完全不变（`W₂·tanh(−W₁x) − b₂ = Q`，b₂=0）。构造"目标 ≠ 在线"的闸门时必须抬偏置，否则得到"两份恒等"的假绿 |
| E7 | 构建环境依赖 vcvars | ✅ 已记录 | 无 vcvars 时 `cmake --build` 报"找不到 cmath"；所有构建命令都必须包在 `cmd /c 'call vcvars64.bat >nul && …'` 里 |
| E8 | 迭代器/便捷糖的归属 | ✅ 已定 | rlcore 的 `Tensor` **不加**数值/便捷成员（规则 9 成员边界）；棋侧只允许**纯转发**糖（现仅 `RL::flatten`、`RL::copyValuesFrom` 两个） |

---

## 建议顺序（按"阻塞面 × 成本"排）

1. **C3-pre**（半天量级）：补 `iAlgorithm` 的 `addSample/clearBatch/参数分组/actGreedy` + `alg/replay.h` + `batch.h` 的 `ret/adv/oldLogp` 与逐行权重 —— 不先做，A3/A4/A5 会各复制一份批入口与参数分组（规则 9 的重复实现问题重演）。
2. **C3 的 A3 → A4 → A5**：PG 家族 → SAC → PPO（PPO 复用前面全部积木）。
3. **D1 剩余 13 文件**：小文件 → `net.hpp` → `conv2d.hpp` → `attention.hpp`；`ppo.cpp`/`seq_transformer.hpp` 交给 A5 重写，不重复迁。
4. **C8 删 `nn/legacy/`**（A5 完成后即可）。
5. **C5 切标签 + C6 归约标签**（两者同轮做，改完必跑 GPU 四条对拍）。
6. **B4/B5/B6 设备侧补齐**、**C9 循环单元**、**C11 诊断读数**。
7. **E2 编码闸门**、**D2/D3/D5**、**D4（⏸ 等指示）**。

## 本轮已验证的锚点（供后续对照，别退化）

- `ctest`：**33/33**（连跑 3 轮全绿）；编码闸门 **752 文件 OK**
- 设备直通：Transformer 38 / MoE 230 / TokenMoE 162 / ConvResNet 143 项闸门全绿
- 框架：EvalPlan 22 / LayerGraph 49 / loss 50 / policies 67 / select 152 / td 147 / bc 89 / dqn 154
- 未接入设备侧的性能结论：**全部比 CPU 慢**（详见 A4、B1–B3 行）
