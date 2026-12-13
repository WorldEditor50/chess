# D3 评估：棋侧接线试点（`SparseMoE` → `layers::Moe`、`ConvResNetExpert` → `layers::ConvResNet`）

> 结论先行：**不建议现在做，也不建议按"试点"做**。规则 10 要求先评估 —— 实测下来
> `SparseMoE` 在棋侧有 **24 个文件、约 200 处引用**，且它承载着"负载均衡 aux + loss-free
> 偏置 + 实时路由探针 + 按前向来源拆分的计数"四件 `layers::Moe` 至今没有的能力。
> 换实现 = 动 5 个 agent 的成员类型与**权重文件结构** ⇒ 旧权重不可加载。
> 下面四段按规则 10 写：现状测绘（实测数字）→ 落点与契约 → 分阶段计划 → 风险与待决策。

## 一、现状测绘（2026-12 实测，全是计数不是印象）

`SparseMoE<Expert, E, TopK>`（`chinesechess/src/rl/sparse_moe.hpp`，1 085 行）的引用面：

| 文件 | 引用数 | 角色 |
|---|---|---|
| `ppo.cpp` / `ppo.h` | **43 + 8** | actor/critic 的 MoE 专家池、学习循环里调 `learnFromReplay`/优化器/aux |
| `sacazmoetbagent.cpp` / `.h` | **25 + 2** | 三视图 MoE + `auxLossCoef` |
| `dqnmctsmoetbagent.cpp` / `.h` | **21 + 3** | 同上（DQN 侧） |
| `sacazmoemlpagent.cpp` / `.h` | **19 + 1** | MLP 专家变体 |
| `sacazlegacyagent.cpp` / `.h` | **13 + 1** | 还原版口径 |
| `dqnabagent.cpp` / `.h` | **13 + 1** | 棋盘级 MoE |
| `sac.cpp` / `sac.h` | **12 + 2** | SAC 侧 MoE |
| `bcdqnagent.hpp` / `chessboard.h` / `chessboard_diagnostics.cpp` / `ppomctsconvagent.h` / `ppomcts_agent.cpp` / `sacazagent.*` / `concat.hpp` / `ilayer.h` / `moe.hpp` / `seq_adapter.hpp` | 各 1–4 | 类型别名、诊断、探针、适配层 |
| **合计** | **24 个文件 / 约 200 处** | |

`ConvResNetExpert`（`chinesechess/src/rl/conv_resnet.hpp`，12 处定义 + 使用，另 `ppo.cpp` 3 +
`ppo.h` 6 + `mainwindow.cpp` 1 + 探针 4）—— 比 `SparseMoE` 小一个量级，但同样在
**权重存盘结构**里（agent 的结构指纹包含专家类型）。

**关键事实（决定了这不是"试点"）**：
`chinesechess` 侧 `SparseMoE` 的能力面**严格大于** `rlcore::layers::Moe`：

| 能力 | `rl/core/rl/sparse_moe.hpp` | `rlcore::layers::Moe` |
|---|---|---|
| top-k 路由 + 门控（线性 / MLP） | ✅ | ✅ |
| 负载均衡 aux 梯度 | ✅（平均场 + 逐 token 精确两口径 **+ 回报损失值**） | ✅（D2''③ 之后同样两口径 + 值） |
| loss-free 偏置（无梯度控制回路） | ✅ `biasGate`/`updateLossFreeBias` | ✅ |
| **实时路由探针**（界面呼吸灯） | ✅ `MoERouteProbe`（seqlock，测试 100 项钉住） | ❌ |
| **训练/推理拆分计数**（`usageSnapshotSplit`） | ✅ | ✅ |
| 模板化专家类型（`SparseMoE<MlpExpert,E,K>` / `<ConvResNetExpert,...>` / `<TransformerBlock,...>`） | ✅ | ❌（运行期 `ExpertFactory`） |

也就是说，"试点"要先把**探针**与**专家类型的表达方式**搬过去，否则换完就丢功能。

## 二、落点与契约（若将来要做）

* `layers::Moe` 需要先补两项能力，且都在**新类/新接口**里加（规则 9：变体靠新增类，
  不给老类加模式开关）：
  1. `iMoeProbe`（路由快照的 seqlock 发布/读取）：`SparseMoE::MoERouteProbe` 的语义
     ——只写原子成员、读侧无锁、序号单调；对应测试（`test_sparse_moe` 的 [11] 节 12 项）
     全程平移；
  2. `Moe::usageSnapshotSplit()`：`chinesechess` 已有，`layers::Moe` 也有（`m_usageTrain`），
     只需核对口径（本评估已核对：两者都按"训练批边界累计"，一致）。
* **专家类型**：`layers::Moe` 用 `ExpertFactory`（运行期）；棋侧 5 个 agent 用的是**编译期**
  模板参数。改运行期会让"专家类型"从类型系统里消失 ⇒ 结构指纹要重算，旧权重拒载。
* **权重格式**：`agent_weights` 的结构指纹含 layer 类型名与参数个数；换类之后
  同一份配置的指纹会变。若要兼容，必须写 3 个迁移函数（moe/convresnet/两者的组合）。

## 三、分阶段计划与每阶段验收（若拍板要做）

| 阶段 | 内容 | 验收 |
|---|---|---|
| D3-a | `layers::Moe` 补 `iMoeProbe` + 探针测试（把 `test_sparse_moe` 的 [11] 节平移） | rlcore `ctest` 全绿；探针读数与 `SparseMoE` 版**逐位相同**（同一批前向） |
| D3-b | `SparseMoE<Expert,E,K>` 改成 **`layers::Moe` + 模板薄壳**（保留棋侧模板参数，内部委托） | 5 个 agent 的既有测试全绿：`test_sparse_moe` 100+ 项、`test_sac`、`test_sacaz`（3 变体）、`test_dqnmcts_moe`、`test_ppomcts` |
| D3-c | 迁移函数：旧权重 → 新类（结构指纹 v1 → v2） | 同一份旧权重加载后前向**逐位相同**（探针 + 10 个随机局面） |
| D3-d | `ConvResNetExpert` → `layers::ConvResNet` 同样三步 | 同上 + `test_conv_resnet` 32 项 |

**每阶段必须**：构建 FAILED 0 + 该 agent 的测试通过 + 权重对拍读数（规则 2/规则 4）。

## 四、风险与待决策

1. **这不是"试点"而是一次全量替换**：24 个文件 / 约 200 处，5 个 agent 的成员类型与
   存盘指纹都会变。原计划写的"试点"低估了它（本评估更正）。
2. **必须先补探针能力**，否则界面"哪个专家在工作"会静默失效 —— 这是唯一会**被用户
   直接看到**的回退。
3. **旧权重不可加载**（结构指纹变）⇒ 需要人拍板：是否接受、还是先写迁移函数（D3-c）。
4. **收益**：`rlcore` 侧已有 GPU 版 MoE（B5/B6）与设备直通；但棋侧 MoE 目前**没有**走
   设备路径（`SparseMoE` 是 CPU 实现）。所以 D3 的真正收益是"将来能切 GPU"，
   而不是"现在更快" —— 而 GPU 版 MoE 的收益需要棋侧先有设备直通的训练循环（现状：
   只有 `probe_gpu_*` 探针在量）。
5. **建议**：D3 单独排一轮；先做 D3-a（探针进 `layers::Moe`，纯增量、零风险），
   再决定 D3-b 是否值得。
