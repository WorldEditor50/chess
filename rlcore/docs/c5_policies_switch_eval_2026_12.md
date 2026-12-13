# C5 评估：`layers/` 全面切 `policies/` 标签（规则 10 的样板）

> 结论先行：**本轮不建议动手**。C5 是一次"横跨两个工程 + 全部算法类"的结构性重构，
> 而它要换掉的开关**只有 19 处、且集中在 3 个文件**；收益是可读性与"新变体不改老路径"，
> 风险是 8100 行棋侧代码的调用点要跟着改。按规则 10 先写评估，等排期与拍板。

## 一、现状测绘（2026-12 实测，全部为计数而非印象）

| 读数 | 值 | 取法 |
|---|---|---|
| `policies/policies.h` 现有标签 | 4 个激活（`Gelu`/`Relu`/`Tanh`/`Identity`）+ 2 个门控（`GateSoftmax`/`GateLogistic`）+ 2 个归约（`ReductionSum`/`ReductionMean`）+ 1 个裁剪（`ClipNone`） | 读头文件（211 行） |
| `ActKind::` 引用总数 | **18 处**（C5 形态 B 落地后仍是 18 —— 表只换了"标签→实现"的出处，没动调用点） | `rg 'ActKind::'` 全仓 |
| 引用到它的文件数 | **9 个** | 同上按文件去重 |
| `makeActivation(` 调用点 | **5 处**：`rlcore/src/layers/activation.h`（自己）、`layers/transformer.h:60`、`nn/layer_graph.cpp:183`、`alg/bc.h:240`、`alg/dqn.h:584` | `rg 'makeActivation\('` |
| `activation.h` 里的分支 | **2 个 `switch` / 6 个 `case`**（`makeActivation`、`actKindName`）—— 2026-12 收口轮**已换成一张表**（`actSpec()`），见 §五 | `rg 'switch \(kind\)'` |
| `moe.h` 里 `GateActivation::`/`GateStructure::` | **13 处**（其中 4 处是 `if (m_gateAct == Softmax)` 的分支：前向、反向、两种 aux 梯度） | `rg 'GateActivation::|GateStructure::'` |
| 其余切换点 | `transformer.h:56/110/134`、`token_moe.h:62`、`transformer_encoder.h:65`、`seq_transformer.h:77`（都是 `ActKind` 透传） | 台账 C5 行 |

**关键事实**：生产侧真正"选激活"的地方只有 5 个调用点，其余全是**透传**。
也就是说 C5 的爆炸半径主要来自"透传签名的类型改变"，而不是"逻辑分支改写"。

## 二、落点与契约

两种形态，成本差一个量级：

* **A（模板化，收益最大）**：`template <class Act> class Transformer` / `TokenMoEFFN<Act>`，
  `ActKind` 只在**装配层**（`policies::activationTag(ActKind)` → `using`）出现一次。
  变体靠新类/别名，生产路径零分支。代价：所有持有这些层的类都要模板化，
  `iLayer` 指针数组、`nn/layer_graph.cpp` 的参数桥、`alg/*` 的构建代码都要改，
  棋侧 `proxy`/`ppo`/`sac` 的成员类型也变。**估 6–10 个提交、每步都要重跑全套闸门。**
* **B（薄策略标签，收益中等）**：保留 `iActivation` 虚接口，但把"6 处 switch"
  收成**一张静态函数表**（`actFns(ActKind)` 返回 `{f, df, name}` 指针），
  `activation.h` 里不再有按 kind 的分支。变体 = 表里加一项。
  代价：只改 `activation.h` + 5 个调用点之一；棋侧零改动。**估 1 个提交。**

## 三、分阶段计划与每阶段验收（若选 A）

| 阶段 | 内容 | 验收 |
|---|---|---|
| C5-a | `policies::activationTag<ActKind>()` + `using` 别名，**先只用于新代码** | rlcore 构建 + `ctest` 45/45；两个工程"no work to do"（说明还没接进生产路径） |
| C5-b | `activation.h` 的 6 处 switch 收成函数表（形态 B 的内容） | `test_rlcore_layers`/`rlcore_composite` 全绿 + 逐位对拍（新表与老 switch 必须**逐位**相同） |
| C5-c | `Transformer`/`TokenMoEFFN`/`TransformerEncoder`/`SeqTransformer` 模板化 | GPU 五条对拍闸门（Transformer 45 / 编码器 36 / MoE 384 / TokenMoE 290 / ConvResNet 143）全绿 |
| C5-d | 棋侧 `makeActivation` 调用点改别名；跑快速 ctest 40/40 + `test_sac`/`test_mamba_fd` | 规则 2 提交 |

**每阶段的硬门禁**：GPU 五条对拍必须全绿（C5 行原话）；任何一步读数退化就回退该步。

## 四、风险与待决策

1. **棋侧爆炸半径**：`chinesechess/src` 里 `ActKind::` 的引用都集中在 agent 构建处；
   若选 A，`PPO`/`SAC` 等类的成员类型会变（`Transformer*` → `Transformer<Gelu>*`），
   而这些类都有权重存盘/加载路径 —— 结构指纹会跟着变，旧权重不再兼容。
   **这是需要人拍板的第一条**：是否接受"旧权重不可加载"。
2. **收益与成本不成比例**（本轮判断）：19 处开关 vs 6–10 个提交 + 一次权重兼容性破坏。
   建议先做形态 B（1 个提交、零棋侧改动），把 A 留到"确实要新增激活变体"时。
3. **与 C6 的关系**：C6 已经把 `loss/` 的归约做成**运行期标签**（`Reduction`）——
   这是同一件事在 `loss/` 上的先例：**运行期标签 + 默认值不变** 就足以消除"口径靠记"
   的问题，而不必模板化。C5 也可以走同一条路（`ActKind` 已经是运行期标签，缺的只是
   "把 switch 收成表"）。
4. **D3（棋侧接线试点）**：`SparseMoE` → `layers::Moe`、`ConvResNetExpert` → `layers::ConvResNet`
   属于"换实现"，会动棋侧训练路径与权重文件；与 C5 同属"需要人拍板"的一类，本轮不动。
5. **C12（RL 算法是否只留游戏）**：只做评估、不改代码；结论已在 `unfinished_2026_12.md`
   第三节列出，等拍板。

## 五、本轮结论

* **不做 A**（模板化）：动因不足（19 处开关）+ 破坏权重兼容 + 6–10 个提交。
* **B 已落地一半（G44）**：`activation.h` 的 2 个 `switch` / 6 个 `case` 换成一张
  `actSpec(ActKind)` 表（三列：`label` / `policyName` / `make()`），并补了第 4 个标签
  `ActKind::GeluErf`（追加在末尾 ⇒ 0/1/2 序号不变，`token_moe` 的 int 映射照旧）与
  `policies::GeluErf`。闸门在 `test_rlcore_policies` 的 [G] 节（12 项）：
  两列名字与 `policies::*::name()` 逐项一致、`makeActivation(k)` 与直接构造的类
  **前向/反向逐位相同**（`memcmp`，不是容差）、未知序号 `makeActivation` 抛异常而
  `actKindName` 仍返回 `"?"`。该套 **93 项 / 0 失败**，rlcore `ctest` **45/45**。
* **B 的下半部分（`moe.h` 的 4 处门控分支）仍待做**：同样可以收成一张
  `gateFns(GateActivation)` 表；它只是"少 4 个分支"，收益小于风险（门控在热路径上，
  且 `GateStructure` 的线性/MLP 分支是**结构性**的，属于形态 A 的范围，不该混进来）。
  建议与"确实要新增门控变体"时一起做。
* 本文档最初的四段评估保留，只更正了 §一 的两处实测数字（原写"`activation.h` 6 处
  switch"，实际是 2 个 switch / 6 个 case；`moe.h` 的 13 处里有 4 处是分支）。

---

## 六、形态 A 已落地（2026-12，用户拍板："要 6–10 个提交，且接受结构指纹变"）

§五 的"不做 A"是当时的排期判断；用户在下一轮明确要求做 A，并接受它带来的
"agent 成员类型变 ⇒ 结构指纹变、旧权重不可加载"这一代价。实际落地用了 **5 个提交**
（评估里估 6–10 个），每个提交都单独跑闸门：

| # | 提交 | 内容 | 闸门读数 |
|---|---|---|---|
| A1 | `58d7609` | `FeedForward` 从 `transformer.h` 拆到 **`layers/ffn.h`**，`FeedForward<ActTag>` 模板化；`makeFeedForward(ActKind,…)` 成为装配层唯一枚举分派点；`TaggedFeedForward` 改成派生薄类（两条路只剩一份实现） | rlcore `ctest` 46/46；`test_rlcore_policies` 93/0（[E] 三标签 paramCount 280=280、前向/反向/梯度 1e-6） |
| A2 | `8a0783d` | `Transformer<ActTag>` 模板化（构造里**不再有 `ActKind`**），`makeTransformerOf<Act>()` + `makeTransformer(ActKind,…)`；`TransformerEncoder` 的栈改 `unique_ptr<iLayer>`、`setCausal` 走闭包 | 46/46；`test_rlcore_transformer` 78/0（含因果两向、编码器 FD）、`test_rlcore_layer_graph` 49/0（1152=1152） |
| A3 | `b757e89` | `TokenMoEFFN<ActTag>` 模板化 + 新接口 **`iTokenMoE`**（只含非数值控制面，不给 `iLayer` 加 MoE 语义）；专家池 `unique_ptr<FeedForward<ActTag>>`；装配层 `makeTokenMoeFFN` | 46/46；`test_rlcore_tokenmoe` 37/0、`test_rlcore_gpu_token_moe` 290/0（三激活对拍） |
| A4/A5 | `957f0fd` | `TransformerEncoder<ActTag>` 与 `SeqTransformer<ActTag>` 模板化（构造里无枚举）、`makeTransformerEncoder`/`makeSeqTransformer` 收口；测试侧用 `makeEnc`/`makeSeq` 走装配层再转具体类型 | 46/46；`test_rlcore_seqtransformer` 22/0（91,731）、`test_rlcore_gpuencoder` 36/0、`test_rlcore_gputransformer` 45/0 |
| A6 | 本文与台账那一条 | 引用面核对 + **权重兼容性闸门**（见下） | `test_rlcore_nn` **49/0**（新增三骨干 roundtrip）；intlchess `ctest` 7/7 |

### 6.1 "`ActKind` 只在装配层"的实测引用面（`rg 'ActKind' rlcore/src`）

| 位置 | 条数 | 性质 |
|---|---|---|
| `layers/activation.h` | 5（枚举定义 + `actSpec`/`makeActivation`/`actKindName`） | **枚举的家**；`makeActivation` 仍给"激活当一层用"的场景（BC/DQN 的 `seq->add(...)`） |
| 装配层 5 个 `make*` | `makeFeedForward` / `makeTransformer` / `makeTokenMoeFFN` / `makeTransformerEncoder` / `makeSeqTransformer` 各 4 个 `case` | **唯一**按激活枚举分派的地方 |
| `nn/layer_graph.{h,cpp}`、`alg/{bc,dqn}.h` | 6 | 运行期**配置字段**（`NetConfig`/算法 cfg 的 `act`），最终都汇到装配层 |
| `backends/gpu/token_moe.*` | 4 | 设备侧的 `int` 序号映射（注释说明"= `layers::ActKind` 序号"） |
| `layers/{ffn,transformer,token_moe,transformer_encoder,seq_transformer}.h` | **0 个类成员**（只剩注释） | 类里再没有 `ActKind` 参数或成员 |

**结论**：`layers/` 的类全部"激活在类型里"；`ActKind` 只在装配层 + 配置字段 + 设备序号
三处出现，且每一处都是"一次映射"。`moe.h` 的 4 处门控分支仍按 §五 的判断留到
"确实要新增门控变体"时再做（`GateStructure` 的线性/MLP 是**结构性**的，属另一形态）。

### 6.2 结构指纹与旧权重：实测**没有变**

评估阶段的担心是"模板化 ⇒ 成员类型变 ⇒ 权重结构指纹变 ⇒ 旧权重拒载"。实测下来
**rlcore 这条路上没有发生**，原因是：

1. 生产路径的激活标签**本来就是 `Gelu`**（`ActKind::Gelu` 的默认值，也是 `Transformer`
   构造的默认实参）。序列化口径 `model/checkpoint.h` 的指纹 = `backbone` 名字 +
   10 个维度 + `paramCount`，**不含"激活是枚举还是模板"这一层**；
2. 参数登记顺序在模板化前后**逐项相同**（`ln1 → attn → ffn(up, act, down) → ln2` 等），
   `TaggedActivation` 与旧的 `Gelu` 层都无参数；
3. 所以同一份配置的 `paramCount` 不变，扁平参数缓冲区逐位可比。

闸门（A6 新加，`test_rlcore_nn` 的 [roundtrip] 段）：三种骨干各做一次
"存 v2 → 用**不同种子**新建 → 载入 → 前向"：

| 骨干 | paramCount（存前 / 载后） | 前向逐位相同 |
|---|---|---|
| MLP | 44453 / 44453 | ✅ |
| Transformer | 4461 / 4461 | ✅ |
| MoE | 6953 / 6953 | ✅ |

另外 `test_rlcore_composite`（47 项）继续用 `test/data/golden_*.dat`（**v1 格式**，
迁移前生成）对拍三骨干；intlchess `ctest` **7/7**（`test_intl_nn` 里也是存载往返）。

**真正会变指纹的是"换标签"**：把某个 block 从 `Transformer<policies::Gelu>` 换成
`<policies::GeluErf>` / `<Tanh>` 时，`paramCount` 与参数顺序可能相同但**数值语义不同**，
旧权重会"载得进去、算得不对" —— 这正是 `test_rlcore_policies` 的 [E] 节（两标签对拍）
钉住的那条边界。落盘格式目前**不记激活标签**，所以这条要靠配置侧保证；
要不要把标签写进元数据属于下一轮的决定（见 `backlog_2026_12.md` 的 C5 行）。

### 6.3 代价与遗留

* 代码量：`layers/` 新增 `ffn.h`（约 160 行）、`moe_probe.h`（D3-a，约 190 行），
  `transformer.h` 净减约 60 行（`FeedForward` 搬走）；测试侧 6 个文件合计改动约 120 行。
* 未被模板化的边界（有意保留）：`alg/{bc,dqn}.h` 的 `cfg.act`（运行期配置）、
  `nn::makeMlp`（激活是**单独一层**，走 `makeActivation`）、GPU 设备侧的 `int` 激活序号。
* **棋侧（8100 行）这轮没动**：它用的是自己的 `rl/token_moe.hpp` / `rl/transformer.hpp`，
  与 rlcore 的模板层没有 include 关系；D3 的接线仍在"待拍板"。

