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

- **C5** `layers/` 切 `policies/` 标签 —— ~~评估已完成，本轮不动手~~ → **✅ 形态 A 已落地（用户拍板，5 个提交）**：
  `FeedForward<ActTag>`（`layers/ffn.h`）→ `Transformer<ActTag>` → `TokenMoEFFN<ActTag>`
  （+ `iTokenMoE` 接口承载非数值控制面）→ `TransformerEncoder<ActTag>` / `SeqTransformer<ActTag>`；
  `ActKind` 现在**只出现在装配层** 5 个 `make*`（每个 4 个 case）+ 配置字段 + GPU 序号，
  `layers/` 的类成员里 **0 处**。**权重兼容没坏**（实测，见 `c5_policies_switch_eval_2026_12.md` §6.2）：
  指纹 = `backbone` 名字 + 10 维 + `paramCount`，生产路径一直是 `Gelu`，参数登记顺序逐项相同；
  新闸门 `test_rlcore_nn` [roundtrip]：MLP 44453 / Transformer 4461 / MoE 6953 三种骨干
  "存 → 不同种子新建 → 载入 → 前向"逐位相同，intlchess `ctest` 7/7。
  遗留：`moe.h` 的 4 处门控分支（结构性，等新增门控变体时做）；"激活标签要不要写进落盘元数据"
  是一个下一轮的决定（现在换标签会"载得进去、算得不对"）
- ~~**C6** `loss` 的归约标签接入~~ —— **✅ 已完成（台账 G38）**：新增 `loss/reduction.h`（`Reduction{Mean,Sum}`
  + `reductionDivisor`），六个 loss 各带 `reduction` 成员，**默认值 = 改动前口径**（Mse/Huber/Entropy=Mean、
  CE/SoftmaxCE/KlDiv=Sum）⇒ 行为不变；`test_rlcore_loss` 新增 [E] 节 19 项钉住"Sum 与 Mean 只差自然计数"
  （Mse/Huber value rel 3.09e-08 / 2.74e-08，分布型 rel 0），该套 **69 项 / 0 失败**
- ~~**C7** `EvalPlan` 偏移打包 / 分支合并建模~~ —— **✅ 评估完成（G34）：偏移打包收益为 0**
  （两分支+合并的图 `peak/bound = 1536/1536 = 1.0000`、递减链 `768/768 = 1.0000`），
  槽级 best-fit 复用已达理论下界；剩余只可能是"多区间生命周期"或层级分支合并建模，当前无动因
- ~~**A5** `EvalPlan` 只到槽级复用~~ —— 同 C7（已量到下界）
- ~~**A1** LayerNorm 的 γ/β 与 3 个 bias 仍在主机标量~~ —— **✅ 已完成（台账 G40）**：
  `DeviceTransformer` 与 `DeviceTB` 的 γ/β/3 个 bias 都做成**设备常驻副本 + 脏标记**
  （主机仍是权威值），后端加 `layernorm_forward_dev`/`layernorm_backward_dev`/`add_bias_dev`；
  闸门用新计数器 `gpu::host_vector_upload_count()`：连跑 2 步训练上传 **0** 次、
  `setParams` 后一次前向恰好 **+7**，正对照证明计数器会动
- **A2** 内核启动 10–19 µs 偏高（已 −29%，再压需大内核或命令缓冲）
- ~~**B4** 设备侧 `TransformerEncoder` / `SeqTransformer` 的组装与对拍~~ —— **稠密同构编码器 ✅ 已完成（G41）**：
  新增 `gpu::DeviceEncoder`（位置嵌入 `vec_add` + N×`DeviceTransformer` + 收尾 LN，**无新内核**），
  闸门 `test_rlcore_gpu_encoder` **36 项 / 0 失败**（三种配置对拍 CPU，前向判据比 0.02–0.04、
  dX ≤0.10、抽查两层 gWq 与收尾 gγ/gβ ≤0.02、`dL/dpos == dX`）；评估见
  `rlcore/docs/b4_device_encoder_plan_2026_12.md`。**未做**：异构 `SeqTransformer`（共享 π/v、
  KV 缓存）与"每层 FFN 换成 TokenMoE"的编码器变体（积木已有，单列下一轮）
- ~~**D2''** 口径差异清单余项~~ —— **✅ 六条全部关闭**：② MoE 的 top-k **重归一化**已做成显式口径
  （`layers::Moe::setGateRenormalize`，前向 `g/Σg` + 反向 `(⟨dY,e_k⟩−⟨dY,y⟩)/Σg`），
  闸门在 `test_rlcore_moe` 的 [R] 节（恒等专家 ⇒ y≡x、正对照 |y_on−y_off|=0.3981、dX 对中心差分）；
  ③ aux 损失的两种口径也做成显式开关（`setAuxGradientMode`：默认 `MeanField` = 改动前口径、
  `ExactTokens` = legacy 的逐 token 精确公式），并**回报损失值**（`auxLossValue()`、
  `addAuxGradient` 返回 `coef·L_aux`）；闸门 `test_rlcore_moe` [S] 节 + `test_rlcore_tokenmoe` [4c] 节，
  读数见台账 G39
- **D3** 棋侧接线试点：`SparseMoE` → `layers::Moe`、`ConvResNetExpert` → `layers::ConvResNet`
  —— 评估已完成（`rlcore/docs/d3_game_side_wiring_eval_2026_12.md`）：实测 `SparseMoE<...>`
  在棋侧 **24 个文件、约 200 处引用**（`ppo.cpp` 43、`sacazmoetbagent.cpp` 25、
  `dqnmctsmoetbagent.cpp` 21、`sacazmoemlpagent.cpp` 19 …），而且棋侧 `SparseMoE` 的能力面
  严格大于 `layers::Moe`（多了**实时路由探针** `MoERouteProbe` 与**编译期专家类型**）。
  **✅ D3-a 已完成（`9dd8d8b`，纯增量、零风险）**：探针搬进 `rlcore/src/layers/moe_probe.h`
  （`RL::layers::MoeRouteProbe`），`layers::Moe` 加可选接线
  （`enableRouteProbe()`/`routeProbe()`，默认不分配 ⇒ 默认路径一个原子写都不做）；
  搬迁时抓到原版两处口径缺陷并修掉：①`publish` 只写前 n 槽 ⇒ 上一次的旧路由残留
  （读侧忘看 `picked` 就画"幽灵专家"），改成**全槽位写**；②`clear()` 不清 `seq_`
  ⇒ 复位后序号接着旧计数。闸门 `test_rlcore_moeprobe` **40 项 / 0 失败**（连跑 3 轮）：
  快照与实测门控**逐位相同**、序号单调、热度按时间衰减、logistic/MLP 门控、
  TopK≥E 的 dense 分支、并发 seqlock **发布 20000 次读到 3162–4467 次 / 不自洽 0 次**。
  **待拍板**：D3-b（`SparseMoE` → `layers::Moe` 模板薄壳）/ D3-c（旧权重迁移函数）/
  D3-d（`ConvResNetExpert` → `layers::ConvResNet`）—— 每步都要 5 个 agent 的既有测试全绿
- **D1b** `ppo.cpp` / `seq_transformer.hpp` 改走"只在编译不过处最小改动"

## 二、待验证 / 未收口（不是代码问题，但没有读数不能关）

| 项 | 现状 |
|---|---|
| `test_ppomcts` | ✅ **全量已收口：24/24 节 PASS、exit 0、2963 s（49:23）**。停滞被证伪（G35）+ 慢因修掉（G36）：① 节级跑表显示每节**墙钟 == CPU**（100% 饱和），G29 的"长时间仅增 9 s"是采样口径问题；② 单步成本拆分把 97.6% 定位到**优化器**（`applyGradients` = 6941/7114 ms），根因是 `RMSProp`/`Adam` 每元素 6 次非内联 `flat()` ⇒ 修完后 `trainStep` **7113.9 → 645.3 ms（11.0×）**、节 6 墙钟 **550.7 → 120.2 s**，`probe_rmsprop_exact` 的 golden 对拍证明**逐位不变**（四组 w/v FNV 全部相同）。节级成本（修前）：`1 推理 22 s`、`2 自对弈 1002 s`、`3 vs 随机 809 s`、`4 vs MCTS 15 s`、`5 稀疏 MoE 96 s`、`7-11` 合计 34 s。**本轮（G42 之后）的节级复跑**（跳过已知最慢的 2/3/6）：`1 21.3 s`、`4 14.4 s`、`5 42.0 s`（G36 之后从 96 s 降下来）、`7 0.0 s`、`8 2.5 s`、`9 2.5 s`、`10 21.0 s`、`11 6.4 s`、**`13 镜像增广 13.7 s（平面不一致 0 格、非对称 42 格）`—— 全部 PASS**；**`12 回放路径` 也已收口（G43）**：原来单跑 >30 分钟，加节内跑表后定位为"慢"而不是"挂死"（每轮 `learnFromReplay(64,2)` = 128 条样本一轮 22 s；`[c]` 要跑 128 次全参数 trainStep，642.8 ms/样本），把每轮样本数降到 `(16,1)`、`[c]` 两侧都降到 16 条之后：**§12 189.1 s / PASS**（`p(target0) 0.000128 → 0.551153`、`V=0.730`（目标 0.75）、批量路径 **2.56× 便宜 per sample**）|
| `test_sacaz` | ✅ **已修复并转绿**（台账 G32/G32b/G33）：① 越界写（掩码/π 用错类的 `ACTION_DIM`）已改成各 agent 自己的维度；② 4 项"配置漂移"断言（TB 头数隔离测量要 1263、`h0` 别名假失败、还原版按它自己的 `ALIGNED_REPR` 判、两支状态维不同时 SKIP）已修；③ **顺带抓到并修掉一个生产 bug**：`sacazagent/sacazmoemlpagent/sacazmoetbagent/sacazlegacyagent` 的 TD 目标与在线 Q 共享 Storage（共 7 处）⇒ **critic 梯度恒 0、critic 从不学习**（G19/G22 同根因的第 4 次出现）。读数：`[4]` 的 `Q(s,10)` **0.16553 → 0.16553 → 0.16553 → 0.45585**；`test_sacaz` **476 项 / 0 失败 / 1:06:10**，TIMEOUT 1800 → 5400 s |
| `test_match` | ✅ **已复跑**：**389 项断言 / 0 失败 / exit 0**（44:45；G32/G33 的 critic 修复之后重跑。G30 轮那次是 390 项 —— 少的那一项来自某个分支里被修掉的重复断言，失败数都是 0） |
| 权重兼容 / 棋力 | **权重兼容 ✅ 已实测**（C5 形态 A 之后没坏：`test_rlcore_nn` [roundtrip] 三骨干存→载→前向逐位相同，PF 44453/4461/6953；intlchess ctest 7/7）。**棋力 ✅ 已做第一轮对比**（`chinesechess/docs/agent_strength_eval_2026_12.md`）：只有两个 PPO 检查点可测（SAC/DQN 无非临时权重）；AB(depth2) 对所有 agent **20-0 全胜** ⇒ vs-AB 饱和；agent 之间：两个 PPO 检查点**显著弱于纯 MCTS**（60 局 25.0%/30.0%）；加 sims、vscale 都无效；根因读数 ρ=0.31–0.39、网络首选==搜索首选 **0%**。**本轮做出一处可测提升**：`leafHandBlend=1.0`（叶子值换成手工评估，默认仍是 0）使 agent 对纯 MCTS 由 **22.5% → 50.0%**（40 局、确定性协议，CI 不重叠）。仍未做：`leafHandK` 扫描、b=1.0 对 AB、GUI 默认值要不要改（需拍板） |
| **E2** | ✅ **已完成**（台账见 G32b 上方那段与 `check_text_encoding.ps1` 头注释）：实测全仓**没有**真的双编码损坏文件（最高是刻意引用样例的编码安全文档 3.5%；`tensor.hpp` 已 0 命中）；闸门改为"先剥掉围栏代码块/行内代码/引号样本，再按**逐行签名字符占比 ≥30%** 计数"，阈值 0.15/2 → **0.02/1**，自检反例（整篇损坏 12 行 → `[MOJIBAKE 86%]`、同一样例写在代码/引号/围栏里 → 0 命中）与全仓 811 文件全绿都在同一轮跑过 |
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
5. **台账文本 / 提交信息走 PowerShell 字符串时要防转义，而且中文会被整段吃掉**：`\u201c`、`\t` 曾被写坏（G23/G27 修过）。2026-12 收口轮又踩到一次更狠的：用 `$msg = @"…"@` 拼 C6 的 commit message 再 `Out-File` → `git commit -F`，结果 `git log --format=%B | Format-Hex` 里**所有中文都变成 `3F`（问号）**、首行还多一个 BOM —— 因为命令行文本在被 PowerShell 传给外部进程前已经过了一次 GBK 重编码。**做法**：多行中文提交信息一律先用 `write` 工具写成 UTF-8 文件，再 `git commit -F <文件>`，提交后用 `git log -1 --format=%B` 复核一遍（`--amend` 即可修正，不必改写历史）。
6. **规则 4 说的"两侧的值"是给**断言**用的，不只是给读数**：`test_mamba_fd` 的"零输入零初态 ⇒ y=tanh(b)"第一版按"有输入投影"的形状写，读数 1.015 是**断言错**而不是层算错 —— 印出 `tanh(b)` 与 `y` 两侧才发现 `x_proj = W_in·0 + b_in = b_in ≠ 0`。断言前先确认不变量在**这个形状**下成立。
7. **新闸门的第一个读数可能是 NaN**：`test_mamba_fd` 第一次运行整条序列 loss = `-nan(ind)`，根因是 `Tensor(a,b)` 被当累加目标（G13 的陷阱 A 在 `mamba.cpp` 还漏了 9 处）。"从没被任何测试引用过的代码"要按"很可能已经坏了"来对待，而不是按"大概是对的、只是没人测"。
8. **同一类根因修完必须全仓 grep**：v2 的"拷贝共享 Storage"这条坑已经出现**五次**（`sac.cpp` G19 → `dqnmctsmoetbagent.cpp` G22 → 2026-12 的 4 个 SACAZ agent G33 → `ppomcts_agent.cpp::mirrorPlanes` G37），每次都是"只修了报告的那一处"。修完要按**模式**再普查一遍。可复用的召回式（本轮实测）：
   `Tensor (target|tgt|y_t|td) = …q1o|q2o|onlineQ|out;`（TD 目标）、
   `^\s*(dst|ref|before|cur)\s*=\s*(src|…);`（"先赋值、再就地写"的副本语义）、
   以及**任何** `X = Y;` 之后紧跟 `X[...] = …` 的写法 —— 这三类覆盖了目前全部五处。
   **第 6 处（G42，2026-12 收口轮）是"变体"而不是同一句式**：`SparseMoE` 的
   `xSum = Tensor(d_model, 1)` 之后紧跟的是 `xSum[j] += x[j]`（**跨 forward 的累加目标**），
   缺的是首次清零 —— 所以召回式要再补一条：**任何 `Tensor x = Tensor(shape);` 之后被
   `+=`/`matmulAcc`/`acc` 类语义写的成员/局部张量，必须在分配后立刻 `fill(0)` 或改
   `Tensor::zeros`**。症状也不是"结果错"而是**约 1/6 概率随机错**（`test_sparse_moe` 的
   [6] 节读数在 `1.73e+13 / 1.06e+28 / 2.00e-01` 之间跳）；确定性复现手段是"撒同尺寸
   脏块再构造对象"（`test_sparse_moe` 的 [6b] 节）。
9. **断言写错与实现写错长得一样**：`test_mamba_fd` 的"零输入 ⇒ y=tanh(b)"（有输入投影时 `x_proj = b_in ≠ 0`）与 `test_sacaz` 的"h0 与 h1 相同"（v2 共享输出缓冲）都是**假失败**。判据：把断言两侧的值印出来，再问"这个不变量在**这个形状**下真的成立吗"。
10. **"用脚本批量改一行"这次又把文件毁了（我违反了规则 1）**：给 `test_ppomcts_main.cpp` 的 24 个 `runSection("N …")` 补节号时，我用 `Get-Content -Raw`（按 ANSI 解码）→ `-replace` → `Set-Content -Encoding utf8` 写回，结果整份文件**95% 的中文注释变成双重编码**、还多了 BOM（`check_text_encoding.ps1` 当场报 `[MOJIBAKE 95%]`）。**唯一救回来的是 git**（前一轮刚提交过，`git checkout --` 一条命令复原），这正好印证规则 1 与规则 2 是同一条：**"读全文 → 内存里改 → 原地写回"这个模式**在 PowerShell 里同样致命，哪怕只改一个 token。此后一律走 `edit`（锚点不匹配就报错、失败不落盘）。
11. **"全部通过"可能来自退化输入：C6 的 [E] 节第一版就是 `0 == 0`**：检查"Sum 与 Mean 只差自然计数"时，KlDiv 用的是"每行元素落在 (0,1) 但**行和不为 1**"的张量（`fillDeterministic` 直接当概率用）⇒ Σ t·ln(t/p) 为**负**、被 `kl.h` 的"负值截 0"吃掉，于是 `value(Mean)=value(Sum)=0`、`grad=0`，两项断言都"通过"。一眼看出问题的恰好是规则 4 要求打印的**两侧值**（`mean=0 sum=0`）——只印 `rel=0.00e+00` 就会被当成完美。修法：给 KlDiv 单独造**逐行归一化**的输入（`makeRowProb()`），并加一条"非退化闸门"断言 `KL > 1e-3`。**判据**：闸门里任何"期望非零"的量，都要同时断言它确实非零；"通过"不等于"被验证"。
12. **给台账表格插行时，"锚点吃掉下一行表头"会静默把两条记录并成一条**：本轮我在 `backlog_2026_12.md` 里插 G39/G42/G43 时，三次都把**下一行的表头当成了 `old_string` 的结尾**（例：`old_string` 写到 `| G41 | **B4：…** |` 就停，`new_string` 里却只写新行、没有把 G41 表头再写回去）⇒ 结果 G41 的正文被并到新行尾部，文件仍然是合法 Markdown、编码闸门也照样绿，只有**行数**和"行首是哪个 G"能看出来。**做法**：① 插行的锚点要取**上一行的行尾 + 下一行的行首**（两段都要在 `new_string` 里原样写回）；② 改完立刻用 `Select-String '^\| G4'` 数一遍行首编号，并搜 `'\| \| ✅'` 之类的合并残迹；③ 每次只插一行、立刻核对，不要连插三行再一起看。

## 五、当前可复跑的基线（任何改动后按此对照）

| 工程 | 读数 |
|---|---|
| chinesechess 全量构建 | **FAILED 0 / error 0**（2026-12-16 复测仍是 exit 0 / 778 步） |
| chinesechess `ctest -j 4 -E "test_ppomcts\|test_dqnmcts$\|test_sacaz$\|test_sacaz_aligned\|test_sacaz_aligned_seq\|test_match"` | ⚠ **现在是 39/40**（2026-12-16 三次复测一致）：唯一失败 = `test_value_head [1]`「训练集 MSE 减半以上」（0.068600 → 0.035767，比值 **0.521** / 阈值 0.5）。**已实测归因 = 既存**（退回 `0e7b12b~1` 重新全量构建后同一组数字、同一个失败，见 **P18**）⇒ 上表那次 **40/40** 是更早的读数，已过时 |
| SACAZ 系（G32/G33 之后逐套单跑） | `test_sacaz` **476 项 / 0 失败 / 1:06:10**；`test_sacaz_aligned` **482 项 / 0 失败 / 1:07:23**；`test_sacaz_aligned_seq` **482 项 / 0 失败 / 2:36** |
| rlcore `ctest` | **45/45**（10.12 s，含 GPU 五条：Transformer 45 / 编码器 36 / MoE 384 / TokenMoE 290 / ConvResNet 143 项；loss 套 **69 项**含 C6 的 [E] 节；CPU 侧 `test_rlcore_moe` **61 项**含 [S] 节、`test_rlcore_tokenmoe` **37 项**含 [4c] 节） |
| `ctest -L slow -j1` | test_pg 105 s / test_dqn 497 s / **test_dqnmcts 960 s** / test_evab 402 s 全通过 |
| **`test_ppomcts` 全量（24 节，本轮收口）** | **24/24 节 PASS**。2026-12-16 三次复测的合计墙钟 **682.7 / 725.8 / 728.1 / 704.1 s**（`exit 0`；每次都是 24/24 PASS）。逐节墙钟（同一轮、CPU 全部相等 ⇒ 没有等待，2026-12-16 那轮）：`1 6.3`、`2 167.1`、`3 118.6`、`4 5.1`、`5 15.8`、`6 49.9`、`7 0.0`、`8 2.6`、`9 2.6`、`10 21.4`、`11 5.9`、`12 80.6`、`13 13.9`、`14 6.8`、`15 29.1`、`16 9.6`、`17 162.7`、`18 0.9`、`19 2.6`、`20 0.6`、`21 0.4`、`22 0.6`、`23 0.9`、`24 0.2`（**旧读数 2963 s / 逐节 2 1019.0、3 779.9、17 559.9** —— 性能轮之后快 3.8×） |
| 棋侧 FD 闸门 | `test_sac` **49/0**（含 critic 差分）、`test_mamba_fd` **21/0**（BPTT 差分） |
| 编码闸门 | 814 文件全绿 |

**2026-12「性能」轮之后的更新读数**（同一台机器，改动后重跑）：

| 项 | 旧读数 | 新读数 | 倍数 |
|---|---|---|---|
| `test_ppomcts` 全量（24 节） | 2841–2963 s | **742.6 s / 24-24 PASS / exit 0** | **3.8×** |
| TB 骨干单次模拟 | 29.41 ms | **4.9 ms** | 6.0× |
| TB 骨干训练批（24×64） | 11167 ms | **3442 ms**（main 2501） | 3.24× |
| rlcore `ctest` | 45/45 | **46/46**（+`rlcore_moeprobe`） | — |
| chinesechess 快速 `ctest -j 4`（排除 6 个 slow） | 40/40（607 s） | **40/40（452–477 s）** | — |

---

## 六、2026-12「性能 / 棋力」轮遗留（本轮新增，全部带实测读数）

> 背景：用户口径"对比 main 分支 ppo+mcts+alphazero+moe+seqtransformer agent，当前胜率很低，
> 排查算法流程与梯度问题"⇒ 复查证明**流程与梯度都没有回归**（同种子逐局相同；`test_grad`
> 两边都 15/0），**回归的是吞吐**。已修的部分见 `rlcore/docs/gemm_n1_fastpath_2026_12.md`
> （§3.2a–§3.2e），棋力读数见 `chinesechess/docs/agent_strength_eval_2026_12.md`；
> 下面只列**还没做**的。

| # | 遗留项 | 现状读数 | 下一步 / 验收 |
|---|---|---|---|
| P1 | **训练反向仍比 main 慢 1.38×** | 3442 vs 2501 ms/批（延迟 dW 之后）；TB 反向 17.6 ms 里 **`ei += wᵀ·dq` 仍要读 35 MB/样本**（这块无法靠累加顺序消掉） | 把"5 条 ei 累加"与 flush 的 GEMM 合并成一次 pass，或把激活层也按 S 行批量化；验收 `bench_ppo_backbone_tb` + `probe_tb_segments` |
| P2 | **等时口径**（**已收尾**：标定 7 处错全修 + **时间闸**落地） | 标定的 7 处连环错见 `agent_strength_eval_2026_12.md` §2.5.1（顺序/棋盘/冷树/复测噪声/固定基准面/凸性/中局）；修完仍只能到 **0.72×–1.42×**，且这 ±40% 足以把结论方向翻过来（**真等时 45.3%** vs **A 花 2.4–3× 时间 73.8%**） | **时间闸（`--timebox-a/--timebox-b=MS`，opt-in）**：`PPOMCTSAgent::timeBudgetMs`/`lastUsedSims` + `MCTS::timeBudgetMs` + 台架开关 + `--verbose` 增打 `used=`（请求值 vs 实际）。验收：150 ms 双侧 ⇒ **A 150.6 / B 150.6 ms/步 = 1.00×**（逐手 150.0–151.7 ms，±1%；A 实际 858–1318 模拟、B 112–121）；默认路径复核仍 50.0% (0/0/4) 逐位不变。**代价**：模拟数随机器浮动 ⇒ 带时间闸的读数不可逐位复现（要复现回去用 `--sims`）|
| P3 | **`leafHandBlend` 默认仍为 0**；剂量口径已做成自动（`leafHandKAuto`）；**`b ≥ 1` 已跳过 critic 前向**（`leafHandOnly()`，同轮 A/B：**154.2 → 34.5 ms/步 = 4.47×**）；**真等时读数已用时间闸钉住**（见右） | 64 sims：22.5%→**50.0%**；800 sims：b=0 15.0% / K=400 5.0% / K=2000 25.0% / auto-K 29.2%；对 AB 仍 2.5%。**真等时（三路互证）**：时间闸 150 ms / 40 局 = **47.5% [32.9, 62.5]**；时间闸 1056 ms（≈mcts-800）/ 8 局 = **43.8% [17.4, 74.1]**（0 胜 1 负 7 和，87.5% 截断）；标定+筛时间比的 86 局 = **45.3% [35.3, 55.8]**。均 **≈打平**（胜过短路前同口径 12.5%/17.5%），材料各批净亏 0.5–1.1 子 | **已拍板并落地（2026-12）**：`makePpomctsVariant()` 把 `leafHandBlend` 默认设为 **1.0**（stderr 响亮报告一行；`CHESS_PPO_HAND_BLEND=0` 可退回旧路径，不需改代码）⇒ **界面程序已吃到这份收益**；台架不受影响（默认仍 b=0，实验要对照臂）。**还剩**：1056 ms 那一档的局数（P10）与"要赢只能改棋力"（P4/P15）|
| P4 | **棋力瓶颈仍是 critic 排序**（**T2 已关闭 = No-Go**；**2026-12 K 量纲修好之后重测仍是 No-Go**：qmin(N≥3) 对 visits = **34.4%**（0 胜 5 负 11 和、配对 t=−2.38、材料 −2.9 [−3.27,−2.44]）⇒ 访问数依然是更强的信号） | ρ(A0,Q)=0.31@64 / 0.39@256、top-1 5–7%、**网络首选==搜索首选 0%**；**T2（根选点按 Q 出招，零参数零训练）实测把 59.4% 打到 0–3%**（等时 150 ms、16 局/臂：visits 59.4% [35.9,79.2] / q 3.1% / qmin(N≥3) 3.1% / qmin(N≥30) 0.0%，三臂 0 胜 31 负 1 和）⇒ **"不训练、只换读出"这条路走完了**；访问数本身就是比 Q 更强的信号（含先验×价值×搜索深度） | **只剩 T3（要训练）**：差值型读出（regret/advantage 头）或改监督（同局面兄弟目标）；前提是先解决"critic 能不能排序"（否则头也学不到）。见 `heads_policy_value_regret_2026_12.md` §6 |
| P5 | **SAC / DQN 家族没有检查点** ⇒ "所有 agent"覆盖不到 | `weights/` 里只有 `_temp_*`（测试临时文件）；台架只认 `sac/ppo/mcts/ab` | 补检查点，或扩 `bench_agent_arena` 的 `Kind`（装置改动） |
| P6 | **台架默认不可复现**（**已修**：默认播种） | 不传 `--seed-mcts-rng` 时同一命令两次 18.8% vs 31.2%（MCTS 基线走未播种的 `std::rand()`） | **已做**：`seedPlainRng` 默认 `true`（用 `--seed` 播种），新增 `--unseed-mcts-rng` 才退回旧行为且**打印显式警告**；`--seed-mcts-rng` 仍被接受（向后兼容）。验收：同一条命令（不带 `--seed-mcts-rng`）连跑两次得分率 **50.0% / 50.0%** 逐位一致；`--unseed-mcts-rng` 时报告里出现"未播种 ⇒ 不可复现" |
| P7 | **门控梯度仍是逐样本写** | 只优化了 MHA 的 4 张大矩阵；`SparseMoE` 的 gate (E×dim) 没走延迟 | 收益按 E×dim 与 S 的比例估 <5%，可不动 |
| P8 | **共享 trunk 口径下延迟 dW 关闭**（**已查清：不是问题**） | 补上 `SharedTrunkNet::flushDeferredGrad()` 之后实测：共享口径只有 `SeqTokenMoeShared` 一支，骨干是 `PPOSeqExpert` —— 它**自己**持有 `wq/wk/wv/wo`、**不用 `RL::MultiHeadAttention`** ⇒ 延迟在这条链上**没有可延迟的对象**（真吃延迟的是 TB 骨干的 `TransformerBlock::attn`） | **已做**：① `SharedTrunkNet::flushDeferredGrad()`（转发五段 Net）+ `learnFromReplay` 放开 `(sharedTrunk_ == nullptr) &&`；② `test_shared_trunk` 新增 **[5b]** 闸门：两支（defer+flush vs 逐样本）梯度范数**逐位相同**（相对差 0.000e+00，当前 65 项 0 失败）—— 哪天共享口径换成 TB 骨干，这条会变成"刷后 > 刷前"而**不再**逐位相同，提醒你改成 1e-3 容差口径 |

> **上面 P1–P8 的状态一句话**：**已修/已关闭** = P2（等时口径，含时间闸）、P6（默认播种）、
> P8（查清不是问题）；**仍是棋力瓶颈** = P4（critic 排序，T2 已 No-Go，只剩要训练的 T3）；
> **仍是性能项** = P1（训练 1.38×）、P7（门控梯度逐样本，估 <5% 可不动）；
> **覆盖缺口** = P5（SAC/DQN 没检查点 ⇒ "所有 agent"测不到）。
> 下面 P9–P14 是这一轮**新暴露**的遗留。
>
> 📌 **P16–P22（2026-12 棋力线修复）的一页速查** ⇒
> `chinesechess/docs/agent_strength_fixes_2026_12.md`（症状 / 根因 / 优化方法 / 读数 /
> 提交 / 回退开关 / 无效方向 / 复跑清单 / 回归闸门）；逐条读数见
> `chinesechess/docs/agent_strength_eval_2026_12.md` §9–§13。

| # | 遗留项 | 现状读数 | 下一步 / 验收 |
|---|---|---|---|
| P9 | **`b=0`（GUI 旧默认）在时间闸下没测** ⇒ "没开 hand-blend 的 agent 同时间值多少"是空白 | 所有真等时读数都是 `leafHandBlend=1.0`；`b=0` 那一格最后一次量是**旧标定**下的 12.5%（150 ms，A 还超时 1.2×） | 跑 `--timebox-a/b=150 --hand-blend-ppo-a=0`，20 局即可（≈20 min）；它同时是"GUI 改默认"这件事的**对照读数** |
| P10 | **1056 ms（≈mcts-800）那一档"打平还是落后"仍未定** ⇒ **✅ 已定（见 P16）**：量纲修正后同档 **87.5% [64.0, 96.5] decisive**（16 局、材料 +2.4） | 48 局 = **41.7% [28.8, 55.7]**（2 胜 10 负 36 和、材料 −1.03、75% 和棋） | 按当前 17 个非和局/48 局算，要 200+ 局（≈8 h）才能把 CI 收进 50% 的两侧；**或改用「材料差」当主判据**（它现在 CI 不含 0） |
| P11 | **终局材料稳定净亏**（本轮每一批都是负的）⇒ **✅ 反转（见 P16）**：K 量纲修正后材料差是**净赚** +2.0（150 ms）/+2.4（1056 ms），CI 整段为正 | 150 ms：−0.61 / −0.74；1056 ms：−0.87…−1.17（五批 CI 全整段为负）；对 AB：−2.7 | 这是"赢在将杀、输在子力"的量化形式。**根因就是 P16**：`tanh(v/K)` 在 K=400 时把子力差压成 1e-3 量级 ⇒ 搜索看不见子力。|
| P12 | **对 `ab`（depth 2）仍 2.5%** —— **⚠ 2026-12-20 重测：那是低预算（sims=64/400）读数，生产预算下已反转**（同轮、`seed=20261220`、120 局/档、`b=1.0`、`cot=2`、**1600 模拟**、`ppomcts_mlp_agent.dat`）：**ab-1 87.5%** [80.4,92.3]（t=+18.61）/ **ab-2 71.2%** [62.6,78.6]（t=+6.34）/ **ab-3 34.2%** [26.3,43.0]（t=−5.13）/ **ab-4 11.7%** [7.1,18.6]（t=−15.90）⇒ **墙落在 depth 2→3**；而 ab-4 每步墙钟 **121 ms ≈ 本 agent 105 ms** 却赢 88% ⇒ 差距是**搜索结构**不是预算。**叶子 quiescence 已试并判 No-Go**（深度 1–4 / K=2‑4‑8 共八个配置全部决定性变差：34.2% → 10.8 / 25.4 / 23.3 / 30.4% / 7.1 / 6.2%） | 旧读数：19 负 1 和、材料 −2.7（sims=64/400） | 与 PPO/MCTS 不是一个量级的问题（AB 每步 1–3 ms 全胜）。**仍需** 把"搜索深度/剪枝"搬进 AZ 式搜索（属结构改动）；下一个候选是 Q1-b（静态搜索的评分与主叶子解耦 / 修正量夹在 ±0.5）。**读数与命令**：`chinesechess/docs/tjong_style_training_2026_12.md` §12.5–12.6 |
| P13 | **`--budget` 的 ±40% 结构性误差仍在**（时间闸只是**绕开**它） | 每步成本随局面 3–4×；同一批命令定出的 sims 514–1308 | 保留 `--budget` 只为"可复现 + 定 sims"的用途（`--sims` 口径），等时结论一律用 `--timebox`。**若哪天想修**：把时间闸反向做成"标定器"（跑 1 s 看它停在哪）即可，但那等于用时间闸当标定工具 |
| P14 | **时间闸读数不可逐位复现**（已知口径取舍） | 同命令重跑 `used=` 会变（模拟数随机器/负载浮动） | 记录为**取舍**而非缺陷：`--sims` 管可复现对拍，`--timebox` 管"同一份时间谁更强"。写文档时两套读数**必须标明口径** |
| P15 | **T3（差值型读出 + 训练）待评估** | T2 已 No-Go；P4 只剩 T3 | 需训练预算：给 critic 加 regret/advantage 头（或同局面兄弟目标），前提是先有"能排序的 critic"。见 `heads_policy_value_regret_2026_12.md` §6 T3 |
| **P16** | ✅ **`leafHandK` 量纲 bug（差约 200 倍）—— 这就是"vs mcts-800 胜率低"的根因** | `Chess::evaluate()` 的单位是子力值（車 0.5 / 兵 0.1，单方非将子力 3.5，加 PST 后量程 **±4.5**），**不是 ~10³**；而 `blendHandEval` 取了 K=400（auto 挡 3200）⇒ `tanh(v/K) ≤ 9.9e-3`、中局典型 **5e-4** ⇒ **手工评估等于没进搜索**（比终局 ±1 小 2–3 个量级、比 PUCT 探索项小 ~3 个量级）。**读数（同轮等时时间闸）**：头对头 K=2 对 K=auto = **65.0%**（40 局配对、12 胜 0 负 28 和、材料 **+2.0** [+1.86,+2.21]、配对 **t=+4.49**）；**对 mcts-800（1056 ms/步）= 87.5% [64.0, 96.5] decisive**（16 局 12 胜 0 负 4 和、材料 **+2.4**、Elo **+338**）—— 修正前同一档是 **41.7%** 与材料 −1.03 | **已修**：`leafHandK` 400→**2.0**（= `stone.h` 的 `REWARD_POTENTIAL_SCALE`）、`leafHandKAuto` 默认 **false**（它的依据就是被作废的"tanh 饱和"读数）、`CHESS_PPO_HAND_K` 下限 `>1.0`→`>0.01`、台架打印改从 agent 对象读 K。默认路径（`leafHandBlend=0`）一行不变。细节与"哪些旧结论作废"见 `chinesechess/docs/agent_strength_eval_2026_12.md` **§9**。**还剩**：K 剂量扫描 / 对 AB 重测 / T2 重开 / `c_puct` 重扫 —— **四项都已在同一轮做完**：K 扫描的好区间是 **[0.5, 2]**（0.5/1.0 对锚 2.0 分不出；**K=4 只有 27.5%、K=8 只有 40.0%，都显著更差**）⇒ 默认 2.0 站得住；对 AB **仍是 0–2.5%**（sims=64 0.0%、sims=400 2.5%）；T2 **仍是 No-Go**（qmin 34.4%、t=−2.38）；`c_puct` **1.414→0.7**（见 P17） |
| **P17** | ✅ **`c_puct` 1.414 → 0.7（K 量纲修好之后必须重扫的一格）** | 旧扫描（§6 候选 5「1.414 不用改」）是在"Q≈0 的树"上做的 ⇒ 作废。等时 150 ms、16 局配对/臂、两侧 b=1.0 K=2.0：**c=0.7 对 c=1.414 = 81.2%**（11 胜 1 负 4 和、配对 **t=+3.42**、材料 **+1.0** [+0.42,+1.55]）；**c=2.5 对 1.414 = 25.0%**（1 胜 9 负 6 和、t=−3.74、材料 −1.1）；c=0.35 / c=0.5 对锚 0.7 = 62.5% / 56.2%（t=+1.08/+0.55，都不显著）⇒ **好区间 [0.35, 0.7]**，取 0.7 | **已改**：`PPOMCTSAgent` 构造默认 + 界面 `makePpomctsVariant()` + 台架构造点全部 1.414f→**0.7f**；新增 `CHESS_PPO_CPUCT`（`=1.414` 回旧默认，非法值打印一行后回落）。⚠ 复跑 2026-12 之前的读数要显式 `--cpuct-ppo-a=1.414`。**合计效果**：对 mcts-800（等时 1056 ms、16 局）**41.7% → 87.5%（K=2.0）→ 93.8%（K=2.0+c=0.7）**，14 胜 0 负 2 和、材料 **+2.6** [+1.98,+3.18]、Elo **+470**、配对 t=+10.69 |
| **P18** | ⚠ **`test_value_head` `[1]`「训练集 MSE 减半以上」是既存的边界失败**（不是本轮两处默认值改动造成的） | 读数 **0.068600 → 0.035767**（比值 **0.521**，阈值 0.5）、连跑两次逐位相同；把四个源文件退回 `0e7b12b~1` 重新全量构建（529 s）后**同一组数字、同一个失败** ⇒ 既存。**故台账 §五「快速 ctest 40/40」已过时 → 现在 39/40** | 未修（属 critic 训练超参/断言阈值，不在这条棋力线上）。要么调阈值/学习率，要么查是哪次更早的改动把比值从 ≤0.5 推到 0.521。不影响本轮其它读数：`test_ppomcts` **24/24 PASS**、编码闸门 **832 文件全绿**、构建 **exit 0** |
| **P19** | ✅ **叶子手工评估换成 `evaluatePositional()`（多 将安全/空间/机动性/士象）** | 等时 150 ms、配对、两侧 b=1.0 K=2.0 c=0.7 的头对头（A=含局面项 / B=`evaluate()`）：seed 20261221 **16 局 87.5%**（12 胜 0 负 4 和、**t=+5.61**、材料 +1.0 [+0.66,+1.33]）、seed 20270101 **24 局 79.2%**（15 胜 1 负 8 和、**t=+7.00**、材料 +0.8 [+0.42,+1.21]）⇒ 并账 **40 局 27 胜 1 负 12 和 = 82.5%**，两批材料 CI 都整段为正。成本 0.10→0.65 µs/叶子（可忽略） | **已改为默认**：`PPOMCTSAgent::leafHandPositional = true`、界面默认同值（`CHESS_PPO_HAND_POS=0` 回退）、台架 `--hand-pos-ppo-a/b=0\|1`。**只影响 `leafHandBlend>0` 那条路**（`b=0` 第一行返回）⇒ `test_ppomcts` 24/24 PASS。**对 mcts-800（等时 1056 ms、16 局）现为 96.9% [75.9,99.7] decisive（15 胜 0 负 1 和、材料 +2.1、Elo +597、配对 t=+15.00）** |
| **P20** | ✅ **conv 那一支（`PPOMCTSConvAgent`）静默停在旧推理口径** —— "其它 agent 对 mcts-800 胜率低"这条线上第一处 **agent 专属**缺陷 | `makePpomctsVariant()` 里 conv 走 `if (sp->convClass) return new PPOMCTSConvAgent(..., 1.414f, ...)` ⇒ **提前 return** 把 2026-12 的三段默认值（`leafHandBlend=1.0` / `leafHandK=2.0` / `leafHandPositional` 与 `c_puct=0.7`）**全跳过** ⇒ 只有这一支停在 b=0、c_puct=1.414、叶子只走 `evaluate()` | **已修（`6dc1048`）**：c_puct 解析 + conv 构造都挪到提前 return 之前，两支共享同一段叶子估值口径；`PPOMCTSConvAgent` 构造默认 `cpuct` 1.414f→**0.7f**；`chessboard.h` 补出 `makePpomctsVariant()` 声明。**新增闸门**：`test_gui_seq_wiring` **[12]** 节对 10 个 PPO 变体逐个断言 `b=1.0 & K=2.0 & 局面项 & c_puct=0.7`（**103 断言 / 0 失败 / exit 0**）。⚠ 该支**没有检查点**（`weights/ppomcts_conv_dense_agent.dat` 不存在）⇒ 无棋力读数 |
| **P21** | ✅ **其它 PPO 变体对 mcts-800 的读数（逐个 agent，一支一次提交）** | 它们是同一个 `PPOMCTSAgent` ⇒ §9/§10/§12 的三处默认值**一起**生效。等时 150 ms 筛选（8 局/agent、共 56 局）**0 负**、材料每格 +2 以上。等时 1056 ms（= mcts-800）**六支并账 48 局 46 胜 0 负 2 和 = 97.9%**：seq-plain **100%**（+2.75）、seq-mlp **100%**（+2.4）、mlp-cot **100%**（+1.5、带 C2 复核）、mlp-kill **100%**（+2.5）、tok-moe **87.5%**（+2.65）、tok-moe-kill **87.5%**（+2.5），六支 Elo +338…+800。⚠ 载入陷阱：tok-moe / seq-plain 的检查点是 **2d 位置编码**，不给 `--pos-ppo-a=2d` 时打印的却是"参数量不匹配 … 状态编码改了"（误导）⇒ 台架已加提示行（`67dc4eb`） | **已完成**：读数按 agent 逐个提交（`ed3a808` / `9342f2d` / `d2aa73f` / `e5b1f68` / `df32528` / `f03b73c`），细节在 `chinesechess/docs/agent_strength_eval_2026_12.md` §13。**没有可用检查点的四支**（P5 家族缺口）：`AGENT_PPOMCTS_MLP`（`weights/ppomcts_mlp_agent.dat` 盘上不存在）、`AGENT_PPOMCTS_TOKMOE_SHARED`、`AGENT_PPOMCTS_SEQLOOP`、`AGENT_PPOMCTS_CONV`（新前缀 `ppomcts_conv_dense_agent.dat`）⇒ 要补棋力得先训权重 |
| **P22** | ✅ **界面（`chess.exe`）已吃到本轮全部棋力改动 —— 但"从 build 目录启动就一个权重都载不到"** | 实测（`QT_QPA_PLATFORM=offscreen`，2026-12-16）：cwd=`chinesechess` 时 7 组 PPO 权重全部载入且每支都印 `[PPOMCTS] 叶子估值手工混入: b=1.00 K=2.00` + `= evaluatePositional()`；cwd=`build/Desktop_…`（仓库自己的 `tools/verify_*.ps1` 就是这么启的）时 **`[selfcheck] 没有已加载的模型`**、一行 `[weights] … ms` 都没有 ⇒ **界面静默跑在随机权重上**。根因：权重路径是相对 cwd 的 `weights/xxx`，而 2026-12 目录重组把 `weights/` 挪到了 `chinesechess/weights/`，`build/…/weights/` 只剩 `_temp_*` | **已修（`42ae8f5`）**：`defaultWeightPath()` 里加根目录探测（**只在 cwd 下找不到时才找**；候选 = 可执行文件旁 / `../..` / `../../..` / `../../../chinesechess/weights` / cwd 下 `chinesechess/weights`；找到就印一行 `[weights] 根目录 = …`，找不到则与改动前逐字相同）。探测用 `agentWeightFilesOf()` 同一份名字 + 递归保护。实测修后：cwd=build 也 7 组全载入；cwd=chinesechess 不打印根目录行、老行为不变。界面每步模拟预算仍 `PPO_SIMS = 1600`（tok-moe 1400） |
| **P23** | **ab-agent-5..9 做 SFT（用户 2026-12-18 口径）+ seq vs mlp 对齐对照** | **AB 深度阶梯实测代价**：d1 0.2 / d2 2.8 / d3 12 / d4 152 / **d5 1065 ms**；d6≈8.5 s、d7≈70 s、d8≈10 min、d9≈1.2 h ⇒ **ab-5 是唯一能整档做 SFT 的更深老师**，ab-7/8/9 在"无节点/时间预算的纯 AB"上不可行。**录制权重 `_temp_train_ppomcts_mlp_cot` 的基线**（界面默认口径 + `--cot-ppo-a=2`）：对 mcts-800 等时 **100%（8-0-0）**、ab-2 **62.5%**(sims 400)、**ab-4 0%(400) / 12.5%(1600) / 0%(6400) / 31.2%(20000, 2 胜 5 负 1 和)** ⇒ **等时口径下加预算补不上 ab-4**。**ab-5 软目标 SFT 25 轮**：对 ab-4 仍 **0-8-0**、对 ab-2 43.8%（从 62.5% 掉，n=8 噪声内）⇒ 更深的老师 + 更多 BC **不是这条线的杠杆**（与 §9.5 DAgger 结论一致）。**seq vs mlp**：专家数**没对齐**（seq E=4/top-1 991,596 vs mlp E=8/top-2 2,448,204，是编译期常量）；对齐模拟深度后 seq **决定性落后**（400 模拟 12.5%、1600 模拟 6.2%、**等时 1056 ms 12.5%**、换边 87.5%）；用运行时 E/K 对齐到 E8K2 的 token-MoE 仍 **18.8%** ⇒ **不是专家数量的问题** | **已做**：①界面 BC 老师下拉框扩到 **ab-5..9**（带实测代价提醒，`4d444dd`）；②新增 `chinesechess/docs/agent_training_flow_2026_12.md`（术语对照 / 修正后的训练流程 / AB 深度阶梯代价 / 基线读数 / r25 读数 / 预算扫描 / seq-mlp 对照）；③六个可复跑脚本进 `chinesechess/tools/*_2026_12_18.ps1`。**还剩**：①ab-5 SFT 的 r50/r75/r100（后台仍在跑，checkpoint `build/weights/_sft5s_mlp*`）；②要真用 ab-6..9 得给 AB 加"限时限节点迭代加深"老师模式（默认关、锚点口径逐位不变）；③等时打 ab-4 需要**搜索结构**改动（根层 alpha-beta 复核），与老师深度是两条线 |
| **P24** | ✅ **新增 GUI agent：PPO+MCTS+MoE+ConvResNet+思维链（`AGENT_PPOMCTS_CONV_MOE_COT`）** | 用户口径:"增加 ppo + mcts + alphazero + moe + convres + cot agent 到 gui 程序"。规格：`Backbone::ConvExperts`（`SparseMoE<ConvResNetExpert,4,1>`，4 块/23 通道，**1,291,884 参数**）+ `PpoRewardProfile::Cot`（**实测档**：`verifyPass=true`、`candidateBand=0`）；权重前缀**沿用 `weights/ppomcts_conv_agent.dat`**（MoE 版 conv 的既有检查点，与骨干逐位相同）⇒ 界面装上就有真权重；预算 `cotMainSims()`=**1280**（跟档位走，与 MLP+思维链 同值）。接界面 18 处（枚举 + 五处必登记 + factory/instance/save/load/prefix/TMP_WEIGHTS/显示名/canExplore/reward 表/sims 表/resetNonParamState/cotProfile/valueProbe×2/moeUsage/selfCheck/startupLoad/主窗口三张表/两个测试） | **已完成**：`test_gui_seq_wiring` **107 断言 / 0 失败 / exit 0**（含 4 条新断言：显示名+前缀+2 文件、预算 1280 与 MLP+思维链 同值、**档位只给新支不给 `AGENT_PPOMCTS_CONV` 对照臂**、`makePpomctsVariant` 口径 b=1.0/K=2.0/局面项/c_puct=0.7）；GUI 启动实测 `[weights] PPO+MCTS (MoE卷积残差+思维链): 212 ms`；冒烟（等时 150 ms、4 局 vs mcts）**4 胜 0 负 0 和**；快速 ctest **39/40**（唯一失败 = 既存 `test_value_head`，P18）。⚠ 坑：`chessboard_internal.hpp` 的 `kWeightAgents` extern **写死长度 [17]** ⇒ 加第 18 条报 `C2078 初始值设定项太多`，已改 `[18]` 并加注释 |
| **P25** | 🟡 **Tjong 风格训练（S1 奖励层 + S2 AWR + S3 辅助任务）已落代码，棋力读数待跑** | 用户口径:"参考麻将 agent Tjong 设计，加入 AWR 方法、fan backward 处理和棋稠密化奖励，辅助任务（如站在对方位置思考决策），统一训练流程：SFT预热+RL自我对弈+辅助任务"。**S1**：`drawDenseScale`（和棋终局值 += d×`scoreLastMover`）+ `fanBackwardScale`（分胜负终局 += f×同一量；闸门 = `!terminalIsDraw && !outcomeAlreadyShaped`），`scoreLastMover = −trajectory.back().potential`（最后走子方视角）单写法 `finalScoreLastMover()`。**S2**：`RL::PPO::awrLearnFromReplay(batch,epochs,lr,β,clip)`（`w=exp(clamp((G−V)/β))`，`bcGradSparse(...,weight)` 的 `dlogit=w·(p−t)`；无合法集跳过并计数；整批跳过时**不调优化器**）+ 唯一分派口 `PPOMCTSAgent::learnFromReplayDispatch()`（三个学习调用点全部走它）+ 4 个环境变量 | **S3 辅助任务"站在对方位置思考决策"**（`auxOppCoef` / `CHESS_PPO_AUX_OPP`）：目标 = 对手在该轨迹**下一步**的决策分布（合法集 = `legalPerStep[t+1]`），输入 = 策略头之前那份 `h`（才是"辅助任务塑造表示"），头 = 一层 `Linear(h→8100)`（**不进 `paramCount()`** ⇒ 权重格式不变、不存盘），dL/dh 与策略头**相加后反传一次**（`headBackwardSparse` 内核, 分两次 = 骨干反向翻倍），头走自己的 RMSProp、批内无辅助样本时不动它。**⚠ 头是建网时决定的层 ⇒ 环境变量必须进程启动前设**。：`test_reward_diag` **27 项检查 / 0 失败**（新增 §[9] 6 条解析：和棋 d=0.5 ⇒ +0.297000、胜局 f=0.4 ⇒ +1.227600、自举局不吃 fan）；`test_bc` **189 断言 / 0 失败**（新增 §[10] 22 条：`dlogit(w=4)=4×dlogit(1)` 误差 0.000e+00、β=1e6 权重 0.999999/1.000001、β=0.001 两端到 exp(±3)=0.049787/20.085537、P(老师) 0.02155→1.00000）+ §[11] **12 条**（辅助头 137,700 参数 `h=16→8100`、`paramCount` **1,127,333 不变**、目标落空 `auxOppSkipped` 0→4 且 `auxOppSamples` 仍 0、辅助 CE **1.8250→0.0002**、系数 0 时一分不算）；`test_gui_seq_wiring` 107/107；编码闸门全绿。**S4 统一流程脚本**（已落）：`chinesechess/tools/train_pipeline_tjong_2026_12_18.ps1` = stage0 seed → stage1 SFT 软目标 → stage2 RL 自我对弈（**Tjong 三个旋钮只在这一段生效**）→ stage3 评估；顺带修两处工具缺陷：① `bench_agent_arena --mode=train` **原来不载入** `--load-a/--load-b`（"接着练"做不到）② `--a=ppo --b=ppo` 两侧 `kindName` 相同 ⇒ 存盘**同一文件**、A 的成果被 B 静默覆盖（现加 `_a_`/`_b_` 前缀）。实测坑：**池 < `replayBatchSize`(64) 时一步都不学**（哈希不变判据）；**PS 变量大小写不敏感**（`$out` 覆盖了参数 `$Out` ⇒ `--load-a=<整段日志>`）；⚠ 我本轮违反规则 1 一次（`Get-Content -Raw`+`WriteAllText` 把脚本里唯一一处中文写成乱码，已用 `edit` 改回并改成纯 ASCII）。**S5+S6**（用户第二轮口径"辅助任务可以加入棋局局面评估预测、危险棋子预测，SFT预热或许可以以退火方式切换到RL训练"）：新增两个自监督辅助头 —— **局面评估预测** `Tanh(h→1)`（目标 = 走子方视角 Φ(s_t)，17 参数 @h=16）与 **危险棋子预测** `Softmax(h→91)`（目标 = 对手下一步落点上站着的我的子，1547 参数 @h=16，含"不丢子"类）；`BcAuxTargets` 结构 + `bcGradSparse` 辅助重载（旧的 5 参版本转发空结构 ⇒ 逐位不变）；三个头共用一个 `h`、一次骨干反向、都不进 `paramCount()`。**S6 退火**：AWR 的 β 就是"监督↔RL"插值参数（β→∞ ⇒ w≡1 ⇒ 纯监督），`awrBetaEffective()` 按 `totalEpisodes` 从 `awrBetaStart` 线性降到 `awrBeta`。闸门：`test_bc` **218/218**（新增 [12] 17 条：头 17/1547 参数、`paramCount` 1,127,333 不变、局面评估 MSE 0.19567→0.07933、危险棋子 CE 0.99809→0.37500、NaN/越界目标跳过并计数、退火 ep0=1e6 / ep50=500000.25 / ep100=0.5 / ep250=0.5）。⚠ 判据必须用**窗口均值**（每批 3 条样本 + 骨干同时在动 ⇒ 单批读数 0.04~0.33 抖，首批vs末批是假红）。**未做**：**全部棋力读数**（4 臂 screen 正在跑：`tools/arena_tjong_ab_2026_12_18.ps1`，base/reward/awr/both）。**⚠ 2026-12-20 追加两条会改这条线结论的读数**：① **训练侧的叶子口径从来没跟上** —— `train_ppo` 直接构造 agent 时写死 `c_puct=1.414` 且用类默认 `leafHandBlend=0`（critic 叶子），而界面/评测是 `b=1.0 + c_puct=0.7`；新增 `--leaf-protocol=prod` 后 300 局自对弈把**先验一致率 8.0%→22.5%**、对 ab-3 **34.2%→43.3%**（配对 t=+2.16；第二粒种子 40.8%、t=+1.60 ⇒ 同向可复现），legacy 口径训练则把棋力打到 **23.8%**（t=−2.66）；② **训练局默认只有 60 手**（`--moves` 默认 60 = GUI 的 `BG_TRAIN_MAX_MOVES`）⇒ 70% 是截断和棋、critic 因此塌陷（`bench_value_rank` 的 ρ(V,Q) **0.511 → 0.097**）；`--moves=200` 把和棋率降到 9% 并把 ρ 拉到 **0.584（高于未训练的 0.511）**，但**棋力增益不随手数变长而变大**（t +2.16 / +1.46 / +0.85）—— 因为本实现的策略损失是**对访问分布的监督 CE**（`ppo.cpp:1138/1178/2405`，无 advantage 项），**价值侧根本到不了策略**。AWR 阶段用这份好 critic 重测仍是中性（配对 vs base +0.042、t=+0.51）。读数见 `chinesechess/docs/tjong_style_training_2026_12.md` §12.1（R1/R2 行）与 §12.4。

**逐项验证（用户口径："逐项验证优化内容"）**：新增 `chinesechess/tools/verify_tjong_2026_12_18.ps1`，**16 项全过** —— 6 条套件回归（`test_bc` **231**、`test_reward_diag` 27、`test_conv_resnet` 47、`test_ppo_backbone` 79、`test_gui_seq_wiring` 107、`test_ppomcts` PASS@694 s）+ 7 条旋钮冒烟（每个环境变量必须**真被读到**） + 零值==不设（同种子同开局对，得分行**完全相同**）。**抓到并修掉两个真 bug**：① 只开 `AUX_DANGER` 时危险目标一条都填不出来（对手着手列表原来只在 `AUX_OPP` 时摊开，**静默**）② 危险标签判"这格有没有我方子"用错了状态张量 —— 该用 **s_{t+1}**（a_t 已走过，被吃的常是刚送到那一格的子），用 s_t 会把送子局面标成"不丢子"。新增端到端闸门 `test_bc [13]`（真自对弈 → commitEpisode → 池 → 学习）。⚠ 本轮 `bench_vs_mcts.exe` 没能重建（后台 A/B 正在用它，LNK1104），其余 763 步全部构建通过。

| **P26** | ✅ **ConvResNetExpert 加入空间注意力**（用户口径："ConvResExpert加入空间注意力"） | CBAM 的 **spatial** 那一半，作用在最后一个残差块之后、head 之前：`avg[c]=(1/C)Σ_cc a`、`max[c]=max_cc a`（记 argmax 通道）→ `[avg,max]` 2→1 的 **conv3x3** → `m=sigmoid(z)` → `out = a ⊙ m`（逐格一个标量掩码、跨通道共享）。初始化 **w=0,b=+2** ⇒ 掩码恒 0.880797=sigmoid(2)（接近恒等；随机小量会让掩码在 0.5 附近乱抖）。开关 `CHESS_CONV_SPATIAL_ATTN>0`（`ExpertFactory` 里读 —— 专家是建网时造的，没有 CLI 能传到这层）。写序追加在 head 之后且**只在开着时写**。⚠ 开了就必须重训（+19 参数/专家 ⇒ 指纹不同；**专家级 read 只按顺序读、多余两行不读 ⇒ 只有 Net 级守卫能挡**） | 闸门：`test_conv_resnet` **47/47**（新增 [5b] 14 条）—— 关/开 44,275 / **44,294** 参数、MAC 3,968,640 / **3,978,900**、初始掩码 0.880797、attn.w 梯度 \|g\|max 0.42、FD 相对误差 **2.59e-3**（w）/ **7.21e-5**（b）、输入梯度开着 1.31e+02 且与关着差 2.21e+02、开着往返 0.000e+00；`test_ppo_backbone` 79/79；arena 实测 ConvExperts 参数 1,291,884 → **1,291,960**（+76=4×19）。⚠ 假红一次：w=0.05 时 FD 相对误差 3.17e-2（噪声地板 |L|·1.2e-7/(2eps) vs dL/dw~1e-3），修法=放大信号不是放宽阈值 |文档：`chinesechess/docs/tjong_style_training_2026_12.md`（规则 10 的四段评估 + 待决策 D1/D2/D3） |




### 6.1 本轮新增的开关（都在默认路径之外，不传就逐位不变）

| 开关 | 作用 | 默认 |
|---|---|---|
| `--budget-a/--budget-b=MS`（`bench_agent_arena`） | 逐侧**时间**预算：热测法标定 + 夹逼插值后反推 sims（等时对局） | 关（用 `--sims`） |
| `CHESS_PPO_HAND_BLEND` / `CHESS_PPO_HAND_K` | GUI 侧把手工评估混进叶子值（`leafHandBlend`） | **开（b=1.0，2026-12 改为界面默认）**；`=0` 回到老路径 |
| `CHESS_DEFER_DW=0` | 关掉 MHA 的延迟权重梯度（回到逐样本 `g.w += d·xᵀ`） | 开（延迟累积） |
| `--cpuct-ppo-a/b=F`（`bench_agent_arena`） | 逐侧 PUCT 常数 `c_puct`（探索项 `c·P·√N/(1+n)`） | 关（用 1.414） |
| `--timebox-a/--timebox-b=MS`（`bench_agent_arena`） | 逐侧**墙钟**预算（真等时；与 `--budget` 互斥）。agent 侧对应 `PPOMCTSAgent::timeBudgetMs` / `MCTS::timeBudgetMs` | 关（0 = 用 sims） |
| `--timebox-sims-cap=N` | 时间闸模式下的 sims 上限（兜底） | 20000 |
| `--root-pick-ppo-a/b=visits\|q\|qmin` + `--root-pick-min-ppo-a/b=N` | 根选点口径（T2 实验；`q`/`qmin` 实测 No-Go） | visits |
| `--unseed-mcts-rng` | 退回"不播种 MCTS 的 `std::rand()`"（跨运行不可复现，会打印警告） | 关（**默认播种**） |
| `CHESS_CALIB_TRACE=1` | 打印标定每次 walk 的每步耗时与先验前向数（诊断用） | 关 |
| `CHESS_PPO_AWR_BETA` / `CHESS_PPO_AWR_CLIP`（P25） | 训练更新换成 **AWR**（加权回归）/ 权重 exp 端点裁剪 | 关（0）/ 5.0 |
| `CHESS_PPO_DRAW_DENSE` / `CHESS_PPO_FAN_BACK`（P25） | **和棋稠密化** / **fan backward** 系数（都乘 `scoreLastMover`） | 关（0）/ 关（0） |
| `CHESS_PPO_AUX_OPP`（P25） | **辅助任务"站在对方位置思考决策"**（对手决策预测）系数；头在建网时决定 ⇒ **必须进程启动前设** | 关（0） |
| `CHESS_PPO_AUX_EVAL` / `CHESS_PPO_AUX_DANGER`（P25） | 辅助任务 **局面评估预测**（预测 Φ(s_t)）/ **危险棋子预测**（预测对手下一步吃我哪一格）；同样要在启动前设 | 关（0）/ 关（0） |
| `CHESS_PPO_AWR_BETA_START` + `CHESS_PPO_AWR_ANNEAL_EPISODES`（P25） | **SFT→RL 退火**：AWR 的 β 从起点线性退到 `CHESS_PPO_AWR_BETA`（β→∞ ⇒ w≡1 ⇒ 纯监督交叉熵） | 关（不退火） |

> 另：`leafHandBlend >= 1.0` 时叶子估值**不再跑 critic 前向**（`leafHandOnly()`，返回值与
> 原来逐位相同，只是省掉那次被 ×0 丢掉的前向）。同轮 A/B 每步 154.2 → **34.5 ms**（4.47×）。
> `b < 1`（含默认 0）路径未变。

---

## 七、2026-12-19 迁移现状复核 → 剩余项（实测；详细数字见
`rlcore/docs/migration_from_srcrl_2026_12.md` §7）

**已完成 / 已确认（不再是待办）**

| 项 | 实测证据 |
|---|---|
| P1-gpu / P1-simd / T4（v1 张量删除） | 代码里 `\bTensor_\b` **0 处**（18 处命中全在注释）；`tensor_v1.hpp` 两棵树都不存在 |
| **P2 的"象棋侧张量统一"** | `chinesechess/src/rl/tensor.hpp` 只剩 **136 行**（转发到 `data/tensor.h` + `linalg/elementwise.h`） |
| 分层纪律 | `rlcore` 引游戏头 **0** 处；`src/rl` 的 `#include "../"` **0** 处；那 3 处引游戏头的正是"象棋适配层"（`action_space.h`/`context_encode.h`） |

**剩余项（按可推进顺序）**

| # | 项 | 现状 / 依据 | 代价 |
|---|---|---|---|
| M1 | **P3 的"接线"没做**：`rlcore/src/optim` 已有类版（`optimizer.h` 194 / `sgd.h` 119 / `rmsprop.h` 111 / `adam.h` 97 / `clamp.h` 67 = 588 行），但 `chinesechess` **0 处 include**，仍在用本地 `optimize.h` 的 6 个自由函数 | 上一轮说"P3 未做"不准确 —— 是**写好了没接** | 1 轮（改接线 + 回归） |
| M2 | **命名空间统一仍未落地**：`RL::` 594（src/rl）/ 486（rlcore），`rlcore::` 只有 1/9 且全是别名 `namespace rlcore = RL;` | 决策已拍板（§5）但没动 | 1~2 轮（纯改名 + ctest） |
| M3 | **两套张量实现并存**：`data/tensor.{h,cpp}`（象棋侧 + 38 个 rlcore 测试在用）与 `nn/nn_tensor.{h,cpp}`（164+501 行，**独立实现**）。**`intlchess` 整条链只架在 `nn_*` 上**（`nn_tensor` 1 处、`nn_net|nn_layers|nn_simd` 9 处、`data/tensor` **0** 处），另有 2 个 rlcore 测试引 `nn_tensor` | P2 的验收句"`rlcore` 内 `nn_*` 仅剩封装壳"**不成立** | 2 轮（先把 intlchess 迁到 `data/tensor`） |
| M4 | **C12 待拍板**：`rlcore/src/alg/selfplay.{h,cpp}` = 772 行就是 PPO/AZ 算法本体（`Trainer::AlphaZero`、`ppoPolicyGrad`、PPO clip），`intlchess` 引用 4 处 | "RL 算法只留游戏"这条判据是否成立 | 需拍板 |
| M5 | **P5 的前提还差得远**：`rlcore/src/actions` 只有 **1 文件 93 行**；耦合实测 `legalIdx|legalMoves` **124 处非注释**（ppo.cpp 55 / ppo.h 28 / shared_trunk.hpp 27…）、`8100` **25 处非注释**（ppo.h 13 / ppo.cpp 6 / ilayer.h 2…） | 上一轮引用的"44 处 / 136 处"是含注释的数 | 3~5 轮 |
| M6 | **20 个 hybrid 文件（15,586 行）**仍是本地实现：`ppo.h` 2,523 / `seq_transformer.hpp` 2,182 / `attention.hpp` 1,307 / `concat.hpp` 1,294 / `layer.h` 1,130 / `token_moe.hpp` 1,059 / `shared_trunk.hpp` 1,004 / `conv_resnet.hpp` 837 …（另有 46 文件 / 14,588 行完全不引 rlcore） | "30 个文件已在引用 rlcore"这句话**只有 10 个是纯 shim（68 行）** | 随 M1–M5 逐项 |

**必须一起改的旧数**（避免继续引用错的口径）：ctest 规模是 **chinesechess 40 / rlcore 46**（文档里"42 项"是旧数）。
