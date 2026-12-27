# AGENTS.md — 在这个仓库里工作必须遵守的规则

> 这些规则不是风格偏好，每一条都是**用真实损失换来的**。违反它们的代价在本文件里
> 写明，请按"代价"这一栏判断该不该破例。

> **目录（2026-12 重组）**：中国象棋（本文件主要描述的主工程）的 `src/`、`test/`、
> `tools/`、`weights/`、`docs/` 都在 **`chinesechess/`** 下（构建产物在
> `chinesechess/build/`）；国际象棋在 `intlchess/`（独立构建，不依赖 Qt）；两个游戏共用
> `rlcore/`。下文所有路径都以**仓库根**为基准书写。

---

## 规则 1 · 改文件只走三条允许的路径

**为什么**：2026-12 R1.23 轮，一次 `avx2func.hpp` 的"插入一段内核"操作是用 PowerShell
行拼接做的。锚点 `IndexOf()` 返回 `-1`（锚点没匹配），`$t.Substring(0,-1)` 抛异常；
但 PowerShell 默认 `ErrorActionPreference = 'Continue'`，**脚本没有中断**，下一行
`[System.IO.File]::WriteAllText($p, $null, ...)` 照样执行 —— 把文件写成 **0 字节**。

损失：`chinesechess/src/rl/simd/avx2func.hpp` 里 R1.6–R1.20 的 **623 行**内核工作全部消失
（`matMul64` 6×16、`MatMul::kikj`/`ikjk`、fp16、Q8_0、向量化 tanh/Gelu），
且**没有任何可恢复的副本**（git 未提交、无 stash、无悬空对象、无编辑器历史）。

### 换语言**不等于**安全（实测，三种写法，锚点故意找不到）

| 写法 | 结果 |
|---|---|
| `t.index(anchor)` | `ValueError` → 脚本在写盘前中止，文件**原样未动** ✅ |
| `t.find(anchor)` → `-1`，而 `t[:-1]` 是**合法切片** | 不抛异常，静默改写、无报错 ❌ |
| `open(p,'w')` 之后才出错 | **`open` 那一刻就已截断**，文件 **0 字节** ❌ |

⇒ 病灶不是语言，是**"读全文 → 内存里改 → 原地截断写回"这个模式**。

### 允许的三条路径

1. **`edit` 工具**（定点替换）—— 首选。锚点不匹配就报错，失败不落盘。
2. **`write` 工具**（整文件覆写）—— 新建文件或本来就是全文重写时用。
3. **`python chinesechess/tools/safe_replace.py`** —— 需要脚本化时**唯一**允许的入口。
   它把三条硬约束做进了代码，任何一条不满足就非零退出、原文件一个字节不动：
   * 锚点必须**恰好出现 1 次**（`--expect-count`）；
   * **绝不原地写**：先写 `.tmp` → 回读自检 → `os.replace` **原子**替换；
   * 替换后**重新读回**核对，并可用 `--must-contain` 校验关键标记仍在。
   默认 dry-run，必须显式加 `--apply`。

```bash
# 先看（不落盘）
python chinesechess/tools/safe_replace.py --file chinesechess/src/rl/foo.hpp --old-file /tmp/o.txt --new-file /tmp/n.txt
# 确认后落盘
python chinesechess/tools/safe_replace.py --file chinesechess/src/rl/foo.hpp --old-file /tmp/o.txt --new-file /tmp/n.txt --apply
```

**禁止**：`sed -i`、`perl -i`、`Set-Content`、`[IO.File]::WriteAllText`、`Out-File`
以及任何"原地截断再写"的自制拼接脚本。

**锚点匹配不上时**：先查换行符（本仓库 CRLF/LF 混用，规则 8），用 `--old-file`
从文件里取锚点最可靠 —— **不要**因为 `edit` 拒绝匹配就换更危险的手段。

---

## 规则 2 · 每验证完一个重大结论就提交

**为什么**：上面的损失本来可以由 git 兜底 —— 但那些工作一直是**未提交状态**，
所以 `git checkout` 只能回到 R1.6 之前，`git fsck --dangling` 里 23 个悬空 commit
也没有一个包含它们。**未提交的成果 = 不存在。**

**规则**：
- 一个"重大结论"= 一组改动 + 它的**验证证据**（探针读数 / 测试通过 / 逐位对拍）。
- 验证通过后**立刻提交**，commit message 里带上结论与读数（本仓库的既有习惯就是这样，
  见 `git log`：每条都在标题里写清"做了什么 + 量到什么"）。
- 提交前必须：构建通过 + 相关探针跑过 + `chinesechess/tools/check_text_encoding.ps1` 通过。
- 不确定能否跑完完整 `ctest`（约 25 分钟）时，至少跑受影响的套件并在 message 里写明。

---

## 规则 3 · 计时只在**同一轮内**可比

**为什么**：本机还有别的负载在跑。实测同一份二进制、同样的命令，跨会话的端到端读数
会漂 ±25%（`chinesechess/docs/llm_asm_borrow_plan_2026_12.md` Part 19.7 / 17.0 的 C4）。

**规则**：只报同一轮内的**比值**；报绝对值时必须同时报出同一轮的"对照通道"跨度。
探针里凡是带"旧实现 / 当前实现"两列的，都必须在同一次运行里各测一遍。

---

## 规则 4 · 精度闸门必须打印**最坏点的自变量与两侧的值**

**为什么**：R1.20 轮量 `geluF` 精度时，`report()` 里把"有理 tanh 版"的输出当成了参考，
于是看到"我的内核在 |x|≥4 误差 1.8e-4"，差点反过来否掉**正确**的实现。
救回来的唯一线索是打印出来的 `最坏点 x=-3.7924 (-0.000182191 vs -0)` ——
`-0` 一眼就能看出是退化值、不是参考值。

**规则**：只输出 `max|Δ|` 一个数的闸门**不合格**。必须同时输出：
最坏点的输入坐标 + 新实现的值 + 参考实现的值。并且**参考实现必须是标量/独立路径**，
不能是另一个"待比较的实现"。

---

## 规则 5 · 探针的列名必须写明"生产实现"还是"探针自带参考实现"

**为什么**：`probe_attn_matrix` 的表格里写着 "`A 标量(现状)`"，而那个"现状"是探针
自己带的标量参考实现 —— 生产代码六个月前就矩阵化过了。这条误导让 A3 这个待办
空放了一个月（详见 Part 21.1）。

**规则**：探针输出里凡是标"现状/当前"的，必须注明来源；核实生产实现是否已优化，
最便宜的办法是**去生产代码里搜索关键内核名**（例：`MM::ikjk` 是否存在）。

---

## 规则 5b · 探针的输入形状必须来自**生产代码的调用点**

**为什么**：2026-12 R1.26 我把 `dot` 判成“4 累加器没用”，
依据是 `dot(n=52428800)` 测出 **1.00x**。但代码里**根本没有**这种调用 ——
`PerTensorUnitNorm` 是**逐张量**调（n = 195k / 518k / 615k / 2.9M，多数部分缓存驻留）。
按真实形状重量之后是 **1.82x**，结论直接反了（Part 27）。

**规则**：判“某个内核在大规模上有没有用”时，必须**先去生产代码里找真实调用点**，
把那些形状（含**常见的小形状**）列成表再量；**不能**拿“总参数量/总元素数”
当一个大数组去测。它们是两种完全不同的访存模式（流式 vs 部分缓存驻留）。
见 Part 27.1 的对照表。

---

## 规则 6 · 标定循环里复用出参容器 = 静默放大读数

**为什么**：`getLegalActionsBare` 是**追加**语义（不清空出参），而 `probe_sim_cost`
的 [B] 段标定循环复用了同一个 `legalIdx`。于是向量从 42 个元素涨到 42042 个，
"走法生成"被量成 47 µs（真值 6.4 µs，**虚高 7.4 倍**），并连带把"树操作 0.79 ms"
这个数养了一个月。

**规则**：
- 标定回调内部必须 `clear()`/重置出参；
- **必须把出参的 size 打出来**（这次唯一线索就是 `probs.size()` 打出了 42042）。

---

## 规则 7 · "每 X 几次"这类问题不能用读代码推断，必须数计数器

**为什么**：从 `runOneSimulation` 的代码读，一次模拟有 2 次骨干前向（展开时的策略前向
+ 估值时的 critic 前向）；实际上是 **1.03 次** —— `azPriorCache` 让 80 次模拟只 miss
2 次。差了这一次，整张优化地图都是错的（Part 23.2）。

**规则**：凡是要判断"热路径上某函数被调用几次"的，先找现成计数器，没有就加一个
（用 `long long` 计数器 + `reset/getter`，生产路径上零成本）。

---

## 规则 8 · 编码与换行

- 所有文本文件必须是合法 UTF-8、无 U+FFFD、无乱码签名 —— 用
  `powershell -NoProfile -File chinesechess/tools/check_text_encoding.ps1 -Root .` 验收（硬门禁）。
- `chinesechess/docs/*.md` **多数不带 BOM**（2026-12 实测 68 个里 63 个不带；带 BOM 的 5 个是
  `gpu_acceleration_recommendations_2026_11` / `gpu_opencl_port_feasibility_2026_11` /
  `ppo_online_advantage_2026_12` / `rl_eval_2026_12_A_abstract_layer` /
  `rl_eval_2026_12_B_algorithms`）；`chinesechess/test/*.cpp` 同样有的带 BOM 有的不带 —— **改之前先读字节**，
  保持原样。`edit` 工具会**剥掉 BOM**，用 `edit` 改完要检查并补回 —— 补回的入口是
  `python chinesechess/tools/safe_replace.py --file <f> --old-file a --new-file b --bom on --apply`
  （2026-12-26 实测：改 `README.md` 之后文件头从 `EF BB BF` 变成 `#`，而**编码闸门查不出**
  BOM 丢失；`--bom on` 就是那次加的开关，默认 `keep` = 跟着原文件）。
- 换行混用（CRLF/LF）在本仓库普遍存在。用 `edit`/`write` 时若报"找不到 old_string"，
  先用字节确认该段是 CRLF 还是 LF。

---

## 规则 9 · rlcore 的分层与类实现（参考 MetaNN 的组织方式）

**为什么**：`chinesechess/src/rl` 现在 36 995 行挤在一层里 —— 算法（`ppo.h`+`ppo.cpp` 4.7 k 行）
同时管建网、损失、编排与动作维度；优化器还是 `optimize.h` 里 8 个自由函数；
`8100` 这种动作维度硬编码在 44 处 / 12 个文件里；GPU/SIMD 内核没地方放。
要能"任意组装、便于维护"，必须先把**分层与类**定死，挪代码才有落点。

**规则**（目录树与类契约见 `rlcore/docs/architecture.md`；迁移路线见
`rlcore/docs/migration_from_srcrl_2026_12.md`）：

- **目录骨架照 MetaNN 的分区**：`data / data_copy / evaluate / facilities / operation /
  layers / policies / model / loss / alg / search / env / actions / backends`；
  `operation/` 与 `layers/` 用**同一套子树**（math / nn / tensor / conv / moe / recurrent /
  composite）—— 改一个组件时，算子和层在对应位置各找得到。
- **一个实现 = 一个类**：RL 算法（PPO / SAC / DQN / PG 家族 / BC）、骨干（MLP / ConvResNet /
  Transformer / LoopTransformer / SharedTrunk / TokenMoE）、组件（Linear / LayerNorm /
  Concat / MHA / Conv2d / MoE）各成一类。**变体靠新增类或派生类**，禁止用 `#ifdef` 或
  模式字符串在一条路径里堆分支 —— 这类开关走 `policies/` 的编译期策略标签。
- **激活类必须同时给 `f(x)` 与 `df(x)`**（一阶微分），生产路径禁止数值差分；
  精度闸门按规则 4 打印最坏点。
- **Loss 与 Optimizer 必须是类**：算法类只持有接口引用（现状 `optimize.h` 的 8 个自由函数
  要类化，状态放对象里）。
- **装配与执行分离**：`Net`/`LayerGraph` 只做装配与参数注册，执行计划与 buffer 复用归
  `evaluate/`（MetaNN 的 `eval_plan` 思路）。
- **rlcore 的任何层都不许** include 游戏头文件、依赖 Qt、或硬编码动作维度 / 状态编码
  （`8100` 这类常量由游戏侧 `ActionSpace` 注入）。
- **GPU / SIMD 只进 `backends/`**：内核只认 `float*` + 显式形状 + 布局约定，不依赖 Tensor 类型；
  新增后端 = 加一份内核 + 分派表加一项，**不改组件与算法**。
- **迁移/重组必须默认路径逐位不变**：一次一项、逐项编译、没有读数不算完成（同规则 2）。
- **成员边界（2026-12 定）**：`Tensor` 只放**表示与布局**（shape/stride/view/reshape/
  transpose/permute/slice/squeeze/unsqueeze/broadcastTo/contiguous/clone/fill/at/data/
  to/deviceHandle）；**数值算子一律是 `RL::linalg` 的自由函数**（累加到出参，
  如 `matmulAcc/lerpTo/addTo/columnMean/dot/eye`）。理由：① v1 就是"把 MM/激活/codec
  全塞进 Tensor"的 2 000 行巨型类，我们刚把它弃用；② `data/` 一旦 include `simdops`
  就绑死了后端，GPU/SIMD 换内核要改类内部；③ 多操作数/出参语义下"接收者是谁"没有好写法。
  想要 `t.sum()` 的手感就加**薄 sugar 头**（只转发，不进 Tensor 本体、不进 `data/`）。

---

## 规则 10 · 先评估方案，再执行（结构性改动）

**为什么**：2026-12 这一轮把 `src/test/tools/weights/build/docs` 逐个搬进 `chinesechess/`、
把 `rlcommon` 改名 `rlcore`、并准备把 37 k 行的 `src/rl` 迁进 `rlcore` —— 这类改动同时动
构建入口、路径引用、两个工程与几百个文件。边想边改时，"引用改全了但构建入口没改"、
"文件内容改了但文件名没改"真实发生过（本轮 `rlcore` 的 4 个测试文件名就漏改，
直接构建报 `No SOURCES given to target`）；而改到一半的树既不能提交也不好回退。

**规则**：凡是**结构性改动**（搬目录、改模块边界、改构建入口、跨工程改名、动公共层 API），
**先写评估、再动手**，评估至少包含四段：

1. **现状测绘** —— 用实测数字（文件数 / 行数 / 引用处数 / 耦合点），不写印象；
2. **落点与契约** —— 新位置、目标形态、接口与类契约；
3. **分阶段计划 + 每阶段验收** —— 每阶段都要有可复跑的读数（构建步数、ctest 项数、逐位对拍）；
4. **风险与边界 + 待决策点** —— 需要人拍板的单列，不替用户决定。

- 方案写进对应模块的 `docs/`（例：`rlcore/docs/migration_from_srcrl_2026_12.md`），
  回复里给出结论摘要；**确认后再执行**。用户明确说"直接做 / 照着搬"时从其指令，
  但"测绘结论 + 分阶段验收"仍要落成文字。
- 执行按阶段推进，每阶段完成即按规则 2 提交（提交信息带该阶段读数）。

---

## 相关文档

| 文件 | 内容 |
|---|---|
| `chinesechess/docs/encoding_safety_for_agents_2026_11.md` | 编码安全（本文件规则 8 的展开） |
| `chinesechess/docs/llm_asm_borrow_plan_2026_12.md` | 优化台账；Part 17 是唯一权威台账，Part 0 是一句话结论 |
| `chinesechess/docs/agent_strength_fixes_2026_12.md` | **棋力线一页速查**：问题清单（症状 / 根因 / 优化方法 / 读数 / 提交 / 回退开关）+ 方法学 + 无效方向 + 复跑清单 + 回归闸门；**§12 = 2026-12-23/24 那一轮的优化方法与实验结论** |
| `chinesechess/docs/opt_ledger_2026_12.md` | **优化建议总台账（2026-12-24/25）**：**27 项**逐条状态（有效 / No-Go / 待拍板）+ 读数 + 复跑；**§0.1 是方法学七条、§0.2 是"方法 → 结论 → 读数"一览**；**§8 = 待做+待拍板那 7 项的实现与读数、§9 = 搜索深度专题（模拟阶梯 / 等时口径 / 训练标签）、§10 = 落到界面程序（行为克隆走 SFT / 关闭走 RL + 训练 clone 叶子口径对齐 + **§10.4 模型名统一成 `ppo + mcts + alphazero + moe + mlp` 组件清单格式，含旧名→新名对照表**）、**§11 = 思维链（CoT）加深实验（等总模拟口径：加深两轴全 No-Go，那条"完整思维链 63.75%"是模拟数效应）**、**§12 = 单位成本落点（`probe_sim_cost_prod`：前向 46.8% / 树操作 38.1% / 走法 11.1% / 叶子 3.3%）与 critic 用途盘点、§13 = token-MoE 的 CoT 落地（等总模拟 A/B + 完整档 + 工具按骨干取默认 + `+ tokmoe + kill` 也开档）**）**；策略目标分家（监督蒸馏 vs 真 PPO）之后的全部臂都在这里 |
| `chinesechess/docs/agent_strength_eval_2026_12.md` | 棋力线的**原始读数**（§9–§14 是 2026-12 的修复与逐 agent 对局；**§15 = 2026-12-24/25 的搜索深度读数：模拟阶梯 / 等时口径 / 训练标签；§15.5 = 2026-12-26 阶梯复验（9 臂 60/60 局逐字复现 + ab-1 那一格）；§16 = CoT 加深；§17 = **生产口径每模拟成本分解**（`probe_sim_cost_prod`：前向 46.8% / 树操作 38.1% / 走法 11.1% / 叶子 3.3%，并修正 `--sims-a=1600` 在 CoT-2 下 = 2000 总模拟）**；口径 / CI / 配对检验都在这里） |
| `chinesechess/docs/agent_training_flow_2026_12.md` | **训练流程记录**（SFT→vs mcts-800→vs ab-1..4→混合，rollout 64 手、SFT 软目标）+ **ab-agent 深度阶梯的实测代价**（ab-5..9 哪些能做）+ seq/mlp 的对齐对照 |
| `chinesechess/docs/tjong_style_training_2026_12.md` | **Tjong 风格训练**：AWR（`awrLearnFromReplay`）+ fan backward + 和棋稠密化 + 辅助任务（计划）+ 统一训练流程（计划）；规则 10 的四段评估、读数与待决策点 |
| `rlcore/docs/architecture.md` | rlcore 分层与类契约（本文件规则 9 的展开，参考 MetaNN 组织） |
| `rlcore/docs/migration_from_srcrl_2026_12.md` | `chinesechess/src/rl` → rlcore 的迁移路线与可行性评估（规则 10 的样板） |
| `CLAUDE.md` / `README.md` | 构建方式与总体结构；**README 的「Agent 战绩（实测阶梯）」= 权威读数摘要**（含 ab 阶梯 / 模拟阶梯 / 等时口径 / 27 项台账），**「Agent 算法瓶颈（实测定位）」= 瓶颈清单与下一步排序**（单位成本 ≈55 µs/总模拟：**策略前向 46.8% + 树操作 38.1% + 走法 11.1% + 叶子 3.3%**；另加价值/先验质量、训练信号与吞吐） |
