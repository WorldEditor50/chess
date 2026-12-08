# AGENTS.md — 在这个仓库里工作必须遵守的规则

> 这些规则不是风格偏好，每一条都是**用真实损失换来的**。违反它们的代价在本文件里
> 写明，请按"代价"这一栏判断该不该破例。

> **目录（2026-12 重组）**：中国象棋（本文件主要描述的主工程）的 `src/`、`test/`、
> `tools/`、`weights/`、`docs/` 都在 **`chinesechess/`** 下（构建产物在
> `chinesechess/build/`）；国际象棋在 `intlchess/`（独立构建，不依赖 Qt）；两个游戏共用
> `rlcommon/`。下文所有路径都以**仓库根**为基准书写。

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
  保持原样。`edit` 工具会**剥掉 BOM**，用 `edit` 改完要检查并补回。
- 换行混用（CRLF/LF）在本仓库普遍存在。用 `edit`/`write` 时若报"找不到 old_string"，
  先用字节确认该段是 CRLF 还是 LF。

---

## 相关文档

| 文件 | 内容 |
|---|---|
| `chinesechess/docs/encoding_safety_for_agents_2026_11.md` | 编码安全（本文件规则 8 的展开） |
| `chinesechess/docs/llm_asm_borrow_plan_2026_12.md` | 优化台账；Part 17 是唯一权威台账，Part 0 是一句话结论 |
| `CLAUDE.md` / `README.md` | 构建方式与总体结构 |
