# intlchess 神经/搜索 Agent 设计(PPO · MCTS · AlphaZero · MoE · SeqTransformer/MLP)

> 状态: **已实现**。第 0~5 节是设计口径(编码、动作空间、网络形状、训练目标);
> 第 6 节是实测验收读数, 第 7 节是诚实的限制。代码在 `intlchess/src/nn_*` 与
> `intl_*_main.cpp`。
>
> 位置: `intlchess/`(独立 C++17 模块, 不依赖主工程、不依赖 Qt);主工程 `src/` 一行不改。
> 与仓库里中国象棋那套 RL(见 `docs/rl_eval_2026_12_*.md`)的关系是:**独立实现 + 对照物**。
> 那边评估出的几个结构性问题(动作空间不同构、状态对规则历史零通道、在线目标期望梯度为 0)
> 在这里**从设计上就不复现**——本文 §2.1/§3.2 会逐条标注"这条对应的是哪个评审结论"。

---

## 0. 要交付的 agent 清单

| # | agent | 一句话 | 和谁对照 |
|---|---|---|---|
| 1 | **Alpha-Beta** | `intl_search` 的迭代加深引擎(已有), 作为**棋力锚点** | 所有学习型 agent 的基准 |
| 2 | **MCTS (rollout)** | 纯 UCB1 + 随机 rollout, 无网络 | 证明"有网络 vs 没网络" |
| 3 | **MCTS + AZ** | PUCT + 策略/价值网络(AlphaZero 推理模式) | 主力 |
| 4 | **AlphaZero 训练** | 自对弈 → (π_visit, z) 回放 → 策略 CE + 价值 MSE | 训练链路 |
| 5 | **PPO** | 自对弈采样 → GAE → ratio/clip 策略梯度 | 训练链路(与 4 对照) |
| 6 | **MoE** | 稀疏专家(top-k 路由)骨干, 可替换 MLP/Transformer 的 FFN | 容量/负载 |
| 7 | **SeqTransformer** | 64 个方格当 token 的序列骨干 | 表示 |
| 8 | **MLP** | 全连接基线骨干 | 表示(最快) |

**三个骨干 × 两种训练目标**是正交的:

```
backbone ∈ { MLP, Transformer(+MoE) }
trainer  ∈ { AlphaZero(自对弈 + MCTS π 目标), PPO(自对弈 + GAE) }
agent    = backbone + trainer 的产物, 推理时可选 { 纯策略, PUCT=MCTS+网络, 随机 }
```

---

## 1. 编码(状态 / 动作)

### 1.1 状态: 64 × 20 平面(`nn_encode`)

每个平面是 64 个 `float`, 按 **a1=0, b1=1, …, h8=63** 行主序(与 `intl_board` 的 0x88
棋盘无关, 是网络自己的索引)。

| 平面 | 内容 | 为什么必须有 |
|---|---|---|
| 0-5 | 白方 兵/马/象/车/后/王 | 子力位置 |
| 6-11 | 黑方 兵/马/象/车/后/王 | 子力位置 |
| 12 | 轮到白方走 | **C2(状态对走子方零通道)的直接修复** |
| 13 | 白方王车易位权 | 规则历史 |
| 14 | 黑方王车易位权 | 规则历史 |
| 15 | 过路兵格存在 | 规则历史 |
| 16 | 白方在将军 | 搜索/战术信号 |
| 17 | 黑方在将军 | 同上 |
| 18-19 | 双方"被将军"的计数编码 (tanh(层数/8)) | 重复/紧张局面 |

总维度 **64 × 20 = 1280**。

> 对应评审: C2(90 维对"轮谁走/重复/半回合时钟"不可分)。这里 12/13/14/15 号平面
> 分别覆盖走子方、易位权、过路兵;**"重复计数/半回合时钟"由 §1.3 的 aux 输入补**,
> 因为把它们塞进平面会随局面哈希漂移(它们不是棋盘的一部分)。

### 1.2 动作: 4096 路 from×to 双射(`intl_moves`)

```
idx = from * 64 + to          (from/to 都是 0..63 的扁平坐标)
promotion 不在 idx 里: 按"同一对 from-to 的升变走法 → 索引相同, 再按
{idx, promote} 稳定排序", 让 4096 路策略空间是**双射而非哈希**
```

- **为什么不是 128 槽哈希**(仓库那边 C1 的问题): 4096 ≥ 穷尽 64×64 全部棋盘对,
  同一局面内**任意两个不同 from-to 一定落不同 idx**;升变只共用 idx(在同一 from-to 下
  是"后/车/象/马"四选一, 由 §3.1 的 aux 升变头区分)。
- 合法掩码: `mask[idx] = 1` 当且仅当存在一条合法走法编码到 idx。
- 取走法: 在 idx 上做 argmax(或按访问分布采样), 再选该 idx 下 promote=后(默认);
  若网络开了升变头, 用升变头的 argmax 覆盖。

> 对应评审: C1/C3(128 槽动作别名、动作空间不同构)。这里所有 agent **共用同一套
> 4096 双射**, 不存在"甲 agent 的动作空间是乙的并集"这种事。

### 1.3 辅助输入(aux, 可开可关)

| aux | 维度 | 内容 |
|---|---|---|
| 规则历史 | 4 | `tanh(半回合时钟/40)`, `tanh(重复计数/3)`, 轮到谁走, 是否残局 |
| 行棋方视角 | 0 / 1280 | 可选: 把棋盘翻成"轮到走的一方在下" |

aux 默认**开**并拼在平面特征后面 → 输入总长 `1280 + 4 = 1284`。

---

## 2. 网络(`nn_backbone`)

三个骨干实现同一个接口:

```cpp
struct NetIO { torch::Tensor feat; torch::Tensor aux; };      // 输入
struct NetOut { torch::Tensor policy; float value; float aux1, aux2, aux3; };
class INet { virtual NetOut forward(const float *feat, const float *aux) = 0; };
```

### 2.1 MLP 骨干(基线, 最快)

```
1284 -> 256 -> 256 -> (策略头: 4096, 价值头: 1, [升变头 4])
       激活 ReLU; 价值头 tanh 到 (-1,1)
```

参数量 ≈ 1284×256 + 256×256 + 256×4096 + … ≈ **1.5 M**(float32 ≈ 6 MB)
—— 够小到 CPU 上每秒前向几千次, 又够大能记住开局。

### 2.2 SeqTransformer 骨干

把 **64 个方格当 64 个 token**, 每个 token 的输入是"该格在 12 个棋子平面上的值 +
该格坐标嵌入" (12+16=28 维), 加一个 CLS token:

```
token = Linear(28 -> d)            d = 64(默认)
+ Block x L                          L = 4
    LayerNorm -> 8 头自注意力(64 token + CLS) -> 残差
    LayerNorm -> FFN(d -> 2d -> d) -> 残差
pool = CLS 位置输出 concat 全 token 均值
head: Linear(pool -> 4096) 策略 / Linear(pool -> 1) 价值
```
参数 ≈ **0.2 M**(d=64, L=4);够小、CPU 上也快。

### 2.3 MoE 骨干(稀疏专家)

在 Transformer(或 MLP 的"FFN 位置")上把 FFN 换成 **top-k 路由的 8 专家**:

```
gate = Linear(d -> 8) 的 softmax
top2 = 取最大的两个专家
out  = Σ_{e∈top2} (softmax_e / Σ softmax) * Expert_e(x)
另外上报 aux_loss = 8 * Σ_e (f_e * P_e)     (Switch-Transformer 式负载均衡)
```

- `aux_loss` 作为训练时的附加损失(权重默认 0.01), 并在日志里报**专家利用率直方图**;
- 推理时 top-2 只算 2 个专家 ⇒ 参数 8 倍、算力 ≈ 2 倍。
- **验收要看的不是"能不能训", 是"专家有没有塌成一个"**(利用率的方差)。

### 2.4 权重持久化

`intl_nn_model.dat`: 头部 `"ICNN" + 版本 + 骨干类型 + 每层形状`, 后面是 float32 数组。
载入时**逐层对形状**, 不匹配就拒绝(不静默)。参数总量、校验和都打进文件头。

---

## 3. 搜索(`rlcommon/src/search/mcts` — 旧 `nn_mcts` 已于 2026-12 删除)

### 3.1 PUCT(与 AlphaZero 一致, 数值口径写死)

```
select:  a* = argmax_a  Q(s,a) + c_puct * P(s,a) * sqrt(ΣN(s,·)) / (1 + N(s,a))
         Q(s,a) = W(s,a) / N(s,a)          (从**走子方**视角: 每个节点存"轮到谁",
                                           回传时按该节点走子方取 ±)
expand:  用网络 (p, v): 先验 p 与子节点合法的 mask 相乘后重新归一; v 作叶子估值
backup:  v 沿路径回传, 每个节点按"轮到谁"翻号
root:    Dirichlet(0.3) 噪声: p ← (1-ε)p + ε·noise, ε = 0.25(仅训练时)
终局:    直接给 ±1(走子方视角) / 0, 不走网络
```

实现要点(都来自评审里那边的真实坑):

| 要点 | 那边踩过的坑 |
|---|---|
| **符号只在一个地方翻**: 节点存 `sideToMove`, backup 时按它翻号 | DQN+MCTS 的 UCB1 用 `+Q` 而别的 MCTS 用 `−Q`(B15) |
| **叶子值统一走子方视角**(终局与非终局同一 frame) | B16(frame 混用) |
| **终局用 `getResult()` 而不是"王还在不在"** | B17(`isGameOver()` 看不见将杀/判和) |
| **根节点无合法走法 = 将杀/困毙, 直接返回** | 一些实现会返回"第一手"造成鬼步 |
| **重复局面在树内也判和**(否则训练会学出"靠循环拖和") | C4 |

### 3.2 三种 agent 共用同一棵树

| 模式 | 叶子估值 | 先验 | 用途 |
|---|---|---|---|
| `MCTS` (rollout) | 随机走到底线, 用终局 ±1 | 均匀 | 对照: 无网络 |
| `MCTS+AZ` | 网络价值头 | 网络策略头 | 主力 agent |
| 训练时的"采样器" | 同上 | 同上, 训练时加 Dirichlet | 产生 (π, z) |

> 对应评审: B19(自指问题)在这里是**显式承认**的: 叶子值来自同一张网, 所以
> AZ 不是无偏的 Bellman 备份, 而是"策略改进算子"。文档与读数里都按这个口径写。

---

## 4. 训练

### 4.1 样本格式

```
Sample { feat[1284], aux[4], policyTarget[4096](访问分布/采样分布), valueTarget z∈[-1,1],
         (PPO 额外: oldLogp[4096], adv) }
```

`z` 一律取**该局面走子方视角**的终局结果(±1 / 0)。

### 4.2 AlphaZero 目标(`rlcommon/src/alg/selfplay`, trainer=az; 旧 `nn_train` 已删)

```
L = CE(π_visit ‖ p_θ) + λ_v · MSE(v_θ, z) + λ_moe · aux_loss
```
- `π_visit` = 温度 τ=1 下的根访问分布(前 N 手加 Dirichlet);
- 回放池: 最近 K 局(默认 8 局), 每局只存"局面 → (π, z)";
- 优化器: Adam(lr=1e-3, β=(0.9,0.999)), 梯度裁剪(全局范数 1.0);
- **验收判据**: ① 10 局自对弈后的策略 CE 低于训练前(拿同一批样本当验证集);
  ② 对 random agent 胜率 ≥ 90%; ③ 对 depth-2 AB 不要求赢, 但**不能输得太难看**(< 30% 胜率记 No-Go)。

### 4.3 PPO 目标(`rlcommon/src/alg/selfplay` 的 `PPOTrainer`, trainer=ppo)

与 §4.2 的差别只有三处, 都是为了"真的叫 PPO":

```
π_old 在采样时记录;  更新时 ρ = π_θ/π_old
A_t 由 GAE(γ=1, λ=0.95) 从**终局 z** 反推(对局 ≤ 300 ply, γ=1 下等价于 Monte-Carlo 优势)
L = -min(ρ·A, clip(ρ,1±0.2)·A) 的均值 + λ_v·MSE(V, G) - β·entropy
```
- 策略分布 = softmax(logits + 合法掩码); 采样温度 τ=1(训练)/ τ→0(评估);
- **验收判据**: clip 比例落在 0.02~0.4(太低=没在学, 太高=步子太大), 熵不塌到 0;
  同一批样本上**多 epoch 更新**(默认 4), 这是与"蒸馏式 PPO"的关键区别。

> 对应评审: B3(在线目标期望梯度 0)在这里不存在: 我们用**批量**更新 + GAE 优势,
> 更新时 `π_old` 固定, 且**多 epoch** 复用同一批数据。

### 4.4 训练循环

```
for gen in 1..G:
    自对弈 K 局(用当前网 + MCTS 或纯策略采样)
    进回放池, 训练 E 个 epoch
    每 G/5 代落一次盘 + 打一场"对 random / 对 depth-2 AB"的评估(固定 40 局, 交替先后手)
```

---

## 5. 命令行与接线

| 命令 | 作用 |
|---|---|
| `intlchess_train --backbone mlp\|transformer\|moe --trainer az\|ppo --games 10 --sims 64 --out model.dat` | 训练 |
| `intlchess_selfplay --model model.dat --games 4 --sims 128` | 用训练好的 agent 自对弈并打印统计 |
| `intlchess_cli --white ai:ab:4 --black rl:model.dat:sims=64` | 命令行对弈(新增 `rl:` 前缀) |
| `intlchess_gui` | 模式下拉里新增 `人机 · RL 模型`/`机机 · AB vs RL`(可选) |
| `intlchess_eval --a <spec> --b <spec> --games 20` | 配对评估 + 胜率/95% 区间(照 `bench_anchor` 的写法) |

`rl:` 这一路实现为 `PlayerBase` 子类, 因此**命令行与 GUI 都不用改循环**——这是
`intl_players.h` 那层薄抽象的价值(对应评审 A3: 决策接口带预算)。

---

## 6. 测试与验收(硬门禁)

### 6.1 测试(全部进 ctest, `ctest` 5/5 通过)

| 测试 | 内容 | 实测 |
|---|---|---|
| `test_intl_rules` | 规则内核: 20 条公开 perft + 190 条规则/记谱断言 | 190/190 |
| `test_intl_nn` | 张量/编码/动作空间; 三种骨干的**数值梯度**对照(40 参数/骨干) | 322/322; maxAbsErr: MLP 1.1e-05 / Transformer 1.2e-02 / MoE 3.6e-02 |
| `test_intl_search_common` | 共用层搜索 + adapter 联立: 一步杀(规则式/rollout 叶子)/ 终局根(将杀·困毙)/ 温度可复现 / 值口径 / RlPlayer 与共用层同一选点 / 200 手增量哈希逐手对拍 | 677/677 |
| `test_intl_train` | 3 骨干 × 2 训练目标(走共用层训练器): 自对弈→训练→落盘→载入往返(前向差 < 1e-5) | 169/169 |
| `intl_gui_selftest` | GUI 点 e2 → e4, 棋谱出现 `e4` | 通过 |

### 6.2 训练实跑(CPU, 本机实测)

| 配置 | 规模 | 读数 | 耗时 |
|---|---|---|---|
| MLP + AlphaZero | 12 局 × 64 sims × 4 epochs (922 样本) | policyLoss 3.23→2.99, entropy 3.23→3.03, valueLoss 0.25 | ~2 min |
| MLP + AlphaZero | 40 局 × 128 sims × 6 epochs (3,488 样本) | policyLoss → 2.98, entropy → 2.74, valueLoss 0.38 | ~6 min |
| Transformer + PPO | 4 局 × 32 sims × 2 epochs (268 样本) | policyLoss 0.064, valueLoss 0.41, entropy 3.28, clipFrac 0.0 | 19 s |
| MoE + AZ / PPO | 冒烟(2 局 × 8 sims × 1 epoch) | 全链路通过, 损失有限 | < 1 s |

> 说明: PPO 的 `policyLoss` 读数是 **-A 的占位**(不是 CE), 符号不保证; 有意义的读数是
> `valueLoss`、`entropy` 与 `clipFraction`。1 epoch 内 `clipFrac=0` 是**正确**的
> (π_old 就是当前策略, ρ≡1); 要看到 clip 生效需要同一批数据多 epoch 更新。

### 6.3 棋力(诚实读)

| 对局 | 局数 | 结果 |
|---|---|---|
| AB(depth=2) vs RL(mlp, 32 sims) | 4 | AB 4:0 |
| RL(mlp, 16 sims) vs random | 10 | 0 胜 9 和 1 负 |
| RL(mlp, 32 sims) vs random | 6 | 0 胜 5 和 1 负(5 局截断) |
| RL(pure policy) vs random | 10 | 0 胜 10 和(10 局截断) |

**结论: 训练链路是通的、可复现的, 但这些模型还不强。** 原因不是"链错", 而是:
样本量(千级)与网络(70 万参数)对这个游戏都太小; 自对弈的对手永远是"上一代自己"。
要提升到"能赢 random", 量级上需要 10⁴~10⁵ 局 + 更大的网 + 更多 sims(CPU 上数小时到数天),
见 §7。**不把"跑通了"说成"训好了"。**

---

## 6.4 图形界面 (参照中国象棋主窗口)

界面按 `src/mainwindow.{h,cpp,ui}` + `src/chessboard_render.cpp` 的结构重做
(`intlchess/src/gui_*`):

| 文件 | 对应中国象棋那边 | 内容 |
|---|---|---|
| `gui_board.{h,cpp}` | `chessboard_render.cpp` | 木质棋盘、高 DPI 抗锯齿、选中/上一步/将军三色高亮、落点提示、拖拽、思考覆盖层 |
| `gui_widgets.{h,cpp}` | `thinkingindicator.cpp` / `metricsview.cpp` | 旋转粒子+呼吸点的"思考中"指示条; 走法记录(点击跳转) |
| `gui_mainwindow.{h,cpp}` | `mainwindow.cpp` + `.ui` | 菜单/工具栏/双方 agent 选择/局面信息/棋谱库/异步 AI |
| `gui_main.cpp` / `gui_selftest*` | `main.cpp` | 入口与冒烟测试 |

**关键设计 (每一条都对应一个旧实现里会踩的坑)**:

1. **AI 后台线程**: 搜索在 `QtConcurrent` 里跑, 主线程只收结果。用
   `generation` 计数丢弃"悔棋/新局之后才回来的过期结果" —— 同步版不存在这个
   竞态, 换成异步之后必须显式处理, 否则会看到"悔棋后 AI 又落了一手"。
2. **悔棋与"这一局走过的着法"分开**: `m_san`/`m_coord` 是"这局一共走过的",
   悔棋只退局面, 不删着法; 重做/跳转都从 `m_coord` **按 UCI 重放**。
   否则"悔到第 3 手再重做"就没有着法可重放。
3. **棋谱库是纯文本** (`intlchess_games.tsv`, 一行一局): 不引 SQLite ——
   几行文本不值得多一个依赖; 载入时按 UCI 逐手重放, 与 `rl:` 评估共用同一套
   走法解析。
4. **GUI 只是 `intlchess_core` 的前端**: 规则/终局/记谱/SAN 全在 core 里,
   命令行版与 GUI 走同一份代码 (设计文档 §5 的原则)。
5. **`--selftest` 走与鼠标完全相同的路径**: 不是"调内部函数", 而是
   `BoardWidget::simulateClick()` -> `onSquareClicked()` -> 落子;
   另外单独编一个**控制台子系统**的 `intlchess_gui_selftest` 让断言文字可见
   (GUI 本身是 WIN32 子系统, stdout 不可见)。
## 7. 已知限制(先说在前)

1. **CPU、小网、少样本**: 目标不是"训练出强棋手", 而是"训练链路正确、可复现、读数诚实"。
   棋力对照只做 random 与 depth-2 AB, **不做** Elo 外推。
2. **CUDA/SIMD 不在本模块**: 这里的浮点实现是标量 + `std::thread`, 主工程 `src/rl` 里那套
   AVX2/GPU 内核没有复用(依赖太多)。要做高性能训练应该把张量层换过去。
3. **MoE 的验收只到"专家没塌"**: 不承诺"MoE 比 MLP 强"——样本量不够支撑这个结论。
4. **PPO 的价值目标用 Monte-Carlo 回报**(γ=1): 对局有终局 ±1, 这种设定下 GAE 等价于
   带 λ 平滑的 MC;选它是因为"值目标不依赖自举"能避开评审里 B5(自举+自指)那类问题。
