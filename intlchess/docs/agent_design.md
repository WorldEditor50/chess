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

### 0.1 范围: 只做这六项, 其余 agent 不做

上表 8 行里真正的"agent"是 6 个 (AB 是锚点、AZ 训练只是 #3 的产物链路):
**PPO / MCTS / AlphaZero / MoE / SeqTransformer / MLP**。这六项是**本轮范围**,
全部已实现并进入 ctest 与命令行:

| agent | 代码落点 | 入口 |
|---|---|---|
| PPO | `rlcommon/src/alg/selfplay.cpp`(`PpoTrainer`) | `intlchess_train --trainer ppo` |
| MCTS(无网络) | `intl_player_agents.cpp`(`MctsPlayer`) + `rlcommon/src/search/mcts` | `mcts:<sims>` (cli / eval / GUI) |
| AlphaZero | `rlcommon/src/alg/selfplay.cpp`(`AzTrainer`) + `intl_rl_player.cpp` | `intlchess_train --trainer az`、`rl:<path>:<骨干>:sims=N` |
| MoE | `rlcommon/src/nn/nn_net.cpp`(4 专家 top-2 + 负载均衡 aux) | `--backbone moe` / `rl:...:moe:...` |
| SeqTransformer | `rlcommon/src/nn/nn_layers.cpp`(64 token) | `--backbone transformer` / `rl:...:transformer:...` |
| MLP | 同上(稠密) | `--backbone mlp` / `rl:...:mlp:...` |

**不做**: SAC / DQN / DQN+MCTS / EVAB 等 off-policy 或值学习方法。三条理由, 都是
本模块的具体约束, 不是"没时间":

1. **重复实现的风险大于收益**。它们在中国象棋主工程 `src/rl/` 里已经存在, 且与本模块
   共用 `rlcommon` 内核; 在 `intlchess` 再写一份等于第二套实现 —— 仓库对"两套 PUCT"
   已经付过账 (`rlcommon_shared_layer_plan_2026_12.md` §4.1 的 12 条 bug 台账)。
2. **收益点在本模块不成立**。off-policy 的价值主张是"样本复用", 前提是能采到**足量、
   有分布变化**的样本; 而这里的现实是 3000 局自对弈就已经"分辨不出"两个超参配方
   (§6.3), 再叠 replay buffer / 目标网络 / ε 调度三套超参, 只会把**无法归因的差异**
   引进棋盘力对比。
3. **对照物已经够用**。要回答"网络值不值得"这个问题, 无网络 MCTS 是比 DQN
   干净的对照 (同一棵树、同一动作空间, 见 §3.3); DQN 会同时改变树、叶值与目标,
   差值是三项混在一起。

要复现 SAC/DQN 的结论, 用主工程那一套 (同一 `rlcommon` 内核), 不要在 `intlchess` 重写。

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

### 3.3 无网络 MCTS 是一个独立 agent (`mcts:` spec)

第一行那格"对照: 无网络"原本只有测试里用 (`test_intl_search_common` 直接调
`RolloutEvaluator`), **没有任何生产入口** —— 也就是说"网到底加了什么"这个问题
在命令行上回答不了。2026-12 补齐为 `PlayerBase` 子类 `MctsPlayer`
(`intlchess/src/intl_player_agents.cpp`), spec:

```
mcts:<sims>[:c_puct=V][:rollout=N][:temp=T]      # 例: mcts:64 / mcts:128:rollout=80
```

三条设计决定 (每条都有具体代价在背后):

| 决定 | 为什么 |
|---|---|
| **复用 `rlcommon::searchPuct`**, 不自写 UCB1 树 | "两套 PUCT"是本仓库已经踩过的坑; 状态/值视角/先验归一的 4 个老 bug 全部修在这棵树里 |
| **叶子用 `RolloutEvaluator`**(随机走到底), 不用启发式评估 | 要和 `rl:...:mcts` 保持**唯一差异 = 叶子有没有网络**。掺进手工评估函数, 差值就变成"网络 vs 我写的评估函数" |
| **spec 解析遇错必须报错**, 不退回默认值 | 打错一个字符 (`mcts:abc`) 若静默变成 `sims=64`, 会把"A/B 配置错误"读成"两种配置没差别" —— 本仓库在训练分辨率上已经吃过这个亏 (600 局仍分辨不出) |

**同轮实测 (同一二进制, `intlchess_eval --pairs`, 配对执白)**:

| 对局 (A vs B) | 局数 | A 得分 | Elo(A-B) | LOS | 结论 |
|---|---|---|---|---|---|
| `mcts:64` vs `rl:model_az_mlp.dat:mlp:sims=64` | 40 | 9 胜 31 和 0 负 · **0.613** CI[0.458,0.747] | +80 CI[−29,+188] | 0.928 | 不显著, 但 **0 负** |
| `mcts:64` vs `ab:2` | 20 | 0 胜 2 和 18 负 · **0.050** CI[0.009,0.236] | −512 CI[−819,−204] | 0.000 | AB(2) 明显更强 |

两条读法 (都是负面的, 必须写下来):

1. **当前练出来的网络, 在同等模拟数下没有表现出比随机 rollout 更强的棋力** ——
   它对无网络 MCTS 0 胜 9 负 31 和。这是"网络净贡献≈0"的直接证据, 与 §6.3
   "越训越弱"的结论一致; 但它**不是同算力对比**: 无网络 MCTS 每手约
   51 ms(64 sims × 60 手 rollout, 0.79 ms/模拟), AZ 64 sims 每手约 17 ms
   (0.27 ms/模拟), 即无网络那侧**贵约 3 倍**。本机 CPU 上"同等算力"意味着
   给网络 192 sims, 这一格还没测。
2. **两者都远低于 AB(2)**: 无网络 MCTS −512 Elo, 之前的 AZ 模型 −645 Elo。
   于是"更强的搜索"在这台机器上还追不上一个深度 2 的 alpha-beta —— 这是
   小网 + 少样本 + CPU 的结果, 不是搜索骨架的问题 (骨架的正确性由
   一步杀/终局根/温度可复现那几条断言钉住)。

### 3.4 先验温度 (`priorTemperature`) —— 把"意外的锐化"变成显式旋钮

`Evaluation::prior` 修成 softmax 概率之后, 开局实测根先验是 `max 0.064 / min 0.037`
(均匀 = 0.05) —— 未训练/小样本的策略头在合法动作上几乎均匀, 64 次模拟下**几乎没有
引导作用**。而修正**之前**的旧代码 (clamp(logit,0) 再归一) 实测是 `max 0.384 / min 0.000`,
等价于"温度 ≈ 0.2 + 把一半走法硬清零"。那点意外的锐化在 400 局规模上竟然更有效
(§6.2 的锚点表), 于是:

```
p_i ← p_i^(1/T) / Σ_j p_j^(1/T)      T 夹在 [0.05, 20]
```

- 实现放在 `searchPuct` 里 (对**已归一概率**做), 于是对任何 `Evaluator` 都成立,
  对 softmax 输出恰好等价于 `softmax(z/T)`; T=1 是逐位不变的空操作 (有断言钉住);
- 入口: 训练 `intlchess_train --prior-temp V`、推理 `rl:<path>:<骨干>:sims=N:priortemp=V`
  (label 会变成 `...@T0.50`, 免得 A/B 两臂读串);
- 判据 (`test_rlcommon_search`): 与 `p^(1/T)` 归一**逐项**比 (最坏点打印), 归一化和仍为 1,
  T<1 最大先验变大 / T>1 变小, 极端值被夹住后依然归一。

> 这一节的存在本身就是一条教训: 修正语义错误之后, 之前**靠错误获得的效果**必须
> 用显式参数重新表达, 否则会误读成"修坏了"。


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
- **π_old 从哪来**: 采样时 `NetEvaluator` 给的"合法位上的 softmax 概率"(见 §3.1 与
  `Evaluation::prior` 的契约)。这一条 2026-12 之前是错的 —— 当时把策略头 logits 直接
  当概率存进 `oldPolicy`, ρ 在**第一次更新之前**就不是 1, 实测 `clipFrac`
  (epochs=1 / 单 batch, 理论上必为 0) 是 **0.975**。修在 `NetEvaluator` 一处,
  门禁见 `test_rlcommon_alg` 的两条新断言 (`logits − ln p` 恒等 + 首更新前 `clipFrac==0`),
  回退修复会让它们分别报"跨度 6.7e-02"与 `clipFrac=1.000`。
- **验收判据**: clip 比例落在 0.02~0.4(太低=没在学, 太高=步子太大), 熵不塌到 0;
  同一批样本上**多 epoch 更新**(默认 4), 这是与"蒸馏式 PPO"的关键区别。
  修完后的实测 (4 局 × 16 sims, epochs=2): mlp **0.000** / transformer **0.094** /
  moe **0.000** —— 第二遍才开始裁, 符合"第一遍 rho≡1"的理论预期。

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
| `intlchess_train --backbone mlp\|transformer\|moe --trainer az\|ppo --games 10 --sims 64 --out model.dat` | 训练 (六种组合: 三骨干 × 两目标) |
| `intlchess_cli --white ab:4 --black rl:model.dat:mlp:sims=64` | 命令行对弈 (RL 模型) |
| `intlchess_cli --white ab:4 --black mcts:128` | 命令行对弈 (无网络 MCTS, 不需要权重文件) |
| `intlchess_cli --white ab:4 --black rl:model.dat:mlp:sims=64:priortemp=0.5` | 推理端先验温度 (`rl:` spec, 只影响选点) |
| `intlchess_train ... --prior-temp 0.5` | 训练端先验温度 (自对弈时也生效, 见 §3.4) |
| `intlchess_gui` | 下拉框: 人类 / AB 四档 / 随机 / **无网络 MCTS 32·128** / `models/*.dat` 的 RL 模型 |
| `intlchess_eval --a <spec> --b <spec> --pairs N [--temp T]` | 配对评估 + 胜率/Elo/95% 区间/LOS; `--temp` 给两侧的 `mcts:`/`rl:` 加**选点采样温度** (0 = argmax, 默认) |

`rl:` 与 `mcts:` 都实现为 `PlayerBase` 子类, 因此**命令行与 GUI 都不用改循环**——这是
`intl_players.h` 那层薄抽象的价值(对应评审 A3: 决策接口带预算)。

---

## 6. 测试与验收(硬门禁)

### 6.1 测试(全部进 ctest, `ctest` 5/5 通过)

| 测试 | 内容 | 实测 |
|---|---|---|
| `test_intl_rules` | 规则内核: 20 条公开 perft + 190 条规则/记谱断言 | 190/190 |
| `test_intl_nn` | 张量/编码/动作空间; 三种骨干的**数值梯度**对照(40 参数/骨干) | 322/322; maxAbsErr: MLP 1.1e-05 / Transformer 1.2e-02 / MoE 3.6e-02 |
| `test_intl_search_common` | 共用层搜索 + adapter 联立: 一步杀(规则式/rollout 叶子)/ 终局根(将杀·困毙)/ 温度可复现 / 值口径 / RlPlayer 与共用层同一选点 / **`mcts:` agent (spec 解析 + 一步杀 + 整局 0 非法)** / 200 手增量哈希逐手对拍 | 693/693 |
| `test_intl_train` | 3 骨干 × 2 训练目标(走共用层训练器): 自对弈→训练→落盘→载入往返(前向差 < 1e-5) | 169/169 |
| `intl_gui_selftest` | GUI 点 e2 → e4, 棋谱出现 `e4`; **8 个固定 agent 项全部可构造** | 通过 |
| (共用层) `test_rlcommon_alg` | ppoPolicyGrad 数值差分 / GAE / MoE aux / **NetEvaluator 的 prior 必须是 softmax 概率** / **PPO 首更新前 clipFrac==0** | 62/62 |
| (共用层) `test_rlcommon_search` | 玩具环境的 PUCT 判据 + **先验温度 p^(1/T) 逐项对拍 / T=1 零影响 / 极端值夹紧** | 96/96 |

### 6.2 训练实跑(CPU, 本机实测)

| 配置 | 规模 | 读数 | 耗时 |
|---|---|---|---|
| MLP + AlphaZero | 12 局 × 64 sims × 4 epochs (922 样本) | policyLoss 3.23→2.99, entropy 3.23→3.03, valueLoss 0.25 | ~2 min |
| MLP + AlphaZero | 40 局 × 128 sims × 6 epochs (3,488 样本) | policyLoss → 2.98, entropy → 2.74, valueLoss 0.38 | ~6 min |
| Transformer + PPO | 4 局 × 32 sims × 2 epochs (268 样本) | policyLoss 0.064, valueLoss 0.41, entropy 3.28, clipFrac 0.0 | 19 s |
| MoE + AZ / PPO | 冒烟(2 局 × 8 sims × 1 epoch) | 全链路通过, 损失有限 | < 1 s |
| 三骨干 × PPO(先验修好后) | 4 局 × 16 sims × 2 epochs | clipFrac: mlp **0.000** / transformer **0.094** / moe **0.000** | ~1 s 每个 |

> 说明: PPO 的 `policyLoss` 读数是 **-A 的占位**(不是 CE), 符号不保证; 有意义的读数是
> `valueLoss`、`entropy` 与 `clipFraction`。1 epoch 内 `clipFrac=0` 是**正确**的
> (π_old 就是当前策略, ρ≡1); 要看到 clip 生效需要同一批数据多 epoch 更新。
> 这条"必须为 0"在 2026-12 之前是**不成立**的 (实测 0.98~1.00) —— 根因是
> `NetEvaluator` 把 logits 当概率交出去 (§4.3 与共用层方案文档 §4.1 第 13 条)。

### 6.3 棋力(诚实读)

| 对局 | 局数 | 结果 |
|---|---|---|
| AB(depth=2) vs RL(mlp, 32 sims) | 4 | AB 4:0 |
| RL(mlp, 16 sims) vs random | 10 | 0 胜 9 和 1 负 |
| RL(mlp, 32 sims) vs random | 6 | 0 胜 5 和 1 负(5 局截断) |
| RL(pure policy) vs random | 10 | 0 胜 10 和(10 局截断) |
| **`mcts:64` vs RL(mlp-3000局模型, 64 sims)** — 先验 bug 修复**之前** | 40 | MCTS 9 胜 31 和 **0 负** (得分率 0.613) |
| **同上, 先验 bug 修复**之后** | 40 / 60 | 40 局: 11 胜 23 和 **6 负** (0.562); 60 局: 17 胜 32 和 11 负 (**0.550**, Elo +35 CI[−53,+122], LOS 0.782, 不显著) |
| **`mcts:64` vs AB(depth=2)** | 20 | MCTS 0 胜 2 和 18 负 (Elo −512 CI[−819,−204]) |
| `mcts:64` vs random (分先后手看) | 20 | 执白 2 胜 8 和 · 执黑 9 胜 1 和 |
| `mcts:256` vs random (同口径对照) | 12 | 执白 3 胜 3 和 · 执黑 4 胜 2 和 |

**结论 (三条, 都是负面的或限制性的)**:

1. **修完先验 bug 之后, 网络模型的表现明显变了**: 从"对无网络 MCTS 0 胜 31 和"变成
   "6 胜 23 和 11 负" —— 它终于能赢一些局了。但**仍然不显著** (40 局 Elo 区间跨 0;
   60 局 0.550, CI[0.425,0.669])。注意这个模型是**在 bug 期间训练的**(它的 π 目标与
   自对弈先验都是在错的先验下产生的), 所以这组数只说明"推理端修复立刻有可见收益",
   不说明"训练也变好了" —— 训练端要重跑才知道。
2. **弱 agent 上有很强的先后手偏置, 且它随算力消失**: `mcts:64` 对 random 执白
   2 胜 8 和、执黑 9 胜 1 和; 换 `mcts:256` 后变成 3 胜 3 和 / 4 胜 2 和。
   同时 `ab:2` 对 random 是**两个先手都 10:0** —— 所以这不是对局/编码的先后手 bug
   (那条对照就是为了排除它), 而是"低模拟数下 rollout MCTS 拿不到先手优势"的表现。
   记在这里是因为它很容易被误读成"黑方有利"。
3. **两者都远低于 AB(2)**: 无网络 MCTS −512 Elo, 之前的 AZ 模型 −645 Elo。
   于是"更强的搜索"在这台机器上还追不上一个深度 2 的 alpha-beta —— 这是
   小网 + 少样本 + CPU 的结果, 不是搜索骨架的问题 (骨架的正确性由
   一步杀/终局根/温度可复现/先验-softmax 那几条断言钉住)。

### 6.3.1 训练端 A/B: 先验口径 / 先验温度 (同一轮, 同预算)

四臂都是 MLP + AZ、`400 局 × 64 sims × 2 epochs × lr 1e-3`、同一 `--seed`, 只差先验。
对 `random` 的配对赛用**同一锚点、同一局数、同轮配对**; 主表两臂各 300 局
(两批不同种子: 120 局 + 180 局, 因为单批 120 局时两臂差异还没排除噪声):

| 臂 | 自对弈样本 | avgPlies | 对 `random` (300 局配对) | Elo 对 random | 对 `ab:1` | 对 `ab:2` |
|---|---|---|---|---|---|---|
| 修正先验 T=1 | 36080 | 90.2 | 34 胜 262 和 4 负 · **0.5500** ±0.0099 | +35 CI[21,48] | **0:40** | 0:30 |
| 修正先验 **T=0.5** | 37564 | 93.9 | 87 胜 204 和 9 负 · **0.6300** ±0.0145 | **+92 CI[72,114]** | **0:40** | — |
| 修正先验 T=0.25 | 36830 | 92.1 | (120 局) 22 胜 96 和 2 负 · 0.583 | +58 CI[−4,+121] | **0:40** | — |
| 旧行为 (logits, `PRIOR_LEGACY=1`) | 33856 | 84.6 | (120 局) 21 胜 93 和 6 负 · 0.562 | +44 CI[−19,+106] | **0:40** | — |

**两臂直接比 (T=0.5 − T=1)**: 得分率差 **0.0800**, SE 0.0175, **z = 4.56** —— 显著。
也就是说"把先验锐化到 T=0.5"在这套预算下带来约 +57 Elo (对同一锚点), 而 T=0.25
(0.583) 与旧行为 (0.562) 都落在 T=1 (0.550) 与 T=0.5 之间、区间互相重叠, 分不开。

**稳健性检查 (换更少截断的口径)**: 同样两臂改用 `--maxplies 200` 各跑 60 局
(第三个种子): T=1 **0.600** (16 胜 40 和 4 负), T=0.5 **0.658** (21 胜 37 和 2 负)
—— 方向不变 (差 0.058, 单独不显著)。

### 6.3.2 评估分辨率: `intlchess_eval --temp` (选点采样温度)

问题不是"局数不够", 而是**大量对局根本不产生胜负**: `T=1` 臂 vs `random` 的 120 局里
**105 局在 120 手被截断**(记和), 200 手仍有 36/60。原因是 temperature=0 时两个 agent
几乎每局走同一盘棋, 于是"谁赢"这件事被和棋吃掉, A/B 的区间宽得没有分辨力。

`intlchess_eval --temp T` 给两侧的 `mcts:`/`rl:` append `:temp=T` (**已有 `temp=` 的不覆盖**;
`ab:`/`random` 没有采样, 会明确提示"没有应用", 不静默忽略)。同种子 60 局的对照:

| 口径 (T=1 臂 vs random, 60 局, 同种子) | A 胜/和/负 | 截断 | 得分率 |
|---|---|---|---|
| `--temp 0` (argmax) | 7 / 53 / 0 | 53 | 0.558 |
| `--temp 1.0` | **16** / 44 / 0 | **44** | **0.633** |

胜局翻了一倍多、截断少了 9 局 —— 采样温度同时改善了两件事: 分辨率 (胜负变多) 与
棋力读数 (会探索的 agent 更能抓住 random 的失误)。门禁在 `test_intl_search_common`:
`rl:` spec 的 `priortemp=`/`temp=` 解析 (含非法值必须报错) + "同一 agent 连下 12 次:
temp=0 只有 1 种走法, temp=2 出现多种"。

> 注: 这**不是**棋力增强 —— 训练时用采样、评估用 argmax 是标准做法; 这里只是因为
> 双方都弱到"argmax 会把对局拖成和棋", 才用采样把胜负逼出来。


三条结论, 一条比一条重要:

1. **先验口径修复本身没有让棋力变差, 但也没有让它变好**: 旧行为 0.562 vs 修正 0.550
   (120 局), 区间几乎重合。真正带来差异的是**先验温度**这个显式参数 (z≈4.6)。
   这修正了上一轮"旧行为(clamp logit)意外锐化更有用"的猜测 —— 锐化有用, 但
   clamp+清零那种锐化并**不是**最好的取值。
2. **两个弱模型互打的 60 局配对不能读作棋力**。`T=1 vs 旧行为` 是 −191 Elo
   (CI[−291,−91], LOS 0.000), 看着很硬; 按先后手拆开 —— 那 30 个胜局**全部落在同一色**
   (赢的一方都是执黑, 另一方执白全和); 随后 `T=0.5 vs 旧行为` 给出镜像的 +191,
   三条结果构成 **A>B>C>A 的循环** (非传递)。所以那组数字是"谁能把摆子推成赢",
   不是棋力。**可靠口径: 对固定锚点 (`random` / `ab:N`), 同局数同先后手** ——
   §6.3 表里那些 `mcts:` 与 `rl:` 的互打, 只有落在两色都成立时才可读。
3. **四个臂对 `ab:1` 都是 0:40**, 对 `ab:2` 0:30; 对 `random` 也只有 +35~+92 Elo ——
   400 局预算的产物棋力仍远低于深度 1~2 的 alpha-beta。这一条与先验修复无关,
   是规模问题; 要把"能赢 random"推到"能和 ab:1 互有胜负", 需要的是 10⁴ 局量级 +
   更大网络 (见 §6.3 与 §7)。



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
   `intlchess_eval` 会打印 Elo 与 95% 区间, 但**结论只按区间读** (区间跨 0 就写"不显著"),
   不做外推 (例: 现在没有任何一格数据支持"再练 10 倍就会赢 AB(2)")。
2. **CUDA/SIMD 不在本模块**: 这里的浮点实现是标量 + `std::thread`, 主工程 `src/rl` 里那套
   AVX2/GPU 内核没有复用(依赖太多)。要做高性能训练应该把张量层换过去。
3. **MoE 的验收只到"专家没塌"**: 不承诺"MoE 比 MLP 强"——样本量不够支撑这个结论。
4. **PPO 的价值目标用 Monte-Carlo 回报**(γ=1): 对局有终局 ±1, 这种设定下 GAE 等价于
   带 λ 平滑的 MC;选它是因为"值目标不依赖自举"能避开评审里 B5(自举+自指)那类问题。
