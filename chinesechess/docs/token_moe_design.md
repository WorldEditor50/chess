# Token 级 MoE 设计（Xiangqi Transformer 内嵌专家）

> 本文回答：**“token 级的 MoE 到底是怎么设计的？”** —— 不是“每个局面选一次专家”
> （现有的 `SparseMoE`），而是**每一个 token（每格）各自选专家**，发生在序列
> Transformer 的 FFN 里。本文只给设计，不改代码；最后给出实现落点、验证清单与 A/B 方案。
>
> 相关背景：
> * `chinesechess/docs/seq_transformer_design.md` —— 现有 `SeqTransformerExpert` 的结构（T=90、D=tokDim、
>   dff=3D、Pre-LN 残差、手写反向）；
> * `chinesechess/docs/seqmlp_agent_2026_10.md` —— 现有的“每局面选一次专家”的 MoE + 摘要适配层；
> * `chinesechess/docs/moe_gate_experiment_2026_10.md` —— 门控变体、路由偏斜、无辅助损失偏置的实测。

---

## 0. 一句话

**把每个 block 里共享的 `ffnUp(D→dff) + ffnDown(dff→D)` 换成“按 token 路由的 E 个小 FFN”**：
对第 t 个 token 的隐状态 `h_t ∈ R^D`，门控给出 `E` 个分数，取 top-k（先做 k=1），
只算被选中的专家，输出 `y_t = Σ_{i∈S_t} g_{t,i} · Expert_i(h_t)`，再走原来的残差与 dropout。
**算力 ≈ 原 FFN（k=1）/ 2× 原 FFN（k=2），参数量 ×E，路由次数从“每局面 1 次”变成
“每局面 T=90 次”。**

---

## 1. 为什么是 token 级（而不是现有的 per-board MoE）

| | 现有 per-board MoE（`SparseMoE`） | token 级 MoE（本文） |
|---|---|---|
| 路由粒度 | **每个局面**一次：`gate ∈ R^E` | **每个 token** 一次：`gate ∈ R^{T×E}` |
| 专家输入 | 整块 1710 维（或逐格投影后的整块） | 单 token `h_t ∈ R^D`（D=tokDim，默认 64） |
| 专家是 | 整块向量的 `MlpExpert` / 整段序列的 `SeqTransformerExpert` | **token 内的 FFN**（`D→dff→D`，dff=3D） |
| 路由统计 | 一张局面级的专家直方图 | 每格 × 每专家的使用图（可以看“哪种格子走哪个专家”） |
| 适合学什么 | 局面阶段/风格的粗分工 | **局部模式**：某类格子（边兵/中卒/将帅附近/过河兵）的变换 |

**动机（可证伪的假设）**：现有 `SparseMoE` 的门控只看整块向量，学到的分工是
“局面级”的；而棋盘上的**局部结构**（兵过河、九宫、车路）在不同格子上是同一种模式。
token 级路由可以让**同一类格子共享专家**，同时不把“整块局面”压成一次分类。
反过来说，它的风险也在这里：**每个 token 的特征维度低（D=64）、单 token 的样本虽然多
但信息少**，路由可能学成“按位置/按子力值”的捷径，或者干脆塌成少数专家。

> ⚠ 这不是“把现有 `SparseMoE` 换一个输入”就能完成的：现有 `SparseMoE` 的契约是
> **单样本向量进出、门控一次**；token 级 MoE 需要在 **T×D 的矩阵**上逐 token 路由、
> 并且把 FFN 写进 `SeqTransformerExpert` 的 block 里（见 §4）。

---

## 2. 结构（每个 block）

```
h1_t = LN1(x_t)                       (逐 token)
q,k,v = 投影(h1_t);  attn_t = 按行 softmax 的注意力;  m_t = Wo(attn_t)
x1_t = x_t + m_t
h2_t = LN2(x1_t)
       ┌──────────── token 级 MoE FFN ────────────┐
       │  g_t = softmax(Wg·h2_t + bg)  (E 维)      │
       │  S_t = top-k(g_t)                       │
       │  y_t = Σ_{i∈S_t} g_{t,i} · E_i(h2_t)    │
       │  F_t = dropout(y_t)                     │
       └──────────────────────────────────────────┘
x'_t = x1_t + F_t                     (残差)
```

- `D = tokDim`（默认 64）；`dff = 3·D`（与现有共享 FFN 同一口径）；`T = SeqLen = 90`。
- `E_i` 的形态：**token 内 FFN**，`W1_i ∈ R^{dff×D}`、`b1_i ∈ R^{dff}`、
  `W2_i ∈ R^{D×dff}`、`b2_i ∈ R^{D}`，激活 GELU（与既有 FFN 相同）。
- **LN / 残差 / dropout / 位置编码全部不动**：MoE 只替换 `ffnUp+ffnDown` 这一段；
  这样“换 FFN”是唯一的变量（与 `chinesechess/docs/seq_transformer_design.md` 的 D6 同一做法）。
- **k=1 优先**：先实现 top-1（与现有 `SeqExperts` 的 E=4/top-1 对齐），它让
  **每 block 算力 ≈ 原共享 FFN**、参数 ×E —— 这是“容量不按算力付费”的最小实验。
  k=2 作为后续（算力 ×2 的 FFN）。

### 2.1 路由输入：token 隐表示 + 可选“少量全局摘要”

默认：**只用该 token 的 `h2_t`**（标准 Transformer MoE 的做法：在 FFN 前的
LN 输出上路由）。可选（默认关）：给门控加一个**小的全局摘要**：

```
s = tanh(Wp · mean_{t} h2_t + bp)          (dim_sum ≤ 16)
logits_t = Wg·h2_t + Ws·s + bg             (E 维)
```

- `Wp`（dim_sum×D）、`Ws`（E×dim_sum）合计几百个参数；
- 它让“同一 token 特征在不同局面阶段”能以全局摘要区分（例如“兵是否已过河”
  在残差流里未必线性可分）；
- ⚠ 需要**明确写成可关的开关**（默认关）——它会让“token 级路由”多一个变量；
  与 `chinesechess/docs/seqmlp_agent_2026_10.md` 的摘要适配层同一条纪律。
- 实现上摘要一旦是 `h2` 的函数，它的梯度要回传到每个 token（`mean` 的均匀分摊），
  反向多一条路径（见 §3.2）。

---

## 3. 数学与反向

### 3.1 前向（逐 token 独立）

对 token `t`（省略下标 `t`）：

```
g = softmax(z),  z = Wg·h + bg + (Ws·s)           (E)
S = top-k(g)                                      (k 个下标；k=1 时就是 argmax)
y = Σ_{i∈S} g_i · E_i(h)
F = dropout(y)
x' = x1 + F
```

- **top-k 的选择用 `g_i + bias_i`**（loss-free 均衡，见 §3.3），**输出加权用 `g_i`**
  ——与 `SparseMoE` 完全同一口径（偏置不进输出）。
- 专家输出只算被选中的 k 个；未选中的不计算、不写缓存。

### 3.2 反向（每个 token；按专家分组累加）

设 `dF`（dropout 后的上游梯度，或 dropout 反向后）为 `dY`：

```
1) 门控对输出权重的梯度（只对 i∈S）：
   ∂L/∂g_i = dY · E_i(h)                (标量)
   （非选中项 = 0）

2) softmax 雅可比：
   dlogits = g ⊙ (dG − Σ_j dG_j g_j)     （按 logistic 门控时是 dlogits_i = dG_i g_i(1−g_i)）

3) 专家参数梯度（按专家 i 汇总其被选中的 token 集 T_i）：
   dW1_i += Σ_{t∈T_i} g_{t,i} · (dY_t ⊙ act′(pre1_t)) ⊗ h_tᵀ
   dW2_i += Σ_{t∈T_i} g_{t,i} · dY_t ⊗ fh_tᵀ
   （bias 同理；GELU 的 act′ 用 `pre1` 重算，不能拿 `fh` 当导数 —— 与
     `chinesechess/docs/seq_transformer_design.md` D8 的教训同源）

4) 对输入的梯度（两条路）：
   dH_t = Σ_{i∈S_t} g_{t,i} · W1_iᵀ·(dY_t ⊙ act′(pre1_t))      （专家路）
        + Wgᵀ·dlogits_t                                          （门控路）
        + (可选) Wsᵀ·dlogits_t 的全局摘要分摊（每个 token 加 1/T）

5) 若开了全局摘要：ds = Σ_t Wsᵀ·dlogits_t；d(mean h2) = ds；
   再把它加到每个 token 的 dH 上（系数 1/T）。
```

- **实现关键**：`top-k` 之后的 token 会**按专家分组**（`T_i` 是 token 下标集合），
  前向/反向都按“组”做批量 GEMM，而不是对每个 token 逐个跑 `Layer` 对象
  （逐 token 复用 `Layer` 会让反向重跑前向、把 token 级 MoE 的算力吃掉 ——
  见现有 `SeqTransformerExpert` 的 D8 与 P7/P8/P9 的账）。
- **e/o 清零**：与 2026-10 修过的那条一样，tokenMoE 的反向结束要把自己的缓存清零；
  否则会被下一层的 `kikj` 累加到旧梯度上（`chinesechess/docs/seqmlp_agent_2026_10.md` §3 第 6 条）。
- **不可并发**：同一个实例的缓存是成员，与现有约定一致（不能同一实例并发前向）。

### 3.3 负载均衡（缺了它，路由几轮内就会塌）

两条都要，且互相独立：

1. **辅助损失（批次级，可选系数 `tokenMoeAuxCoef`）**：
   `L_aux = coef · E · Σ_i f_i · P_i`，其中 `f_i` = 本批 token 中专家 i 的份额，
   `P_i` = 本批门控概率均值（与 `SparseMoE::addAuxGradient` 同一公式，只是把
   “样本”换成“token”）。梯度只进 `Wg/bg`。
2. **无辅助损失偏置（Loss-Free Balancing，推荐默认开）**：
   `bias_i += rate · sign(mean_load − load_i)`，**只进 top-k 的选择比较**，不产生梯度。
   这正是 `chinesechess/docs/moe_gate_experiment_2026_10.md` 里对“辅助损失拉不平”的修法；
   token 级路由的批统计量是 `T × batch`，比 per-board 多 90 倍，偏置回路会更灵敏。

> 统计口径：按**批边界**计（PPO 的 `finalizeMoeBatch()` 同一个位置）。
> BC 路径也必须接（历史上 BC 期间漏接 MoE 均衡回路是记过账的）。

---

## 4. 实现落点（不写新骨干，默认关闭）

### 4.1 类与文件

新增头文件 **`src/rl/token_moe.hpp`**（只放 token MoE，不复制 seq 的注意力）：

```
template<int E, int K>            // E/K 是编译期；D、dff 是运行时
class TokenMoEFFN {
    int D, dff, T;                // T = SeqLen（只用于形状校验）
    bool withGrad;
    // 参数 (Tensor):
    Tensor Wg (E, D), bg (E);
    std::vector<Tensor> W1, b1, W2, b2;   // 每个专家 dff×D / dff / D×dff / D
    // 可选全局摘要: Tensor Wp (S, D), bp (S), Ws (E, S)
    // 梯度/优化器状态: gWg/gbg/… + v/m (与 iFcLayer 同一套)
    // 缓存: h2 (T×D), fh (T×dff), y (T×D), gate (T×E), sel (T×K), 分组下标
    // 统计: usage (E), bias (E), batchUsage (E), probe (MoERouteProbe)
    void forward(const std::vector<float>& h2, std::vector<float>& F, bool inference);
    void backward(const std::vector<float>& h2, const std::vector<float>& dF,
                  std::vector<float>& dH2);
    // 与仓库其它层同一套:
    void SGD/RMSProp/Adam/clamp(...); double gradNorm2(); void scaleGrad(float);
    void write(std::ostream&) / read(std::istream&);
    void copyTo(TokenMoEFFN*) / softUpdateTo(TokenMoEFFN*, float);
    long long paramCount() const; void scaleInit();
    void resetBatchStats(); void addAuxGradient(float); void finalizeBatch();
    void usageSnapshot(std::vector<long long>&) const;
};
```

- 模板参数只放 `E/K`（与 `SparseMoE` 同理：`topK` 必须是编译期才能“稀疏”）。
- **不**新写一个 `iLayer`：token MoE 不是“整块向量进出的层”，它的输入是 block 内的
  `T×D` 矩阵；把它做成公开头文件里的辅助类，由 `SeqTransformerExpert` 持有。

### 4.2 在 `SeqTransformerExpert` 里怎么接（**默认关闭**）

现有类里每个 block 有 `ffnUp`/`ffnDown`。加一个 opt-in 成员（不改默认行为）：

```
// seq_transformer.hpp
std::vector<std::unique_ptr<TokenMoEFFN<...>>> moeFFN;  // 空 = 关闭
bool enableTokenMoE(...);   // 构造后、载入权重之前调用一次；写自描述标记
```

- forward 的 block 里：
  `if (moeFFN[b]) { moeFFN[b]->forward(c.h2, c.f, inference); }`
  `else { fcFwd(ffnUp[b], ...); fcFwd(ffnDown[b], ...); }`
- backward 的 FFN 支路同理（`moeFFN[b]->backward(c.h2, dF, dH2)`），之后照旧接
  `ln2.backward(...)`；
- **默认路径（flag 关）一个字节都不变**：这是最强的回归断言（现有 `test_transformer`
  89 条必须原样通过）。
- 权重：每个 block 依次写 `#TOKMOE:E:D:dff:K[:sumDim]` 标记 + `Wg,bg` + 每专家
  `W1,b1,W2,b2`；读侧对不上标记/参数量**响亮失败**（与 `POS2D` 标记同一纪律）。
  `Net::load` 的标记白名单（`codec::isMetaMarkerLine`）要加这一条。
- `paramCount()`/`paramBreakdown()`（把 token MoE 计入 FFN 列）/`copyTo`/`softUpdateTo`/
  `gradNorm2`/`scaleGrad`/三个优化器/`clamp` 都要把 `moeFFN` 算进去。
- `withGrad=false`：不分配 g/v/m（与现有层一致）；worker 只做搜索。

### 4.3 训练侧的接线

- **PPO**：在 `iLayer` 上新增三条默认空操作的虚函数（与 `setPosModeByKey` 同一手法）：

  ```
  virtual void tokenMoeFinalizeBatch() {}
  virtual void tokenMoeAddAuxGradient(float) {}
  virtual void tokenMoeUsage(std::vector<long long>&) const {}
  ```

  `SeqTransformerExpert` 覆写成“遍历 blocks 转发”；`PPO::finalizeMoeBatch()` /
  `resetMoeBatchStats()` 里已经遍历层的地方顺带调用（默认空 ⇒ 其它骨干逐位不变）。
  另加 `PPO::tokenMoeAuxCoef`（默认 0 = 只走 loss-free 偏置；>0 才注入辅助梯度）。
- **BC**：`finalizeMoeBatch()` 已在批边界调用（2026-10 修过），token 路径跟着走。
- **门控结构**：先只做“线性门控 + softmax + top-1”；MLP 门控/logistic 作为后续旋钮
  （与 `chinesechess/docs/moe_gate_experiment_2026_10.md` 的结论：MLP 门控买到纯度但更不均衡）。

---

## 5. 计算与参数账（D=64, dff=192, T=90, 2 blocks）

| 项 | 共享 FFN（现状） | token MoE top-1 | token MoE top-2 |
|---|---:|---:|---:|
| 每 block 每 token FFN MAC | 2·64·192 = 24,576 | 24,576（选 1 个） | 49,152 |
| 每 block 总 FFN MAC | 2,211,840 | 2,211,840（**持平**）+ 门控 90·E·64 | 4,423,680（2×） |
| 每专家参数 | — | 2·64·192 + 64 + 192 = **24,832** | 同左 |
| 每 block 参数 | 24,832 | E·24,832 + (E·64 + E)（E=4 ≈ **99.8k**） | E=8 ≈ **199.7k** |
| 2 blocks 参数增量 | — | **+~150k（约 seq 专家 91.7k 的 1.6×）** | **+~350k（约 3.8×）** |
| 门控参数量 | — | E·D + E（E=4：260） | E=8：520 |
| 缓存（每 block） | fh T×dff + f T×D | 另加 gate T×E + 选中下标；≈几十 KB | 同左 |
| 路由次数/局面 | 1 | **90** | 90 |

- **k=1 是“容量 ×E、算力不变”的最小实验**：参数量 +~1.6×，前向 MAC 基本不变；
  如果连它都不赚，k=2 只会再多付 2× FFN 的算力。
- **不要做“稠密全算再加权”**：那会变成 E× 的 FFN 算力（与旧 `moe.hpp` 同一个坑）。
- **按专家分组做批量 GEMM**：`T=90` 很小，逐 token 调 `Layer` 会让反向重跑前向；
  按组（`T_i` 个 token）一次算完是这层能不能用的前提（`chinesechess/docs/seq_transformer_design.md`
  §9.2 的教训：逐 token 壳的搬运成本远大于 GEMM 本身）。

---

## 6. 验证清单（实现后必须这些全绿）

1. **默认关闭逐位不变**：`test_transformer` 89 条、`test_ppo_backbone`、`test_seqmlp`
   全部原样通过（flag 关时与改动前字节/数值一致）。
2. **解析梯度 == 中心差分**：`Wg/bg`、每个专家的 `W1/b1/W2/b2`、输入梯度 `dH`
   （含门控路 + 专家路；k=1 时查两组 token：选中了专家 0 的与选中专家 1 的）。
3. **top-k 不变量**：
   - 未选中专家的权重扰动**不改变**输出（逐位）；
   - 被选中专家的 `g` 为 0（极端）时输出退化为 0；
   - 路由选择用 `g + bias`、输出加权用 `g`（改 bias 改变选择但不改变同一 `g` 下的输出）。
4. **置换等变**：`usePos=false` 时，对 token 置换后输出按同一置换变化、`usage` 计数跟着变
   （正/负对照都要有；现有 `[2a]/[2c]` 的做法）。
5. **dropout**：`maskF` 只作用在 MoE 输出上（残差那条不动）；冻住 mask 后用 FD 查
   “反向用的是同一张 mask”。
6. **权重往返**：`write→read` 逐位相同；标记行被 `Net::load` 的白名单放行；
   “token MoE 权重 → 普通 seq 网”**响亮拒绝**（参数量/marker 双重守卫）。
7. **批次统计/偏置**：`resetBatchStats` → 若干次前向 → `addAuxGradient` / `finalizeBatch`
   的顺序与 `SparseMoE` 一致；同一批跑两遍 `finalize` 不重复计账；`bias` 只进选择比较。
8. **withGrad=false**：只前向不反向；无梯度缓冲分配。
9. **合成路由任务**（受控）：例如“按格子的某个局部特征分成 2 类”的玩具任务，验证
   E=2/top-1 能把两类分别路由到两个专家（否则“token 级 MoE 能学分工”这条假设不成立）。
10. **路由健康读数**：每专家 token 份额、MaxVio、有效专家数；在一个真实局面分布上
    检查是否塌成 1 个专家（用 `bench_gate_moe` 的同类指标，只是样本换成 token）。

---

## 7. A/B 方案（先 BC 保真度，再棋力）

**单变量**：同一 `SeqTransformerExpert`、同一 2d 位置编码、同一 seed / 数据 / 评估协议；
只差“FFN 是共享的，还是 token MoE”。

| 臂 | 配置 | 目的 |
|---|---|---|
| A | 共享 FFN（现状） | 基线 |
| B | token MoE 只在**最后一个 block**，E=4 top-1 | 最小改动 / 最小算力增量 |
| C | token MoE **两个 block**，E=4 top-1 | 看“多一层路由”是否叠加 |
| D | 两个 block，E=8 top-2 | 容量/算力都加的一档（对照） |

```bat
:: BC（同 teacher / 数据 / seed；2000 与 6000 两档）
train_bc --agent=ppo-seqmoe --positions=2000 --depth=4 --soft=1 --soft-depths=4 ^
         --epochs=8 --batch=64 --lr=0.002 --seed=20240901 --holdout=5 --pos=2d ^
         --save=weights/seqmoe_bc
:: 对局（100 局 / 50 配对开局，等 64 模拟；以及 20 局等 800 模拟）
bench_agent_arena --mode=match --a=ppo --b=mcts --backbone-ppo-a=seq-moe --pos-ppo-a=2d ^
                  --load-a=weights/seqmoe_bc --games=100 --sims=64 --plies=120 ^
                  --opening=8 --paired-openings --seed-mcts-rng --seed=20240901
```

**先写下的预测（先写再测）**：
- BC 保真度：B/C 与 A **同档**（±0.05 nats）；token 级路由在 64 维局部特征上不一定能
  比共享 FFN 更快拟合 teacher；
- 棋力：**大概率分不出**（E=1 vs E=4 的 per-board 消融在等算力下没有收益；token 级
  只是把“样本数”从局面级换成 token 级，**不是**免费容量）；
- 唯一可能为正的方向：路由真的学到“按格子类型分工”（用 §6.10 的份额/纯度读数证明），
  且 A 的共享 FFN 在这类局部模式上欠拟合（BC 差距先体现）。
- 若 B/C 在 BC 上不差、且路由健康，才值得上 k=2 与“全局摘要门控”。

**成本**：B（last block，E=4）前向 ≈ A（+门控），参数 +~50k（K=1 专家约 25k + gate）；
C 参数 +~100k；D 前向 +~46%（FFN 占 seq 前向 45.8%，top-2 让 FFN 翻倍）、参数 +~200k。
**等墙钟比较**：B 与 A 的每模拟代价同量级，C/D 要按实测 ms/模拟 换算模拟数再比。

---

## 8. 被否决的备选（以及为什么）

| 备选 | 为什么不做（本设计选它之外） |
|---|---|
| **把 `SparseMoE` 直接接进 seq 的 `T×D`** | `SparseMoE` 的契约是单样本向量进出、门控一次；要改契约会影响所有骨干/权重格式。token 级 MoE 是 block 内的 FFN，单独一个辅助类更干净 |
| **在注意力上做 MoE（per-head / per-token）** | 注意力已经在 token 间混合；“把 FFN 换成 MoE”是标准且最便宜的切法；注意力 MoE 的收益没有本仓库的任何读数支持 |
| **逐 token 建 `Layer` 对象再调 `forward`** | 反向要重跑前向（D8 的代价），T=90 时搬运成本会吃掉收益；按专家分组批量 GEMM 是唯一可行路径 |
| **稠密 token MoE（E 个全算再加权）** | 算力 ×E，和“稀疏”二字背道而驰（旧 `moe.hpp` 踩过的坑） |
| **路由用整块局面向量（per-board gate）+ token 专家** | 那就是换了个执行方式的 per-board MoE；token 级路由的重点就是“每格各自决定”，否则不如现有 `SparseMoE` |
| **全局摘要默认进 router** | 上一轮已经评估：per-board 的摘要对线性门控是重参数化、对 MLP 门控是冗余；token 级下摘要可能有边际价值，但必须**默认关**、单独 A/B（与 `chinesechess/docs/seqmlp_agent_2026_10.md` 的摘要层同一纪律） |
| **不接辅助损失/偏置** | 路由会在几轮内塌到少数专家（`chinesechess/docs/moe_gate_experiment_2026_10.md` 的教训）；token 级批统计更多，但没有均衡机制一样会偏 |

---

## 9. 风险与诚实边界

1. **这不是“免费容量”**：k=1 时算力持平、参数 ×E；本仓库已有的 **E=1 vs E=4（等算力）**
   消融在 XOR 任务上 4 专家反而更差约 30%，真实棋局路由也偏（MaxVio 2.48）。token 级
   只是换了“样本单位”，**没有证据**表明它会更划算 —— 本文给的是**可证伪的设计**，
   不是“更强”的承诺。
2. **路由噪音**：90 个 token 的 top-1 决策会随局面轻微变化；没有位置先验/全局摘要时，
   同一类格子可能在不同局面走不同专家。需要 §6.10 的份额/纯度读数来判“是真分工还是噪声”。
3. **训练节拍**：本仓库一轮 40~120 局、每局一次批学习；token 级 MoE 的辅助损失/偏置
   也在批边界更新，节拍与 per-board MoE 相同 —— 如果 per-board 都“拉不平”，token 级
   只会更难调（批统计量更大、但每 token 特征更弱）。
4. **CPU 成本**：按专家分组的批量 GEMM 是前提；如果实现成逐 token 循环，前向会慢一个量级
   （seq 文档 §9.2 的实测：逐 token 壳占 forward 的 ~25%，反向更贵）。
5. **权重/结构指纹**：token MoE 会改变每个 block 的参数量与写序；必须新 marker + 新权重
   前缀/后缀，旧 seq 权重**不能**静默载入（marker/paramCount 双重守卫）。
6. **与现有 per-board MoE / 摘要适配层的关系**：三者是**三个独立变量**（FFN 内路由、
   整块路由、整块摘要）。**一次只上一个**；如果将来组合，先各自单独 A/B 过。

---

## 10. 结论（设计层面）

- **设计是清楚的**：token 级 MoE = 把 block 的共享 FFN 换成“每 token top-k 的小 FFN”，
  路由输入是 token 隐表示（可选加全局摘要），输出经 dropout 与残差；k=1 让算力与现状
  持平、参数 ×E；按专家分组做批量 GEMM；均衡用 aux + loss-free 偏置；默认关闭、新 marker、
  新权重。
- **它值得做的前提是**：你要回答“按格子的局部模式分工会不会比共享 FFN 更好”这个假设。
  在本仓库当前的数据量与评测口径下，**预期是中性到略差**（参考 E=1/E=4 消融与
  per-board 路由的偏斜读数）；先做 last-block/E=4/top-1 的 BC 与 100 局 arena，
  用 §6.10 的路由纯度/份额读数判断“有没有学到分工”，再决定是否扩到两个 block / k=2 /
  全局摘要门控。
- **不建议**把它和“seq 提特征 + 整块 MoE”一起上：那会把“FFN 内路由、整块路由、摘要”
  三个变量混在一轮里，读数无法归因。

---

## 11. 实现状态（2026-10，已落地）

本节是**实现之后**补写的（设计与实现的差异都以这里为准）。落点与 §4 一一对应：

| 设计条目 | 实际落点 |
| --- | --- |
| 运行时 E/K（而非模板参数） | `rl/token_moe.hpp` 的 `TokenMoEFFN`：`E/K/D/dff/T` 全是成员。理由见该文件头：本类不依赖专家类型，稀疏性只取决于“只算 top-k”，运行时 E/K 免去为每种组合实例化模板（那会把所有既有实例化点都改一遍） |
| 只在 `SeqTransformerExpert` 里 opt-in | `enableTokenMoE(E, K, lastBlockOnly)`；`moeFFN` 为按 block 的 `unique_ptr` 数组，**空 = 关闭** ⇒ 默认路径的参数量/权重/数值逐位不变 |
| FFN 分支 | `forward`：`moeFFN[b] ? moe->forward(h2, f) : (ffnUp, ffnDown)`；`backward`：MoE 路径把 `dF` 写进 `dH2` 缓冲再喂 `ln2.backward`（dropout 的 `maskF` 先乘进 `dF`，**不能**就地改 `dCUR`——那条路同时承载残差梯度） |
| 参数量/读写/优化器 | `paramCount`/`paramBreakdown`/`coeTo`/`softUpdateTo`/`SGD|RMSProp|Adam`/`clamp`/`gradNorm2`/`scaleGrad`/`write|read` 全部按 block 分支：MoE 层走 `TokenMoEFFN` 的同名方法，否则走共享 FFN |
| marker 与权重守卫 | 写权重时每个 MoE 层先写一行 `#TOKMOE:<E>:<K>:<D>:<dff>:<mask>`（`mask` = 哪些 block 有 MoE）。读侧先比对 E/K/D/dff/mask，不符就 `cerr` 拒绝并返回（网保持原样）。`rl/tensor_codec.hpp::isMetaMarkerLine` 增加**前缀 + 负载字符集**白名单（只允许数字与冒号），这样截断/乱码行仍会被 `Net::load` 的预校验挡下 |
| 批边界 | `PPO::resetMoeBatchStats()` / `PPO::finalizeMoeBatch()` 里各加一趟 `tokenMoeLayers(net)`（**无条件**执行，与棋盘级 MoE 的 `moeAuxCoef` 是两套独立开关）；`TokenMoEFFN::finalizeBatch()` = 偏置回路 → （可选）辅助梯度 → 复位统计 |
| 均衡 | loss-free 偏置默认开（`biasRate=0.01`，只进 top-k 的比较项、不进反向）；辅助损失默认关，`--token-aux` 打开。辅助损失对 logits 的梯度**零和**（softmax 性质），测试里断言了这一点 |
| 尺度 | 默认 **E=4 / K=1 / 只换最后一层 block**：算力 ≈ 共享 FFN，参数 ×4（最后一层）。每 token 路由 90 次/局面/帧 |
| 骨干与界面 | `Backbone::SeqTokenMoe`（短名 `tok-moe`）；界面 agent `AGENT_PPOMCTS_TOKMOE`（下拉框“PPO+MCTS (seq+token级MoE)”）；权重 `weights/ppomcts_tokmoe_agent.dat_actor/_critic`；临时前缀 `weights/_temp_train_ppomcts_tokmoe` |
| 工具 | `train_bc --agent=ppo-tokmoe`（`--token-e/--token-k/--token-blocks=last|all/--token-aux`）；`train_ppo --backbone=tok-moe`（同名旋钮）；`bench_agent_arena --backbone-ppo-a/-b=tok-moe`（每侧独立 `--token-e/-k/-blocks-ppo-a|b`） |
| 测试 | `test_token_moe`（独立 ctest 目标，98 项检查）：top-k 不变量 / 全参数中心差分 / 均衡两条路 / `withGrad=false` / 往返与三种结构错配拒绝 / PPO 骨干级路由执行与梯度可达 / **[9] 批量 GEMM == axpy**（前向 6e-8、反向 5e-8 + GEMM 路径上重做中心差分）/ **[10] 路由诊断读数** |

**实现期发现的三个坑**（都写进了代码注释，避免后人再踩）：

1. `std::vector<std::unique_ptr<T>>::assign(n, nullptr)` **编译不过**（unique_ptr 不可拷贝）——
   必须 `clear()` + `resize(n)`。
2. dropout 的反向若就地在 `dCUR` 上乘 `maskF`，会同时缩放**残差恒等**那条路的梯度
   （FFN 与残差共用 `dCUR` 这块缓冲）；正确做法是先把 `dF = dCUR ⊙ maskF` 算进临时缓冲。
3. `#TOKMOE:` 标记必须加进 `isMetaMarkerLine` 白名单，否则**权重存得下去、载不回来**
   （`Net::load` 的预校验要求每一行都能解码成张量）—— 而且这条缺陷在专家级
   `write/read` 的测试里是**看不见**的, 只有走 `Net` 级往返才会暴露，所以 `test_token_moe`
   的 [7] 必须用 `PPO::save/load` 而不是只测专家。

**仍未做（诚实边界）**：棋力只测了 20 局（47.5%，Wilson [27.9, 68.0] ⇒ inconclusive）；
[2026-10 第五轮] 路由诊断已补上"专家 × 格子"热图与路由纯度（见 §11.3 与
`chinesechess/docs/token_moe_agent_2026_10.md` §6.3），但**还没有**"专家 × 平面"那一版 —— 理由：token 是
"一个格子"（19 个平面在 embedding 里已经被混在一起），所以平面那根轴在 hidden 空间里不存在；
能问的只有"格子 → 专家"。

### 11.1 实现与设计的一处**实质差异**：分组做了，GEMM 后来补上了（内核改了三轮）

§4.1 写的是"按专家分组做批量 GEMM（不逐 token 调 `Layer`）"。三轮的落点：

1. **按专家分组**：`buildOrder()` 把 (token, 槽位) 按专家分桶；前向/反向以专家为外层、
   它的 token 为内层；内层 `double → float`；去掉逐调用的临时分配。收益 ~11%。
2. **axpy 形式 + 转置权重缓存**：原来的 `pre[j] = Σ_d W1[j][d]·h[d]` 是**归约**，
   编译器向量化很保守；把 `W1ᵀ` 按 (d-major, j 连续) 缓存后写成
   `for d { xv = h[d]; for j { pre[j] += xv*W1T[d*dff+j]; } }` 就能吃满 SIMD。
   每网络前向的增量 **+1.61 → +0.97 ms**（−40%），`test_token_moe --bench` 可复现。
   反向的 `dH/dW1/dW2/dact` 在原生布局下本来就是 axpy，不需要转置。
   ⚠ 缓存置脏是一处**真实的设计脆弱点**：优化器 / `copyTo` / `read` / `clamp` /
   `softUpdateTo` 都置脏，但**外部直接写张量必须自己调 `invalidateCaches()`**；漏掉的
   后果是"FD 数值梯度整片为 0"（本轮 FD 测试当场抓到，已写进注释与测试）。
3. **[2026-10 第五轮 · 性能之三] 按专家 gather + 批量 GEMM**（才真正实现 §4.1 那句话）：
   每个专家把它的 m 个 token gather 成连续 (m×D)，前向的 `pre`/`out` 与反向的
   `dW2/dact/dW1/dH` 全部交给 `simdops::mm_*`（AVX2）。m < 向量宽时逐 token 退回 axpy 兜底
   （兜底算术与第 2 轮逐位相同）。实测每前向 **1.50× → 0.95×**、每模拟 **1.9× → 1.15×**
   （`PPO_TOKMOE_SIMS` 随之 800 → 1400）。等价性由 `test_token_moe` [9] 钉住
   （同权重两套内核：前向 6e-8、反向 5e-8、GEMM 路径上的中心差分 2e-6）。

   **这条的教训值得单独记**：第 1、2 轮之后看上去"内核已经优化过了"（axpy + 转置缓存，
   −40%），但真正的瓶颈是**权重被逐 token 重复读**——只要还以 token 为内层，权重流量就是
   m 倍。换内核时必须同时问"每个字节被读了几遍"，而不只是"内层是不是连续的"。

### 11.2 已测读数（2026-10；[2026-10 第五轮] 已按新内核回填）

| 读数 | tok-moe | 对照（`seq` 骨干，同 teacher/数据/seed/轮数） |
| --- | --- | --- |
| 留出 CE（2d，批量 GEMM 内核） | 2.6512 | **2.4686** |
| 留出 CE（2d，axpy 内核） | 2.7005 | 同左 |
| 留出 top-1（2d） | 34.56% / 34.39%（新/旧内核） | **34.89%** |
| 20 局配对 arena（对 MCTS-800，A 侧 200 模拟/步） | 62.5%，[40.9, 80.0]（inconclusive） | — |
| 每网络前向 | **0.95×**（批量 GEMM；axpy 时 1.48×） | 1.00× |
| 每模拟代价 | **2.39 ms（1.15×）**（axpy 时 3.85 ms = 1.9×） | 2.07 ms |
| 200 局配对：BC12k vs BC6k | 50.5%（32-30-138，[43.6, 57.4]，inconclusive） | — |
| 200 局配对：rl5 vs BC6k（不冻结） | 50.5%（27-25-148，[43.6, 57.4]，inconclusive） | — |
| 200 局配对：rl5+冻结critic vs BC6k | 48.8%（21-26-153，[41.9, 55.6]，inconclusive） | — |
| 路由纯度（BC6k / BC12k，随机基线 0.25） | 0.452 / 0.390（actor 生命周期累计） | — |
| 蒸馏 MCTS-800 根访问分布（600 局面） | 留出 CE 3.6555 / top-1 **5.00%** / H(t)=3.6252 ⇒ **目标近乎均匀** | AB-600 对照 CE 3.0588 / top-1 30.83% |
| **[下一步实验] 同 FLOPs 无路由对照 `seq-plain`** | tok-moe **2.6512** vs seq-plain **2.6826**（只差 **0.031 nats**，而 FFN 参数 ×4） | `seq` 2.4686（整网 ×4） |
| **[下一步实验] 加路由容量** | E8/K2 = 2.7092（比默认**差** 0.058）；all-blocks = 2.7204（**差** 0.069） | — |
| **[下一步实验] 200 局头对头：seq-plain vs tok-moe** | **52.8%**（26-15-159，[45.8, 59.6]）+ 材料差 CI **[−0.14, +0.08]** | 材料上分不出差别 |
| **[下一步实验] 200 局头对头：BC12k vs BC6k（材料差口径）** | 50.5%（32-30-138）+ 材料差 CI **[−0.15, +0.04]** | 同上 |

**结论**：token 级路由在本任务上没有带来收益（BC 略差、棋力 inconclusive），与 §9 的
预期一致 —— 但 **2026-10 第五轮之后它不再为结构付出代价**（1.15×，同墙钟能搜的模拟数
只少 15%），所以"哪个骨干更强"现在可以在接近同预算下重新比较；路由诊断（§11.3）
显示的是**位置分工**（纯度 0.45 vs 随机 0.25），不是棋理分工。

**"怎么让它更强"这一轮得到的四条读数**（细节见 `chinesechess/docs/token_moe_agent_2026_10.md` §6.3/§6.4）：
1. **加数据最稳**：6000 → 12000 局面把留出 CE 从 2.65 压到 **2.48**、过拟合差从 0.54 降到
   0.28；但 100 局头对头只有 47.5%（inconclusive）⇒ **CE 的改善没有变成胜率**。
2. **冻结 critic 把"崩"变成"打平"**：rl5 的 25.0%（对 MCTS，20 局）不再是这一档的结局 ——
   **200 局头对头**下冻结档 **48.8%**、不冻结的 rl5 **50.5%**、BC12k **50.5%**，三者与 BC6k
   全部无法分辨（Wilson 半宽 ~7 点，且 69~77% 的局是和棋）。⇒ "崩盘"这个读法本身来自
   20 局的噪声；冻结 critic 的价值是**能力**（只训 actor）+ 单元测试，不是已证实的棋力。
3. **teacher 换成 MCTS-800 的访问分布不可行**：那个分布本身近乎均匀（top-1 5.00%），
   等于在教均匀分布 —— 要它有用得把搜索预算提到几千。
4. **不要在 CE 上继续内卷**：留出 CE 2.48 的模型与 2.65 的模型在 100 局里分不出来；下一步
   该换评估协议（更多局 / 更能分胜负的开局），而不是继续压 CE。
5. **[下一步实验] 对照臂 `SeqPlain` 给出了"路由买到什么"的直接答案**：默认形态只比"单 trunk +
   共享 FFN"好 **0.031 nats**，却为那一层 FFN 付 **4 倍参数**；把路由做大（E8/K2 = 2.7092）
   或铺到两层（2.7204）都**更差**。⇒ token 级路由在这条线上不是能力来源，只是"等价于不路由
   但更贵的一个旋钮"。棋盘级路由（`seq`，2.4686）仍是最好的 CE，代价是整网 ×4。

### 11.3 路由诊断的落点（[2026-10 第五轮]）

| 读数 | 落点 | 守卫 |
| --- | --- | --- |
| `cellUsage`（T×E 每格每专家计数） | `TokenMoEFFN::cellUsage`，在 forward 的 scatter 处 +1 | `test_token_moe` [10]：长度/合计/复位/钉死路由纯度 |
| 路由纯度（每格主导份额均值） | `TokenMoEFFN::routePurity()`（随机基线 1/E） | 同上 |
| 每格主导专家 | `TokenMoEFFN::dominantExpertAt(t, share)` | 越界返回 -1（[10] 断言） |
| 10×9 热图 + 判读 | `PPOMCTSAgent::cellHeatmapReport()`：自检面板 + `train_bc` 报告末尾 | 口径写进输出本身（actor-only / 生命周期 / 多 block 相加） |
| 转发链 | `iLayer::tokenMoeCellUsage` → `SeqTransformerExpert` → `PPO::tokenMoeCellUsage`（**只 actor**）→ `PPOMCTSAgent` | 没有 token MoE 时返回空 ⇒ 面板报"不适用" |
