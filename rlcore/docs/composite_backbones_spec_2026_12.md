# 老棋三个骨干 → `layers/composite` 的移植规格（2026-12）

> 规则 10 的四段：现状测绘 / 落点与契约 / 分阶段验收 / 风险与待决策。
> 本文的用途只有一个：**让另一个工程师不看 `nn/legacy/` 也能把 MLP / Transformer / MoE
> 三个骨干在 `layers/` + `layer_graph` 上重写一遍，并拿旧权重文件做逐位（或文档化容差）对拍。**
>
> 本文**未做构建、未跑任何测试**（任务约束）。所有"读数"分两类，都标注了来源：
> * **[码]** = 直接读代码逐行确认（带 `file:line`）；
> * **[算]** = 用 PowerShell 双精度离线算的（只用来定容差量级，不是二进制读数）。
>
> 阅读顺序建议：先看 §0 的三条结论，再按 §1 → §4 → §5 动手，§2/§3 当字典查，§6 必须通读。

---

## 0. 一句话结论

1. **权重文件是"扁平 float 拼接"，顺序即契约**。三个骨干的参数顺序都写在
   `nn_net.cpp` 的 `appendTo/readFrom` 链条里（`nn_net.cpp:1102`、`:446`、`:536`、
   `nn_layers.cpp:87`、`:457`、`:557`），**快照里没有任何张量名字**——移植时必须
   逐项复刻这个顺序，否则旧 checkpoint 一字节也对不上（§3、§4.3）。
2. **真正的语义鸿沟只有三处，其余都是最后几位**：①GELU 的实现口径（legacy 精确 erf，
   `linalg/unary.h:33` 只有 tanh 近似，两者最大差 **4.73e-4 [算]**）；②legacy 的 MoE
   top-k **会重归一化**权重（`nn_net.cpp:133`），框架的 `Moe`（`moe.h:404`）与
   `TokenMoEFFN`（`token_moe.h:240`）**都不归一**；③legacy 的 MoE 辅助损失梯度是
   **逐 token 精确式**（`nn_net.cpp:214`），框架是**批均值平均场近似**（`moe.h:301`）。
   不处理这三条，任何容差都救不回来。
3. **两个"看不见的"生产事实**（移植时最容易顺手"修好"从而破坏兼容）：
   legacy 的 Transformer/MoE 只吃 `feat` 的**前 13 个平面**（`nn_net.cpp:1100` 的
   `kTokFeat = 13`），第 13..19 平面被静默丢弃；而生产路径
   （自对弈 `selfplay.cpp:474`、搜索 `mcts.cpp:88`）**永远传 `aux = nullptr`**，
   于是 CLS token 的输入恒为零向量。

---

## 1. 现状测绘（实测）

### 1.1 文件与规模

| 文件 | 行数 [码] | 内容 |
|---|---|---|
| `rlcore/src/nn/legacy/nn_net.h` | 166 | `INet` / `NetConfig` / `NetOut` / `Backbone` / 掩码工具声明 |
| `rlcore/src/nn/legacy/nn_net.cpp` | 1294 | `MLPNet` / `TransformerNet<kMoE>` / `MoEFFN` / `TransformerBlock` / `MoEBlock` / 存盘 |
| `rlcore/src/nn/legacy/nn_layers.h` | 124 | `Linear` / `LayerNorm` / `MultiHeadAttention` / `FeedForward` 契约 |
| `rlcore/src/nn/legacy/nn_layers.cpp` | 579 | 上述四层的前向 + 手写解析反向 |
| **legacy 合计** | **2163** | |
| `rlcore/src/nn/nn_tensor.{h,cpp}` | 192 + 557 | legacy 专用的 1-D/2-D `Tensor`、`Rng`、`matVec`、`softmax`、`gelu`、初始化 |
| `rlcore/src/nn/nn_simd.{h,cpp}` | 56 + 173 | `dotF`（double 累加）/ `dotFf`（float 累加）/ `axpyF` / `scaleF` |

### 1.2 `NetConfig` —— 哪些旋钮真的在生产里被用到

`NetConfig` 全字段见 `nn_net.h:72-96`。生产侧只有两个构造点，两者**必须逐字段一致**
（权重文件按字段校验，见 §3）：

* 训练 CLI：`intlchess/src/intl_train_main.cpp:44-45`、`:117-131`
* 推理装网：`intlchess/src/intl_player_agents.cpp:217-234`

| 字段 | 生产取值 | 出处 |
|---|---|---|
| `backbone` | `mlp` / `transformer` / `moe` 三选一 | `intl_train_main.cpp:59-64` |
| `actionDim` | **4096**（国际象棋 from-to 双射） | `intl_train_main.cpp:45` |
| `stateDim` / `auxDim` | 默认 **1280 / 4**（未在 CLI 里改） | `nn_net.h:75-76`、`nn_encode.h:44-48` |
| `boardSquares` | 默认 **64**（未在 CLI 里改） | `nn_net.h:78` |
| `hidden`（MLP） | **128** | `intl_train_main.cpp:118` |
| `dim/layers/heads/ffnHidden` | **32 / 2 / 4 / 48** | `intl_train_main.cpp:120-123` |
| `experts/topK`（MoE） | **4 / 2** | `intl_train_main.cpp:129-130` |
| `usePromoHead` | **true**（默认值，无人关闭） | `nn_net.h:95` |

⇒ **生产里 promo 头一直存在**，它也占参数、也写进 checkpoint。移植时去掉 promo 头会让
`paramCount` 从 710021 变成 709505（[算]，见 §1.6），旧权重直接 `load()` 失败。

`INet` 的调用面（生产实测）：

| 调用 | 生产位置 | 备注 |
|---|---|---|
| `forward(feat, aux)` | `selfplay.cpp:474`、`:550`；`mcts.cpp:88`；`nn_encode.cpp:133` | 前三处 **`aux = nullptr`**；只有 `nn_encode.cpp:133`（PurePolicy 模式）传真 aux |
| `backward(dlogits, dValue, nullptr)` | `selfplay.cpp:515`、`:617` | `dpromo` **恒为 nullptr** ⇒ promo 头永不学习（`nn_net.cpp:675-689` 给全零梯度） |
| `moeAuxLoss()` / `backwardMoeAux(w)` | `selfplay.cpp:516-521`、`:618-623` | 仅 `moeAuxWeight > 0` 时用；默认 0（`selfplay.h:69`） |
| `maskedSoftmax` | `mcts.cpp:111`、`selfplay.cpp:487-496`（内联复本） | 先验必须是概率，不能是 logits（`mcts.cpp:90-101` 有血案注释） |
| `maskedArgmax` | `intl_rl_player.cpp:44` | PurePolicy 选点 |
| `save` / `load` | `selfplay.cpp:383` / `intl_train_main.cpp:137`、`intl_rl_player.cpp:102` | |
| `syncLayersFromFlat` | `selfplay.cpp:163`（每次 Adam 步之后） | 见 §6 R11 的静默陷阱 |

### 1.3 MLP 骨干（`MLPNet`，`nn_net.cpp:598-766`）

**层表**（`in = stateDim + auxDim = 1284`）：

| # | 层 | 形状 | 参数张量（登记顺序） | 出处 |
|---|---|---|---|---|
| 1 | `Linear m_l1` | 1284 → hidden | `l1.W (hidden,1284)`、`l1.b (hidden)` | `nn_net.cpp:604`、`:612` |
| 2 | GELU（**精确 erf**） | (hidden,) | — | `nn_net.cpp:637-639` |
| 3 | `Linear m_l2` | hidden → hidden | `l2.W (hidden,hidden)`、`l2.b (hidden)` | `nn_net.cpp:605`、`:613` |
| 4 | GELU | (hidden,) | — | `nn_net.cpp:642-644` |
| 5 | 策略头 `m_policy` | hidden → actionDim | `P.W (4096,hidden)`、`P.b (4096)` | `nn_net.cpp:606`、`:614` |
| 6 | 价值头 `m_value` | hidden → 1 | `V.W (1,hidden)`、`V.b (1)` | `nn_net.cpp:607`、`:615` |
| 7 | 升变头 `m_promo`（可选） | hidden → 4 | `Pr.W (4,hidden)`、`Pr.b (4)` | `nn_net.cpp:608-610`、`:616-618` |

* **最终激活**：策略头输出 **logits（未过 softmax）**（`nn_net.h:64`）；价值头
  `out.value = std::tanh(raw[0])`（`nn_net.cpp:647-648`）→ 值域 (−1,1)；
  promo 头**无激活**（`nn_net.cpp:650`）。
* **输入拼接**：`m_in = [feat[0..1280); aux[0..4)]`，`aux == nullptr` 时后半段保持 0
  （`nn_net.cpp:629-633`）。⇒ `auxDim` 是**结构性**参数（在 `l1.W` 的列数里）。
* **归一化**：**无**。**残差**：**无**。**dropout**：**无**（整个 legacy 没有 dropout，
  见 §1.4 末）。
* **初始化**（`nn_layers.cpp:28-42` + `nn_tensor.cpp:530-545`）：
  * `l1/l2/V`：`initXavier`，`limit = sqrt(6/(fanIn+fanOut))`，`U(−limit, +limit)`；
    bias = 0。
  * **策略头 gain = 0.1**（`nn_net.cpp:606`），走的是这段**怪代码**：
    `nn_layers.cpp:34-40` 先 `initXavier`、**再**在 `gain != 1` 时**重新**填
    `N(0, 0.02)`、再乘 `0.1`。⇒ 策略头权重 = `0.1 · N(0, 0.02)`，
    且**消耗了两倍随机数**（Xavier 的 `count` 个 uniform 白抽了）。
    移植时不要试图复刻这个 RNG 轨迹，**直接按张量拷权重**（§5.1）。
  * `Rng`：splitmix64（`nn_tensor.cpp:446-453`），`uniform01` 取高 24 位
    （`:455-459`），`normal` 是 Box-Muller + 缓存第二个值（`:466-483`）。

### 1.4 Transformer 骨干（`TransformerNet<false>`，`nn_net.cpp:775-1141`）

**输入切分（第一个坑）**：`feat` 按"平面优先"拆成 token，但**只取前 13 个平面**
（`kTokFeat = 13`，`nn_net.cpp:1100`）：

```
tok[cell][p] = feat[p*64 + cell],  cell ∈ [0,64),  p ∈ [0,13)      // nn_net.cpp:822-827
```

而编码器写的是 **20 个平面**（`nn_encode.h:44-48`：0..11 棋子、12 走子方、13/14 易位权、
15 过路兵、16/17 将军、18 半回合钟、19 重复计数）。⇒ **Transformer / MoE 骨干静默丢弃
第 13..19 共 7 个平面（448 个数）**：看不到易位权、过路兵、将军、时钟、重复。
这是一个**必须原样保留**的行为（否则与旧权重、旧训练曲线都不可比），见 §6 R12。

**层表**（`dim=32, layers=L, heads=4, ffnHidden=48, T=64, auxDim=4`）：

| # | 层 | 形状 | 参数张量（登记顺序） | 出处 |
|---|---|---|---|---|
| 1 | token 嵌入 | `(64,13) × (13,dim) -> (64,dim)` | `embTok (dim,13)`，Xavier(fanIn=13) | `nn_net.cpp:781-782`、`:840` |
| 2 | 位置嵌入（**加法**） | (64,dim) | `posEmb (64,dim)`，`N(0,0.02)` | `nn_net.cpp:783-784`、`:841` |
| 3 | CLS 投影 | `aux(4) -> (dim,)` | `embCls (dim,auxDim)`，Xavier(fanIn=auxDim) | `nn_net.cpp:786-787`、`:843` |
| 4 | 拼接序列 | `x = [64 个 token 行; CLS]` → **(65,dim)**，CLS 在**最后一行** | — | `nn_net.cpp:844-849` |
| 5 | ×L block（pre-LN） | (65,dim) → (65,dim) | 见下 | `nn_net.cpp:852-856` |
| 6 | `finalNorm` `LayerNorm` | (65,dim) | `finalNorm.gamma (dim)`、`finalNorm.beta (dim)` | `nn_net.cpp:801`、`:859` |
| 7 | pool = **第 64 行**（CLS） | (dim,) | — | `nn_net.cpp:862-865` |
| 8 | 策略/价值/升变头 | 同 MLP | 同 MLP 顺序 | `nn_net.cpp:802-806`、`:869-874` |

**block 内部（pre-LN，双向注意力，无因果掩码）**，`nn_net.cpp:400-409`：

```
ln1  = LayerNorm1(x)                 gamma1 (dim), beta1 (dim)
attn = MHA(ln1)                      q/k/v/o 各 Linear(dim,dim) **[四个都带 bias]**
xMid = x + attn                      残差 1（逐元素）
ln2  = LayerNorm2(xMid)              gamma2 (dim), beta2 (dim)
ffn  = fc2( GELU( fc1(ln2) ) )       fc1 (ffnHidden,dim), fc2 (dim,ffnHidden)
x'   = xMid + ffn                    残差 2
```

**block 参数登记顺序 = `norm1, attn(q,k,v,o), norm2, ffn(fc1,fc2)`**
（`nn_net.cpp:446-452`）—— 注意 **LN2 在 FFN 之前**，这与框架 `layers::Transformer`
的顺序（`ln1, attn, ffn, ln2`，`transformer.h:153`）**不同**，是移植时最容易错的一处。

**注意力数值口径**（`nn_layers.cpp:290-332`）：`scale = 1/sqrt(headDim)`（`:298`）；
每头的 `dk = dim/heads` 维度是**连续切片** `[h·dk, (h+1)·dk)`（`:300`）；
`scores[a][b] = dotFf(q_a, k_b, dk) · scale`（float 累加，`:308`）；
softmax 逐行（`:311`）；`out[a][d] = dotFf(scores_row_a, vT_d, T)`（`:327`）；
最后 `linearRows(o, attnOut)`（`:331`）。

**初始化**：`embTok` Xavier、`posEmb` `N(0,0.02)`、`embCls` Xavier；block 内
LN γ=1/β=0、4 个投影 Linear 走 Xavier、FFN 两个 Linear 走 Xavier；策略头 gain=0.1。
位置嵌入**没有** `1/sqrt(dim)` 缩放（对比框架 `seq_transformer.h:105` 有）。

### 1.5 MoE 骨干（`TransformerNet<true>` + `MoEFFN`，`nn_net.cpp:44-379`、`:470-582`）

结构与 §1.4 **完全相同**，唯一变量是 FFN 段：`FeedForward` → `MoEFFN`。block 参数顺序
变成 `norm1, attn, norm2, {专家0..E−1 各 4 个张量}, gate.W, gate.b`
（`nn_net.cpp:536-542` + `nn_net.cpp:85-91`：**先全部专家，后 gate**）。

**路由（逐 token，`nn_net.cpp:114-159`）**：

```
z_t      = gate.forward(x_t) = Wg·x_t + bg          Wg (E,dim), bg=0 (零初始化)
g_t      = softmax(z_t)                             // nn_tensor.cpp:312 双精度分母
idx      = stable_sort(0..E-1, g[a] > g[b])         // 严格 > ⇒ 并列时按下标升序
S_t      = idx[0..k)                                // topK
wsum     = Σ_{j∈S_t} g[j]
w_j      = wsum > 0 ? g[j]/wsum : 1/topK            // ★ 重归一化，framework 没有
out_t[c] = Σ_{j∈S_t} w_j · Expert_j(x_t)[c]         // 按"概率降序"的顺序累加
```

* **关键差异 1：重归一化**（`nn_net.cpp:133-139`）。legacy 的 top-k 权重和恒为 1；
  框架 `layers::Moe`（`moe.h:408-416`）与 `TokenMoEFFN`（`token_moe.h:240-245`）
  都是**直接用 g_i**（和 ≈ 0.6–0.8）。⇒ 移植必须自己实现归一化，否则输出量级整体偏小。
* **关键差异 2：累加顺序**。legacy 按 `S_t` 的概率降序累加（`nn_net.cpp:146-159`），
  `TokenMoEFFN` 按**专家下标升序**（`token_moe.h:226-246`，外层是 `for e`）。
  同一组数相加顺序不同 ⇒ 不是逐位。
* **专家实现是全量前向**：每 token 对**所有** E 个专家都算一遍（`nn_net.cpp:117-121`），
  再按 top-k 加权。框架 `TokenMoEFFN` 只算被选中的（`token_moe.h:226-228`）。
  **数值上无差**（未被选中的专家不参与输出），但**算力与 `usage` 统计口径**不同。
* **并列（tie）规则**：`std::stable_sort` + 严格 `>`（`nn_net.cpp:130-132`）⇒ 概率相等时
  取**下标小**者优先。框架 `selectTopK` 用贪心 + 严格 `>`（`moe.h:600-611`、
  `token_moe.h:392-403`）⇒ **同一条规则**。这一条可以做成 bitwise 断言。
* **辅助损失（Switch Transformer 口径）**，逐层求和（`nn_net.cpp:1031-1043`）：

```
L_layer = E · Σ_i f_i · P_i
f_i = routeHistogram[i] / (T · topK)                 // 槽位占比，离散量
P_i = (1/T) Σ_t g_t,i                                // 门概率的 token 平均
moeAuxLoss() = Σ_所有层 L_layer                       // nn_net.cpp:1036-1042
```

  梯度是**逐 token 精确式**（`nn_net.cpp:214-246`）：
  `dz_tj = (E/T)·g_tj·(f_j − Σ_k g_tk f_k)`，再经 `Linear::backward` 累加。
  框架 `Moe::addAuxGradient` / `TokenMoEFFN::addAuxGradient` 用**批均值**
  `P̄, x̄` 近似（`moe.h:295-300` 自己承认是平均场近似），且**只给梯度、不给损失值**。
  ⇒ 想要 `TrainStats.moeAuxLoss`（`selfplay.cpp:520`）不变，ports 必须自己实现
  `auxLoss()` 与逐 token 的 `backwardAux()`。

**没有的东西**（三个骨干统一）：无 dropout、无 BatchNorm、无 RMSNorm、
无 weight tying、无梯度检查点。`nn_tensor.cpp:165`（`sigmoid`）、`:180`（`relu`）、
`:338`（`layerNormInPlace`）、`:366`（`rmsNormInPlace`）**全部是死代码**，骨干一个都没用
（唯一用到的归一化是 `nn_layers.cpp:122-148` 的 `LayerNorm::forward`）。

### 1.6 参数总量 [算]

按 §1.2 的生产配置与 §1.3–1.5 的层表逐项相加（与代码一一对应，**未跑二进制**）：

| 配置 | 参数量 | 备注 |
|---|---|---|
| MLP 生产（hidden=128, actionDim=4096） | **710,021** | 含 promo（516）；不含 promo 为 709,505 |
| MLP 默认（hidden=256） | 1,448,709 | `NetConfig` 默认值 |
| Transformer 生产（d=32,L=2,h=4,ffh=48） | **152,997** | |
| Transformer 默认（d=64,L=4,h=8,ffh=128） | 405,765 | |
| MoE 生产（d=32,L=2,E=4,topK=2） | **172,173** | |
| MoE 默认（d=64,L=4,E=8,topK=2） | 871,973 | |
| **对拍用极小配置** Transformer（d=16,L=1,h=4,ffh=24,actionDim=64） | **4,461** | §5 推荐 |
| **对拍用极小配置** MoE（同上,E=4） | **6,953** | §5 推荐 |

### 1.7 关于 SeqTransformer

**`nn/legacy/` 里没有 SeqTransformer。** `nn_net.h:6` 的头注写着"三种骨干: MLP /
SeqTransformer / MoE"，但 `enum class Backbone` 只有 `{MLP, Transformer, MoE}`
（`nn_net.h:70`），`makeNet` 也只有三个分支（`nn_net.cpp:1147-1158`）——头注是**过时的**。

真正的 SeqTransformer 在**中国象棋侧**（`chinesechess/src/rl/seq_transformer.hpp`），
它已经有一份 port 落在 `rlcore/src/layers/seq_transformer.h`（文件头注
`seq_transformer.h:5-7` 明说"迁移自 `seq_transformer.hpp`"），且 `SeqTransformer`
自己就是把 `TransformerEncoder` 包成"扁平状态 I/O"的适配层。
⇒ **本次移植不包含 SeqTransformer**；它是已存在的目标形态，不是待迁移对象。

---

## 2. 前向数值口径（逐层算术）

这一节的目的：让移植者能判断"这一行结果应该逐位相同还是必然差几位"。

### 2.1 两套累加口径的总对照

| 语义 | legacy | 框架 | 是否逐位 |
|---|---|---|---|
| `y = W·x`（行 × 向量） | `matVec` → **`dotF`**：`double` 累加；AVX2 时是 **4 路 double 部分和**（16 float/轮），尾部标量 `nn_simd.cpp:53-94`、`:44-51`、`nn_tensor.cpp:235-252` | `matmulNtAcc(y, x(1,D), W)`：float 累加、k 升序（`gemm.h:66-78` 标量 / `mm_ikjk` 内核）；**M==1 时走 `gemv_ikkj`（多累加器 SIMD）**（`gemm.h:145-158`） | **否** |
| `Y = X·Wᵀ`（行 × 矩阵，序列） | `linearRows`：`out[t][o] = dotF(x_t, W_o) + b_o`（`nn_layers.cpp:257-263`） | `matmulNtAcc`（`linear.h:76`） | **否** |
| 注意力打分 | `dotFf`：**float** 累加，AVX2 8 路 FMA + 成对横加（`nn_simd.cpp:101-127`） | `matmulNtAcc`（`mha.h:106`）→ `mm_ikjk`（float，k 升序）或标量 | **否**（关掉 SIMD 后**是**，见 §2.4c） |
| 残差相加 | `add(x, y)` = `clone` 后 `addScaled(...,1.0f)`（`nn_tensor.cpp:66-72`） | `addTensors` = `clone` 后 `+=`（`transformer.h:222-232`） | **是**（同输入下） |
| 逐元素乘加（GELU 前后、bias、scale） | 标量/`scaleF`/`axpyF` | 同 | **是**（`axpyF` 的 AVX2 走 FMA，`nn_simd.cpp:157`，与标量 `acc += s*src` 不同 —— 只有 `matMul` 的 i-k-j 用到它，`nn_tensor.cpp:229`） |

### 2.2 逐层精确算术

**MLP 输入**（`nn_net.cpp:629-633`）：

```
m_in[0 .. 1280)  = feat[0 .. 1280)
m_in[1280 .. 4)  = aux     (aux != nullptr)   /  0  (aux == nullptr)   ← 生产恒为后者
```

**Linear（1-D 入口，legacy 骨干里所有 Linear 都是 1-D 进 1-D 出）**：

```
y[o] = dotF(W[o*in .. o*in+in), x, in) + b[o]        // nn_layers.cpp:44-53
```

* 操作数顺序：**W 的行 · x**（不是 x · W 的行）。点积内部按 `i` 升序（`nn_simd.cpp:65`
  的 AVX2 把 `i` 拆成 4 路 double 部分和，所以严格说**不是**升序单累加）。
* `dotF` 与 `dotFf` 是**两条不同口径**，不能互换（`nn_simd.h:14-22`、`:42-46`）。

**GELU（精确 erf）**：`g(x) = 0.5·x·(1 + erf(x·0.70710678f))`，全部 float
（`nn_tensor.cpp:190-194`）；反向 `g'(z) = Φ(z) + z·φ(z)`（`nn_layers.cpp:505-510`）。

**LayerNorm**（`nn_layers.cpp:122-148`，eps **硬编码 1e-5**，`:141`）：

```
mu   = (Σ_c x[c]) / C                    // double 累加，double 除
var  = (Σ_c (x[c]-mu)²) / C              // double
inv  = (float)(1.0 / sqrt(var + 1e-5))   // ★ 取倒数
y[c] = ((float)(x[c]-mu) * inv) * gamma[c] + beta[c]
```

框架 `layernorm.h:74-90`：

```
mu, var 同（double）
sig  = (float)sqrt(var + eps)            // ★ 先开方
v    = (x[c] - (float)mu) / sig          // ★ 用除法，不是乘倒数
y[c] = gamma[c]*v + beta[c]
```

⇒ **不是逐位**：`float(1/sqrt(u)) * d` 与 `d / float(sqrt(u))` 差最后 1–2 ulp。
量级 `~1e-7·|xhat|`，经 2L 次 LN 后仍远小于矩阵部分的误差（§5.3）。

**注意力**（`nn_layers.cpp:290-332`），per head `h`，`dk = dim/heads`，`off = h*dk`：

```
scores[a][b] = dotFf(qrow_a + off, krow_b + off, dk) * scale     // scale = 1/sqrt(dk) (float 除)
p            = softmaxRows(scores)                               // 见 2.3
voT[d][j]    = v[j][off+d]                                       // 转置成 (dk, T)，纯搬运
attnOut[a][off+d] = dotFf(prow_a, &voT[d*T], T)
y = linearRows(o, attnOut)                                       // 输出投影，带 bias
```

框架（`mha.h:99-129`）用 `matmulNtAcc` 算 `scores = q·kᵀ`、乘 `scale`、`softmaxRows`
（float 分母）、`matmulAcc(ob, p, vb)` 算 `p·v`、`m_o.forward`。**结构完全同构**
（`dk` 切片也是 `h*dk` 连续段，`mha.h:216-231`）。

**softmax 三份实现**（都能算出"同一个 softmax"，但末位不同）：

| 实现 | 位置 | 分母 | 收尾 | 掩码判据 |
|---|---|---|---|---|
| legacy `softmaxInPlace` | `nn_tensor.cpp:312-329` | **double** | `× (float)(1/denom)` | — |
| legacy `softmaxRows`（注意力） | `nn_layers.cpp:268-288` | **double** | `× (float)(1/denom)` | — |
| 框架 `linalg::softmaxTo`（门控） | `softmax.h:42-59` | **float** | `p[i] / s`（除法） | — |
| 框架 `TokenMoEFFN::softmaxRowsInPlace` | `token_moe.h:366-381` | float | `× (1/s)` | — |
| legacy `maskedSoftmax` | `nn_net.cpp:1160-1188` | double | `× inv` | **`mask > 0.0f`** |
| 框架 `linalg::maskedSoftmaxTo` | `masked.h:67-111` | float | `× inv` | **`mask > 0.5f`** |

**MoE 输出加权**（`nn_net.cpp:146-159`）：

```
for t: for k in S_t (概率降序): for c: out[t][c] += w_k * expert_k(x_t)[c]
```

### 2.3 会在哪里失去逐位相等（清单）

按影响从大到小：

1. **GELU 口径**（§1.4）：legacy 精确 erf vs `linalg::geluF` 的 tanh 近似
   （`unary.h:33-48`）。最大绝对差 **4.7323e-4 @ x=2.7**、`x=±3` 处 4.12e-4、
   `x=±1` 处 1.53e-4 [算]。**这一条单独就把任何 1e-5 容差打死**。
2. **MoE 重归一化**（§1.5）：输出量级整体差 20–40%。这是**功能**差异，不是精度差异。
3. **MoE 加权累加顺序**：legacy 概率降序 vs 框架专家下标升序。
4. `Linear` 的 double vs float 累加（`dotF` vs `matmul*Acc`）：
   单项误差上界 `≈ K·2⁻²⁴·Σ|x_i w_i|`，典型 `≈ √K·2⁻²⁴`。
   `K=1284` 时最坏相对误差 ~7.7e-5、典型 ~2e-6。
5. `M==1` 的 `gemv_ikkj` 快路径（`gemm.h:156`）：所有"1 行"的输入（三个头、pooled
   向量）都会命中它 —— 多累加器 SIMD，与 k 升序标量**非**逐位（`gemm.h:151-155` 自述）。
6. 注意力打分 `dotFf`（8 路）vs `mm_ikjk`（k 升序）。
7. LayerNorm 倒数乘 vs 除（§2.2）。
8. softmax 分母 double vs float、倒数乘 vs 除（§2.2 表）。
9. `maskedSoftmax` 的掩码阈值 `>0` vs `>0.5`：生产掩码是 0/1，**数值上无差**；
   但若将来出现分数掩码（如 0.3 的"软合法"），两边行为不同。

### 2.4 让"应当逐位"的部分真的逐位（三条可执行的口径）

**(a) 关 SIMD**：设 `RLCORE_NO_SIMD=1`（`nn_simd.cpp:20-30`）后再跑对比。
此时 `dotF`/`dotFf` 都退化为"k 升序单累加"，`dotFf` 的累加顺序与
`mulNtAccScalar`（`gemm.h:66-78`）**完全一致**。但注意：
* `dotF` 仍是 **double** 累加，`matmulNtAcc` 仍是 **float** ⇒ Linear 依旧不逐位；
* `gemv_ikkj` / `mm_ikjk` 是否也受 `RLCORE_NO_SIMD` 控制，**本文未能确认**
  （`backends/simd/simd_ops.hpp` 未在本次阅读范围内）——**必须在移植前确认**，
  见 §6 R16。

**(b) 只对"结构性"结果做 bitwise 断言**：路由选中集合、路由直方图、`maskedArgmax`
下标、参数字节、残差和（给同一输入时）。这些在**任何**内核路径下都应完全相等。

**(c) 不要试图让矩阵乘逐位**。`dotF` 的 double 累加是 legacy 的"精度更高"实现，
框架没有等价物（`gemm.h` 全部是 float）。要么接受容差，要么在移植里**新增一个
`dotFAccum` 内核**（不推荐：把两套精度口径塞进同一个框架，比容差更难维护）。

---

## 3. 权重存盘格式

`nn_net.cpp:1217-1292`。**小端、原生布局、无对齐**（x86 上即可按字节复刻）。

```
offset  size  content
------  ----  ---------------------------------------------------------------
     0     4  magic  = 'I','C','N','N'                     (nn_net.cpp:1217)
     4     4  uint32 version = 1                            (:1218, :1229)
     8     4  int32  backboneId  (MLP=0, Transformer=1, MoE=2)  (:1230-1231)
    12    40  int32 fields[10] = { stateDim, auxDim, actionDim, hidden, dim,
                                   layers, heads, ffnHidden, experts, topK }
                                                            (:1233-1235)
    52     1  uint8  usePromoHead (0/1)                      (:1236-1237)
    53     8  uint64 n = paramCount()                        (:1238-1239)
    61   4n  float  weights[n]（就是扁平 parameters() 的原始字节）(:1240)
```

**没有**写进文件的东西（全部必须由调用方用同一个 `NetConfig` 复现）：

* **`boardSquares`**（唯一一个被 `fields[10]` 漏掉的尺寸字段）。落盘前不校验、
  载入时也不校验；它的影响体现在 `posEmb` 的元素数上，所以 `n` 不等时才会失败。
* 任何**张量名字**、任何层名、任何形状表 —— 纯裸 float 串。
  ⇒ 顺序即格式（§3.1）。

**载入的校验**（`nn_net.cpp:1244-1292`，逐条 `return false`）：
magic(`:1252`)、`version == 1`(`:1257`)、`backboneId == backbone()`(`:1262`)、
**10 个字段逐个相等**(`:1270-1274`)、`usePromo` 相等(`:1277`)、
`n == paramCount()`(`:1282`)。然后 `read` 进 `parametersMutable()`，
**再调 `syncLayersFromFlat()`**(`:1288`)，最后 `zeroGrad()`(`:1290`)。

> ⚠ `syncLayersFromFlat()` 这一步是**不是可选优化**：`forward()` 读的是各层里的
> `Tensor`，不是扁平缓冲区。漏掉它 = `load()` 返回 `true` 但前向还是旧权重，
> 且**没有任何报错**（`nn_net.h:113-119` 的原话）。
> 新框架没有这个问题 —— `iLayer::params()` 返回的是**各层内部张量的指针**
> （`layer.h:40-42`、`linear.h:52-56`），拷进去就生效。

### 3.1 每个骨干的扁平顺序（这才是"格式"）

记号：`LN = [gamma(W), beta(b)]`，`LIN = [W, b]`。

**MLP**（`nn_net.cpp:611-619`）:

```
[l1.W, l1.b] [l2.W, l2.b] [P.W, P.b] [V.W, V.b] ( [Pr.W, Pr.b] if usePromo )
```

**Transformer / MoE 公共前缀 + 后缀**（`nn_net.cpp:1102-1123`）:

```
embTok (dim*13)  posEmb (boardSquares*dim)  embCls (dim*auxDim)
block_0 ... block_{L-1}
finalNorm LN
P LIN   V LIN   ( Pr LIN )
```

**TransformerBlock**（`nn_net.cpp:446-452`）：

```
LN(norm1)  LIN(attn.q) LIN(attn.k) LIN(attn.v) LIN(attn.o)  LN(norm2)  LIN(ffn.fc1) LIN(ffn.fc2)
```

**MoEBlock**（`nn_net.cpp:536-542` + `nn_net.cpp:85-91`）：

```
LN(norm1)  LIN(q) LIN(k) LIN(v) LIN(o)  LN(norm2)
  [专家0: fc1.W,fc1.b,fc2.W,fc2.b] ... [专家{E-1}: ...]     ← 先全部专家
  [gate.W (E,dim), gate.b (E)]                              ← gate 在最后
```

单个张量的元素布局：`Linear.W` 是 **(out, in) 行主序**（`nn_layers.h:49`），
`LayerNorm.gamma/beta` 是 **(dim) 连续**（`nn_layers.h:66-67`），
`embTok` 是 **(dim, 13) 行主序**（`nn_net.cpp:781`），
`embCls` 是 **(dim, auxDim) 行主序**（`nn_net.cpp:786`），
`posEmb` 是 **(boardSquares, dim) 行主序**（`nn_net.cpp:783`）。

### 3.2 与框架参数顺序的差异表（移植的核心工作表）

| 片段 | legacy 顺序 | 框架对应类的 `params()` 顺序 | 一致？ |
|---|---|---|---|
| `Linear` | `W, b`（`nn_layers.cpp:87-91`） | `W, b`（`linear.h:52-54`） | ✅ |
| `LayerNorm` | `gamma, beta`（`nn_layers.cpp:199-203`） | `gamma, beta`（`layernorm.h:38-39`） | ✅ |
| `FeedForward` | `fc1.W, fc1.b, fc2.W, fc2.b`（`nn_layers.cpp:557-561`） | `up.W, up.b, down.W, down.b`（`transformer.h:66-72`，`m_modules = {up, act, down}`） | ✅ |
| `MultiHeadAttention` | `q, k, v, o` 各 `W,b`（`nn_layers.cpp:457-463`） | 同（`mha.h:46-51` + `linears()` 顺序 `q,k,v,o`，`mha.h:213`） | ✅ |
| **`TransformerBlock`** | `LN1, attn, LN2, ffn`（`nn_net.cpp:446-452`） | `LN1, attn, ffn, LN2`（`transformer.h:153`） | ❌ **顺序不同** |
| **`MoEBlock`** | `LN1, attn, LN2, {专家}, gate` | `TokenMoEFFN`：`gate.W, gate.b, {专家 up/down}…`（`token_moe.h:412-419`） | ❌ **gate 从最后挪到了最前** |
| **专家内部** | `fc1(2), fc2(2)` | `FeedForward`：`up(2), down(2)` | ✅ |
| **MoE 门控** | `Linear(E,dim)`：`W (E,dim), b (E)` | `TokenMoEFFN m_Wg (E,D), m_bg (E)` | ✅ 布局同；`Moe` 亦然（`moe.h:621-622`） |

⇒ **结论：不能直接 `memcpy(legacyFlat → graph.params())`**，必须**按名字/片段重排**。
推荐做法（§4.3）：composite 类自己登记参数，并把 `layers::Transformer` 的四个子对象
按 legacy 顺序拼（`transformer.h:214-217` 正好暴露了 `ln1()/attention()/ffn()/ln2()`）。

---

## 4. 目标形态（`layers/composite` + `LayerGraph`）

### 4.1 需要新增/复用的东西一览

| 需求 | 现有 | 结论 |
|---|---|---|
| 精确 erf GELU | **无**。`linalg/unary.h:33-48` 只有 tanh 近似 | **必须新增** `GeluErf`（§4.4.1） |
| 线性门控 + top-k + **重归一化** MoE | `layers::Moe`（样本级、不归一、单样本）；`TokenMoEFFN`（token 级、不归一） | **必须新增** composite（§4.4.4） |
| MoE 辅助损失**值** + 逐 token 精确梯度 | 两者都只有平均场近似梯度（`moe.h:301`、`token_moe.h:112`） | **必须新增** `auxLoss()` / `backwardAux()` |
| CLS token（末行）+ 取末行 pool | 无 pool-by-index 层（`pool.h` 只有 Max/Avg/GlobalAvg）；`linalg::gatherRowsTo`/`selectRow` 是自由函数 | composite 内部做（§4.4.3） |
| `feat ⊕ aux` 拼接（MLP） | `iLayer::forward` **只收一个 `Tensor`**（`layer.h:37`） | composite 内部做（§4.4.2） |
| 三头分支（P/V/Pr 吃同一个 pooled） | `LayerGraph::connect` 能表达多输入边（`layer_graph.h:57`），但 `iLayer::forward` 只有一个输入、且 `build()` 只用**第一个**输入推形状（`layer_graph.cpp:131-132`） | **不能靠 LayerGraph 表达**，放进 composite（§6 R9） |
| 执行 plan | `EvalPlan` **没有 run()**（`eval_plan.h` 全文无执行接口；测试是手写循环 `test_rlcore_layer_graph.cpp:208`） | 执行 = 手工按序调 `->forward()` |
| 前向里的 pre-LN block | `layers::Transformer`（`transformer.h:171-187`），但 `causal` **默认 true**（`transformer.h:135`） | 复用，**必须显式传 `causal=false`** |

### 4.2 建议的文件与类名

```
rlcore/src/layers/composite/
    gelu_erf.h              // GeluErfTag + GeluErf（iLayer）：精确 erf GELU（f 与 df）
    heads.h                 // PolicyValueHeads：P/V/Pr 三头 + 参数顺序
    mlp_backbone.h          // MlpBackbone（老 MLPNet）
    token_transformer.h     // TokenTransformerBackbone（老 TransformerNet<false>）
    token_moe.h             // TokenMoeBackbone（老 TransformerNet<true>）
    moe_ffn.h               // MoeFFNTopKNormalized（老 MoEFFN）
```

（后三个若嫌碎，可合成 `backbones.h`；但 `moe_ffn.h` 建议独立，因为它是唯一与框架
现有实现**语义不同**的部件。）

### 4.3 参数登记顺序（为了旧 checkpoint 能直接读）

**规则：composite 类自己维护 `m_params`，顺序 = §3.1 的 legacy 顺序，逐字段对齐。**

```cpp
// mlp_backbone.h
m_params = { &m_l1.weight(), &m_l1.bias(),
             &m_l2.weight(), &m_l2.bias(),
             &m_policy.weight(), &m_policy.bias(),
             &m_value.weight(), &m_value.bias(),
             /*usePromo*/ &m_promo.weight(), &m_promo.bias() };

// token_transformer.h / token_moe.h
m_params = { &m_embTok, &m_posEmb, &m_embCls };
for (block : m_blocks) {
    m_params += { &block.ln1().gamma(), &block.ln1().beta(),
                  &block.attention().qProj().weight(), &...bias(),
                  ... k, v, o ...,
                  &block.ln2().gamma(), &block.ln2().beta(),
                  <FFN 段> };        // Transformer: up/down 各 W,b
                                     // MoE: 各专家的 up/down 各 W,b，然后 gate W,b
}
m_params += { &m_finalNorm.gamma(), &m_finalNorm.beta(),
              P.W,P.b, V.W,V.b, (Pr.W,Pr.b) };
```

注意：

* `LayerNorm::gamma()/beta()`（`layernorm.h:142-143`）与 `Linear::weight()/bias()`
  （`linear.h:120-121`）都是**非 const 引用**，可以直接登记指针 —— 这一点很关键：
  **登记的是层内部的同一块存储**，所以 `load()` 不需要任何 `syncLayersFromFlat()`
  （对比 §3 末尾的陷阱）。
* **不要**直接用 `layers::Transformer::params()`（顺序是 `ln1,attn,ffn,ln2`），
  要用它的子对象 accessor（`transformer.h:214-217`）自己按 legacy 顺序拼。
* **不要**用 `layers::Moe` / `TokenMoEFFN` 的 `params()`（顺序与 legacy 不同，
  且语义不同，见 §4.1 表）。

**形状对照（必须逐项相等，这是最容易错的表）**：

| legacy 张量 | legacy 形状 | 新类里对应 | 新形状 | 备注 |
|---|---|---|---|---|
| `l1.W` | (hidden, 1284) | `Linear(1284, hidden)::W` | (hidden, 1284) | `Linear(win, wout)` ⇒ `W` 是 `(wout, win)`（`linear.h:36`） |
| `embTok` | (dim, 13) | `Linear(13, dim)::W` | (dim, 13) | 语义：`y = W·tok`，与 `Linear` 的 `y = x·Wᵀ` 一致 |
| `embCls` | (dim, auxDim) | `Linear(auxDim, dim)::W` | (dim, auxDim) | |
| `posEmb` | (T, dim) | 裸 `Tensor{T,dim}` 成员 | 同 | 加法路由，无梯度以外的语义 |
| `attn.q.W` | (dim, dim) | `MultiHeadAttention::qProj().weight()` | 同 | |
| `gate.W` | (E, dim) | `MoeFFNTopKNormalized::gateWeight()` | (E, dim) | |
| `P.W` | (actionDim, hidden) | `Linear(hidden, actionDim)::W` | 同 | |

### 4.4 各类的接口与职责

#### 4.4.1 `GeluErf`（`composite/gelu_erf.h`）

```cpp
namespace RL { namespace layers {
/* 精确 erf 版 GELU（与 nn_tensor.cpp:190-194 同式） */
struct GeluErfTag {
    static const char *name() { return "GeluErf"; }
    static void applyTo(Tensor &y);                       // y = 0.5x(1+erf(x/√2))
    static void backwardTo(Tensor &out, const Tensor &x, const Tensor &y, const Tensor &dY);
                                                          // out = dY ⊙ (Φ(x) + x·φ(x))
};
class GeluErf : public iActivation { ... };                // 供非 FFN 位置用（MLP 骨干）
}}
```

用 `TaggedFeedForward<GeluErfTag>` / `makeTaggedTransformer<GeluErfTag>`（`policy_layers.h:66-142`）
接进 FFN 段 —— **不需要改 `layers/activation.h` 与 `linalg/unary.h`**。
（若更愿意加一个 `ActKind::GeluErf` 分支，也行；但那要动 `activation.h:31`、`:113-121`
两个既有文件，收益相同。）

#### 4.4.2 `MlpBackbone`（`composite/mlp_backbone.h`）

```cpp
class MlpBackbone : public iLayer {   // 也可不继承 iLayer，只做普通类
public:
    MlpBackbone(int stateDim, int auxDim, int hidden, int actionDim,
                bool usePromoHead, unsigned seed = 0u);
    /* 输入: (D,) 或 (1,D)，D = stateDim（aux 单独传）—— 见 §4.5 */
    struct Out { Tensor logits; float value; Tensor promo; };
    Out forwardWithAux(const Tensor &feat, const float *aux);   // aux 可为 nullptr
    /* iLayer 契约（无 aux 的退化版，aux 视作全 0） */
    Tensor forward(const Tensor &feat) override;
};
```

内部实现顺序：拼 `[feat; aux]` → `l1` → `GeluErf` → `l2` → `GeluErf` → 三头
（`P` 出 logits、`V` → `tanh` 出 value、`Pr` 出 promo）。**不做 softmax**（调用方加 mask）。

#### 4.4.3 `TokenTransformerBackbone`（`composite/token_transformer.h`）

```cpp
class TokenTransformerBackbone {
public:
    TokenTransformerBackbone(int stateDim, int auxDim, int boardSquares,
                             int tokFeat,            // ★ 必须能传 13，别写死
                             int dim, int heads, int layers, int ffnHidden,
                             int actionDim, bool usePromoHead, unsigned seed);
    Out forwardWithAux(const Tensor &feat, const float *aux);
};
```

前向（严格照 `nn_net.cpp:818-877`）：

1. token 化：`tok[t][p] = feat[p*T + t]`，`t<T`，`p<tokFeat`（**只取前 tokFeat 个平面**）；
2. `x0 = Linear(tokFeat→dim)(tok)` + `posEmb`；
3. `cls = Linear(auxDim→dim)` 作用在 `aux`（nullptr ⇒ 零向量）；
4. `x = (1, T+1, dim)`，前 T 行是 token，**最后一行是 CLS**；
5. `L × Transformer(dim, heads, ffnHidden, GeluErf, /*causal=*/false, eps=1e-5, attnBias=/*true*/)`；
6. `finalNorm`；7. `pooled = x[.., T, :]`（取末行，`linalg::selectRow` 或手工拷贝）；
8. 三头（同 §4.4.2）。

#### 4.4.4 `MoeFFNTopKNormalized`（`composite/moe_ffn.h`）—— 最需要小心的一件

```cpp
class MoeFFNTopKNormalized : public iLayer {     // 输入 (T,D) / (T,1,D)，输出同形
public:
    MoeFFNTopKNormalized(int dim, int hidden, int experts, int topK);
    Tensor forward(const Tensor &x) override;    // x (rows, dim)
    Tensor backward(const Tensor &dY) override;
    /* 诊断与对拍用 */
    const std::vector<int> &selection() const;              // (rows*topK) 专家下标
    const std::vector<long long> &routeHistogram() const;   // 本次 forward 的计数
    Tensor gateProbs() const;                               // (rows, E)
    /* Switch 辅助损失：值 + 逐 token 精确梯度（legacy 口径） */
    float auxLoss() const;                       // E·Σ f_i P_i，nn_net.cpp:166-188
    void backwardAux(float weight);              // nn_net.cpp:214-246（逐 token）
};
```

前向必须**逐字**照 `nn_net.cpp:102-160`：

```
z = gate(x)                    // Linear(E,dim)，bias 零初始化（但权重靠拷贝）
g = rowsoftmax(z)              // 分母 double + 倒数乘（为了贴近 legacy）
S = 前 topK 个（按 g 降序，tie ⇒ 下标小者优先）
wsum = Σ_{S} g ;  w_j = wsum>0 ? g_j/wsum : 1/topK
out_t = Σ_{j∈S，按概率降序} w_j · Expert_j(x_t)
```

`backward` 也要照 `nn_net.cpp:249-378`：专家路 `Σ_j Expert_j.backward(w_j·dY_t)`；
门控路 `d_gate_j = <dY_t, Expert_j(x_t)>`（仅 j∈S）→ softmax 雅可比 → `gate.backward`。

> **不建议**在 `TokenMoEFFN` 外面套一层"再归一化"来省事：归一化必须发生在
> **门概率**上（`g/Σg`），而 `TokenMoEFFN` 不暴露它的 `m_gate`（`gateCache()` 返回副本，
> `token_moe.h:172`），拿不到就无法在 backward 里正确传梯度。

### 4.5 输入/输出形状约定：推荐 **(1,D)**

| 方案 | 优点 | 缺点 |
|---|---|---|
| legacy 风格 1-D `(D,)` | 与旧调用点字面一致 | rlcore 的 `Linear`/`LayerNorm`/`MHA`/`FFN` 全部 `requireInput(x, 2|3, ...)`（`linear.h:67`、`layernorm.h:49`、`transformer.h:173`）；1-D 会被**响亮拒绝**（`layer.h:55-58`） |
| **(1,D)**（推荐） | 所有现有层开箱即用；`(1,D)` 与 `(D,)` 在 legacy 里本来就是同一件事（legacy 到处写 `std::max<size_t>(1, x.rows())`，`nn_layers.cpp:124`、`:242`，`nn_tensor.cpp:291`） | 调用方要 `unsqueeze` |
| `(B>1, D)` | 批处理 | MoE 路由在框架里只有 `TokenMoEFFN` 支持多行；`layers::Moe` 显式 `throw`（`moe.h:384-387`）。且 legacy 的 backward 缓存是**单样本**的（`nn_net.cpp:52-61` 注释），批语义会改变梯度累加顺序 |

**推荐**：

* composite 的 `forwardWithAux(feat, aux)` 接受 `(D,)` 或 `(1,D)`，内部统一按 `(1,D)`；
* 输出一律 `(1, actionDim)` / `(1,1)` / `(1,4)`，并提供 `flatPolicy()` 之类返回
  `(actionDim,)` 视图的便捷方法，方便喂 `maskedSoftmax`（`linalg/masked.h:67` 接受任意
  秩，只看 `numel`）；
* 序列内部统一 `(1, T, dim)`（`layers::Transformer` 要 3 维，`transformer.h:173`），
  FFN 段按 `(rows, dim)`（`transformer.h:184-186` 就是这么 view 的）；
* **不做 B>1**：legacy 没有批语义，`INet::backward` 靠"累加进 grad"实现批
  （`nn_net.cpp:718-724`），新的 composite 保持"一次一个样本 + 外部累加"，先把对拍做实。

### 4.6 `LayerGraph` 在这里能干什么、不能干什么

* **能**：登记层顺序、算 `paramCount`、`build()` 时按真实前向推形状
  （`layer_graph.cpp:128-146`）、给 `EvalPlan` 算缓冲复用。
* **不能**（本次实测）：
  1. 表达**多输入**层 —— `iLayer::forward` 只有一个 `Tensor` 入参（`layer.h:37`），
     `connect()` 登记的多条边在 `build()` 里只有 `front()` 参与形状推导
     （`layer_graph.cpp:131`），**没有层能消费第二条边**。⇒ 三头分支只能写在
     composite 里（三个头对象都从 composite 内部调用 `forward(pooled)`）。
  2. 执行 —— `EvalPlan` 全文没有 `run()`（`eval_plan.h`），测试里的"执行"是手写
     `for (iLayer *l : g.layers()) y = l->forward(y);`（`test_rlcore_layer_graph.cpp:208`）。
  ⇒ **建议**：composite 类**自己就是那个"骨干"，直接实现 `iLayer`**；
  `LayerGraph` 只在"需要把它和别的层（如 loss 前置的 probe）拼在一起"时用。
  这与 §4.1 表里的结论一致，也避免为了迎合 `LayerGraph` 而把两个头拆到图外面去。

---

## 5. 逐位对拍方案

目标：**一个便宜的、能立刻红的** gate。总预算 < 1 秒、< 800 行测试代码。

### 5.1 怎么让两边拿到同一份权重

**唯一可靠的做法：从 legacy 拿到扁平 `parameters()`，按 §3.1 的顺序切片，逐张量
`std::memcpy` 进新类的 `params()[i]->data()`。不要试图"同种子初始化"** ——
两边 RNG（splitmix64 vs LCG `1664525u`，`linear.h:48`）、初始化分布（Xavier-uniform
±√(6/(in+out)) vs 同式但不同 RNG；策略头的"双重抽取"，`nn_layers.cpp:34-40`）全都不同。

```cpp
// test_rlcore_composite_backbone.cpp
size_t copyByOrder(const float *src,                         // legacy parameters()
                   const std::vector<Tensor *> &dst);        // 新类 params()，顺序已对齐
// 返回消耗掉的 float 个数；断言 == 两边 paramCount()
```

**顺序对齐的验收方式**（这一步就是对 §3.2 那张表的回归测试）：

1. 断言 `srcN == dstParamCount()`；
2. 逐张量断言 `dst[i]->numel()` 与 legacy 侧对应张量的 `count()` 相等
   （legacy 侧的元素数可以由 `paramCount()` 反推，也可以在测试里直接引用
   `parseLegacyOrder()` 返回的形状表）；
3. 拷完之后**立刻回读**：把 `dst` 摊平再与 `src` `memcmp`，必须 0 差（这只能证明
   "拷得进去"，不能证明"顺序对"—— 顺序对不对由 §5.2 的 logits 对拍和 §5.4 的
   伪造检查一起钉住）。

### 5.2 比什么、容差多少

| 比较项 | legacy 来源 | 新实现来源 | 判据 | 理由 |
|---|---|---|---|---|
| `paramCount()` | `nn_net.h:121`（`INet` 纯虚；实现 `nn_net.cpp:747` / `:1019`） | composite 的 `paramCount()` | **严格相等** | 顺序表漏一项必挂 |
| 参数字节往返 | `parameters()` | `params()` 摊平 | **memcmp == 0** | 只验证拷贝 |
| 路由选中集合（per token, per layer） | 需要在 legacy 侧**新开一个只读探针**（`MoEFFN::lastSel` 是 private，`nn_net.cpp:54`；`lastRoutingHistogram()` 只给 block 0，`nn_net.cpp:1023-1029`） | `MoeFFNTopKNormalized::selection()` | **逐元素 int 相等** | 纯离散量，与浮点内核无关 |
| 路由直方图 | `lastRoutingHistogram()`（仅 block 0） | `routeHistogram()` | **逐元素相等** | 同上；顺带覆盖 tie 规则 |
| `maskedArgmax` 下标 | `nn_net.cpp:1199-1211` | `linalg::maskedArgmaxTo`（`select.h:105`） | **严格相等** | 两者 tie 规则都是"严格 `>` ⇒ 最小下标"（`nn_net.cpp:1205` / `select.h:150`） |
| pooled 向量（TF/MoE） | CLS 行 | composite 内部 | `rel ≤ 1e-5` | H2 之前的误差累积 |
| **策略 logits** | `NetOut::policy` | `(1,actionDim)` | `max|Δ| ≤ 1e-5·max(1,|logit|)` | 见下 |
| **value** | `NetOut::value` | `(1,1)` 展平 | `|Δ| ≤ 1e-6` | `std::tanh` 两边同实现（`nn_net.cpp:648` / `unary.h:57`），只差上游误差 |
| promo | `NetOut::promo` | `(1,4)` | `max|Δ| ≤ 1e-5·max(1,|·|)` | |
| `maskedSoftmax` 归一后策略 | `maskedSoftmax`（`nn_net.cpp:1160`） | `linalg::maskedSoftmaxTo`（`masked.h:67`） | `max|Δ| ≤ 1e-6`，且非法位**严格 0** | |
| MoE `moeAuxLoss()` | `nn_net.cpp:1031-1043` | `auxLoss()` | `|Δ| ≤ 1e-5` | 逐层求和的顺序也要一致 |
| 反向：扁平梯度 | `grad()` | composite 的 `grads()` 摊平 | 相对误差 `≤ 1e-4`；**非 MoE 骨干的 promo 段必须严格 0**（`dpromo==nullptr` 路径） | |
| MoE 辅助梯度**落点** | `nn_net.cpp:1054-1086` | `backwardAux` 写入的区间 | **非零元素必须全部落在 gate 段的 `[gateOff, gateOff+E·dim+E)` 内**，其余严格 0 | 这正是 `nn_net.cpp:1063-1068` 记的那次事故（偏移量算错，区间落到 `[3472..3539]` 而不是 `[4624..4691]`，损失不降、路由不变、表面完全正常） |

**容差推导（写进测试注释，别只写一个数）**：

* 决定性差异是 `Linear` 的累加口径（§2.2/§2.3-4）。float 顺序累加的误差上界是
  `γ_K·Σ|x_i·w_i|`，`γ_K ≈ K·2⁻²⁴`；`K=1284` ⇒ 最坏 7.7e-5 相对、典型 `√K·2⁻²⁴ ≈ 2e-6`。
  所以 logits 用 **1e-5 相对**（不是绝对），且**必须同时打印最坏点的
  (下标, 两侧值)**（规则 4）。
* **MLP 链深 2 层**（1 个 1284 维 + 1 个 hidden 维矩阵），误差不放大到 1e-4 以上；
  **Transformer/MoE 链深 2L 个 block**，每层有 LN 会把误差**归一化掉一部分**（好消息），
  实测应当仍在 1e-5 相对以内。第一次跑如果超，**不要直接放宽容差**，
  先按 §5.5 的定位法找到那一层。
* **若用了框架的 `layers::Gelu`（tanh 近似）而不是 `GeluErf`，容差必须放到 1e-3 相对
  且要单列一条"这是口径差不是 bug"的注释**（最大差 4.73e-4 [算]）。本文**不建议**这条
  路：`GeluErf` 只有十几行。

**明确"哪些能 bitwise"**：

| 能 bitwise（任何编译配置下） | 不能 bitwise（必须容差） |
|---|---|
| `paramCount`、参数字节 | 一切经过 `Linear`/MHA 的量（logits/value/promo/pooled） |
| 路由选中集合、路由直方图 | LayerNorm 的输出（倒数乘 vs 除） |
| `maskedArgmax` 下标 | softmax 的输出（double 分母 vs float 分母） |
| 掩码位严格 0 | 梯度（同上，且经更多层） |
| **`RLCORE_NO_SIMD=1` 下的注意力概率 `p`** | 即使关了 SIMD，`dotF` 仍是 double、`matmul*Acc` 仍是 float ⇒ 矩阵乘**永远不逐位** |

### 5.3 用例规模与形状

**5 个配置**（前两个是"冒烟级"，后三个是"生产级"）：

| ID | 骨干 | cfg | 参数 [算] | 用途 |
|---|---|---|---|---|
| C1 | Transformer | `dim=16, layers=1, heads=4, ffnHidden=24, actionDim=64, boardSquares=64, stateDim=1280, auxDim=4, usePromo=true` | 4,461 | 快、坐标可读、一跑就知道哪层错 |
| C2 | MoE | 同 C1 + `experts=4, topK=2` | 6,953 | 路由/tie/归一化 |
| C3 | MLP | `hidden=128, actionDim=4096`（生产） | 710,021 | 生产口径 |
| C4 | Transformer | `dim=32, layers=2, heads=4, ffnHidden=48`（生产） | 152,997 | 生产口径 |
| C5 | MoE | C4 + `experts=4, topK=2`（生产） | 172,173 | 生产口径 |

**每个配置 8 个输入**（都要覆盖 `aux` 两种传法）：

1. 全 0（退化：CLS 恒 0、GELU 单调区）；
2. 仓库既有测试的形状 `0.01·(i%5)`（`test_rlcore_nn.cpp:80-82`）；
3. 20 平面里"某几个平面为 1、其余 0"（模拟真实棋盘编码）；
4. 单位脉冲：`feat[k]=1`，其余 0（定位"哪个平面被丢掉了"——C1 上应当只对
   `k < 13*64` 有响应，这本身就断言了 §1.4 的"只吃 13 平面"）；
5. `feat = ±3` 量级（压 GELU 饱和区，把 §2.3-1 的差异最大化 —— 这条必须用 `GeluErf`
   才能过 1e-5）；
6. `feat` 带负值随机；
7. **全 token 相同**（gate 概率完全相等 ⇒ 强制走 tie 分支，验 §4.4.4 的 tie 规则）；
8. `aux = {0.1,0.2,0.3,0.4}`（`test_rlcore_nn.cpp:83`）与 `aux = nullptr` 成对，
   并断言 `forward(feat,nullptr) == forward(feat,zeros)`（legacy 的既有契约，
   `test_rlcore_nn.cpp:112-127`）。

总计 `5 配置 × 8 输入 × 3 骨干变体` 的组合里，真正跑的是 5 配置（每个配置只属于一个骨干）。
前向 + 反向各一遍，[算] 最大的一例是 C3 的 710k 参数 × 1284 维 → 单次前向约 1.4 MFLOP，
整套 < 1 s（对比 `test_rlcore_gpu_*` 那些秒级用例）。

### 5.4 伪造检查（证明闸门真的会红）

每次改完都要**先把这几条跑成红的**，再跑成绿的：

| ID | 伪造手法 | 期望 |
|---|---|---|
| F1 | 把 `attn.q.W[0][0]` 与 `attn.k.W[0][0]` 对调后再跑 | logits 差 >> 1e-5（证明注意力权重真的参与比较） |
| F2 | **按框架顺序**（`ln1,attn,ffn,ln2`）而不是 legacy 顺序喂权重 | logits 差 >> 1e-5（证明 §3.2 的顺序表是必需的，不是摆设） |
| F3 | 去掉 `MoeFFNTopKNormalized` 的 `g/Σg` 归一 | logits 相对差 20–40%（证明归一化被覆盖） |
| F4 | 给 `gate.b` 某一位 `+1e-3` | 路由直方图或某个 token 的选中集合改变（证明路由被比较） |
| F5 | 把 `topK` 的 tie 规则改成"并列取**大**下标" | 用例 7（全 token 相同）报错（证明 tie 规则被覆盖） |
| F6 | `backwardAux` 的偏移改用 `ffn.paramCount()`（模拟 `nn_net.cpp:1063-1068` 记的那次事故） | 辅助梯度落点断言报错 |

**每条伪造都要打印**：最坏点的 (下标, legacy 值, 新值, |Δ|, 容差)，即规则 4 的格式；
只打印一个 `max|Δ|` 的闸门不合格。

### 5.5 出错时的定位法（省时间的关键）

把对比做成**逐层对齐**（不是只比 final logits）：composite 暴露
`debugCapture(name, Tensor)`（或用 `layers::Transformer` 的子对象 accessor 直接抓），
按 `embTok → +pos → cls → block0.ln1 → block0.attn → block0.xMid → block0.ln2 →
block0.ffn → … → finalNorm → pooled` 逐站比。**第一站超差的地方就是错的地方**，
不要从 logits 倒推（链深 2L+2 时倒推不出来）。

### 5.6 落点

* 新测试：`rlcore/test/test_rlcore_composite_backbone.cpp`
* `rlcore/CMakeLists.txt` 里照既有格式加两行（`add_executable` + `add_test`），
  位置放在 `test_rlcore_layer_graph` 那一块旁边：

```cmake
add_executable(test_rlcore_composite_backbone test/test_rlcore_composite_backbone.cpp)
add_test(NAME rlcore_composite_backbone COMMAND test_rlcore_composite_backbone)
```

* composite 头文件是 header-only（与 `layers/` 现有风格一致），**不需要**往
  `add_library(rlcore STATIC ...)` 里加 `.cpp`。

---

## 6. 风险与未知

按"能不能静默错"排序。

| # | 风险 | 具体表现 | 处置 |
|---|---|---|---|
| **R1** | **GELU 口径**（头号） | legacy 精确 erf（`nn_tensor.cpp:190-194`）；框架只有 tanh 近似（`unary.h:33-48`）。最大差 **4.73e-4 @ x=2.7** [算]。若直接复用 `layers::Gelu`，容差被迫放到 1e-3，整条闸门的灵敏度掉两个数量级 | **必须新增 `GeluErf`**（§4.4.1）。十几行，且能让容差回到 1e-5 |
| **R2** | **Transformer block 参数顺序** | legacy `LN1,attn,LN2,FFN` vs 框架 `LN1,attn,FFN,LN2`（`nn_net.cpp:446` vs `transformer.h:153`） | composite 自己登记参数；**不要**用 `Transformer::params()`。用 F2 伪造检查钉住 |
| **R3** | **MoE top-k 不重归一化** | 框架 `Moe`（`moe.h:408-416`）与 `TokenMoEFFN`（`token_moe.h:240-245`）都用裸 `g_i`；legacy 用 `g_i/Σg`（`nn_net.cpp:133-139`）。输出量级差 20–40%，**而且不会报任何错** | 必须自己实现（§4.4.4）；F3 伪造检查 |
| **R4** | **MoE 辅助损失梯度口径不同** | legacy 逐 token 精确（`nn_net.cpp:214-246`）；框架用批均值平均场（`moe.h:295-300` 自述 "不是精确批梯度"）。⇒ 用框架的实现会让**训练轨迹**不同，但前向完全一样 ⇒ 只在对拍梯度时才暴露 | 移植时**照 legacy 的逐 token 式子写**，不要复用 `addAuxGradient` |
| **R5** | **辅助损失"值"没地方拿** | 框架只提供 `addAuxGradient(coef)`（给梯度、不给损失值）；legacy 的 `moeAuxLoss()`（`nn_net.cpp:1031`）被 `selfplay.cpp:520` 用来填 `TrainStats.moeAuxLoss` 打印 | 新类必须同时给 `auxLoss()` |
| **R6** | **路由累加顺序** | legacy 概率降序（`nn_net.cpp:146-159`）vs `TokenMoEFFN` 专家下标升序（`token_moe.h:226-246`）⇒ 不是逐位 | 照 legacy 的顺序写；顺带把它写进注释（否则以后有人"优化"成按专家分组就悄悄变了） |
| **R7** | **MoE 辅助梯度偏移量的历史坑** | `nn_net.cpp:1063-1071` 用 `block.paramCount() − gate.paramCount()` 定位，注释记了第一版误用 `ffn.paramCount()` 导致梯度落到专家权重尾巴（`[3472..3539]` vs `[4624..4691]`）却"表面完全正常" | 新实现里改成**显式记录 gate 段的扁平区间**（构造期算好），并对 `backwardAux` 做落点断言（§5.2 最后一行、F6） |
| **R8** | **`aux` 的两条生产路径不一致** | 训练/搜索恒传 `nullptr`（`selfplay.cpp:474`、`mcts.cpp:88`）⇒ CLS 输入恒 0、MLP 的后 4 维恒 0；只有 PurePolicy 传真 aux（`nn_encode.cpp:133`）。⇒ "aux 有用吗"这个问题在生产里其实**没被验证过** | 对拍两条路都要覆盖（§5.3 用例 8）。**不要**因为"看起来是 bug"就在移植里改掉 |
| **R9** | **`iLayer` 不支持多输入** | `forward(const Tensor&)`（`layer.h:37`）；`LayerGraph::connect` 的多边在 `build()` 里只有第一条参与形状推导（`layer_graph.cpp:131`）；`EvalPlan` 没有执行器 | 三头分支与 `feat⊕aux` 都放 composite 内部；`LayerGraph` 只做"装配 + 参数摊平 + 形状推导" |
| **R10** | **框架缺"取末行 / CLS pool"层** | `layers/pool.h` 只有 Max/Avg/GlobalAvg（`pool.h:60/164/262/296/336`）；按行取只有自由函数 `linalg::selectRow`（`matops.h:139`）、`gatherRowsTo`（`select.h:168`） | composite 内部 3 行解决；不必新增层 |
| **R11** | **缺 `syncLayersFromFlat()` 的等价陷阱** | legacy 的 `load()` 必须调它（`nn_net.cpp:1288`），否则"返回 true 但前向还是旧权重"。新框架因为 `params()` 返回层内张量指针（`linear.h:52-56`）**天然没这个问题** —— 但如果移植者在某处**拷了 Tensor 而不是拷内容**（`Tensor b = layer.bias(); b = something;`），就会得到同样的静默错误 | 对拍必须包含"load legacy checkpoint → 前向 → 与 legacy 前向比"，而不只是"params 字节相等" |
| **R12** | **只吃前 13 个平面** | `kTokFeat = 13`（`nn_net.cpp:1100`）硬编码，编码器有 20 平面（`nn_encode.h:44`）。⇒ TF/MoE 看不到易位权/过路兵/将军/时钟/重复 | **原样保留**（否则与旧权重、旧曲线不可比）。但要在新代码里写成 `tokFeat` **构造参数**并加注释说明"老实现是 13 且丢弃了 13..19 平面"，别再写死 |
| **R13** | **`boardSquares` 不在权重文件里** | `fields[10]` 只有 10 项、不含 `boardSquares`（`nn_net.cpp:1233-1234`）；它只通过 `posEmb` 元素数间接体现 | 移植的 `load` 也要用同一套"10 字段 + n"校验；`boardSquares`/`tokFeat` 必须由调用方显式给同一个值 |
| **R14** | **promo 头不能丢** | `usePromoHead` 默认 true（`nn_net.h:95`），生产从不关；`paramCount` 差 516 [算] ⇒ 旧文件直接 load 失败 | 保留 promo 头；`dpromo == nullptr` 时梯度**严格 0**（`nn_net.cpp:679-689`） |
| **R15** | **三个 `maskedSoftmax` 复本** | legacy（`nn_net.cpp:1160`）、框架（`masked.h:67`）、`selfplay.cpp:487-496` 内联。三者分母口径/掩码阈值不同（§2.2 表） | 对拍时**明确"以哪个为参考"**（规则 5：探针要标明参考实现的来源）。建议以 legacy 的 `maskedSoftmax` 为参考 |
| **R16** | **`RLCORE_NO_SIMD=1` 是否也关掉 `gemm` 的 SIMD 内核 —— 未确认** | `gemm.h` 调的是 `simdops::mm_ikkj / mm_ikjk / gemv_ikkj`（`gemm.h:112`、`:156-157`、`:190`），它们在 `backends/simd/simd_ops.hpp`（本次未读）。`nn_simd.cpp:20-30` 的开关只管 `nn::dotF*` | **移植前必须确认这一点**：如果 `simdops` 不受该环境变量控制，则"关 SIMD 后注意力逐位"这一条不成立，bitwise 断言的范围要缩小到 §5.2 表左列 |
| **R17** | **无法从代码确认的量** | ①上述参数量是[算]不是跑出来的；②GELU 差异 4.73e-4 是双精度离线算的，不是二进制读数；③所有"应该能过 1e-5"的判断基于误差上界推导，**没有实测**；④`evaluate/EvalPlan` 未完整通读（只看了 `.h`）。这些都必须在第一次真实构建时用实际读数替换 | 第一轮 ctest 之后把实测数字回填本文（规则 2：带读数提交） |
| **R18** | **legacy 头注过时** | `nn_net.h:6` 说"三种骨干 MLP/SeqTransformer/MoE"，实际枚举里是 Transformer（`nn_net.h:70`）；`nn_net.h:58` 的动作维度注释有断句残留 | 本文以**代码**为准；不据此改动任何既有文件 |

---

## 7. 规模读数与工作量估算

### 7.1 本次阅读的文件（行数用 `(Get-Content).Count`，与 `read` 的行号一致）

| 文件 | 行数 |
|---|---|
| `rlcore/src/nn/legacy/nn_net.h` | 166 |
| `rlcore/src/nn/legacy/nn_net.cpp` | 1294 |
| `rlcore/src/nn/legacy/nn_layers.h` | 124 |
| `rlcore/src/nn/legacy/nn_layers.cpp` | 579 |
| `rlcore/src/nn/nn_tensor.h` / `.cpp` | 192 / 557 |
| `rlcore/src/nn/nn_simd.h` / `.cpp` | 56 / 173 |
| `rlcore/src/nn/layer_graph.h` / `.cpp` | 114 / 205 |
| `rlcore/src/layers/layer.h` | 87 |
| `rlcore/src/layers/linear.h` | 140 |
| `rlcore/src/layers/layernorm.h` | 161 |
| `rlcore/src/layers/mha.h` | 282 |
| `rlcore/src/layers/transformer.h` | 250 |
| `rlcore/src/layers/transformer_encoder.h` | 330 |
| `rlcore/src/layers/seq_transformer.h` | 338 |
| `rlcore/src/layers/moe.h` | 706 |
| `rlcore/src/layers/token_moe.h` | 455 |
| `rlcore/src/layers/activation.h` | 136 |
| `rlcore/src/layers/sequential.h` | 99 |
| `rlcore/src/layers/policy_layers.h` | 147 |
| `rlcore/src/linalg/gemm.h` | 235 |
| `rlcore/src/linalg/unary.h` | 128 |
| `rlcore/src/linalg/softmax.h` | 138 |
| `rlcore/src/linalg/masked.h` / `select.h` / `matops.h` | 183 / 249 / 174 |
| `rlcore/src/data/tensor.h` | 136 |
| `rlcore/src/evaluate/eval_plan.h` | 150 |
| `rlcore/test/test_rlcore_nn.cpp` | 235 |
| `rlcore/src/alg/selfplay.h` / `selfplay.cpp` | 186 / 645 |
| `rlcore/src/search/mcts.h` / `mcts.cpp` | 155 / 453 |
| `intlchess/src/intl_rl_player.h` / `.cpp` | 88 / 185 |
| `intlchess/src/nn_encode.h` / `.cpp` | 74 / 147 |
| `intlchess/src/intl_train_main.cpp` | 167 |
| `intlchess/src/intl_player_agents.cpp` | 378 |
| `intlchess/src/intl_chess_env.cpp` | 183 |
| **合计（约 30 个文件）** | **≈ 10,100** |

关键比例：**legacy 4 个文件 2,163 行要重写成约 900–1,200 行 composite**（去掉了手写
反向的编排样板，保留全部数值口径），加上约 600 行测试。

### 7.2 每个骨干的工作量估算

单位是人日（对**已经熟悉 rlcore `layers/`/`linalg/` 口径**的工程师；不含 review 与
接线到 `selfplay`/`mcts` 的返工）。

| 骨干 | 新代码 | 主要工作 | 估算 |
|---|---|---|---|
| **公共件**（`GeluErf` + `PolicyValueHeads` + 参数顺序表 + 对拍脚手架） | ~250 行 | GELU 两个公式、三头、扁平顺序工具 `copyByOrder` | **0.5–1 天** |
| **MLP** | ~150 行 | 拼 `feat⊕aux`、两层 + GELU、三头；无 block 编排 | **0.5 天**（最小，且能先把脚手架验证完） |
| **Transformer** | ~350 行 | token 化（含"只取 13 平面"）、posEmb、CLS、`(1,T+1,D)` 视图、pre-LN block 的参数重排、末行 pool | **1–1.5 天** |
| **MoE** | ~350 行（FFN 独立 ~250） | top-k 归一化路由 + tie/bias 语义、按概率降序累加、`auxLoss()`、逐 token `backwardAux()`、门控偏移区间 | **2–3 天**（唯一有真实数学分歧的一块，也是最容易"表面正常"的一块） |
| **对拍测试**（5 配置 × 8 输入 + 6 条伪造检查 + 逐层定位） | ~600 行 | §5 全部 | **1–1.5 天** |
| **文档回填**（把实测读数写回本文，规则 2） | — | 一轮 ctest 之后 | **0.25 天** |
| **合计** | **~1,700 行** | | **≈ 5–7 人日** |

### 7.3 建议的移植顺序（每步都是一个可提交的"重大结论"）

1. **`GeluErf` + `PolicyValueHeads` + `copyByOrder` 脚手架**
   → 验收：GELU 与 legacy `gelu()` 在 1000 个点上 `memcmp` 相同；`df` 过有限差分闸门
   （规则 4 格式打印最坏点）。
2. **MLP 骨干**（含 `feat⊕aux`）
   → 验收：C3 生产配置，`paramCount == 710021`、参数往返 `memcmp` 0 差、
   logits `rel ≤ 1e-5`、value `≤ 1e-6`、promo `≤ 1e-5`、`aux==nullptr ≡ aux==0`。
   这一步把 §3/§4.3 的顺序表**全部**验证完，代价最低。
3. **Transformer 骨干**（不带 MoE）
   → 验收：C1 + C4；外加用例 4（单位脉冲）断言"只对 `k<13*64` 有响应"，
   把 §1.4 的"丢 7 个平面"变成**可执行断言**而不是注释。
4. **MoE 路由 FFN**（`MoeFFNTopKNormalized` 前向）
   → 验收：C2 + C5 的 logits `rel ≤ 1e-5`；路由选中集合/直方图**逐个相等**；
   用例 7（全 token 相同）的 tie 顺序相等；F3（去掉归一化）必须红。
5. **MoE 辅助损失**（`auxLoss()` + `backwardAux()`）
   → 验收：`auxLoss` `|Δ| ≤ 1e-5`；辅助梯度（扁平）`rel ≤ 1e-4`；
   **落点断言**（非零只在 gate 段）+ F6。
6. **（可选，后续）接线**：让 `TrainerBase` / `NetEvaluator` 能持有新骨干
   （需要一层适配，因为它们是按 `nn::INet` 写的，`selfplay.h:150`、`mcts.h:79`）。
   **本轮不做**——先把对拍做实，接线属于另一个"重大结论"。

---

## 附：本文档没有做的事（供 review 核对）

* 没有构建、没有运行任何测试、没有产生任何二进制读数（任务约束）。
* 没有读 `rlcore/src/backends/simd/simd_ops.hpp`（`mm_ikkj/mm_ikjk/gemv_ikkj`
  的累加顺序细节 ⇒ R16 未知项）。
* 没有读 `chinesechess/` 侧的任何代码（本轮范围是 `nn/legacy` → `layers/`）。
* 参数量、GELU 差异量级均为[算]；"应该能过 1e-5"是基于误差上界的判断，未经实测。
