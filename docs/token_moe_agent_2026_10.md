# 新 agent：序列 Transformer + **token 级 MoE**（`AGENT_PPOMCTS_TOKMOE`）

**状态**：已实现并接入界面 / 工具 / 测试（2026-10 第五轮）；BC 保真度与速度读数已补测（§5）。
**设计文档**：[`token_moe_design.md`](token_moe_design.md)（§0–§10 是设计，§11 是实现状态）。
**没做的事**：**棋力（arena）读数**尚未测（§6 给出命令）；FFN 仍未走批量 GEMM ⇒ 每模拟约 2.2×
代价（§5.1，已用 `PPO_TOKMOE_SIMS` 按墙钟对齐）。

---

## 0. 一句话

把序列 Transformer 每个 block 里**共享的 FFN**（`D → dff → D`，`dff = 3D`）换成
**"每个 token 各自 top-k 路由"的 E 个小 FFN**：

```
g_t = softmax(Wg·h_t + bg)              # (E)
S_t = top-k(g_t + bias)                 # bias = 无辅助损失均衡 (不参与反向)
y_t = Σ_{i∈S_t} g_t[i] · Expert_i(h_t)   # Expert_i: D → dff → D, GELU
```

与上一支 `AGENT_PPOMCTS_SEQMLP` 的差别**只有路由粒度**：

| | 路由单位 | 路由次数 / 局面 | router 的输入 |
| --- | --- | --- | --- |
| `seq-mlp`（上一支） | 整个局面 | 1 | 90×19 = 1710 维扁平向量 |
| `tok-moe`（本文） | **每个 token（每格）** | **90** | 该 token 的隐表示（trunk 的注意力已把全局信息混进来） |

之所以 token 级不需要额外的"全局摘要适配层"：block 内的多头注意力本身就让每个 token
表示里含全局信息；上一支之所以要摘要层，是因为它把 1710 维**一次**丢给 router，扁平向量
里没有结构。**两支不要混着上**（一次只变一个变量）。

---

## 1. 结构对照（默认形态）

| 项 | 值 | 备注 |
| --- | --- | --- |
| trunk | `PPOSeqExpert` = `SeqTransformerExpert<90, 4, 2>` | 90 token × 19 维，4 头，2 个 block |
| token 宽度 `D` | 64（`seqTokDim`，0 = 用 `--expert`） | 与 seq / seqmlp 同口径 |
| 专家 FFN 宽度 `dff` | `3·D = 192` | 与共享 FFN 同口径（算力可比） |
| 专家数 `E` / 每 token 选几个 `K` | **4 / 1**（默认） | `--token-e` / `--token-k` |
| 换哪几层 | **只换最后一层 block**（默认） | `--token-blocks=last|all` |
| 均衡 | loss-free 偏置 **开**（rate 0.01）；Switch 辅助损失 **关** | `--token-aux` 打开辅助损失 |
| 权重前缀 | `weights/ppomcts_tokmoe_agent.dat_actor` / `_critic` | 权重里带 `#TOKMOE:E:K:D:dff:mask` |

**算力与代价**：K=1 时每个 token 只算 1 个专家 ⇒ **FLOPs** 与共享 FFN 同量级
（多一次 `E×D` 的门控点积，可忽略）；但**墙钟代价实测约 2.2×** —— 因为内核仍是标量点积，
没有吃到批量 GEMM（§5.1 有实测与缺口说明）。**参数**：被替换的那一层从 2 个矩阵变成
`E×` 个 + 门控 ⇒ 该层参数 ×E（E=4、只换最后一层时 actor 797,947 vs seq 1,009,772）。

---

## 2. 落到哪些文件

| 文件 | 内容 |
| --- | --- |
| `src/rl/token_moe.hpp`（新） | `TokenMoEFFN`：前向（逐 token softmax + top-k + 专家 FFN）、反向（含 softmax jacobian、专家梯度、对输入的梯度）、loss-free 偏置、辅助损失、批统计、优化器、读写 |
| `src/rl/seq_transformer.hpp` | `enableTokenMoE(E,K,lastBlockOnly)`；`moeFFN`（按 block 的 `unique_ptr`，**空 = 关闭**）；`forward`/`backward` 的 FFN 分支（含 `dH2` 缓冲）；`paramCount`/`paramBreakdown`/`write`/`read`（含 marker）/`copyTo`/`softUpdateTo`/优化器/clamp/`gradNorm2`/`scaleGrad` 的逐 block 分支 |
| `src/rl/ilayer.h` | 5 个默认空操作的虚函数：`hasTokenMoE` / `tokenMoeSetAuxCoef` / `tokenMoeFinalizeBatch` / `tokenMoeResetBatchStats` / `tokenMoeUsage` |
| `src/rl/tensor_codec.hpp` | `isMetaMarkerLine` 增加 `#TOKMOE:` 前缀白名单（负载只允许数字/冒号 ⇒ 截断/乱码行仍被拒） |
| `src/rl/ppo.h` / `ppo.cpp` | `Backbone::SeqTokenMoe`（短名 `tok-moe`）；构造参数 `tokenMoeE/K/LastOnly/AuxCoef`；`pushBackbone` 分支；`resetMoeBatchStats`/`finalizeMoeBatch` 的 token 钩子；`hasTokenMoe()` / `tokenMoeUsage()` 诊断 |
| `src/ppomcts_agent.h` / `.cpp` | 构造参数透传、`getName()`（"PPO+MCTS (AlphaZero, 序列Transformer+token级MoE)"）、自检面板一节（E/K/换了哪几层/逐专家 token 计数） |
| `src/chessboard.h` / `.cpp` | 枚举 `AGENT_PPOMCTS_TOKMOE`（**追加在末尾**）、常驻实例 `m_sfPPOMCTSTokMoe`、唯一构造点 `makePpomctsTokMoeAgent`（2d 位置编码 + E/K 一处给全）、临时前缀、权限/奖励/BC/值校准/后台训练/自检的全套 switch 接线 |
| `src/mainwindow.cpp` | 下拉框 "PPO+MCTS (seq+token级MoE)"、可存权重、全部模型自检一行 |
| `test/train_bc_main.cpp` | `--agent=ppo-tokmoe` + `--token-e/-k/-blocks/-aux`（非 tok-moe 上显式设置 ⇒ 响亮失败） |
| `test/train_ppo_main.cpp` | `--backbone=tok-moe` + 同名旋钮 |
| `test/bench_agent_arena_main.cpp` | `--backbone-ppo-a/-b=tok-moe` + **每侧** `--token-e/-k/-blocks-ppo-a|b`；标签里写 `tok=E4K1L`/`tok=E4K2A`（L=last, A=all） |
| `test/test_token_moe_main.cpp`（新） | 见 §3 |

---

## 3. 测试：`test_token_moe`（独立 ctest 目标，80 项检查）

七节，每节针对一类"看起来正常其实错了"的失败：

| 节 | 钉住的事 |
| --- | --- |
| [1] | 参数量公式；`K=E` 时每个 token 恰好选中每个专家一次、输出 == `Σ g_i·Expert_i(h)`；`K<E` 时恰好 K 个**不同**专家；`usageBatch` 合计 == `T·K` |
| [2] | **解析梯度 == 中心差分**：门控 `Wg`/`bg`、被选专家 `W1/b1/W2/b2`、对输入 `h` 的梯度（专家路 + 门控路）；未被选专家的梯度必须为 0；门控梯度必须非零（专防"专家对了、门控那半截漏了"——那种错 loss 曲线完全正常，只有路由永远不动） |
| [3] | 均衡：钉死路由后 loss-free 偏置把过载专家 b_i 压低、欠载抬高；辅助损失真的写进门控梯度且**零和**；`finalizeBatch` 合流并复位统计 |
| [4] | `withGrad=false`（worker 形态）：参数量不变、前向逐位相同、反向是空操作、优化器安全 |
| [5] | `copyTo` / `softUpdateTo`（alpha 线性插值）/ `write→read` 往返逐位一致 |
| [6] | `enableTokenMoE` 只改被点名的 block；两种配置的参数量公式；非法 E/K **响亮失败且不留半成品**；权重往返（含 marker 行）逐位一致；**三种结构错配全部被拒**（E/K 不同、无 token MoE、last vs all） |
| [7] | PPO 骨干级：`parseBackbone("tok-moe")`、`hasTokenMoe`、参数量与 seq 不同（交叉载入必被拒）、**一次 actor 前向的 token 计数增量 == SEQ_LEN**（路由真的执行）、写两次逐字节一致、`save/load` 自身成功 / 跨骨干双向被拒、**一次 BC 步后策略输出确实变了**（梯度穿过了 token MoE） |

**为什么 [7] 必须是 Net 级**：`#TOKMOE` 标记的缺陷只有在走 `Net::load` 的预校验时才会暴露；
专家级 `write/read` 的测试是"看不见"它的（这条教训在 `token_moe_design.md` §11 里记着）。

---

## 4. 怎么用

```powershell
# BC 预训练（默认 E=4 / K=1 / 只换最后一层）
train_bc --agent=ppo-tokmoe --positions=2000 --epochs=20 --save=weights/tokmoe_bc

# 与"同 trunk、不同 FFN 路由"的单变量对照：tok-moe  vs  seq
bench_agent_arena.exe --backbone-ppo-a=tok-moe --backbone-ppo-b=seq `
    --games=100 --sims=400 --paired-openings --seed-mcts-rng

# token 级路由的"更多专家/两层都换"是另外两个变量，一次只动一个
bench_agent_arena.exe --backbone-ppo-a=tok-moe --token-e-ppo-a=8 `
    --backbone-ppo-b=tok-moe --games=100 --sims=400
bench_agent_arena.exe --backbone-ppo-a=tok-moe --token-blocks-ppo-a=all `
    --backbone-ppo-b=tok-moe --games=100 --sims=400
```

界面上：下拉框选 "PPO+MCTS (seq+token级MoE)" → 自检面板里的那一节会打印 E/K、换了哪几层、
以及**逐专家累计 token 计数**（真实路由分布的第一手读数）。

---

## 5. 量级与实测（本机 Release，2026-10）

| 项 | 数值 | 来源 |
| --- | --- | --- |
| 参数量（E=4, last-only, 2d 位置编码） | actor **797,947** / critic **271,512** | 自检面板 + `PPO::actorParamCount()`；对照 seq 骨干 actor 1,009,772 |
| 被替换那一层的参数 | 共享 FFN 24,832 → token MoE 99,588（E=4） | `test_token_moe` [6] 的公式断言 |
| 每网络前向的增量代价 | **+0.97 ms/局面**（改之前 +1.61 ms） | `test_token_moe --bench`，同进程交错取最小 |
| **每模拟代价** | **769 ms/步 vs 389 ms/步（200 模拟/步 ⇒ 3.85 vs 1.95 ms/模拟，约 1.9~2.0×）** | `bench_agent_arena --mode=match --a=ppo --b=ppo --sims=200`，BC6k-2d 权重 |
| 界面模拟预算 | `PPO_TOKMOE_SIMS = 800`（按墙钟对齐：800/1600 = 0.5 ≈ 1/1.9） | `chessboard.cpp` 那个常量的长注释 |
| 启动预加载 | `[weights] PPO+MCTS (seq+token级MoE): 84 ms` | GUI 离屏启动日志 |

### 5.1 为什么是 ~1.9×（内核改造做了两轮，还差最后一截）

设计文档 §4.1 写的是"**按专家分组做批量 GEMM**（不逐 token 调 `Layer`）"。这一条分两步做：

**第一步（按专家分组）**：`buildOrder()` 把 (token, 槽位) 按专家分桶，前向/反向以专家为外层、
它的 token 为内层；内层从 `double` 改成 `float`；去掉每次前向/反向的 5~6 次临时 `vector`
分配。实测 **546 → 486 ms/步**（约 11%）。

**第二步（axpy 形式 + 转置权重缓存）**：根因不是"没分组"，而是**内层的写法**——
原来 `pre[j] = Σ_d W1[j][d]·h[d]` 是**归约**（累加器在循环里），编译器对归约的向量化很保守；
把 `W1ᵀ` 按 (d-major, j 连续) 存好后改写成 axpy：

```
for d:  xv = h[d];  for j:  pre[j] += xv * W1T[d*dff + j];     // 内层 192 个 float 连续
```

`W2` 在前向、以及反向的 `dH / dW1 / dW2 / dact` 在原生布局下本来就是 axpy，不需要转置。
缓存只在权重变了之后重建一次（优化器 / `copyTo` / `read` / `clamp` / `softUpdateTo` 各自置脏；
**外部直接写张量必须自己调 `invalidateCaches()`** —— 这个坑被 FD 测试当场抓到：漏置脏时
数值梯度整片为 0）。

| 口径（`test_token_moe --bench`，同一进程、同一批状态、交错取最小） | 共享 FFN | token MoE | 比值 |
| --- | --- | --- | --- |
| 仅前向，改之前 | 2.084 ms | 3.694 ms | 1.77× |
| 仅前向，改之后 | 2.013 ms | 2.987 ms | **1.48×** |
| 前向+反向，改之前 | 4.745 ms | 8.756 ms | 1.85× |
| 前向+反向，改之后 | 4.741 ms | 5.983 ms | **1.26×** |

每网络前向的增量从 **+1.61 ms 降到 +0.97 ms（−40%）**。而**每模拟**仍是 ~1.9~2.0×，
因为一次模拟要跑**两遍网络**（actor 的 trunk + critic 的整网）⇒ 增量翻倍（200 模拟/步：
769 vs 389 ms）。

试过再按 4 个 token 分块复用同一条 `W1T[d]`（想省权重流量）：**没有收益**
（1.48 → 1.57，噪声内），已回退，并把这条**负结果**记在代码注释里。

**还差最后一截**：距离批量 GEMM 的 0.12 ns/MAC 仍有 ~3×。要补需要显式 SIMD 的
"gather + 分块"内核（或给 `Tensor::MM` 加"按专家 gather 的行块"入口），本轮未做 ——
在"先跑通 RL 实验"之前不值得它插队。

### 5.2 BC 保真度（同 teacher / 同数据 / 同 seed / 同轮数）

`train_bc --positions=6000 --epochs=8 --depth=3`（留出 = 每 5 条抽 1 条，1198 条）：

| 骨干 | 位置编码 | 训练 CE | 训练 top-1 | **留出 CE** | **留出 top-1** |
| --- | --- | --- | --- | --- | --- |
| `tok-moe`（E=4/K=1/last） | 2d | 2.1160 | 39.57% | **2.7005** | **34.39%** |
| `tok-moe`（同上） | 1d | 2.1172 | 39.59% | 2.7139 | 34.56% |
| `seq`（现役 MoE 专家骨干） | 2d | 2.0848 | 39.21% | **2.4686** | **34.89%** |
| `seq`（同上） | 1d | 2.0959 | 39.34% | 2.3792 | 35.89% |

**读法**（同一位置编码下对比，即 2d 对 2d、1d 对 1d）：训练 CE 两者几乎相同
（2.116 vs 2.085），但留出 CE 差 **+0.23 nats**（2.70 vs 2.47）、top-1 差 −0.5 个点
⇒ **token 级路由没有带来泛化收益，略差**，与设计文档 §9 的预期（"中性到略差"）一致。
注意对照臂 `seq` 的结构是 `SparseMoE<PPOSeqExpert, 4, 1>`（4 个完整 seq trunk、每局面选 1 个），
所以这是"每格路由 vs 每局面路由"的对照，而不是"有路由 vs 无路由"。

⚠ 这是**一对**同 seed 的读数（每档 n=1198 条留出样本），不是多种子统计；
棋力结论必须看 §6 的 arena。

---

## 6. 读数：已测的与还差的

### 6.0 与 MCTS 对弈优化（2026-10）

**两段式做的**（顺序见 §6.0.3 的教训）：

* **第一段（rl1~rl4）**：在**旧内核**（每前向 +1.61 ms）上直接做 RL，四档加预算，**全部退化**。
  这一段的价值是**把根因定位清楚**（下面 §6.0.2），而不是拿到更好的模型。
* **第二段（rl5）**：先按 §5.1 把 FFN 内核改成 axpy + 转置缓存（每前向增量 −40%），
  再按"≥800 模拟/手 + lr 2e-4 + entropy 0"重跑。结果见 §6.0.4。

**设置**：从 BC6k-2d 出发，用 `train_ppo --backbone=tok-moe` 与 **MCTS-800** 对弈
（`--opponents=mixed --mcts-share=1.0`，对手的手不进样本）；
评估一律用**同一协议**（20 局、配对开局、A 侧 200 模拟、seed=41）。

| 臂 | 训练配置 | 优化器步 | 留出 CE | 留出 top-1 | 策略熵 | **对 MCTS 得分率** |
| --- | --- | --- | --- | --- | --- | --- |
| **BC6k（基线）** | — | — | **2.7005** | **34.39%** | 1.96 | **62.5%**（6-1-13，[40.9, 80.0]） |
| rl1 | 200 sims，lr 1e-3，learn/ep 2，16 局 | 30 | 2.7645 | 32.72% | 2.44 | 未评（先做门禁） |
| rl2 | 200 sims，lr 1e-3，learn/ep 10，24 局 | 230 | 3.2769 | 24.29% | 3.10 | **40.0%**（1-5-14，[21.9, 61.3]） |
| rl3 | 200 sims，lr 2e-4，**entropy=0**，24 局 | 92 | 3.1295 | 30.05% | 2.94 | 未评 |
| rl4 | **400 sims**，lr 2e-4，entropy=0，40 局 | 156 | 2.8563 | 32.47% | 2.40 | **42.5%**（2-5-13，[23.8, 63.6]） |
| **rl5** | **800 sims**，lr 2e-4，entropy=0，40 局（**新内核**） | 234 | **2.6945** | **34.56%** | 2.05 | **25.0%**（1-11-8，[11.2, 46.9]）**decisive** |
| BC-d4 | 更深 teacher（AB depth 4），6000 局 | — | 2.7272 | 29.30% | 2.06 | **52.5%**（6-5-9，[32.0, 72.1]） |

#### 6.0.1 结论：**没有任何一档优于 BC6k；rl5 甚至以"保真度更好"反证了 BC 保真度≠棋力**

* rl1~rl4（旧内核）：BC 保真度被拉平（熵 1.96→3.10），棋力 62.5% → 40.0% / 42.5%。
* **rl5（新内核 + 800 模拟 + lr 2e-4 + entropy 0）**：门禁**首次通过** —— 留出 CE 2.6945
  （≤ 基线）、top-1 34.56%（≥ 基线）、熵 2.05（没被拉平）；但 arena **25.0%，decisive 退化**。
  这直接说明：**"BC 保真度（模仿 depth-3 AB）"不是"能赢 MCTS"的代理指标**，
  自我对弈的目标把策略推向"自己 800 模拟的访问分布"，而那个分布与真正能赢 MCTS 的
  走法不是同一个东西。
* **混搭消融（关键归因，20 局同协议）**：rl5 的 actor + BC6k 的 critic = **40.0%**（3-7-10）；
  BC6k 的 actor + rl5 的 critic = **47.5%**（5-6-9）⇒ **actor 与 critic 都变差了**
  （相对 62.5% 分别 −22.5 / −15 点），不是单一一半的锅。叶子估值用的是 critic，
  所以"以为只训了策略"其实是两半一起漂。
* **deep-teacher BC（depth 4）**：@ 6000 局 / 8 epoch 下 52.5% < 62.5%。teacher 更强，
  但它的着法分布更难模仿（top-1 29.3% vs 34.4%），等预算下没有收益。
  要它见效得加数据/加轮数（本轮没做，成本已量出来：depth 4 = **176 ms/局面**，
  6000 局标注 1055 s）。

**生产权重始终是 BC6k**（`weights/ppomcts_tokmoe_agent.dat_*`，这些臂从未覆盖它）。

#### 6.0.2 根因（有对照，不是猜）

1. **模拟数决定目标质量**：200 模拟的根部访问分布几乎是均匀的（中局约 40 个合法着法，
   每个孩子 3~5 次，贴着本仓库记过的"**每孩子一次**地板"）。用它当策略目标 = 训练"均匀分布"。
   把预算提到 400（rl4）让 CE 从 3.13 回到 2.86、800（rl5）保住 2.69 —— 方向都对，
   **但保真度回来了，棋力没回来**（见 §6.0.1）。
2. **不是熵正则造成的**：`--entropy` 降到 0（rl3）后熵仍然 2.94 ⇒ 元凶是目标分布。
3. **lr 的刻度坑**：`Optimize::RMSProp(..., clipGrad=true)` 是把**每个权重张量**的梯度归一化到
   单位范数（不是裁剪），所以每步每坐标都走 ~lr；1e-3 × 几百步足以抹掉 BC 的锐度，
   2e-4 明显更稳（rl5 熵 2.05）。
4. **1.9× 的搜索代价让"同一份墙钟"缩水一半**：这就是先把内核修好的理由。修完之后
   同样 80 分钟能跑 800 模拟/手（之前只能 200~400）。
5. **20 局评估的分辨力只有 ±20 点**：rl5 的 25% 是 decisive（区间上限 46.9% < 50%），
   但 40.0 / 42.5 / 47.5 / 52.5 这几个都落在 inconclusive 里 —— **下一次必须 ≥200 局/臂**。

#### 6.0.3 现在的正确顺序（已执行到第 3 步，结论是"停在这里、回 BC"）

1. ✅ **先把 FFN 内核改好**（§5.1）：每前向增量 +1.61 → **+0.97 ms**（−40%），
   于是同一份墙钟从 200~400 模拟/手 提到 **800**。
2. ✅ **再按 ≥800 模拟/手 + lr 2e-4 + entropy 0 重跑 RL**：门禁通过，但棋力 decisive 退化
   （25.0%），且混搭消融显示 actor/critic 双双变差。
3. ✅ **深 teacher 的 BC（depth 4）**：52.5%，等预算下无收益（成本已量出来）。
4. ⛔ **结论：在这个数据/算力规模上，RL 微调与"更深 teacher"都不如 depth-3 BC6k**。
   生产权重保持 BC6k。要继续优化，需要**换问题**而不是加预算：
   * 评估先提到 200+ 局/臂（20 局分辨不出 ±20 点以内的差别）；
   * RL 需要**冻结 critic**（或给 critic 极低 lr / 加锚定），否则叶子估值一起漂；
   * 目标换成**蒸馏 MCTS-800 的访问分布**（teacher = 搜索本身，而不是自己的自我对弈），
     `bcrun` 目前只有 AB teacher，需要新增一个 teacher 口径；
   * 或者干脆回到 BC：加数据（12k~30k 局）+ 更多 epoch，depth 3 的 teacher
     已经被证明是本任务上最划算的监督信号。

**四档实验的确切命令**（可直接复现；评估一律 20 局 / 配对开局 / A 侧 200 模拟 / seed=41）：

```powershell
# rl1: 200 sims, lr 1e-3, learn/ep 2, 16 局
train_ppo --backbone=tok-moe --pos=2d --games=16 --sims=200 --learn-per-episode=2 ^
  --opponents=mixed --mcts-share=1.0 --opponent-mcts-sims=800 ^
  --load=weights/ppomcts_tokmoe_agent.dat --save=weights/tokmoe_rl_mcts
# rl2 = rl1 的权重上继续 + learn/ep 10, 24 局
train_ppo --backbone=tok-moe --pos=2d --games=24 --sims=200 --learn-per-episode=10 ^
  --opponents=mixed --mcts-share=1.0 --opponent-mcts-sims=800 ^
  --load=weights/tokmoe_rl_mcts --save=weights/tokmoe_rl_mcts2
# rl3: 降 lr + 关熵正则
train_ppo --backbone=tok-moe --pos=2d --games=24 --sims=200 --learn-per-episode=4 ^
  --lr=0.0002 --entropy=0 --opponents=mixed --mcts-share=1.0 --opponent-mcts-sims=800 ^
  --load=weights/ppomcts_tokmoe_agent.dat --save=weights/tokmoe_rl_mcts3
# rl4: 模拟数抬到 400 (过"每孩子一次"地板)
train_ppo --backbone=tok-moe --pos=2d --games=40 --sims=400 --learn-per-episode=4 ^
  --lr=0.0002 --entropy=0 --opponents=mixed --mcts-share=1.0 --opponent-mcts-sims=800 ^
  --load=weights/ppomcts_tokmoe_agent.dat --save=weights/tokmoe_rl_mcts4
# rl5: 新内核 + 800 sims + lr 2e-4 + entropy 0 (本轮门禁首次通过的那一档)
train_ppo --backbone=tok-moe --pos=2d --games=40 --sims=800 --learn-per-episode=6 ^
  --lr=0.0002 --entropy=0 --opponents=mixed --mcts-share=1.0 --opponent-mcts-sims=800 ^
  --load=weights/ppomcts_tokmoe_agent.dat --save=weights/tokmoe_rl5
# 深 teacher 的 BC (depth 4; 标注 176 ms/局面 ⇒ 6000 局约 18 分钟)
train_bc --agent=ppo-tokmoe --pos=2d --depth=4 --positions=6000 --epochs=8 ^
  --save=weights/tokmoe_bc6k_d4
# 门禁: 只看 BC 留出 CE (便宜, 2 分钟) —— rl1~rl4 都靠它提前判死, rl5 是第一个通过的
train_bc --agent=ppo-tokmoe --pos=2d --positions=6000 --epochs=0 --load=weights/tokmoe_rl5
# 评估 (20 局只有 ±20 点分辨力; 改结论请上 200 局)
bench_agent_arena --mode=match --a=ppo --b=mcts --backbone-ppo-a=tok-moe --pos-ppo-a=2d ^
  --load-a=<weights> --games=20 --sims=200 --paired-openings --seed=41
# 混搭归因 (actor/critic 分别换成 BC6k 的那一半, 直接拷文件即可)
Copy-Item weights/tokmoe_rl5_actor weights/mix_actor -Force          # 或 production 的 actor
Copy-Item weights/ppomcts_tokmoe_agent.dat_critic weights/mix_critic -Force
```

### 6.1 已测（2026-10，见 §5）

* **BC 保真度**（同 teacher / 同数据 / 同 seed / 同轮数，2d 对 2d）：tok-moe 留出 CE
  **2.7005** / top-1 **34.39%** vs seq 的 2.4686 / 34.89% ⇒ **略差**（+0.23 nats、−0.5 点）。
* **对 MCTS-800 的棋力**（同协议 20 局、配对开局、A 侧 200 模拟、seed=41）：
  BC6k **62.5%**；tok-moe 对 seq 头对头 47.5%（[27.9, 68.0]，inconclusive）。
* **"优化"的全部结果**见 §6.0：RL 五档 + deep-teacher BC 都没有超过 62.5%。
* **速度**：每前向 1.48×（+0.97 ms）、每模拟 1.9×（§5.1）。

### 6.2 还差的（要变结论必须做）

1. **评估局数**：20 局的分辨力是 ±20 点。**任何"提升/退化"的判断在 200 局之前都只是方向。**
2. **路由纯度 / 专家×平面热图**：目前自检面板只给"逐专家累计 token 计数"总量。
   设计文档 §6.10 的"专家 × 平面"热图工具**还没有** —— 那才是回答"专家到底学到了什么分工"
   的读数 (只有总量时, 4 个专家各 25% 与"真的分工"看起来一样)。
3. **同 FLOPs 的纯 seq 对照**：现在的对照臂 `seq` 是"4 个 seq trunk 的棋盘级 MoE"。
   要单独量"token 路由 vs 无路由"，需要一个"单 trunk、共享 FFN"的 PPO 骨干
   （本仓库目前没有这个枚举；`Backbone::SeqTokenMoe` + E=1 仍走 token 路径）。
4. **批量 GEMM 内核**（§5.1）：补上之后同一命令的每模拟代价应回到 ~1.0×。

---

## 7. 已知边界与坑（都写进了代码注释）

1. **默认关闭时逐位不变**：`moeFFN` 为空即走原共享 FFN 路径，参数量/权重/读数与改动前
   完全一致（既有 `test_transformer` / `test_seqmlp` / `test_ppo_backbone` 是这条的守卫）。
2. **权重不通用**：`#TOKMOE` 标记 + 参数量双守卫；seq / seqmlp 的权重载进 tok-moe 会
   **响亮失败**，反之亦然（`test_token_moe` [6][7] 断言了三个方向）。
3. **dropout 的反向不能就地乘 `dCUR`**（那条缓冲同时承载残差恒等路的梯度）——
   已改成先算 `dF = dCUR ⊙ maskF` 到临时缓冲。
4. **`unique_ptr` 数组不能用 `assign(n, nullptr)`**（不可拷贝），用 `clear()` + `resize()`。
5. **面板口径**：MoE 负载面板对 tok-moe 报的是**token 级** E/K 与计数（一个 token 给
   k 个专家各 +1），且没有训练/推理侧拆分（`splitReady=false`）——这两条口径差异在
   `aiThinkForAgent` 的 `moeDiagnostics` 分支里有注释，别把两者当成同一种读数。
6. **每模拟 2.2×**：FFN 仍是标量点积（分组做了、GEMM 没做），见 §5.1；界面因此用
   `PPO_TOKMOE_SIMS = 700` 而不是 1600。**别把界面预算当成"同预算"证据**。
7. **位置编码必须与权重一致**：GUI 的构造点用 2d（`applyPpomctsPosMode`），
   所以 BC 也要 `--pos=2d` 训练 —— 用默认 1d 训出来的权重会在启动预加载时因
   参数量差 4544（= 90×64 − 19×64）被拒绝。本轮就踩了一次（已重训成 2d）。
8. **`copyTo` 的跨结构静默半复制**：`TokenMoEFFN::copyTo` 在 E/D/dff 不符时直接返回，
   于是"复制过去了但 MoE 那部分没动"会静默发生；`SeqTransformerExpert::copyTo` 现在会
   对此打印一行 stderr 警告（权重往返那条路本来有结构指纹兜底，这条路没有）。
9. **BC 期间也会走批边界**：`bcrun.hpp` 每个批前调 `finalizeMoeBatch()`，所以 token 级
   均衡在 BC 里同样生效（`train_bc` 的报告里有一行说明）。
10. **界面的呼吸灯（MoE 实时路由）曾经完全不亮**（用户 2026-10 报告："这个模型的 MOE
    负载没有呼吸显示"）。根因：界面只认 `ISparseMoE::routeProbe()`，而 tok-moe 骨干**没有**
    棋盘级 `SparseMoE` 层 ⇒ 那一支永远返回 nullptr ⇒ 一帧都不画。修法是把
    `MoERouteProbe` 从 `sparse_moe.hpp` 抽到独立头 `rl/moe_route_probe.hpp`（token_moe.hpp
    不能包含 sparse_moe.hpp），再把接线补齐成**三处**：
    `TokenMoEFFN::publishProbe()` → `SeqTransformerExpert::tokenMoeRouteProbe()`（iLayer 新增
    虚函数）→ `PPO::tokenMoeRouteProbe()` → `PPOMCTSAgent::moeRouteProbe()` 的兜底分支 →
    `ChessBoard::getMoeLoad(AGENT_PPOMCTS_TOKMOE)` 里的 `m_liveMoeProbe.store(...)`。
    ⚠ **读数口径与棋盘级 MoE 不同**：`w[k]` 是"这一帧该专家分到的**负载份额**"
    （Σ_t g_t[i] / (T·K)），而不是某一次 top-k 的门控概率；并且 token 级路由通常让
    **E 个专家同时亮**（每格各选），这与棋盘级 MoE"一帧只挑 1~2 个"的观感不同，属正常。
    守卫：`test_token_moe` [7] 断言探针非空、可读、`experts == E`、份额之和 == 1、热度 > 0
    （这条断言直接对着"灯亮不亮"）。
    ⚠ 界面上的"呼吸高亮"勾选框**默认关**（`applyMoeHighlight`），关着时连 15 Hz 取数
    定时器都是停的 —— 排查"灯不亮"时先确认这一项。
