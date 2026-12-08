# 新 agent：序列 Transformer + **token 级 MoE**（`AGENT_PPOMCTS_TOKMOE`）

**状态**：已实现并接入界面 / 工具 / 测试（2026-10 第五轮）；BC 保真度与速度读数已补测（§5）；
[2026-10 第五轮 · 性能之三] FFN 已换成**按专家 gather + 批量 GEMM**，每模拟代价从 seq 的
**1.9×** 降到 **1.15×**（§5.3），界面预算随之提到 1400；[诊断] 补上了"专家 × 格子"路由
热图与路由纯度（§6.3）；[棋力] 做了三件实验（加数据 / 冻结 critic / MCTS teacher，§6.4）——
**200 局头对头的结论是"三支臂都与 BC6k 打平（inconclusive）"**，并顺手抓出两个真事故
（`train_ppo` 的 `--lr` 从未生效、`freeze` 只设 `lr=0` 还不够）。
**设计文档**：[`../../rlcore/docs/token_moe_design.md`](token_moe_design.md)（§0–§10 是设计，§11 是实现状态）。
**没做的事**：**对 MCTS/AB 这类外部基线的每臂 ≥200 局评估**（§6.4 做的是 200 局**头对头**
—— 对手是生产 BC6k 自己；对 MCTS-800 的那一条 62.5% 仍是上一轮的 20 局读数）。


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
（多一次 `E×D` 的门控点积，可忽略）。**实测每前向 0.95×、每模拟 1.15×**（[2026-10 第五轮 ·
性能之三] 改成"按专家 gather + 批量 GEMM"之后；之前是 1.50× / 1.9×，见 §5.3）。
**参数**：被替换的那一层从 2 个矩阵变成 `E×` 个 + 门控 ⇒ 该层参数 ×E
（E=4、只换最后一层时 actor 797,947 vs seq 1,009,772）。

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

## 3. 测试：`test_token_moe`（独立 ctest 目标，98 项检查）

九节，每节针对一类"看起来正常其实错了"的失败：

| 节 | 钉住的事 |
| --- | --- |
| [1] | 参数量公式；`K=E` 时每个 token 恰好选中每个专家一次、输出 == `Σ g_i·Expert_i(h)`；`K<E` 时恰好 K 个**不同**专家；`usageBatch` 合计 == `T·K` |
| [2] | **解析梯度 == 中心差分**：门控 `Wg`/`bg`、被选专家 `W1/b1/W2/b2`、对输入 `h` 的梯度（专家路 + 门控路）；未被选专家的梯度必须为 0；门控梯度必须非零（专防"专家对了、门控那半截漏了"——那种错 loss 曲线完全正常，只有路由永远不动） |
| [3] | 均衡：钉死路由后 loss-free 偏置把过载专家 b_i 压低、欠载抬高；辅助损失真的写进门控梯度且**零和**；`finalizeBatch` 合流并复位统计 |
| [4] | `withGrad=false`（worker 形态）：参数量不变、前向逐位相同、反向是空操作、优化器安全 |
| [5] | `copyTo` / `softUpdateTo`（alpha 线性插值）/ `write→read` 往返逐位一致 |
| [6] | `enableTokenMoE` 只改被点名的 block；两种配置的参数量公式；非法 E/K **响亮失败且不留半成品**；权重往返（含 marker 行）逐位一致；**三种结构错配全部被拒**（E/K 不同、无 token MoE、last vs all） |
| [7] | PPO 骨干级：`parseBackbone("tok-moe")`、`hasTokenMoe`、参数量与 seq 不同（交叉载入必被拒）、**一次 actor 前向的 token 计数增量 == SEQ_LEN**（路由真的执行）、写两次逐字节一致、`save/load` 自身成功 / 跨骨干双向被拒、**一次 BC 步后策略输出确实变了**（梯度穿过了 token MoE） |
| [8] | `--bench` 代价基准（§5.3 的读数来源） |
| [9] | **批量 GEMM == 逐 token axpy**（[2026-10 第五轮 · 性能之三]）：大配置下用 `gemmFwdCount` 断言"真的走了 GEMM"（防"测了半天其实在测兜底"）；前向 / 反向（dH + 全部参数梯度）相对差 ≤ 1e-5（实测 6e-8 / 5e-8）；并在 GEMM 路径上重做一组中心差分（[2] 的小配置 m=4 走的是兜底，那半边 FD 从来没覆盖过 GEMM） |
| [10] | **诊断读数**：`cellUsage` 长度 == T*E、合计 == T*K*帧数；钉死路由时纯度 == 1、`dominantExpertAt` 读回被钉死的专家；随机路由时纯度落在 [1/E, 1]（下界是数学性质）；`resetCellUsage` 之后回到 -1 |

**为什么 [7] 必须是 Net 级**：`#TOKMOE` 标记的缺陷只有在走 `Net::load` 的预校验时才会暴露；
专家级 `write/read` 的测试是"看不见"它的（这条教训在 `token_moe_design.md` §11 里记着）。
**为什么 [9] 必须存在**：换内核是最容易"看起来一样、其实换了语义"的一类改动 —— 小尺寸
测试全部走标量兜底，于是"梯度仍然对"这件事对 GEMM 那条路**零证据**。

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

**[2026-10 第五轮 · 优化] 三条新的实验入口**（本轮读数见 §6.3 / §6.4）：

```powershell
# ① 每条命令末尾都会打印"专家 x 格子"热图与路由纯度 (BC 的前向足够多才有意义)
train_bc --agent=ppo-tokmoe --pos=2d --depth=3 --positions=6000 --epochs=8 --save=weights/tokmoe_bc6k

# ①b 对照臂: 单 trunk + 共享 FFN, 无任何路由 (路由 vs 不路由的单变量对照; 见 §6.5)
train_bc --agent=ppo-seqplain --pos=2d --depth=3 --positions=6000 --epochs=8 --save=weights/seqplain_bc6k
bench_agent_arena --mode=match --a=ppo --b=ppo --backbone-ppo-a=seq-plain --backbone-ppo-b=tok-moe `
  --pos-ppo-a=2d --pos-ppo-b=2d --load-a=weights/seqplain_bc6k --load-b=weights/ppomcts_tokmoe_agent.dat `
  --games=200 --sims=200 --paired-openings --seed=41

# ①c 加路由容量 (E/K 与"换哪几层"两臂; 判据同样是留出 CE)
train_bc --agent=ppo-tokmoe --pos=2d --depth=3 --positions=6000 --epochs=8 --token-e=8 --token-k=2 ...
train_bc --agent=ppo-tokmoe --pos=2d --depth=3 --positions=6000 --epochs=8 --token-blocks=all ...

# ② RL 微调时**冻结 critic** (只动策略; 针对"actor/critic 双双变差"那条读数)
train_ppo --backbone=tok-moe --pos=2d --games=24 --sims=800 --learn-per-episode=6 `
  --lr=0.0002 --entropy=0 --opponents=mixed --mcts-share=1.0 --opponent-mcts-sims=800 `
  --freeze-critic=1 --load=weights/ppomcts_tokmoe_agent.dat --save=weights/tokmoe_rl_frozen

# ③ teacher 换成纯 MCTS 的根访问分布 (π ∝ N), 与"同数据量的 AB 老师"对照才有意义
train_bc --agent=ppo-tokmoe --pos=2d --teacher-sims=800 --positions=600 --epochs=8 `
  --save=weights/tokmoe_bc_mcts800
train_bc --agent=ppo-tokmoe --pos=2d --depth=3          --positions=600 --epochs=8 `
  --save=weights/tokmoe_bc_ab600

# ④ [2026-10 第五轮 · 下一步实验] **评估协议**: `--temp=F` (默认 0 = argmax)
#    200 局配对里 69~77% 是和棋, 分辨力被吃掉; temp>0 让双方从访问分布抽样
#    (两边同参数 ⇒ A/B 仍公平), `--plies=` 同时抬高每局上限, 否则会改成"手数上限判和"。
bench_agent_arena --mode=match --a=ppo --b=ppo ... --games=200 --sims=200 `
  --paired-openings --plies=160 --temp=0.6 --seed=41
```

界面上：下拉框选 "PPO+MCTS (seq+token级MoE)" → 自检面板里的那一节会打印 E/K、换了哪几层、
以及**逐专家累计 token 计数**（真实路由分布的第一手读数）。

---

## 5. 量级与实测（本机 Release，2026-10）

| 项 | 数值 | 来源 |
| --- | --- | --- |
| 参数量（E=4, last-only, 2d 位置编码） | actor **797,947** / critic **271,512** | 自检面板 + `PPO::actorParamCount()`；对照 seq 骨干 actor 1,009,772 |
| 被替换那一层的参数 | 共享 FFN 24,832 → token MoE 99,588（E=4） | `test_token_moe` [6] 的公式断言 |
| **每网络前向**（整网，90 token / D=64） | **1.946 ms vs 2.054 ms ⇒ 0.95×**（改成批量 GEMM 之前是 3.059 vs 2.037 = 1.50×） | `test_token_moe --bench`，同进程交错取最小 |
| **每网络前向+反向** | **4.866 ms vs 5.110 ms ⇒ 0.95×**（之前 6.228 vs 5.093 = 1.22×） | 同上 |
| **每模拟代价** | **477 ms/步 vs 415 ms/步（200 模拟/步 ⇒ 2.39 vs 2.07 ms/模拟，1.15×）**（之前 769 vs 389 ⇒ 3.85 vs 1.95，1.9×） | `bench_agent_arena --mode=match --a=ppo --b=ppo --sims=200`，各自的生产权重 |
| 界面模拟预算 | `PPO_TOKMOE_SIMS = 1400`（按墙钟对齐：1400/1600 = 0.875 ≈ 1/1.15） | `chessboard.cpp` 那个常量的长注释 |
| 启动预加载 | `[weights] PPO+MCTS (seq+token级MoE): 84 ms` | GUI 离屏启动日志 |

> 读这两行"0.95×"时注意：它**不是**"token MoE 比共享 FFN 便宜"，而是"token MoE 的 FFN 这一段
> 换算成整网墙钟后，与它替换掉的共享 FFN 那一支**打平**"（两者 FLOPs 本就相同）。真正的结论是
> **"路由没有为它付出可测的代价"** —— 而这正是设计文档 §5 里"K=1 时算力持平"那条账要的。

### 5.3 批量 GEMM 内核（[2026-10 第五轮 · 性能之三]，1.9× → 1.15× 的全部原因）

设计文档 §4.1 写的是"**按专家分组做批量 GEMM**（不逐 token 调 `Layer`）"。前两轮只做到了
"按专家分组 + axpy 形式"（§5.1 的历史记录），最后一截这次补上：

**做什么**：每个专家先把属于它的 m 个 token **gather** 成连续的 (m×D) 段，再一次性算
`(m×D)·(D×dff)`（前向的 pre/out）与反向的四个矩阵乘（`dW2 = dOutᵀ·act`、
`dact = W2ᵀ·dOut`、`dW1 = dpreᵀ·X`、`dH = W1ᵀ·dpre`），全部走 `simdops::mm_*`（AVX2）。
m < 一个向量宽（8）或内核以其它理由拒接时**逐 token 退回 axpy 兜底**（兜底路径的算术顺序
与改动前逐位相同 ⇒ 小尺寸测试一位都不变）。

| 口径（`test_token_moe --bench`，同进程交错取最小） | 共享 FFN | token MoE | 比值 |
| --- | --- | --- | --- |
| 仅前向，axpy（第五轮之前） | 2.037 ms | 3.059 ms | 1.50× |
| 仅前向，**批量 GEMM** | 2.054 ms | **1.946 ms** | **0.95×** |
| 前向+反向，axpy | 5.093 ms | 6.228 ms | 1.22× |
| 前向+反向，**批量 GEMM** | 5.110 ms | **4.866 ms** | **0.95×** |

**为什么快这么多（不是玄学）**：axpy 版对**每个** token 都要把该专家的权重（48 KB）整个读
一遍（22 个 token ⇒ 22 遍，全在 L1/L2 之间抖动）；GEMM 版对 (22×64)·(64×192) 只读一遍权重，
而且内层是连续 192 个 float 的批量乘加。实测**每模拟**从 1.9× 降到 **1.15×**（200 模拟/步的
成对读数：477 vs 415 ms/步）。

**正确性怎么保证**（换内核最容易"看起来一样、其实换了语义"）：
* 求和顺序变了 ⇒ 数值**不逐位相同**，所以 `test_token_moe` 的 [9] 节用**同一个对象、同一份
  权重、两套内核**做 A/B：前向相对差 **5.96e-08**、反向（dH + 全部参数梯度）**5.22e-08**；
* [2] 的小配置（每专家 m=4）走的是兜底，所以 [9] 另外在 **GEMM 路径上重做了一组中心差分**
  （expert W1/W2/门控，max_rel 2e-6）——"梯度仍然对"这件事必须对 GEMM 那条路有自己的证据；
* `gemmFwdCount` / `scalarFwdCount` 两个诊断计数断言"大配置真的走了 GEMM"（否则"测了半天
  其实在测兜底"这种假通过查不出来）。

**BC 门禁（同 teacher / 同数据 / 同 seed / 同轮数）**：`train_bc --agent=ppo-tokmoe --pos=2d
--positions=6000 --epochs=8 --depth=3` 在新内核下留出 CE **2.6512** / top-1 **34.56%** /
熵 1.9758（旧内核那一轮是 2.7005 / 34.39% / 1.96）。差 0.05 nats **不是**内核造成的（内核只
改求和顺序，相对差 6e-8），而是两次运行的数据/批次流的正常漂移 —— 结论是**门禁没有回退**。


### 5.1 历史：为什么当时是 ~1.9×（内核改造的前两轮，保留下来作为对照）

> 这一节是**改动前的记录**（axpy 形式 + 转置权重缓存那一轮），现在的结果见 §5.3。
> 保留它的理由：那一轮的两张表是"最后那一截（批量 GEMM）到底值多少"的对照组。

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

**当时还差最后一截**（距离批量 GEMM 的 0.12 ns/MAC 仍有 ~3×）：需要显式的
"gather + 批量 GEMM"内核。**这一截在 [2026-10 第五轮 · 性能之三] 已经补上** —— 见 §5.3
（每模拟 1.9× → 1.15×，每前向 1.50× → 0.95×）。

### 5.2 BC 保真度（同 teacher / 同数据 / 同 seed / 同轮数）

`train_bc --positions=6000 --epochs=8 --depth=3`（留出 = 每 5 条抽 1 条，1198 条）：

| 骨干 | 位置编码 | 训练 CE | 训练 top-1 | **留出 CE** | **留出 top-1** |
| --- | --- | --- | --- | --- | --- |
| `tok-moe`（E=4/K=1/last，**批量 GEMM 内核**） | 2d | 2.1120 | 39.59% | **2.6512** | **34.56%** |
| `tok-moe`（E=4/K=1/last，axpy 内核） | 2d | 2.1160 | 39.57% | **2.7005** | **34.39%** |
| `tok-moe`（同上，axpy 内核） | 1d | 2.1172 | 39.59% | 2.7139 | 34.56% |
| `seq`（现役 MoE 专家骨干） | 2d | 2.0848 | 39.21% | **2.4686** | **34.89%** |
| `seq`（同上） | 1d | 2.0959 | 39.34% | 2.3792 | 35.89% |

**读法**（同一位置编码下对比，即 2d 对 2d、1d 对 1d）：训练 CE 两者几乎相同
（2.116 vs 2.085），但留出 CE 差 **+0.23 nats**（2.70 vs 2.47）、top-1 差 −0.5 个点
⇒ **token 级路由没有带来泛化收益，略差**，与设计文档 §9 的预期（"中性到略差"）一致。
注意对照臂 `seq` 的结构是 `SparseMoE<PPOSeqExpert, 4, 1>`（4 个完整 seq trunk、每局面选 1 个），
所以这是"每格路由 vs 每局面路由"的对照，而不是"有路由 vs 无路由"。

**换内核不改变这条结论**：新内核那一行（2.6512 / 34.56%）与 axpy 那一行（2.7005 / 34.39%）差
0.05 nats，而内核只改求和顺序（相对差 6e-8，见 §5.3）⇒ 这个差是两次运行的数据/批次流的漂移，
不是"内核让模型变好了"。它仍然**没有追上** `seq` 的 2.4686。

⚠ 这些是**单次**读数（每档 n=1198 条留出样本），不是多种子统计；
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

> **[2026-10 第五轮] 对上面这一节的两处更正**（必须与本节一起读）：
> 1. **表里那些 `lr 2e-4` 是不生效的**：`train_ppo` 当时**没有 `--lr` 开关**，rl3/rl4/rl5
>    实际全部跑在类默认 **1e-3** 上（§6.4 ③ 的注）。"lr 2e-4 更稳"那条解释**没有被验证过**。
> 2. **"rl5 = 25.0% decisive 退化"是 20 局 + 对 MCTS 的读数，不重复**：同一份 rl5 权重在
>    **200 局头对头**（对 BC6k、双方 200 模拟）读出 **50.5%**（27-25-148，[43.6, 57.4]）——
>    与 BC6k **打平**。20 局的 ±20 点分辨力把"打平"读成了"崩盘"（§6.4 ③ 的表）。
>    所以本节的标题句应当读成："**没有任何一档显著优于 BC6k**"，而不是"rl5 退化了"。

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

   > **[2026-10 第五轮] 上面四条已经全部做过一遍**，读数在 §6.4：加数据（CE 2.65→2.48，
   > 但 200 局只有 **50.5%**）、冻结 critic（rl5 的 25% → 200 局 **48.8%**；不冻结的 rl5 是
   > **50.5%**）、MCTS teacher（目标近乎均匀，top-1 5.00%）、评估局数（**200 局**，仍然
   > inconclusive）。**四条加起来是同一个结论：这支 agent 的瓶颈不在骨干、不在容量、也不在
   > CE，而在"用 CE 与自对弈目标都换不到胜率"这件事本身。** 下一步该做的是换评估协议
   > （更能分胜负的开局 / 数千局，现在七成是和棋）或换监督信号来源（更深的 AB teacher +
   > 更多数据），而不是继续调 E/K 或把数据再加一倍。

**四档实验的确切命令**（可直接复现；评估一律 20 局 / 配对开局 / A 侧 200 模拟 / seed=41）
⚠ **下面命令里的 `--lr=...` 在 2026-10-29 那轮跑的时候根本不生效**（`train_ppo` 当时没有
这个开关，见 §6.4 ③ 的注）—— 保留原文是因为那是**当时实际跑的命令**；[2026-10 第五轮]
之后 `--lr` 是真开关了。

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

### 6.3 路由诊断：专家 × 格子 热图与路由纯度（[2026-10 第五轮] 新增）

设计文档 §6.10 一直欠着这张图。补上之后的第一手读数（`train_bc --agent=ppo-tokmoe --pos=2d
--depth=3 --positions=6000 --epochs=8`，即 BC6k-2d 那一轮训练结束时 actor 的生命周期累计，
`train_bc` 在报告末尾直接打印，自检面板里同一段也在）：

```
    专家 x 格子 热图 (每格的主导专家下标 0..3; '.' = 主导份额 < 35% = 没有明显偏好):
       3 1 0 1 3 1 0 1 3
       1 . . . 1 . . . 1
       1 . 1 . . . 1 . 1
       1 2 . 3 1 3 . . 1
       1 2 1 3 1 3 1 2 1
       . 2 . 2 . 2 . 2 .
       3 . 3 3 3 3 3 . 3
       3 2 3 3 2 3 3 2 3
       2 . 2 3 2 2 2 . 3
       3 3 0 2 3 2 0 3 3
    路由纯度 (每格主导份额均值) = 0.452 | 随机基线 = 0.250 (E=4) ⇒ 有明显分工
```

**怎么读**（三条，缺一条就会误读）：
* **纯度 0.452 vs 基线 0.25**：随机路由的期望纯度就是 1/E，所以"明显高于基线"才叫分工。
  0.45 意味着"平均每格有 45% 的帧走同一个专家"，这是**弱到中等的分工**，不是"专家各有专长"。
* **分工是按棋盘位置出现的**：第 1 列与第 9 列（边线）几乎全是 1/3；中路（第 5 列）多是 3；
  第 5 行（河界那一条）呈现 `2 . 2 . 2 . 2 .` 的**交替** —— 这说明路由吃到了"格子在哪"，
  而不是"光栅序号"。这一点比纯度本身更重要：**位置偏置**是 token 级路由唯一能轻易学到的
  东西，学到它并不能说明"专家学到了棋理"。
* **'.'（份额 < 35%）的存在**说明有些格子**没有固定偏好** —— 那是"路由随局面变化"的部分。
  若整张表全是 '.'，则等于"路由就是噪声"（此时扩 E/K 只会加参数）。

**所以下一条结论是**：在 E=4/K=1/last 这个形态上，路由**有**可测的结构（不是噪声），但它
买到的是位置分工而不是（目前能看见的）棋力 —— 与 §5.2 的 BC 保真度"略差"和 §6.0 的棋力
读数一致。要判断"位置分工能不能兑现成棋力"，下一步该做的是 §6.2 第 3 条（同 FLOPs 的
纯 seq 对照）与 §6.4 的 200 局评估，而不是继续加 E/K。

**口径与守卫**：`cellUsage` 是 T*E 的生命周期计数（不进参数/梯度/权重）；多 block 相加
（共用同一套 token 顺序）；只统计 **actor**（critic 的路由是另一套参数，相加等于把两个分布
平均）。`test_token_moe` [10] 钉住了它的四条性质（长度、合计 == T*K*帧数、钉死路由时纯度 == 1、
复位后 -1）。

### 6.4 棋力实验（[2026-10 第五轮] 冻结 critic / 加数据 / MCTS teacher）

> 这一节是**按 §6.0.3 的"换问题"清单**做的三件事，每件都只改一个变量。所有对局都是
> 同一协议（配对开局、`--sims=200` 双方同预算、seed=41），局数写在各行里。

**① BC 加数据（6000 → 12000 局面，其余全同）** —— 这是 §6.0.3 里"回到 BC、加数据"那条。

| 臂 | 训练数据 | 留出 CE | 留出 top-1 | 策略熵 |
| --- | --- | --- | --- | --- |
| BC6k（生产权重） | 6000 局面（训练 4792 / 留出 1198） | 2.6512 | 34.56% | 1.9758 |
| **BC12k** | 12000 局面（训练 9586 / 留出 2395） | **2.4796** | **35.78%** | 1.889 |

数据翻倍把留出 CE 从 2.65 降到 **2.48**（−0.17 nats）、top-1 +1.2 点、熵更锐（1.89），
而且 train/留出 CE 差从 0.539 掉到 **0.278**（过拟合减轻）—— 这条与 §6.0.3 的预测一致：
**在这支 agent 上，"更多 depth-3 数据"比任何 RL 微调都稳**。
BC12k 的留出 CE 已经接近 `seq` 骨干在 6000 数据上的 2.4686。

**但 CE 的改善没有变成棋力**（200 局配对、双方同预算 200 模拟/步、seed=41；100 局的读数
同一批命令的 --games=100 先做过一次，两列都列在 §6.4 ③ 的表里）：
**BC12k vs BC6k = 50.5%**（32 胜 30 负 **138 和**，Wilson [43.6, 57.4]，Elo +3）⇒
**inconclusive**（100 局那次是 47.5%，两次都在 50% 附近摆动）。这一点很重要，而且与
§6.0.1 的结论同向：**留出 CE 低 ≠ 更能赢**。
⚠ 200 局里 138 局（69%）是和棋（重复/60 手规则），真正分胜负的只有 62 局 —— 要判定
"数据翻倍提升 3~5 个点"这类效应，下一次必须**换更能分胜负的评估协议**（或上数千局）。

**② 路由热图**：见 §6.3（BC6k 纯度 0.452；BC12k 0.390 —— 数据翻倍后纯度略降，说明
"每格固定专家"更多是**数据少时的 shortcut**，而不是结构学到的分工）。

**③ 冻结 critic 的 RL 微调**：`--freeze-critic=1` + 800 模拟/手 + 24 局，其余与 rl5 同口径。

| 读数 | 数值 | 说明 |
| --- | --- | --- |
| 优化器步数 | 138 步（每局 6 次批学习 × 2 epoch） | 与 rl5 的 234 步同量级 |
| 自对弈终局分布 | 红胜 1 / 黑胜 3 / **和 20**（21 局是 60 手截断） | 学习方偏好"稳妥换子 + 转和" |
| 吃子/局 | 红 5.96 / 黑 2.62 | 与 rl5 的同向现象一致 |
| 留出 CE（门禁 `train_bc --epochs=0 --load=...`，同 6000 局面协议） | **2.7169**（BC6k 2.6512 / rl5 2.6945） | 只训 actor 也掉保真度（+0.07 nats），与 rl5 同向 |
| critic 是否被训练 | 冻结测试 `test_ppomcts` 测试 17：[a] 6 步后 `V(s)` **逐位不变**、[b] actor 学会了、[c] 解冻后又学了 | 冻结机制本身已在单元级钉死 |
| 对生产 BC6k 的 200 局配对 | 见下表 | |

**头对头（配对开局、双方同预算 200 模拟/步、seed=41；A 侧每行 = 该臂，B = 生产 BC6k）**：

| 臂 | 100 局 | **200 局** | 200 局 Wilson 95% | **材料差 95% CI** |
| --- | --- | --- | --- | --- |
| BC12k（加数据） | 47.5% [38.0, 57.2] | **50.5%**（32-30-138） | [43.6, 57.4] | **[−0.15, +0.04]** ⇒ 无差别 |
| rl5 + 冻结 critic（本轮） | 45.0% [35.6, 54.8] | **48.8%**（21-26-153） | [41.9, 55.6] | — |
| rl5（不冻结 critic，2026-10-29 的权重） | 50.0% [40.4, 59.6] | **50.5%**（27-25-148） | [43.6, 57.4] | — |

**这三行合起来是本轮最重要的一条读数**：**200 局配对、双方同预算 200 模拟/步，三支臂与生产
BC6k 全部落在 48.8~50.5%，三个 Wilson 区间彼此重叠、都跨 50% ⇒ 没有任何一支可分辨地更好或更差。**
而且**同一支臂在 100 局与 200 局之间自己就能差 4~5 点**（BC12k 47.5→50.5、冻结档 45.0→48.8）——
§6.0 里 rl5 的 "**25.0%，decisive 退化**" 是**另一种协议**（20 局、对 MCTS），20 局的 ±20 点
分辨力把"打平"读成了"崩盘"。

所以：
* **"冻结 critic 让 rl5 的崩盘回来了"这个说法不能成立** —— 不冻结的 rl5 在 200 局头对头里是
  **50.5%**，冻结那一档 48.8%，两者与 BC6k 都无法分辨。冻结这一档确凿的贡献是**能力**
  （只训 actor）+ 单元测试（`test_ppomcts` 测试 17：[a] 6 步后 `V(s)` 逐位不变 / [b] actor
  学会了 / [c] 解冻后又学了），**不是棋力**。
* **加数据也没能变成胜率**：CE 从 2.65 到 2.48 是真实改善（过拟合差减半），200 局读不出来。
  要让"CE 改善"变成"胜率改善"，得先解决**协议的分辨力**：这 200 局里 **138~153 局
  （69~77%）是和棋**，分胜负的只有 47~62 局。
* **对 head-to-head 的读法要保守**：三支臂与 BC6k 共享绝大部分权重（同一 teacher、同一
  初始化路线），"打平"不等于"三者等价于任何对手"。真正的判据仍然是对**外部基线**
  （MCTS/AB）的读数，而那需要每臂 ≥200 局**且**先解决"七成和棋"这个分辨力问题。
* **200 局也不足以分辨 ±5 点**：这里三个区间的半宽都是 ~7 点，所以"加数据的 +0.5 点"这种
  效应在这个协议下永远读不出来 —— 这不是"实验没做好"，而是**评估装置本身的上限**。
  本轮给 `bench_agent_arena` 加了**材料差 95% CI**（§6.6）：BC12k 那一场的材料差是
  **[−0.15, +0.04]**（sx=0.68）⇒ **半宽 ~0.09 子力值**，比胜负率的 ±7 点细一个数量级以上，
  于是"没有材料差"这件事第一次能被说死。

**怎么读 48.8%（200 局）**：它**不是**"冻结 critic 让棋力提升了" —— 相对 BC6k 是 48.8%，
与 50% 无法分辨；而**不冻结的 rl5 在同一协议下是 50.5%**。两者都说明 §6.0 里 rl5 那条
**25.0% 的 decisive 退化** 来自 20 局的噪声，而不是"critic 漂移导致的崩溃"。
"**critic 一并漂移**是那次读数的主因"这条假设**既没有被证实、也没有被否定** —— 要判它得有
一个"冻结 vs 不冻结、同协议、各 200 局、对**外部基线**"的实验（本轮没做，见 §6.4 末尾）。

> **⚠ 一个必须写下来的事故（本轮发现）**：§6.0 的 rl3/rl4/rl5 命令行里写着 `--lr=0.0002`，
> 但 `train_ppo` **从来没有 `--lr` 这个开关** —— 那三档其实全部跑在类默认的 **0.001** 上，
> 而且程序只打了一行"未知参数"、报告里没有任何一处反映 lr。[2026-10 第五轮] 已把 `--lr`
> 加成真开关（并在配置行里打印 `learningRate=`），所以**下面的结论要按"rl3~rl5 都是 lr=1e-3"
> 重读**；"2e-4 更稳"那条解释（§6.0.2 第 3 条）在读数上并没有被验证过。
> 本节的 ③ 也是在默认 lr 上跑的 —— 因此它与 rl5 仍是**同一口径**的可比对照。

**④ teacher 换成 MCTS 的根访问分布**：`train_bc --agent=ppo-tokmoe --teacher-sims=800`
（600 局面；与"同样 600 局面的 AB 老师"对照，把"换 teacher"与"少 10 倍数据"分开）。

| 臂（都是 600 局面 / 8 epoch） | 标注代价 | 留出 CE | 留出 top-1 | 标签熵 H(t) | **KL = CE − H(t)** |
| --- | --- | --- | --- | --- | --- |
| AB 深度 3（one-hot） | 15.9 ms/局面 | 3.0588 | 30.83% | 0（one-hot） | **3.0588** |
| **MCTS-800（根访问分布）** | **1012 ms/局面** | 3.6555 | **5.00%** | **3.6252** | **0.0303** |

**读法（这里有两个坑，必须一起看）**：
* **CE 不能直接比**：one-hot 的 H(t)=0，而 MCTS 的目标熵 3.6252 —— 按本工程的纪律要比
  **KL = CE − H(t)**。按 KL 看 MCTS 那一臂（0.030）远好于 AB（3.059），但那个"好"是**假**
  的：**MCTS-800 的根访问分布本身就接近均匀**（40 个合法着法、800 次模拟 ⇒ 每个孩子
  约 20 次，但 UCB1 会把访问摊得很平；H(t)=3.6252，而 ln(40)=3.689）。**学一个均匀分布
  的 KL 当然小**。
* **真正说明问题的是 top-1：5.00%**。也就是说"这个老师几乎没有可学的信号"—— 与
  §6.0.2 第 1 条量到的"200 模拟的根部访问分布几乎均匀 ⇒ 用它当策略目标 = 训练均匀分布"
  是同一件事，只是这次换了 800 模拟仍然如此。**结论：把 teacher 换成 MCTS-800 的访问
  分布，在这个搜索预算下等于在教均匀分布**；要让它有信息，要么加深搜索（不是 800 而是
  几千），要么换成"访问分布 + 根分值"的混合目标 —— 那是另一个实验。
* 所以这一臂**没有进 arena**：BC 保真度已经证明学到的不是 MCTS 的"偏好"，再花 30 分钟
  对局只会得到"比 BC6k 弱"的同向读数。**这是本轮的一条诚实负结果**（花 10 分钟标注 +
  8 分钟训练就把"这个 teacher 不行"钉下来，比对局便宜得多）。

> [2026-10 第五轮 · 下一步实验] 上面那条"先别加 E/K/层数"的判断**已经被实测检验过**
> （§6.5）：E8/K2 与 all-blocks 的留出 CE 都**比默认形态更差**（+0.058 / +0.069 nats），
> 而"单 trunk 共享 FFN"只差默认形态 0.031 nats。⇒ 加路由容量确实是错的方向。

### 6.5 对照臂 `SeqPlain`：路由 vs 不路由（[2026-10 第五轮 · 下一步实验]）

§6.2 第 3 条一直欠一个"单 trunk + 共享 FFN"的对照臂：以前每个对照都换了不止一个变量
（`seq` = 4 个 trunk 的棋盘级 MoE、`tok-moe` = 1 个 trunk 但 FFN 换成 E 个专家）。
这一轮补上 **`Backbone::SeqPlain`**（短名 `seq-plain`），并且 [2026-10 第五轮 · 集成]
**已接进 chess 程序**：界面 agent `AGENT_PPOMCTS_SEQPLAIN`（下拉框"PPO+MCTS (seq主干/无路由)"）、
权重前缀 `weights/ppomcts_seqplain_agent.dat_actor/_critic`、临时前缀
`weights/_temp_train_ppomcts_seqplain`、模拟预算 `PPO_SIMS = 1600`；
训练入口 `train_bc --agent=ppo-seqplain` / `train_ppo --backbone=seq-plain` /
`bench_agent_arena --backbone-ppo-a=seq-plain`。

| 骨干 | trunk | FFN | 每局面路由次数 | FFN 参数 | FFN 算力 (K=1) |
| --- | --- | --- | --- | --- | --- |
| `SeqPlain`（新） | 1 个 | **共享的 1 个** | 0 | ×1 | 1× |
| `SeqTokenMoe` | 1 个 | E 个小 FFN | 90（每格一次） | ×E | 1× |
| `SeqExperts` | E 个完整 trunk | 每个 trunk 各 1 个 | 1（每局面一次） | ×E（整网） | ×E |

**BC 保真度（同 teacher / 同数据 / 同 seed / 同轮数，全部 6000 局面 / 8 epoch / depth-3 / 2d）**：

| 配置 | 留出 CE | 留出 top-1 | 策略熵 | 相对 `SeqPlain` |
| --- | --- | --- | --- | --- |
| `seq`（4 trunk 棋盘级 MoE，现役对照） | **2.4686** | **34.89%** | 1.94 | −0.214 nats |
| `tok-moe` E4/K1/last（**默认形态**） | **2.6512** | 34.56% | 1.976 | **−0.031 nats** |
| `seq-plain`（无路由） | 2.6826 | 34.56% | 1.966 | 基准 |
| `tok-moe` E8/K2/last（更多容量） | 2.7092 | 34.47% | 1.961 | +0.027 nats |
| `tok-moe` E4/K1/**all-blocks**（更多路由层） | 2.7204 | 34.39% | 1.958 | +0.038 nats |

**三条结论（这是"路由到底买到了什么"的直接读数）**：
1. **token 路由 ≈ 不路由**：默认形态只比无路由好 **0.031 nats**，而它为那个 FFN 层付了
   **4 倍参数**。也就是说路由买到的是"极小的保真度增量"，而不是能力跃升。
2. **加路由容量没用，甚至是负的**：E=8/K=2（参数 ×8、算力 ×2）比默认形态**差 0.058 nats**；
   把路由铺到两层 block 也**差 0.069 nats**。⇒ "把路由做大"不是提高这支 agent 的方向，
   这与 §6.3 的热图（路由学到的是位置分工）互相印证。
3. **棋盘级路由（`seq`）仍然是最好的 CE**：比 `seq-plain` 好 0.214 nats、比 `tok-moe` 好
   0.18 nats —— 但它的代价是**整网 ×4**（4 个完整 trunk）。所以"CE 最优"与"参数最省"
   在这条线上仍然是**两个不同的骨干**，token 级路由并没有把这两件事合并。

**界面上的一次真实验证**（2026-10-31，`chess.exe` 离屏启动 + `QT_ASSUME_STDERR_HAS_CONSOLE=1`）：

```
[weights] PPO+MCTS (seq主干/无路由): 74 ms
[selfcheck] PPO+MCTS (seq主干/无路由): 骨干: 序列Transformer 主干 (单 trunk, 共享 FFN, 无路由) | **无专家/无门控** (1 份 seq trunk, 共享 FFN) | token 宽 64
```

⇒ 启动预加载真的读到了 `weights/ppomcts_seqplain_agent.dat_*`（74 ms），自检面板也把
"没有专家/没有门控"这句话说了出来（而不是像别的骨干那样报"专家 0 个"）。
MoE 负载面板对它是 `moeFree` 一档（文案："这一支没有 MoE 层, 本面板不适用(不是故障)"）——
这一条**必须显式写**：不写就会落进 default，面板会说"实例还没建出来, 让它先走一步"（懒建的说法），
而它永远不会有 MoE 读数。

**头对头（200 局、双方同预算 200 模拟/步、标准协议 `--temp=0`、`--paired-openings`、seed=41）**：
| 读数 | 数值 | 判读 |
| --- | --- | --- |
| 比分 | A（`seq-plain`）**26 胜 15 负 159 和** ⇒ **52.8%** | Wilson [45.8, 59.6] → **inconclusive**（方向：不路由略好） |
| **终局材料差** | A 平均 **−0.0**，95% CI **[−0.14, +0.08]**（n=200，单局 sx=0.80） | **材料上分不出差别**（CI 半宽 ≈ 0.11 子力值） |
| 每步耗时 | A 496.7 ms / B 504.1 ms（**1.01×**） | 算力确实相同（与"K=1 时 FFN 的 MAC 相同"一致） |

**结论**：**"每格路由"在这条线上没有换来可测的棋力** —— 200 局胜负 inconclusive、材料差
CI 跨 0，而它付了 **4 倍 FFN 参数**；再叠加 §6.5 的 CE 表（+0.031 nats、E8/K2 与
all-blocks 都更差），可以下的判断是：**在 6000 局面 / depth-3 teacher / 本机预算这个规模上，
token 级路由既不是能力的来源，也不是代价的对价 —— 它只是一个"与不路由打平、但更贵"的旋钮。**
⚠ 两条边界：(a) 头对头对"两队都犯同一个错"不敏感，绝对棋力仍要对 MCTS/AB 的外测；
(b) 159/200（79.5%）是和棋 —— 胜负率的分辨力只有 ±7 点，真正把"没差别"说死的是材料差 CI。

### 6.6 评估装置的两处改造（[2026-10 第五轮 · 下一步实验]）

前面的所有读数都撞在同一个天花板上：**200 局配对里 69~77% 是和棋**，于是胜负率的
Wilson 半宽顶到 ±7 点，"加数据 +0.5 点"这种效应永远读不出来。这一轮给
`bench_agent_arena` 加了两条**只改测量、不改模型**的工具：

| 工具 | 作用 | 代价 / 陷阱 |
| --- | --- | --- |
| `--temp=F`（默认 0 = argmax） | 双方同参数地从访问分布抽样，打散"同一开局 → 同一盘和棋" | ⚠ 实测**会让每局手数翻倍**（34 → 70+ 手），同样的 200 局从 ~1 h 变成 ~2.2 h；所以要配合 `--plies=` 抬高上限，否则会改成"手数上限判和" |
| **终局材料差的 95% CI**（新增打印） | 每局一个**连续**读数（A−B 的子力差），均值的标准误通常比胜负率小一个数量级 ⇒ 同一个 200 局实验能分辨的效应细得多 | 配对开局让两局相关 ⇒ 用普通 t 区间**偏保守**（方差被高估）。保守方向安全：不会把"没差别"读成"有差别" |

**怎么用**（推荐口径）：

```powershell
bench_agent_arena --mode=match --a=ppo --b=ppo ... --games=200 --sims=200 `
  --paired-openings --seed=41            # 标准协议 (temp=0): 看胜负率 + 材料差 CI
```
新的报告行长这样（这一轮的头对头读数里就有）：

```
  终局材料差: A 平均 -0.0 (A-B, 单位=子力值; 和棋多时它比得分率分辨力高)
  材料差 95% CI: [-0.14, +0.08]  (n=200, sx=0.80) -> 材料上分不出差别
```

**实测的分辨力对比**（本轮两场 200 局头对头）：

| 口径 | 读数 | 半宽 | 相对"一局一个信号" |
| --- | --- | --- | --- |
| 胜负率（Wilson） | 52.8% / 50.5% | **±6.9 点** | 200 局里只有 41 / 62 局分胜负 |
| **材料差（95% CI）** | −0.03 / −0.06 子力值 | **±0.11** | 每局一个连续读数（sx=0.68~0.80） |

⇒ **同一个 200 局实验，材料差能分辨的效应比胜负率细一个数量级以上**。所以本轮之后
"这两支之间有没有差别"的**主判据**应当写成"材料差 CI 是否跨 0"，胜负率只作为方向参考。

⚠ 两条边界：**它仍然是"对 BC6k 自己"的头对头**（共享绝大部分权重）；对**外部基线**
（MCTS/AB）的读数要另跑，而那才是有"绝对"可比性的那一条。**材料差 CI 也不解决
"两队都在犯同一个错"的问题** —— 它只把"这两支之间有没有差别"问得更细。

### 6.1 已测（2026-10，见 §5）

* **BC 保真度**（同 teacher / 同数据 / 同 seed / 同轮数，2d 对 2d）：tok-moe 留出 CE
  **2.6512（批量 GEMM 内核）/ 2.7005（axpy 内核）**、top-1 34.4~34.6% vs seq 的 2.4686 / 34.89%
  ⇒ **略差**（+0.18~0.23 nats、−0.3~0.5 点），换内核没有改变这条结论。
* **对 MCTS-800 的棋力**（同协议 20 局、配对开局、A 侧 200 模拟、seed=41）：
  BC6k **62.5%**；tok-moe 对 seq 头对头 47.5%（[27.9, 68.0]，inconclusive）。
* **"优化"的全部结果**见 §6.0：RL 五档 + deep-teacher BC 都没有超过 62.5%。
* **速度**：[性能之三] 之后每前向 **0.95×**、每模拟 **1.15×**（§5.3）。

### 6.2 还差的（要变结论必须做）

1. **评估局数**：20 局的分辨力是 ±20 点。**任何"提升/退化"的判断在 200 局之前都只是方向。**
   ——本轮起把评估局数提到 100~200 局（§6.4 的读数就是 100 局起）。
2. ✅ **路由纯度 / 专家×格子热图**（[2026-10 第五轮] 已补）：见 §6.3。这张图也是决定
   "要不要扩到两层 block / k=2 / E=8"的唯一依据。
3. ✅ **同 FLOPs 的纯 seq 对照**（[2026-10 第五轮] 已补）：新骨干 `Backbone::SeqPlain`
   （单 trunk + 共享 FFN，短名 `seq-plain`）就是这一支，读数在 §6.5。
   结论：**token 路由只值 0.031 nats、却要 4 倍参数；加容量/加层都是负的**。
   —— 注意 [性能之三] 的 `--bench` 那一对读数也是同一份对照（同一份 seq trunk，开/关
   token MoE），只是它测的是**代价**而不是保真度。
4. ✅ **批量 GEMM 内核**（[2026-10 第五轮] 已补）：每模拟 1.9× → **1.15×**（§5.3）。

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
6. **每模拟 1.15×**（[性能之三] 之后）：界面预算因此是 `PPO_TOKMOE_SIMS = 1400`（不是 1600）。
   **别把界面预算当成"同预算"证据** —— 想按模拟数比棋力请显式 `--sims=`。
   改内核之前它是 1.9× / 800，两个数都要能在注释里对上（`chessboard.cpp` 那个常量的长注释）。
7. **位置编码必须与权重一致**：GUI 的构造点用 2d（`applyPpomctsPosMode`），
   所以 BC 也要 `--pos=2d` 训练 —— 用默认 1d 训出来的权重会在启动预加载时因
   参数量差 4544（= 90×64 − 19×64）被拒绝。本轮就踩了一次（已重训成 2d）。
8. **`copyTo` 的跨结构静默半复制**：`TokenMoEFFN::copyTo` 在 E/D/dff 不符时直接返回，
   于是"复制过去了但 MoE 那部分没动"会静默发生；`SeqTransformerExpert::copyTo` 现在会
   对此打印一行 stderr 警告（权重往返那条路本来有结构指纹兜底，这条路没有）。
9. **[2026-10 第五轮] "lr 写了但没生效"**（见 §6.4 ③ 的注）：`train_ppo` 长期没有 `--lr`
   开关，而文档里的命令写着 `--lr=0.0002` ⇒ 读数全部跑在默认 1e-3 上。现在 `--lr` 是真
   开关，并且**打印在配置行里**。教训与 `chinesechess/docs/expert_width_search_2026_10.md` §6 的宏事故
   同源：**一个参数要么被打印出来，要么就不该出现在命令行里**。
10. **[2026-10 第五轮] "冻结 critic" 只设 `lr=0` 不够**：`Optimize::RMSProp` 的更新式是
   `w = (1 − gamma)·w − lr·…`，`gamma`（decay，这里是 0.001）会无视 lr 让权重每步缩
   0.1%。`test_ppomcts` 的测试 17 [a] 当场抓到（`V(s) 0.17643763 -> 0.17532152`）。
   冻结必须 `lr=0` **且** `decay=0`。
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
