# `matmulAcc` 缺 N==1 快路径 —— 棋侧 agent 单次模拟慢了 6.6×（2026-12 定位与修复）

> 起因：用户口径"对比 main 分支的 ppo+mcts+alphazero+moe+seqtransformer agent，
> 当前的 agent 胜率很低，排查算法流程与梯度问题"。
> 结论先说：**算法流程与梯度都没有回归**（证据见 §1）；**回归的是吞吐**，
> 而且根因只有一处、在 `rlcore/src/linalg/gemm.h` 的 `matmulAcc`。

---

## 1. 先证明"流程/梯度不是问题"

对照方式：`git worktree add ../chess-main main`（main = `fd076df`，是 HEAD 的祖先），
两边各自构建，**同一份种子、同一份参数、同一台机器**跑同一个台架。

### 1.1 决策逐局相同 ⇒ 前向 + 搜索 + 选点没有语义回归

`bench_ppo_vs_ab --games=4 --sims=40 --plies=120 --opening=4 --seed=20240901`
（两边都是 `PPOMCTSAgent ppo(c, 64, 0.99f, 0.001f, 1.414f)`，TB 专家默认口径）：

| 局 | main 结果 | current 结果 |
|---|---|---|
| 1 | AB 胜，34 手，将杀 | AB 胜，34 手，将杀 |
| 2 | AB 胜，15 手，将杀 | AB 胜，15 手，将杀 |
| 3 | AB 胜，10 手，将杀 | AB 胜，10 手，将杀 |
| 4 | AB 胜，5 手，将杀 | AB 胜，5 手，将杀 |

（AB 侧耗时 137/69/484/128 ms 两边一致 ⇒ 机器负载受控 ⇒ 这不是"跑得慢导致的差异"。）

**逐局逐手相同 ⇒ encode → 骨干前向 → PUCT → 选点整条链路在两边等价。**

### 1.2 梯度两边都正确

| 套件 | main | current |
|---|---|---|
| `test_grad`（生产配置 MOE<TB>+TransformerBlock，解析 vs 中心差分） | **15 项 / 0 失败** | **15 项 / 0 失败** |
| `test_ppo_backbone` | — | **79 项 / 0 失败** |
| rlcore FD 闸门（layers/conv/moe/recurrent/loss/alg，G1 的 19 套） | — | **ctest 46/46** |

另外：迁移期**是 current 一侧修掉了** main 里那些梯度缺陷（MHA 的头输出从未写进 `a`、
`TransformerBlock` 传给上一层的梯度丢掉整条残差路、SAC 系 TD 目标别名 ⇒ critic 梯度恒 0、
`SparseMoE` 的 `xSum` 首分配未清零 ⇒ aux 梯度带 1e+13 垃圾）。也就是说
**"梯度"这条线 current 比 main 更干净，不是更脏。**

---

## 2. 真正的回归：单次模拟 4.5 → 29.4 ms（6.6×）

同一台架、同一轮、交替各跑两遍（规则 3：只比同轮比值）：

| 读法 | main | current（修前） | 倍数 |
|---|---|---|---|
| `bench_ppo_sims --games=4 --sims-a=40 --sims-b=40`（ms/**模拟**） | 5.03 / 5.25 | **33.90 / 35.16** | **6.7×** |
| `bench_ppo_vs_ab`（ms/步，sims=40） | 182.5 / 184.7 | **1244.4 / 1244.2** | **6.8×** |
| `bench_ppo_backbone_tb`（TB 骨干，ms/模拟） | 4.42–4.49 | **29.41** | **6.6×** |
| 同上（MlpExpert 骨干，ms/模拟） | 0.104–0.135 | 0.301 | 2.2× |
| 同上（TB 骨干，训练 24 批 × 批 64） | 2500.8 ms/批 | **11166.9 ms/批** | 4.5× |

**为什么这直接变成"棋力很低"**：棋侧 agent 的推理是**单样本**（每次前向 x 是 `dim×1`），
而 `PPO_SIMS`（界面口径）是 1600 —— 单次模拟从 4.4 ms 涨到 29.4 ms，这意味着
"同样 1600 次模拟"要 47 s/步（main 7 s/步）；若按时间预算对局，则**同样的时间只能搜
1/6.6 的模拟数**，而"模拟次数"恰是本工程唯一测出过棋力的杠杆（30/64/120 →
42.2%/50.0%/62.5%，见 `rl/ppo.h` 顶部与 `mcts_sims_scaling.md`）。

---

## 3. 根因：`matmulAcc` 少了 N==1 的 gemv 快路径

`rlcore/src/linalg/gemm.h` 的 `matmulAcc(C, A, B)`（= C += A·B，旧 `MM::ikkj`）：

```
if (simdops::mm_ikkj(c, M, N, a, M, K, b, K, N)) return;   // 四维都要 >= 32 (AVX2)
... 标量三重循环 ...
```

`mmShapeOk` 要求 `zRow, zCol, x1Col, x2Col` **全部 ≥ 内核步长**（AVX2 float = 32）。
而棋侧 agent 的形状是 `C(M×1) = A(M×K)·B(K×1)`：**N == 1 ⇒ 必然不满足 ⇒ 掉进标量三重循环**
（1260×1260 的权重乘一个列向量 = 1.6 M 次标量 MAC）。

`matmulNtAcc`（C += A·Bᵀ）里**早就有**对称的一条 `M == 1 → gemv_ikkj`（2026-12 加的，
注释里写着"原来会掉进标量三重循环"）；**只有非转置的 `matmulAcc` 漏了 N == 1 这一条**。
这就是"TB 骨干慢 6.6×、MLP 骨干只慢 2.2×"的原因：两者都走 `matmulAcc`，但 TB 的
d=1260 投影把这个退化放大得最厉害。

### 3.1 修复（`rlcore/src/linalg/gemm.h`）

```cpp
/* matmulAcc: N == 1 ⇒ C[i] += dot(A_row_i, B)，正是 gemv_ikkj 的形状 */
if (N == 1 && simdops::gemv_ikkj(c, M, a, K, b)) { return; }
```

口径与 `matmulNtAcc` 的 M==1 那条完全一致（SIMD dot，累加顺序与标量**非逐位**，同 C3
⇒ 验收用容差闸门而不是 memcmp）。

顺带补了 `matmulTnAcc`（C += Aᵀ·B）的 `K == 1` 外积快路径（单样本权重梯度的形状，
`mm_kikj` 同样因 K=1 < 32 掉标量）。**实测这条几乎没有收益**（7868 vs 7924 ms/批），
说明训练侧的大头不在这里 —— 但它是对的（每个 (i,j) 只有一项乘积 ⇒ 与标量逐位相同），
留着并标注"不是瓶颈"。

### 3.1b 续修：`matmulAcc` 的 M==1 与 `matmulTnAcc` 的 N==1（AXPY）

反向前向的两条"单样本"形状**同样过不了 `mmShapeOk`**，且它们是反向里的主项：

| 形状 | 出处 | 快路径（本轮新增） |
|---|---|---|
| `C(1×N) += A(1×K)·B(K×N)` | `Linear::backward` 的 `dX = dY·W` | 逐 k 做 SAXPY：`c[j] += a[k]·B_row_k[j]`（B 行连续 ⇒ 可向量化） |
| `C(M×1) += A(K×M)ᵀ·B(K×1)` | MHA/门控反向的 `ei += wqᵀ·dq` | 逐 k 做 SAXPY：`c[i] += b[k]·A_row_k[i]`（A 行连续） |

两条都按"直接累加到 c"实现（累加顺序与标量版不同 ⇒ 非逐位，与同文件其它 SIMD 路径同属 C3，
验收用容差闸门）。**实测 TB 训练 7868 → 4920 ms/批（1.60×）**、MLP 267 → 200 ms/批。

### 3.2 修复后读数（同一轮、交替）

| 读法 | main | current 修前 | current 修后 | 修后/main |
|---|---|---|---|---|
| TB 搜索 ms/模拟 | 4.49 | 29.41 | **4.90** | **1.09×** |
| MLP 搜索 ms/模拟 | 0.104 | 0.301 | 0.237 | 2.3× |
| `bench_ppo_vs_ab` ms/步（sims=40） | 185–192 | 1244 | **201–210** | **1.09×** |
| TB 训练 ms/批（24 批 × 批 64） | 2501 | 11167 | **4920** | **1.97×** |
| MLP 训练 ms/批 | 81 | — | **200** | 2.5× |

**推理侧已回到与 main 持平（1.09×）**；**训练侧从 4.47× 降到 1.97×**。
训练剩下的 1.97× 已定位到**反向**，见下。

### 3.2b 训练侧剩下的 1.97×：在反向（`probe_tb_fwd_bwd`）

```
probe_tb_fwd_bwd（生产形状 actor/critic = MoE<TB<15,360>,E=4/top-1>(1710) -> Tanh(1710->64) -> head）
  [1] 单样本耗时（中位数）: actor 前向 4.946 ms | 反向 30.568 ms (bwd/fwd = 6.18)
                            critic 前向 4.596 ms | 反向 29.347 ms (bwd/fwd = 6.38)
  [2] learnFromReplay(64, 1): 4884.2 ms/批 ⇒ 前向+反向占 91%
```

* **前向 4.95 ms 已经与 main 同档**（§3.2 的 4.90 ms/模拟 ≈ 一次前向）。
* **反向 30.6 ms = 前向的 6.2×**，是剩下那 1.97× 的全部来源。

### 3.2c 再分段：**MultiHeadAttention 的反向占 94%**（新探针 `probe_tb_segments`）

`probe_tb_fwd_bwd` 只到"整层前向 vs 整层反向"，不知道 30 ms 花在哪。新增
`chinesechess/test/probe_tb_segments_main.cpp`（目标 `probe_tb_segments`），对
生产形状 `TB<15,360,true>`（d_model=1710、15 头 ⇒ 114 维/头、d_ff=360）逐段计时：

```
段                                 前向 ms   反向 ms   bwd/fwd
MultiHeadAttention(15 头, d=1710)    4.177    29.338    7.02     ← 反向的 94%
FFN up   (1710 -> 360, Gelu)         0.089     0.907   10.18
FFN down (360 -> 1710)               0.101     0.884    8.72
----------------------------------------------------------
三段合计                             4.367    31.130    7.13
整层 forward/backward                4.597    29.481    6.41
未被三段覆盖的部分(两次 LN + 残差)    0.229    -1.648
```

按 MAC 数算，MHA 反向应该 ≈ 23 M MAC（dW/dX 各 2.92 M × 4 对）⇒ 以 2.9 GMAC/s 只需
~8 ms，实际 29.3 ms ⇒ **3.6× 的额外开销**。逐条看它的 7 个 matmul 都已在快路径上
（`N==1` 走 gemv、`M==1` 走 gemv/axpy、`g.wq += dq·xᵀ` 是 1710 项的一维写），
所以剩下的不是"掉回标量"，而是**访存**：每个头 3 张 (114×1710) 的权重既读（`wqᵀ·dq`）
又写（`g.wq`）⇒ 15 头 × 3 张 × 780 KB ≈ **35 MB 读 + 35 MB 写**，单样本反向就吃掉
~10 ms 以上的带宽。

⇒ 下一步的正确方向是**减少权重往返**（而不是继续找标量回退）：
同一层里把"15 个头各自的 dW 累加"合成一次写（按输出维切片一次性 `+=`），
或把 `unitDim=114` 抬到能一次吃满缓存行的宽度；也可先把 `g.wq/wk/wv` 的
`zero()`（每层每步 3×2.92 M 次写）从"每个头一次"改成"每层一次"。

### 3.2d 再修：`matmulNtAcc` 的 `K==1`（外积）—— MHA 反向 29.3 → 17.7 ms

照 §3.2c 的分段读数追下去，MHA 反向里**最大的一块是权重梯度**：
`g.wq/wk/wv` 每头 3 张 (114×1710)、`g.wo` 一张 (1710×1710)，形状都是
`C(M×N) += A(M×1)·B(N×1)ᵀ`（**K == 1**）⇒ `mm_ikjk` 的 `mmShapeOk` 要求
`x1Col(=K) ≥ 32` 不满足 ⇒ 掉进标量三重循环（≈ 11.6 M 次标量乘加）。
补一条外积累加快路径（内层 j 对 b 与 c 都连续 ⇒ 可向量化；K=1 时每个 (i,j) 只有一项
乘积 ⇒ **与标量逐位相同**）。

| 段（`probe_tb_segments`，同轮） | 反向（修前） | 反向（修后） | 加速 |
|---|---|---|---|
| MultiHeadAttention(15 头, d=1710) | 29.338 | **17.662** | 1.66× |
| FFN up (1710→360, Gelu) | 0.907 | **0.193** | 4.70× |
| FFN down (360→1710) | 0.884 | **0.173** | 5.11× |
| 整层 backward | 29.481 | **17.571** | 1.68× |
| 整层 bwd/fwd | 6.41 | **4.02** | — |

端到端（`bench_ppo_backbone_tb`，同一轮）：

| 读法 | main | 最初 | 修 N==1 后 | 修 M==1/N==1 后 | **本轮后** | 修后/main |
|---|---|---|---|---|---|---|
| TB 搜索 ms/模拟 | 4.49 | 29.41 | 4.96 | 4.90 | **4.96** | **1.10×** |
| TB 训练 ms/批 | 2501 | 11167 | 7868 | 4920 | **3429** | **1.37×** |
| MLP 训练 ms/批 | 81 | — | 267 | 200 | **129** | 1.60× |

⇒ 累计：**搜索 5.9×、训练 3.26×**（相对修前）；训练离 main 只剩 **1.37×**。
剩下的 MHA 反向 17.7 ms 里，按访存量估算 ~70 MB（15 头 × 3 张 780 KB 的读 + 写），
即 ~4 GB/s 的带宽占用 —— 再往下需要**改数据流**（把 15 个头的 dW 合并成一次按输出维
的累加，或调大 `unitDim`），不是加一条 `if` 能解决的，留给下一轮。

### 3.2e 结构性改动：**延迟权重梯度**（批内只碰一次 `g.w`）

上一段判断"要改数据流"，这一轮就改了。核心事实：**权重梯度本来就是对样本求和的**，
逐样本各写一遍 46 MB 的梯度矩阵纯属浪费（读改写 ⇒ ~92 MB 有效访存/样本）。

做法（`attention.hpp` + `ilayer.h` + `transformer.hpp` + `sparse_moe.hpp` + `ppo.cpp`）：

| 环节 | 内容 |
|---|---|
| `iLayer` | 新增 `virtual void flushDeferredGrad() {}`（默认空 ⇒ 既有层行为不变） |
| `RL::deferDWGrad()` | `thread_local` 开关（默认 **false**）；打开时 MHA 走延迟口径 |
| `ScaledDotProduct::backward` | 三个 `matmulNtAcc(g.w*, d, x)` 改成"抄进调用方的 (S×d_k) 槽位"（`dwDQ/dwDK/dwDV` 指针非空时），否则原样 |
| `MultiHeadAttention::backward` | 开启时把 `x/e/a` 存进 (S×dim) 缓冲、按"头优先"布局给每个头指定槽位，并**跳过** `g.wo += e·aᵀ` |
| `MultiHeadAttention::flushDeferredGrad` | 每个头一次 `matmulTnAcc(g.wq_i, DQ(S×d_k), X(S×inputDim))`（K=S ≥ 32 ⇒ 走 `mm_kikj` 分块内核）+ 一次 `matmulTnAcc(g.wo, E(S×d), A(S×d))` |
| `TransformerBlock` / `SparseMoE` | 各加一个转发（容器把 flush 传给 MHA / 专家） |
| `PPO::learnFromReplay` | 开批前 `deferDWGrad() = (sharedTrunk_ == nullptr) && env开关`；批尾（`applyGradients` 之前）`flushDeferredGradAll()` 再复位 |

**读数（同一轮、成对 A/B，`bench_ppo_backbone_tb --backbone=tb`）**：

| 口径 | 批学习 |
|---|---|
| 延迟关（`CHESS_DEFER_DW=0`，= 上一轮的行为） | **4233.3 ms/批** |
| 延迟开（默认） | **3441.9 ms/批** |
| 比值 | **1.23×** |

累计：训练从最初的 11167 ms/批 → **3442**（**3.24×**），离 main（2501）**1.38×**。

**口径与边界（写清，免得后人误判）**：

1. **与旧实现非逐位**：累加顺序从"逐样本外积"变成"一次 K=S 的 GEMM"（同 C3，
   验收用容差闸门：`test_grad` / `test_ppo_backbone` / `test_ppomcts`）。
2. **默认开、可用 `CHESS_DEFER_DW=0` 强制关**（对齐旧口径 / 排查用）。
3. **共享 trunk 口径下不开**：`SharedTrunkNet` 没有 `flushDeferredGrad()` 钩子，
   开了会**静默漏梯度**（比慢更糟）⇒ 代码里显式 `(sharedTrunk_ == nullptr) &&`。
4. 只影响**训练**（推理不调 backward）：权重文件格式、推理数值、`PPO_SIMS` 全都不变。
5. 内存：每层 MHA 的缓冲 ≈ `numHeads × S × d_k × 3` + `S×(inputDim+2·d_model)` 个 float，
   S=64 时 TB<15,360> 约 **1.8 MB/层**（actor+critic 各 4 个专家 ⇒ ~14 MB 上限，
   按需增长、不用就不分配）。


### 3.3 修后没有改变任何决策

同种子 4 局**仍然逐局相同**（34/15/10/5 手、同样将杀）：

```
main   : game 1..4 = AB wins in 34 / 15 / 10 / 5 plies
current: game 1..4 = AB wins in 34 / 15 / 10 / 5 plies
```

闸门：`test_grad` **15/0**、`test_ppo_backbone` **79/0**、rlcore `ctest` **46/46**。

---

## 4. 复跑清单

```bat
:: 1) main 侧（worktree；main 是 HEAD 的祖先）
git worktree add ..\chess-main main
cmake -S ..\chess-main -B ..\chess-main\build_main -G Ninja ^
      -DCMAKE_PREFIX_PATH=C:/Qt/6.9.2/msvc2022_64 -DCMAKE_BUILD_TYPE=Release
cmake --build ..\chess-main\build_main --target bench_ppo_backbone_tb bench_ppo_vs_ab bench_ppo_sims

:: 2) 两边同名台架、同参数、交替跑（规则 3：只比同轮）
bench_ppo_backbone_tb.exe --backbone=both --games=2 --plies=16 --sims=16 --seed=20240901
bench_ppo_vs_ab.exe      --games=4 --sims=40 --plies=120 --opening=4 --seed=20240901
bench_ppo_sims.exe       --games=4 --sims-a=40 --sims-b=40 --plies=60 --opening=4 --seed=20250101
```

---

## 5. 还没做完的（按预期收益排序）

1. **训练侧剩 1.37×（94% 在 MHA 反向，已从 29.3 降到 17.7 ms，且是访存不是标量回退）**：
   §3.2c / §3.2d 的分段读数。下一步需要**改数据流**而不是加快路径：
   a. **减少权重往返**：15 个头各自对 `g.wq/wk/wv` 做 114×1710 的 `+=`（每层每步
      ~35 MB 读 + 35 MB 写）⇒ 按输出维一次性累加，或调大 `unitDim`（头数 15 ⇒ 114）
      让每次写吃满缓存行；
   b. 每头 `Tensor::zeros(Shape{114,114})` 两次（dz_hat/dz）= 30 次分配/反向，
      可提到头循环外复用；
   c. `g.*` 的 `zero()` 若还在每个头里做，应改成每层一次。
2. **`PPO_SIMS = 1600` 与单次模拟成本的乘积**：即使回到 main 的 4.5 ms/模拟，
   TB 骨干一步也要 7 s。界面若按时间预算，应显式换算成"预算内能完成的模拟数"，
   并把"实际做了多少次模拟"打进诊断（已有 `m_priorCacheMisses` 这类计数可复用）。
3. **棋力本身**：等模拟数下 current 与 main 一致，两者都还输给 `AB(depth=2)` 与纯 MCTS ——
   那一层是 critic 排序不可信（ρ=0.31–0.39），见
   `chinesechess/docs/agent_strength_eval_2026_12.md`（`leafHandBlend=1.0` 那一条已把
   agent 从 22.5% 提到 50.0%）。速度修好之后，"训练得更久"才真正有意义。
