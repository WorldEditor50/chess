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
* 反向里还有三处单样本退化形状**本轮没动**（都在 `attention.hpp` / `layer.h` 的 v2 重写里）：
  `matmulNtAcc` 的 `M==1 且 N>1`（`dz_hat = e·vᵀ`）、`Softmax::jacobian` 的稠密 `dk×dk`
  （dk=420 ⇒ 176k 项）若仍被调用、以及每层 `Tensor::zeros(Shape{…})` 的临时分配
  （v2 的 Shape 是 `std::vector<int64_t>`，反向每步几十次 ⇒ 堆压力）。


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

1. **训练侧剩 1.97×（全在反向）**：`probe_tb_fwd_bwd` 把账摊开了 —— 前向 4.95 ms 已与
   main 同档，**反向 30.6 ms**。三个候选（按我读代码的判断排序）：
   a. `matmulNtAcc` 的 `M==1 且 N>1`（`dz_hat = e·vᵀ`，MHA 反向）：`mm_ikjk` 的
      `mmShapeOk` 要求 zRow≥32 ⇒ M=1 掉标量；可加"行向量 × 矩阵"的 axpy 路径
      （对 B 的行做 SAXPY，同 §3.1b 的写法方向相反）；
   b. `Softmax::jacobian` 的稠密 `dk×dk`（420² = 176k 项，且用的是带边界检查的 `.at()`）——
      先确认 `MultiHeadAttention::backward` 是否还调它（`backward_jacobian` 是遗留路径，
      注释写着"用 backward() 代替"）；
   c. 每层 `Tensor::zeros(Shape{…})` 的临时分配（v2 的 Shape 是 `std::vector<int64_t>`，
      单样本反向每步几十次）。
2. **`PPO_SIMS = 1600` 与单次模拟成本的乘积**：即使回到 main 的 4.5 ms/模拟，
   TB 骨干一步也要 7 s。界面若按时间预算，应显式换算成"预算内能完成的模拟数"，
   并把"实际做了多少次模拟"打进诊断（已有 `m_priorCacheMisses` 这类计数可复用）。
3. **棋力本身**：等模拟数下 current 与 main 一致，两者都还输给 `AB(depth=2)` 与纯 MCTS ——
   那一层是 critic 排序不可信（ρ=0.31–0.39），见
   `chinesechess/docs/agent_strength_eval_2026_12.md`（`leafHandBlend=1.0` 那一条已把
   agent 从 22.5% 提到 50.0%）。速度修好之后，"训练得更久"才真正有意义。
