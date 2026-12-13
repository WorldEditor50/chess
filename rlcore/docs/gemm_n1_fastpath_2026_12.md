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

### 3.2 修复后读数（同一轮、交替）

| 读法 | main | current 修前 | current 修后 | 修后/main |
|---|---|---|---|---|
| TB 搜索 ms/模拟 | 4.49 | 29.41 | **4.96** | **1.10×** |
| MLP 搜索 ms/模拟 | 0.104 | 0.301 | 0.237 | 2.3× |
| `bench_ppo_vs_ab` ms/步（sims=40） | 185–192 | 1244 | **202–211** | **1.09×** |
| TB 训练 ms/批 | 2501 | 11167 | 7868 | **3.15×** |
| MLP 训练 ms/批 | 81 | — | 267 | 3.3× |

**推理侧已回到与 main 持平（1.09×）**；训练侧仍有 **3.15×** 待查（下一个候选：
`matmulAcc` 的 **M==1 且 N>1** 形状 —— 反向里 `dX = dY·W` 就是它；以及 MHA 反向的
softmax 雅可比；见 §5）。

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

1. **训练侧 3.15×**：反向里 `dX = dY·W` 是 `C(1×N) += A(1×K)·B(K×N)`（M==1、N>1），
   同样过不了 `mmShapeOk`（zRow=1）。要么加"行向量 × 矩阵"的 gemv+转置内核，
   要么让 `Linear::backward` 用 `matmulNtAcc`（需要权重转置视图）。
2. **MHA 反向的 softmax 雅可比**：`Softmax::jacobian` 是 `dk×dk` 稠密（dk=420 ⇒ 176k 项），
   而生产只用到它的转置乘 —— `jacobian_transpose_mul` 已经是 O(N)，检查 TB 反向是否仍走稠密版。
3. **`PPO_SIMS = 1600` 与单次模拟成本的乘积**：即使回到 main 的 4.5 ms/模拟，
   TB 骨干一步也要 7 s。界面若按时间预算，应显式换算成"预算内能完成的模拟数"，
   并把"实际做了多少次模拟"打进诊断（已有 `m_priorCacheMisses` 这类计数可复用）。
