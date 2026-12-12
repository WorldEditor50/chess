# 未完成项与遗留问题（2026-12 收口快照）

> 本文是"接下来还有哪些事"的唯一入口，配套台账 `backlog_2026_12.md`：
> 状态读数看 **G27**（状态刷新索引）、**G28**（FD 缺口核实）、**G29**（slow 测试读数）。

## 一、执行顺序（已与用户确认，按此顺序做）

### 第一档 · 小改动可对拍

| # | 项 | 现状 | 落点 / 改法 |
|---|---|---|---|
| 1 | **A3** | `GpuMatrix::set()` 每步重传权重 | 训练循环开头 `set` 一次，之后只走设备侧 `rmsprop_update`；`test_gpu` 加"第二步不再上传"的计数器断言 |
| 2 | **B5** | `DeviceMoe::build` 对 Logistic / MLP 门控返回 false；aux 设备内核只支持 softmax 线性门控 | 先补 logistic 门控设备内核 + 分派，再补 MLP 门控（两层 GEMM + tanh） |
| 3 | **B6** | `DeviceTokenMoeFFN` 激活固定 GeLU | 激活做成模板/枚举参数，与 host 侧 Tanh/Relu 配置对齐后逐位对拍 |

### 第二档 · 两块 FD 闸门

| # | 项 | 现状 | 落点 / 改法 |
|---|---|---|---|
| 4 | **SAC critic 的 FD** | 上一版因**口径不同**回退：差分只取动作 2、没有熵项，读数 `\|num\|max=1.33e-01` vs `\|ana\|max=8.83e-02` | 先给 `RL::SAC` 加只读访问器（`alphaData()` / `gammaValue()`），让差分损失与 `accumulateGrad` 完全同口径：`y = r − γ·Σ_a π_a·(min_i Q_i(s',a) − α_a·log π_a)`，再把 `test_sac` 的 `[4b]` 写成真闸门 |
| 5 | **`test_mamba_fd`** | 全仓**没有任何 test/probe 引用 `MambaLayer`** | 新建目标 + CMake + ctest；它的反向是 BPTT 形态（`src/rl/mamba.h:151` 的 `backward(vector<Tensor> x, vector<Tensor> E)`）：逐时间步 forward → `Σ c·o` 损失 → 对单个权重中心差分，与累积梯度比对 |

### 第三档 · 结构性重构（单独排期）

- **C5** `layers/` 切 `policies/` 标签（切换点见台账 C5 行：`activation.h:31/113/123`、`transformer.h:56/110/134`、`token_moe.h:62`）
- **C6** `loss` 的归约标签接入（会动 6 个 loss 头）
- **C7** `EvalPlan` 偏移打包 / 分支合并建模
- **A1** LayerNorm 的 γ/β 与 3 个 bias 仍在主机标量
- **A2** 内核启动 10–19 µs 偏高（已 −29%，再压需大内核或命令缓冲）
- **A5** `EvalPlan` 只到槽级复用
- **B4** 设备侧 `TransformerEncoder` / `SeqTransformer` 的组装与对拍
- **D2''** 口径差异清单余项（GELU 已补 `layers::GeluErf`）
- **D3** 棋侧接线试点：`SparseMoE` → `layers::Moe`、`ConvResNetExpert` → `layers::ConvResNet`
- **D1b** `ppo.cpp` / `seq_transformer.hpp` 改走"只在编译不过处最小改动"

## 二、待验证 / 未收口（不是代码问题，但没有读数不能关）

| 项 | 现状 |
|---|---|
| `test_ppomcts` | **未收口**：1660 CPU 秒后 CPU 时间停滞（较长时间内仅增 9 s），已人工终止，ctest 记 `Failed 1668.81 s`。需加节级输出定位停滞点；不能确认"本来就慢"还是"切到 Seq 后真的有等待" |
| `test_sacaz` | **未跑**：不在 `slow` 标签里，TIMEOUT 已从 600 抬到 1800，本轮未执行 |
| `test_match` | 上次 390 项断言 / 0 失败，但那是在 `copyTo` 与 `ScaledConcat` 置零**之前**的代码状态，之后未复跑 |
| 权重兼容 / 棋力 | 默认专家 TB→Seq 后旧 TB 权重会被结构指纹拒载；**未做棋力回归**（只能证明梯度与更新数值正确） |
| **E2** | 已实测但**未修**：调阈值会在 5 个"引用乱码样例"的文档上误报 ⇒ 需"只统计源码行 / 排除示例块"的规则 |

## 三、需要人拍板

| 项 | 说明 |
|---|---|
| **C12** | "RL 算法只留游戏"这条判据是否成立：实测 `rlcore/src/alg/` 2448 行里 **772 行（`selfplay.h/.cpp`）就是 PPO/AZ 算法本体**，且 intlchess 在消费。**只做评估、不改代码** |
| `TransformerBlock` 类 | 默认已换 Seq，但 TB 类仍作为组件 + `test_transformer` 闸门 + `bench_ppo_backbone_tb` 的 A/B 对照存在。是否连类带测试/bench 删除 |

## 四、流程教训（每条都对应一次真实返工）

1. **补零 / 替换必须带上下文锚点**：`m.bg = Tensor(Units, 1);` 这类文本在 `concat.hpp` 出现 4 次，按文本匹配补 `zero()` 会补到别的类（`test_scaledconcat` 的 flake 就是这么来的，G25）。
2. **探针必须 `Random::setSeed`**：不播种时 `RL::Random` 用线程 id 哈希当种子，两次运行权重都不同（G14）。
3. **ctest 的 Passed 可能来自迁移前的陈旧 exe**：报读数前核对目标 exe 的 mtime；漏配 `chess_add_header_deps` 的 4 个目标已补（G16/G18）。
4. **`abort()` 的退出码是 3**：自定义"不适用"哨兵值不能用 3，已改用 42。
5. **台账文本走 PowerShell 字符串时要防转义**：`\u201c`、`\t` 曾被写坏（G23/G27 修过）。

## 五、当前可复跑的基线（任何改动后按此对照）

| 工程 | 读数 |
|---|---|
| chinesechess 全量构建 | **FAILED 0 / error 0** |
| chinesechess `ctest -j 4 -E "test_ppomcts\|test_dqnmcts$\|test_sacaz\|test_match"` | **39/39** |
| rlcore `ctest` | **44/44** |
| `ctest -L slow -j1` | test_pg 105 s / test_dqn 497 s / **test_dqnmcts 960 s**（此前被记 Timeout）/ test_evab 402 s 全通过；`test_ppomcts` 未收口 |
| 编码闸门 | 809 文件全绿 |
