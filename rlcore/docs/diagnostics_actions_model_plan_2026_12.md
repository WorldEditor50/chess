# 三个新模块的落地评估（规则 10）：`diagnostics/`、`actions/`、`model/`

> 用户 2026-12 指示：**完成**这三块。本文是动手前的四段评估（测绘 / 落点与契约 /
> 分阶段验收 / 风险与待决策），读数一律实测。
> 前置结论见 `backlog_2026_12.md` 的"建议顺序"与 `architecture.md` §1 的目标目录树。

---

## 0. 一句话结论

三块都是**纯加法**：不碰算法、不改现有默认路径的数值。`diagnostics/` 是"把 941 行已经
设计好的只读观测层搬进框架"；`actions/` 是"把架构文档里写了但目录不存在的契约补上"；
`model/` 是"把 5 处手抄初始化与 2 套存盘格式收敛成一个模块"。验收主力都是**逐值对拍**。

---

## 1. 现状测绘（实测）

| 对象 | 读数 | 备注 |
|---|---|---|
| `chinesechess/src/rl/diag.h` | **941 行**，只 include 6 个标准头（`<algorithm> <cmath> <cstddef> <cstdio> <limits> <string> <vector>`），棋类词命中 **16 行**（全在注释与 `GameStat` 的枚举说明里） | 作者本来就把它写成了"不依赖 Qt、不依赖 Tensor、只用 std 容器" —— 天生可搬 |
| 其中纯数学部分 | `entropy/CE/KL/variance/explainedVariance/CV/calibration/calibrationError/pearson/appendWindow/zFrom*` ≈ **380 行** | 可独立成 `metrics.h`，被 loss/stats 复用 |
| 其中记录与汇总 | `RootDiag/MoveBehavior/TrainDiag/GameStat/GameEndKind/Aggregates/CsvWriter` ≈ **560 行** | 与"棋"的唯一联系是注释里的名词 |
| `actions/` | **不存在**；现实是 `NetConfig.actionDim` 这个**隐式约定**（`nn/nn_net.h`），两侧各写一套：`chinesechess/src/rl/action_space.h` 83 行、`intlchess` 的 `nn_board::LegalSet`（from*to 双射） | 架构 §2.1/§3.4 要求"动作维度由 `ActionSpace` 注入"，目前只是口号 |
| `facilities/mask_bits.h` | 158 行（`MaskBits`：位图 + `fromMask/toMask` + `indices`） | `actions/` 应与它**并行**而不是重复 |
| 初始化手抄点 | `layers/linear.h`、`layers/moe.h`、`layers/recurrent/gru.h`、`layers/composite/seq_policy_value.h`、`layers/token_moe.h` 各自内联 `state*1664525+1013904223` 的 LCG | 同一序列被抄了 5 次，Xavier 的 `scale` 常量还各写一遍 |
| 存盘格式 | `nn/nn_net.cpp`（magic `ICNN` + config + 裸 float）与 `chinesechess/src/rl/weightio.hpp`（273 行）**两套**；`data/tensor_io.h` 另有单张量的 v1/v2 文本格式 | 三处各自加密/校验逻辑，缺"step/seed/metrics"元数据 |

## 2. 落点与契约

```
rlcore/src/
├── diagnostics/
│   ├── metrics.h        # 纯标量指标（std 容器，无 Tensor 依赖）：entropy/CE/KL/var/EV/CV/校准/pearson/zFrom*
│   └── diagnostics.h    # 记录结构（RootDiag/MoveBehavior/TrainDiag/GameStat/GameEndKind）
│                        #   + Aggregates（只累加不存历史）+ CsvWriter（宽表 / TB 长表）
├── actions/
│   └── action_space.h   # iActionSpace（游戏实现：actionDim + 名称）
│                        # FromToSpace（N×N 双射，国际象棋 64² / 象棋 90² 都可用）
│                        # contract(space, actionDim) —— 维度不符**响亮失败**
└── model/
    ├── param_initializer.h  # init::uniformSymmetric / xavierUniform / fill —— 与现有 LCG **逐位相同**
    └── checkpoint.h         # 统一检查点：v2（magic+metadata+张量表+CRC）写出；**v1（ICNN）读入兼容**
```

契约要点：

1. **`diagnostics/` 不含游戏语义**：`GameStat::result` 是调用方定义的整数码（不再写
   `Chess::RESULT_*`），`GameEndKind` 保留但说明是"训练侧口径，由调用方填充"。
2. **`actions/` 只提供接口与通用实现**：游戏侧继续实现自己的 `LegalSet`，但把
   `actionDim` 从"约定"变成 `ActionSpace` 的返回值；`NetConfig` 增加可选的
   `const ActionSpace*`，`makeNet` 在两者不一致时**抛异常**。
3. **`model/param_initializer` 必须与现有实现逐位相同**（同一 LCG、同一常量、同一
   元素顺序）；做之前先把若干层的参数值钉成夹具，改完逐字节比。
4. **`model/checkpoint` v2 带元数据与 CRC**；v1 读出兼容（`test/data/golden_*.dat` 就是
   v1 文件，天然是兼容性闸门）。

## 3. 分阶段计划与验收（每阶段一个提交）

| 阶段 | 内容 | 验收（可复跑读数） |
|---|---|---|
| **A** | `diagnostics/metrics.h` + `diagnostics/diagnostics.h` | ①**与旧 `diag.h` 逐值对拍**（测试里直接 include 旧头，只在它存在时编进来）：纯函数在随机 + 退化输入上**逐位相同**；②手算钉子（均匀分布熵 = ln n、KL ≥ 0、EV 完美 = 1、校准误差 = 0、`qForParent` 取负…）；③退化路径（空/全 0/NaN → 0）；④反例扫源码：`diagnostics/` 里不得出现 `Chess/Board/8100/4096` |
| **B** | `actions/action_space.h` + `NetConfig` 接线 | ①`FromToSpace(8)` 的 64 个动作下标双射（encode∘decode = 恒等，越界响亮失败）；②`contract()` 维度不符抛异常；③`makeNet` 用错维度时抛异常、用对时正常 |
| **C** | `model/param_initializer.h`（改 5 处调用点）+ `model/checkpoint.h`（v2 写 / v1 读） | ①初始化：改前后**逐字节相同**（夹具 `test/data/init_pins.txt` 由改前代码生成）；②checkpoint：v2 往返逐字节 + 元数据往返 + **v1 夹具能读**（`golden_{mlp,tf,moe}.dat`）+ 损坏文件响亮失败 |

## 4. 风险与待决策

| # | 风险 | 处理 |
|---|---|---|
| R1 | 旧 `diag.h` 将来被删/改名，逐值对拍会失效 | 测试用 `#ifdef RLCORE_HAS_LEGACY_DIAG` 守卫（CMake 探测文件是否存在），缺失时打印 SKIP 而不是失败；手算钉子独立于它 |
| R2 | 初始化 refactor 改变默认数值 ⇒ 所有"同种子可复现"的既有测试漂移 | 先钉夹具再改；改完逐字节比；全套 ctest 复跑 |
| R3 | `checkpoint` v2 与旧 v1 双格式并存期间，两侧写谁？ | **写出 v2，读入 v1+v2**；`nn::INet::save` 改走 v2，`load` 保留 v1 分支（夹具验证） |
| R4 | `actions/` 是否要模板化（编译期维度）？ | 不做：两个游戏的动作空间都是运行期规模（64²/90² 由棋盘尺寸决定）。"编译期约束"落在**接口层**：`iPolicyValueNet`/`INet` 只认 `ActionSpace`，不再接受裸 int 的隐式约定 |
| R5 | `diagnostics` 与 `loss/`、`BatchStats` 的边界 | `loss/` 是"可微目标"，`diagnostics` 是"只读读数"；`BatchStats` 是**批装配**的计数，不动 |

---

## 5. 本轮已落地的读数（逐阶段回填）

### 阶段 A · `diagnostics/`（提交 `ad524e0`）

- 新增 `src/diagnostics/metrics.h`（纯标量）+ `diagnostics.h`（记录/汇总/CSV），共 ≈940 行。
- `test_rlcore_diagnostics` **2734 项全绿**，其中**与旧 `diag.h` 逐位对拍 2651 个读数全部相等**
  （熵/CE/KL/方差/EV/CV/校准桶/校准误差/pearson/zFrom\* 三口径/appendWindow/qForParent/
  ValueDiag 全字段；17 组输入交叉组合）。
- 反例闸门：`diagnostics/` 里没有棋类常量/类型（裸词 `Board` 会误报 `TensorBoard`，
  已改成 `Board::` 等精确形式）。
- 旧头缺失时该段自动 SKIP（CMake 探测），手算钉子不受影响。

### 阶段 B · `actions/`（提交 `ad524e0` 之后同一轮）

- 新增 `src/actions/action_space.h`：`iActionSpace` / `FromToSpace` / `contract()`。
- `nn::NetConfig` 增加可选 `const iActionSpace *actionSpace`；`makeNet` 在维度不符时**抛异常**。
- `test_rlcore_actions` **24 项**：64²/90² 全空间 encode∘decode 恒等、越界 4 例响亮失败、
  维度错配 makeNet 抛异常且错误信息含两侧数值、策略头宽度 = actionDim、反例（无具体维度常量）。

### 阶段 C · `model/`（同一轮）

- `param_initializer.h`：`Lcg` + `nextUnit/uniformSymmetric/uniformRange/xavierUniform`；
  **11 处手抄 LCG 全部收敛**（linear / moe / token_moe / conv ×2 / seq_transformer /
  transformer_encoder / gru / lstm / composite）。种子解析留在调用点（各层默认种子不同）。
- `checkpoint.h`：v2 写出（magic `RLCK` + 元数据 + 张量表 + 每张量 CRC32）、v1(`ICNN`) 读入；
  `nn::INet::save` 改走 v2，`load` 先试 v2 再退 v1。
- `test_rlcore_model` **51 项**：
  * **初始化逐位不变**：10 条夹具（重构前生成、提交为 `test/data/init_pins.txt`）全部相等
  * `init::` 原语与手写参考逐位相同（4 种子 × 3 尺度 + 区间 + 状态推进）
  * checkpoint v2 往返逐字节 + 5 条元数据原样 + 损坏一个字节被 CRC 拦下（错误信息含张量名）
    + 截断一半失败
  * v1 ICNN 仍可读（94 个 float 逐字节）
- 交叉回归：`test_rlcore_composite` 的 v1 夹具（`golden_*.dat`）经新版 `INet::load` 仍通过；
  intlchess 7/7 复跑通过。

### 收口读数

`ctest`：rlcore **39/39**（连跑 3 轮全绿，新增 `rlcore_diagnostics` / `rlcore_actions` /
`rlcore_model` 三套）；intlchess **7/7**；编码闸门见台账。

