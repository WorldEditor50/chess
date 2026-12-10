# 三个"工具头"的处置：util.hpp / cpuinfo.hpp / gpudevice.hpp（2026-12）

> 起因：用户问"`chinesechess/src/rl/util.hpp`、`gpudevice.hpp`、`cpuinfo.hpp` 需要迁移复刻过来吗"。
> 本文是那份评估的落地记录 —— **不是三个都搬**：一个只拆走算法无关的部分，一个原样搬，
> 一个不搬、改成框架的替代品。
>
> 结论摘要（探针读数都在本机的同一轮里取）：

| 文件 | 行数 | 结论 | 落点 | 闸门 |
|---|---|---|---|---|
| `util.hpp` | 541 | **不整体搬**，只拆"算法无关"的统计/one-hot/熵项 | `linalg/stats.h`、`linalg/matops.h`、`diagnostics/metrics.h` | `test_rlcore_util` 200 项，其中 **178 项逐位相同** |
| `cpuinfo.hpp` | 128 | **搬**（框架缺"运行期 CPU 读数"） | `facilities/cpuinfo.h` | `test_rlcore_cpuinfo` 15 项，与旧实现逐个相等 |
| `gpudevice.hpp` | 63 | **不搬**，改成框架侧一行摘要 | `backends/gpu/device_info.h` | `test_rlcore_deviceinfo` 12 项，摘要与独立参考实现逐字相同 |

---

## 1 现状测绘（实测，不是印象）

### 1.1 `util.hpp`（541 行）

- **已经被 rlcore 覆盖的部分**（约 60%）：`variance/covariance/mean/std` 一类在
  `linalg/stats.h` 与 `linalg/reduce.h` 里已有更强版本（带形状校验、累加到出参），
  `dot/norm` 在 `linalg`，`argmax/topk` 在 `linalg/matops.h`。
- **不能进框架的部分**（依赖"具体算法"）：`eGreedy`（探索率调度）在算法文件里有 **27 处**
  调用、`gumbelSoftmax` **8 处**，它们只有在"某个具体算法 + 该游戏的动作空间"这个上下文里
  才有意义。按 `scope_decision_2026_12_algorithms_stay_per_game.md`，这些**留在各自游戏**。
- **重复实现**：`Random` 与 `nn::Rng`（`model/param_initializer.h`）是同一套 LCG，
  搬过去只会多一份要同步的种子逻辑 ⇒ 不搬。
- **`clamp(Tensor&)` 有 bug**：只夹下界（`if (v < lo)`），上界没生效；仓库里 **0 个真实调用点**
  （引用只出现在它自己的定义与注释里）。⇒ 不搬、也不修（修了没人用，反而制造"看起来被维护"的假象）。

### 1.2 `cpuinfo.hpp`（128 行）

- rlcore **完全没有**"运行期读 CPU 指令集"的能力：`simdops::instructionSet()` 只回答
  "编译时开了哪套"，不回答"这颗 CPU 支不支持"。
- 棋侧在 3 处打印 `RL::cpuinfo::describe()`（面板/启动日志/基准探针头）。
- 它**不能**防住非法指令崩溃（那是编译期选项的事），价值是**可观测性**：
  一个"以为在跑 AVX2、其实在跑标量"的日志行，能省掉一整轮排查。

### 1.3 `gpudevice.hpp`（63 行）

- 全部内容就是"`probe()` 的一行摘要"。它当初单独存在的唯一理由是：`probe()` 的实现只在
  OpenCL 构建里编，而**要不要用设备**这个决定必须在纯 CPU 构建里也能编译。
- rlcore 已经有 `gpu::probe()`（`backends/gpu/backend.hpp`）和 `data_copy::available()`，
  再照抄一份 63 行胶水 = 两份格式化代码要同步 ⇒ **不搬**，在框架里给一个
  `gpu::deviceSummary()`，两个游戏都调它。

---

## 2 落点与契约

### 2.1 `linalg/stats.h`（追加）

| 函数 | 口径（与旧实现逐位一致的部分） |
|---|---|
| `varianceAround(x, mean)` | 除以 n（总体方差），不是 n−1 |
| `covariance(a, b)` | **不除以 n**（旧实现的语义，保留；需要归一化就自己乘） |
| `hmean/gmean` | `gmean` 的指数用 **double** 算（`exp(sum*log/n)` 若用 float 会差 1 ulp） |
| `moment3/moment4` | 中心矩，用 `varianceAround` 的同一个均值 |
| `gaussianPdf` | `exp(-0.5*z*z)/ (sigma*sqrt(2π))`，`sqrt` 与 `exp` 全用 double |
| `clipScalar` | 夹**两侧**（旧 `clamp(Tensor&)` 的 bug 不复刻） |

**有意偏离**：空张量时新实现 `throw`，旧实现返回 NaN。原因：NaN 会一路静默传播到损失里，
而"空张量"在本框架里永远是调用方的形状错误。已有的 `detail::requireStatsInput` 负责这件事。

### 2.2 `linalg/matops.h`（追加）

- `onehotOf(idx, n)`：返回新张量；`onehotTo(dst, idx)`：写进已有张量。
- **口径**：重复最大值取**第一个**（与旧 `onehot` 一致；不取"平均值"）。

### 2.3 `diagnostics/metrics.h`（追加"逐点项"）

`entropyTerm(p)`、`klTerm(p, q)`、`jensenShannon(p, q)` —— 这三个是"逐点"的，
批量的 `entropy/kl` 已经有了，逐点版本是为了让算法的 `L_aux` 能自己拼。
`entropyTerm` 里 `log` 的偏置必须是 **double 字面量** `1e-7`：
用 float 会在 1 ulp 上对不上旧实现（本轮真实踩过）。

### 2.4 `facilities/cpuinfo.h`（新文件，整份搬）

- 命名空间 `RL::cpuinfo`，与旧实现**同名同义**：将来棋侧把 `#include "rl/cpuinfo.hpp"`
  换成 `#include "facilities/cpuinfo.h"`，调用点一行不用改。
- 唯一允许的差异：`describe()` 里"怎么重建"的提示命令，宏名从 `CHESS_ENABLE_AVX2`
  换成 `RLCORE_ENABLE_AVX2`（框架的构建选项就叫这个名字）。
- 环境变量同时认新名与旧名（见 2.6）。

### 2.5 `backends/gpu/device_info.h`（新文件，替代 gpudevice.hpp）

把"两个不同的有没有"分开，因为它们在日志上的含义完全不同：

- `gpu::enumerable()` —— 枚举到 GPU 型 OpenCL 设备了吗（= `probe().available`，
  与旧 game 侧 `RL::gpu::deviceAvailable()` **完全同义**）；
- `gpu::usable()` —— 上下文/队列真的建起来了吗（= `data_copy::available()`）。
  **无条件下沉到 `data_copy`**，不按构建宏分叉：`device_buffer.cpp` 在
  `RLCORE_ENABLE_OPENCL=OFF` 时也照样编译（它是运行期加载），分叉反而会给出与实际能力
  不符的答案。
- `gpu::deviceSummary()` —— 一行字。有设备时含设备名/版本/CU/显存；没设备时含**原因**；
  **枚举到但上下文建不起来**时在尾部补 `(上下文不可用: <原因>)` ——
  否则日志上看不出"有设备却仍在跑 CPU"，这正是当初把 63 行胶水写出来的原因。

---

## 3 分阶段验收（每阶段都有可复跑的读数）

| 阶段 | 做了什么 | 验收 |
|---|---|---|
| 1 | `stats.h`/`matops.h`/`metrics.h` 追加，`test_rlcore_util` 建起来 | 200 项通过，其中 **178 项**与旧 `util.hpp` **逐位相同**（`(float)` 比较/`memcmp`）；同一轮打印最坏点 |
| 2 | `facilities/cpuinfo.h` + 环境变量改名 | `test_rlcore_cpuinfo` **15 项**：avx2/sse2/compiledSet/activeIsUsable 与旧实现逐个相等；`describe()` 逐字相同（差异只有宏名，闸门里做归一化）；`RLCORE_DOT4` 优先、`CHESS_DOT4` 仍认、都未设返回 −1 |
| 3 | `backends/gpu/device_info.h` | `test_rlcore_deviceinfo` **12 项**：`enumerable()==probe().available`、`usable()==data_copy::available()`、摘要与其**独立参考实现**逐字相同、没编设备时那句文案与旧实现逐字一致 |

### 3.1 逐位对拍是怎么做的（`test_rlcore_util`）

CMake 里用 `EXISTS` 探 `../chinesechess/src/rl/util.hpp`：

- 在 ⇒ 加该目录为 include、定义 `RLCORE_HAS_LEGACY_UTIL=1`、把 `util.cpp` 一起编进来，
  函数体内直接 `CHECK(nl::varianceAround(x,m) == (float)RL::variance(x,m))`；
- 不在 ⇒ 打印 `[SKIP]`，不编旧实现（框架单独 clone 出去也能构建）。

旧实现与新实现同在一个 TU 里时，靠**命名空间不同**（`RL::` vs `RL::linalg`）区分；
`cpuinfo` 这一项两边同名同命名空间，用 `#define cpuinfo legacy_cpuinfo` 把旧实现改名后对比
（同一 TU 里引入两份会 ODR 冲突）。

### 3.2 覆盖不到的分支必须写出来

`describe()` 的"编译集不可用"提示、`deviceSummary()` 的"没编设备后端"分支，在**本机
（AVX2 + RTX 4060）永远走不到**。两条都不用"能编译就算过"糊过去：
前者把文案拆成 `noDevicePrefix()/notCompiledReason()` 单独核对，后者在闸门里把宏名归一化后
与旧文案逐字比对。**覆盖率写在测试输出里**，不留在脑子里。

---

## 4 风险与边界

- **没有做**（明确不做，别以为是漏了）：
  - `util.hpp` 里的探索/采样（`eGreedy`/`gumbelSoftmax`/`epsilonSchedule`）—— 按
    `scope_decision_2026_12` 留在各自游戏；
  - `Random` —— 与 `nn::Rng` 重复；
  - `clamp(Tensor&)` —— 有下界 bug 且零调用点。
- **`cpuinfo` 不防崩溃**：它只报告"现在在跑哪套"，`/arch:AVX2` 编出来的二进制跑在老 CPU 上
  仍然会崩。要防那段，得做运行期分派（多编译一份标量内核 + 函数指针表），那是另一项活。
- **`device_info` 不代替 `A4`**：设备路径比 CPU 慢，默认关闭；这个头文件只让"为什么关着"
  在日志里能读出来。
- **`data_copy::available()` 与 `probe().available` 可能不一致**：闸门只要求各自与自己的
  权威来源一致，并把不一致**打印出来**（不强行统一，统一会把"有设备但建不起上下文"
  这个真实状态藏起来）。

---

## 5 本轮读到的数（同一轮、同一二进制）

```
test_rlcore_util        200 通过 / 0 失败   （其中 178 项逐位相同）
test_rlcore_cpuinfo      15 通过 / 0 失败   （本机 avx2Supported=1 sse2Supported=1 compiledSet=AVX2）
test_rlcore_deviceinfo   12 通过 / 0 失败   （probe().available=1 data_copy::available()=1
                                            摘要 "有: NVIDIA GeForce RTX 4060 [OpenCL 3.0 CUDA, 24 CU, 8187 MB]"）
```

`describe()` 在本机输出：`AVX2 kernels active (CPU supports AVX2)` —— 与旧实现逐字相同。
