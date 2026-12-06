# rlcommon - 两个游戏共用的深度学习 / RL 算法层

中国象棋 (`src/rl/`) 与国际象棋 (`intlchess/`) 的 RL 算法共用这一层。

> 方案与迁移进度: `docs/rlcommon_shared_layer_plan_2026_12.md`

## 铁律

**本目录的任何文件都不允许 `#include` 游戏头文件。**
`Chess` / `Step` / `Board` / `Move` / `LegalSet` 出现在 `rlcommon/` 里就算回归。

## 现在有什么

```
src/nn/                 神经内核 (从 intlchess/src 迁入)
  nn_tensor.{h,cpp}     张量 + 可复现 Rng
  nn_layers.{h,cpp}     Linear / LayerNorm / 多头注意力 / FFN
  nn_net.{h,cpp}        MLP / SeqTransformer / MoE 三种骨干 + 权重持久化
src/env/
  ienv.h                IEnv / IGameEnv: 游戏无关的一步交互接口
test/
  test_rlcommon_env.cpp "只认识 IEnv" 的循环能把一局走完 (契约回归)
  test_rlcommon_nn.cpp  神经内核冒烟 (三种骨干 / 确定性 / 往返)
```

## 构建与测试

```bat
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

作为子项目被 include 时设 `-DRLCOMMON_BUILD_TESTS=OFF`(国际象棋的 CMake 已经这么做,
避免测试名与它的 ctest 冲突)。

## 怎么被别人用

- 国际象棋: `intlchess/CMakeLists.txt` 里 `add_subdirectory(../rlcommon)` 并链接 `rlcommon`;
  代码里 `#include "nn/nn_net.h"`, 用 `rlcommon::nn::` 命名空间。
- 中国象棋: 下一阶段接入(见方案文档 S7), 目标是 `src/rl/` 只保留"象棋特有的
  编码/动作空间/奖励", 张量/层/训练器从本层来。

## 扩展规矩

- 加新算子/新层 → 放进 `src/nn/`, 并补 `test_rlcommon_nn` 的断言。
- 加新算法 (PPO/SAC/DQN…) → 放进 `src/alg/`, 接口只用 `IEnv`/`IGameEnv`。
- 任何"为了某个游戏方便"而加的快捷方式 → 拒绝, 放回那个游戏自己的 adapter。
