# rlcore - 两个游戏共用的深度学习 / RL 内核层

中国象棋 (`chinesechess/src/rl`) 与国际象棋 (`intlchess/`) 的 RL 共用这一层。
**GPU / SIMD 优化最终都收拢到这里**，算法与组件按类实现、可任意组装。

> 目标架构与类契约: `docs/architecture.md`（参考 MetaNN 的目录组织，`AGENTS.md` 规则 9 的展开）
> 从 `chinesechess/src/rl` 迁入的路线与可行性再评估: `docs/migration_from_srcrl_2026_12.md`
> 张量重设计（参考 `E:\home\code\simple-tensor`，评估稿）: `docs/tensor_design_2026_12.md`
> 共用层的来历与迁移进度: `docs/rlcore_shared_layer_plan_2026_12.md`

## 铁律

**本目录的任何文件都不允许 `#include` 游戏头文件。**
`Chess` / `Step` / `Board` / `Move` / `LegalSet` 出现在 `rlcore/` 里就算回归。
同理：不许依赖 Qt，不许硬编码动作维度（如 8100 —— 由游戏侧 `ActionSpace` 注入）。

## 现在有什么（迁移进行中）

```
src/nn/                 神经内核 (从 intlchess/src 迁入)
  nn_tensor.{h,cpp}     张量 + 可复现 Rng
  nn_simd.{h,cpp}       点积/逐元素的 AVX2 通道 + **标量对照通道**
                        (运行时 RLCORE_NO_SIMD=1 切回标量, 一次运行就能量比值)
  nn_layers.{h,cpp}     Linear / LayerNorm / 多头注意力 / FFN
  nn_net.{h,cpp}        MLP / SeqTransformer / MoE 三种骨干 + 权重持久化
                        (+ MoE 负载均衡损失 moeAuxLoss/backwardMoeAux)
src/data/               张量 (T1; 参考 simple-tensor 的 Storage + 零拷贝视图)
  shape.h               Shape / Stride (std::array + rank; 超秩响亮失败; 秩 1 也校验步长)
  storage.h             Block / Storage (引用计数 + version 别名保护 + 32B 对齐分配)
  tensor.{h,cpp}        Tensor: view/reshape/transpose/permute/slice/squeeze/unsqueeze/
                        broadcastTo + contiguous()/clone() + to(Device)/deviceHandle()
src/data_copy/          设备维度 (T3): OpenCL 运行期加载, 无 SDK 依赖
  device_buffer.{h,cpp} allocDevice/releaseDevice/uploadDevice/downloadDevice + 统计
src/backends/gpu/       设备后端内核 (T3 从 chinesechess/src/rl/gpu 迁入, namespace rlcore::gpu)
  backend/block/mlp/ppo + opencl_dyn.hpp
src/env/
  ienv.h                IEnv / IGameEnv: 游戏无关的一步交互接口
src/search/             游戏无关的 PUCT 骨架 (S6)
  mcts.{h,cpp}          Evaluator / NetEvaluator / RolloutEvaluator,
                        SearchOptions / SearchResult / searchPuct,
                        terminalValueFor (终局值换算, 全仓只此一处)
src/alg/                训练循环 (S5)
  selfplay.{h,cpp}      自对弈 + Adam + 落盘; AlphaZero / PPO 两种目标
test/
  test_rlcore_env.cpp "只认识 IEnv" 的循环能把一局走完 (契约回归)
  test_rlcore_nn.cpp  神经内核冒烟 (三种骨干 / 确定性 / 往返)
  test_rlcore_search.cpp
                        玩具环境(取石子: 每次取 1..3, 取最后者胜)测 PUCT:
                        一步杀/必败局/π 目标/同种子确定/收敛表
  test_rlcore_alg.cpp PPO 裁剪目标的梯度(数值差分) + GAE(手算级数)
  test_rlcore_tensor.cpp
                       张量语义: 形状/步长/索引映射(== posOf 公式)/视图/广播/别名/版本;
                       形状表迁移自 chinesechess/test 的 probe_matmul64_bitexact /
                       probe_gemv_bits / probe_alloc (1308 条断言)
  test_rlcore_ops.cpp      逐元素/统计/矩阵小工具 (L1-L3) + 采样 (L4): 见 rlcore/src/linalg/
  test_rlcore_io.cpp       权重 save/load 往返: v2 逐位无损(含 NaN/Inf/-0)、v1 十进制兼容、
                           损坏(CRC/截断)响亮失败、多张量行序
  test_rlcore_device.cpp
                       设备维度: CPU -> GPU -> CPU 往返逐位相同 + 统计/负路径
                       (真机 RTX 4060 上 5851 条断言; 没设备时显式 SKIP)
```

**目标布局**（`docs/architecture.md` §1，参考 MetaNN 的
`data / data_copy / evaluate / facilities / operation / layers / policies / model` 分区）：

```
data/  data_copy/  evaluate/  operation/{math,tensor,nn}/  backends/{simd,gpu}/
facilities/  policies/  layers/{math,nn,tensor,conv,moe,recurrent,composite}/
model/{param_initializer,weight_cont,optimizer}/  loss/  alg/  search/  env/  actions/
```

迁移按 `docs/migration_from_srcrl_2026_12.md` 的 P1–P5 走：**先后端（simd+gpu）→ 再统一张量 →
组件类化 → 骨干与计算图 → 算法与 `ActionSpace`**；每一步默认路径逐位不变。

### 搜索的三条口径 (写进代码也写进测试)

1. **值一律是"该节点走子方视角"**; 选择时换成父方视角 (`q = -childValue`)。
   全树只有 backup 一处翻号。
2. **终局只认 `IGameEnv::result()`** —— 不用"王还在不在"这种便宜判据;
   和棋必须与"进行中"分开。
3. **先验在合法动作上归一**; 没有先验时退化为均匀 (否则探索项 u≈0,
   未访问兄弟会与已访问节点打平, 搜索退化成"只看第一个孩子")。

`RLCORE_MCTS_DBG=1` 会打印根节点各分支的 prior/访问数/Q, 排查"搜索认为某手值多少"
时最直接。

## 构建与测试

```bat
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure

:: SIMD: 默认开 (MSVC /arch:AVX2); 运行时可用 RLCORE_NO_SIMD=1 退回标量
:: 想要一个"没有 AVX2 的老 CPU 也能跑"的构建: -DRLCORE_ENABLE_AVX2=OFF
:: 设备后端 (T3): 默认开 (OpenCL 运行期加载, 无需 SDK); -DRLCORE_ENABLE_OPENCL=OFF 即不编译设备内核
:: 没有 GPU/驱动的机器上 to(GPU) 会响亮失败并留在主机侧, 不会崩
```

作为子项目被 include 时设 `-DRLCORE_BUILD_TESTS=OFF`(国际象棋的 CMake 已经这么做,
避免测试名与它的 ctest 冲突)。

## 怎么被别人用

- 国际象棋: `intlchess/CMakeLists.txt` 里 `add_subdirectory(../rlcore)` 并链接 `rlcore`;
  代码里 `#include "nn/nn_net.h"` / `#include "search/mcts.h"`, 用 `rlcore::` /
  `rlcore::nn::` 命名空间。环境侧只看 `intlchess/src/intl_chess_env.{h,cpp}`
  (`ChessEnv : rlcore::IGameEnv`), 训练入口 `intlchess_train` 已改走
  `rlcore::makeTrainer(cfg, net, envFactory)`。
- 中国象棋: 下一阶段接入(见 `docs/migration_from_srcrl_2026_12.md`), 目标是
  `chinesechess/src/rl/` 只保留"象棋特有的编码/动作空间/奖励与接线",
  张量/层/搜索/训练器从本层来。

## 扩展规矩

- 加新算子/新层 → 放进 `operation/` 与 `layers/` 的**同构子树**里, 并补对应测试断言。
- 加新算法 (PPO/SAC/DQN…) → 放进 `alg/`, 接口只用 `IEnv`/`IGameEnv` + 组件类。
- 改搜索的语义 → **先补 `test_rlcore_search` 的断言再改**; 那 83 条断言里
  每一条都对应过一个真实 bug (见 `docs/rlcore_shared_layer_plan_2026_12.md` §4.1)。
- 任何"为了某个游戏方便"而加的快捷方式 → 拒绝, 放回那个游戏自己的 adapter。
