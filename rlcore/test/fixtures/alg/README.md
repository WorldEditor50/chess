# `test/fixtures/alg/` —— 算法**契约样本**（不是框架能力）

这里放的是 2026-12 C12 落地的结果：用户口径 **"RL 算法留在游戏"** ⇒
`rlcore/src/alg/` 只保留**有生产消费者的算法骨架**（`selfplay.h/.cpp`，772 行，
国际象棋 `intl_train_main.cpp` 的唯一训练入口 + 象棋 `test_xiangqi_env_main.cpp`）。

下面七个文件原本在 `src/alg/`，实测 **0 个生产消费者**（只有自家闸门在 include）：

| 文件 | 行数 | 内容 |
|---|---|---|
| `i_algorithm.h` | 73 | 算法接口（`iAlgorithm`） |
| `sample.h` | 264 | 样本/批结构 |
| `batch.h` | 370 | 批组装与折扣默认值 |
| `td.h` | 126 | TD 目标（terminal / truncated 语义） |
| `bc.h` | 230 | 行为克隆 |
| `dqn.h` | 544 | DQN |
| `double_dqn.h` | 69 | Double DQN |
| **合计** | **1 676** | |

## 为什么搬走而不是删

评估（`docs/algorithm_scope_reassessment_2026_12.md` §4 R1）给了三个选项：
(a) 留在 `src/` 当"契约样本"；(b) 搬到 `test/` 当夹具；(c) 删除。
选 **(b)**：既不丢 243 项闸门（`test_rlcore_bc` / `test_rlcore_dqn` / `test_rlcore_td`）
钉住的契约样本，也不让 `src/` 显得比实际能力强 —— "框架里有 DQN"和
"框架里有一份 DQN 的参考实现、只有测试在用"是两件不同的事，后者才是事实。

## 纪律

* **不要**把这里的文件搬回 `src/`：搬回去之前，先给出 ≥1 个生产调用点
  （`rg 'include "(fixtures/)?alg/dqn.h"' src intlchess/src chinesechess/src` 必须非空）。
* 这三个测试的 include 是 `"fixtures/alg/xxx.h"`（相对本目录的 TU 解析）；
  文件之间的互相 include 已改成**平级文件名**（`"sample.h"` 而不是 `"alg/sample.h"`）。
* 两个反例闸门跟着改了扫描目录：
  `test_rlcore_bc` 的 [F] 节扫 `src/alg` + `test/fixtures/alg`（样本命中必须 0、
  文件数 ≥4 防"扫空目录"），`test_rlcore_td` 的 [F] 节扫 `test/fixtures/alg/td.h` /
  `batch.h`，`test_rlcore_dqn` 的 [I] 节扫 `test/fixtures/alg/{dqn,double_dqn}.h`。
