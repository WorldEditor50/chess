# intlchess - 国际象棋 (独立模块)

一个**不依赖主工程、不依赖 Qt(图形界面除外)** 的国际象棋实现:完整 FIDE 规则内核 +
经典 alpha-beta AI + 命令行对弈 + Qt6 图形界面。

> 与仓库根目录的中国象棋程序(`src/chess.*`)是**两套独立的东西**,共用零行代码。
> 设计动机与取舍见 `docs/rl_eval_and_intlchess_plan_2026_12.md` §4。

---

## 构建

```bat
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
C:\Qt\Tools\CMake_64\bin\cmake.exe -S . -B build -G Ninja ^
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=C:/Qt/6.9.2/msvc2022_64
C:\Qt\Tools\CMake_64\bin\cmake.exe --build build
```

只要命令行版时加 `-DINTLCHESS_BUILD_GUI=OFF`(找不到 Qt6 时也会自动跳过 GUI)。

产物:

| 目标 | 说明 |
|---|---|
| `intlchess_cli.exe` | 命令行对弈(人机 / 机机 / 指定 FEN / `--perft`) |
| `test_intl_rules.exe` | 规则与搜索回归测试(190 条断言 + 20 条 perft 基准) |
| `intlchess_gui.exe` | Qt6 图形界面(需要 `find_package(Qt6 Widgets Concurrent)`) |
| `intlchess_gui_selftest.exe` | 控制台版 GUI 冒烟测试(能看到断言文字, GUI 本身是 WIN32 子系统) |

## RL agent (PPO · MCTS · AlphaZero · MoE · SeqTransformer/MLP)

模块里有一套**自研、纯 C++17、无外部依赖**的神经/搜索栈 (设计与逐项读数见
`docs/agent_design.md`):

| 组件 | 说明 |
|---|---|
| `nn_tensor` / `nn_layers` | 稠密张量、Linear/LayerNorm/多头注意力/FFN(手写解析反向, 有数值梯度对照) |
| `nn_net` | 三种骨干: **MLP** / **SeqTransformer**(64 格 token) / **MoE**(8 专家 top-2 路由) |
| `nn_board` / `nn_encode` | **4096 (from*64+to) 双射**动作空间 + 64×20 平面状态编码 |
| `intl_chess_env` | `IGameEnv` 适配器: 把棋盘/合法集/终局包成共用层认识的接口 |
| `intl_*_main` | `intlchess_train` / `intlchess_eval` 两个命令行 |

**搜索与训练器不在本模块**: 它们在共用层 `rlcommon/src/search/mcts` 与
`rlcommon/src/alg/selfplay` —— 2026-12 起 `nn_mcts` / `nn_train` 两份实现已删除,
CLI(`rl:`)、GUI 下拉、`intlchess_eval`、`intlchess_train` 用的是同一棵树与同一个训练器。

```bat
:: 冒烟训练 (2 局 x 16 sims x 1 epoch, 几秒)
build\intlchess_train.exe --quick --backbone mlp

:: 正常训练 (MLP + AlphaZero; 40 局 x 128 sims 约 6 分钟)
build\intlchess_train.exe --backbone mlp --trainer az --games 40 --sims 128 --epochs 6 ^
    --eval 10 --out model_az_mlp.dat

:: 用训练好的模型评估: A=AB 深度2, B=RL
build\intlchess_eval.exe --a ab:2 --b rl:model_az_mlp.dat:mlp:sims=32 --games 20
```

`rl:` 这一路已经接进 `intlchess_cli` 的 `--white/--black` (例如
`--black rl:model_az_mlp.dat:mlp:sims=64`), 于是人机/机机对弈都能用 RL 模型。

⚠ **诚实读数**: 训练链路完整可复现 (ctest 里 3 骨干 × 2 目标全过), 但本机训出的
小模型**还不强** —— AB(depth=2) 仍以 4:0 赢它。要更强需要 10⁴~10⁵ 局自对弈 +
更大的网 + 更多模拟 (CPU 上数小时到数天), 见 `docs/agent_design.md` §7。
## 自检

```bat
build\test_intl_rules.exe            :: 全量 (含 depth 4 perft, ~0.12 s)
build\test_intl_rules.exe --quick    :: 跳过 depth>=4
build\test_intl_rules.exe --verbose  :: 打印每条 perft 读数
build\intlchess_gui_selftest.exe      :: GUI 冒烟(控制台): 点击/走子/悔棋/跳转/新局
ctest --test-dir build --output-on-failure
```

perft 对的是 Chess Programming Wiki 的公开基准(开局 4 层 197,281;Kiwipete 3 层 97,862;
pos3 4 层 43,238;pos4/pos5/pos6 各 2-3 层),**一条对不上就非零退出** —— 这是规则层的硬闸门。
GUI 冒烟钉的是"点一下真的会走棋",不能替代人眼看渲染。

## 对弈

```bat
:: 我执白, 黑方 AI 搜 4 层, 每手最多 2 s
build\intlchess_cli.exe --black ai:4 --time 2000

:: 机机对弈
build\intlchess_cli.exe --white ai:3 --black ai:4 --time 1500

:: 从残局开始 + 先走几步
build\intlchess_cli.exe --fen "8/8/8/8/8/8/8/K6k w - - 0 1" --moves "a1b1"

:: 只做 perft
build\intlchess_cli.exe --perft 4
```

对局中的命令:`?` 列合法走法、`悔棋`、`记录`、`fen`、`eval`、`hint`、`深度 <n>`、`新局`、`help`。

走法输入:坐标式 `e2e4` / `e7e8q`,或 SAN:`e4` / `Nf3` / `O-O` / `exd5` / `e8=Q` / `Nbd2`。

## 图形界面

```bat
build\windeployqt.exe --no-translations build\intlchess_gui.exe   :: 只需要跑一次
build\intlchess_gui.exe
```

点自己的子 → 高亮它所有合法落点 → 点落点落子;升变时弹四选一;右侧有模式(我执白/我执黑/机机)、
AI 深度、悔棋、提示、走法记录(SAN)。

## 图形界面 (intlchess_gui)

结构参照中国象棋主窗口 (`src/mainwindow.{h,cpp,ui}` + `src/chessboard_render.cpp`):

| 区域 | 内容 |
|---|---|
| 左侧 | 木质棋盘(高 DPI): 选中/上一步/将军三色高亮、合法落点提示、**拖拽走子**、翻转、思考覆盖层 |
| 右侧上 | 局面: 轮到谁 / 是否被将 / 第几回合 / 静态评估 / 子力差 / FEN |
| 右侧中 | 双方 agent 下拉框(人类 / AB 四个深度 / 随机 / `models/` 里的 RL 模型)、思考时限 |
| 右侧下 | 走法记录(SAN, **点击跳转**) + 上一手/下一手/首尾导航 + **棋谱库**(保存/载入/删除) |
| 菜单 | 对局 / 视图(翻转、复制 FEN) / 棋谱库 / 帮助 |
| 工具栏 | 新局 / 悔棋 / 重做 / 提示 / 翻转 / 复制 FEN / 保存本局 |

两个关键实现点:

1. **AI 在后台线程** (`QtConcurrent`), 界面不卡; 用 generation 计数丢弃
   "悔棋/新局之后才回来的过期结果"。
2. **悔棋只退局面、不删着法记录**; "重做/跳转"从着法记录按 UCI 重放 ——
   所以"悔到第 3 手再前进"也成立。

棋谱库存成纯文本 `intlchess_games.tsv`(一行一局: 时间/结果/手数/UCI 着法/终局 FEN),
载入时逐手重放; 没有 SQLite 依赖。

```bat
build\windeployqt.exe --no-translations build\intlchess_gui.exe   :: 只需一次
build\intlchess_gui.exe

:: GUI 冒烟测试 (控制台版, 能看到断言文字)
build\intlchess_gui_selftest.exe   :: 点 e2 -> e4 -> 悔棋 -> 跳开局 -> 新局
```
## 代码地图

| 文件 | 内容 |
|---|---|
| `src/intl_board.h/.cpp` | 0x88 棋盘、走法生成、合法性、终局、Zobrist、perft |
| `src/intl_eval.cpp` | 评估:材质 + 位置表 + 象对 + 残局驱动 |
| `src/intl_notation.h/.cpp` | SAN 生成/解析 + 坐标记谱 |
| `src/intl_search.h/.cpp` | 迭代加深 alpha-beta:PV 表 / 置换表 / 静态搜索 / LMR |
| `src/intl_players.h/.cpp` | 人 / 引擎(薄层:只回答"这一手走什么") |
| `src/intl_game.h/.cpp` | 对局控制:历史 / 悔棋 / 三次重复 / 终局 |
| `src/intl_console_main.cpp` | 命令行前端 |
| `src/gui_main.cpp` | GUI 入口 (WIN32 子系统) |
| `src/gui_mainwindow.{h,cpp}` | 主窗口: 菜单/工具栏/双方选择/走法记录/棋谱库/异步 AI |
| `src/gui_board.{h,cpp}` | 棋盘控件: 木质棋盘/高 DPI/选中与将军高亮/落点提示/拖拽/思考覆盖层 |
| `src/gui_widgets.{h,cpp}` | 思考指示条(旋转粒子+呼吸点) / 走法列表(点击跳转) |
| `src/gui_selftest*.{h,cpp}` | GUI 冒烟测试 (GUI 内 + 独立控制台入口) |
| `test/test_intl_rules.cpp` | 回归测试 |

## 已知限制

* AI 只有经典搜索,**没有**接强化学习;棋力未做 Elo 锚定。
* AI 搜索在后台线程 (QtConcurrent), UI 不再卡; 但"悔棋/新局"期间回来的过期结果靠 generation 计数丢弃。
* 撤销走"整盘重算哈希";深度 4 足够快,更深时会偏慢(可换增量方案)。
* 棋子字形依赖系统字体;字体缺了会退化成方框。
