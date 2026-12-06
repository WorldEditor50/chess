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
| `intlchess_gui.exe` | Qt6 图形界面(需要 `find_package(Qt6 Widgets)`) |

## 自检

```bat
build\test_intl_rules.exe            :: 全量 (含 depth 4 perft, ~0.12 s)
build\test_intl_rules.exe --quick    :: 跳过 depth>=4
build\test_intl_rules.exe --verbose  :: 打印每条 perft 读数
build\intlchess_gui.exe --selftest    :: GUI 冒烟: 点 e2 -> 点 e4 -> 断言棋谱出现 e4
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
| `src/intl_gui.cpp` | Qt6 前端 |
| `test/test_intl_rules.cpp` | 回归测试 |

## 已知限制

* AI 只有经典搜索,**没有**接强化学习;棋力未做 Elo 锚定。
* AI 在 UI 线程同步搜索(最长约 2 s),GUI 会短暂无响应。
* 撤销走"整盘重算哈希";深度 4 足够快,更深时会偏慢(可换增量方案)。
* 棋子字形依赖系统字体;字体缺了会退化成方框。
