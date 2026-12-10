# ============================================================================
#  intlchess/CMakeLists.txt - 国际象棋模块 (独立工程, 不依赖主工程与 Qt)
# ============================================================================
#
#  独立的原因:
#    * 主工程 CMakeLists.txt 有 18 万行、一千多个目标, 加一个模块会把
#      配置时间再拉长;
#    * 本模块的目标是"一个无依赖、可在任何 C++17 编译器上验的规则内核",
#      与主工程的 Qt6 依赖解耦之后, 它的 perft 自检可以在没装 Qt 的机器上跑。
#
#  构建 (从本目录):
#    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
#    cmake --build build
#    ctest --test-dir build --output-on-failure
#
#  也可以从仓库根用 -DINTLCHESS_BUILD_DIR=<dir> 让它和主工程共用同一个构建目录
#  (本模块不读取主工程的任何变量)。
# ============================================================================
cmake_minimum_required(VERSION 3.16)
project(intlchess CXX)

# --- 让 ninja 记到头文件依赖 (本机 cl.exe 的 /showIncludes 前缀是中文) ---
# 现状: CMake 探测这个前缀时按 ANSI 读了一串 UTF-8 字节, 记下来的是乱码,
# 于是 ninja 匹配不上编译器的输出 -> **一个头文件依赖都记不到** (`ninja -t deps`
# 显示 "#deps 0")。后果极阴险: 改了 .h 之后 `cmake --build` 显示 "no work to do",
# 二进制还是旧的, 还会被误判成"代码有 bug"(本轮实测坑了三次: 一次链接错误找不到
# 定义, 一次 Sample 结构体布局不一致 -> 访问越界 0xC0000005)。
# 修法: 把前缀写成编译器真正输出的那串字节 (CMakeLists 是 UTF-8, 写进 build.ninja
# 也是那串 UTF-8 字节, 与 cl.exe 的输出逐字节相同)。
if (MSVC AND CMAKE_GENERATOR MATCHES "Ninja")
    set(CMAKE_CL_SHOWINCLUDES_PREFIX "注意: 包含文件:  ")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if (MSVC)
    add_compile_options(/W3 /utf-8)
else()
    add_compile_options(-Wall -Wextra)
endif()

# --- 规则内核 (无界面、无 Qt) ---
add_library(intlchess_core STATIC
    src/intl_board.cpp
    src/intl_eval.cpp
    src/intl_notation.cpp
    src/intl_search.cpp
    src/intl_players.cpp
    src/intl_game.cpp
    src/nn_board.cpp
    src/nn_encode.cpp
    src/intl_chess_env.cpp
    src/intl_rl_player.cpp
    src/intl_player_agents.cpp
)
target_include_directories(intlchess_core PUBLIC src)
# 神经内核 (张量/层/骨干) 来自共用层 rlcore; 本模块只提供编码/动作空间与接线
set(RLCORE_BUILD_TESTS OFF CACHE BOOL "由 intlchess 关闭 rlcore 自己的测试, 避免测试名冲突")
set(RLCORE_BUILD_TESTS OFF)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../rlcore ${CMAKE_CURRENT_BINARY_DIR}/rlcore)
target_link_libraries(intlchess_core PUBLIC rlcore)

# --- 命令行对弈程序 ---
add_executable(intlchess_cli src/intl_console_main.cpp)
target_link_libraries(intlchess_cli PRIVATE intlchess_core)

# --- 规则/搜索测试 ---
add_executable(intlchess_train src/intl_train_main.cpp)
add_executable(intlchess_eval src/intl_eval_main.cpp)
target_link_libraries(intlchess_eval PRIVATE intlchess_core)
target_link_libraries(intlchess_train PRIVATE intlchess_core)

add_executable(test_intl_rules test/test_intl_rules.cpp)
add_executable(test_intl_nn test/test_intl_nn.cpp)
add_executable(test_intl_train test/test_intl_train.cpp)
add_executable(test_intl_search_common test/test_intl_search_common.cpp)
add_executable(test_intl_bench test/test_intl_bench.cpp)
add_executable(test_intl_evab test/test_intl_evab.cpp)
target_link_libraries(test_intl_rules PRIVATE intlchess_core)
target_link_libraries(test_intl_nn PRIVATE intlchess_core)
target_link_libraries(test_intl_train PRIVATE intlchess_core)
target_link_libraries(test_intl_search_common PRIVATE intlchess_core)
target_link_libraries(test_intl_bench PRIVATE intlchess_core)
target_link_libraries(test_intl_evab PRIVATE intlchess_core)

enable_testing()
add_test(NAME intl_rules COMMAND test_intl_rules)
add_test(NAME intl_nn COMMAND test_intl_nn)
add_test(NAME intl_train COMMAND test_intl_train)
# 共用层搜索 + 国际象棋 adapter 的联立测试 (S8): 一步杀 / 终局根(将杀与困毙) /
# 温度可复现 / 值口径 / RlPlayer 与共用层同一选点 / 200 手增量哈希逐手对拍。
# 原 test_intl_mcts 的两个独有场景 (终局根 / 温度) 已并入本文件; 旧的 nn_mcts /
# nn_train 已删除 —— 仓库里只留一套 PUCT 与一套训练器。
add_test(NAME intl_search_common COMMAND test_intl_search_common)
# 棋力锚定: Wilson 区间 / Elo 换算 / LOS 的闭式解断言 + 配对赛记账
add_test(NAME intl_bench COMMAND test_intl_bench)
# EVAB（保留集成员）: spec 解析 / blend=0 与纯 Alpha-Beta 逐位等价 /
# 学到的叶子评估真的能改决策 / 一步吃车策略闸门 / value→cp 的换算口径。
add_test(NAME intl_evab COMMAND test_intl_evab)

# --- 可选: Qt6 图形界面 ---
option(INTLCHESS_BUILD_GUI "构建 Qt6 图形界面 (intlchess_gui)" ON)
if (INTLCHESS_BUILD_GUI)
    find_package(Qt6 COMPONENTS Widgets Concurrent QUIET)
    if (Qt6_FOUND)
        # Qt6 的 moc: gui_* 里有 Q_OBJECT, 用 AUTOMOC 自动生成 (不需要手写 moc)
        set(CMAKE_AUTOMOC ON)
        add_executable(intlchess_gui
            src/gui_main.cpp
            src/gui_mainwindow.cpp
            src/gui_board.cpp
            src/gui_widgets.cpp
            src/gui_selftest_impl.cpp
        )
        target_link_libraries(intlchess_gui PRIVATE intlchess_core Qt6::Widgets Qt6::Concurrent)
        set_target_properties(intlchess_gui PROPERTIES WIN32_EXECUTABLE ON)
        # 冒烟测试: 起真窗口 -> 合成点击 e2 -> 断言选中 -> 点 e4 -> 断言棋谱出现 e4
        # -> 悔棋 -> 跳到开局 -> 新局。它不能替代"人看一眼", 但能钉住"点一下真的会走棋"。
        # 控制台版 selftest: 能看到断言文字 (GUI 是 WIN32 子系统, stdout 不可见)
        add_executable(intlchess_gui_selftest
            src/gui_selftest.cpp
            src/gui_selftest_impl.cpp
            src/gui_mainwindow.cpp
            src/gui_board.cpp
            src/gui_widgets.cpp
        )
        target_link_libraries(intlchess_gui_selftest PRIVATE intlchess_core Qt6::Widgets Qt6::Concurrent)
        add_test(NAME intl_gui_selftest COMMAND intlchess_gui_selftest)
        message(STATUS "intlchess: Qt6 找到, 生成 intlchess_gui (+ intl_gui_selftest)")
    else()
        message(STATUS "intlchess: 未找到 Qt6, 跳过 intlchess_gui (只生成 CLI)")
    endif()
endif()
