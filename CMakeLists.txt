# ============================================================================
#  仓库根 CMakeLists.txt —— 只做聚合 (2026-12 目录重组: 中国象棋 / 国际象棋分家)
# ============================================================================
#
#  两个游戏是两个**对等、独立**的工程, 各自有自己的 CMakeLists.txt:
#
#    chinesechess/   中国象棋 (2026-12 由仓库根的 src/test/tools/weights 整体迁入)
#                    Qt 界面 + 棋规 + RL 训练/对弈工具 + 运行期 weights/
#                    →  chinesechess/CMakeLists.txt
#    intlchess/      国际象棋 (独立工程, 不依赖主工程的 Qt)
#                    →  intlchess/CMakeLists.txt
#    rlcommon/       两个游戏共用的深度强化学习 / 搜索层
#                    →  rlcommon/CMakeLists.txt  (由 chinesechess 与 intlchess 各编一份)
#    chinesechess/docs/           台账与设计文档
#
#  构建 (从仓库根; 产物落在 chinesechess/build/<配置>/ 根目录):
#    call "...\vcvars64.bat"
#    cmake -S . -B chinesechess/build/Desktop_Qt_6_9_2_MSVC2022_64bit-Release -G Ninja ^
#          -DCMAKE_PREFIX_PATH=C:/Qt/6.9.2/msvc2022_64 -DCMAKE_BUILD_TYPE=Release
#    cmake --build chinesechess/build/Desktop_Qt_6_9_2_MSVC2022_64bit-Release
#    ctest --test-dir chinesechess/build/Desktop_Qt_6_9_2_MSVC2022_64bit-Release --output-on-failure
#
#  chinesechess 也可以单独构建 (不经过本聚合文件):
#    cmake -S chinesechess -B chinesechess/build -G Ninja ... && cmake --build chinesechess/build
#
#  ⚠ intlchess 不在本文件里: 它是独立工程 (见 intlchess/CMakeLists.txt 的开头说明)。
#     主工程只在 bench_dqnmcts_vs_ab 里 include 它的 intl_stats.h (Wilson/Elo 口径)。
# ============================================================================
cmake_minimum_required(VERSION 3.16)

project(chess-all LANGUAGES CXX)

# 让在构建根目录跑 ctest 也能看到子工程注册的用例
# (chinesechess/CMakeLists.txt 里也有 enable_testing(), 那份是给单独构建用的)。
enable_testing()

# 可执行文件统一放到构建根目录 —— 与重组前 `cmake -S . -B build/...` 的位置逐字一致,
# 于是 tools/ 下的验证脚本按 `..\build\Desktop_...\*.exe` 就能找到二进制。
# 单独构建 chinesechess 时 CMAKE_BINARY_DIR 就是 chinesechess/build, 效果相同。
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

add_subdirectory(chinesechess)
