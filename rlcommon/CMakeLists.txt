# ============================================================================
#  rlcommon/CMakeLists.txt - 两个游戏共用的深度学习 / RL 算法层
# ============================================================================
#
#  目标 (见 docs/rlcommon_shared_layer_plan_2026_12.md):
#    * 纯 C++17, 不依赖 Qt, **不 include 任何游戏头文件**;
#    * 中国象棋 (src/rl) 与国际象棋 (intlchess) 都只依赖这里;
#    * 可独立构建与自测 (不装 Qt 的机器也能验)。
#
#  构建:
#    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
#    cmake --build build
#    ctest --test-dir build --output-on-failure
#
#  作为子项目被 include 时, 父工程一般会设 RLCOMMON_BUILD_TESTS=OFF,
#  避免测试名与父工程自己的 ctest 冲突。
# ============================================================================
cmake_minimum_required(VERSION 3.16)
project(rlcommon CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if (MSVC)
    add_compile_options(/W3 /utf-8)
else()
    add_compile_options(-Wall -Wextra)
endif()

option(RLCOMMON_BUILD_TESTS "构建 rlcommon 自己的测试 (被当作子项目时可关)" ON)

# --- 公共库: 神经内核 (张量 / 层 / 三种骨干) + 搜索骨架 + 训练器 ---
add_library(rlcommon STATIC
    src/nn/nn_tensor.cpp
    src/nn/nn_layers.cpp
    src/nn/nn_net.cpp
    src/search/mcts.cpp
    src/alg/selfplay.cpp
)
target_include_directories(rlcommon PUBLIC src)

if (RLCOMMON_BUILD_TESTS)
    enable_testing()

    # 环境接口: 一个"只认识 IEnv"的循环能真的把一局走完
    add_executable(test_rlcommon_env test/test_rlcommon_env.cpp)
    target_link_libraries(test_rlcommon_env PRIVATE rlcommon)
    add_test(NAME rlcommon_env COMMAND test_rlcommon_env)

    # 神经内核冒烟: 三种骨干前向 + 同种子确定性 + 保存/载入往返
    add_executable(test_rlcommon_nn test/test_rlcommon_nn.cpp)
    target_link_libraries(test_rlcommon_nn PRIVATE rlcommon)
    add_test(NAME rlcommon_nn COMMAND test_rlcommon_nn)

    # 搜索骨架: 用一个"游戏无关的玩具环境"(取石子)证明 PUCT 不依赖任何棋规则
    add_executable(test_rlcommon_search test/test_rlcommon_search.cpp)
    target_link_libraries(test_rlcommon_search PRIVATE rlcommon)
    add_test(NAME rlcommon_search COMMAND test_rlcommon_search)
endif()
