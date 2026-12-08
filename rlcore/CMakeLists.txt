# ============================================================================
#  rlcore/CMakeLists.txt - 两个游戏共用的深度学习 / RL 算法层
# ============================================================================
#
#  目标 (见 rlcore/docs/rlcore_shared_layer_plan_2026_12.md):
#    * 纯 C++17, 不依赖 Qt, **不 include 任何游戏头文件**;
#    * 中国象棋 (src/rl) 与国际象棋 (intlchess) 都只依赖这里;
#    * 可独立构建与自测 (不装 Qt 的机器也能验)。
#
#  构建:
#    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
#    cmake --build build
#    ctest --test-dir build --output-on-failure
#
#  作为子项目被 include 时, 父工程一般会设 RLCORE_BUILD_TESTS=OFF,
#  避免测试名与父工程自己的 ctest 冲突。
# ============================================================================
cmake_minimum_required(VERSION 3.16)
project(rlcore CXX)

# --- 让 ninja 记到头文件依赖 (本机 cl.exe 的 /showIncludes 前缀是中文) ---
# 与 intlchess/CMakeLists.txt 同一段: CMake 探测到的前缀是乱码, ninja 匹配不上
# 编译器输出 -> `ninja -t deps` 显示 "#deps 0" -> 改 .h 不重编 -> 旧二进制看起来
# 像"新代码崩溃"。这里把前缀显式写成编译器真正输出的字节。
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

option(RLCORE_BUILD_TESTS "构建 rlcore 自己的测试 (被当作子项目时可关)" ON)
# SIMD: 默认开 (MSVC 用 /arch:AVX2)。关掉只在"要跑在没有 AVX2 的老 CPU 上"时有意义;
# 运行时还能用环境变量 RLCORE_NO_SIMD=1 退回标量通道 (基准测试的对照通道)。
option(RLCORE_ENABLE_AVX2 "编译 AVX2 内核 (需要 CPU 支持 AVX2)" ON)

# --- 公共库: 神经内核 (张量 / 层 / 三种骨干) + 搜索骨架 + 训练器 ---
add_library(rlcore STATIC
    src/nn/nn_tensor.cpp
    src/nn/nn_simd.cpp
    src/nn/nn_layers.cpp
    src/nn/nn_net.cpp
    src/data/tensor.cpp
    src/search/mcts.cpp
    src/alg/selfplay.cpp
)
target_include_directories(rlcore PUBLIC src)

if (RLCORE_ENABLE_AVX2 AND MSVC)
    # 只作用于 rlcore 这个目标 (不污染父工程/其他目标)
    target_compile_options(rlcore PRIVATE /arch:AVX2)
    message(STATUS "rlcore: AVX2 内核已启用 (/arch:AVX2); 运行时可用 RLCORE_NO_SIMD=1 退回标量")
elseif (RLCORE_ENABLE_AVX2 AND (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"))
    target_compile_options(rlcore PRIVATE -mavx2 -mfma)
    message(STATUS "rlcore: AVX2 内核已启用 (-mavx2 -mfma)")
else()
    message(STATUS "rlcore: 未启用 AVX2, 全部走标量通道")
endif()

if (RLCORE_BUILD_TESTS)
    enable_testing()

    # 环境接口: 一个"只认识 IEnv"的循环能真的把一局走完
    add_executable(test_rlcore_env test/test_rlcore_env.cpp)
    target_link_libraries(test_rlcore_env PRIVATE rlcore)
    add_test(NAME rlcore_env COMMAND test_rlcore_env)

    # 神经内核冒烟: 三种骨干前向 + 同种子确定性 + 保存/载入往返
    add_executable(test_rlcore_nn test/test_rlcore_nn.cpp)
    target_link_libraries(test_rlcore_nn PRIVATE rlcore)
    add_test(NAME rlcore_nn COMMAND test_rlcore_nn)

    # 搜索骨架: 用一个"游戏无关的玩具环境"(取石子)证明 PUCT 不依赖任何棋规则
    add_executable(test_rlcore_search test/test_rlcore_search.cpp)
    target_link_libraries(test_rlcore_search PRIVATE rlcore)
    add_test(NAME rlcore_search COMMAND test_rlcore_search)

    # 训练算法里的两个纯函数: PPO 裁剪目标梯度(数值差分) + GAE(手算级数)
    add_executable(test_rlcore_alg test/test_rlcore_alg.cpp)
    target_link_libraries(test_rlcore_alg PRIVATE rlcore)
    add_test(NAME rlcore_alg COMMAND test_rlcore_alg)

    # 张量语义 (T1): 形状表迁移自 chinesechess/test 的 probe_matmul64_bitexact /
    # probe_gemv_bits / probe_alloc; 钉住 索引映射 == posOf 公式 与视图/拷贝语义
    add_executable(test_rlcore_tensor test/test_rlcore_tensor.cpp)
    target_link_libraries(test_rlcore_tensor PRIVATE rlcore)
    add_test(NAME rlcore_tensor COMMAND test_rlcore_tensor)
endif()
