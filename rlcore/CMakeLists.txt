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
# OpenCL 设备后端 (T3): 运行期 LoadLibrary/dlopen 加载, **不链接任何 OpenCL 库/头文件**;
# 缺 GPU/驱动时枚举不到设备, Tensor::to(GPU) 响亮失败并留在主机侧。
option(RLCORE_ENABLE_OPENCL "编译 OpenCL 设备后端 (运行期加载; 无需 OpenCL SDK)" ON)

# --- 公共库: 神经内核 (张量 / 层 / 三种骨干) + 数据/设备拷贝 + 搜索骨架 + 训练器 ---
add_library(rlcore STATIC
    src/nn/nn_tensor.cpp
    src/nn/nn_simd.cpp
    # INet（MLP / Transformer / MoE 三种骨干）: D2' 起只是"配置 -> layers/composite 组装 +
    # 扁平参数桥 + 序列化"的适配层；旧的 nn/legacy/（自带一份 Linear/MHA/FFN 与手写反向）已删除。
    src/nn/nn_net.cpp
    src/nn/layer_graph.cpp
    src/data/tensor.cpp
    src/evaluate/eval_plan.cpp
    src/data_copy/device_buffer.cpp
    src/search/mcts.cpp
    src/alg/selfplay.cpp
)
if (RLCORE_ENABLE_OPENCL)
    # 设备后端内核 (从 chinesechess/src/rl/gpu 迁入; 自包含: 只 include 自身头 + <std*>)
    target_sources(rlcore PRIVATE
        src/backends/gpu/backend.cpp
        src/backends/gpu/block.cpp
        src/backends/gpu/transformer.cpp
        src/backends/gpu/encoder.cpp
        src/backends/gpu/moe.cpp
        src/backends/gpu/token_moe.cpp
        src/backends/gpu/conv_resnet.cpp
        src/backends/gpu/mlp.cpp
        src/backends/gpu/ppo.cpp
    )
    target_compile_definitions(rlcore PUBLIC RLCORE_ENABLE_OPENCL=1)
    message(STATUS "rlcore: OpenCL 设备后端已编入 (运行期加载, 无 SDK 依赖)")
    if (NOT WIN32)
        target_link_libraries(rlcore PUBLIC ${CMAKE_DL_LIBS})
    endif()
else()
    message(STATUS "rlcore: RLCORE_ENABLE_OPENCL=OFF, 设备后端不编译 (to(GPU) 直报不可用)")
endif()
target_include_directories(rlcore PUBLIC src)

if (RLCORE_ENABLE_AVX2 AND MSVC)
    # ⚠ 这里必须用 add_compile_options(目录级) 而不是 target_compile_options(rlcore):
    # SIMD 内核全部是**头文件里的 inline 函数**(simd_ops.hpp / conv3x3.h / im2col.h),
    # 测试与探针这些目标自己就要编译它们。只给库目标加 /arch:AVX2 时, 测试 TU 里
    # __AVX2__ 未定义 ⇒ 静默退到 SSE2/标量分支。
    # 实测代价: 卷积 direct 内核在测试里量到 1.1 GF/s (那其实是**标量**路径);
    # 同一批 GEMM 读数也偏低 (SSE2 4 宽 vs AVX2 8 宽)。
    add_compile_options(/arch:AVX2)
    message(STATUS "rlcore: AVX2 内核已启用 (/arch:AVX2, 目录级: 库/测试/探针都生效); 运行时可用 RLCORE_NO_SIMD=1 退回标量")
elseif (RLCORE_ENABLE_AVX2 AND (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"))
    add_compile_options(-mavx2 -mfma)
    message(STATUS "rlcore: AVX2 内核已启用 (-mavx2 -mfma, 目录级)")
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

    # 设备维度 (T3): data_copy 往返逐位相同; 没有设备时显式 SKIP + 断掉负路径
    add_executable(test_rlcore_device test/test_rlcore_device.cpp)
    target_link_libraries(test_rlcore_device PRIVATE rlcore)
    add_test(NAME rlcore_device COMMAND test_rlcore_device)

    # 线性代数 (T2 第一块): GEMM/GEMV 与标量参考逐位相同 + 视图当操作数 + 归约
    add_executable(test_rlcore_linalg test/test_rlcore_linalg.cpp)
    target_link_libraries(test_rlcore_linalg PRIVATE rlcore)
    add_test(NAME rlcore_linalg COMMAND test_rlcore_linalg)

    # L1-L3 (迁移自 N-spirits 语义): 逐元素 / 统计度量 / 矩阵小工具
    add_executable(test_rlcore_ops test/test_rlcore_ops.cpp)
    target_link_libraries(test_rlcore_ops PRIVATE rlcore)
    add_test(NAME rlcore_ops COMMAND test_rlcore_ops)

    # L4: 采样 (bernoulli/gaussian/dropout), 闸门是"同种子逐位相同"
    add_executable(test_rlcore_sampling test/test_rlcore_sampling.cpp)
    target_link_libraries(test_rlcore_sampling PRIVATE rlcore)
    add_test(NAME rlcore_sampling COMMAND test_rlcore_sampling)

    # 组件类 (Linear/Conv1d/Conv2d/LayerNorm/RoPE/MHA) 的 f/df 有限差分闸门
    add_executable(test_rlcore_layers test/test_rlcore_layers.cpp)
    target_link_libraries(test_rlcore_layers PRIVATE rlcore)
    add_test(NAME rlcore_layers COMMAND test_rlcore_layers)

    # Tensor I/O (权重 save/load 往返): v2 逐位无损 / v1 老文件兼容 / 损坏响亮失败
    add_executable(test_rlcore_io test/test_rlcore_io.cpp)
    target_link_libraries(test_rlcore_io PRIVATE rlcore)
    add_test(NAME rlcore_io COMMAND test_rlcore_io)

    # P-A1: 掩码 softmax / 反向 / 软价值, 闸门是"与 chess 现实现逐位相同"
    add_executable(test_rlcore_masked test/test_rlcore_masked.cpp)
    target_link_libraries(test_rlcore_masked PRIVATE rlcore)
    add_test(NAME rlcore_masked COMMAND test_rlcore_masked)

    # T1: 选择算子 (linalg/select.h): 掩码受限 argmax + 按行 gather。
    # 闸门: 与**手写标量三循环参考**逐项/逐位相同 (全掩行/单列/并列/NaN/非连续视图) +
    #      负下标行口径 (置 0 并继续 + 出参计数) + 空/形状不符/越界/别名的响亮失败。
    add_executable(test_rlcore_select test/test_rlcore_select.cpp)
    target_link_libraries(test_rlcore_select PRIVATE rlcore)
    add_test(NAME rlcore_select COMMAND test_rlcore_select)

    # 探针 (不进 ctest): "按值返回 Tensor" 与 "出参" 的开销差
    add_executable(probe_rlcore_layer_cost test/probe_layer_return_cost.cpp)
    target_link_libraries(probe_rlcore_layer_cost PRIVATE rlcore)

    # 探针: 卷积 现状(朴素) vs im2col+GEMM
    add_executable(probe_rlcore_conv_cost test/probe_conv_cost.cpp)
    target_link_libraries(probe_rlcore_conv_cost PRIVATE rlcore)

    # P-A2: 动作合法掩码位图, 闸门是"与 chess 的 maskToBits/bitsToMask 逐位相同"
    add_executable(test_rlcore_maskbits test/test_rlcore_maskbits.cpp)
    target_link_libraries(test_rlcore_maskbits PRIVATE rlcore)
    add_test(NAME rlcore_maskbits COMMAND test_rlcore_maskbits)

    # M1-M4: softmax/激活/MoE, 闸门是逐位对拍 + 标量参考容差对拍 + 有限差分
    add_executable(test_rlcore_moe test/test_rlcore_moe.cpp)
    target_link_libraries(test_rlcore_moe PRIVATE rlcore)
    add_test(NAME rlcore_moe COMMAND test_rlcore_moe)

    # D3-a: 实时路由探针 (界面呼吸灯) —— 快照与实测门控逐项相同 + seqlock 并发自洽
    add_executable(test_rlcore_moeprobe test/test_rlcore_moeprobe.cpp)
    target_link_libraries(test_rlcore_moeprobe PRIVATE rlcore)
    add_test(NAME rlcore_moeprobe COMMAND test_rlcore_moeprobe)

    # 池化 (Max/Avg/GlobalAvg, 1-D 与 2-D): 与 chess 参考逐位对拍 + 有限差分
    add_executable(test_rlcore_pool test/test_rlcore_pool.cpp)
    target_link_libraries(test_rlcore_pool PRIVATE rlcore)
    add_test(NAME rlcore_pool COMMAND test_rlcore_pool)

    # Transformer 组件 (FFN / pre-LN Block / 因果掩码 / LayerNorm 3-D)
    add_executable(test_rlcore_transformer test/test_rlcore_transformer.cpp)
    target_link_libraries(test_rlcore_transformer PRIVATE rlcore)
    add_test(NAME rlcore_transformer COMMAND test_rlcore_transformer)

    # 完整序列 Transformer (embed + 可学位置嵌入 + N o pre-LN block + 逐 token 投影)
    add_executable(test_rlcore_seqtransformer test/test_rlcore_seqtransformer.cpp)
    target_link_libraries(test_rlcore_seqtransformer PRIVATE rlcore)
    add_test(NAME rlcore_seqtransformer COMMAND test_rlcore_seqtransformer)

    # 卷积: stride/padding (C1) + im2col 快路径 (C2)
    add_executable(test_rlcore_conv test/test_rlcore_conv.cpp)
    target_link_libraries(test_rlcore_conv PRIVATE rlcore)
    add_test(NAME rlcore_conv COMMAND test_rlcore_conv)

    # 卷积残差骨干 ConvResNet (C5): 参数量与 chess 公式对齐 + FD 闸门 + 残差恒等路
    add_executable(test_rlcore_convresnet test/test_rlcore_convresnet.cpp)
    target_link_libraries(test_rlcore_convresnet PRIVATE rlcore)
    add_test(NAME rlcore_convresnet COMMAND test_rlcore_convresnet)

    # Token 级 MoE FFN (C7): 路由不变量 + FD 闸门 + 负载均衡 + 编码器集成
    add_executable(test_rlcore_tokenmoe test/test_rlcore_tokenmoe.cpp)
    target_link_libraries(test_rlcore_tokenmoe PRIVATE rlcore)
    add_test(NAME rlcore_tokenmoe COMMAND test_rlcore_tokenmoe)

    # 执行计划 (S1): 线性链 8 层的 peakBytes/naiveBytes、槽复用足迹、复跑不增长
    add_executable(test_rlcore_evaluate test/test_rlcore_evaluate.cpp)
    target_link_libraries(test_rlcore_evaluate PRIVATE rlcore)
    add_test(NAME rlcore_evaluate COMMAND test_rlcore_evaluate)

    # 装配 (S2): LayerGraph 的 paramCount/形状推导/执行计划 + 反例闸门(无游戏常量)
    add_executable(test_rlcore_layer_graph test/test_rlcore_layer_graph.cpp)
    target_link_libraries(test_rlcore_layer_graph PRIVATE rlcore)
    add_test(NAME rlcore_layer_graph COMMAND test_rlcore_layer_graph)

    # 损失类 (S3): value 与 diag.h 的 double 标量参考对拍 + 梯度中心差分 + 稀疏/掩码语义
    add_executable(test_rlcore_loss test/test_rlcore_loss.cpp)
    target_link_libraries(test_rlcore_loss PRIVATE rlcore)
    add_test(NAME rlcore_loss COMMAND test_rlcore_loss)

    # 编译期策略标签 (S4): 激活/门控/归约/裁剪与 linalg、optim 逐位对拍 + 标签版层对拍
    add_executable(test_rlcore_policies test/test_rlcore_policies.cpp)
    target_link_libraries(test_rlcore_policies PRIVATE rlcore)
    add_test(NAME rlcore_policies COMMAND test_rlcore_policies)

    # 优化器类化 (C8): 六个算法与 chess 参考逐位对拍 + 裁剪三模式 + 状态语义
    add_executable(test_rlcore_optim test/test_rlcore_optim.cpp)
    target_link_libraries(test_rlcore_optim PRIVATE rlcore)
    add_test(NAME rlcore_optim COMMAND test_rlcore_optim)

    # 算法复刻 A1 (C3): iAlgorithm 契约 + 样本/批(深拷贝/掩码/稀疏目标) + 行为克隆 BC。
    # 闸门: 中心差分(double 域) / act() golden / paramCount vs 手工装配 / UpdateStats vs
    # 独立参考 / 样本深拷贝 / 反例(alg/*.h 无游戏常量) / 响亮失败。
    # 纯头文件实现 ⇒ 不需要往 rlcore 的源列表里加 TU（同 layers/ 与 loss/ 的形态）。
    add_executable(test_rlcore_bc test/test_rlcore_bc.cpp)
    target_link_libraries(test_rlcore_bc PRIVATE rlcore)
    add_test(NAME rlcore_bc COMMAND test_rlcore_bc)

    # T2: Batch 的 gamma 注入 + terminal/truncated 语义 + alg/td.h 的一步目标。
    # 闸门: 与**独立标量参考实现**逐位比 (terminal 严格 = r / truncated = r+γ·V(s')) +
    #      缺 nextState 强制 terminal (不能让 r+γ·0 伪装成正常) + γ=0/1 边界 +
    #      反例(折扣字面量不许出现在 alg/td.h) + 出参覆盖写。
    add_executable(test_rlcore_td test/test_rlcore_td.cpp)
    target_link_libraries(test_rlcore_td PRIVATE rlcore)
    add_test(NAME rlcore_td COMMAND test_rlcore_td)

    # 算法复刻 A2 (C3): Dqn / DoubleDqn (在线网络 + 目标网络 + Polyak + ε-greedy)。
    # 闸门: 1-step TD 目标 vs 独立标量参考 (terminal/truncated/缺 s' 三种行逐位) /
    #      Polyak 三档 (τ=1 逐位相同, τ=0 不变, τ=0.5 = 0.5·(t+o)) /
    #      Double DQN 与 DQN 的目标必须不同且 a* = 在线网络的掩码 argmax /
    #      ε-greedy golden + 覆盖只落在合法列 / 梯度中心差分 (double 域) /
    #      深拷贝 (目标张量与前向输出不共用 storage) / paramCount vs 手工装配 /
    #      响亮失败 / 反例(新文件无游戏常量)。
    # 纯头文件实现 ⇒ 不需要往 rlcore 的源列表里加 TU（同 layers/ 与 loss/ 的形态）。
    add_executable(test_rlcore_dqn test/test_rlcore_dqn.cpp)
    target_link_libraries(test_rlcore_dqn PRIVATE rlcore)
    add_test(NAME rlcore_dqn COMMAND test_rlcore_dqn)

    # 循环单元 (C9 第一切片): GRU / LSTM 的单元 + 序列层。
    # 闸门: 独立 double 标量参考前向逐点对拍 / BPTT 的**全部**参数张量有限差分 /
    #      T=1 序列与单元单步逐位相同 / 批各行独立(与逐行单跑逐位)/ 状态延续 /
    #      全零参数退化到 0 / 六路响亮失败。纯头文件实现 ⇒ 不必加 TU。
    add_executable(test_rlcore_recurrent test/test_rlcore_recurrent.cpp)
    target_link_libraries(test_rlcore_recurrent PRIVATE rlcore)
    add_test(NAME rlcore_recurrent COMMAND test_rlcore_recurrent)

    # 状态空间单元 (C9 第二切片): SSM（线性，完整 A）与 Mamba（选择性，对角 A + 输入相关 B/Δ）。
    # 闸门同 recurrent 那一套: 独立 double 标量参考 / 全参数有限差分 / T=1 与单步逐位 /
    # 批独立 / 状态延续 / 不变量(Ā 稳定性与纯衰减路径) / 六路响亮失败。
    add_executable(test_rlcore_ssm_mamba test/test_rlcore_ssm_mamba.cpp)
    target_link_libraries(test_rlcore_ssm_mamba PRIVATE rlcore)
    add_test(NAME rlcore_ssm_mamba COMMAND test_rlcore_ssm_mamba)

    # 诊断读数 (C11): diagnostics/ 从 chinesechess/src/rl/diag.h 搬进来并去掉游戏语义。
    # 闸门: 与旧 diag.h **逐值对拍**（旧头存在时；它只 include 标准库）+ 手算钉子 +
    #      退化路径 + 反例（diagnostics/ 源码里不许出现棋类常量/类型）。
    add_executable(test_rlcore_diagnostics test/test_rlcore_diagnostics.cpp)
    target_link_libraries(test_rlcore_diagnostics PRIVATE rlcore)
    target_compile_definitions(test_rlcore_diagnostics PRIVATE
        RLCORE_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    set(RLCORE_LEGACY_DIAG "${CMAKE_CURRENT_SOURCE_DIR}/../chinesechess/src/rl/diag.h")
    if (EXISTS "${RLCORE_LEGACY_DIAG}")
        # 旧头只依赖标准库 ⇒ 测试可以直接 include 它当参考实现（"另一侧"的代码）
        target_include_directories(test_rlcore_diagnostics PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/../chinesechess/src/rl")
        target_compile_definitions(test_rlcore_diagnostics PRIVATE RLCORE_HAS_LEGACY_DIAG=1)
        message(STATUS "rlcore: diagnostics 逐值对拍启用（找到 ${RLCORE_LEGACY_DIAG}）")
    else()
        message(STATUS
            "rlcore: 未找到 chinesechess/src/rl/diag.h，diagnostics 跳过逐值对拍（手算钉子仍生效）")
    endif()
    add_test(NAME rlcore_diagnostics COMMAND test_rlcore_diagnostics)

    # 动作空间契约: `FromToSpace` 双射 + `contract()` + `NetConfig.actionSpace` 接线。
    # 闸门: 64²/90² 全空间 encode∘decode 恒等 / 越界响亮失败 / 维度错配 makeNet 抛异常 /
    #      反例（actions/ 里不许出现具体动作维度常量）。
    add_executable(test_rlcore_actions test/test_rlcore_actions.cpp)
    target_link_libraries(test_rlcore_actions PRIVATE rlcore)
    target_compile_definitions(test_rlcore_actions PRIVATE
        RLCORE_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME rlcore_actions COMMAND test_rlcore_actions)

    # model/: 参数初始化器（唯一一份 LCG）+ 统一检查点（v2 写 / v1 兼容读）。
    # 闸门: 初始化与**重构前**生成的夹具 `test/data/init_pins.txt` 逐字节相同；
    #      checkpoint v2 往返逐字节 + 元数据 + CRC 拦损坏/截断；v1（ICNN）仍可读。
    add_executable(test_rlcore_model test/test_rlcore_model.cpp)
    target_link_libraries(test_rlcore_model PRIVATE rlcore)
    target_compile_definitions(test_rlcore_model PRIVATE
        RLCORE_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME rlcore_model COMMAND test_rlcore_model)

    # facilities/cpuinfo.h：运行期指令集探测（搬自 chinesechess/src/rl/cpuinfo.hpp）。
    # 闸门: 与旧实现同机同二进制一致（avx2/sse2/compiledSet/activeIsUsable/describe 逐字，
    #      唯一允许差异=重建命令里的宏名）+ compiledSet 取值域 + 环境变量改名兼容。
    add_executable(test_rlcore_cpuinfo test/test_rlcore_cpuinfo.cpp)
    target_link_libraries(test_rlcore_cpuinfo PRIVATE rlcore)
    if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../chinesechess/src/rl/cpuinfo.hpp")
        target_include_directories(test_rlcore_cpuinfo PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/../chinesechess/src/rl")
        target_compile_definitions(test_rlcore_cpuinfo PRIVATE RLCORE_HAS_LEGACY_CPUINFO=1)
    endif()
    add_test(NAME rlcore_cpuinfo COMMAND test_rlcore_cpuinfo)

    # backends/gpu/device_info.h：设备探测的一行读数（替代各游戏自己写的 gpudevice 胶水）。
    # 闸门: enumerable()==probe().available、usable()==data_copy::available()、摘要文本
    #      逐字等于独立参考实现；没编设备后端时那套文案单独核对（本机走不到那条分支）。
    add_executable(test_rlcore_deviceinfo test/test_rlcore_deviceinfo.cpp)
    target_link_libraries(test_rlcore_deviceinfo PRIVATE rlcore)
    add_test(NAME rlcore_deviceinfo COMMAND test_rlcore_deviceinfo)

    # facilities/grad_check.h：中心差分核对梯度的公共工具（闸门基础设施）。
    # 这个工具自己必须先被验过：已知解析解 / 独立参考实现逐点比对 / 植入错误必须被抓到 /
    # eps 太小（低于 float 间距）必须被显式判死而不是伪装成"完美一致"。
    add_executable(test_rlcore_gradcheck test/test_rlcore_gradcheck.cpp)
    target_link_libraries(test_rlcore_gradcheck PRIVATE rlcore)
    add_test(NAME rlcore_gradcheck COMMAND test_rlcore_gradcheck)

    # 把梯度校验推广到 chinesechess 的算子/算法：只取**与棋盘/Qt/net.hpp 无关**的三个文件
    # （rl/activate.h、rl/loss.h、rl/bc.h + bc.cpp，实测 0 编译错误），因此不受 D1 阻塞。
    # 旧树里缺文件时打印 SKIP；完整版的 test_grad_main.cpp 仍要等 D1 清零。
    add_executable(test_rlcore_gamegrad test/test_rlcore_gamegrad.cpp)
    target_link_libraries(test_rlcore_gamegrad PRIVATE rlcore)
    if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../chinesechess/src/rl/activate.h")
        target_sources(test_rlcore_gamegrad PRIVATE ../chinesechess/src/rl/bc.cpp)
        target_include_directories(test_rlcore_gamegrad PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/../chinesechess/src/rl")
        target_compile_definitions(test_rlcore_gamegrad PRIVATE RLCORE_HAS_GAME_RL=1)
    endif()
    add_test(NAME rlcore_gamegrad COMMAND test_rlcore_gamegrad)

    # util.hpp 里"算法无关"的那部分（统计/one-hot/逐点熵项）。见 docs/utility_port_2026_12.md。
    # 闸门: 与旧 util.{hpp,cpp} **逐位对拍**（旧头/旧 TU 存在时；CMake 探测）+ 手算钉子 +
    #      空张量的"旧给 NaN / 新响亮失败"这条有意差异。
    add_executable(test_rlcore_util test/test_rlcore_util.cpp)
    target_link_libraries(test_rlcore_util PRIVATE rlcore)
    set(RLCORE_LEGACY_UTIL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../chinesechess/src/rl")
    if (EXISTS "${RLCORE_LEGACY_UTIL_DIR}/util.hpp" AND EXISTS "${RLCORE_LEGACY_UTIL_DIR}/util.cpp")
        target_include_directories(test_rlcore_util PRIVATE "${RLCORE_LEGACY_UTIL_DIR}")
        target_sources(test_rlcore_util PRIVATE "${RLCORE_LEGACY_UTIL_DIR}/util.cpp")
        target_compile_definitions(test_rlcore_util PRIVATE RLCORE_HAS_LEGACY_UTIL=1)
        message(STATUS "rlcore: util 逐位对拍启用（找到 chinesechess/src/rl/util.{hpp,cpp}）")
    else()
        message(STATUS "rlcore: 未找到 chinesechess/src/rl/util.{hpp,cpp}，util 跳过逐位对拍")
    endif()
    add_test(NAME rlcore_util COMMAND test_rlcore_util)

    # 骨干组装类 (D2'): `layers::composite` 三骨干 + `nn::INet` 适配层，回归对拍用**夹具**
    # （test/data/golden_*.dat/.txt，删除 legacy 之前从旧实现生成并提交）。
    # 闸门: 旧 checkpoint 可读 / 前向与旧实现一致(policy rel<=2e-4) / MoE 的 L_aux 与路由直方图 /
    #      反向对中心差分 / 反例(搅权重必须明显不等) / save-load 往返。
    add_executable(test_rlcore_composite test/test_rlcore_composite.cpp)
    target_link_libraries(test_rlcore_composite PRIVATE rlcore)
    target_compile_definitions(test_rlcore_composite PRIVATE
        RLCORE_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME rlcore_composite COMMAND test_rlcore_composite)

    # 设备侧 Transformer 直通 (G1): 与 layers::Transformer 对拍 + 同轮计时
    add_executable(test_rlcore_gputransformer test/test_rlcore_gpu_transformer.cpp)
    target_link_libraries(test_rlcore_gputransformer PRIVATE rlcore)
    add_test(NAME rlcore_gputransformer COMMAND test_rlcore_gputransformer)

    # 设备侧完整编码器 (B4): 位置嵌入 + N 层 + 收尾 LN，与 layers::TransformerEncoder 对拍
    add_executable(test_rlcore_gpuencoder test/test_rlcore_gpu_encoder.cpp)
    target_link_libraries(test_rlcore_gpuencoder PRIVATE rlcore)
    add_test(NAME rlcore_gpuencoder COMMAND test_rlcore_gpuencoder)

    # 设备侧 MoE / TokenMoE / ConvResNet (B1/B2/B3): 与 CPU 层逐项对拍。
    # ⚠ 这三个目标要用 backends/gpu 里的实现 ⇒ 必须在 RLCORE_ENABLE_OPENCL 之下注册，
    #   否则（关掉 OpenCL 时）会链接不到符号。
    if (RLCORE_ENABLE_OPENCL)
        # B1: gpu::DeviceMoe ↔ layers::Moe（per-sample 门控 + top-k + aux + loss-free bias）
        add_executable(test_rlcore_gpu_moe test/test_rlcore_gpu_moe.cpp)
        target_link_libraries(test_rlcore_gpu_moe PRIVATE rlcore)
        add_test(NAME rlcore_gpu_moe COMMAND test_rlcore_gpu_moe)

        # B2: gpu::DeviceTokenMoe ↔ layers::TokenMoEFFN（每 token 路由 + 按专家分组 GEMM）
        add_executable(test_rlcore_gpu_token_moe test/test_rlcore_gpu_token_moe.cpp)
        target_link_libraries(test_rlcore_gpu_token_moe PRIVATE rlcore)
        add_test(NAME rlcore_gpu_token_moe COMMAND test_rlcore_gpu_token_moe)

        # B3: gpu::DeviceConvResNet ↔ layers::ConvResNet（im2col 留主机 + 设备 GEMM/tanh；
        #     不要求性能，conv.h 的 G1 读数已证明这条路比 CPU 慢）
        add_executable(test_rlcore_gpu_conv_resnet test/test_rlcore_gpu_conv_resnet.cpp)
        target_link_libraries(test_rlcore_gpu_conv_resnet PRIVATE rlcore)
        add_test(NAME rlcore_gpu_conv_resnet COMMAND test_rlcore_gpu_conv_resnet)
    endif()
endif()
