cmake_minimum_required(VERSION 3.16)

project(chinesechess LANGUAGES CXX)

# ---------------------------------------------------------------------------
# [2026-12 D1] MSVC 的 /showIncludes 前缀在中文 locale 下是 "注意: 包含文件: "，
# 而 CMake 探测它时按**错误编码**记录，于是 ninja 里存成了乱码
#    set(CMAKE_CXX_CL_SHOWINCLUDES_PREFIX "娉ㄦ剰: 鍖呭惈鏂囦欢:  ")
# ⇒ 编译器每一行 /showIncludes 输出都匹配不上这个前缀 ⇒ ninja 认为**所有 obj
#   都没有任何头文件依赖**（实测 612 个 obj 全是 `#deps 0`）。
# 后果非常阴险: 改了 src/rl/simd/*.hpp 之后 ninja 报 "no work to do"，你以为改动
# 生效了，量到的其实是**旧二进制**。R1.6b 当年只加了 OBJECT_DEPENDS 的 glob 兜底
# （见下面的 chess_add_header_deps），根因一直在这里。
#
# 修法: 在 project() **之后**（即编译器探测已经跑完之后）把这个前缀钉成本文件里的
# UTF-8 字面量 —— 也就是 cl.exe 在本机 locale 下**实际打印**的那串。
# ⚠ 不要改设 VSLANG=1033: 那会让探测期拿到英文前缀，而构建期 cl.exe 仍出中文，
#   两边反而对不上（本轮试过，会把 612 个 obj 重新变回 #deps 0）。
# 验证: `cmake --build` 后 `ninja -t deps <obj>` 里必须能看到头文件；
#       改任意 src/rl/simd/*.hpp 后必须触发重建（见 Part 26）。
# ---------------------------------------------------------------------------
if(MSVC)
    set(CMAKE_CXX_CL_SHOWINCLUDES_PREFIX "注意: 包含文件:  ")
    set(CMAKE_CL_SHOWINCLUDES_PREFIX     "注意: 包含文件:  ")
endif()

set(CMAKE_INCLUDE_CURRENT_DIR ON)

set(CMAKE_INCLUDE_CURRENT_DIR ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Single-config generators (Ninja / Makefiles) default to Release so a plain
# `cmake -S . -B build` does not silently produce an unoptimised build.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if (MSVC)
    add_definitions(-D_CRT_SECURE_NO_WARNINGS)
    add_definitions(-DNOMINMAX)
    add_compile_options("$<$<C_COMPILER_ID:MSVC>:/utf-8>")
    add_compile_options("$<$<CXX_COMPILER_ID:MSVC>:/utf-8>")
endif()

option(CHESS_BUILD_TESTS "Build the test executables" ON)
option(CHESS_USE_PCH
       "Precompile rl/tensor.hpp + rl/layer.h for the RL library (CMake >= 3.16)"
       OFF)
option(CHESS_ENABLE_AVX2
       "Compile the RL core with AVX2 so rl/simd_ops.hpp uses the AVX2 kernels"
       ON)
option(CHESS_ENABLE_OPENCL
       "Build the optional OpenCL GPU tensor backend (runtime-loaded; no OpenCL SDK needed)"
       ON)

# Lets `ctest` see the test executables declared at the bottom of this file.
# Harmless when CHESS_BUILD_TESTS is OFF.
enable_testing()

# ============================================================================
# Build organisation (mirrors the snakeAI project layout)
# ----------------------------------------------------------------------------
# The RL layer (src/rl/) is pure C++ and never touches Qt. It is built ONCE as
# the static library RL_CORE. The previous build file globbed
# src/rl/*.{h,hpp,cpp} into every executable and had CMAKE_AUTOMOC ON globally,
# so all 6 targets recompiled the same translation units (and AUTOMOC scanned
# the RL headers in each of them) — roughly 6x the compiler work for code no
# target needs more than one copy of.
# ============================================================================

find_package(QT NAMES Qt6 Qt5 COMPONENTS Widgets Sql REQUIRED)
find_package(Qt${QT_VERSION_MAJOR} COMPONENTS Widgets Sql REQUIRED)

# src
set(SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src)

# [2026-12 T4 / P1-simd] 张量/simd/设备内核的实现已迁到 rlcore; 本工程里保留的
# `rl/tensor.hpp`、`rl/simd_ops.hpp`、`rl/simd/*.hpp`、`rl/gpu/*.hpp` 都是转发 shim,
# 它们 include 的是 `rlcore/src/...`。因此把 rlcore 的源码目录加进取头文件路径
# (对目录下所有目标生效: RL_CORE / CHESS_CORE / 各 test/bench/probe 都会用到张量)。
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../rlcore/src)

# ============================================================ RL core (no Qt)
# Explicit source lists instead of file(GLOB): deterministic, no re-glob on
# configure, and headers are not passed to the compiler as translation units.
# Add new rl/*.cpp here when you add a file.
set(RL_SOURCES
    ${SRC_DIR}/rl/bc.cpp
    ${SRC_DIR}/rl/bcq.cpp
    ${SRC_DIR}/rl/convdqn.cpp
    ${SRC_DIR}/rl/convpg.cpp
    ${SRC_DIR}/rl/ddpg.cpp
    ${SRC_DIR}/rl/dpg.cpp
    ${SRC_DIR}/rl/dqn.cpp
    ${SRC_DIR}/rl/drpg.cpp
    ${SRC_DIR}/rl/gru.cpp
    ${SRC_DIR}/rl/lstm.cpp
    ${SRC_DIR}/rl/mamba.cpp
    ${SRC_DIR}/rl/mpg.cpp
    ${SRC_DIR}/rl/ppo.cpp
    ${SRC_DIR}/rl/qlstm.cpp
    ${SRC_DIR}/rl/sac.cpp
    ${SRC_DIR}/rl/ssm.cpp
    ${SRC_DIR}/rl/util.cpp
)

# ---------------------------------------------------------------------------
# [2026-12 T3] OpenCL GPU 后端已迁到 rlcore (`rlcore/src/backends/gpu/`), 由
# rlcore 的 RLCORE_ENABLE_OPENCL 编译; 本工程的 rl/ 代码只用 `rl/gpu/*.hpp` 的
# 兼容 shim (`RL::gpu` == `rlcore::gpu`)。这里仍保留 CHESS_ENABLE_OPENCL 宏 ——
# 它是 "本工程里 GPU 学习路径要不要编进去" 的开关 (与 rlcore 的选项同步见文件末尾)。
# ---------------------------------------------------------------------------
if(CHESS_ENABLE_OPENCL)
    # 其它 TU（如 rl/ppo.cpp 的 GPU 学习路径）用这个宏决定要不要写相关代码。
    add_library(RL_CORE STATIC ${RL_SOURCES})
    target_compile_definitions(RL_CORE PUBLIC CHESS_ENABLE_OPENCL=1)
else()
    add_library(RL_CORE STATIC ${RL_SOURCES})
endif()

# PUBLIC so consumers may `#include "rl/xxx.h"` as well as `#include "xxx.h"`.
target_include_directories(RL_CORE PUBLIC ${SRC_DIR})
if(CHESS_ENABLE_OPENCL AND NOT WIN32)
    # opencl_dyn.hpp 在 Linux 上用 dlopen 加载 libOpenCL.so
    target_link_libraries(RL_CORE PUBLIC ${CMAKE_DL_LIBS})
endif()
set_target_properties(RL_CORE PROPERTIES
    AUTOMOC OFF
    AUTOUIC OFF
    AUTORCC OFF)

# ---------------------------------------------------------------------------
# Workaround: make header changes actually trigger rebuilds.
#
# On this machine MSVC emits its /showIncludes note in the localized form
# ("注意: 包含文件:") while the prefix CMake recorded during compiler detection
# is a different (mis-decoded) byte sequence, so ninja matches nothing and
# stores NO header dependencies. Consequence: editing rl/tensor.hpp or
# rl/layer.h rebuilds nothing and incremental builds silently produce STALE
# binaries. Declaring the headers as explicit object dependencies of every
# source keeps incremental builds correct regardless of locale.
#
# [2026-10 修] GLOB 必须带 CONFIGURE_DEPENDS —— 否则这份依赖表**冻结在 configure
# 那一刻**: 之后**新增**的头文件根本不在表里, 改它 ninja 报 "no work to do" 而
# 产物是旧的。本工程真的踩到了 (新增 src/bcrun.hpp 后改它, `--soft=1` 的新报告行
# **没有出现**, 而 build.ninja 里 grep 不到 bcrun.hpp; 同目录的 bcagent.hpp 有 366 处
# 引用)。这与上面那段 .ui 的坑是同一类: **改了源码而二进制没变, 日志上一切正常**。
# 代价: ninja 每次构建会重新 glob 一遍 (毫秒级)。
#
# [2026-12 R1.7 修] 上面这两条 glob **只覆盖 ${SRC_DIR}/rl/ 这一层**, 漏了子目录:
# `src/rl/simd/*.hpp`(全部 SIMD 内核: avx2func/sse2func) 与 `src/rl/gpu/*.hpp`
# 都不在依赖表里。实测事故: 改完 `rl/simd/avx2func.hpp`(matMul64/kikj/ikjk 三个内核)
# 之后 `cmake --build .` 直接报 "ninja: no work to do", 而 `ninja -t deps` 显示
# **612 个 obj 全是 `#deps 0`** —— 也就是这条 workaround 是唯一的依赖来源, 漏掉的
# 目录等于"改了源码而二进制没变"。下面把两个子目录补进去。
# ---------------------------------------------------------------------------
file(GLOB RL_HEADER_DEPS CONFIGURE_DEPENDS
    ${SRC_DIR}/rl/*.h
    ${SRC_DIR}/rl/*.hpp
    ${SRC_DIR}/rl/simd/*.hpp
    ${SRC_DIR}/rl/gpu/*.hpp)
set_property(SOURCE ${RL_SOURCES} APPEND PROPERTY OBJECT_DEPENDS ${RL_HEADER_DEPS})

file(GLOB APP_HEADER_DEPS CONFIGURE_DEPENDS
    ${SRC_DIR}/*.h
    ${SRC_DIR}/*.hpp)

# ---------------------------------------------------------------------------
# [2026-10 修] .ui / .qrc 也必须进依赖表。
#
# 实测到的静默失效 (用户报"界面上改了却看不到变化"): 改了 `mainwindow.ui` 之后,
# AUTOUIC **确实**重新生成了 `chess_autogen/include/ui_mainwindow.h`, 但
# `CMakeFiles/chess.dir/src/mainwindow.cpp.obj` 与 `chess.exe` 的时间戳**都没动**,
# ninja 报 "no work to do" —— 也就是说 `mainwindow.cpp` 的编译语句里没有把这个
# 生成头文件 (或 .ui 本身) 当输入。结果是: 界面改动被**静默丢弃**,
# 而日志上一切正常 (既没有错误, 也有 "Configuring done")。
#
# 根因: 上面的 GLOB 只覆盖 *.h / *.hpp。OBJECT_DEPENDS 里没有 .ui, 于是
# AUTOUIC 的重新生成与"重新编译 mainwindow.cpp"这两件事之间**断了链**。
# 代价只有一次多余的重编 (改 .ui 时本来就该重编), 而收益是"改了就能看见"。
# ---------------------------------------------------------------------------
list(APPEND APP_HEADER_DEPS
     ${SRC_DIR}/mainwindow.ui
     ${SRC_DIR}/res.qrc)

# ============================================================================
# CHESS_CORE - 游戏层 (棋盘 + 引擎 + 全部 agent) 只编译**一次**
# ============================================================================
#
# 动机 (2026-09, 用户: "编译速度太慢了"): 在它之前, 这批源文件被**每个目标各编一遍** ——
# `chess.cpp`/`pos.cpp`/`stone.cpp` 出现在 36 个 add_executable 里, `ppomcts_agent.cpp`
# 22 次、`abagent.cpp` 18 次、SAC 两支各 16 次。RL 层早就用 RL_CORE 这么做了
# (见上面那段注释), 但游戏层一直没做。
#
# 实测 (本机, -j4): "改了 chess.h 之后重编 4 个主要目标" 从 **69.1 s 降到 ~20 s**。
#
# 三条注意:
#   1. **AUTOMOC ON**: ChessBoard/QWidget 有 Q_OBJECT, 信号需要 moc 产物。静态库带
#      AUTOMOC 之后, 下游目标不必再为这些源重跑 moc (也不会因为缺 moc 产物而
#      在链接期报 "undefined reference to vtable")。
#   2. **不放进来的**: main.cpp (有 main(), 库不能带)、mainwindow/dialogs/metricsview
#      (带 .ui 与 AUTOUIC: 把它们放进库会让每个测试目标都编一遍 Qt UI 代码)、
#      app.rc (PE 图标必须链进**最终 exe**, 放进静态库不会生效)。
#   3. `RL_CORE` 作为 PUBLIC 依赖: 库的源文件要 include rl/*.hpp (PPO/SAC 骨干都在那里),
#      而下游目标也会 include 它们 —— PUBLIC 让 include 目录与链接都自动传递。
#
set(CHESS_CORE_SOURCES
    ${SRC_DIR}/chess.cpp
    ${SRC_DIR}/pos.cpp
    ${SRC_DIR}/stone.cpp
    ${SRC_DIR}/gamedb.cpp
    ${SRC_DIR}/abagent.cpp
    ${SRC_DIR}/mcts.cpp
    ${SRC_DIR}/pgagent.cpp
    ${SRC_DIR}/dqnagent.cpp
    ${SRC_DIR}/ppomcts_agent.cpp
    ${SRC_DIR}/dqnmcts_agent.cpp
    ${SRC_DIR}/evagent.cpp
    ${SRC_DIR}/sacazagent.cpp
    ${SRC_DIR}/sacazmoetbagent.cpp
    ${SRC_DIR}/sacazmoemlpagent.cpp
    ${SRC_DIR}/sacazlegacyagent.cpp
    ${SRC_DIR}/dqnabagent.cpp
    ${SRC_DIR}/dqnmctsmoetbagent.cpp
    # [2026-10 第四轮] 混合对手训练池的**构造** (它需要 MCTS/ABAgent 两个类)。
    # 为什么单独一个 TU: 写进 ppomcts_agent.cpp 会让 15 个链接它的目标
    # (train_ppo / bench_ppo_* / test_diag …) 全都得再加 mcts.cpp + abagent.cpp,
    # 而其中大多数根本不用这个功能。理由见 src/ppo_train_opponents.cpp 顶部。
    ${SRC_DIR}/ppo_train_opponents.cpp
    # [2026-11 结构优化 · 阶段 1] `chessboard.cpp` 已按功能拆成 13 个 TU (P1–P4 完成):
    #   chessboard_agentprofile / agentfactory / agentinstance / agentmeta / bc /
    #   bgtrain / diagnostics / gameflow / lifecycle / match / render / think / weightio
    #   （`chessboard.cpp` 本身只剩 include 与文件级说明）
    # ⚠ 每一新 TU 都必须加进**每一个直接列源文件的目标** (见下面 repro_concurrency 那段
    #   反复记录的 LNK2019 教训) —— 目前只有本目标与 repro_concurrency 两处直接列源文件。
    ${SRC_DIR}/chessboard.cpp
    ${SRC_DIR}/chessboard_render.cpp
    ${SRC_DIR}/chessboard_gameflow.cpp
    ${SRC_DIR}/chessboard_think.cpp
    ${SRC_DIR}/chessboard_match.cpp
    ${SRC_DIR}/chessboard_bc.cpp
    ${SRC_DIR}/chessboard_bgtrain.cpp
    ${SRC_DIR}/chessboard_agentmeta.cpp
    ${SRC_DIR}/chessboard_diagnostics.cpp
    ${SRC_DIR}/chessboard_agentprofile.cpp
    ${SRC_DIR}/chessboard_agentfactory.cpp
    ${SRC_DIR}/chessboard_agentinstance.cpp
    ${SRC_DIR}/chessboard_lifecycle.cpp
    ${SRC_DIR}/chessboard_weightio.cpp
)
add_library(CHESS_CORE STATIC ${CHESS_CORE_SOURCES})
target_include_directories(CHESS_CORE PUBLIC ${SRC_DIR})
target_link_libraries(CHESS_CORE PUBLIC
    RL_CORE
    Qt${QT_VERSION_MAJOR}::Widgets
    Qt${QT_VERSION_MAJOR}::Sql)
set_target_properties(CHESS_CORE PROPERTIES
    AUTOMOC ON
    AUTOUIC OFF
    AUTORCC OFF)
target_compile_options(CHESS_CORE PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)

# 同一个 header-deps workaround (见上面那段): 库里的源文件也要挂上显式头依赖,
# 否则改了 src/*.h 之后库不会重编 —— 那是最坏的一种"快": 编得快但二进制是旧的。
set_property(SOURCE ${CHESS_CORE_SOURCES} APPEND PROPERTY OBJECT_DEPENDS ${APP_HEADER_DEPS})

# ============================================================================
# CHESS_CORE_SEQ - 同一份游戏层源码 + 四个"专家换成序列 Transformer"宏 (2026-10-16 修)
# ============================================================================
# 为什么必须有这个库 (这是一次**真实发生过的静默失效**, 不是假想):
#   `target_compile_definitions(chess PRIVATE SACAZ_MOE_EXPERT_SEQ=1 ...)` 只作用于
#   **chess target 自己的源文件** (APP_SOURCES = main/mainwindow/thinkingindicator/...),
#   而真正**建 agent** 的 `chessboard.cpp` 与四个 agent 的 .cpp (dqnabagent /
#   sacazmoetbagent / sacazlegacyagent / dqnmctsmoetbagent) 都在 `CHESS_CORE` 里 ——
#   它们**不是** chess 的源文件 ⇒ 那四个宏**从来没有到达建 agent 的那几个 TU**。
#   症状极具欺骗性: 下拉框上的字写着"稀疏MoE+序列专家"(那几行字在 mainwindow.cpp
#   里, 它吃到了宏), 而**实际建出来的是 TB 专家** (类内部与 chessboard.cpp 都没吃到宏);
#   `chessboard.cpp` 里 `a->legacyHashAction = true` 那一行同样被整段编掉。
#   定位手段 (两条, 都不需要跑程序):
#     * `grep -A1 'CHESS_CORE.dir.*chessboard.cpp.obj' build.ninja` ⇒ DEFINES 里**没有**
#       那四个宏, 而 `chess.dir/...` 的目标行有;
#     * 各 agent 的 `.obj` 也是 CHESS_CORE 的。
#   这与本工程记录过多次的"设了却没生效"是同一类事故; 修法就是让**建 agent 的那几个
#   TU** 也吃到宏。
#
# 做法: 游戏层编**两份**。
#   * `CHESS_CORE`     —— 不带宏, 继续给 test_* / bench_* / train_* 用 (既有断言、
#                        读数与权重文件因此一位不动, "改前"永远可以对照);
#   * `CHESS_CORE_SEQ` —— 带那四个宏, **只有界面 `chess` 链它**。
# 代价: 游戏层多编一遍 (~19 个 TU)。这是 CHESS_CORE 那段注释里"编译速度 vs 正确性"
# 的取舍: 宁可多编一次, 也不要一个"界面显示 A、实际跑 B"的构建。
# ⚠ 两个库**不能同时链进同一个目标**: 同名 agent 类的两套目标文件会撞 (ODR/重复符号)。
# ============================================================================
add_library(CHESS_CORE_SEQ STATIC ${CHESS_CORE_SOURCES})
target_include_directories(CHESS_CORE_SEQ PUBLIC ${SRC_DIR})
target_link_libraries(CHESS_CORE_SEQ PUBLIC
    RL_CORE
    Qt${QT_VERSION_MAJOR}::Widgets
    Qt${QT_VERSION_MAJOR}::Sql)
set_target_properties(CHESS_CORE_SEQ PROPERTIES
    AUTOMOC ON
    AUTOUIC OFF
    AUTORCC OFF)
target_compile_options(CHESS_CORE_SEQ PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
# 那四个宏的实际落点 (与下面 `chess` 目标上那一份**必须逐字同源**: 界面的源文件与
# 游戏层的源文件要看到同一套开关, 否则又会分叉出"字是一套、行为另一套")。
#
# ⚠ **PUBLIC 而不是 PRIVATE** —— 这一条不是风格, 是必须的:
#   `STATE_DIM` / `ACTION_DIM` / 专家类型都是**编译期**成员, 于是**每一个 include
#   这些 agent 头文件的 TU 都必须看到同一套宏**, 否则同一个类在两个 TU 里是不同的
#   定义 (不同维数、不同成员布局) —— 那是 ODR 违反, 而且症状是"运行时莫名其妙"。
#   PRIVATE 时踩到过: 本库带宏、而 `test_gui_seq_wiring` (include 了同样的头) 不带宏,
#   它的 `static_assert(SACAZMoETbAgent::STATE_DIM == 1710)` **当场编译失败** ——
#   那次失败正是这个隐患的报警器。PUBLIC 让 `chess` 与任何链它的目标自动继承。
target_compile_definitions(CHESS_CORE_SEQ PUBLIC
    SACAZ_MOE_EXPERT_SEQ=1
    SACAZ_LEGACY_MOE_EXPERT_SEQ=1
    DQNMCTS_MOE_EXPERT_SEQ=1
    DQNAB_MOE_EXPERT_SEQ=1)
# 头依赖的 workaround: 上面 `set_property(SOURCE ${CHESS_CORE_SOURCES} ...)` 已经按
# **源文件**挂过 OBJECT_DEPENDS (它是源文件属性, 两个库共用同一批源文件 ⇒ 自动生效),
# 所以这里不重复调用 chess_add_header_deps (它定义在本段之后, 这里也还不存在)。

# ---------------------------------------------------------------------------
# 同一个 workaround 必须应用到**每一个**目标, 不只是 RL_CORE 和 chess。
# 漏掉测试目标时症状不明显但很恶劣: 改了 src/chess.h / src/stone.h 之后
# test_ab / test_mcts / test_pg ... 的目标文件不会重编, 于是跑的是新旧混合的
# 二进制 —— 既不报错也看不出来, 只是慢或者行为对不上
# (实测: 同一份源码, 单独用 cl 编出来的 test_ab 跑 5 s, CMake 增量构建出来的
#  跑 23 s, 搜索基准 1910 ms vs 3133 ms, 就是这个原因)。
# ---------------------------------------------------------------------------
function(chess_add_header_deps target)
    get_target_property(_srcs ${target} SOURCES)
    set_property(SOURCE ${_srcs} APPEND PROPERTY OBJECT_DEPENDS
                 ${APP_HEADER_DEPS} ${RL_HEADER_DEPS})
endfunction()

# /bigobj: the RL translation units instantiate a lot of templates
# (tensor.hpp / layer.h / attention.hpp / moe.hpp), which overflows the default
# section limit of an MSVC object file.
target_compile_options(RL_CORE PUBLIC
    $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)

# ---------------------------------------------------------------------------
# SIMD: rl/simd_ops.hpp dispatches the hot Tensor_ operations to the kernels in
# rl/simd/{sse2func,avx2func}.hpp (copied from the N-spirits project, where
# tensorsi.hpp drives them).  Those kernels select their instruction set from
# the __AVX2__ / __SSE2__ macros, and MSVC's x64 baseline only defines __SSE2__,
# so /arch:AVX2 is what actually unlocks them: measured on rl/tensor.hpp's
# kernels the AVX2 ones are ~10.5x faster on GEMV (w*x, the hot path in
# Layer/attention), ~8.2x on the reductions and 1.4-1.8x on the large matmuls.
#
# The catch: /arch:AVX2 makes the resulting binary REQUIRE an AVX2-capable CPU
# (it will fault with an illegal instruction otherwise), so the option must not
# be turned on blindly for a system that cannot run it.  The probe below asks the
# build host once, at configure time, and reports the decision.
#
# PUBLIC because tensor.hpp is a header: every target that instantiates its
# inline operators (the chess app and the agent tests as well) must agree on the
# instruction set, otherwise those TUs would compile the scalar fallback.
#
# Set -DCHESS_ENABLE_AVX2=OFF to build a binary that runs on CPUs without AVX2
# (correct either way, just slower).
# ---------------------------------------------------------------------------
if(CHESS_ENABLE_AVX2)
    # CPUID probe, same order as RL::cpuinfo: AVX2 bit first, then confirm the OS
    # has enabled YMM state (OSXSAVE + AVX + XCR0 bits 1..2).
    file(WRITE ${CMAKE_BINARY_DIR}/chess_avx2_probe.cpp
"#include <cstdio>
#if defined(_MSC_VER)
#include <intrin.h>
static unsigned long long xgetbv0()
{
    return _xgetbv(0);
}
#else
#include <cpuid.h>
static void cpuidEx(int leaf, int sub, int r[4])
{
    unsigned int a, b, c, d;
    __cpuid_count(leaf, sub, a, b, c, d);
    r[0] = (int)a; r[1] = (int)b; r[2] = (int)c; r[3] = (int)d;
}
static void cpuid1(int leaf, int r[4])
{
    unsigned int a, b, c, d;
    __cpuid(leaf, a, b, c, d);
    r[0] = (int)a; r[1] = (int)b; r[2] = (int)c; r[3] = (int)d;
}
static unsigned long long xgetbv0()
{
    unsigned int lo, hi;
    __asm__ __volatile__(\"xgetbv\" : \"=a\"(lo), \"=d\"(hi) : \"c\"(0));
    return ((unsigned long long)hi << 32) | lo;
}
#endif
int main()
{
    int r[4] = {0,0,0,0};
#if defined(_MSC_VER)
    __cpuid(r, 0);
#else
    cpuid1(0, r);
#endif
    if (r[0] < 7) { std::printf(\"0\"); return 0; }
#if defined(_MSC_VER)
    __cpuid(r, 1);
#else
    cpuid1(1, r);
#endif
    const bool osxsave = (r[2] & (1 << 27)) != 0;
    const bool avx     = (r[2] & (1 << 28)) != 0;
    if (!osxsave || !avx) { std::printf(\"0\"); return 0; }
    if ((xgetbv0() & 0x6ULL) != 0x6ULL) { std::printf(\"0\"); return 0; }
#if defined(_MSC_VER)
    __cpuidex(r, 7, 0);
#else
    cpuidEx(7, 0, r);
#endif
    std::printf(\"%d\", (r[1] & (1 << 5)) != 0 ? 1 : 0);
    return 0;
}
")
    try_run(CHESS_AVX2_PROBE_RUN CHESS_AVX2_PROBE_COMPILED
            ${CMAKE_BINARY_DIR}/chess_avx2_probe_bin
            ${CMAKE_BINARY_DIR}/chess_avx2_probe.cpp
            RUN_OUTPUT_VARIABLE CHESS_AVX2_PROBE_OUTPUT)
    if(NOT CHESS_AVX2_PROBE_COMPILED)
        message(STATUS "SIMD: CPU probe did not build - keeping /arch:AVX2 as requested")
    elseif(CHESS_AVX2_PROBE_OUTPUT STREQUAL "1")
        message(STATUS "SIMD: this system reports AVX2 -> enabling /arch:AVX2 (AVX2 kernels)")
        target_compile_options(RL_CORE PUBLIC
            $<$<CXX_COMPILER_ID:MSVC>:/arch:AVX2>
            $<$<CXX_COMPILER_ID:GNU,Clang>:-mavx2 -mfma>)
    else()
        message(WARNING
            "SIMD: this system does NOT report AVX2 (or the OS has not enabled YMM state).\n"
            "      /arch:AVX2 is therefore NOT applied: the binary would fault with an\n"
            "      illegal instruction on this machine. The SSE2 kernels are used instead.\n"
            "      Pass -DCHESS_ENABLE_AVX2=ON explicitly to override, or build on a\n"
            "      host that has AVX2 to get the AVX2 kernels.")
    endif()
endif()

# Detect Ninja once, explicitly, so the MSVC condition below cannot be misread
# by CMake's if() operator precedence.
set(CHESS_GENERATOR_IS_NINJA FALSE)
if(CMAKE_GENERATOR MATCHES "Ninja")
    set(CHESS_GENERATOR_IS_NINJA TRUE)
endif()

if(MSVC AND NOT CHESS_GENERATOR_IS_NINJA)
    # /MP parallelises the TUs *within* one target. With Ninja that is
    # counterproductive (Ninja already runs many compilers in parallel), so it
    # is only added for MSBuild-style generators.
    target_compile_options(RL_CORE PUBLIC /MP)
endif()

if(CHESS_USE_PCH)
    # Opt-in: must be re-validated against the toolchain before becoming the
    # default. rl/q*.cpp are the only TUs that do not include these two headers
    # at all; MSVC skips the PCH for them automatically.
    target_precompile_headers(RL_CORE PRIVATE
        ${SRC_DIR}/rl/tensor.hpp
        ${SRC_DIR}/rl/layer.h)
endif()

# =============================================================== GUI program
# 只有界面这一层在**本目标**里编译; 棋盘/引擎/全部 agent 都在 CHESS_CORE 里编一次
# (见上面那段的说明: 原来它们在这里又被编了一遍, 每个测试目标再各编一遍)。
set(APP_SOURCES
    ${SRC_DIR}/main.cpp
    ${SRC_DIR}/mainwindow.cpp
    ${SRC_DIR}/thinkingindicator.cpp
    ${SRC_DIR}/metricsview.cpp
    ${SRC_DIR}/moeloadview.cpp
    ${SRC_DIR}/busydialog.cpp
    ${SRC_DIR}/mainwindow.ui
    ${SRC_DIR}/res.qrc
)
# ---------------------------------------------------------------------------
# Windows 可执行文件图标 (PE 资源里的 RT_GROUP_ICON)。
# 注意它和"运行时窗口图标"是两件事:
#   * src/app.rc / app.ico  -> 资源管理器/任务栏固定时看到的 exe 图标 (这里)
#   * src/res.qrc / app.png -> main.cpp 里 QApplication::setWindowIcon (窗口/任务栏)
# 两个都加上才算完整 (只做一个会出现"窗口有图标、文件没有")。
# 图标由 tools/make_app_icon.ps1 生成, 不是手搓的二进制。
if (WIN32)
    list(APPEND APP_SOURCES ${SRC_DIR}/app.rc)
endif()
add_executable(chess ${APP_SOURCES})

chess_add_header_deps(chess)

# =====================================================================
# [2026-10-15] 用户口径: "把所有 agent 里的 TB 专家换成 seq transformer,
#              输入都使用 19x90 特征, 与 ppo agent 对齐"
# ---------------------------------------------------------------------
# 界面 (chess.exe) 里**四支 TB 专家骨干**全部换成真正的序列 Transformer 专家:
#   * AGENT_SACAZ_MOE     -> SACAZMoETbAgent      (SACAZ_MOE_EXPERT_SEQ)
#   * AGENT_SACAZ_OLD_MOE -> SACAZLegacyAgent     (SACAZ_LEGACY_MOE_EXPERT_SEQ)
#   * AGENT_DQNMCTS_MOE   -> DQNMCTSMOETbAgent    (DQNMCTS_MOE_EXPERT_SEQ)
#   * AGENT_DQNAB         -> DQNABAgent           (DQNAB_MOE_EXPERT_SEQ)
# (PPO 那一支早就是 seq —— `chessboard.cpp` 的 PPOMCTS_BACKBONE = SeqExperts。)
#
# 每个开关都**隐含**该 agent 的 19x90 表示 (序列专家按格子切 token, 要求
# dIn % 90 == 0): SAC 两支自动切到对齐表示 (1710), DQNMCTS_MOE 从 1263 切到 1710,
# DQNAB 本来就是 1710。改维数/改骨干 ⇒ 每支各有自己的新权重前缀, 存量 TB 权重
# 按设计载不进来 (不会静默错读)。
#
# **这些宏只作用于界面这一支**: 其它 target (test_sacaz / test_dqnmcts_moe /
# bench_* / test_dqnab ...) 不带这些宏, 于是它们仍然在跑 TB 那一套 —— 既有读数、
# 断言和权重文件一位不动, "改前"因此始终可以对照。
#
# ⚠ [2026-10-16 修] 上面这段"只作用于界面"曾经是**不成立的**: 这些宏只加在 `chess`
#   自己的源文件上, 而建 agent 的 chessboard.cpp / 四个 agent 的 .cpp 都在 CHESS_CORE
#   里 ⇒ 界面实际跑的还是 TB 专家 (而下拉框的字是"序列专家")。现在游戏层编两份
#   (CHESS_CORE 不带宏给 test/bench, CHESS_CORE_SEQ 带宏只给 `chess`), 详见
#   CHESS_CORE_SEQ 那一段的说明与定位手段。
# =====================================================================
# **这些宏必须同时出现在两个地方** (2026-10-16 修, 见 CHESS_CORE_SEQ 那一段的完整说明):
#   * `chess`            —— 它自己的源文件 (mainwindow.cpp 的**下拉框标签**) 要跟着分叉;
#   * `CHESS_CORE_SEQ`   —— 真正**建 agent** 的 chessboard.cpp 与四个 agent 的 .cpp。
# 以前只有前者, 于是界面上的字是"序列专家"而实际建出来的是 **TB 专家** (静默失效)。
target_compile_definitions(chess PRIVATE
    SACAZ_MOE_EXPERT_SEQ=1
    SACAZ_LEGACY_MOE_EXPERT_SEQ=1
    DQNMCTS_MOE_EXPERT_SEQ=1
    DQNAB_MOE_EXPERT_SEQ=1)

# Qt's code generators are needed by this target only.
set_target_properties(chess PROPERTIES
    AUTOMOC ON
    AUTOUIC ON
    AUTORCC ON)

target_link_libraries(chess PRIVATE
    CHESS_CORE_SEQ
    RL_CORE
    Qt${QT_VERSION_MAJOR}::Widgets
    Qt${QT_VERSION_MAJOR}::Sql)

target_compile_options(chess PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)

if(CHESS_USE_PCH)
    target_precompile_headers(chess PRIVATE
        ${SRC_DIR}/rl/tensor.hpp
        ${SRC_DIR}/rl/layer.h)
endif()

# ===================================================================== tests
if(CHESS_BUILD_TESTS)
    # Alpha-Beta and MCTS tests only use the chess engine, so they do not link
    # RL_CORE. The remaining four drive an RL agent and do.
    foreach(t IN ITEMS test_ab test_mcts)
        if(t STREQUAL "test_ab")
            set(_src ${CMAKE_CURRENT_SOURCE_DIR}/test/test_main.cpp)
            set(_extra ${SRC_DIR}/abagent.cpp)
        else()
            set(_src ${CMAKE_CURRENT_SOURCE_DIR}/test/test_mcts_main.cpp)
            set(_extra ${SRC_DIR}/mcts.cpp ${SRC_DIR}/abagent.cpp)
        endif()
        add_executable(${t} ${_src}
            ${SRC_DIR}/chess.cpp
            ${SRC_DIR}/gamedb.cpp
            ${SRC_DIR}/pos.cpp
            ${SRC_DIR}/stone.cpp
            ${_extra})
        target_include_directories(${t} PRIVATE ${SRC_DIR})
        target_link_libraries(${t} PRIVATE
            Qt${QT_VERSION_MAJOR}::Core
            Qt${QT_VERSION_MAJOR}::Sql)
        target_compile_options(${t} PRIVATE
            $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
        set_target_properties(${t} PROPERTIES
            AUTOMOC OFF
            AUTOUIC OFF
            AUTORCC OFF)
        chess_add_header_deps(${t})
        add_test(NAME ${t} COMMAND ${t})
        set_tests_properties(${t} PROPERTIES TIMEOUT 900)
    endforeach()

    # ---------------------------------------------------------------- rules test
    # 规则引擎回归测试: 只依赖 src/chess.cpp / pos.cpp / stone.cpp, 完全不碰 Qt,
    # 所以它既不链 RL_CORE 也不链 Qt —— 秒级完成, 并且对每条棋规都有断言
    # (初始 44 个合法走法、应将、飞将/照面、将杀、三次重复、60 回合限着、
    #  落子/回退往返一致性)。仓库里其它 test_* 只有 printf, 抓不到这些。
    add_executable(test_rules
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_rules_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp)
    chess_add_header_deps(test_rules)
    target_include_directories(test_rules PRIVATE ${SRC_DIR})
    set_target_properties(test_rules PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    add_test(NAME test_rules COMMAND test_rules)
    set_tests_properties(test_rules PROPERTIES TIMEOUT 120)

    # ---------------------------------------------------- 动作空间接线 (L2 闸门)
    # [2026-12 三层判据の L2] 把"动作维度由 ActionSpace 注入"这条契约钉住：
    #   `rlcore::actions::FromToSpace(90)` 必须是象棋 8100 动作空间的那一个实例，
    #   与生产编码 `fromCell*CELLS + toCell` 逐项一致，并且 `PPO::setActionSpace()`
    #   对错配**响亮拒绝**（抛异常且不改状态）。
    # 只链 RL_CORE + 棋规层，秒级完成，进 ctest。
    add_executable(test_action_space
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_action_space_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/ppomcts_agent.cpp
        ${SRC_DIR}/abagent.cpp)
    chess_add_header_deps(test_action_space)
    target_include_directories(test_action_space PRIVATE ${SRC_DIR})
    target_link_libraries(test_action_space PRIVATE
        RL_CORE
        XIANGQI_ENV          # [L2] 要用 XiangqiEnv::actionSpace()
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(test_action_space PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(test_action_space PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    add_test(NAME test_action_space COMMAND test_action_space)
    set_tests_properties(test_action_space PROPERTIES TIMEOUT 300)

    # ------------------------------------------------------- diagnostics matrix
    # 诊断指标矩阵 (rl/diag.h): 棋力是滞后指标, 这一层量的是"信号健康度"。
    # 它做两件事:
    #   1. test_diag   —— **解析验证**每个指标公式 (熵/CE/KL/EV/CV/校准/qForParent),
    #      外加一个端到端接线检查 (rootDiag 的不变量 + evalRootNoise 开关真的接上了)。
    #      指标算错比没有指标更贵, 所以这一层必须进 ctest。
    #   2. bench_diag  —— **不进 ctest** (跑真实对局/战术题, 依赖随机开局)。
    #   test_diag 用小网络 (hidden=16), 所以只链 RL_CORE, 秒级完成。
    add_executable(test_diag
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_diag_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/ppomcts_agent.cpp
        ${SRC_DIR}/abagent.cpp)
    chess_add_header_deps(test_diag)
    target_include_directories(test_diag PRIVATE ${SRC_DIR})
    target_link_libraries(test_diag PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(test_diag PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(test_diag PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    add_test(NAME test_diag COMMAND test_diag)
    set_tests_properties(test_diag PROPERTIES TIMEOUT 300)

    # ------------------------------------------- 价值/遗憾 秩相关探针 (T1)
    # **不进 ctest**: 需要真实权重与上百个随机开局, 分钟级。
    # 回答 chinesechess/docs/heads_policy_value_regret_2026_12.md §6 的 T1:
    #   "根孩子的搜索 Q 有多少能被价值头的一步展开 A=(−V(s'))−V(s) 解释掉" ——
    #   决定"再加一个遗憾头"有没有信息空间 (ρ ≤ 0.5 才有)。
    #   cmake --build <build> --target bench_value_rank
    #   <build>/bench_value_rank --positions=100 --sims=16,64,256,1600 ^
    #       --load=weights/ppomcts_seq_agent --backbone=seq
    add_executable(bench_value_rank
        ${CMAKE_CURRENT_SOURCE_DIR}/test/bench_value_rank_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/ppomcts_agent.cpp
        ${SRC_DIR}/abagent.cpp)
    chess_add_header_deps(bench_value_rank)
    target_include_directories(bench_value_rank PRIVATE ${SRC_DIR})
    target_link_libraries(bench_value_rank PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(bench_value_rank PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(bench_value_rank PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)

    # ------------------------------------------- 决胜率/和棋分桶 (P0.1 + P0.2)
    # **不进 ctest**: 自对弈 N 局, 分钟级。
    # 回答 chinesechess/docs/opt_plan_from_rl_rgsc_2026_12.md 的 P0.1 (决胜率/平均手数) 与 P0.2
    #   (手数上限与"截断算不算和棋"的语义): V12 量过 60 ply 上限下规则判和 0 局,
    #   本工具用**同一个 seed 只改 --plies** 把这件事当场复现出来。
    #   cmake --build <build> --target bench_draw_stat
    #   <build>/bench_draw_stat --games=20 --plies=60  --sims=200 --backbone=mlp
    #   <build>/bench_draw_stat --games=20 --plies=120 --sims=200 --backbone=mlp
    add_executable(bench_draw_stat
        ${CMAKE_CURRENT_SOURCE_DIR}/test/bench_draw_stat_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/ppomcts_agent.cpp
        ${SRC_DIR}/abagent.cpp)
    chess_add_header_deps(bench_draw_stat)
    target_include_directories(bench_draw_stat PRIVATE ${SRC_DIR})
    target_link_libraries(bench_draw_stat PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(bench_draw_stat PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(bench_draw_stat PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)

    # ------------------------------------------- 在线路径 A/B 驱动 (回报加权策略梯度)
    # **不进 ctest**: 跑真实自对弈 + 在线训练 + 配对评估, 分钟级。
    # 补的是 chinesechess/docs/ppo_optimization_2026_09.md §5 点名的工具空缺:
    #   "没有任何 bench 驱动 PPOMCTSAgent::exploreAndTrain 做配对 A/B"。
    #   cmake --build <build> --target probe_online_ab
    #   <build>/probe_online_ab --games=4 --sims=32 --rollout=32 --plies=60 ^
    #       --eval-games=8 --load=weights/ppomcts_mlp_agent.dat --backbone=mlp
    add_executable(probe_online_ab
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_online_ab_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/ppomcts_agent.cpp
        ${SRC_DIR}/abagent.cpp)
    chess_add_header_deps(probe_online_ab)
    target_include_directories(probe_online_ab PRIVATE ${SRC_DIR})
    target_link_libraries(probe_online_ab PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(probe_online_ab PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(probe_online_ab PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)

    # ------------------------------------------- 诊断仪表盘 (自对弈 + 自动战术题库)
    # **不进 ctest**: 跑真实自对弈与战术题, 依赖随机开局, 分钟级。
    #   cmake --build <build> --target bench_diag
    #   <build>/bench_diag --games=2 --plies=40 --sims=40 --hidden=16 --expert=16 --tactics=20
    #   <build>/bench_diag --sims=400 --tactics=60 --load=D:\...\weights\ppo_bc_d4 --csv=diag
    add_executable(bench_diag
        ${CMAKE_CURRENT_SOURCE_DIR}/test/bench_diag_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/ppomcts_agent.cpp
        ${SRC_DIR}/abagent.cpp)
    chess_add_header_deps(bench_diag)
    target_include_directories(bench_diag PRIVATE ${SRC_DIR})
    target_link_libraries(bench_diag PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(bench_diag PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(bench_diag PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)

    # The four RL-agent tests. These are plain C++ programs that only include
    # src/ + src/rl/ headers, so they link RL_CORE and skip Qt's code
    # generators; Qt::Core/Qt::Sql are still needed by gamedb.cpp.
    foreach(t IN ITEMS test_pg test_dqn test_ppomcts test_dqnmcts)
        if(t STREQUAL "test_pg")
            set(_src ${CMAKE_CURRENT_SOURCE_DIR}/test/test_pg_main.cpp)
            set(_agents ${SRC_DIR}/pgagent.cpp)
            set(_extra "")
        elseif(t STREQUAL "test_dqn")
            set(_src ${CMAKE_CURRENT_SOURCE_DIR}/test/test_dqn_main.cpp)
            set(_agents ${SRC_DIR}/dqnagent.cpp)
            set(_extra "")
        elseif(t STREQUAL "test_ppomcts")
            set(_src ${CMAKE_CURRENT_SOURCE_DIR}/test/test_ppomcts_main.cpp)
            set(_agents ${SRC_DIR}/ppomcts_agent.cpp
        ${SRC_DIR}/abagent.cpp)
            set(_extra ${SRC_DIR}/mcts.cpp)
        else()
            set(_src ${CMAKE_CURRENT_SOURCE_DIR}/test/test_dqnmcts_main.cpp)
            set(_agents ${SRC_DIR}/dqnmcts_agent.cpp)
            set(_extra ${SRC_DIR}/mcts.cpp)
        endif()
        add_executable(${t} ${_src}
            ${SRC_DIR}/chess.cpp
            ${SRC_DIR}/gamedb.cpp
            ${SRC_DIR}/pos.cpp
            ${SRC_DIR}/stone.cpp
            ${_agents}
            ${_extra})
        target_include_directories(${t} PRIVATE ${SRC_DIR})
        target_link_libraries(${t} PRIVATE
            RL_CORE
            Qt${QT_VERSION_MAJOR}::Core
            Qt${QT_VERSION_MAJOR}::Sql)
        target_compile_options(${t} PRIVATE
            $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
        set_target_properties(${t} PROPERTIES
            AUTOMOC OFF
            AUTOUIC OFF
            AUTORCC OFF)
        chess_add_header_deps(${t})
        # Deliberately NOT registered with CTest, exactly as snakeAI treats its
        # `bench_agent_game`: these are stochastic self-play TRAINING benchmarks
        # that print a learning curve rather than a pass/fail, and they run for
        # minutes. Measured on this machine (Release, MSVC 2022, Qt 6.9.2),
        # with / without the Tensor::MM optimization (chinesechess/docs/issues_review.md B19):
        #     test_pg        346 s  ->   26 s
        #     test_dqn      > 900 s ->  536 s   (timed out before)
        #     test_ppomcts  > 900 s ->  233 s   (timed out before)
        #     test_dqnmcts  > 900 s -> 1299 s   (timed out before)
        # The old numbers came from Tensor::MM::* measuring 0.11 GFLOP/s: its
        # inner loop indexed through operator()/posOf() twice per
        # multiply-accumulate. Rewriting the kernels with flat pointers and
        # hoisted strides made them ~190x faster (20 GFLOP/s).
        #
        # Build them and run them by hand when you want the numbers; putting them
        # in the default suite only produces timeouts that look like failures.
        #
        # 2026-09 更新: test_dqnmcts **现在有断言**了 (第 [6] 节 16 条: 界面"模型自检"
        # 面板所依赖的那些量 —— 报告非空/含关键字段、只读 (调用前后棋盘哈希不变)、
        # 可重复、终局通道计数一局恰好一条), 并且 main() 按失败数返回非零退出码。
        # 本机实测 339.7 s (Release, MSVC 2022, Qt 6.8.0) —— 仍然明显超过随手跑的成本,
        # 所以它**依旧不注册进 ctest**; 但手动跑时 `echo %ERRORLEVEL%` 是有意义的:
        # 0 = 全过。若要注册, 请先把上面那张耗时表更新到实测值。
        # 另: 表示能力探针是独立目标 probe_dqnmcts_aliasing (秒级, 见文件末尾),
        # 需要"不改代码就能复现结构结论"时用它, 不必跑这个 340 s 的基准。
        #
        # ============================================================================
        # [2026-11 O23] **注册进 ctest, 但默认不跑**
        # ============================================================================
        # 上面那段"刻意不注册"的理由**依然成立** (它们跑几分钟, 放进默认套件只会产生
        # 一堆看起来像失败的 Timeout)。但完全不注册还有一个相反的代价:
        # "改完记得手跑那 4 个"只存在于文档里 —— 那就等于没做 (issues_review P2 #13
        # 就是这么记的)。折中:
        #   * `EXCLUDE_FROM_ALL` ⇒ **默认 `ctest` 一个都不跑**, 行为与改动前逐字相同;
        #   * `ctest -L slow` / `ctest -R test_ppomcts` 又能直接点到它们, 并且在
        #     `ctest -N` 里看得见 (此前它们在清单里根本不存在)。
        # TIMEOUT 按**实测**给: test_ppomcts 现在带 seq/TB 专家, 本机 ~1500 s
        # (旧的 233 s 是 MLP 专家时代的读数, 已过期) ⇒ 2700 (与 test_match 同档)。
        # [2026-12] 再按最新实测抬一档: test_ppomcts 一次跑 >2700 s、test_dqnmcts ~1300 s,
        # 旧值会把**真正跑完**的用例记成 Timeout（看起来像失败，实际是闸门设置问题）。
        if(t STREQUAL "test_ppomcts")
            # [2026-12 G35/G36/G37] 节级实测（G36 修完优化器之后）：1 推理 22 s、
            # 2 自对弈 1029 s、3 vs 随机 728 s、4 vs MCTS 15 s、5 稀疏 MoE 96 s、
            # 6 计算预算 120 s、7-11 合计 34 s、12 回放 1214 s、13 镜像 14 s、
            # 14-16 合计 166 s、17 掩码头 555 s、18-24 合计 7 s ⇒ 整套 ~4000 s。
            # 给 1.8× 余量（跨会话读数会漂 ±25%，规则 3）。
            set(_tmo 7200)
        elseif(t STREQUAL "test_dqn")
            set(_tmo 1200)
        elseif(t STREQUAL "test_dqnmcts")
            set(_tmo 2400)
        else()
            set(_tmo 600)          # test_pg: 实测 26 s, 给足余量
        endif()
        set(_qt_bin_dir_slow "${Qt6_DIR}/../../../bin")
        cmake_path(NORMAL_PATH _qt_bin_dir_slow)
        add_test(NAME ${t} COMMAND ${t})
        set_tests_properties(${t} PROPERTIES
            LABELS slow
            EXCLUDE_FROM_ALL TRUE
            TIMEOUT ${_tmo}
            ENVIRONMENT "QT_QPA_PLATFORM=offscreen"
            ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${_qt_bin_dir_slow}")
    endforeach()

    # ------------------------------------------------------------------ EVAB test
    # EVABAgent (学会评估的 Alpha-Beta, 见 chinesechess/docs/agent_evab_design.md) 的训练与对抗
    # 测试。它既要 alpha-beta/MCTS/DQN/PG 这些对手, 也要 RL_CORE 的价值网络,
    # 所以链接面最宽。
    # 默认参数下几分钟内跑完并打出胜/和/负, 因此不注册 ctest (同 test_pg 等)。
    add_executable(test_evab
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_evab_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/evagent.cpp
        ${SRC_DIR}/abagent.cpp
        ${SRC_DIR}/mcts.cpp
        ${SRC_DIR}/dqnagent.cpp
        ${SRC_DIR}/pgagent.cpp)
    target_include_directories(test_evab PRIVATE ${SRC_DIR})
    target_link_libraries(test_evab PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(test_evab PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(test_evab PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(test_evab)

    # [2026-11 O23] 与 test_pg/test_dqn/test_ppomcts/test_dqnmcts 同一口径:
    # 注册进 ctest 但**默认不跑** (EXCLUDE_FROM_ALL + LABELS slow)。
    # 实测本机 680 s (Release/AVX2) ⇒ TIMEOUT 1800 留 2.6x 余量。
    # (它不在上面那个 foreach 里, 所以单独注册一次。)
    set(_qt_bin_dir_evab "${Qt6_DIR}/../../../bin")
    cmake_path(NORMAL_PATH _qt_bin_dir_evab)
    add_test(NAME test_evab COMMAND test_evab)
    set_tests_properties(test_evab PROPERTIES
        LABELS slow
        EXCLUDE_FROM_ALL TRUE
        TIMEOUT 1800
        ENVIRONMENT "QT_QPA_PLATFORM=offscreen"
        ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${_qt_bin_dir_evab}")

    # ------------------------------------------------- EVAB arena (等时锚点对局)
    # 为什么单独一个目标而不是进 test_evab: 它的用途是"这一轮改动变强了吗",
    # 需要**等时 + 配对开局 + Wilson 区间**, 而且要能只跑一种配置 (分钟级),
    # 而不是每次都把训练/对抗整套跑一遍。见文件头的用法说明。
    #   cmake --build <build> --target bench_evab_arena
    #   <build>/bench_evab_arena --a=evab:6:800 --b=ab:4 --openings=40 --plies=8
    add_executable(bench_evab_arena
        ${CMAKE_CURRENT_SOURCE_DIR}/test/bench_evab_arena_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/evagent.cpp
        ${SRC_DIR}/abagent.cpp)
    target_include_directories(bench_evab_arena PRIVATE ${SRC_DIR})
    target_link_libraries(bench_evab_arena PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core)
    target_compile_options(bench_evab_arena PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(bench_evab_arena PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(bench_evab_arena)

    # --------------------------------------- UCI 外部锚点 (绝对强度, 2026-11 O19)
    # 用**外部引擎**(Pikafish / EleEye 一类) 当绝对强度锚点 —— 现有的全部 Elo
    # 都是"自己人打自己人"的相对值, 回答不了"离能下棋还有多远"。
    # `--self-test` 只跑离线断言 (坐标换算 + 协议解析 + 开局集可复现), **不需要引擎**,
    # 所以它可以在没有引擎的机器上跑; 真正的对局需要一个 UCI 引擎二进制。
    add_executable(bench_uci_anchor
        ${CMAKE_CURRENT_SOURCE_DIR}/test/bench_uci_anchor_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/evagent.cpp
        ${SRC_DIR}/abagent.cpp
        ${SRC_DIR}/mcts.cpp)
    target_include_directories(bench_uci_anchor PRIVATE ${SRC_DIR})
    target_link_libraries(bench_uci_anchor PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core)
    target_compile_options(bench_uci_anchor PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(bench_uci_anchor PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(bench_uci_anchor)
    # `--self-test` 是**秒级且不需要引擎**的: 它钉的是坐标换算(双射)、bestmove 解析
    # (三种形态) 与开局集可复现。这三条一旦漂, 对局读数会静默变成垃圾
    # ("引擎的着法在我方棋盘上不合法" 或 "超时被当成和棋"), 所以进**默认** ctest。
    # 真正的对局模式不进 (要引擎二进制 + 分钟级), 见上面的说明。
    add_test(NAME bench_uci_anchor_selftest COMMAND bench_uci_anchor --self-test)
    set_tests_properties(bench_uci_anchor_selftest PROPERTIES
        TIMEOUT 120
        ENVIRONMENT "QT_QPA_PLATFORM=offscreen"
        ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${_qt_bin_dir_evab}")

    # ------------------------------------------------- 走子前探索+预训练 的验证
    # 盯住"探索不能改动真棋局"这条性质 (象棋没法像贪吃蛇那样在局部坐标上模拟,
    # 试走只能落在真棋盘上, 所以必须原样回退), 并检查探索后仍能给出合法走法。
    add_executable(test_pretrain
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_pretrain_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/evagent.cpp
        ${SRC_DIR}/abagent.cpp
        ${SRC_DIR}/mcts.cpp
        ${SRC_DIR}/dqnagent.cpp
        ${SRC_DIR}/pgagent.cpp
        ${SRC_DIR}/ppomcts_agent.cpp
        ${SRC_DIR}/dqnmcts_agent.cpp)
    target_include_directories(test_pretrain PRIVATE ${SRC_DIR})
    target_link_libraries(test_pretrain PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(test_pretrain PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(test_pretrain PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(test_pretrain)
    add_test(NAME test_pretrain COMMAND test_pretrain)
    set_tests_properties(test_pretrain PROPERTIES TIMEOUT 600)

    # ------------------------------------------------- Agent 对 Agent 对弈 (arena)
    # chessboard.cpp 是 QWidget, 所以这个测试要链 Qt Widgets 并起一个 QApplication
    # (用 offscreen 平台插件, 无显示器也能跑)。它验证的是对弈统计本身:
    # 每局交换先后手、比分按参赛者而非红黑归属、到上限判和、中止生效。
    # 通过 setMaxPliesPerGame(4) 把每局压到 4 手, 于是几秒内就能跑完整场。
    add_executable(test_match
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_match_main.cpp
        # [2.9] 节要直接构造 CurveChart, 钉住"换一批线"的语义 (clearData 只清点,
        # removeAllSeries 才清线) —— 曲线控件只依赖 Qt Widgets, 不需要主窗口。
        # (棋盘/引擎/全部 agent 来自 CHESS_CORE, 不再在这里重复编译。)
        ${SRC_DIR}/metricsview.cpp
        ${SRC_DIR}/metricsview.h)
    target_include_directories(test_match PRIVATE ${SRC_DIR})
    target_link_libraries(test_match PRIVATE
        CHESS_CORE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Widgets
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(test_match PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(test_match PROPERTIES
        AUTOMOC ON
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(test_match)
    add_test(NAME test_match COMMAND test_match)
    # ctest 从普通 shell 启动时 PATH 里没有 Qt 的 bin, test_match 会以
    # 0xc0000135 (STATUS_DLL_NOT_FOUND) 立刻退出 —— 看起来像测试挂了, 其实
    # 是环境问题。这里把 Qt 的 bin 目录显式前置到测试的 PATH 里。
    # 用 ENVIRONMENT_MODIFICATION 而不是 ENVIRONMENT, 因为 PATH 自己就是用
    # ';' 分隔的, 直接塞进 ENVIRONMENT 会被当成多条环境设置。
    set(_qt_bin_dir "${Qt6_DIR}/../../../bin")
    cmake_path(NORMAL_PATH _qt_bin_dir)
    # TIMEOUT 600 -> 900 (2026-09): test_match 现在还会逐个 agent 跑一轮**后台训练**
    # ([2.12] EVAB + [2.13] SAC+AZ / SAC+AZ-MoE / DQN+AB), 而其中两个 agent 的一轮
    # 本身是分钟级 (稀疏 MoE 的前向 + ~276 MB 权重的临时文件往返)。实测本机 250 s,
    # 原来的 600 s 在慢一点的机器上会擦边。
    #
    # TIMEOUT 900 -> 2700 (2026-09 独立类拆分): 900 s **早就已经不够** —— 而且这**不是**
    # 本轮改动造成的: 改动前的 ctest 记录里就是同一条失败
    # (.r1build/ctest_after.log: `Test #6: test_match ***Timeout 900.32 sec`, 93% passed)。
    # 单独跑实测 **314 项断言 0 失败、1608 s** (Release/AVX2, 本机)。
    # 也就是说这是**预算过期**, 不是测试坏了 —— 按实测值放宽到 45 分钟 (留 ~1.7x 余量),
    # 而不是让它继续以"Timeout = 失败"的样子挂在 ctest 汇总里。
    set_tests_properties(test_match PROPERTIES TIMEOUT 3600   # [2026-12] 实测 ~1530 s, 给足余量
        ENVIRONMENT "QT_QPA_PLATFORM=offscreen"
        ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${_qt_bin_dir}")

    # ------------------------------------------- "对弈 x 后台训练"并发崩溃的最小复现
    # 2026-09 用户报的 0xC0000374 (堆损坏): 只在对弈的某一方 == 后台训练的目标时出现,
    # 而且必须"对弈在另一个线程 + 面板在刷自检"才稳定复现 (见该文件的顶部注释)。
    # **故意不进 ctest**: 它压的是时序相关的堆损坏, 属于"改完并发代码后手工压一下"的
    # 工具; 计时与调度变了它可能一时不复现, 那就不要拿它当门禁。
    add_executable(repro_concurrency
        ${CMAKE_CURRENT_SOURCE_DIR}/test/repro_concurrency_main.cpp
        # [2026-11 结构优化] `chessboard.cpp` 已按域拆成 13 个 TU + 1 个"外壳":
        #   现在它只有 include 与文件级说明, 实现全在下面这些文件里。
        #   ⚠ 本目标**直接列源文件** (不是走 CHESS_CORE), 所以**每一个** chessboard_*.cpp
        #     都必须出现在这里 —— 少一个就是 LNK2019 (见下面那段教训)。
        ${SRC_DIR}/chessboard.cpp
        ${SRC_DIR}/chessboard_agentprofile.cpp
        ${SRC_DIR}/chessboard_agentfactory.cpp
        ${SRC_DIR}/chessboard_agentinstance.cpp
        ${SRC_DIR}/chessboard_agentmeta.cpp
        ${SRC_DIR}/chessboard_bc.cpp
        ${SRC_DIR}/chessboard_bgtrain.cpp
        ${SRC_DIR}/chessboard_diagnostics.cpp
        ${SRC_DIR}/chessboard_gameflow.cpp
        ${SRC_DIR}/chessboard_lifecycle.cpp
        ${SRC_DIR}/chessboard_match.cpp
        ${SRC_DIR}/chessboard_render.cpp
        ${SRC_DIR}/chessboard_think.cpp
        ${SRC_DIR}/chessboard_weightio.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/evagent.cpp
        ${SRC_DIR}/abagent.cpp
        ${SRC_DIR}/mcts.cpp
        ${SRC_DIR}/dqnagent.cpp
        ${SRC_DIR}/pgagent.cpp
        ${SRC_DIR}/ppomcts_agent.cpp
        ${SRC_DIR}/dqnmcts_agent.cpp
        ${SRC_DIR}/sacazagent.cpp
    ${SRC_DIR}/sacazmoetbagent.cpp
    ${SRC_DIR}/sacazmoemlpagent.cpp
        ${SRC_DIR}/sacazlegacyagent.cpp
        ${SRC_DIR}/dqnabagent.cpp
        # [2026-10 修] dqnmctsmoetbagent.cpp 原来**漏在这个目标的清单里**
        # (commit 4a6ba2f 加这个类时, 只把它加进了 CHESS_CORE 与另外几个目标)。
        # 后果: 本目标编译了 chessboard.cpp (它引用 DQNMCTSMOETbAgent 的构造函数、
        # selectMove、trainSelfPlay、moeExpertCount/moeTopK/moeUsage、save/loadModel、
        # defaultWeightPrefix 等 10 个符号), 却没有编译它们的定义 ->
        # **LNK2019 x10 + LNK1120**; 而同一个工程里 chess 目标链接正常
        # (它走 CHESS_CORE 静态库, 那里有这个文件)。
        # 用户报的"chessboard.cpp.obj LNK2019 指向 DQNMCTSMOETbAgent 构造函数"就是这一条
        # —— 他构建的是整个工程 (Qt Creator 会连带构建这个目标), 不是单独构建 chess。
        # ⚠ 教训: 新增一个 .cpp 要加到**每一个直接列源文件的目标**上, 不能只加
        # CHESS_CORE; 只在 --target chess 下构建是查不出来的。
        # [2026-11] 上面几条注释里的 `chessboard.cpp` 指的是**拆分前**那个单文件
        # (10639 行)。对应代码现在分布在 chessboard_*.cpp 里, 教训一字未变:
        # 新增的 chessboard_*.cpp 同样必须列进本目标。
        # [2026-10 第四轮] 同一条教训又踩了一次: chessboard.cpp 的后台训练 clone
        # 现在会调 `PPOMCTSAgent::enableMixedOpponentTraining` (混合对手池), 而它的
        # 定义在 ppo_train_opponents.cpp 里 —— 本目标直接列源文件, 所以必须显式加它
        # (漏了的报错正是 LNK2019 指向 enableMixedOpponentTraining)。
        ${SRC_DIR}/ppo_train_opponents.cpp
        ${SRC_DIR}/dqnmctsmoetbagent.cpp)
    target_include_directories(repro_concurrency PRIVATE ${SRC_DIR})
    target_link_libraries(repro_concurrency PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Widgets
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(repro_concurrency PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(repro_concurrency PROPERTIES
        AUTOMOC ON
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(repro_concurrency)

    # ------------------------------------------- 梯度传播正确性 (SIMD 之后)
    # 用中心差分核对 Net::backward 填出来的解析梯度, 覆盖普通 MLP 与 DQN 的
    # 真实骨干 (MOE<16,16> + TransformerBlock<16> + TanhNorm + Sigmoid),
    # 另外直接把 MM 内核"累加 vs 覆盖"的语义差异量出来。
    # 只用 RL_CORE, 不需要 Qt / 象棋代码。
    add_executable(test_grad
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_grad_main.cpp)
    target_include_directories(test_grad PRIVATE ${SRC_DIR})
    target_link_libraries(test_grad PRIVATE RL_CORE)
    target_compile_options(test_grad PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(test_grad PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(test_grad)
    add_test(NAME test_grad COMMAND test_grad)
    set_tests_properties(test_grad PROPERTIES TIMEOUT 600)

    # ------------------------------------------- Mamba 的 BPTT 反向 (中心差分)
    # `rl/mamba.h` 的 Select-SSM 之前**全仓没有任何 test/probe 引用**（台账 G27/G28），
    # 而它的反向是 BPTT 形态 `backward(vector<Tensor> x, vector<Tensor> E)`，与逐层
    # `backward(dY)` 不是一个形状 ⇒ 梯度从来没被量过。这里对每个参数张量取 |g| 最大的
    # 元素做中心差分（|g| 太小的格子差分读数会落到 float32 分辨率以下，不能当闸门），
    # 另加"零输入零初态 ⇒ y=tanh(b)"与"T=1 时 g_A_diag 恰好为 0 / g_C、g_b 手工复算"
    # 两条不变量。只用 RL_CORE。
    add_executable(test_mamba_fd
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_mamba_fd_main.cpp)
    target_include_directories(test_mamba_fd PRIVATE ${SRC_DIR})
    target_link_libraries(test_mamba_fd PRIVATE RL_CORE)
    target_compile_options(test_mamba_fd PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(test_mamba_fd PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(test_mamba_fd)
    add_test(NAME test_mamba_fd COMMAND test_mamba_fd)
    set_tests_properties(test_mamba_fd PROPERTIES TIMEOUT 300)

    # ------------------------------------------- OpenCL GPU 张量后端 (可选)
    # 只在 CHESS_ENABLE_OPENCL=ON 时构建。没有 GPU 型 OpenCL 设备的机器上测试
    # 自动跳过 (exit 0)；CPU 路径不受影响。等价性容差与 CPU/GPU 速率对比见
    # test/test_gpu_main.cpp 的头注释与 chinesechess/docs/gpu_acceleration_recommendations_2026_11.md。
    if(CHESS_ENABLE_OPENCL)
        add_executable(test_gpu
            ${CMAKE_CURRENT_SOURCE_DIR}/test/test_gpu_main.cpp)
        target_include_directories(test_gpu PRIVATE ${SRC_DIR})
        target_link_libraries(test_gpu PRIVATE RL_CORE ${CMAKE_DL_LIBS})
        target_compile_options(test_gpu PRIVATE
            $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
        set_target_properties(test_gpu PROPERTIES
            AUTOMOC OFF
            AUTOUIC OFF
            AUTORCC OFF)
        chess_add_header_deps(test_gpu)
        add_test(NAME test_gpu COMMAND test_gpu)
        set_tests_properties(test_gpu PROPERTIES TIMEOUT 300)
    endif()

    # ------------------------------------------- 权重文件格式
    # 权重文件是训练成果的唯一载体: 老格式是十进制文本 (有损! 存一次读回来权重就
    # 漂移 ~1e-6)、没有校验、写一半崩掉就毁文件。这里逐条验证新格式: 逐比特无损、
    # 结构指纹 + 每张量 CRC32、原子写入、以及**老文件仍然能读**。
    add_executable(test_weights
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_weights_main.cpp)
    target_include_directories(test_weights PRIVATE ${SRC_DIR})
    target_link_libraries(test_weights PRIVATE RL_CORE)
    target_compile_options(test_weights PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(test_weights PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(test_weights)
    add_test(NAME test_weights COMMAND test_weights)
    set_tests_properties(test_weights PROPERTIES TIMEOUT 300)

    # ------------------------------------------- 设备探测契约 (2026-11 Q6)
    # 钉 API 契约 (available ⇔ summary 前缀 / 非空 / 重复调用不变), **不**断言
    # "这台机器有没有 GPU" —— 后者会在 CI 机与开发机之间产生环境噪声。
    # 只需要头文件 (rl/gpudevice.hpp 是 header-only), 但链 RL_CORE 以拿到
    # 与生产一致的 CHESS_ENABLE_OPENCL 编译定义。
    add_executable(test_gpudevice
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_gpudevice_main.cpp)
    target_include_directories(test_gpudevice PRIVATE ${SRC_DIR})
    target_link_libraries(test_gpudevice PRIVATE RL_CORE)
    target_compile_options(test_gpudevice PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(test_gpudevice PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(test_gpudevice)
    add_test(NAME test_gpudevice COMMAND test_gpudevice)
    set_tests_properties(test_gpudevice PROPERTIES TIMEOUT 120)

    # ------------------------------------------- 决策样本通道 (2026-11 Q2)
    # 钉"人机对弈的输赢能不能进学习回路"这条唯一通道:
    #   selectMove --recordDecisionSamples--> 池里 isDecision 样本 --notifyGameResult--> 挂上终局
    # 三段: 记录开/学关 ⇒ 入池 1 条且能挂; 全关 ⇒ 不入池且挂不上(改动前对照臂);
    #       记录开/学开 ⇒ 真发生优化器更新 (learn 标志没有把学习一起关掉)。
    add_executable(test_decision_channel
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_decision_channel_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/ppomcts_agent.cpp
        ${SRC_DIR}/abagent.cpp)
    target_include_directories(test_decision_channel PRIVATE ${SRC_DIR})
    target_link_libraries(test_decision_channel PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(test_decision_channel PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(test_decision_channel PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(test_decision_channel)
    add_test(NAME test_decision_channel COMMAND test_decision_channel)
    set_tests_properties(test_decision_channel PROPERTIES TIMEOUT 300)

    # ------------------------------------------- 跨进程可复现性 (2026-11 R1)
    # 同一条命令跑两次(两个进程), MCTS 走法必须逐字节相同。
    # 为什么必须跨进程: 事故形态就是 `std::srand(std::time(nullptr))` —— 同进程内
    # 看着"可复现", 两个进程之间必然不同 (mcts_sims_scaling §4: 0/12 相同;
    # dev_sacmoetb_strength §5.0: 造出过一条不存在的单调趋势)。
    # 程序自己当子进程跑两遍并比较 (子进程 CHESS_SEED 由父进程设, 见源文件说明)。
    add_executable(test_seed_determinism
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_seed_determinism_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/mcts.cpp
        ${SRC_DIR}/ppomcts_agent.cpp
        ${SRC_DIR}/abagent.cpp)
    target_include_directories(test_seed_determinism PRIVATE ${SRC_DIR})
    target_link_libraries(test_seed_determinism PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(test_seed_determinism PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(test_seed_determinism PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(test_seed_determinism)
    add_test(NAME test_seed_determinism COMMAND test_seed_determinism)
    set_tests_properties(test_seed_determinism PROPERTIES TIMEOUT 300)

    # ------------------------------------------- 稀疏路由 MoE    # 上游 moe.hpp 是稠密的 (全算 E 个专家), 在 d_model=1260 上不可用;
    # sparse_moe.hpp 只算门控选中的 top-k 个。这个测试盯四件事:
    #   * 前向真的跳过了未选中的专家 (改它们的权重输出要逐位不变)
    #   * TopK==E 时与上游 MOE 的前向/反向完全一致 (证明门控约定没变)
    #   * 反向的解析梯度 vs 有限差分 (含"未选中专家的梯度必须恰好为 0")
    #   * 负载均衡辅助损失的梯度 vs 有限差分, 以及它确实把坍缩的路由拉回来
    add_executable(test_sparse_moe
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_sparse_moe_main.cpp)
    target_include_directories(test_sparse_moe PRIVATE ${SRC_DIR})
    target_link_libraries(test_sparse_moe PRIVATE RL_CORE)
    target_compile_options(test_sparse_moe PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(test_sparse_moe PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(test_sparse_moe)
    add_test(NAME test_sparse_moe COMMAND test_sparse_moe)
    set_tests_properties(test_sparse_moe PROPERTIES TIMEOUT 600)

    # ------------------------------------------- ScaledConcat (结构不变量)
    # 这个层在这之前**一个测试都没有** (它只活在 dqn.cpp 的一棵 #elif 0 里)。
    # 2026-09 重写之后, 三类东西必须钉住:
    #   * 旧实现的结构性缺陷真的修掉了 —— 旧门控 softmax(sigmoid(·)) 的
    #     gate_max/gate_min 被 e^1 卡死 (实测有效路数 58.6~61.3/64), 新门控无界;
    #   * 门控与特征真的解耦 —— 改专家权重门控必须逐位不变, 反之亦然;
    #   * 反向 vs 中心差分, 含**输入梯度的三条累加通路** (W2ᵀdz / Wgᵀdlogit / 专家)
    #     以及专家模板参数 (MlpExpert / TransformerBlock / Layer<Fn>)。
    add_executable(test_scaledconcat
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_scaledconcat_main.cpp)
    target_include_directories(test_scaledconcat PRIVATE ${SRC_DIR})
    target_link_libraries(test_scaledconcat PRIVATE RL_CORE)
    target_compile_options(test_scaledconcat PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(test_scaledconcat PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(test_scaledconcat)
    add_test(NAME test_scaledconcat COMMAND test_scaledconcat)
    set_tests_properties(test_scaledconcat PROPERTIES TIMEOUT 600)

    # ------------------------------------------- RL::SAC (库里的离散 SAC)
    # 这个类在这之前**没有任何调用方**, 也从没被跑过。2026-09 把 PPO 的训练侧优化
    # 方法 (P3 梯度累积 / P4 回放池多 epoch / MoE 批统计与负载均衡辅助损失 /
    # 批平均损失 / R2 只算合法列) 搬过来时顺手撞出两处静默缺陷 (critic 的
    # [state;π] 拼接被 MM 的形状契约静默截断; learn() 的 learningRate 参数没接线),
    # 所以必须有测试盯着。它只依赖 RL_CORE (不碰棋盘/Qt), 因此也进 ctest。
    # 盯三件事:
    #   * R2 的口径: 合法集 Σπ ≡ 1、非法列 π 恰好为 0、非法列的**头权重梯度恰好为 0**
    #   * critic 真的在学 (固定经验, TD 目标恰好 0.5, 断言 Q 朝它走)
    #   * P3/P4 的机制: 多 epoch 的梯度成比例、优化器只调一次、
    #     resetMoeBatchStats 真的划出了批边界 (带正对照)
    add_executable(test_sac
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_sac_main.cpp)
    target_include_directories(test_sac PRIVATE ${SRC_DIR})
    target_link_libraries(test_sac PRIVATE RL_CORE)
    target_compile_options(test_sac PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(test_sac PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(test_sac)
    add_test(NAME test_sac COMMAND test_sac)
    set_tests_properties(test_sac PROPERTIES TIMEOUT 600)

    # ------------------------------------------- DQN+AB (AB 当 DQN 的 planning head)
    # 新 agent: 稀疏 MoE + TransformerBlock 专家骨干 + Dueling 双头 (V/A), AB 用 Q 排序、
    # 用 V 当叶子, 并把"展开若干层后的值"当 TD 目标 (planning head)。
    # 测试盯 [3] Dueling 双头的解析梯度 vs 有限差分、[4] 一步杀命中率 (AB vs 纯 Q-argmax)、
    # [1][2] 规范视角的镜像对称与动作双射、[5] 固定目标收敛、[6][7] 自对弈/路由/代价/棋盘复原。
    # 只依赖 RL_CORE + 棋盘 (不碰 Qt)。
    add_executable(test_dqnab
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_dqnab_main.cpp
        ${SRC_DIR}/dqnabagent.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp)
    target_include_directories(test_dqnab PRIVATE ${SRC_DIR})
    target_link_libraries(test_dqnab PRIVATE RL_CORE)
    target_compile_options(test_dqnab PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(test_dqnab PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(test_dqnab)
    add_test(NAME test_dqnab COMMAND test_dqnab)
    set_tests_properties(test_dqnab PROPERTIES TIMEOUT 900)

    # ------------------------------------------- 【2026-10-15】(用户口径) 序列专家变体
    # 同一份源码 + `DQNAB_MOE_EXPERT_SEQ=1`: `SparseMoeTb` 那一支的专家换成序列
    # Transformer (表示本来就是 19×90 = 1710, 所以这一次只换专家, 不动编码/动作空间)。
    # 界面 `chess` 目标用的就是这一套; 默认构建 (test_dqnab) 一位不动, 于是可对照。
    add_executable(test_dqnab_seq
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_dqnab_main.cpp
        ${SRC_DIR}/dqnabagent.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp)
    target_compile_definitions(test_dqnab_seq PRIVATE DQNAB_MOE_EXPERT_SEQ=1)
    target_include_directories(test_dqnab_seq PRIVATE ${SRC_DIR})
    target_link_libraries(test_dqnab_seq PRIVATE RL_CORE)
    target_compile_options(test_dqnab_seq PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(test_dqnab_seq PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(test_dqnab_seq)
    add_test(NAME test_dqnab_seq COMMAND test_dqnab_seq)
    set_tests_properties(test_dqnab_seq PROPERTIES TIMEOUT 900)

    # ------------------------------------------- DQN+MCTS (稀疏MoE+TB专家)
    # [2026-09 dev-dqnmcts-moetb] 新 agent: 独立类 DQNMCTSMOETbAgent —— 稀疏 MoE
    # (E=4 top-1) + TransformerBlock 专家骨干, 规范视角 1263 维表示, PUCT(negamax 符号),
    # Double DQN + clampTarget/Huber + 多 epoch 回放, 外部终局通道。
    # 测试盯: 表示/动作编码与旧类那两处**具体**差别 (走子方通道、规范平面)、稀疏叶子估值
    # 与全量口径逐元素等价、PUCT 的负号、终局口径统一 (getResult 而不是 isGameOver)、
    # 权重往返 (_trunk + _q 两个文件)、自检面板的骨干指纹 (专家数/实际注意力头数)。
    #
    # 依赖与 test_dqnab **同一份**: 显式列出它需要的三个源文件 + agent 自己, 只链 RL_CORE
    # (不碰 Qt, 也不链 CHESS_CORE —— 那是给要 QWidget/chessboard.cpp 的测试用的, 见 test_match)。
    # 若这个 agent 以后用上 gamedb/Qt, 就照 test_sacaz 那一块补 gamedb.cpp + Qt Core/Sql。
    # ctest: 与 test_dqnab 同一档 (它跑真实自对弈, 分钟级) —— TIMEOUT 900。
    add_executable(test_dqnmcts_moe
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_dqnmcts_moe_main.cpp
        ${SRC_DIR}/dqnmctsmoetbagent.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp)
    target_include_directories(test_dqnmcts_moe PRIVATE ${SRC_DIR})
    target_link_libraries(test_dqnmcts_moe PRIVATE RL_CORE)
    target_compile_options(test_dqnmcts_moe PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(test_dqnmcts_moe PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(test_dqnmcts_moe)
    add_test(NAME test_dqnmcts_moe COMMAND test_dqnmcts_moe)
    set_tests_properties(test_dqnmcts_moe PROPERTIES TIMEOUT 900)

    # ------------------------------------------- 【2026-10-15】(用户口径) 序列专家变体
    # "把所有 agent 里的 TB 专家换成 seq transformer, 输入都使用 19x90 特征, 与 ppo agent
    #  对齐" —— 界面 (`chess` 目标) 用的就是这一套, 这里给它一份**断言级**的对照二进制:
    # **同一份源码** + `DQNMCTS_MOE_EXPERT_SEQ=1` (它隐含该 agent 的 19×90 表示:
    # 1263 = 17×90+3 -> 1710 = 19×90, 见 src/dqnmctsmoetbagent.h 顶部)。
    #
    # 专家类型与 STATE_DIM 都是编译期常量 (SparseMoE 的模板参数), 所以"改前 (TB/1263)"与
    # "改后 (seq/1710)"**只能各是一个可执行文件** —— 默认构建 (test_dqnmcts_moe) 一位不动,
    # 于是"改前"始终可以对照 (与 test_sacaz_aligned_seq 同一套做法)。
    add_executable(test_dqnmcts_moe_seq
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_dqnmcts_moe_main.cpp
        ${SRC_DIR}/dqnmctsmoetbagent.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp)
    target_compile_definitions(test_dqnmcts_moe_seq PRIVATE DQNMCTS_MOE_EXPERT_SEQ=1)
    target_include_directories(test_dqnmcts_moe_seq PRIVATE ${SRC_DIR})
    target_link_libraries(test_dqnmcts_moe_seq PRIVATE RL_CORE)
    target_compile_options(test_dqnmcts_moe_seq PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(test_dqnmcts_moe_seq PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(test_dqnmcts_moe_seq)
    add_test(NAME test_dqnmcts_moe_seq COMMAND test_dqnmcts_moe_seq)
    set_tests_properties(test_dqnmcts_moe_seq PROPERTIES TIMEOUT 900)

    # ------------------------------------------- DQN+MCTS (MoE+TB 专家) 实测工具
    # **不进 ctest** (与 bench_dqnab_vs_ab / bench_sacaz_vs_ab 同一理由): 它跑真实对局
    # 与固定局面上的 A/B, 依赖随机开局, 一个 TB 骨干建网 ~0.8 s、一次决策 40 模拟
    # ~135 ms。手动跑:
    #   cmake --build <build> --target bench_dqnmcts_moe
    #   <build>/bench_dqnmcts_moe --mode=agree --positions=32 --sims=40
    #   <build>/bench_dqnmcts_moe --mode=arena --games=12 --opp=mcts --quiet
    add_executable(bench_dqnmcts_moe
        ${CMAKE_CURRENT_SOURCE_DIR}/test/bench_dqnmcts_moe_main.cpp
        ${SRC_DIR}/dqnmctsmoetbagent.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/mcts.cpp
        ${SRC_DIR}/abagent.cpp)
    target_include_directories(bench_dqnmcts_moe PRIVATE ${SRC_DIR})
    target_link_libraries(bench_dqnmcts_moe PRIVATE RL_CORE)
    target_compile_options(bench_dqnmcts_moe PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(bench_dqnmcts_moe PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(bench_dqnmcts_moe)

    # ------------------------------------------- DQN+AB vs AB 静默对弈验证
    # **不进 ctest** (与 bench_sacaz_vs_ab / bench_ppo_vs_ab 同一理由): 跑真实对局,
    # 依赖随机开局, TB 骨干建网要 ~1 s、每步要 1~2 s。
    # 手动跑:
    #   cmake --build <build> --target bench_dqnab_vs_ab
    #   <build>/bench_dqnab_vs_ab --games=4 --budget=512 --quiet
    #   对照(关掉搜索, 只按 Q 取最大): <build>/bench_dqnab_vs_ab --pure-q
    add_executable(bench_dqnab_vs_ab
        ${CMAKE_CURRENT_SOURCE_DIR}/test/bench_dqnab_vs_ab_main.cpp
        ${SRC_DIR}/dqnabagent.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/abagent.cpp)
    target_include_directories(bench_dqnab_vs_ab PRIVATE ${SRC_DIR})
    target_link_libraries(bench_dqnab_vs_ab PRIVATE RL_CORE)
    target_compile_options(bench_dqnab_vs_ab PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(bench_dqnab_vs_ab PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(bench_dqnab_vs_ab)

    # ------------------------------------------- 骨干 A/B/C/D 等时对弈基准
    # **不进 ctest**: 它跑真实对局, 依赖随机开局, 而且 TB 专家骨干一步几十毫秒,
    # 放进 ctest 既慢又会偶发失败。手动跑:
    #   cmake --build <build> --target bench_moe && <build>/bench_moe --games=4
    add_executable(bench_moe
        ${CMAKE_CURRENT_SOURCE_DIR}/test/bench_moe_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/sacazagent.cpp
    ${SRC_DIR}/sacazmoetbagent.cpp
    ${SRC_DIR}/sacazmoemlpagent.cpp
        ${SRC_DIR}/sacazlegacyagent.cpp)
    target_include_directories(bench_moe PRIVATE ${SRC_DIR})
    target_link_libraries(bench_moe PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(bench_moe PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(bench_moe PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(bench_moe)

    # ------------------------------------------- MoE 门控变体的受控实验 (2026-09)
    # **不进 ctest**: 打印的是读数与判定, 不是通过/失败; [2][3] 带多个随机种子, 分钟级。
    # 它回答三件事:
    #   [1] MLP/logistic/偏置均衡三条新门控路径的解析梯度 (有限差分)
    #   [2] 两个可证伪的合成任务: 线性可分区域 vs XOR 型区域, 看 MLP 门控到底买到什么
    #   [3] 真实棋局状态 (1710 维真实编码) 上的路由偏斜与"均衡可达性"
    # 手动跑:
    #   cmake --build <build> --target bench_gate_moe
    #   <build>/bench_gate_moe --quick                  # 冒烟 (~1 分钟)
    #   <build>/bench_gate_moe --seeds=8 --steps=600    # 正式读数
    add_executable(bench_gate_moe
        ${CMAKE_CURRENT_SOURCE_DIR}/test/bench_gate_moe_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp)
    target_include_directories(bench_gate_moe PRIVATE ${SRC_DIR})
    target_link_libraries(bench_gate_moe PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(bench_gate_moe PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(bench_gate_moe PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(bench_gate_moe)

    # ------------------------------------------- PPO 骨干的 MoE 负载均衡 A/B (2026-10)
    # **不进 ctest**: 跑真实自对弈 + 真实训练, 分钟级, 而且它打印的是读数与判定而不是
    # 通过/失败。与 bench_gate_moe 的分工: 那一份量"路由机制"(固定状态/合成任务, 便宜),
    # 这一份量"生产训练链路上的均衡"(真 MCTS/真梯度/真优化器)。回答两件事:
    #   Q1 只靠辅助损失 moeAuxCoef (哪怕开到 10) 能不能把专家负载拉平? -> 预期不能
    #   Q2 换成"无辅助损失偏置均衡"(arXiv:2408.15664) 之后能不能? -> 预期能
    # 手动跑:
    #   cmake --build <build> --target bench_ppo_moe_balance
    #   <build>/bench_ppo_moe_balance --quick                 # 冒烟 (~1 分钟)
    #   <build>/bench_ppo_moe_balance --games=4 --batches=8    # 正式读数
    add_executable(bench_ppo_moe_balance
        ${CMAKE_CURRENT_SOURCE_DIR}/test/bench_ppo_moe_balance_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/ppomcts_agent.cpp
        ${SRC_DIR}/abagent.cpp)
    target_include_directories(bench_ppo_moe_balance PRIVATE ${SRC_DIR})
    target_link_libraries(bench_ppo_moe_balance PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(bench_ppo_moe_balance PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(bench_ppo_moe_balance PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(bench_ppo_moe_balance)

    # ------------------------------------------- PPO 骨干 E/top-k 的代价实测 (2026-10)
    # **不进 ctest**: 跑真实自对弈与批学习, 分钟级, 且它打印读数与判定而不是通过/失败。
    # 存在的理由: `src/rl/ppo.h` 的 PPO_MOE_EXPERTS / PPO_MOE_TOPK 是**编译期常量**, 改它们
    # 的代价只能靠实测 —— 而两种骨干在同一个二进制里都能建 (RL::PPO::Backbone 是运行时
    # 参数), 所以"4/1 vs 8/2 贵多少"一次跑完。量四件事: 参数量 / ms/模拟 / 峰值工作集 /
    # 训练侧负载 MaxVio。手动跑:
    #   cmake --build <build> --target bench_ppo_backbone_tb
    #   <build>/bench_ppo_backbone_tb --quick
    add_executable(bench_ppo_backbone_tb
        ${CMAKE_CURRENT_SOURCE_DIR}/test/bench_ppo_backbone_tb_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/ppomcts_agent.cpp
        ${SRC_DIR}/abagent.cpp)
    target_include_directories(bench_ppo_backbone_tb PRIVATE ${SRC_DIR})
    target_link_libraries(bench_ppo_backbone_tb PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(bench_ppo_backbone_tb PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(bench_ppo_backbone_tb PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(bench_ppo_backbone_tb)

    # ------------------------------------------- PPO+MCTS vs Alpha-Beta 静默对弈
    # **不进 ctest**: 同 bench_moe —— 跑真实对局、依赖随机开局, 而且默认双方用的是
    # 随机初始权重, 几局之内翻转结论是常事。手动跑:
    #   cmake --build <build> --target bench_ppo_vs_ab
    #   <build>/bench_ppo_vs_ab --games=6 --budget=90      # 等时间
    #   <build>/bench_ppo_vs_ab --load=weights/ppomcts_agent.dat   # 用 GUI 存下的权重
    add_executable(bench_ppo_vs_ab
        ${CMAKE_CURRENT_SOURCE_DIR}/test/bench_ppo_vs_ab_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/ppomcts_agent.cpp
        ${SRC_DIR}/abagent.cpp)
    target_include_directories(bench_ppo_vs_ab PRIVATE ${SRC_DIR})
    target_link_libraries(bench_ppo_vs_ab PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(bench_ppo_vs_ab PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(bench_ppo_vs_ab PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(bench_ppo_vs_ab)

    # ------------------------------------------- PPO+MCTS 同权重、只改模拟次数的头对头
    # **不进 ctest**: 同 bench_ppo_vs_ab —— 跑真实对局、依赖随机开局。
    # 它回答的是 "把模拟次数从 80 提到 800, 同一个策略会不会下得更好": 两方权重逐位
    # 相同、温度 0、开局由局号决定, 唯一差别是 --sims-a / --sims-b。手动跑:
    #   cmake --build <build> --target bench_ppo_sims
    #   <build>/bench_ppo_sims --games=20 --load=weights/<prefix> --sims-a=80 --sims-b=800
    add_executable(bench_ppo_sims
        ${CMAKE_CURRENT_SOURCE_DIR}/test/bench_ppo_sims_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/ppomcts_agent.cpp
        ${SRC_DIR}/abagent.cpp)
    target_include_directories(bench_ppo_sims PRIVATE ${SRC_DIR})
    target_link_libraries(bench_ppo_sims PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(bench_ppo_sims PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(bench_ppo_sims PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(bench_ppo_sims)

    # ------------------------------------------- 纯 MCTS (随机回放) 的模拟次数标度探针
    # **不进 ctest**: 同 bench_ppo_sims —— 依赖随机回放与随机开局。
    #   cmake --build <build> --target bench_mcts_sims
    #   <build>/bench_mcts_sims --positions=20 --sims-a=800 --sims-b=1600
    add_executable(bench_mcts_sims
        ${CMAKE_CURRENT_SOURCE_DIR}/test/bench_mcts_sims_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/mcts.cpp)
    target_include_directories(bench_mcts_sims PRIVATE ${SRC_DIR})
    target_link_libraries(bench_mcts_sims PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(bench_mcts_sims PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(bench_mcts_sims PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(bench_mcts_sims)

    # ------------------------------------------- SAC+AZ(TB 专家) vs AB 静默对弈验证
    # GUI 里的 "SAC+AZ-MoE" 那一档 (`AGENT_SACAZ_MOE`) 的无界面对应物: 骨干 =
    # SparseMoeTb, 16 次模拟/步, AB 深度 4 —— 与本文件里 SACAZ_MOE_* 常量一致。
    #
    # 它验的是**机制**并把结果放进退出码: 逐手校验走法合法性、不许有无效走法、
    # 每局必须在手数上限内结束、对局后策略与 Q 必须全有限。比分**不影响退出码**
    # (默认是随机初始化权重, 输给固定深度的 alpha-beta 是预期内的, 不是缺陷)。
    # --quiet 只打一行结论 (静默验证)。
    #
    # **不进 ctest**: 与 bench_ppo_vs_ab / bench_moe 同一理由 —— 它跑真实对局,
    # 依赖随机开局, 一个 TB 专家 agent 还要 ~1.6 GB 内存与秒级的建网时间。
    # 手动跑:
    #   cmake --build <build> --target bench_sacaz_vs_ab
    #   <build>/bench_sacaz_vs_ab --games=4 --sims=16 --quiet
    add_executable(bench_sacaz_vs_ab
        ${CMAKE_CURRENT_SOURCE_DIR}/test/bench_sacaz_vs_ab_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/sacazagent.cpp
    ${SRC_DIR}/sacazmoetbagent.cpp
    ${SRC_DIR}/sacazmoemlpagent.cpp
        ${SRC_DIR}/sacazlegacyagent.cpp
        ${SRC_DIR}/abagent.cpp)
    target_include_directories(bench_sacaz_vs_ab PRIVATE ${SRC_DIR})
    target_link_libraries(bench_sacaz_vs_ab PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(bench_sacaz_vs_ab PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(bench_sacaz_vs_ab PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(bench_sacaz_vs_ab)

    # ------------------------------------------- PPO 稀疏输出口径的核对与代价拆解
    # 用户要求: PPO 保持 8100 双射, 但输出走"只对合法动作动态打分"的稀疏口径。
    # 这条路径 PPO 已有 (`sparsePolicyHead` -> `actionMasked` -> `forwardTrunk` +
    # `sparseLogits` + 合法集 softmax), 这个工具把它**钉住**并拆开代价:
    #   1) 稀疏 vs 全量在合法集上逐元素一致 (证明没有静默回退);
    #   2) 头权重的读取字节数 (确定性事实, 不随机器抖动);
    #   3) 骨干 / 稀疏头 / 全量头 / 值头各自的单价与在一次决策里的占比。
    add_executable(bench_ppo_sparse
        ${CMAKE_CURRENT_SOURCE_DIR}/test/bench_ppo_sparse_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/ppomcts_agent.cpp
        ${SRC_DIR}/abagent.cpp)
    target_include_directories(bench_ppo_sparse PRIVATE ${SRC_DIR})
    target_link_libraries(bench_ppo_sparse PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(bench_ppo_sparse PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(bench_ppo_sparse PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(bench_ppo_sparse)

    # ------------------------------------------- 跨版本对照的最小工具
    # 与 bench_agent_arena 的区别: 只用**两个 commit 都有**的最小接口, 于是同一份源码
    # 能编到改前那棵树 (worktree) 上, 用来回答"现在的 SAC 是不是比改前弱"。
    # 协议与 arena 一致: 交换先后手 / 同一随机开局 / 同一模拟预算 / 逐手合法性校验 /
    # 得分率 + Wilson 区间。
    add_executable(bench_sac_mcts_min
        ${CMAKE_CURRENT_SOURCE_DIR}/test/bench_sac_mcts_min_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/mcts.cpp
        ${SRC_DIR}/sacazagent.cpp
    ${SRC_DIR}/sacazmoetbagent.cpp
    ${SRC_DIR}/sacazmoemlpagent.cpp
        ${SRC_DIR}/sacazlegacyagent.cpp)
    target_include_directories(bench_sac_mcts_min PRIVATE ${SRC_DIR})
    target_link_libraries(bench_sac_mcts_min PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(bench_sac_mcts_min PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(bench_sac_mcts_min PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(bench_sac_mcts_min)

    # ---- [2026-09 dev-sacmoetb] bench_sacmoetb_train: TB 专家 SAC+AZ 的
    #      "自对弈训练 -> 对锚点(MCTS / ABAgent level=1)评测" 闭环。
    # 为什么单独一个目标 (而不是塞进 bench_sacaz_vs_ab):
    #   * 那个工具每跑一次都是**新进程、随机权重、不训练**, 只能回答"机制通不通";
    #     这个工具要回答"训练之后棋力有没有涨", 所以必须带训练阶段、固定开局集、
    #     成对换先、以及 95% 区间 (与 bench_anchor 同一套方法学)。
    #   * 它的全部旋钮都写在**这一个实例**上 (Backbone 固定 SparseMoeTb), 一行都不改
    #     SACAZAgent 的默认值 —— 这是"不许污染 MLP 专家代码逻辑"那条约束的落地方式。
    add_executable(bench_sacmoetb_train
        ${CMAKE_CURRENT_SOURCE_DIR}/test/bench_sacmoetb_train_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/mcts.cpp
        ${SRC_DIR}/abagent.cpp
        ${SRC_DIR}/sacazagent.cpp
    ${SRC_DIR}/sacazmoetbagent.cpp
    ${SRC_DIR}/sacazmoemlpagent.cpp)
    target_include_directories(bench_sacmoetb_train PRIVATE ${SRC_DIR})
    target_link_libraries(bench_sacmoetb_train PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(bench_sacmoetb_train PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(bench_sacmoetb_train PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(bench_sacmoetb_train)

    # ---- bench_sac_learn: "SAC 边下边学" 的受控复现 + 奖励塑形 A/B (2026-09) ----
    # 与上面那个的区别: 这个工具**每手都调 exploreAndTrain** (界面 preTrainThenDecide 的
    # 那一步) 并统计胜负和的成因/奖励累计/损失曲线/critic 尺度 —— 也就是用户报的
    # "奖励两倍但 300 手和棋" 那组现象。协议逐条对齐 ChessBoard::playMatchGame。
    add_executable(bench_sac_learn
        ${CMAKE_CURRENT_SOURCE_DIR}/test/bench_sac_learn_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/mcts.cpp
        ${SRC_DIR}/sacazagent.cpp
    ${SRC_DIR}/sacazmoetbagent.cpp
    ${SRC_DIR}/sacazmoemlpagent.cpp
        ${SRC_DIR}/sacazlegacyagent.cpp)
    target_include_directories(bench_sac_learn PRIVATE ${SRC_DIR})
    target_link_libraries(bench_sac_learn PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(bench_sac_learn PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(bench_sac_learn PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(bench_sac_learn)

    # 同一份源码 + `SACAZ_ALIGNED_REPR=1` -> 对齐表示 (19 平面 / 8100 双射) 的副本。
    # 表示是**编译期**开关 (STATE_DIM / ACTION_DIM 决定网络形状), 所以要两个二进制才
    # 能在同一次会话里对跑。默认那个是改前表示 (实测更强, 见 sacazagent.h 的说明)。
    add_executable(bench_sac_mcts_min_aligned
        ${CMAKE_CURRENT_SOURCE_DIR}/test/bench_sac_mcts_min_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/mcts.cpp
        ${SRC_DIR}/sacazagent.cpp
    ${SRC_DIR}/sacazmoetbagent.cpp
    ${SRC_DIR}/sacazmoemlpagent.cpp
        ${SRC_DIR}/sacazlegacyagent.cpp)
    target_compile_definitions(bench_sac_mcts_min_aligned PRIVATE SACAZ_ALIGNED_REPR=1)
    target_include_directories(bench_sac_mcts_min_aligned PRIVATE ${SRC_DIR})
    target_link_libraries(bench_sac_mcts_min_aligned PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(bench_sac_mcts_min_aligned PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(bench_sac_mcts_min_aligned PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(bench_sac_mcts_min_aligned)

    # 同上, 再把专家换成**序列 Transformer** (用户口径: "sac agent 的 TB 专家使用
    # seq transformer")。用途是**端到端冒烟**: 真的建网 (E=4 top-1, 每个专家 91,731
    # 参数) → 对局 → 训练 → 存权重, 一条路走通; 单元断言那一路见 test_sacaz_aligned_seq。
    add_executable(bench_sac_mcts_min_aligned_seq
        ${CMAKE_CURRENT_SOURCE_DIR}/test/bench_sac_mcts_min_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/mcts.cpp
        ${SRC_DIR}/sacazagent.cpp
    ${SRC_DIR}/sacazmoetbagent.cpp
    ${SRC_DIR}/sacazmoemlpagent.cpp
        ${SRC_DIR}/sacazlegacyagent.cpp)
    target_compile_definitions(bench_sac_mcts_min_aligned_seq PRIVATE
        SACAZ_ALIGNED_REPR=1 SACAZ_MOE_EXPERT_SEQ=1)
    target_include_directories(bench_sac_mcts_min_aligned_seq PRIVATE ${SRC_DIR})
    target_link_libraries(bench_sac_mcts_min_aligned_seq PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(bench_sac_mcts_min_aligned_seq PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(bench_sac_mcts_min_aligned_seq PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(bench_sac_mcts_min_aligned_seq)

    # ------------------------------------------- 策略头梯度不变量探针
    # 量"非法动作的头部权重是否逐位不变" —— 掩码 softmax 的契约 (dz 在非法列恒为 0)。
    # test_sacaz [11] 钉的是同一条; 这个探针用来**定位**它为什么坏 (熵项/裁剪/动作空间)。
    add_executable(probe_sac_head_grad
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_sac_head_grad_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/sacazagent.cpp
    ${SRC_DIR}/sacazmoetbagent.cpp
    ${SRC_DIR}/sacazmoemlpagent.cpp
        ${SRC_DIR}/sacazlegacyagent.cpp
        ${SRC_DIR}/ppomcts_agent.cpp
        ${SRC_DIR}/abagent.cpp)
    target_include_directories(probe_sac_head_grad PRIVATE ${SRC_DIR})
    target_link_libraries(probe_sac_head_grad PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(probe_sac_head_grad PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(probe_sac_head_grad PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(probe_sac_head_grad)

    # ------------------------------------------- 受控对局竞技场 (三方对照)
    # 为什么需要它: "哪个算法更强"是**三方**问题 (两个学习 agent 互打 + 各自对同一个
    # 无学习基线), 而 bench_sacaz_vs_ab / bench_ppo_vs_ab 各自只测"一个 agent 对 AB",
    # 两次运行之间的随机开局/种子/模拟预算无法保证一致。这里把三方装进一个二进制,
    # 共用同一套协议 (交换先后手 + 同一随机开局 + 同一模拟预算 + 逐手合法性校验),
    # 并输出得分率的 Wilson 95% 区间 —— 小样本下"5 胜 0 负"必须配区间才读得对。
    # **不进 ctest**: 跑真实对局/自对弈, 耗时以分钟计。
    #   cmake --build <build> --target bench_agent_arena
    #   <build>/bench_agent_arena --mode=train --a=sac --b=ppo --games=200 --sims=64 \
    #                             --save-prefix=weights/arena
    #   <build>/bench_agent_arena --mode=match --a=sac --b=ppo --games=60 --sims=64 \
    #                             --load-a=weights/arena_sac --load-b=weights/arena_ppo
    add_executable(bench_agent_arena
        ${CMAKE_CURRENT_SOURCE_DIR}/test/bench_agent_arena_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/mcts.cpp
        ${SRC_DIR}/sacazagent.cpp
    ${SRC_DIR}/sacazmoetbagent.cpp
    ${SRC_DIR}/sacazmoemlpagent.cpp
        ${SRC_DIR}/sacazlegacyagent.cpp
        ${SRC_DIR}/ppomcts_agent.cpp
        ${SRC_DIR}/abagent.cpp)
    target_include_directories(bench_agent_arena PRIVATE ${SRC_DIR})
    target_link_libraries(bench_agent_arena PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(bench_agent_arena PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    # PDB: 生成符号以便把崩溃地址翻译成函数名 (`cdb -c "sxe av; g; kb"`)。
    # 这个目标存在的意义就是**定位缺陷**, 没有符号时一次访问违例只能看到偏移量
    # (2026-09 实际吃过这个亏)。只影响产物大小, 不影响任何行为。
    target_link_options(bench_agent_arena PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/DEBUG:FULL>)
    set_target_properties(bench_agent_arena PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(bench_agent_arena)

    # ------------------------------------------- [2026-10-17] 对齐 + seq 专家的 arena
    # 为什么需要这个**变体目标** (而不是给上面那个加参数): 动作编码口径
    # (128 槽哈希 / 8100 双射) 只在 `SACAZ_ALIGNED_REPR=1` 的构建里有区别 ——
    # 默认构建是 128 槽表示, `legacyHashAction` 恒被 `!ALIGNED_REPR` 短路, 于是
    # "双射 vs 哈希"的棋力对局在那个二进制里**根本无法表达**。
    # 宏与 `test_sacaz_aligned_seq` (界面口径) 逐字相同, 于是这支 arena 与界面
    # 跑的是同一套结构; 专家用 seq (便宜: 465k 参数), 于是对局能在分钟级跑完。
    # 用法 (实验 c):
    #   bench_agent_arena_seq --mode=match --a=sac --b=ab --backbone-sac=tb ^
    #       --games=24 --opening=8 --paired-openings --load-a=weights/bc_sac_bij
    #   bench_agent_arena_seq ... --sac-legacy-hash --load-a=weights/bc_sac_hash
    add_executable(bench_agent_arena_seq
        ${CMAKE_CURRENT_SOURCE_DIR}/test/bench_agent_arena_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/mcts.cpp
        ${SRC_DIR}/sacazagent.cpp
        ${SRC_DIR}/sacazmoetbagent.cpp
        ${SRC_DIR}/sacazmoemlpagent.cpp
        ${SRC_DIR}/sacazlegacyagent.cpp
        ${SRC_DIR}/ppomcts_agent.cpp
        ${SRC_DIR}/abagent.cpp)
    target_compile_definitions(bench_agent_arena_seq PRIVATE
        SACAZ_ALIGNED_REPR=1 SACAZ_MOE_EXPERT_SEQ=1)
    target_include_directories(bench_agent_arena_seq PRIVATE ${SRC_DIR})
    target_link_libraries(bench_agent_arena_seq PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(bench_agent_arena_seq PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(bench_agent_arena_seq PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    # [2026-12] 缺这一行 ninja 不跟踪头文件 ⇒ 改了 rl/*.hpp 也不重编（台账 G18）
    chess_add_header_deps(bench_agent_arena_seq)

    # ------------------------------------------- 同源副本 (数值对照用)
    # 与 bench_agent_arena 是**同一份源码**, 只换产物名。
    # 为什么需要它: 长时训练/对局进程会一直占住 bench_agent_arena.exe (Windows 不允许
    # 覆盖正在运行的可执行文件), 于是"想改一个旋钮再跑一轮对照"会被链接失败挡住。
    # 有了这个副本名, 迭代时链接 `bench_agent_arena_ab`, 正在进行的长跑不受影响。
    # **临时目标**: 只服务于 2026-09 的 SAC/PPO 对照实验, 实验归档后可删。
    add_executable(bench_agent_arena_ab
        ${CMAKE_CURRENT_SOURCE_DIR}/test/bench_agent_arena_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/mcts.cpp
        ${SRC_DIR}/sacazagent.cpp
    ${SRC_DIR}/sacazmoetbagent.cpp
    ${SRC_DIR}/sacazmoemlpagent.cpp
        ${SRC_DIR}/sacazlegacyagent.cpp
        ${SRC_DIR}/ppomcts_agent.cpp
        ${SRC_DIR}/abagent.cpp)
    target_include_directories(bench_agent_arena_ab PRIVATE ${SRC_DIR})
    target_link_libraries(bench_agent_arena_ab PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(bench_agent_arena_ab PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(bench_agent_arena_ab PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(bench_agent_arena_ab)

    # ------------------------------------------- PPO+MCTS 多线程分身训练吞吐
    # **不进 ctest**: 同 bench_ppo_vs_ab —— 跑真实自对弈、依赖线程调度与随机开局,
    # 耗时以分钟计。手动跑:
    #   cmake --build <build> --target bench_ppo_mt
    #   <build>/bench_ppo_mt --games=8 --sweep=1,2,4,6,8 --sims=80
    # 它量的不是棋力, 而是"单位时间产出/消化多少样本", 以及 worker 数与加速比、
    # 并行效率的关系 (串行基线用同样的学习配置, 见 test/bench_ppo_mt_main.cpp)。
    add_executable(bench_ppo_mt
        ${CMAKE_CURRENT_SOURCE_DIR}/test/bench_ppo_mt_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/ppomcts_agent.cpp
        ${SRC_DIR}/abagent.cpp)
    target_include_directories(bench_ppo_mt PRIVATE ${SRC_DIR})
    target_link_libraries(bench_ppo_mt PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(bench_ppo_mt PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(bench_ppo_mt PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(bench_ppo_mt)

    # ------------------------------------------- 单样本成本 (2026-11 D0.2)
    # **不进 ctest**: 跑真实自对弈, 耗时以分钟计; 输出是"尺子"不是断言。
    # 手动跑:
    #   cmake --build <build> --target bench_ppo_replay
    #   <build>/bench_ppo_replay --games=2 --sims=8 --batch=32 --epochs=2 --reps=4
    # 它量: A 段(自对弈只入池) ms/条样本, B 段(learnFromReplay) ms/draw, 以及二者之比
    # —— "复用一次便宜几倍"的唯一依据, 也是 reuseTarget(D2) 该设多少的上界。
    add_executable(bench_ppo_replay
        ${CMAKE_CURRENT_SOURCE_DIR}/test/bench_ppo_replay_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/ppomcts_agent.cpp
        ${SRC_DIR}/abagent.cpp)
    target_include_directories(bench_ppo_replay PRIVATE ${SRC_DIR})
    target_link_libraries(bench_ppo_replay PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(bench_ppo_replay PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(bench_ppo_replay PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(bench_ppo_replay)

    # ------------------------------------------- 奖励/学习目标 诊断 (Phase 0)
    # **不进 ctest**: 它跑真实自对弈并打印统计量, 数字本身会随奖励公式一起变,
    # 是"改动前后对比"的尺子, 不是"通过/失败"的断言。手动跑:
    #   cmake --build <build> --target test_reward_diag
    #   <build>/test_reward_diag --games=1 --sims=8 --moves=20
    # 它量五件事: ①跨 agent 的 computeReward 一致性 ②奖励尺度表与"终局是否压倒材质"
    # 这条不变量 ③一局随机棋的材质/终局奖励比 ④PPO 的价值目标分布 (有多少样本真的有
    # 信号) ⑤"最后一条样本"与"整条轨迹批平均"两种损失口径的差。
    add_executable(test_reward_diag
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_reward_diag_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/ppomcts_agent.cpp
        ${SRC_DIR}/abagent.cpp
        ${SRC_DIR}/pgagent.cpp
        ${SRC_DIR}/dqnagent.cpp
        ${SRC_DIR}/dqnmcts_agent.cpp
        ${SRC_DIR}/sacazagent.cpp
    ${SRC_DIR}/sacazmoetbagent.cpp
    ${SRC_DIR}/sacazmoemlpagent.cpp
        ${SRC_DIR}/sacazlegacyagent.cpp
        ${SRC_DIR}/evagent.cpp)
    target_include_directories(test_reward_diag PRIVATE ${SRC_DIR})
    target_link_libraries(test_reward_diag PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(test_reward_diag PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(test_reward_diag PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(test_reward_diag)

    # ------------------------------------------- 选点一致率探针 (灵敏的代理指标)
    # **不进 ctest**: 它跑 200 个局面的双方决策, 数字随权重变化 —— 是"改动前后对比"的
    # 尺子, 不是通过/失败断言。手动跑:
    #   cmake --build <build> --target bench_policy_agreement
    #   <build>/bench_policy_agreement --positions=200 --sims=80 --depth=4
    #   <build>/bench_policy_agreement --positions=200 --load=weights/verify_on
    # 为什么需要它: 20 局等时间对局的噪声带实测是 ±5%, 测不出小改动; 而 200 个局面的
    # 选点一致率每个局面一个二值样本, 标准误约 3.5%, 且局面集由种子固定、两个权重文件
    # 跑的是同一批局面 (配对比较)。
    add_executable(bench_policy_agreement
        ${CMAKE_CURRENT_SOURCE_DIR}/test/bench_policy_agreement_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/ppomcts_agent.cpp
        ${SRC_DIR}/abagent.cpp)
    target_include_directories(bench_policy_agreement PRIVATE ${SRC_DIR})
    target_link_libraries(bench_policy_agreement PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(bench_policy_agreement PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(bench_policy_agreement PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(bench_policy_agreement)

    # ------------------------------------------- 老师-学生差距探针 (失败挖掘 filter)
    # **不进 ctest**: 读数随权重变化, 是诊断尺子不是断言。手动跑:
    #   cmake --build <build> --target bench_teacher_gap
    #   <build>/bench_teacher_gap --positions=200 --sims=80 --depth=4 ^
    #       --load=weights/ppomcts_mlp_agent.dat --backbone=mlp --cpuct=0.7
    # 它补的是"老师的首选着法在**先验 top-K 之外**还是在里面被搜索推掉"这个口径 ——
    # 前者 = 知识缺口 (换更强老师打标签, 即 AlphaXiang 的 closed loop),
    # 后者 = 搜索/估值问题 (标签补不了)。见
    # chinesechess/docs/selfplay_stall_2026_12.md。
    add_executable(bench_teacher_gap
        ${CMAKE_CURRENT_SOURCE_DIR}/test/bench_teacher_gap_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/ppomcts_agent.cpp
        ${SRC_DIR}/abagent.cpp)
    target_include_directories(bench_teacher_gap PRIVATE ${SRC_DIR})
    target_link_libraries(bench_teacher_gap PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(bench_teacher_gap PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(bench_teacher_gap PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(bench_teacher_gap)

    # ------------------------------------------- 价值头蒸馏 (Step 2)
    # **不进 ctest**: 它跑 AB 搜索打分 + 训练 critic, 分钟级。手动跑:
    #   cmake --build <build> --target bench_ppo_distill
    #   <build>/bench_ppo_distill --positions=1500 --depth=3 --save=weights/distill
    # 用 ABAgent 的**根搜索分**(含三四层战术) 当监督目标, 单独预训练 critic ——
    # 不碰奖励、不依赖外部引擎 (全仓无 FEN 接口, 接 Pikafish 还得先写局面交换桥)。
    add_executable(bench_ppo_distill
        ${CMAKE_CURRENT_SOURCE_DIR}/test/bench_ppo_distill_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/ppomcts_agent.cpp
        ${SRC_DIR}/abagent.cpp)
    target_include_directories(bench_ppo_distill PRIVATE ${SRC_DIR})
    target_link_libraries(bench_ppo_distill PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(bench_ppo_distill PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(bench_ppo_distill PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(bench_ppo_distill)

    # ------------------------------------------- P0.1: 无界面常驻训练器
    # **不进 ctest**: 跑真实自对弈训练, 分钟级, 且打印的是"生态读数"而不是通过/失败。
    #
    # 为什么需要它: GUI 的训练线程是**每局** 3 趟整模型磁盘往返 (seed 写盘 -> clone
    # 读入 -> clone 写回 -> 主 agent 读入; actor+critic 一对约 555 MB), 换 3.2 分钟
    # 的自对弈。那个架构是为"界面上看得见进度"服务的, 不是吞吐基线。本程序对一个
    # 常驻 agent 反复调 trainSelfPlay, 每局零磁盘 I/O。
    # 同时是 P0.2 (和棋原因分桶) / P0.4 (一次性 CSV 报告) / P1.1 (PBRS A/B) 的落点。
    #   cmake --build <build> --target train_ppo
    #   <build>/train_ppo --games=20 --sims=400 --moves=60 --opening=8 --csv=run1
    #   <build>/train_ppo --games=20 --no-shaping --csv=shaping_off   # P1.1 A/B
    add_executable(train_ppo
        ${CMAKE_CURRENT_SOURCE_DIR}/test/train_ppo_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/ppomcts_agent.cpp
        ${SRC_DIR}/abagent.cpp
        # [2026-10 第四轮] 混合对手池 (--opponents=mixed): 池子的构造在独立 TU 里,
        # 它需要 MCTS 与 ABAgent 两个类 —— 所以这三个文件只为**用到它的目标**而加。
        ${SRC_DIR}/ppo_train_opponents.cpp
        ${SRC_DIR}/mcts.cpp
        ${SRC_DIR}/abagent.cpp)
    target_include_directories(train_ppo PRIVATE ${SRC_DIR})
    target_link_libraries(train_ppo PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(train_ppo PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(train_ppo PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(train_ppo)

    # ------------------------------------------- AWR 阶段（SFT 之后、RL 之前）
    # **不进 ctest**: 跑真实采集 + 离线加权回归, 分钟级。
    #
    # 为什么要有这个独立目标 (2026-12-19 用户口径): AWR 属于 **SFT 之后的离线阶段**,
    # 与 RL 算法**并发执行**是错的 —— `learnFromReplayDispatch` 把两者放在同一个更新
    # 槽位上互斥分派, 实测在环内用 AWR 会把 SFT 先验练坏 (探针一致率 22.0% → 18.5%),
    # 而在同一协议下在线 PPO 是 **22.0% → 25.5%**。见
    # `chinesechess/docs/tjong_style_training_2026_12.md` §11.4。
    #   cmake --build <build> --target train_awr
    #   <build>/train_awr --load=weights/base --save=weights/base_awr --games=20 --updates=200
    add_executable(train_awr
        ${CMAKE_CURRENT_SOURCE_DIR}/test/train_awr_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/ppomcts_agent.cpp
        ${SRC_DIR}/ppo_train_opponents.cpp
        ${SRC_DIR}/mcts.cpp
        ${SRC_DIR}/abagent.cpp)
    target_include_directories(train_awr PRIVATE ${SRC_DIR})
    target_link_libraries(train_awr PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(train_awr PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(train_awr PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(train_awr)

    # ------------------------------------------- 手工评估权重拟合（最小二乘 -> ab-4 搜索分）
    # **不进 ctest**: 分钟级, 且它输出的是候选权重而不是通过/失败。
    #
    # 为什么需要它 (2026-12-19, docs/tjong_style_training_2026_12.md §11.8):
    #   叶子用的就是 `evaluatePositional()` (`leafHandBlend=1.0`) ⇒ 通道是通的;
    #   而 critic 那条路已被否掉 (蒸馏 R^2 0.78, 但 rho(V, Q)=0.18~0.22, 叶子用 b<1 就灾难)。
    #   手工评估是 14 个特征的线性组合, 但系数是手写的 ⇒ 用最小二乘换成拟合值。
    #   cmake --build <build> --target bench_eval_fit
    #   <build>/bench_eval_fit --positions=2000 --depth=4 --opening=8 --holdout=5
    add_executable(bench_eval_fit
        ${CMAKE_CURRENT_SOURCE_DIR}/test/bench_eval_fit_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/abagent.cpp)
    target_include_directories(bench_eval_fit PRIVATE ${SRC_DIR})
    target_link_libraries(bench_eval_fit PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(bench_eval_fit PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(bench_eval_fit PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(bench_eval_fit)

    # ------------------------------------------- P0.3: 固定锚点评测
    # **不进 ctest**: 跑真实对局, 分钟级起。它给出"棋力有没有涨"的可证伪尺子:
    # 固定开局集 (确定性生成 + FNV 指纹) + 换先手成对计分 + 得分率/Elo 的 95% 区间。
    #   cmake --build <build> --target bench_anchor
    #   <build>/bench_anchor --a=weights/run_10k --b=weights/run_5k --openings=20 --plies=8
    #   <build>/bench_anchor --a=weights/run_10k --ab-depth=4 --budget=100 --openings=20
    add_executable(bench_anchor
        ${CMAKE_CURRENT_SOURCE_DIR}/test/bench_anchor_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/ppomcts_agent.cpp
        ${SRC_DIR}/abagent.cpp)
    target_include_directories(bench_anchor PRIVATE ${SRC_DIR})
    target_link_libraries(bench_anchor PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(bench_anchor PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(bench_anchor PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(bench_anchor)

    # ------------------------------- 对弈模式 (P0-a) 的成本/语义读数 (不进 ctest)
    # "评估模式到底快多少"决定它能不能当日常工具用: 模式同时关掉两条学习路径
    # (rollout + SAC 的 learnFromSearch), 省下的时间与 agent 组合有关
    # (SAC+AZ 每手一次 learnBatch 约 2.3 s)。回归断言在 test_match [2.7d], 这里只是读数。
    #   <build>/bench_match_modes --games=2 --plies=40 --sims=32 --a=ppo --b=sac
    add_executable(bench_match_modes
        ${CMAKE_CURRENT_SOURCE_DIR}/test/bench_match_modes_main.cpp)
    target_include_directories(bench_match_modes PRIVATE ${SRC_DIR})
    target_link_libraries(bench_match_modes PRIVATE
        CHESS_CORE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Widgets
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(bench_match_modes PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(bench_match_modes PROPERTIES
        AUTOMOC ON
        AUTOUIC OFF)
    chess_add_header_deps(bench_match_modes)

    # ------------------- 行为克隆 (BC) 训练器: PPO / SAC 四支共用 (不进 ctest)
    # **不进 ctest**: 它跑 AB 搜索打标签 + 真训练, 分钟级, 且打印的是读数而不是
    # 通过/失败 (与 bench_ppo_distill / train_ppo 同一类)。
    #
    # 为什么需要它 (背景): 2026-09 的 BC 只存在于 `bench_ppo_distill --actor=1` 里,
    # 而且是**全量 8100 维 softmax** 的旧口径; SAC 三支**完全没有** BC 路径。
    # 本工具把它落成生产路径 (合法列掩码口径, 与在线训练同一个学习问题), 见
    # chinesechess/docs/behavior_cloning_2026_10.md。
    #   cmake --build <build> --target train_bc
    #   <build>/train_bc --agent=ppo-mlp --positions=4000 --depth=3 --save=weights/bc_ppo
    #   <build>/train_bc --agent=sac --positions=4000 --depth=3 --epochs=8
    add_executable(train_bc
        ${CMAKE_CURRENT_SOURCE_DIR}/test/train_bc_main.cpp)
    target_include_directories(train_bc PRIVATE ${SRC_DIR})
    target_link_libraries(train_bc PRIVATE
        CHESS_CORE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Widgets
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(train_bc PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(train_bc PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF)
    chess_add_header_deps(train_bc)

    # ------------- train_bc 的「SAC + 序列 Transformer 专家」变体 (2026-10 超参搜索)
    # 为什么**另开一个目标**而不是给 train_bc 加个开关:
    #   `SACAZ_MOE_EXPERT_SEQ` 与 `SACAZ_ALIGNED_REPR` 都是**编译期**开关 (前者是
    #   `SparseMoE<Expert,…>` 的模板参数, 后者决定 STATE_DIM / ACTION_DIM), 而
    #   `CHESS_CORE` 是在**不带宏**的口径下编出来的 ⇒ 这一支必须自己编那几个 agent
    #   源文件 (与 `bench_sac_mcts_min_aligned_seq` / `test_sacaz_aligned_seq` 同一个做法)。
    # 用途: 用**同一套 BC 口径** (AB 老师 + 留出 CE/top-1) 扫序列专家的两个宽度 ——
    #   `--expert=` = 专家的 token 宽度 tokDim (必须是 `MOE_SEQ_HEADS=4` 的倍数),
    #   `--hidden=` = 骨干之后那一层瓶颈的宽度。
    #   cmake --build <build> --target train_bc_sacaz_seq
    #   <build>/train_bc_sacaz_seq --agent=sac-moe --shared=1 --expert=64 --hidden=64 ^
    #        --positions=300 --depth=4 --soft=1 --soft-depths=4 --epochs=8 --batch=64 ^
    #        --lr=0.002 --seed=20240901 --holdout=5
    add_executable(train_bc_sacaz_seq
        ${CMAKE_CURRENT_SOURCE_DIR}/test/train_bc_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/mcts.cpp
        ${SRC_DIR}/abagent.cpp
        ${SRC_DIR}/ppomcts_agent.cpp
        ${SRC_DIR}/ppo_train_opponents.cpp
        ${SRC_DIR}/sacazagent.cpp
        ${SRC_DIR}/sacazmoetbagent.cpp
        ${SRC_DIR}/sacazmoemlpagent.cpp
        ${SRC_DIR}/sacazlegacyagent.cpp)
    target_compile_definitions(train_bc_sacaz_seq PRIVATE
        SACAZ_ALIGNED_REPR=1 SACAZ_MOE_EXPERT_SEQ=1)
    target_include_directories(train_bc_sacaz_seq PRIVATE ${SRC_DIR})
    target_link_libraries(train_bc_sacaz_seq PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(train_bc_sacaz_seq PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(train_bc_sacaz_seq PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(train_bc_sacaz_seq)

    # ------- train_bc_dqn: 两个 **Q 类 agent** (DQN+AB / DQN+MCTS) 的 BC 宽度扫描 -------
    # 背景 (为什么要有这个工具): 这两支在此之前**没有任何 BC 路径** —— 于是"专家宽度
    # (tokDim) / 骨干瓶颈宽度 (hidden) 取多少"只能靠 RL 胜率回答, 而胜率是对局级噪声。
    # 本工具给出一个廉价代理读数: 同一份数据/同一个老师/同一个 seed 下, 留出 CE / top-1
    # 对宽度的单调性 (口径与边界写在 src/bcdqnagent.hpp 的文件头 + 报告里)。
    #
    # 为什么**另开一个目标** (与 train_bc_sacaz_seq 同一条理由, 不能链 CHESS_CORE):
    #   `DQNAB_MOE_EXPERT_SEQ` / `DQNMCTS_MOE_EXPERT_SEQ` 决定**专家类型** (SparseMoE 的
    #   模板实参) 与 `STATE_DIM` (后者决定对齐表示), 都是编译期量; 而 CHESS_CORE 是在
    #   **不带宏**的口径下编出来的 ⇒ 这一支必须自己编那两个 agent 的 .cpp 并带宏。
    #   两个宏在**同一个二进制**里同时开 ⇒ 一条命令扫两支 (这才是本工具的目的)。
    #
    # ⚠ 不链 CHESS_CORE: 它里面的同名 agent 目标文件是**另一个结构** (TB 专家/1263 维),
    #   链进来会与这里的 .cpp 目标文件重名冲突。
    #   cmake --build <build> --target train_bc_dqn
    #   <build>/train_bc_dqn --agent=dqnab --positions=300 --depth=4 --epochs=8 --batch=64 ^
    #        --lr=0.002 --holdout=5 --hidden=64 --expert=64 --seed=20240901
    #   <build>/train_bc_dqn --agent=dqnmcts-moe <同上> --soft=1 --soft-depths=4
    add_executable(train_bc_dqn
        ${CMAKE_CURRENT_SOURCE_DIR}/test/train_bc_dqn_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/mcts.cpp
        ${SRC_DIR}/abagent.cpp
        ${SRC_DIR}/dqnabagent.cpp
        ${SRC_DIR}/dqnmctsmoetbagent.cpp)
    target_compile_definitions(train_bc_dqn PRIVATE
        DQNAB_MOE_EXPERT_SEQ=1 DQNMCTS_MOE_EXPERT_SEQ=1)
    target_include_directories(train_bc_dqn PRIVATE ${SRC_DIR})
    target_link_libraries(train_bc_dqn PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(train_bc_dqn PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(train_bc_dqn PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(train_bc_dqn)

    # ------ test_gui_seq_wiring: 钉住"界面那一支的专家真的是序列 Transformer" ------
    # 它是 2026-10-16 那次事故 (四个宏只加在 `chess` 自己的源文件上, 而建 agent 的
    # chessboard.cpp / 四个 agent 的 .cpp 都在 CHESS_CORE 里 ⇒ 界面显示"序列专家"、
    # 实际跑 TB 专家) 的**回归测试**。链 `CHESS_CORE_SEQ` (= 界面那一份), 断言的是
    # 编译期维数 + 权重前缀 + 主干参数量 (TB 28.8 M vs 序列 0.46 M)。
    #   cmake --build <build> --target test_gui_seq_wiring && <build>/test_gui_seq_wiring
    add_executable(test_gui_seq_wiring
        ${CMAKE_CURRENT_SOURCE_DIR}/test/gui_seq_wiring_main.cpp)
    target_include_directories(test_gui_seq_wiring PRIVATE ${SRC_DIR})
    target_link_libraries(test_gui_seq_wiring PRIVATE
        CHESS_CORE_SEQ
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Widgets
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(test_gui_seq_wiring PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(test_gui_seq_wiring PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(test_gui_seq_wiring)
    add_test(NAME test_gui_seq_wiring COMMAND test_gui_seq_wiring)

    # ------------------- 界面级决策样本通道 (2026-11 Q2)
    # 与 test_decision_channel 的分工: 那个测 agent 侧通道, 这个测**界面闸门**
    # (`finishDecisionSearchPPO` 什么时候把 recordDecisionSamples 打开)。
    # 闸门写错时单元测试全绿、界面那条通道仍然是死的 —— 所以这一层必须单独钉。
    # 用 QT_QPA_PLATFORM=offscreen 起无头 QApplication (所以它能进 ctest)。
    add_executable(test_gui_decision_channel
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_gui_decision_channel_main.cpp)
    target_include_directories(test_gui_decision_channel PRIVATE ${SRC_DIR})
    target_link_libraries(test_gui_decision_channel PRIVATE
        CHESS_CORE_SEQ
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Widgets
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(test_gui_decision_channel PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(test_gui_decision_channel PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(test_gui_decision_channel)
    add_test(NAME test_gui_decision_channel COMMAND test_gui_decision_channel)
    set_tests_properties(test_gui_decision_channel PROPERTIES TIMEOUT 600)
    # 同一支程序的另一半: D1 跨轮回放池的界面级验证 (跑两轮后台训练, 对照 carry 开/关)。
    # 判据: carry=开 ⇒ 一轮结束后 `bgTrainPoolSize() > 0`; carry=关 ⇒ 恒为 0。
    add_test(NAME test_gui_pool_carry COMMAND test_gui_decision_channel --d1)
    set_tests_properties(test_gui_pool_carry PROPERTIES TIMEOUT 600)

    # ------------------- Bradley-Terry 拟合 (2026-11 R8)
    # **不进 ctest**: 它是"读文件 → 打印排序"的小工具, 不进对局循环。
    # 用法: bench_bt_fit --in=pairs.txt --name=base --name=D2 ...
    #   文件每行: <i> <j> <i胜> <j胜> <和>   (和棋按半胜计入)
    # 存在理由: 单点裁决是"一次 1 小时判一个开关"; R8 把 N 支候选两两互打后
    # **一次拟合**出全部相对强度 (每局同时约束两个参数), 把成本摊薄。
    add_executable(bench_bt_fit
        ${CMAKE_CURRENT_SOURCE_DIR}/test/bench_bt_fit_main.cpp)
    target_include_directories(bench_bt_fit PRIVATE ${SRC_DIR})
    target_compile_options(bench_bt_fit PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(bench_bt_fit PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(bench_bt_fit)

    # ------------------- 行为克隆 (BC) 的回归测试 (进 ctest)
    # 盯的是"BC 的口径与承诺", 而不是棋力:
    #   [1] 掩码交叉熵的解析梯度 == π − t (与 maskedSoftmaxBackward 的等价形式对照)
    #   [2] 非法列的梯度**恰好**为 0 (不是"很小")
    #   [3] 单局面过拟合: p(老师) -> ~1, CE -> ~0 (符号/方向错的话它只会变大)
    #   [4] BC **不碰 critic** (PPO / SAC 独立口径的权重校验和不变; 共享口径下
    #       骨干会变而 Q 头不变)
    #   [5] 权重往返: BC 存的权重能被同一个 agent 载回来, 读数逐位相同
    #   [6] 负对照: 老师着法不在合法集时 sampleFrom 报 TeacherIllegal, 内核报
    #       TargetMissed 并**丢弃**该样本 (而不是静默产出一条没有信息却会改权重的样本)
    #   [7] 口径对照: masked=0 (全量 8100) 也能降 CE, 但两个口径的**归一化**不同 ——
    #       合法列口径下合法集的概率和 == 1 (Z ≡ 1), 全量口径下 Z < 1
    #   [8] SAC-MoE-MLP 冒烟 (同一套胶水在稀疏 MoE 骨干上也要能跑)
    # 用小网络 (hidden=16 / expert=16) 与 AB 深度 1~2, 秒级完成。
    # ------------------------------------------- 策略目标分家 (监督蒸馏 vs 真 PPO)
    # **进 ctest**: 它只有纯数学 (梯度差分 / 稀疏=稠密 / GAE 手算), 秒级可跑,
    # 而且是"两种布局同一语义"的唯一防漂移钉子 (见 docs/ppo_vs_distill_split_2026_12.md)。
    add_executable(test_policy_objective
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_policy_objective_main.cpp)
    target_include_directories(test_policy_objective PRIVATE ${SRC_DIR})
    target_link_libraries(test_policy_objective PRIVATE
        RL_CORE)
    target_compile_options(test_policy_objective PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(test_policy_objective PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF)
    chess_add_header_deps(test_policy_objective)
    add_test(NAME test_policy_objective COMMAND test_policy_objective)
    set_tests_properties(test_policy_objective PROPERTIES TIMEOUT 120)

    # ------------------------------------------- MDP 完整性 (M6 / M7)
    # [2026-12-24] 真 PPO 的 GAE 自举 A_t = delta_t − γλ·A_{t+1} 要求环境是 MDP:
    # 状态里必须含"影响终局的一切"。三条断言 (docs/opt_ledger_2026_12.md §6.3):
    #   [1] M6: 叶子终局 ⇔ 引擎终局 —— 走 `evaluateLeafAtNode`(搜索真正的入口),
    #       终局给精确 ±1/0, 非终局严格落在 (−1,1); "无棋可走"只能落在 sample() 为空处
    #   [2] M7: PLANE_HALFMOVE/REPEAT/CHECK **逐格逐位** == ChessState 的三个相位,
    #       且 repetitionCount>=3 ⇔ isRepetition()
    #   [3] M6-b: 同一个 Zobrist 键可以一个 ONGOING 一个 DRAW ⇒ 历史是承重的
    # 小网络 (hidden=32, withGrad=false) + 叶子走手工评估 (b=1) ⇒ 断言与随机权重无关,
    # 秒级进 ctest。⚠ 不含 M8 (编码语义版本写进权重文件): 那要改权重格式, 单列待决策。
    add_executable(test_mdp_integrity
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_mdp_integrity_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/ppomcts_agent.cpp
        ${SRC_DIR}/abagent.cpp)
    target_include_directories(test_mdp_integrity PRIVATE ${SRC_DIR})
    target_link_libraries(test_mdp_integrity PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(test_mdp_integrity PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(test_mdp_integrity PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF)
    chess_add_header_deps(test_mdp_integrity)
    add_test(NAME test_mdp_integrity COMMAND test_mdp_integrity)
    set_tests_properties(test_mdp_integrity PROPERTIES TIMEOUT 300)

    add_executable(test_bc
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_bc_main.cpp)
    target_include_directories(test_bc PRIVATE ${SRC_DIR})
    target_link_libraries(test_bc PRIVATE
        CHESS_CORE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Widgets
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(test_bc PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(test_bc PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF)
    chess_add_header_deps(test_bc)
    add_test(NAME test_bc COMMAND test_bc)
    # 与 test_match 同一条理由 (见那一处注释): 从普通 shell 启动 ctest 时 PATH 里没有
    # Qt 的 bin, 进程会以 0xc0000135 (找不到 DLL) 秒退 —— 看起来像"测试挂了", 其实是
    # 环境问题。用 ENVIRONMENT_MODIFICATION 而不是 ENVIRONMENT, 因为 PATH 自己就是
    # 用 ';' 分隔的, 直接塞进 ENVIRONMENT 会被当成多条环境设置。
    set(_qt_bin_dir_bc "${Qt6_DIR}/../../../bin")
    cmake_path(NORMAL_PATH _qt_bin_dir_bc)
    set_tests_properties(test_bc PROPERTIES TIMEOUT 900
        ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${_qt_bin_dir_bc}")

    # ------------------- [2026-11 V1] 价值头监督 (进 ctest; 秒级) -------------------
    # 用户口径: "给价值头灌入训练目标"。
    # 为什么必须单独一个目标: 这一对入口 (`PPO::valueGrad`/`valueApplyGradients`) 的
    # **全部价值**是两条承诺 —— "只动 critic (actor 逐字节不变)" 与 "critic 真的变了"。
    # 承诺只能用权重文件摘要来证明, 而 test_bc 钉的是**相反的那一条** (BC 不碰 critic)。
    # 再加三条边界: 空批不调优化器 / 非有限目标被丢弃并计数 / 共享口径不反到骨干。
    add_executable(test_value_head
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_value_head_main.cpp)
    target_include_directories(test_value_head PRIVATE ${SRC_DIR})
    target_link_libraries(test_value_head PRIVATE
        CHESS_CORE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Widgets
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(test_value_head PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(test_value_head PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF)
    chess_add_header_deps(test_value_head)
    add_test(NAME test_value_head COMMAND test_value_head)
    set(_qt_bin_dir_vh "${Qt6_DIR}/../../../bin")
    cmake_path(NORMAL_PATH _qt_bin_dir_vh)
    set_tests_properties(test_value_head PROPERTIES TIMEOUT 600
        ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${_qt_bin_dir_vh}")

    # ------------------- 连败自动克隆的纯判据 (进 ctest; 毫秒级) -------------------
    # [2026-10-16 用户口径] "在对弈训练中如果连续负5局就启用行为克隆模仿 ab agent-4
    # 直到胜一局"。判据在 src/rl/bc_auto.hpp (纯函数), 所以这个目标**不链任何库、
    # 不建 agent、不碰棋盘/Qt** —— 它只回答"什么时候该开、什么时候该关"。
    # 为什么必须单独一个目标: 判据以前住在 ChessBoard::autoBcOnGameEnd 里, 要起一场
    # 对局才跑得到 ⇒ 边界 (阈值前 / 和棋 / 无学生 / 还原 / 可重复触发) 一条都测不到。
    add_executable(test_bc_auto
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_bc_auto_main.cpp)
    target_include_directories(test_bc_auto PRIVATE ${SRC_DIR})
    set_target_properties(test_bc_auto PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    # [2026-12] 缺这一行 => ninja 不跟踪头文件, 改了 rl/*.hpp 也不重编 (实测 exe 停在 12-09)
    chess_add_header_deps(test_bc_auto)
    add_test(NAME test_bc_auto COMMAND test_bc_auto)

    # ------------------- PPO 骨干结构 + 裁剪口径的断言测试 (进 ctest; 秒级)
    # [2026-10] 为什么单独一个目标: 它**不建 agent、不跑 MCTS、不碰棋盘**, 所以只依赖
    # rl 层 (ppo.cpp / bc.cpp / util.cpp) 且是秒级 —— 而"改一行头数常量"这种事不该排在
    # `test_ppomcts` (~20 分钟, TB 骨干) 的队尾。盯四件会静默错的事:
    #   [1] 骨干枚举解析 (失败必须报错, 不能静默退回默认)
    #   [2] TB 专家的头数口径: 请求 == 实用 (改动前是"请求 16 / 实用 15", 而任何读数都不变)
    #   [3] 参数构成 (注意力/FFN/LN) 与 actor 参数量 52,388,888 (口径修正不改结构 ⇒ 存量权重可载)
    #   [4] `clipGrad` 的真实语义: 它是"逐张量单位范数归一"; 而 RMSProp 的逐坐标归一会把
    #       整张量的等比缩放**抵消掉** ⇒ 三种裁剪模式在实用梯度尺度上给出同一条轨迹
    #       (这条必须钉住, 否则会有人以为"换个裁剪就能修 TB 的训练")
    add_executable(test_ppo_backbone
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_ppo_backbone_main.cpp)
    target_include_directories(test_ppo_backbone PRIVATE ${SRC_DIR})
    target_link_libraries(test_ppo_backbone PRIVATE
        RL_CORE)
    target_compile_options(test_ppo_backbone PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(test_ppo_backbone PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF)
    chess_add_header_deps(test_ppo_backbone)
    add_test(NAME test_ppo_backbone COMMAND test_ppo_backbone)
    set_tests_properties(test_ppo_backbone PROPERTIES TIMEOUT 300)

    # ------------------- [2026-11 O17] actor/critic 共享 trunk (进 ctest; 秒级)
    #   只建 RL::PPO 与 RL::SharedTrunkNet, 不碰棋盘 ⇒ 秒级。
    #   盯的是"两份损失在骨干上的梯度相加"这种**不会报错、只会悄悄训偏**的事, 以及
    #   "每模拟骨干前向 2 -> 1"的计数器判据 (计划 §5 O17 的判据 ②)。
    add_executable(test_shared_trunk
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_shared_trunk_main.cpp)
    target_include_directories(test_shared_trunk PRIVATE ${SRC_DIR})
    target_link_libraries(test_shared_trunk PRIVATE
        RL_CORE)
    target_compile_options(test_shared_trunk PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(test_shared_trunk PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF)
    chess_add_header_deps(test_shared_trunk)
    add_test(NAME test_shared_trunk COMMAND test_shared_trunk)
    set_tests_properties(test_shared_trunk PROPERTIES TIMEOUT 300)

    # ------------------- Transformer 这条线的断言测试 (进 ctest; 秒级)
    # [2026-10] 盯四类事 (每一类都对应审计出来的一个真问题):
    #   [1] 真 Transformer 专家 (SeqTransformerExpert) 的解析梯度 == 有限差分 (逐参数组);
    #   [2] 注意力语义不变量: 关位置嵌入 ⇒ 置换等变 / 常量 token ⇒ 输出 token 相同 /
    #       开位置嵌入 ⇒ 置换**不**等变 (正对照);
    #   [3] 权重往返 write→read 逐位一致;
    #   [4] 旧 MultiHeadAttention 的反向 (仓库此前**没有**任何覆盖) —— 用 double 参考前向
    #       + 中心差分验证: 生产初始化下它的梯度只有 1e-7, 低于 float32 差分的噪声地板,
    #       只能用参考实现查。结论: 反向公式正确, 问题在结构 (见文档 §9)。
    add_executable(test_transformer
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_transformer_main.cpp)
    target_include_directories(test_transformer PRIVATE ${SRC_DIR})
    target_link_libraries(test_transformer PRIVATE
        RL_CORE)
    target_compile_options(test_transformer PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(test_transformer PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF)
    chess_add_header_deps(test_transformer)
    add_test(NAME test_transformer COMMAND test_transformer)
    set_tests_properties(test_transformer PROPERTIES TIMEOUT 300)

    # ------------------- [2026-12] 循环深度 (Loop Transformer, 秒级进 ctest)
    #   见 chinesechess/docs/loop_transformer_agent_2026_12.md §3.3 / §6 P0。盯六类事:
    #     [L1] loopK=1 与堆叠的前向/反向**逐位相同** (纯重构不变量);
    #     [L2] 共享参数在 K 次迭代上的梯度 == 中心差分 (**累加**而不是覆盖);
    #     [L3] 权重往返 + `#LOOP:` 标记 + 标记错配的响亮失败 (子进程退出码);
    #     [L4] 每迭代残差流增量 (循环退化读数) 与 FIN == 最后一次快照;
    #     [L5] withGrad=false 的 worker 形态可用;
    #     [L6] 参数量与 K 无关 (所以错配只能靠标记拦) / paramBreakdown 之和 == paramCount。
    add_executable(test_loop_transformer
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_loop_transformer_main.cpp)
    target_include_directories(test_loop_transformer PRIVATE ${SRC_DIR})
    target_link_libraries(test_loop_transformer PRIVATE
        RL_CORE)
    target_compile_options(test_loop_transformer PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(test_loop_transformer PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF)
    chess_add_header_deps(test_loop_transformer)
    add_test(NAME test_loop_transformer COMMAND test_loop_transformer)
    set_tests_properties(test_loop_transformer PROPERTIES TIMEOUT 300)

    # ------------------- conv2d + ResNet 专家 (2026-10 第三轮, 秒级进 ctest)
    # 与 test_transformer 分开: 两者没有共享代码 (只共享 MM/Optimize 内核)。
    # 盯五类事 (每一类都能在"看起来正常"的情况下错):
    #   [1] 结构与参数量 (19 通道 x 10 行 x 9 列 / 每专家 44,275 参数 / 3.97 M MAC);
    #   [2] **解析梯度 == 中心差分** (conv1 / 残差块 / head / 输入梯度) —— ResNet 的反向
    #       有两条路, 而 Tanh 的导数必须用 tanh(pre) 而不是 act (act 里含残差);
    #   [3] im2col / col2im 的自洽 (patch 下标、padding、散加语义);
    #   [4] 坐标通道开关会改变参数量 ⇒ 权重不通用 (把"零参数=零代价"这个想当然钉死);
    #   [5] 专家级 + **Net 级**权重往返逐位一致 (写序), 以及跨骨干载入必须被拒。
    add_executable(test_conv_resnet
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_conv_resnet_main.cpp)
    target_include_directories(test_conv_resnet PRIVATE ${SRC_DIR})
    target_link_libraries(test_conv_resnet PRIVATE
        RL_CORE)
    target_compile_options(test_conv_resnet PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(test_conv_resnet PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF)
    chess_add_header_deps(test_conv_resnet)
    add_test(NAME test_conv_resnet COMMAND test_conv_resnet)
    set_tests_properties(test_conv_resnet PROPERTIES TIMEOUT 300)

    # ------------------- seq 提特征 + 全局摘要适配 -> 稀疏 MoE(MLP专家) (2026-10 第五轮)
    # 为什么单独一个目标: 它是"新 agent + 全新 Transformer 适配方案 + MLP 专家适配"的
    # 落点, 而新增代码只有 rl/seq_adapter.hpp 与本轮加的链式装配。盯六类事:
    #   [1] 适配层结构/摘要统计 (均值/最大值/argmax);
    #   [2] 解析梯度 == 中心差分 (proj.w/proj.b/输入梯度; 三条路都要对);
    #   [3] copyTo / softUpdateTo / write-read (copyTo 漏实现是 MlpExpert 记过的静默 bug);
    #   [4] 参数量指纹 (带/不带适配层 x 1d/2d 位置编码四种组合);
    #   [5] Net 级往返逐位一致 + 跨骨干拒绝 (含"带/不带适配层"之间);
    #   [6] 梯度真的到了 trunk 与适配层 (一次合法列 BC 后两层 gradNorm>0, 一步后都变)。
    add_executable(test_seqmlp
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_seqmlp_main.cpp)
    target_include_directories(test_seqmlp PRIVATE ${SRC_DIR})
    target_link_libraries(test_seqmlp PRIVATE
        RL_CORE)
    target_compile_options(test_seqmlp PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(test_seqmlp PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF)
    chess_add_header_deps(test_seqmlp)
    add_test(NAME test_seqmlp COMMAND test_seqmlp)
    set_tests_properties(test_seqmlp PROPERTIES TIMEOUT 300)

    # ------------------- token 级 MoE (2026-10 第五轮)
    # 为什么单独一个目标: 新代码只有 rl/token_moe.hpp 与 seq_transformer.hpp 里
    # "block 的 FFN 换不换" 那处分叉 (+ 参数量/读写/优化器接线), 这两处必须被单独钉住。
    # 盯七类事:
    #   [1] 结构/top-k 不变量 (每 token 恰好 K 个不同专家; K=E 时输出 == 加权和);
    #   [2] 解析梯度 == 中心差分 (门控 Wg/bg + 专家 W1/b1/W2/b2 + 对输入的梯度);
    #   [3] 均衡两条路 (loss-free 偏置 / Switch 辅助损失, 后者必须零和);
    #   [4] withGrad=false (worker 形态: 前向同一, 反向空操作);
    #   [5] copyTo / softUpdateTo / write-read 往返;
    #   [6] enableTokenMoE 的作用面 + #TOKMOE 标记的结构守卫 (三种错配都要被拒);
    #   [7] PPO 骨干级: 参数量不同 / 路由真的执行 / 往返逐字节一致 / 跨骨干载入被拒 /
    #       一次 BC 步后策略确实变了 (梯度穿过了 token MoE)。
    add_executable(test_token_moe
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_token_moe_main.cpp)
    target_include_directories(test_token_moe PRIVATE ${SRC_DIR})
    target_link_libraries(test_token_moe PRIVATE
        RL_CORE)
    target_compile_options(test_token_moe PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(test_token_moe PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF)
    chess_add_header_deps(test_token_moe)
    add_test(NAME test_token_moe COMMAND test_token_moe)
    set_tests_properties(test_token_moe PROPERTIES TIMEOUT 300)

    # ------------------- 混合对手训练池 (2026-10 第四轮, 秒级进 ctest)
    # 用户口径: "实现 mcts, abagent-1,2,3,4 混合对局, mcts 对局数量占 50%,
    #           其余 abagent 平分, 按照均匀分布采样选择 agent 对弈训练"。
    # 这段逻辑住在 PPOMCTSAgent::trainSelfPlay 里 (训练主路径), 采样比例错了不会报错、
    # 损失曲线也看不出来 ⇒ 必须有一条秒级断言。跑的是**廉价骨干** (MLP 专家,
    # 每局 1 手 1 模拟), 所以几百局只要几秒 —— 它量的是采样分布, 不是棋力。
    #   [1] 池子构成与权重 (MCTS 0.5 / AB-L1..L4 各 0.125, 和为 1);
    #   [2] 200 局的采样直方图落在 5sigma 内 (均匀分布采样生效);
    #   [3] 每局换先手; [4] 对手的手**不进学习方样本** (learnerPly 对账);
    #   [5] 默认关 = 纯自对弈; [6] 参数越界被纠正而不是静默换分布;
    #   [7] 对局侧 (B 方混合 agent) 与训练侧**共用**的采样件 (池子构成 / 直方图 / 空池回退)。
    # 为什么不在这里跑真对局: `ChessBoard` 是 QWidget, 拉进本测试要额外编一整套 agent 源
    # 码 (20 个 .cpp, 构成本翻倍), 而这条口径里**可证伪**的部分就是采样本身; 对局侧只剩
    # "把 sampleIndex 的结果映射成 AgentType 并记账"那几行, 由界面路径的一次真对局覆盖
    # (repro_concurrency 把池子当 A 方, 见 chinesechess/docs/mixed_opponent_training_2026_10.md §7)。
    add_executable(test_mixed_opponents
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_mixed_opponents_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/mcts.cpp
        ${SRC_DIR}/abagent.cpp
        ${SRC_DIR}/ppomcts_agent.cpp
        ${SRC_DIR}/ppo_train_opponents.cpp)
    target_include_directories(test_mixed_opponents PRIVATE ${SRC_DIR})
    target_link_libraries(test_mixed_opponents PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(test_mixed_opponents PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(test_mixed_opponents PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(test_mixed_opponents)
    add_test(NAME test_mixed_opponents COMMAND test_mixed_opponents)
    set_tests_properties(test_mixed_opponents PROPERTIES TIMEOUT 600)

    # ------------------- PG "lastLoss 变非有限值且不复位" 的定位探针 (不进 ctest)
    # test_match [2.7b] 曾经时真时假 (一次绿一次红), 根因就是 dpg.lastLoss 会变成
    # NaN/Inf 而曲线控件丢弃非有限值 ⇒ 损失曲线静默停止上报。这个探针把"哪一手开始坏"
    # 打出来。修好后应当打印 "0/N 局出现过非有限 lastLoss"。
    add_executable(probe_pg_loss_nan
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_pg_loss_nan_main.cpp)
    target_include_directories(probe_pg_loss_nan PRIVATE ${SRC_DIR})
    target_link_libraries(probe_pg_loss_nan PRIVATE
        CHESS_CORE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Widgets
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(probe_pg_loss_nan PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(probe_pg_loss_nan PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF)
    chess_add_header_deps(probe_pg_loss_nan)

    # ------------- 复现"保存权重把 AI 决策/界面卡住" (不进 ctest)
    # 用户报障: "黑方赢了之后再次开局, 红方下子后黑方无限等待"。
    # 待验证假设: 保存持 m_agentMutex 写 530 MB, 而 AI 决策要拿同一把锁。
    #   <build>/repro_save_blocks_ai --sims=16
    add_executable(repro_save_blocks_ai
        ${CMAKE_CURRENT_SOURCE_DIR}/test/repro_save_blocks_ai_main.cpp)
    target_include_directories(repro_save_blocks_ai PRIVATE ${SRC_DIR})
    target_link_libraries(repro_save_blocks_ai PRIVATE
        CHESS_CORE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Widgets
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(repro_save_blocks_ai PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(repro_save_blocks_ai PROPERTIES
        AUTOMOC ON
        AUTOUIC OFF)
    chess_add_header_deps(repro_save_blocks_ai)

    # ------------------- 红兵过河后能否横走 (2026-09 用户报障的最小验证)
    # 只问引擎 Bing::tryMoveTo: 规则对 ⇒ 走不动的原因在点击/选中/状态, 不在规则。
    #   <build>/probe_pawn_rule
    # ------------------- [2026-11 C5-③] "将军"能不能被判出来 (秒级)
    # 将军延伸的计数恒为 0 时, 需要用三行引擎调用区分"局面没将军"与"判将军写错"。
    # ------------------- [2026-11] 后台训练一轮到底改不改 PG 权重 (秒级)
    # ------------------- [2026-11] 把生产权重搬到共享 trunk 口径 (单变量对照的前提)
    # ------------------- [2026-11-23] 面板自检那一行的读数 (进 ctest 之外, 手工/脚本用) --
    # 用户口径: "集成到 chess 程序之后要能在界面上验一遍"。
    # `test_match [2.11]` 只印完整报告的**一个例子**, app 启动日志只印 `[selfcheck] 最佳变化`
    # ⇒ "面板上写着复核开不开、候选带宽几、叶子价值缩没缩"没有任何读数能确认。
    # 这个目标走的就是界面那条路径 (`ChessBoard::getAgentSelfCheck`), 所以它印出来的
    # 第 ⑤ 节就是用户在面板上会看到的那几行。
    # 链 CHESS_CORE_SEQ: 与 `chess` 用同一份库 (同一套专家宏), 否则读到的不是界面那一支。
    add_executable(probe_agent_panel
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_agent_panel_main.cpp)
    target_include_directories(probe_agent_panel PRIVATE ${SRC_DIR})
    target_link_libraries(probe_agent_panel PRIVATE
        CHESS_CORE_SEQ
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Widgets
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(probe_agent_panel PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(probe_agent_panel PROPERTIES
        AUTOMOC ON
        AUTOUIC OFF)
    chess_add_header_deps(probe_agent_panel)

    # ------------------- [2026-11] "贪婪杀敌"奖励口径的**信号读数** (手工/脚本用)
    # 用户口径: "这个策略的目的是解决将奖励稠密化, 并且放大奖励信号, 但初步测试仍然比不过
    # mcts-800"。这两件事都不能从对局比分读出来 (比分混着"奖励口径"与"权重训到什么程度"),
    # 所以单独给一个能**扫口径**的探针: 稠密度 (|target|>0.1 占比, 与 test_reward_diag [4]
    # 同一判据)、幅值 (均值/中位/最大/标准差)、势能的逐手变化、奖励成分。
    # 链 CHESS_CORE (与 test_reward_diag 同一份库): 它只读目标分布, 不碰界面那一支的专家宏。
    add_executable(probe_kill_reward
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_kill_reward_main.cpp)
    target_include_directories(probe_kill_reward PRIVATE ${SRC_DIR})
    target_link_libraries(probe_kill_reward PRIVATE
        CHESS_CORE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Widgets
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(probe_kill_reward PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(probe_kill_reward PROPERTIES
        AUTOMOC ON
        AUTOUIC OFF)
    chess_add_header_deps(probe_kill_reward)

    # ------------------- [2026-11] 稠密奖励口径的**配对棋力对照** (手工/脚本用)
    # 用户要求"根据优化建议给出优化方案并对比验证棋力"。两条硬约束决定了它长什么样:
    #   ① 奖励口径**不进网络、不进前向** (probe_kill_reward [F] 实测同权重下逐手相同)
    #      ⇒ "载入同一份权重直接对打"恒为 50%, 不是读数;
    #   ② 从随机权重跑几十局, 两臂都还在乱下区间 (随机初始化 vs MCTS-800 是 33%~56%)。
    # 所以本工具从**同一份已训练权重** (`_sft_mlp`) 出发, 两臂只差奖励口径, 各训练 N 局
    # 之后配对对打, 并同时报训练侧的 critic/目标读数 (棋力差的因果链)。
    add_executable(bench_dense_reward
        ${CMAKE_CURRENT_SOURCE_DIR}/test/bench_dense_reward_main.cpp)
    target_include_directories(bench_dense_reward PRIVATE ${SRC_DIR})
    target_link_libraries(bench_dense_reward PRIVATE
        CHESS_CORE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Widgets
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(bench_dense_reward PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(bench_dense_reward PROPERTIES
        AUTOMOC ON
        AUTOUIC OFF)
    chess_add_header_deps(bench_dense_reward)

    # ------------------- [2026-11] 后台训练"一轮真实往返"的验证 (手工/脚本用)
    # 后台训练是**四件套**接线 (建实例 / 写种子 / clone / 同步回写), 在 chessboard.cpp 里
    # 是四个独立 switch; 漏一个的表现是"尚未接入"或"种子写入失败" —— 不报错、只是永远
    # 学不动。所以"编译过 + 元数据对"不算接线完成, 必须真跑一轮。
    add_executable(probe_bg_train_round
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_bg_train_round_main.cpp)
    target_include_directories(probe_bg_train_round PRIVATE ${SRC_DIR})
    target_link_libraries(probe_bg_train_round PRIVATE
        CHESS_CORE_SEQ
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Widgets
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(probe_bg_train_round PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(probe_bg_train_round PROPERTIES
        AUTOMOC ON
        AUTOUIC OFF)
    chess_add_header_deps(probe_bg_train_round)

    # ------------------- [2026-11-28] "对弈期间不落盘"那条断言的**时序性质**
    # test_match [2.22] 有一条"整场对弈期间 weights/ 下的临时权重一个都没被写"。
    # 它在同一天的三次运行里出现 通过-失败-失败 的不一致, 而失败快照的差是
    # "`_temp_train.dat` 换了大小 + 多出一个 `.tmp`" = 一次 Net::save 落了盘。
    # 成因是**真实存在的缝**: `shouldDivert` 在写入那一刻判, 而断言"等改道打开后
    # 立刻取快照"—— 一次在打开**之前**已通过检查的 save, 会把字节写在打开**之后**。
    # 所以它是**概率性**断言, 不反映代码对错。本工具把这条缝量化 (重放窗口 N 次)。
    # 用途: 结构重构后确认 "[2.22] 的红/绿与本次改动无关"。⚠ 必须独占跑。
    add_executable(probe_divert_race
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_divert_race_main.cpp)
    target_include_directories(probe_divert_race PRIVATE ${SRC_DIR})
    target_link_libraries(probe_divert_race PRIVATE
        CHESS_CORE_SEQ
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Widgets
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(probe_divert_race PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(probe_divert_race PROPERTIES
        AUTOMOC ON
        AUTOUIC OFF)
    chess_add_header_deps(probe_divert_race)

    # ------------------- [2026-11] 对**固定锚点 MCTS-N** 的配对评测 + 训练后重测
    # 上一轮实测: 自对弈训练 + 互打这个协议有 **±19pp 的 seed 零带** (co-adaptation
    # divergence, 见 chinesechess/docs/sparse_reward_optimization_plan_2026_11.md §9.6)。
    # 本工具走替代协议: **对着固定 MCTS 训练, 对着固定锚点给绝对读数**。MCTS 不学习
    # ⇒ 没有 co-adaptation 通道; 绝对读数也便于跨会话比较。
    # 与 bench_agent_arena 的分工: 那个的 --sims 是 A/B 共用的 (等预算), 而本工程的
    # "MCTS-800 锚点"是 PPO@1600 vs MCTS@800 —— 这里两边预算分开给。
    add_executable(bench_vs_mcts
        ${CMAKE_CURRENT_SOURCE_DIR}/test/bench_vs_mcts_main.cpp)
    target_include_directories(bench_vs_mcts PRIVATE ${SRC_DIR})
    target_link_libraries(bench_vs_mcts PRIVATE
        CHESS_CORE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Widgets
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(bench_vs_mcts PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(bench_vs_mcts PROPERTIES
        AUTOMOC ON
        AUTOUIC OFF)
    chess_add_header_deps(bench_vs_mcts)

    # ------------------- [2026-11] DAgger 式纠偏 (学生自己走, 老师标注)
    add_executable(train_dagger
        ${CMAKE_CURRENT_SOURCE_DIR}/test/train_dagger_main.cpp)
    target_include_directories(train_dagger PRIVATE ${SRC_DIR})
    target_link_libraries(train_dagger PRIVATE
        CHESS_CORE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Widgets
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(train_dagger PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    chess_add_header_deps(train_dagger)
    add_executable(probe_shared_weights
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_shared_weights_main.cpp)
    target_include_directories(probe_shared_weights PRIVATE ${SRC_DIR})
    target_link_libraries(probe_shared_weights PRIVATE RL_CORE)
    target_compile_options(probe_shared_weights PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    chess_add_header_deps(probe_shared_weights)

    add_executable(probe_pg_round
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_pg_round_main.cpp)
    target_include_directories(probe_pg_round PRIVATE ${SRC_DIR})
    target_link_libraries(probe_pg_round PRIVATE
        CHESS_CORE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Widgets
        Qt${QT_VERSION_MAJOR}::Sql)
    chess_add_header_deps(probe_pg_round)

    add_executable(probe_check_detect
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_check_detect_main.cpp)
    target_include_directories(probe_check_detect PRIVATE ${SRC_DIR})
    target_link_libraries(probe_check_detect PRIVATE
        CHESS_CORE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Widgets
        Qt${QT_VERSION_MAJOR}::Sql)
    chess_add_header_deps(probe_check_detect)

    add_executable(probe_pawn_rule
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_pawn_rule_main.cpp)
    target_include_directories(probe_pawn_rule PRIVATE ${SRC_DIR})
    target_link_libraries(probe_pawn_rule PRIVATE
        CHESS_CORE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Widgets
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(probe_pawn_rule PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(probe_pawn_rule PROPERTIES
        AUTOMOC ON
        AUTOUIC OFF)
    chess_add_header_deps(probe_pawn_rule)

    # ---------------- 人机对弈状态机的回归测试 (2026-09 用户报障)
    # "黑方胜利后, 沙漏显示 agent 未加载 / 选择对战 AI 失效 / 红方下第一个棋后
    #  黑方无限等待" —— 走**真实点击路径** (mousePressEvent) 连打两局, 钉住
    # "AI 自己结束一局之后, 下一局黑方还会应手"。
    #   <build>/probe_hvai_flow
    #
    # **进 ctest** (名字带 probe 但它是回归测试, 不是定位工具): 这条路径当时没有任何
    # 测试覆盖 —— 它需要"一局由 AI 自己结束"才会暴露, 而所有 test_* 走的都是
    # humanTurnAiMoveForTest / matchAgents, 根本不经过 process() 的终局分支。
    # 跑一次约 20 s (AB 深度 4, 盘面只有几个子), 超时给 300 s。
    add_executable(probe_hvai_flow
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_hvai_flow_main.cpp
        # [C] 节直接构造 ThinkingIndicator, 钉住"按开局之后那一行还显示当前选中的 agent"
        # (用户报障 "沙漏显示 agent 未加载" 就是这一行被清空过)。它与 metricsview 一样
        # 只依赖 Qt Widgets, 不在 CHESS_CORE 里, 所以要在这个目标里编一次。
        ${SRC_DIR}/thinkingindicator.cpp
        ${SRC_DIR}/thinkingindicator.h)
    target_include_directories(probe_hvai_flow PRIVATE ${SRC_DIR})
    target_link_libraries(probe_hvai_flow PRIVATE
        CHESS_CORE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Widgets
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(probe_hvai_flow PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(probe_hvai_flow PROPERTIES
        AUTOMOC ON
        AUTOUIC OFF)
    chess_add_header_deps(probe_hvai_flow)
    add_test(NAME probe_hvai_flow COMMAND probe_hvai_flow)
    set_tests_properties(probe_hvai_flow PROPERTIES TIMEOUT 300)

    # ------------------------------------------- SAC + MCTS + AlphaZero agent
    # 盯四件事: 掩码 softmax 的雅可比(有限差分)、搜索给出的走法合法性、
    # 软价值里 α 熵项的形式、critic 是否真的把 Q 拉向目标。
    # 对齐表示那一支的编译+自洽验证: 同一份源码 + SACAZ_ALIGNED_REPR=1。
    # 两种表示都必须在断言下自洽 (STATE_DIM/ACTION_DIM/上下文槽位置都不同),
    # 否则"开关"就成了"两个会漂移的实现"。
    add_executable(test_sacaz_aligned
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_sacaz_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/sacazagent.cpp
    ${SRC_DIR}/sacazmoetbagent.cpp
    ${SRC_DIR}/sacazmoemlpagent.cpp
        ${SRC_DIR}/sacazlegacyagent.cpp
        ${SRC_DIR}/ppomcts_agent.cpp
        ${SRC_DIR}/abagent.cpp)
    target_compile_definitions(test_sacaz_aligned PRIVATE SACAZ_ALIGNED_REPR=1)
    target_include_directories(test_sacaz_aligned PRIVATE ${SRC_DIR})
    target_link_libraries(test_sacaz_aligned PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(test_sacaz_aligned PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(test_sacaz_aligned PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(test_sacaz_aligned)

    # ------------------------------------------- 【2026-10 第五轮】(用户口径)
    # "sac agent 的 TB 专家使用 seq transformer"。
    # **同一份源码** + `SACAZ_ALIGNED_REPR=1` + `SACAZ_MOE_EXPERT_SEQ=1` —— 两个宏都必须在:
    # 序列专家按格子切 token, 要求 dIn % 90 == 0, 而默认表示的 1263 = 17*90+3 不满足
    # (头文件顶部有 `#error` 守卫, 配错了在编译期就报)。
    # 专家是**模板参数**, 所以只能另开一个二进制; 默认构建 (TB 专家) 一位都不动。
    add_executable(test_sacaz_aligned_seq
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_sacaz_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/sacazagent.cpp
    ${SRC_DIR}/sacazmoetbagent.cpp
    ${SRC_DIR}/sacazmoemlpagent.cpp
        ${SRC_DIR}/sacazlegacyagent.cpp
        ${SRC_DIR}/ppomcts_agent.cpp
        ${SRC_DIR}/abagent.cpp)
    target_compile_definitions(test_sacaz_aligned_seq PRIVATE
        SACAZ_ALIGNED_REPR=1 SACAZ_MOE_EXPERT_SEQ=1)
    target_include_directories(test_sacaz_aligned_seq PRIVATE ${SRC_DIR})
    target_link_libraries(test_sacaz_aligned_seq PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(test_sacaz_aligned_seq PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(test_sacaz_aligned_seq PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(test_sacaz_aligned_seq)
    add_executable(test_sacaz
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_sacaz_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/sacazagent.cpp
    ${SRC_DIR}/sacazmoetbagent.cpp
    ${SRC_DIR}/sacazmoemlpagent.cpp
        ${SRC_DIR}/sacazlegacyagent.cpp)
    target_include_directories(test_sacaz PRIVATE ${SRC_DIR})
    target_link_libraries(test_sacaz PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(test_sacaz PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(test_sacaz PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(test_sacaz)
    add_test(NAME test_sacaz COMMAND test_sacaz)
    set_tests_properties(test_sacaz PROPERTIES TIMEOUT 5400)   # [2026-12 G32] 实测 1:06:20（3960 s）—— 1800 s 会被记成 Timeout

    # ------------------------------------------- DQN+MCTS 表示能力探针 (2026-09)
    # 为什么需要: DQNMCTSAgent 的训练数字 (50 胜 0 负 50 和 / 损失 22) 无法回答
    # "它学没学会下棋"。这个探针量的是**表示层**的两条硬约束, 与训练量无关:
    #   [1] 动作别名 —— STEP_TO_ACTION_IDX 把 (棋子 id, 目标格) 哈希进 128 个槽位,
    #       而真实走法空间是 16x90 (静态) / 90x90 (全盘): 多少走法被迫共用一个下标。
    #   [2] 状态不可分 —— 90 维只存"每格有什么子", 于是走子方 / 重复进度 /
    #       自然限着逐字节不可分; 且 evaluateLeaf 用 isGameOver() 判终局 (只认将帅
    #       是否还在场), 判和与将杀都不是终局。
    # **不进 ctest**: 它是"值不值得继续训这个 agent"的前置闸门, 不是回归测试。
    #   cmake --build <build> --target probe_dqnmcts_aliasing
    #   <build>/probe_dqnmcts_aliasing --positions=32 --plies=20
    add_executable(probe_dqnmcts_aliasing
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_dqnmcts_aliasing_main.cpp
        ${SRC_DIR}/dqnmcts_agent.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp)
    target_include_directories(probe_dqnmcts_aliasing PRIVATE ${SRC_DIR})
    target_link_libraries(probe_dqnmcts_aliasing PRIVATE RL_CORE)
    target_compile_options(probe_dqnmcts_aliasing PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(probe_dqnmcts_aliasing PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(probe_dqnmcts_aliasing)

    # ------------------- 序列专家的**代价分解**探针 (计时探针, 不进 ctest)
    # [2026-10] 为什么单开一个目标: 这台机器上同一个二进制、同一份输入的耗时能漂 5~6 倍
    #   (test_transformer 实测 0.60 s -> 3.38 s), 所以"X 比 Y 快 N 倍"必须**同一进程、
    #   同一轮**成对量出来, 并且每一轮带一条对照通道 (它的跨度就是这次读数的可信度)。
    #   本探针就是把这套口径固化成可复现的东西:
    #     [B] 专家 forward / forward+backward   [C] forward 的分量配对分解
    #     [D] backward 的分量配对分解           [E] 同一形状 fcFwd vs fcBwd
    #     [F] 容器与内核 (LN vector/Tensor/裸指针, FC 逐 token vs MM::ikjk vs 手写)
    #   运行: cmake --build <build> --target probe_seq_cost && <build>\probe_seq_cost.exe
    #   注意: 读数随机器状态变, 只比**同一轮里的比值**, 不要跨次比较绝对值。
    add_executable(probe_seq_cost
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_seq_cost_main.cpp)
    target_include_directories(probe_seq_cost PRIVATE ${SRC_DIR})
    target_link_libraries(probe_seq_cost PRIVATE RL_CORE)
    target_compile_options(probe_seq_cost PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(probe_seq_cost PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(probe_seq_cost)

        # ------------------- GEMV 三种位宽的内核级微基准 ([2026-12 R1.16] Part 17 A1)
    # 为什么：Part 16.8 已经证明"多 agent 进程里的孤立读数"不可信（同一个 gemvQ8 两轮差 30%）。
    # 这个探针不建 agent、不载权重，缓冲全用 _aligned_malloc(64) 固定地址，
    # 在同一批数据上比 fp32-1acc / fp32-4acc / fp16 / q8-4acc / q8-8acc。
    # **不进 ctest**。
    # 运行: cmake --build <build> --target probe_gemv_bits && <build>\probe_gemv_bits.exe
    add_executable(probe_gemv_bits
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_gemv_bits_main.cpp)
    target_include_directories(probe_gemv_bits PRIVATE ${SRC_DIR})
    target_link_libraries(probe_gemv_bits PRIVATE RL_CORE)
    target_compile_options(probe_gemv_bits PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(probe_gemv_bits PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(probe_gemv_bits)
# ------------------- 向量化 softmax 的 parity + 单价 ([2026-12 R1.18] Part 20 A6)
    # 为什么：Part 19.2 把一次 fp32 critic 前向（4.770 ms）拆开，注意力占 4.353 ms，
    # 而注意力里的 GEMV 只占 ~1.60 ms ⇒ 剩下 ~2.75 ms 的嫌疑是 `Softmax::f` 的
    # 标量 `std::exp`（一个专家 15 头 x 114x114 = 195k 次）。
    # 本探针并排跑「标量 libm exp」与「向量化 Cephes exp」，报数值偏差 + 倍数。
    # **不进 ctest**：它是尺子，不是回归。
    # 运行: cmake --build <build> --target probe_softmax_vec && <build>\probe_softmax_vec.exe
    add_executable(probe_softmax_vec
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_softmax_vec_main.cpp)
    target_include_directories(probe_softmax_vec PRIVATE ${SRC_DIR})
    target_link_libraries(probe_softmax_vec PRIVATE RL_CORE)
    target_compile_options(probe_softmax_vec PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(probe_softmax_vec PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(probe_softmax_vec)
# ------------------- FP16 旁挂副本的 parity 闸门 ([2026-12 R1.9] Part 14)
    # 为什么：Part 13 的 profile 显示每模拟 84%(探针)/67%(bench) 是一次前向，且那次前向
    # 是**纯带宽**（49.4 MB ÷ 4.57 ms ≈ 10.8 GB/s）。⇒ 唯一线性放大的杠杆是少读字节。
    # 本探针把权重文件按 v2 格式读出、每个 float 做 fp16 往返、写一份旁挂副本，
    # 再用两个 agent（fp32 / fp16）比**策略 argmax / 价值 / 真的 MCTS 选点**。
    # 数值上"存 fp16 + 载入转 float" == "权重就地 round-to-fp16"，所以不必先改存储层。
    # **不进 ctest**: 依赖随机局面与真实搜索, 且 --load 真实权重时要读 1.1 GB。
    # 运行: cmake --build <build> --target probe_fp16_parity
    #       <build>\probe_fp16_parity.exe --load=weights/ppomcts_agent.dat --positions=12
    add_executable(probe_fp16_parity
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_fp16_parity_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/ppomcts_agent.cpp
        ${SRC_DIR}/abagent.cpp)
    target_include_directories(probe_fp16_parity PRIVATE ${SRC_DIR})
    target_link_libraries(probe_fp16_parity PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(probe_fp16_parity PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(probe_fp16_parity PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(probe_fp16_parity)

    # ------------------- 一次 PPO+MCTS 模拟的成本分解 ([2026-12 R1.8] Part 9 第 0 项)
    # 为什么：`chinesechess/docs/llm_asm_borrow_plan_2026_12.md` Part 7 记了一个对不上的读数 ——
    # 本机 bench_ppo_sims ≈ 35 ms/模拟，而 mcts_sims_scaling.md:36-38 是 6–9 ms、
    # 带宽模型只要 0.5 ms。差 1–2 个数量级 ⇒ 在继续抠内核之前必须先钉死 35 ms 的去向。
    # 它用 **public 入口** (encodeStateFor / getLegalActionsBare / evaluateLeaf /
    # ppo.value) 把一次模拟拆成"编码 / 走法生成 / 一次前向 / 树操作"四段，
    # 再用 selectMove 在 sims=1..256 上的最小二乘斜率给出每模拟全成本。
    # **不进 ctest**: 依赖随机前缀与真实搜索, 且读数随机器状态变。
    # 运行: cmake --build <build> --target probe_sim_cost && <build>\probe_sim_cost.exe
    add_executable(probe_sim_cost
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_sim_cost_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/ppomcts_agent.cpp
        ${SRC_DIR}/abagent.cpp)
    target_include_directories(probe_sim_cost PRIVATE ${SRC_DIR})
    target_link_libraries(probe_sim_cost PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(probe_sim_cost PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(probe_sim_cost PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(probe_sim_cost)

    # ------------------- **生产口径**下的一次模拟成本分解 ([2026-12-26] 单位成本落点)
    # 为什么再写一个：上面那个 `probe_sim_cost` 量的是 **默认骨干（TB 专家, 49.4 MB/前向）
    # + b=0（叶子算 critic）** —— 那是 2026-12 之前的路径，结论"84.5% 是一次前向"只在
    # 带宽受累的 TB 前向上成立。现在所有对外读数（阶梯 / 训练 / 界面）走的都是
    # **MLP-E8 + leafHandBlend=1.0（叶子用 evaluatePositional()，不算 critic）+ c_puct=0.7
    # + CoT 档位 2**，每模拟 ~55 µs（比 TB 档便宜 ~100x）⇒ 各段占比必然完全不同
    # （44 µs/次的走法生成就能吃掉大半）。
    # 它按生产的字段值装配 agent，量 encode / 走法生成 / 叶子估值 / 策略前向 / moveForward
    # 的单价，数 azPriorCache 的 miss 率得到"每模拟几次前向"，再给出每模拟的归账表；
    # 最后校正一个口径：`--sims-a=1600` 在 CoT-2 下的**总**模拟是 2000。
    # **不进 ctest**（同 probe_sim_cost：依赖随机前缀与真实搜索，读数随机器状态变）。
    # 运行: cmake --build <build> --target probe_sim_cost_prod && <build>\probe_sim_cost_prod.exe
    add_executable(probe_sim_cost_prod
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_sim_cost_prod_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/gamedb.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/ppomcts_agent.cpp
        ${SRC_DIR}/abagent.cpp)
    target_include_directories(probe_sim_cost_prod PRIVATE ${SRC_DIR})
    target_link_libraries(probe_sim_cost_prod PRIVATE
        RL_CORE
        Qt${QT_VERSION_MAJOR}::Core
        Qt${QT_VERSION_MAJOR}::Sql)
    target_compile_options(probe_sim_cost_prod PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(probe_sim_cost_prod PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(probe_sim_cost_prod)

    # ------------------- TB 骨干前向/反向的真实耗时 ([2026-11] P1/P2 验证)
    # 为什么：suggestions §3.2 的 GPU 估计用了 "bwd≈2×fwd" 的粗因子；这个探针在
    # **真实 PPO(TbExperts)** 上量 actor/critic 的前向与反向，并与同进程的
    # learnFromReplay(64,1) 对照 —— 把"更新被 GEMM 卡住多少"变成读数。
    # 运行: cmake --build <build> --target probe_tb_fwd_bwd && <build>\probe_tb_fwd_bwd.exe
    add_executable(probe_tb_fwd_bwd
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_tb_fwd_bwd_main.cpp)
    target_include_directories(probe_tb_fwd_bwd PRIVATE ${SRC_DIR})
    target_link_libraries(probe_tb_fwd_bwd PRIVATE RL_CORE)
    target_compile_options(probe_tb_fwd_bwd PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(probe_tb_fwd_bwd PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(probe_tb_fwd_bwd)

    # [2026-12] TB 专家的**分段**耗时（MHA / FFN up / FFN down / 两次 LN）——
    # `probe_tb_fwd_bwd` 只到"整层前向 vs 整层反向"，分段才能回答"30 ms 花在哪一段"。
    # 运行: cmake --build <build> --target probe_tb_segments && <build>\probe_tb_segments.exe
    add_executable(probe_tb_segments
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_tb_segments_main.cpp)
    target_include_directories(probe_tb_segments PRIVATE ${SRC_DIR})
    target_link_libraries(probe_tb_segments PRIVATE RL_CORE)
    target_compile_options(probe_tb_segments PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(probe_tb_segments PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(probe_tb_segments)

    # ------------------- FP16 权重存储的收益与代价 ([2026-11] P1' 验证)
    # [1] fp32 vs fp16 存储的 GEMV 带宽（AVX2+F16C）  [2] 量化漂移  [3] 权重文件读取速率
    # 运行: cmake --build <build> --target probe_fp16 && <build>\probe_fp16.exe（在仓库根目录跑，找 weights/）
    add_executable(probe_fp16
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_fp16_main.cpp)
    target_include_directories(probe_fp16 PRIVATE ${SRC_DIR})
    target_link_libraries(probe_fp16 PRIVATE RL_CORE)
    target_compile_options(probe_fp16 PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(probe_fp16 PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(probe_fp16)

    # ------------------- FC 层全设备训练步 ([2026-11] P1 最小可验证单元)
    # forward(gemm_batch) -> dW 设备端 -> dX(gemm_batch_x) -> RMSProp(设备侧)，
    # 与 CPU 参考逐步对照（Y/dX/W），并量两端耗时。
    # 运行: cmake --build <build> --target probe_gpu_train_step && <build>\probe_gpu_train_step.exe
    add_executable(probe_gpu_train_step
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_gpu_train_step_main.cpp)
    target_include_directories(probe_gpu_train_step PRIVATE ${SRC_DIR})
    target_link_libraries(probe_gpu_train_step PRIVATE RL_CORE)
    target_compile_options(probe_gpu_train_step PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(probe_gpu_train_step PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(probe_gpu_train_step)

    # ------------------- 两层 + tanh 的全设备训练步 ([2026-11] P1 层链接线)
    # FFN 链 1710->360->1710：前向/反向/激活/优化器全在设备侧跑，与 CPU 参考逐步对照。
    # 运行: cmake --build <build> --target probe_gpu_mlp_chain && <build>\probe_gpu_mlp_chain.exe
    add_executable(probe_gpu_mlp_chain
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_gpu_mlp_chain_main.cpp)
    target_include_directories(probe_gpu_mlp_chain PRIVATE ${SRC_DIR})
    target_link_libraries(probe_gpu_mlp_chain PRIVATE RL_CORE)
    target_compile_options(probe_gpu_mlp_chain PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(probe_gpu_mlp_chain PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(probe_gpu_mlp_chain)

    # ------------------- 设备侧 softmax 前/反向 ([2026-11] P1 层链接线)
    # actor 头的 Layer<Softmax>(64->8100)：与 RL::Softmax::f / jacobian_transpose_mul 对照。
    # 运行: cmake --build <build> --target probe_gpu_softmax && <build>\probe_gpu_softmax.exe
    add_executable(probe_gpu_softmax
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_gpu_softmax_main.cpp)
    target_include_directories(probe_gpu_softmax PRIVATE ${SRC_DIR})
    target_link_libraries(probe_gpu_softmax PRIVATE RL_CORE)
    target_compile_options(probe_gpu_softmax PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(probe_gpu_softmax PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(probe_gpu_softmax)

    # ------------------- 设备常驻链（零主机往返）([2026-11] P1)
    # FFN 1710->360->1710：GpuAct 常驻 + gemm_batch_acc/_t_acc/_x_acc + tanh_act + RMSProp。
    # 运行: cmake --build <build> --target probe_gpu_chain_dev && <build>\probe_gpu_chain_dev.exe
    add_executable(probe_gpu_chain_dev
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_gpu_chain_dev_main.cpp)
    target_include_directories(probe_gpu_chain_dev PRIVATE ${SRC_DIR})
    target_link_libraries(probe_gpu_chain_dev PRIVATE RL_CORE)
    target_compile_options(probe_gpu_chain_dev PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(probe_gpu_chain_dev PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(probe_gpu_chain_dev)

    # ------------------- 设备侧 TanhNorm<Sigmoid> ([2026-11] P1 高频小层)
    # 对照生产层 TanhNorm<Sigmoid> 的 forward/backward（含 g.w / g.b）。
    # 运行: cmake --build <build> --target probe_gpu_tanhnorm && <build>\probe_gpu_tanhnorm.exe
    add_executable(probe_gpu_tanhnorm
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_gpu_tanhnorm_main.cpp)
    target_include_directories(probe_gpu_tanhnorm PRIVATE ${SRC_DIR})
    target_link_libraries(probe_gpu_tanhnorm PRIVATE RL_CORE)
    target_compile_options(probe_gpu_tanhnorm PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(probe_gpu_tanhnorm PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(probe_gpu_tanhnorm)

    # ------------------- 设备侧多头注意力 ([2026-11] P1 attention 块)
    # 对照生产层 MultiHeadAttention<15,true>（d_model=1710 = 15 头 × 114）的 forward/backward。
    # 运行: cmake --build <build> --target probe_gpu_attention && <build>\probe_gpu_attention.exe
    add_executable(probe_gpu_attention
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_gpu_attention_main.cpp)
    target_include_directories(probe_gpu_attention PRIVATE ${SRC_DIR})
    target_link_libraries(probe_gpu_attention PRIVATE RL_CORE)
    target_compile_options(probe_gpu_attention PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(probe_gpu_attention PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(probe_gpu_attention)

    # ------------------- 设备侧 MoE 路由 / gather-scatter ([2026-11] P1 MoE 块)
    # 对照生产层 SparseMoE<Layer<Linear>,4,1>：gate softmax、top-1 路由、按专家 gather 成子批、
    # 门控反向与负载统计（COUNT = usageBatch）。
    # 运行: cmake --build <build> --target probe_gpu_moe && <build>\probe_gpu_moe.exe
    add_executable(probe_gpu_moe
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_gpu_moe_main.cpp)
    target_include_directories(probe_gpu_moe PRIVATE ${SRC_DIR})
    target_link_libraries(probe_gpu_moe PRIVATE RL_CORE)
    target_compile_options(probe_gpu_moe PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(probe_gpu_moe PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(probe_gpu_moe)

    # ------------------- Optimize::RMSProp 的逐位对拍 + 计时 (台账 G36, 秒级)
    # 定位结果: trainStep 的 97.6% 是优化器 (6941/7114 ms), 因为 RMSProp 的内层循环
    # 用 `Tensor::operator[]`(→ 非内联 flat(), 每元素 6 次函数调用) 访问 w/v/g。
    # 修这个热点必须**逐位不变** ⇒ 本探针先 golden 再 check。
    # 运行: cmake --build <build> --target probe_rmsprop_exact
    #       <build>\probe_rmsprop_exact.exe golden   (改之前)
    #       <build>\probe_rmsprop_exact.exe check    (改之后)
    add_executable(probe_rmsprop_exact
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_rmsprop_exact_main.cpp)
    target_include_directories(probe_rmsprop_exact PRIVATE ${SRC_DIR})
    target_link_libraries(probe_rmsprop_exact PRIVATE RL_CORE)
    target_compile_options(probe_rmsprop_exact PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(probe_rmsprop_exact PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(probe_rmsprop_exact)

    # ------------------- PPO::trainStep 的单步成本拆分 (台账 G36, 秒级)
    # 背景: test_ppomcts 节 6 量到 trainStep = 7207 ms/步, 而前向只占 60 ms、
    # 优化器 234 ms ⇒ 反向 ≈6.9 s (前向的 115 倍)。本探针逐段计时
    # (actor/critic 的 forward / backward / applyGradients / 整步), 用来判断
    # 慢在"网络参数多"还是"某个内核退化成标量"。
    # 运行: cmake --build <build> --target probe_ppo_trainstep_split
    #       <build>\probe_ppo_trainstep_split.exe [iters]
    add_executable(probe_ppo_trainstep_split
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_ppo_trainstep_split_main.cpp
        ${SRC_DIR}/chess.cpp
        ${SRC_DIR}/pos.cpp
        ${SRC_DIR}/stone.cpp
        ${SRC_DIR}/ppomcts_agent.cpp
        ${SRC_DIR}/abagent.cpp
        ${SRC_DIR}/sacazmoetbagent.cpp
        ${SRC_DIR}/sacazmoemlpagent.cpp
        ${SRC_DIR}/sacazagent.cpp
        ${SRC_DIR}/sacazlegacyagent.cpp)
    target_include_directories(probe_ppo_trainstep_split PRIVATE ${SRC_DIR})
    target_link_libraries(probe_ppo_trainstep_split PRIVATE RL_CORE)
    target_compile_options(probe_ppo_trainstep_split PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(probe_ppo_trainstep_split PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(probe_ppo_trainstep_split)

    # ------------------- 设备侧完整 TransformerBlock 专家 ([2026-11] P1 TB 块)    # 对照生产层 TransformerBlock<15,360,true>：LN1→MHA→残差→LN2→FFN(GeLU)→残差 的前向与反向。
    # 运行: cmake --build <build> --target probe_gpu_tb && <build>\probe_gpu_tb.exe
    add_executable(probe_gpu_tb
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_gpu_tb_main.cpp)
    target_include_directories(probe_gpu_tb PRIVATE ${SRC_DIR})
    target_link_libraries(probe_gpu_tb PRIVATE RL_CORE)
    target_compile_options(probe_gpu_tb PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(probe_gpu_tb PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(probe_gpu_tb)

    # ------------------- 设备侧层链调度器（DeviceMLP）([2026-11] P1 接线)
    # 对照生产 Layer 链：PPO actor 头（Tanh→Softmax）与混合激活链，含 2 步 RMSProp。
    # 运行: cmake --build <build> --target probe_gpu_mlp_net && <build>\probe_gpu_mlp_net.exe
    add_executable(probe_gpu_mlp_net
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_gpu_mlp_net_main.cpp)
    target_include_directories(probe_gpu_mlp_net PRIVATE ${SRC_DIR})
    target_link_libraries(probe_gpu_mlp_net PRIVATE RL_CORE)
    target_compile_options(probe_gpu_mlp_net PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(probe_gpu_mlp_net PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(probe_gpu_mlp_net)

    # ------------------- 设备侧复合层：MoE(4 路 TB<15,360> 专家) ([2026-11] P1 复合层)
    # 对照生产层 SparseMoE<TransformerBlock<15,360,true>,4,1>：路由 + 专家前/反向 + 门控梯度。
    # 运行: cmake --build <build> --target probe_gpu_moe_tb && <build>\probe_gpu_moe_tb.exe
    add_executable(probe_gpu_moe_tb
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_gpu_moe_tb_main.cpp)
    target_include_directories(probe_gpu_moe_tb PRIVATE ${SRC_DIR})
    target_link_libraries(probe_gpu_moe_tb PRIVATE RL_CORE)
    target_compile_options(probe_gpu_moe_tb PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(probe_gpu_moe_tb PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(probe_gpu_moe_tb)

    # ------------------- 诊断：生产层 TB 的 forward 是否纯函数 ([2026-11] 状态污染排查)
    # 运行: cmake --build <build> --target probe_tb_state && <build>\probe_tb_state.exe
    add_executable(probe_tb_state
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_tb_state_main.cpp)
    target_include_directories(probe_tb_state PRIVATE ${SRC_DIR})
    target_link_libraries(probe_tb_state PRIVATE RL_CORE)
    target_compile_options(probe_tb_state PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(probe_tb_state PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(probe_tb_state)

    # ------------------- 隔离验证：三个"按列对批次求和"的核 ([2026-11] 问题定位)
    # gemm_batch_t_acc / col_sum / LayerNorm 的 γ/β 梯度；整数输入 ⇒ 必须逐位相同。
    # 运行: cmake --build <build> --target probe_sum_kernels && <build>\probe_sum_kernels.exe
    add_executable(probe_sum_kernels
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_sum_kernels_main.cpp)
    target_include_directories(probe_sum_kernels PRIVATE ${SRC_DIR})
    target_link_libraries(probe_sum_kernels PRIVATE RL_CORE)
    target_compile_options(probe_sum_kernels PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(probe_sum_kernels PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(probe_sum_kernels)

    # ------------------- PPO actor/critic 头（整条链）设备版 ([2026-11] P1 组合)
    # MoE(4×TB<15,360>) → Tanh Linear(1710→64) → Softmax(64→8100) / Linear(64→1)。
    # 运行: cmake --build <build> --target probe_gpu_ppo_head && <build>\probe_gpu_ppo_head.exe
    add_executable(probe_gpu_ppo_head
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_gpu_ppo_head_main.cpp)
    target_include_directories(probe_gpu_ppo_head PRIVATE ${SRC_DIR})
    target_link_libraries(probe_gpu_ppo_head PRIVATE RL_CORE)
    target_compile_options(probe_gpu_ppo_head PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(probe_gpu_ppo_head PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(probe_gpu_ppo_head)

    # ------------------- PPO 训练的 A/B 验收：CPU 逐样本 vs GPU 整批
    # 同数据同优化器（Net::RMSPropMode），比较梯度与多步权重漂移，并报加速比。
    # 运行: cmake --build <build> --target probe_gpu_learn_ab && <build>\probe_gpu_learn_ab.exe
    add_executable(probe_gpu_learn_ab
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_gpu_learn_ab_main.cpp)
    target_include_directories(probe_gpu_learn_ab PRIVATE ${SRC_DIR})
    target_link_libraries(probe_gpu_learn_ab PRIVATE RL_CORE)
    target_compile_options(probe_gpu_learn_ab PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(probe_gpu_learn_ab PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(probe_gpu_learn_ab)

    # ------------------- Tensor 构造的**堆分配次数**探针 ([2026-10] P3 验收 1)
    # 口径: 只数次数, 不数时间 (次数是结构事实, 跨机器可比; 计时口径见方案 §5.1)。
    # 实现: MSVC 的 `_CrtSetAllocHook` 钩住 CRT 堆 ⇒ `::operator new`(shape/sizes) 与
    #   `_aligned_malloc`(数据缓冲) 都在数内, **不需要往 src/rl 里塞计数器**。
    # ⚠ 钩子只在 Debug CRT 里存在 ⇒ 本目标要在 **Debug 构建目录**里跑:
    #     cmake -S . -B build/p3dbg -G Ninja -DCMAKE_PREFIX_PATH=C:/Qt/6.9.2/msvc2022_64 \
    #           -DCMAKE_BUILD_TYPE=Debug
    #     cmake --build build/p3dbg --target probe_alloc && build/p3dbg/probe_alloc.exe
    #   Release 下本探针会响亮 exit 2 (而不是打印一堆 0)。
    add_executable(probe_alloc
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_alloc_main.cpp)
    target_include_directories(probe_alloc PRIVATE ${SRC_DIR})
    target_link_libraries(probe_alloc PRIVATE RL_CORE)
    target_compile_options(probe_alloc PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(probe_alloc PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(probe_alloc)

    # ------------------- 注意力「矩阵化」的只读可行性探针 ([2026-10] P6-前哨)
    # 方案 Part 8 第 1 条: "注意力矩阵化的加速比未测" —— 本探针回答它。
    # 把 seq 专家的标量 attnFwd/attnBwd 与"每头连续 (T×dk) + MM::"两实现**配对**对测
    # (同进程/同轮/多轮中位数/带对照通道, 口径见方案 §5.1), 并报数值差。
    # 运行: cmake --build <build> --target probe_attn_matrix && <build>\probe_attn_matrix.exe
    add_executable(probe_attn_matrix
        ${CMAKE_CURRENT_SOURCE_DIR}/test/probe_attn_matrix_main.cpp)
    target_include_directories(probe_attn_matrix PRIVATE ${SRC_DIR})
    target_link_libraries(probe_attn_matrix PRIVATE RL_CORE)
    target_compile_options(probe_attn_matrix PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
    set_target_properties(probe_attn_matrix PROPERTIES
        AUTOMOC OFF
        AUTOUIC OFF
        AUTORCC OFF)
    chess_add_header_deps(probe_attn_matrix)

    # 想用 AddressSanitizer 查这类问题 (arena 里"agent 返回非法走法"/堆损坏),
    # 必须**整个构建**都带 /fsanitize=address —— 只给一个目标加会在链接时报
    # LNK2038 (annotate_string/annotate_vector 不匹配, RL_CORE 没带 ASan)。
    # 可行的做法是单独开一个构建目录:
    #
    #   cmake -S . -B build/asan -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo ^
    #         -DCMAKE_PREFIX_PATH=C:/Qt/6.9.2/msvc2022_64 ^
    #         -DCMAKE_CXX_FLAGS="/fsanitize=address /Zi" ^
    #         -DCMAKE_EXE_LINKER_FLAGS="/fsanitize=address"
    #   cmake --build build/asan --target <目标>
    #
    # 运行前把 clang_rt.asan_dynamic-x86_64.dll 所在目录加进 PATH
    # (VC\Tools\MSVC\<ver>\bin\Hostx64\x64), 并设 ASAN_OPTIONS=detect_leaks=0
    # (Qt 自己的分配会被报成泄漏)。
endif()

# ===========================================================================
# [2026-12 S7] 中国象棋接入共用层 lcommon (算法/搜索与规则分家的第一刀)
# ===========================================================================
#  这里只做两件事:
#    1. 把 rlcore 作为子目录编进来 (它自带 CMake, 关掉它自己的测试避免与主工程
#       ctest 重名);
#    2. 编 src/xiangqi_env.cpp —— Chess 的 IGameEnv 适配器 —— 并用
#       	est_xiangqi_env 证明 rlcore 的 PUCT 与训练器**不认识中国象棋的任何类型**
#       也能把它下完 (183 维状态 / 8100 双射动作 / 44 个开局着法)。
#  ⚠ 本轮**没有**替换主工程 PPO 的内部算法 (那要动 ppomcts_agent.cpp 的搜索/训练
#    内核, 并用 41 个 ctest 基线兜底) —— 这一步只把"环境层"接通。
# ===========================================================================
set(RLCORE_BUILD_TESTS OFF CACHE BOOL "由主工程关闭 rlcore 自己的测试")
# [2026-12 T3] rlcore 的 OpenCL 设备后端跟本工程的 CHESS_ENABLE_OPENCL 同步:
# 关掉任何一个都不编设备内核 (to(GPU) 直报不可用, 主机路径不受影响)。
set(RLCORE_ENABLE_OPENCL ${CHESS_ENABLE_OPENCL} CACHE BOOL "由主工程同步的 rlcore OpenCL 开关" FORCE)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../rlcore ${CMAKE_CURRENT_BINARY_DIR}/rlcore)

# RL_CORE 现在要用 rlcore 的设备后端 (gpu/ 已迁走) 与 rl/gpu/*.hpp 的兼容 shim
target_link_libraries(RL_CORE PUBLIC rlcore)

add_library(XIANGQI_ENV STATIC ${SRC_DIR}/xiangqi_env.cpp)
target_link_libraries(XIANGQI_ENV PUBLIC CHESS_CORE rlcore)

add_executable(test_xiangqi_env ${CMAKE_CURRENT_SOURCE_DIR}/test/test_xiangqi_env_main.cpp)
target_link_libraries(test_xiangqi_env PRIVATE XIANGQI_ENV)
target_include_directories(test_xiangqi_env PRIVATE ${SRC_DIR})
# 缺这一行 ninja 就不跟踪头文件
chess_add_header_deps(test_xiangqi_env)
add_test(NAME test_xiangqi_env COMMAND test_xiangqi_env)

# --- [2026-12] DQN+MCTS 的棋力锚定 (配对 + Wilson/Elo; 同二进制可切 legacy 叶值) ---
add_executable(bench_dqnmcts_vs_ab ${CMAKE_CURRENT_SOURCE_DIR}/test/bench_dqnmcts_vs_ab_main.cpp)
target_include_directories(bench_dqnmcts_vs_ab PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../intlchess/src)   # 复用 intl_stats.h 的 Wilson/Elo/LOS 口径
target_link_libraries(bench_dqnmcts_vs_ab PRIVATE CHESS_CORE)
# [2026-12] 缺这一行 ninja 不跟踪头文件 ⇒ 改了 rl/*.hpp 也不重编（台账 G18）
chess_add_header_deps(bench_dqnmcts_vs_ab)