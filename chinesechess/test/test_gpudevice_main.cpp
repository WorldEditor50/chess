#include <cstdio>
#include <string>

#include "rl/gpudevice.hpp"

/*
   ================================================================
   [2026-11 Q6] 设备探测的契约测试
   ================================================================
   这一条**不是**"这台机器有没有 GPU"的断言 (那样它会在两种机器上分别红/绿,
   而 CI 机器与开发机不同就是噪声)。它钉的是**API 契约**:
     1. `deviceAvailable()` 与 `deviceSummary()` 必须一致 ——
        available ⇔ summary 以 "有: " 开头, 否则以 "无: " 开头;
     2. 两种情况下 summary 都**非空**且能打印 (面板/日志直接用它, 空字符串等于没有读数);
     3. 第二次调用不改变结论 (探测进程内缓存一次; 这条防的是"每次调用都重新初始化").
   另外把结论本身打印出来 —— 它是"这批训练读数属于哪套口径"的第一行证据 (见 Q5)。
   ================================================================ */

namespace {

int g_fail = 0;
int g_checks = 0;

void check(bool cond, const char *what)
{
    g_checks++;
    if (!cond) {
        g_fail++;
        std::printf("  [FAIL] %s\n", what);
    }
}

} // namespace

int main()
{
    std::printf("=== Q6 设备探测契约 ===\n");

    const bool a1 = RL::gpu::deviceAvailable();
    const std::string s1 = RL::gpu::deviceSummary();

    std::printf("  结论      : %s\n", a1 ? "有可用 GPU" : "无可用 GPU (走 CPU)");
    std::printf("  摘要      : %s\n", s1.c_str());

    check(!s1.empty(), "deviceSummary() 非空");
    /* 前缀判定用 rfind(prefix, 0) == 0 —— **不要**用 compare(0, N, ...) 数 N:
       中文字符在 UTF-8 里是 3 字节, 手数的 N 会差一两个字节, 而那种错在自己的
       测试里报出来会像"探测坏了"(第一版就踩了: "有: " 是 5 字节, 我写了 6)。 */
    const auto startsWith = [](const std::string &s, const char *prefix) {
        return s.rfind(prefix, 0) == 0;
    };
    const bool saysYes = startsWith(s1, "有:");
    const bool saysNo  = startsWith(s1, "无:");
    check(saysYes != saysNo, "deviceSummary() 以 \"有:\"/\"无:\" 开头 (可判读)");
    check(a1 == saysYes, "available 与 summary 前缀一致 (有设备 ⇔ \"有:\")");

    /* 第二次调用: 结论不变 (进程内缓存) */
    const bool a2 = RL::gpu::deviceAvailable();
    const std::string s2 = RL::gpu::deviceSummary();
    check(a2 == a1, "重复调用 deviceAvailable() 结论不变");
    check(s2 == s1, "重复调用 deviceSummary() 逐字相同");

    /*
       与 `RL::PPO` 的开关口径对齐: 探测结论只是**输入**之一,
       `CHESS_GPU_TRAIN=0` 永远能盖掉它 (见 ppomcts_agent.cpp 的构造函数)。
       这里只断言"环境变量可读", 真正的三路优先级在 train_ppo 的读数里验证。
    */
    const char *env = std::getenv("CHESS_GPU_TRAIN");
    std::printf("  CHESS_GPU_TRAIN: %s\n", env == nullptr ? "(未设 ⇒ 用探测结论)" : env);

    std::printf("%s: %d 项断言 / %d 失败\n", (g_fail == 0) ? "PASS" : "FAIL", g_checks, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
