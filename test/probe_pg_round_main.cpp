/*
 * probe_pg_round_main.cpp — "后台训练一轮到底有没有改动 PG 权重" (2026-11)
 * ============================================================================
 * 起因: `test_match` 的 [2.7k] 有两条正对照一直是红的 ("训练模式下后台训练确实会把
 * 新权重同步回主 agent")。上一轮加了四态读数之后排除了三个嫌疑, 只剩一个方向:
 *
 *     种子写盘成功 (96 轮) -> 训练并写回 (95 轮) -> **但权重没有变化**。
 *
 * 于是问题变成一句话: `PGEagent::train(1 局, 40 手)` 到底改不改权重? 后台那一轮的
 * 参数是 `setBackgroundTrainRound(1, 40, ...)`, 也就是 1 局 / 每局最多 40 手。
 *
 * 为什么单独一个探针: 后台训练那一整条链路 (线程 + 闸门 + 临时权重 + 克隆) 跑一次
 * 要几十秒到几分钟, 而这个问题只取决于 `train()` 本身。探针秒级, 且能把
 * "轮次太小" 与 "train 里根本没更新" 分开:
 *   1. train(1, 40)  —— 与后台那一轮完全相同的参数
 *   2. train(1, 120) —— 只加手数
 *   3. train(4, 40)  —— 只加局数
 * 三次各自比较"训练前后权重文件的字节内容"。任何一次变了就说明链路是通的,
 * 全都不变就说明 `train()` 在这个规模下不产生更新 (那才是真病灶)。
 *
 * 用法: probe_pg_round   (无参数; 全部没变化时以非 0 退出码报告)
 */
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "chess.h"
#include "pgagent.h"
#include "rl/util.hpp"

namespace {

int g_fail = 0;

void CHECK(bool ok, const char *what)
{
    if (ok) {
        std::printf("  [ok]   %s\n", what);
    } else {
        g_fail++;
        std::printf("  [FAIL] %s\n", what);
    }
}

std::string readBytes(const std::string &path)
{
    std::FILE *f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        return std::string();
    }
    std::string out;
    char buf[65536];
    std::size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) {
        out.append(buf, n);
    }
    std::fclose(f);
    return out;
}

/* 跑一种规模, 返回 "训练前后字节是否不同" 与文件大小 */
bool runOnce(int episodes, int maxMoves, float truncScale, const char *tag, std::size_t &sizeOut)
{
    const std::string w0 = std::string("weights/_probe_pg_") + tag + "_a.dat";
    const std::string w1 = std::string("weights/_probe_pg_") + tag + "_b.dat";
    Chess env;
    env.reset();
    PGEagent ag(env, 64, 0.9f, 0.01f, 1.0f);
    ag.truncationRewardScale = truncScale;   /* 0 = 改动前的口径 (逐位不变) */
    RL::Random::setSeed(20260101u);
    if (!ag.savePolicy(w0)) {
        std::printf("     [%s] 训练前快照写盘失败\n", tag);
        return false;
    }
    const std::string b0 = readBytes(w0);
    ag.train(episodes, maxMoves, true, false);
    if (!ag.savePolicy(w1)) {
        std::printf("     [%s] 训练后快照写盘失败\n", tag);
        return false;
    }
    const std::string b1 = readBytes(w1);
    sizeOut = b0.size();
    const bool changed = (!b0.empty() && b0 != b1);
    std::printf("     [%s] episodes=%d maxMoves=%d truncScale=%g: %zu 字节, 训练后%s "
                "(lastTrainLoss=%g)\n",
                tag, episodes, maxMoves, (double)truncScale, b0.size(),
                changed ? "**变了**" : "**逐字节相同**",
                (double)ag.getLastTrainLoss());
    std::remove(w0.c_str());
    std::remove(w1.c_str());
    return changed;
}

} // namespace

int main()
{
    setvbuf(stdout, NULL, _IONBF, 0);
    std::printf("probe_pg_round — 后台训练一轮 (1 局 x 40 手) 到底改不改 PG 权重\n");

    std::size_t sz = 0;
    /* 前三行是**改动前的口径** (truncScale=0): 应当逐字节相同 → 复现那条红。 */
    const bool c1 = runOnce(1, 40, 0.0f, "bg-legacy", sz);
    const bool c2 = runOnce(1, 120, 0.0f, "plies-legacy", sz);
    const bool c3 = runOnce(4, 40, 0.0f, "eps-legacy", sz);
    /* 后两行是**修好之后**的口径: 应当真的改动权重。 */
    const bool f1 = runOnce(1, 40, 0.5f, "bg-fixed", sz);
    const bool f2 = runOnce(4, 40, 0.5f, "eps-fixed", sz);
    std::printf("\n【对照】legacy(0) 三行应全为 逐字节相同; fixed(0.5) 两行应全为 变了\n");

    std::printf("\n【判读】\n");
    if (c1) {
        std::printf("  1 局 40 手**会**改权重 ⇒ 后台链路本该能看到变化; 那两条红的问题\n"
                    "  在别的环节 (同步回写 / 测试的读取时序)。\n");
    } else if (c2 || c3) {
        std::printf("  1 局 40 手不改, 但更大的规模会改 ⇒ **轮次太小**: 一步梯度更新\n"
                    "  都没有发生 (REINFORCE 需要足够多的样本/回合)。\n"
                    "  修法: 测试把一轮的手数或局数调大 (这是**测试前提**的事, 不是\n"
                    "  生产缺陷 —— 生产用的是 BG_TRAIN_MAX_MOVES=60 / 1 局)。\n");
    } else {
        std::printf("  三种规模都不改权重 ⇒ `PGEagent::train()` 在这个进程里没有产生\n"
                    "  任何更新。这是**生产缺陷**, 要进 train() 里查 (梯度/优化器/把关条件)。\n");
    }
    std::printf("\n【判读】\n");
    if (!c1 && !c2 && !c3) {
        std::printf("  改动前的口径: 三种规模**全都不改权重** ⇒ 复现了 test_match 那两条红\\n"
                    "  (截断奖励全 0 ⇒ 折扣回报全 0 ⇒ 优势全 0 ⇒ 梯度 0)。\\n");
    } else {
        std::printf("  改动前的口径竟然会改权重 → 与 test_match 的红项不符, 需重查。\\n");
    }
    if (f1 && f2) {
        std::printf("  修好之后 (truncationRewardScale=0.5): **两种规模都改权重** ✓\\n");
    } else {
        std::printf("  修好之后仍然不改权重 → 修法没打中 (要看 reinforce1 的优势是否还有方差)。\\n");
    }
    CHECK(!c1 && !c2 && !c3, "改动前的口径三种规模都不改权重 (复现根因)");
    CHECK(f1 && f2, "开 truncationRewardScale 后真的改权重 (修法有效)");
    return (g_fail == 0) ? 0 : 1;
}
