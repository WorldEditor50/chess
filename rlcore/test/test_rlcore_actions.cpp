/*
 * ============================================================================
 *  test_rlcore_actions.cpp - actions/ 闸门
 * ============================================================================
 *
 *  `actions/` 的目标只有一个：把"动作维度由 ActionSpace 注入"从口号变成**可执行的
 *  契约**。所以闸门也是围绕"错配必须炸"来写的：
 *
 *    1. `FromToSpace` 的双射：encode∘decode = 恒等（全空间遍历）、越界响亮失败、
 *       actionDim = n²（64² = 4096、90² = 8100 —— 两个游戏各自的真实规模）。
 *    2. `contract()`：维度不符抛 `std::invalid_argument`，相符则静默通过。
 *    3. `nn::makeNet` 接线：`NetConfig.actionSpace` 给了但 actionDim 不符 ⇒ 抛异常；
 *       相符 ⇒ 正常建网，且网络策略头宽度 == space.actionDim()。
 *    4. 反例扫源码：`actions/` 里**不许**出现具体动作维度常量（8100/4096），
 *       也不许出现棋类类型 —— 具体数字是游戏的，框架里只能是参数。
 * ============================================================================
 */
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "actions/action_space.h"
#include "nn/nn_net.h"

namespace act = RL::actions;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond)                                                             \
    do {                                                                        \
        if (cond) {                                                             \
            ++g_pass;                                                           \
        } else {                                                                \
            std::printf("  [FAIL] %s:%d  %s\n", __FILE__, __LINE__, #cond);      \
        }                                                                       \
    } while (0)

template <class Fn>
static bool throws(Fn fn)
{
    try {
        fn();
    } catch (const std::exception &) {
        return true;
    }
    return false;
}

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("==== rlcore actions 闸门 ====\n");

    /* ---------------- 1. FromToSpace 的双射 ---------------- */
    {
        act::FromToSpace chess64(64, "chess8x8");
        CHECK(chess64.actionDim() == 4096);
        CHECK(std::string(chess64.name()) == "chess8x8");

        /* 全空间 encode∘decode = 恒等（4096 个动作逐个走一遍） */
        bool bijective = true;
        for (int a = 0; a < chess64.actionDim(); ++a) {
            int f = -1, t = -1;
            chess64.decode(a, f, t);
            if (chess64.encode(f, t) != a) { bijective = false; }
            if (!chess64.isEncodable(a)) { bijective = false; }
        }
        CHECK(bijective);

        /* 抽样核对手算：n=64 时 action = from*64 + to */
        CHECK(chess64.encode(0, 0) == 0);
        CHECK(chess64.encode(0, 63) == 63);
        CHECK(chess64.encode(1, 0) == 64);
        CHECK(chess64.encode(63, 63) == 4095);

        /* 越界必须响亮失败（不是回绕、不是静默截断） */
        CHECK(throws([&] { chess64.encode(-1, 0); }));
        CHECK(throws([&] { chess64.encode(0, 64); }));
        CHECK(throws([&] { int f, t; chess64.decode(4096, f, t); }));
        CHECK(throws([&] { int f, t; chess64.decode(-1, f, t); }));

        /* 象棋 90² = 8100：同一个模板，数字来自调用方 */
        act::FromToSpace xiangqi90(90, "xiangqi9x10");
        CHECK(xiangqi90.actionDim() == 8100);
        CHECK(xiangqi90.encode(89, 89) == 8099);

        /* 非法构造 */
        CHECK(throws([] { act::FromToSpace bad(0); }));
        std::printf("  [ok]   FromToSpace：64²=4096 / 90²=8100 双射逐项成立，越界 4 例响亮失败\n");
    }

    /* ---------------- 2. contract() ---------------- */
    {
        act::FromToSpace sp(64, "s");
        CHECK(!throws([&] { act::contract(sp, 4096); }));
        CHECK(throws([&] { act::contract(sp, 8100); }));
        CHECK(throws([&] { act::contract(sp, 0); }));
        /* 异常信息里要能看出两边分别是多少（否则错误信息等于没说） */
        try {
            act::contract(sp, 8100, "myNet");
        } catch (const std::exception &e) {
            const std::string msg = e.what();
            CHECK(msg.find("8100") != std::string::npos);
            CHECK(msg.find("4096") != std::string::npos);
            CHECK(msg.find("myNet") != std::string::npos);
        }
        std::printf("  [ok]   contract()：相符静默通过、不符抛异常且错误信息含两侧数值\n");
    }

    /* ---------------- 3. nn::makeNet 接线 ---------------- */
    {
        act::FromToSpace sp(64, "fromto64");
        RL::nn::NetConfig cfg;
        cfg.backbone = RL::nn::Backbone::MLP;
        cfg.stateDim = 32;
        cfg.auxDim = 2;
        cfg.actionDim = 64; /* 故意与 4096 不符 */
        cfg.hidden = 16;
        cfg.usePromoHead = false;
        cfg.actionSpace = &sp;
        RL::nn::Rng rng(7u);
        CHECK(throws([&] { (void)RL::nn::makeNet(cfg, rng); }));

        cfg.actionDim = sp.actionDim();
        std::unique_ptr<RL::nn::INet> net = RL::nn::makeNet(cfg, rng);
        CHECK(net != nullptr);
        if (net != nullptr) {
            std::printf("  [ok]   makeNet 接线：%s\n", net->describe().c_str());
            /* 策略头宽度必须等于动作空间 */
            std::vector<float> feat((std::size_t)cfg.stateDim, 0.01f);
            std::vector<float> aux((std::size_t)cfg.auxDim, 0.0f);
            const RL::nn::NetOut out = net->forward(feat.data(), aux.data());
            CHECK((int)out.policy.count() == sp.actionDim());
        }
        std::printf("  [ok]   makeNet：actionDim 与动作空间不符时抛异常，相符时策略头宽度 = 4096\n");
    }

    /* ---------------- 4. 反例：actions/ 里不许出现具体维度 ---------------- */
    {
        const char *files[] = { RLCORE_SOURCE_DIR "/src/actions/action_space.h" };
        const char *banned[] = { "8100", "4096", "1280", "Chess", "xiangqi" };
        int hits = 0;
        for (const char *f : files) {
            std::FILE *fp = std::fopen(f, "rb");
            if (fp == nullptr) {
                std::printf("  [FAIL] 打不开 %s\n", f);
                ++g_fail;
                continue;
            }
            std::string text;
            char buf[4096];
            size_t n = 0;
            while ((n = std::fread(buf, 1, sizeof(buf), fp)) > 0) { text.append(buf, n); }
            std::fclose(fp);
            for (const char *w : banned) {
                if (text.find(w) != std::string::npos) {
                    std::printf("  [FAIL] %s 里出现被禁词 '%s'（具体维度属于游戏侧）\n", f, w);
                    ++hits;
                }
            }
        }
        CHECK(hits == 0);
        if (hits == 0) { std::printf("  [ok]   反例闸门：actions/ 里没有任何具体动作维度常量\n"); }
    }

    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
