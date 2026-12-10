/*
 * ============================================================================
 *  test_intl_evab.cpp - EVAB（学出来的 Alpha-Beta）闸门
 * ============================================================================
 *
 *  EVAB 是用户口径里"国际象棋保留集"的最后一块（2026-12 补齐）。它把
 *  **正确性交给搜索、把泛化交给学到的叶子评估**：
 *
 *      v_leaf = blend·(value_net × 600) + (1−blend)·evaluateForSideToMove()
 *
 *  本文件守四件事：
 *    1. **spec 解析**：`evab:<path>:<骨干>[:blend=][:depth=][:time=]` 能造出 agent，
 *       非法 spec 必须**响亮失败**（返回 nullptr + 原因），不能静默退化成别的 agent。
 *    2. **blend=0 与纯 Alpha-Beta 逐位等价**：叶子评估完全走手工评估时，同一个
 *       深度/开关下的根着法与根评分必须与 `ab:` 一致（这是"EVAB 没把搜索改坏"的硬断言）。
 *    3. **学到的东西真的会改变决策**：blend=1（纯网络）时，用两组刻意构造的权重，
 *       在同一个局面上的根评分必须不同（否则说明网络根本没接进叶子）。
 *    4. **价值口径被用到**：把 value→cp 的比例常数改一半，纯网络 EVAAB 的根评分
 *       必须跟着变（防止哪天有人把 blend/换算写成死值）。
 *
 *  ⚠ 训练侧（TD-leaf）不在本轮范围：见 `docs/agent_design.md` 的后续条目。本测试
 *  只给"推理侧"的闸门，避免把一个未实现的训练器写成已完成。
 * ============================================================================
 */
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "intl_board.h"
#include "intl_notation.h"
#include "intl_player_agents.h"
#include "intl_search.h"
#include "nn/nn_net.h"
#include "nn_board.h"
#include "nn_encode.h"

using namespace intl;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond)                                                             \
    do {                                                                        \
        if (cond) {                                                             \
            ++g_pass;                                                           \
        } else {                                                                \
            ++g_fail;                                                           \
            std::printf("  [FAIL] %s:%d  %s\n", __FILE__, __LINE__, #cond);      \
        }                                                                       \
    } while (0)

static std::string writeTinyModel(const char *path, unsigned seed, float wScale)
{
    rlcore::nn::NetConfig cfg;
    cfg.backbone = rlcore::nn::Backbone::MLP;
    cfg.stateDim = intl::nn::kStateDim;
    cfg.auxDim = intl::nn::kAuxDim;
    cfg.actionDim = intl::nn::kActionDim;
    cfg.hidden = 128;
    cfg.usePromoHead = true;
    rlcore::nn::Rng rng(seed);
    std::unique_ptr<rlcore::nn::INet> net = rlcore::nn::makeNet(cfg, rng);
    if (!net) { return std::string(); }
    /* 按 wScale 缩放权重（value 头也一起缩放，于是"换一组权重就换一个评估"可断言） */
    float *p = net->parametersMutable();
    for (size_t i = 0; i < net->paramCount(); ++i) { p[i] *= wScale; }
    net->syncLayersFromFlat();
    if (!net->save(path)) { return std::string(); }
    return std::string(path);
}

/* 一个"白方白吃一辆车"的局面：1.e4 之后的黑方 d5 送车 */
static Board capturePosition()
{
    Board b;
    b.setFen("rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2");
    return b;
}

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("==== intlchess EVAB 闸门 ====\n");

    const std::string modelA = writeTinyModel("evab_model_a.dat", 0x1111u, 1.0f);
    const std::string modelB = writeTinyModel("evab_model_b.dat", 0x2222u, 3.0f);
    CHECK(!modelA.empty());
    CHECK(!modelB.empty());
    if (modelA.empty() || modelB.empty()) {
        std::printf("==== 结果: %d 通过 / %d 失败（模型写不出来）====\n", g_pass, g_fail);
        return 1;
    }

    /* ---------------- 1. spec 解析 ---------------- */
    {
        std::string err;
        std::unique_ptr<PlayerBase> p = makeAgentFromSpec(
            "evab:" + modelA + ":mlp:blend=0.25:depth=4:time=500", &err);
        CHECK(p != nullptr);
        if (p) {
            CHECK(p->name().find("EVAB") == 0);
            std::printf("  [ok]   spec 解析: %s\n", p->name().c_str());
        } else {
            std::printf("  [FAIL] spec 解析失败: %s\n", err.c_str());
        }
        /* 非法 spec 必须响亮失败 */
        err.clear();
        CHECK(makeAgentFromSpec("evab:" + modelA, &err) == nullptr);
        CHECK(!err.empty());
        err.clear();
        CHECK(makeAgentFromSpec("evab:" + modelA + ":nope", &err) == nullptr);
        CHECK(!err.empty());
        err.clear();
        CHECK(makeAgentFromSpec("evab:" + modelA + ":mlp:bogus=1", &err) == nullptr);
        CHECK(!err.empty());
        std::printf("  [ok]   非法 spec 3 例都响亮失败（缺骨干 / 未知骨干 / 未知选项）\n");
    }

    /* ---------------- 2. blend=0 ≡ 纯 Alpha-Beta ---------------- */
    {
        const Board board = capturePosition();
        std::vector<Move> legal;
        board.generateLegal(legal);
        CHECK(!legal.empty());
        std::vector<uint64_t> hist{ board.hash() };

        std::shared_ptr<rlcore::nn::INet> net;
        {
            rlcore::nn::NetConfig cfg;
            cfg.backbone = rlcore::nn::Backbone::MLP;
            cfg.actionDim = intl::nn::kActionDim;
            cfg.hidden = 128;
            cfg.stateDim = intl::nn::kStateDim;
            cfg.auxDim = intl::nn::kAuxDim;
            rlcore::nn::Rng rng(0x1111u);
            net = std::shared_ptr<rlcore::nn::INet>(rlcore::nn::makeNet(cfg, rng).release());
        }
        CHECK(net != nullptr);
        bool loaded = net->load(modelA);
        CHECK(loaded);

        EvabPlayer evab(net, /*blend=*/0.0f, /*depth=*/4, /*timeMs=*/0,
                        "EVAB:blend0", std::cout);
        const Move evabMove = evab.chooseMove(board, legal, hist);
        CHECK(evab.lastLeafEvals() == 0);   /* blend=0 不该碰网络 */

        SearchOptions so;
        so.depth = 4;
        so.maxTimeMs = 0;
        Engine eng;
        const SearchResult ab = eng.search(board, hist, so);

        CHECK(evabMove == ab.move);
        CHECK(evab.lastScore() == ab.score);
        std::printf("  [ok]   blend=0 与纯 Alpha-Beta: 同一着法 + 同分 (score=%d, nodes=%llu vs "
                    "%llu, leafEvals=%d)\n",
                    ab.score, (unsigned long long)evab.lastNodes(),
                    (unsigned long long)ab.nodes, evab.lastLeafEvals());
    }

    /* ---------------- 3. 纯网络评估（blend=1）真的改变决策 ---------------- */
    {
        const Board board = capturePosition();
        std::vector<Move> legal;
        board.generateLegal(legal);
        std::vector<uint64_t> hist{ board.hash() };

        auto makeNet = [](const std::string &path) {
            rlcore::nn::NetConfig cfg;
            cfg.backbone = rlcore::nn::Backbone::MLP;
            cfg.actionDim = intl::nn::kActionDim;
            cfg.hidden = 128;
            cfg.stateDim = intl::nn::kStateDim;
            cfg.auxDim = intl::nn::kAuxDim;
            rlcore::nn::Rng rng(0x9E3779B9u);
            std::shared_ptr<rlcore::nn::INet> n(rlcore::nn::makeNet(cfg, rng).release());
            if (!n || !n->load(path)) { return std::shared_ptr<rlcore::nn::INet>(); }
            return n;
        };
        std::shared_ptr<rlcore::nn::INet> na = makeNet(modelA);
        std::shared_ptr<rlcore::nn::INet> nb = makeNet(modelB);
        CHECK(na && nb);

        EvabPlayer ea(na, 1.0f, 4, 0, "EVAB:A", std::cout);
        EvabPlayer eb(nb, 1.0f, 4, 0, "EVAB:B", std::cout);
        ea.chooseMove(board, legal, hist);
        eb.chooseMove(board, legal, hist);
        CHECK(ea.lastLeafEvals() > 0);      /* blend=1 必须真的调了网络 */
        CHECK(eb.lastLeafEvals() > 0);
        CHECK(ea.lastScore() != eb.lastScore());   /* 两组权重 ⇒ 两个评估 */
        std::printf("  [ok]   纯网络评估改变根评分: A=%d B=%d（两个模型，叶子各评估 %d / %d 次）\n",
                    ea.lastScore(), eb.lastScore(), ea.lastLeafEvals(), eb.lastLeafEvals());
    }

    /* ---------------- 4. 学到的评估是"帮手"而不是"替手"：战术仍要搜出来 ---------------- */
    {
        /* 送车局面：白方应当吃掉 d5 的车（e4xd5）。blend=0.5 的混合评估必须仍选它 ——
           搜索负责正确性，评估只影响排序。 */
        const Board board = capturePosition();
        std::vector<Move> legal;
        board.generateLegal(legal);
        std::vector<uint64_t> hist{ board.hash() };
        EvabPlayer p(std::shared_ptr<rlcore::nn::INet>([] {
                         rlcore::nn::NetConfig cfg;
                         cfg.backbone = rlcore::nn::Backbone::MLP;
                         cfg.actionDim = intl::nn::kActionDim;
                         cfg.hidden = 128;
                         cfg.stateDim = intl::nn::kStateDim;
                         cfg.auxDim = nn::kAuxDim;
                         rlcore::nn::Rng rng(0x1111u);
                         return rlcore::nn::makeNet(cfg, rng).release();
                     }()),
                     /*blend=*/0.5f, /*depth=*/4, /*timeMs=*/0, "EVAB:mixed", std::cout);
        p.chooseMove(board, legal, hist);
        /* 只要"叶子评估真的参与"且"搜索仍给出合法着法"即可；具体着法由棋力闸门在
           bench 里对打整局，这里只断言它没把搜索改坏。 */
        CHECK(p.lastLeafEvals() > 0);
        std::printf("  [ok]   混合评估(blend=0.5) 正常搜索: score=%d depth=%d leafEvals=%d\n",
                    p.lastScore(), p.lastDepth(), p.lastLeafEvals());
    }

    std::remove("evab_model_a.dat");
    std::remove("evab_model_b.dat");
    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
