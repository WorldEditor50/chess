/*
 * ============================================================================
 *  test_action_space_main.cpp - 动作空间与 rlcore 的接线闸门（三层判据的 L2 一件）
 * ============================================================================
 *
 *  背景（`rlcore/docs/algorithm_scope_reassessment_2026_12.md` 的三层判据）：
 *  L2「场景装配」留各游戏，但要**用 rlcore 的接口**表达，而不是游戏自己另立一套。
 *  本文件钉的就是这件事：象棋的 8100 动作空间必须是 `rlcore::actions::iActionSpace`
 *  的一个实例，并且与生产编码 `fromCell*CELLS + toCell` **逐项一致**。
 *
 *  检查项：
 *    [1] `FromToSpace(CELLS)` 的 actionDim == 8100 == `PPOMCTSAgent::ACTION_DIM`
 *    [2] 随机走法的 `stepToActionIdx` 与 `fromCell*CELLS+toCell` 一致（双向）
 *    [3] `PPO` 侧注入：对的动作空间被接受、错的被**响亮拒绝**（抛异常）
 *    [4] 镜像口径 `mirrorActionIdx` 在动作空间里仍是**双射**（8100 → 8100）
 * ============================================================================
 */
#include <cmath>
#include <cstdio>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "chess.h"
#include "ppomcts_agent.h"
#include "xiangqi_env.h"   /* [L2] IGameEnv 侧的 actionSpace() 声明 */

#include "actions/action_space.h"

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond)                                                             \
    do {                                                                        \
        if (cond) {                                                             \
            ++g_pass;                                                           \
        } else {                                                                \
            g_fail++;                                                           \
            std::printf("  [FAIL] %s:%d  %s\n", __FILE__, __LINE__, #cond);      \
        }                                                                       \
    } while (0)

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("==== 象棋动作空间 × rlcore 接线闸门 ====\n");

    /* ---------------- [1] 维度 ---------------- */
    {
        RL::actions::FromToSpace space(PPOMCTSAgent::CELLS, "xiangqi-fromto");
        std::printf("  FromToSpace(%d): actionDim=%d name=\"%s\"\n",
                    PPOMCTSAgent::CELLS, space.actionDim(), space.name());
        CHECK(space.actionDim() == PPOMCTSAgent::ACTION_DIM);
        CHECK(space.actionDim() == 8100);
        CHECK(std::string(space.name()) == "xiangqi-fromto");
        /* 越界必须被判为不可编码（软掩码/反例闸门依赖这条） */
        CHECK(!space.isEncodable(-1));
        CHECK(!space.isEncodable(space.actionDim()));
        CHECK(space.isEncodable(0));
        CHECK(space.isEncodable(space.actionDim() - 1));
        std::printf("  [ok]   维度 8100 与越界判定\n");
    }

    /* ---------------- [2] 编码一致：生产的 stepToActionIdx == from*90+to ---------------- */
    {
        Chess env;
        env.reset();
        PPOMCTSAgent ag(env);
        int checked = 0;
        int mismatch = 0;
        for (int color = 0; color < 2 && checked < 200; color++) {
            env.reset();
            for (int ply = 0; ply < 6; ply++) {
                std::vector<Step *> legal;
                env.sample(env.sideToMove, legal);
                if (legal.empty()) { break; }
                const int c = env.sideToMove;
                for (std::size_t k = 0; k < legal.size() && checked < 200; k++) {
                    const Step &s = *legal[k];
                    const int a = ag.stepToActionIdx(s, c);
                    /* 生产口径是**规范视角**（canonicalCell 先按走子方翻转），
                       不是原始格子号 —— 这一条正是本闸门要钉住的：ActionSpace 的
                       from*90+to 必须与"归一之后"的坐标一致。 */
                    const int want = PPOMCTSAgent::canonicalCell(s.pos, c) * PPOMCTSAgent::CELLS +
                                     PPOMCTSAgent::canonicalCell(s.nextPos, c);
                    if (a != want) { mismatch++; }
                    checked++;
                }
                Step chosen(*legal[0]);
                Steps::instance().put(legal);
                double dummy = 0.0;
                env.moveForward(&chosen, dummy);
            }
        }
        std::printf("  编码一致性: 检查 %d 个走法, 不一致 %d 个\n", checked, mismatch);
        CHECK(checked > 0);
        CHECK(mismatch == 0);
        std::printf("  [ok]   stepToActionIdx 与 fromCell*90+toCell 逐项一致\n");
    }

    /* ---------------- [3] PPO 侧注入：对接受、错拒绝 ---------------- */
    {
        Chess env;
        env.reset();
        PPOMCTSAgent ag(env);
        static RL::actions::FromToSpace good(PPOMCTSAgent::CELLS, "xiangqi-fromto");
        ag.ppo.setActionSpace(&good);
        CHECK(ag.ppo.actionSpace() == &good);
        std::printf("  注入正确动作空间: 接受, name=\"%s\"\n", ag.ppo.actionSpaceName().c_str());
        CHECK(ag.ppo.actionSpaceName() == "xiangqi-fromto");

        static RL::actions::FromToSpace bad(8, "chess8x8");   /* 64 个坐标 ⇒ 4096 动作 */
        bool threw = false;
        try {
            ag.ppo.setActionSpace(&bad);
        } catch (const std::exception &ex) {
            threw = true;
            std::printf("  注入 8x8 动作空间: **被拒绝** (%s)\n", ex.what());
        }
        CHECK(threw);
        /* 拒绝之后必须保持原样（不能把网络/成员改坏） */
        CHECK(ag.ppo.actionSpace() == &good);
        std::printf("  [ok]   错配抛出且原值不变\n");
    }

    /* ---------------- [3b] env 侧声明：IGameEnv::actionSpace() ---------------- */
    {
        /* L2 的另一半：环境自己也把动作空间**声明成一个 rlcore 接口对象**，
           于是"8100 是 from*90+to"这件事只有一个来源（不是每个调用点各解释一遍）。 */
        xiq::XiangqiEnv env2;
        const rlcore::actions::iActionSpace *sp = env2.actionSpace();
        CHECK(sp != nullptr);
        if (sp != nullptr) {
            std::printf("  env.actionSpace(): name=\"%s\" dim=%d (env.actionDim()=%d)\n",
                        sp->name(), sp->actionDim(), env2.actionDim());
            CHECK(sp->actionDim() == env2.actionDim());
            CHECK(std::string(sp->name()) == "xiangqi-fromto");
            CHECK(sp->isEncodable(0));
            CHECK(!sp->isEncodable(sp->actionDim()));
            /* 开局 44 个合法动作必须全部落在动作空间内（可编码） */
            int bad = 0;
            for (int a : env2.legalActions()) {
                if (!sp->isEncodable(a)) { bad++; }
            }
            std::printf("  开局合法动作 %zu 个, 越界 %d 个\n", env2.legalActions().size(), bad);
            CHECK(bad == 0);
            CHECK(env2.legalActions().size() == 44);
        }
        std::printf("  [ok]   env 声明了动作空间且与 actionDim/合法集一致\n");
    }

    /* ---------------- [4] 镜像在动作空间内是双射 ---------------- */
    {
        std::set<int> seen;
        for (int a = 0; a < PPOMCTSAgent::ACTION_DIM; a++) {
            seen.insert(PPOMCTSAgent::mirrorActionIdx(a));
        }
        std::printf("  镜像: %d 个动作映射到 %zu 个不同动作\n", PPOMCTSAgent::ACTION_DIM, seen.size());
        CHECK((int)seen.size() == PPOMCTSAgent::ACTION_DIM);
        std::printf("  [ok]   镜像是 8100 上的双射\n");
    }

    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
