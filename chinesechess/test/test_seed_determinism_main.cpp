#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "chess.h"
#include "mcts.h"
#include "ppomcts_agent.h"

/*
   ================================================================
   [2026-11 R1] 跨进程可复现性: 同一条命令跑两次, 走法必须逐手相同
   ================================================================
   为什么这条必须是**跨进程**的断言: 本工程实测过的事故形态正是"跨进程不可复现" ——
   `MCTS` / `PPOMCTSAgent` 的构造函数里曾用 `std::srand((unsigned)std::time(nullptr))`。
   同一秒内的多次构造会撞到同一个种子(看起来"可复现"), 而**两个进程**之间必然不同:

     * `chinesechess/docs/mcts_sims_scaling.md` §4: `800 次选点 vs 800 次重跑 = 0/12 相同`;
     * `chinesechess/docs/dev_sacmoetb_strength_2026_09.md` §5.0: 锚点随机流不一致, 把一条
       **不存在的单调趋势**(18.8→31.2→45.3)量了出来, 修完是 37.5→34.4→42.2。

   做法: 本程序自己当子进程跑两遍(`--child` 模式只做决策并打印), 父进程比较输出。
   子进程的 `CHESS_SEED` 由父进程设置 ⇒ 走 `RL::Random::seedLegacySrand()` 的确定性分支。
   ⚠ 反过来说: **不设 `CHESS_SEED` 时本测试没有意义**(墙钟播种, 两次跑本就该不同),
     所以父进程**强制**设置它, 失败时也在输出里写清用的是哪个种子。
   ================================================================ */

namespace {

constexpr int kMoves = 8;       /* 走几手 */
constexpr int kSims = 24;       /* 每手模拟次数 (要 > 分支数才有可区分的选点) */
constexpr unsigned kSeed = 12345u;

/* 走 kMoves 手 MCTS, 每手打印 (from,to) —— 两段子进程共用这一段序列 */
int runMctsMoves()
{
    Chess env;
    MCTS mcts(env);
    for (int i = 0; i < kMoves; i++) {
        const Step s = mcts.findBestMove(env.sideToMove, kSims);
        if (!s.valid) {
            std::printf("move %d: INVALID\n", i);
            return 3;
        }
        std::printf("move %d: (%d,%d)->(%d,%d)\n", i, s.pos.x, s.pos.y, s.nextPos.x, s.nextPos.y);
        /* moveForward 的第二个参数是"本步奖励"(double&), 不是回退步 —— 见 chess.h */
        double reward = 0.0;
        env.moveForward(&s, reward);
    }
    return 0;
}

/* 子进程模式: 用固定 seed 的 MCTS 走 kMoves 手 (随机流来自 CHESS_SEED) */
int runChild()
{
    return runMctsMoves();
}

/*
   子进程模式 3: **只调 setLegacySeed、环境里没有 CHESS_SEED** 的跨进程确定性。

   这一臂对应 2026-12-19 之后所有 bench 工具的写法 (`--seed=N` ⇒
   `RL::Random::setSeed(N)` + `setLegacySeed(N)`, 环境里不设任何 CHESS_SEED)。
   之前那种命令 **跨进程不可复现**: 同一个检查点同一条命令行, 4 局跑出过
   3胜/0负 (+0.600) 与 3胜/1和 (+0.350) —— 见
   chinesechess/docs/tjong_style_training_2026_12.md §10.7。
   ⚠ 这一臂的正性不依赖环境: 常量 kSeed 就够; `LEGACY_SEED` 只给阴性对照换种子用。
*/
int runChildLegacy()
{
    unsigned s = kSeed;
    const char *alt = std::getenv("LEGACY_SEED");
    if (alt != nullptr && alt[0] != '\0') {
        const long v = std::atol(alt);
        if (v > 0) { s = (unsigned)v; }
    }
    RL::Random::setLegacySeed(s);
    return runMctsMoves();
}

/* 子进程模式 2: **PPO 一侧**的跨进程确定性 (MCTS 那条只覆盖 std::rand 那一路)。
   这里覆盖的是 `RL::Random`(搜索的根噪声/抽样) + 回放抽样 + 优化器, 也就是"训练本身"
   是不是可复现。读数刻意选**与权重相关**的几个量: 抽样条数、被裁坐标数、loss、步数 ——
   任何一处随机流不同, 这些数都会分叉。 */
int runChildPpo()
{
    /*
       种子来源与 MCTS 段同一条: 环境变量 `CHESS_SEED` (没有就用常量)。这样阴性对照
       ("换一个种子") 对两段都生效 —— 否则 PPO 段会写死一个常量, 对照臂就测不到它。
    */
    unsigned s = kSeed;
    RL::Random::envSeed(&s);
    RL::Random::setSeed(s);
    Chess env;
    PPOMCTSAgent ag(env);
    ag.ppo.enableGpuLearning(false);   /* 设备路径的浮点累加顺序与 CPU 不同 ⇒ 不属于本测试的口径 */
    ag.rootNoise = false;
    ag.replayBatchSize = 16;
    ag.learnStepsPerEpisode = 1;
    ag.reuseTarget = 1;
    ag.trainSelfPlay(2, 8, 24, false); /* 2 局 x 8 模拟 x 24 手上限: 秒级 */
    std::printf("adds=%lld draws=%lld clip=%lld/%lld steps=%d loss=%.9f\n",
                ag.ppo.replayAdds(), ag.ppo.replayDraws(),
                ag.ppo.clipCoords_, ag.ppo.clipTotalCoords_,
                ag.ppo.learningSteps, (double)ag.getLastTrainLoss());
    return 0;
}

std::string readAll(const char *path)
{
    std::string out;
    std::FILE *f = std::fopen(path, "rb");
    if (f == nullptr) { return out; }
    char buf[4096];
    std::size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) { out.append(buf, n); }
    std::fclose(f);
    return out;
}

} // namespace

int main(int argc, char *argv[])
{
    if (argc > 1 && std::string(argv[1]) == "--child") {
        return runChild();
    }
    if (argc > 1 && std::string(argv[1]) == "--child-ppo") {
        return runChildPpo();
    }
    if (argc > 1 && std::string(argv[1]) == "--child-legacy") {
        return runChildLegacy();
    }

    std::printf("=== R1 跨进程可复现性 ===\n");

    /*
       ---- 阴性对照 (阴性 = 故意让它该失败的臂) ----
       `SEED_DET_NEGATIVE=1` 时**清掉** CHESS_SEED, 于是子进程回到"墙钟播种" ——
       这正是改动前的口径, 本测试**必须失败**。
       为什么必须有这一臂: 一个"怎么跑都绿"的测试没有牙齿。工程里已经吃过一次
       这种亏 (`mcts_sims_scaling` §4 的 0/12 与 `dev_sacmoetb_strength` §5.0 的
       假单调趋势都是"测试没抓住"的那类事故)。
    */
    /*
       ---- 阴性对照 (阴性 = 故意让它该失败的臂) ----
       `SEED_DET_NEGATIVE=1` 时**第二次运行换一个种子** (kSeed+1), 于是两段输出都必然不同,
       本测试**必须失败**。

       为什么不再用"清掉 CHESS_SEED 走墙钟"那一版: 实测它会**假通过** —— 两个子进程
       在同一个自然秒内启动时 `std::time(nullptr)` 相同 ⇒ 随机流相同 ⇒ 输出逐字节相同,
       测试就绿了。那一臂依赖时序, 不是确定性的对照。
       换成"显式换种子"之后: 结论不依赖时序, 而且它证的是**因果** (种子确实驱动结果),
       比"清掉变量"更强 —— 后者只能证明"变量存在时有效"。
    */
    const char *negEnv = std::getenv("SEED_DET_NEGATIVE");
    const bool negativeArm = (negEnv != nullptr) && (std::atoi(negEnv) != 0);

    char envBuf[64];
    std::snprintf(envBuf, sizeof(envBuf), "CHESS_SEED=%u", kSeed);
#if defined(_WIN32)
    _putenv(envBuf);
#else
    setenv("CHESS_SEED", envBuf + 11, 1);
#endif
    if (negativeArm) {
        std::printf("  **阴性对照**: 第二次运行用 CHESS_SEED=%u ⇒ 期望本测试 FAIL\n", kSeed + 1u);
    } else {
        std::printf("  种子: %s | 每手 %d 模拟 x %d 手\n", envBuf, kSims, kMoves);
    }

    const std::string self = argv[0];

    int g_fail = 0;
    int g_checks = 0;
    auto check = [&](bool cond, const char *what) {
        g_checks++;
        if (!cond) { g_fail++; std::printf("  [FAIL] %s\n", what); }
    };

    /*
       ===== 两段对比: MCTS 一侧 / PPO 一侧 =====
       两段用同一套"跑两遍 + 逐字节比 + 打印首个差异"的机械, 但覆盖的随机源不同:
         * `--child`     : `std::rand` 那一路 (MCTS 随机回放), 由 CHESS_SEED → seedLegacySrand 决定性;
         * `--child-ppo` : `RL::Random` 那一路 (根噪声/抽样/优化器/网络初始化) + 上面那条。
       PPO 段还额外把"与权重相关"的读数 (loss/步数/被裁坐标) 打出来 —— 只要随机流有一处分叉,
       这些数就会不同, 所以它比"走法序列"更能抓住"训练不可复现"这类问题。
    */
    struct Segment {
        const char *name;
        const char *childArg;
        const char *file1;
        const char *file2;
        const char *claim;
        bool clearSeed;          /* true = 子进程环境里没有 CHESS_SEED (测 setLegacySeed) */
    };
    const Segment segs[3] = {
        {"MCTS 走法", "--child", "seed_det_mcts1.txt", "seed_det_mcts2.txt",
         "两次跨进程运行的 MCTS 走法序列逐字节相同", false},
        {"PPO 训练", "--child-ppo", "seed_det_ppo1.txt", "seed_det_ppo2.txt",
         "两次跨进程运行的 PPO 训练读数逐字节相同", false},
        {"MCTS 走法 (只给 setLegacySeed, 无 CHESS_SEED)", "--child-legacy",
         "seed_det_leg1.txt", "seed_det_leg2.txt",
         "不给 CHESS_SEED 时, setLegacySeed(--seed) 也能让两次跨进程运行逐字节相同", true},
    };

    for (int si = 0; si < 3; si++) {
        const Segment &g = segs[si];
        std::printf("  ---- %s ----\n", g.name);
        bool rcOk = true;
        for (int k = 0; k < 2; k++) {
            char alt[64];
            /* 阴性对照: 第二次运行换种子 (子进程继承环境变量) */
            if (negativeArm && k == 1) {
                std::snprintf(alt, sizeof(alt), "CHESS_SEED=%u", kSeed + 1u);
#if defined(_WIN32)
                _putenv(alt);
#else
                setenv("CHESS_SEED", alt + 11, 1);
#endif
                std::snprintf(alt, sizeof(alt), "LEGACY_SEED=%u", kSeed + 1u);
#if defined(_WIN32)
                _putenv(alt);
#else
                setenv("LEGACY_SEED", alt + 12, 1);
#endif
            } else {
#if defined(_WIN32)
                _putenv(g.clearSeed ? (char *)"CHESS_SEED=" : envBuf);
                _putenv((char *)"LEGACY_SEED=");
#else
                if (g.clearSeed) { unsetenv("CHESS_SEED"); }
                else { setenv("CHESS_SEED", envBuf + 11, 1); }
                unsetenv("LEGACY_SEED");
#endif
            }
            const char *out = (k == 0) ? g.file1 : g.file2;
            const std::string cmd = "\"" + self + "\" " + g.childArg + " > " + out;
            const int rc = std::system(cmd.c_str());
            std::printf("   第 %d 次运行: 退出码 %d\n", k + 1, rc);
            if (rc != 0) { rcOk = false; }
        }
        check(rcOk, g.claim /* 先保证子进程都正常退出 */);

        const std::string a = readAll(g.file1);
        const std::string b = readAll(g.file2);
        std::printf("   输出 %zu / %zu 字节\n", a.size(), b.size());
        check(!a.empty(), "子进程有输出 (否则下面的比较是空转)");
        check(a == b, g.claim);
        if (a != b) {
            std::size_t i = 0;
            while (i < a.size() && i < b.size() && a[i] == b[i]) { i++; }
            std::printf("   首个差异位置 %zu:\n     1) %s\n     2) %s\n", i,
                        a.substr(i, 80).c_str(), b.substr(i, 80).c_str());
        }
        std::remove(g.file1);
        std::remove(g.file2);
    }

    std::printf("%s: %d 项断言 / %d 失败\n", (g_fail == 0) ? "PASS" : "FAIL", g_checks, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
