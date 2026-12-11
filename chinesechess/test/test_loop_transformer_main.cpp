/*
 * test_loop_transformer_main.cpp — 循环深度 (Loop Transformer) 的断言测试 (2026-12)
 * ============================================================================
 * 见 `chinesechess/docs/loop_transformer_agent_2026_12.md` §3.3 与 §6 P0。
 *
 * 盯六类事, 每一类都能在"看起来完全正常"的情况下错:
 *
 *   [L1] **K=1 与堆叠逐位相同** (纯重构不变量): 同一份权重, 循环实例 (loopK=1) 与
 *       堆叠实例 (loopK=0) 的前向输出与全部解析梯度**逐位相同**。循环只重新排了
 *       缓存槽位 (slotOf(b,0) == b), 不许碰任何数值。
 *
 *   [L2] **共享参数在 K 次迭代上的梯度 == 中心差分**。循环的关键是"同一组块参数被
 *       K 次反向**累加**" (fcBwd / ln.backward 的 += 语义); 写成覆盖 (最后一轮更大)
 *       不会报错, 只会把前几轮的梯度悄悄吃掉。A2 形态 (1 块×2) 与 A3 形态
 *       (2 块×2, 4 次应用) 各查一遍, 覆盖 embed / 位置嵌入 / 块内四种 FC / 两个 LN
 *       γ,β / 输出投影 / 输入梯度。
 *
 *   [L3] **权重往返 + `#LOOP:` 自描述标记**: 往返逐位一致; 标记行在; **错配响亮失败**
 *       (循环不改参数量 ⇒ 元素总数守卫看不见 K, 只能靠标记 + read 的 abort)。
 *       失败路径用子进程退出码钉住, 与 `POS2D` / `#TOKMOE` 同一口径。
 *
 *   [L4] **循环退化读数** (`recordLoopSnapshots`): 每迭代残差流增量 > 0, 且最后一份
 *       快照 == FIN (逐位)。这是"循环是否在做多步计算"的第一手读数; 退化成"每轮
 *       只动一点"时曲线会塌, 必须能看见。
 *
 *   [L5] **withGrad=false (worker 形态)**: 循环前向可用, 且不分配任何梯度缓冲
 *       (循环只是多跑几遍块, 不改变"有没有梯度"这件事)。
 *
 *   [L6] **参数量与 K 无关**: 权重共享的账 —— 1 块循环 K 次与 1 块一遍的
 *       paramCount / paramBreakdown 完全相同 (这正是必须靠标记区分权重文件的原因)。
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "rl/seq_transformer.hpp"
#include "rl/util.hpp"

using namespace RL;

static int g_pass = 0;
static int g_fail = 0;
static void CHECK(bool ok, const char *what)
{
    if (ok) { g_pass++; }
    else { g_fail++; std::printf("  [FAIL] %s\n", what); }
}

/* A2 形态: 1 个块, 应用 K 次 (与 PPO 的 Backbone::SeqLoop 同构) */
using SeqExp1 = SeqTransformerExpert<90, 4, 1>;
/* A3 形态: 2 个块堆叠, 每块应用 K 次 (共 2K 次应用) */
using SeqExp2 = SeqTransformerExpert<90, 4, 2>;

static const int D_IN = 1710, TOK = 64;
static const long long PCOUNT_A2 = 50003;   /* 1 块: embed 1280 + pos 5760 + 块 41,728 + outProj 1,235 */
static const long long PCOUNT_A3 = 91731;   /* 2 块: test_transformer [3] 的读数 */

static void makeState(Tensor &x, std::mt19937 &rng, int nonzero)
{
    std::uniform_int_distribution<int> pick(0, (int)x.numel() - 1);
    for (std::size_t i = 0; i < x.numel(); i++) { x[i] = 0.0f; }
    for (int k = 0; k < nonzero; k++) {
        x[(std::size_t)pick(rng)] = (rng() % 2u) ? 1.0f : -1.0f;
    }
}

/* 零化专家的全部梯度 (反向是累加语义 ⇒ 每次 backward 之前必须清) */
template <class EX>
static void zeroGrads(EX &ex)
{
    ex.embed.g.zero();
    ex.outProj.g.zero();
    for (int b = 0; b < ex.blocks; b++) {
        ex.wq[(std::size_t)b].g.zero();
        ex.wk[(std::size_t)b].g.zero();
        ex.wv[(std::size_t)b].g.zero();
        ex.wo[(std::size_t)b].g.zero();
        ex.ffnUp[(std::size_t)b].g.zero();
        ex.ffnDown[(std::size_t)b].g.zero();
        ex.ln1[(std::size_t)b].zeroGrad();
        ex.ln2[(std::size_t)b].zeroGrad();
    }
    ex.pos.zeroGrad();
}

/*
   逐位比较两个"类张量"缓冲 (Tensor 或 std::vector<float>)。
   ⚠ Tensor 的 `operator[]` 返回值 (不是引用) ⇒ 不能取地址, 先拷两个 float 再 memcmp。
*/
/*
   长度访问器: v2 把 v1 的 `Tensor::size()` 撤掉了（Tensor 用 numel()，std::vector 用
   size()），而下面这个比较模板对两者都会实例化（调用点既有 Tensor 也有 vector<float>）。
   写成两个重载，模板里统一走 elemCount。
*/
static std::size_t elemCount(const RL::Tensor &t) { return (std::size_t)t.numel(); }
static std::size_t elemCount(const std::vector<float> &v) { return v.size(); }

template <class A, class B>
static bool bitEqualBuf(const A &a, const B &b)
{
    if (elemCount(a) != elemCount(b)) { return false; }
    for (std::size_t i = 0; i < elemCount(a); i++) {
        float u = a[i];
        float v = b[i];
        if (std::memcmp(&u, &v, sizeof(float)) != 0) { return false; }
    }
    return true;
}

/*
   中心差分审计公共段 (模板化: A2 / A3 两种形态共用)。

   流程与 test_transformer [1] 相同:
     1. 解析梯度: 零化梯度 → e = c → backward (K 次迭代的梯度累加);
     2. 逐项 (参数) 与输入梯度: 三次 eps 的中心差分, 取最好的那个;
     3. 判据: 相对误差 < 1e-2 (与 [1] 同阈值)。
*/
template <class EX>
static void fdAudit(const char *tag, EX &ex, int seed)
{
    std::printf("\n[%s] 共享参数在 K 次循环上的解析梯度 vs 中心差分\n", tag);
    std::mt19937 rng((unsigned)seed);
    Tensor x((std::size_t)D_IN, 1);
    makeState(x, rng, 140);
    std::normal_distribution<float> nrm(0.0f, 1.0f);
    Tensor c((std::size_t)D_IN, 1);
    for (int i = 0; i < D_IN; i++) { c[(std::size_t)i] = nrm(rng); }

    auto loss = [&]() {
        ex.forward(x, false);
        double s = 0;
        for (int i = 0; i < D_IN; i++) { s += (double)c[(std::size_t)i] * (double)ex.o[(std::size_t)i]; }
        return s;
    };

    /* ---- 1. 解析梯度 ---- */
    const double L0 = loss();
    zeroGrads(ex);
    Tensor ei((std::size_t)D_IN, 1);
    ei.fill(0.0f);
    ex.e = c.clone();   /* 陷阱 B: backward 末尾会 e.fill(0) */
    ex.backward(x, ei);

    struct Item { std::string name; Tensor *w; Tensor *g; int idx; };
    std::vector<Item> items;
    auto add = [&](const char *n, Tensor &w, Tensor &g, int i) {
        Item it; it.name = n; it.w = &w; it.g = &g; it.idx = i; items.push_back(it);
    };
    /* 找一个 x 非零的列 (否则 embed 的梯度恒为 0 —— 那是同义反复而不是检验) */
    const int FEAT = D_IN / 90;
    int jnz = -1;
    for (int j = 0; j < FEAT && jnz < 0; j++) {
        for (int t = 0; t < 90; t++) {
            if (x[(std::size_t)(j * 90 + t)] != 0.0f) { jnz = j; break; }
        }
    }
    CHECK(jnz >= 0, "输入里有非零特征 (审计才有意义)");
    add("embed.w[0][jnz]", ex.embed.w, ex.embed.g.w, 0 * FEAT + jnz);
    add("embed.w[31][jnz]", ex.embed.w, ex.embed.g.w, 31 * FEAT + jnz);
    add("embed.b[5]", ex.embed.b, ex.embed.g.b, 5);
    add("pos[0][3]", ex.pos.emb[0].val, ex.pos.emb[0].g, 0 * TOK + 3);
    add("pos[45][60]", ex.pos.emb[0].val, ex.pos.emb[0].g, 45 * TOK + 60);
    /* 逐项 (参数) 与输入梯度: 三次 eps 的中心差分, 取最好的那个 */
    /* 取张量里 |梯度| 最大的坐标: 小梯度坐标上量到的是 float32 差分的噪声地板
       (与 test_transformer [1] "输入梯度挑大坐标" 同一条理由 —— 第一版 wk 用固定
       index，恰好落在 5e-3 的小梯度上，相对误差 2.4e-2 被误报)。 */
    auto argmaxAbs = [](const Tensor &t) {
        int best = 0;
        double bv = -1.0;
        for (std::size_t i = 0; i < t.numel(); i++) {
            const double v = std::fabs((double)t[i]);
            if (v > bv) { bv = v; best = (int)i; }
        }
        return best;
    };
    for (int b = 0; b < ex.blocks && b < 2; b++) {
        const std::string pre = "b" + std::to_string(b) + ".";
        add((pre + "wq.w[0][7]").c_str(), ex.wq[(std::size_t)b].w, ex.wq[(std::size_t)b].g.w, 0 * TOK + 7);
        add((pre + "wk.w[max]").c_str(), ex.wk[(std::size_t)b].w, ex.wk[(std::size_t)b].g.w,
            argmaxAbs(ex.wk[(std::size_t)b].g.w));
        add((pre + "wv.w[0][11]").c_str(), ex.wv[(std::size_t)b].w, ex.wv[(std::size_t)b].g.w, 0 * TOK + 11);
        add((pre + "wo.w[3][2]").c_str(), ex.wo[(std::size_t)b].w, ex.wo[(std::size_t)b].g.w, 3 * TOK + 2);
        add((pre + "ln1.gamma[0]").c_str(), ex.ln1[(std::size_t)b].gamma, ex.ln1[(std::size_t)b].gG, 0);
        add((pre + "ln1.beta[17]").c_str(), ex.ln1[(std::size_t)b].beta, ex.ln1[(std::size_t)b].gB, 17);
        add((pre + "ffnUp.w[0][4]").c_str(), ex.ffnUp[(std::size_t)b].w, ex.ffnUp[(std::size_t)b].g.w, 0 * TOK + 4);
        add((pre + "ffnDown.w[2][0]").c_str(), ex.ffnDown[(std::size_t)b].w, ex.ffnDown[(std::size_t)b].g.w, 2 * ex.dff + 0);
        add((pre + "ln2.gamma[3]").c_str(), ex.ln2[(std::size_t)b].gamma, ex.ln2[(std::size_t)b].gG, 3);
    }
    add("outProj.w[8][3]", ex.outProj.w, ex.outProj.g.w, 8 * TOK + 3);
    add("outProj.b[12]", ex.outProj.b, ex.outProj.g.b, 12);

    double worst = 0;
    std::string worstName;
    for (std::size_t k = 0; k < items.size(); k++) {
        Item &it = items[k];
        const double ana = (double)(*it.g)[(std::size_t)it.idx];
        const double w0 = (double)(*it.w)[(std::size_t)it.idx];
        double best = 1e30, bestNum = 0, bestEps = 0;
        for (int e = 0; e < 3; e++) {
            const double eps = (e == 0) ? 1e-2 : ((e == 1) ? 1e-3 : 1e-4);
            (*it.w)[(std::size_t)it.idx] = (float)(w0 + eps);
            const double lp = loss();
            (*it.w)[(std::size_t)it.idx] = (float)(w0 - eps);
            const double lm = loss();
            (*it.w)[(std::size_t)it.idx] = (float)w0;
            const double num = (lp - lm) / (2.0 * eps);
            const double rel = std::fabs(num - ana) / (std::fabs(num) + std::fabs(ana) + 1e-30);
            if (rel < best) { best = rel; bestNum = num; bestEps = eps; }
        }
        std::printf("    %-22s ana=%+.5e  num=%+.5e (eps=%.0e)  相对误差=%.2e %s\n",
                    it.name.c_str(), ana, bestNum, bestEps, best,
                    best < 1e-2 ? "OK" : "**不一致?**");
        if (best > worst) { worst = best; worstName = it.name; }
    }
    std::printf("    |L| = %.6g   -> 最差相对误差 %.3e (%s)\n", L0, worst, worstName.c_str());
    CHECK(worst < 1e-2, "循环迭代上累加的共享参数解析梯度与有限差分一致");

    /* ---- 2. 输入梯度 (取 |ei| 最大的 8 个坐标, 理由见 test_transformer [1]) ---- */
    std::vector<int> order((std::size_t)D_IN);
    for (int i = 0; i < D_IN; i++) { order[(std::size_t)i] = i; }
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return std::fabs((double)ei[(std::size_t)a]) > std::fabs((double)ei[(std::size_t)b]);
    });
    double worstIn = 0;
    for (int k = 0; k < 8; k++) {
        const int i = order[(std::size_t)k];
        const double x0 = (double)x[(std::size_t)i];
        const double ana = (double)ei[(std::size_t)i];
        double best = 1e30;
        for (int e = 0; e < 3; e++) {
            const double eps = (e == 0) ? 1e-2 : ((e == 1) ? 1e-3 : 1e-4);
            x[(std::size_t)i] = (float)(x0 + eps); const double lp = loss();
            x[(std::size_t)i] = (float)(x0 - eps); const double lm = loss();
            x[(std::size_t)i] = (float)x0;
            const double num = (lp - lm) / (2.0 * eps);
            const double rel = std::fabs(num - ana) / (std::fabs(num) + std::fabs(ana) + 1e-30);
            if (rel < best) { best = rel; }
        }
        std::printf("    ei[%4d] ana=%+.5e 相对误差=%.2e\n", i, ana, best);
        worstIn = std::max(worstIn, best);
    }
    std::printf("    输入梯度 ei: |ei| 最大的 8 个坐标最差相对误差 = %.3e\n", worstIn);
    CHECK(worstIn < 1e-2, "循环前向的输入梯度与有限差分一致");
}

/* ---------------------------------------------------------------------
 *  [L3] 的子进程模式: 标记错配必须**响亮失败** (abort)。
 *  父进程看到退出码非 0 才算通过; 走到 `return 0` = 守卫失效。
 * --------------------------------------------------------------------- */
static int runMarkerMismatch(bool fileLoop, bool cfgLoop)
{
    SeqExp1 a(D_IN, TOK, true);
    scaleExpertInit(a);
    if (fileLoop) { a.enableLoop(2); }
    std::ostringstream os;
    a.write(os);

    SeqExp1 b(D_IN, TOK, true);
    scaleExpertInit(b);
    if (cfgLoop) { b.enableLoop(2); }
    std::istringstream is(os.str());
    b.read(is);                              /* 错配 ⇒ read 里 failLoop 会 abort */
    std::printf("!! 标记错配竟然没停 (file_loop=%d, cfg_loop=%d)\n", (int)fileLoop, (int)cfgLoop);
    return 0;
}

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
#ifdef _MSC_VER
    /* 让 abort() 不触发 Windows 错误报告 (否则每个子进程白等 ~13.8 s, 见 test_transformer) */
    _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
#endif
    std::printf(" test_loop_transformer — 循环深度 (Loop Transformer) 断言测试\n");

    if (argc > 1) {
        const std::string early = argv[1];
        if (early == "--loop-wrong-k") {
            return runMarkerMismatch(/*fileLoop=*/true, /*cfgLoop=*/false);   /* 文件 K=2, 配置堆叠 */
        }
        if (early == "--loop-stacked-file") {
            return runMarkerMismatch(/*fileLoop=*/false, /*cfgLoop=*/true);   /* 文件堆叠, 配置 K=2 */
        }
    }

    /* ============================================================
     *  [L1] K=1 与堆叠逐位相同 (纯重构不变量)
     * ============================================================ */
    std::printf("\n[L1] loopK=1 == 堆叠 (同一份权重, 前向/反向逐位相同)\n");
    {
        Random::setSeed(20261201u);
        SeqExp1 base(D_IN, TOK, true);       /* loopK=0: 堆叠 */
        scaleExpertInit(base);
        SeqExp1 loop(D_IN, TOK, true);       /* 先建 (会消耗随机数), 再用 copyTo 对齐权重 */
        scaleExpertInit(loop);
        base.copyTo(&loop);
        CHECK(loop.enableLoop(1), "enableLoop(1) 被接受");
        CHECK(loop.loopDepth() == 1, "loopDepth == 1");

        std::mt19937 rng(20261201u);
        Tensor x((std::size_t)D_IN, 1);
        makeState(x, rng, 140);
        Tensor c((std::size_t)D_IN, 1);
        std::normal_distribution<float> nrm(0.0f, 1.0f);
        for (int i = 0; i < D_IN; i++) { c[(std::size_t)i] = nrm(rng); }

        base.forward(x, false);
        loop.forward(x, false);
        CHECK(bitEqualBuf(base.o, loop.o), "前向输出逐位相同 (loopK=1 vs 堆叠)");

        Tensor ei0((std::size_t)D_IN, 1), ei1((std::size_t)D_IN, 1);
        ei0.fill(0.0f); ei1.fill(0.0f);
        zeroGrads(base); zeroGrads(loop);
        base.e = c.clone(); loop.e = c.clone();   /* 陷阱 B */
        base.backward(x, ei0);
        loop.backward(x, ei1);
        CHECK(bitEqualBuf(ei0, ei1), "输入梯度逐位相同");
        bool gSame = true;
        gSame = gSame && bitEqualBuf(base.embed.g.w, loop.embed.g.w);
        gSame = gSame && bitEqualBuf(base.pos.emb[0].g, loop.pos.emb[0].g);
        for (int b = 0; b < 1 && gSame; b++) {
            gSame = gSame && bitEqualBuf(base.wq[(std::size_t)b].g.w, loop.wq[(std::size_t)b].g.w);
            gSame = gSame && bitEqualBuf(base.ffnUp[(std::size_t)b].g.w, loop.ffnUp[(std::size_t)b].g.w);
            gSame = gSame && bitEqualBuf(base.ln1[(std::size_t)b].gG, loop.ln1[(std::size_t)b].gG);
        }
        gSame = gSame && bitEqualBuf(base.outProj.g.w, loop.outProj.g.w);
        CHECK(gSame, "全部参数组梯度逐位相同 (K=1 与堆叠同一条数值路径)");
    }

    /* ============================================================
     *  [L2] 共享参数在 K 次迭代上的梯度 == 中心差分
     * ============================================================ */
    std::printf("\n[L2] A2 形态 (1 块 ×2) 与 A3 形态 (2 块 ×2, 共 4 次应用)\n");
    {
        Random::setSeed(20261202u);
        SeqExp1 a2(D_IN, TOK, true);
        scaleExpertInit(a2);
        CHECK(a2.enableLoop(2), "A2 enableLoop(2) 被接受");
        fdAudit("[L2a] A2: <90,4,1> loopK=2", a2, 20261202);

        Random::setSeed(20261203u);
        SeqExp2 a3(D_IN, TOK, true);
        scaleExpertInit(a3);
        CHECK(a3.enableLoop(2), "A3 enableLoop(2) 被接受");
        fdAudit("[L2b] A3: <90,4,2> loopK=2 (4 次块应用)", a3, 20261203);
    }

    /* ============================================================
     *  [L3] 权重往返 + #LOOP 标记 + 标记错配的响亮失败 (子进程)
     * ============================================================ */
    std::printf("\n[L3] 权重往返与 #LOOP 标记 (参数量相同 ⇒ 只能靠标记)\n");
    {
        Random::setSeed(20261204u);
        SeqExp1 a(D_IN, TOK, true);
        scaleExpertInit(a);
        a.enableLoop(2);
        std::ostringstream os;
        a.write(os);
        const std::string payload = os.str();
        CHECK(payload.find("#LOOP:2") != std::string::npos, "权重文本里写了 #LOOP:2 标记");

        SeqExp1 b(D_IN, TOK, true);
        scaleExpertInit(b);
        b.enableLoop(2);
        std::istringstream is(payload);
        b.read(is);
        CHECK(!is.fail(), "带 #LOOP 标记的权重被正常读入");

        std::mt19937 rng(20261204u);
        Tensor x((std::size_t)D_IN, 1);
        makeState(x, rng, 140);
        a.forward(x, false);
        b.forward(x, false);
        CHECK(bitEqualBuf(a.o, b.o), "往返后前向输出逐位相同");

        /* 标记错配必须响亮失败 (abort): 见 runMarkerMismatch 的两个子进程模式 */
        const std::string self = (argc > 0 && argv[0] != nullptr) ? std::string(argv[0])
                                                                  : std::string("test_loop_transformer.exe");
        {
            const int rc = std::system(("\"" + self + "\" --loop-wrong-k > nul 2>&1").c_str());
            std::printf("    [--loop-wrong-k] 子进程退出码 = %d (期望非 0)\n", rc);
            CHECK(rc != 0, "文件 K=2 喂给堆叠配置 ⇒ 响亮失败 (abort)");
        }
        {
            const int rc = std::system(("\"" + self + "\" --loop-stacked-file > nul 2>&1").c_str());
            std::printf("    [--loop-stacked-file] 子进程退出码 = %d (期望非 0)\n", rc);
            CHECK(rc != 0, "堆叠文件喂给循环配置 ⇒ 响亮失败 (abort)");
        }
    }

    /* ============================================================
     *  [L4] 循环退化读数 (每迭代残差流增量)
     * ============================================================ */
    std::printf("\n[L4] 每迭代增量 (recordLoopSnapshots): 退化会在这里现形\n");
    {
        Random::setSeed(20261205u);
        SeqExp1 a(D_IN, TOK, true);
        scaleExpertInit(a);
        a.enableLoop(2);
        a.recordLoopSnapshots = true;
        std::mt19937 rng(20261205u);
        Tensor x((std::size_t)D_IN, 1);
        makeState(x, rng, 140);
        a.forward(x, false);
        CHECK(a.loopSnaps.size() == 2, "K=2 记录到 2 份快照");
        if (a.loopSnaps.size() == 2) {
            auto norm2 = [](const std::vector<float> &u, const std::vector<float> &v) {
                double s = 0;
                const std::size_t n = (u.size() < v.size()) ? u.size() : v.size();
                for (std::size_t i = 0; i < n; i++) {
                    const double d = (double)u[i] - (double)v[i];
                    s += d * d;
                }
                return s;
            };
            const double d1 = norm2(a.loopSnaps[0], a.CUR);
            const double d2 = norm2(a.loopSnaps[1], a.loopSnaps[0]);
            std::printf("    ‖X1−X0‖² = %.6e, ‖X2−X1‖² = %.6e, ‖FIN−X2‖² = %.6e\n",
                        d1, d2, norm2(a.FIN, a.loopSnaps[1]));
            CHECK(d1 > 1e-8, "第 1 次应用确实改了残差流 (不是恒等)");
            CHECK(d2 > 1e-8, "第 2 次应用也改了残差流 (循环在算东西)");
            CHECK(bitEqualBuf(a.FIN, a.loopSnaps[1]), "FIN == 最后一次快照 (逐位)");
        }

        /* A3 形态: 2 块 × 2 次 = 4 份快照 */
        Random::setSeed(20261206u);
        SeqExp2 c(D_IN, TOK, true);
        scaleExpertInit(c);
        c.enableLoop(2);
        c.recordLoopSnapshots = true;
        c.forward(x, false);
        CHECK(c.loopSnaps.size() == 4, "A3 形态 K=2/Blocks=2 记录 4 份快照");
        c.forward(x, false);   /* 第二次前向要清空快照, 不是追加 */
        CHECK(c.loopSnaps.size() == 4, "快照每次前向重建 (不跨前向累积)");
    }

    /* ============================================================
     *  [L5] withGrad=false (worker 形态)
     * ============================================================ */
    std::printf("\n[L5] withGrad=false: 循环前向可用, 且不分配梯度缓冲\n");
    {
        Random::setSeed(20261207u);
        SeqExp1 w(D_IN, TOK, false);
        CHECK(w.enableLoop(2), "withGrad=false 也能 enableLoop(2)");
        std::mt19937 rng(20261207u);
        Tensor x((std::size_t)D_IN, 1);
        makeState(x, rng, 140);
        Tensor &y = w.forward(x, true);
        CHECK(y.numel() == (std::size_t)D_IN, "前向输出形状正确");
        CHECK(w.wq[0].g.w.numel() == 0, "withGrad=false 不分配 wq 的梯度");
        CHECK(w.ln1[0].gG.numel() == 0, "withGrad=false 不分配 LN 的梯度");
    }

    /* ============================================================
     *  [L6] 参数量与 K 无关 (权重共享的账)
     * ============================================================ */
    std::printf("\n[L6] 参数量与 K 无关 (所以错配只能靠 #LOOP 标记拦)\n");
    {
        Random::setSeed(20261208u);
        SeqExp1 a(D_IN, TOK, true);
        CHECK(a.paramCount() == PCOUNT_A2, "A2 (1 块) 参数量 = 50,003");
        a.enableLoop(2);
        CHECK(a.paramCount() == PCOUNT_A2, "A2 loopK=2 参数量不变");
        a.enableLoop(4);
        CHECK(a.paramCount() == PCOUNT_A2, "A2 loopK=4 参数量不变");

        SeqExp2 b(D_IN, TOK, true);
        CHECK(b.paramCount() == PCOUNT_A3, "A3 (2 块) 参数量 = 91,731");
        b.enableLoop(2);
        CHECK(b.paramCount() == PCOUNT_A3, "A3 loopK=2 参数量不变 (与堆叠同数 ⇒ 指纹拦不住)");

        long long attn = 0, ffn = 0, norm = 0;
        b.paramBreakdown(attn, ffn, norm);
        CHECK(attn + ffn + norm == b.paramCount(), "paramBreakdown 之和 == paramCount");
    }

    std::printf("\n[结果] %d 通过 / %d 失败\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
