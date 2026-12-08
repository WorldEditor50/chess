/*
 * probe_fp16_parity_main.cpp —— FP16 旁挂副本的 **parity 闸门**（2026-12 R1.9）
 * ============================================================================
 *
 * 背景: `chinesechess/docs/llm_asm_borrow_plan_2026_12.md` Part 13 的 profile 结论 —— 每模拟 84%(探针口径)
 * / 67%(bench 口径) 是一次前向，而那一次前向是**纯带宽**（TB 专家 49.4 MB ÷ 4.57 ms
 * ≈ 10.8 GB/s，算力只用了峰值 0.2%）。⇒ 唯一能线性放大的杠杆是**少读字节**。
 *
 * 本探针验证方案 1「**FP16 旁挂副本**」：
 *   * 权重另存一份 fp16（**不动** `.wgt` v2 文本格式、不动存量文件）；
 *   * 只在**推理加载**时把 fp16 还原成 float（等价于"权重按 fp16 存、用时转 float"）；
 *   * 因为 fp32→fp16 有损，它**必然改数值** ⇒ 必须过 parity 闸门而不是"指纹不变"。
 *
 * 数值上的关键观察（决定了本探针的做法）：**旁挂副本的效果 == 把权重就地 round-to-fp16**
 * （存 fp16、载入转 float 得到的正是 `float(half(w))`）。所以本探针不需要真的改存储层：
 *   ① 把权重文件按 v2 格式读出 → 每个 float 做 fp16 往返 → 写一份 `_fp16` 旁挂文件；
 *   ② 用两个 agent（fp32 / fp16）在**同一批局面**上比策略与价值；
 *   ③ 再比**真的 MCTS 决策**（`selectMove` 的选点）。
 * 这样既拿到了 parity 读数，又不需要先动生产代码。
 *
 * 口径（与 Part 5 的建议一致）:
 *   * 策略 argmax 一致率（合法着法集合内）—— 主指标；
 *   * `max|Δp|` / `max|Δv|` / probs 余弦 —— 幅度指标；
 *   * `selectMove` 选点一致率 —— **真正决定棋局的那一层**；
 *   * 权重字节数之比 —— 前向耗时比的上界（带宽受限 ⇒ 时间 ∝ 字节）。
 *
 * 运行:
 *   cmake --build <build> --target probe_fp16_parity
 *   <build>/probe_fp16_parity.exe                      # 随机初始化权重（最快，只验数值敏感性）
 *   <build>/probe_fp16_parity.exe --load=weights/ppomcts_agent.dat --positions=12
 *
 * 结论写回 chinesechess/docs/llm_asm_borrow_plan_2026_12.md Part 14。
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include <random>
#include <chrono>
#include <algorithm>
#include <functional>
#include <cstdint>
#include <immintrin.h>

#include "chess.h"
#include "ppomcts_agent.h"
#include "rl/tensor.hpp"
#include "rl/tensor_codec.hpp"   /* codec::parseLine / v2Payload / base64* / crc32 */

namespace {

double now_ms()
{
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

/* 4 个 float 一组做 fp32→fp16→fp32 往返（= "权重存 fp16、用时转 float" 的结果） */
inline void roundToFp16(float *p, std::size_t n, std::size_t &nChanged, std::size_t &nInf,
                        std::size_t &nZeroed, double &maxRel)
{
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m128 v = _mm_loadu_ps(p + i);
        const __m128i h = _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
        const __m128 r = _mm_cvtph_ps(h);
        float out[4];
        _mm_storeu_ps(out, r);
        for (int t = 0; t < 4; t++) {
            const float a = p[i + (std::size_t)t];
            const float b = out[t];
            if (a != b) {
                nChanged++;
                if (std::isinf(b)) { nInf++; }
                if (b == 0.0f && a != 0.0f) { nZeroed++; }
                if (a != 0.0f) {
                    const double rel = std::fabs((double)b - (double)a) / std::fabs((double)a);
                    if (rel > maxRel) { maxRel = rel; }
                }
            }
            p[i + (std::size_t)t] = b;
        }
    }
    for (; i < n; i++) {
        const __m128 v = _mm_set_ss(p[i]);
        const __m128i h = _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
        const float b = _mm_cvtss_f32(_mm_cvtph_ps(h));
        const float a = p[i];
        if (a != b) {
            nChanged++;
            if (std::isinf(b)) { nInf++; }
            if (b == 0.0f && a != 0.0f) { nZeroed++; }
            if (a != 0.0f) {
                const double rel = std::fabs((double)b - (double)a) / std::fabs((double)a);
                if (rel > maxRel) { maxRel = rel; }
            }
        }
        p[i] = b;
    }
}

struct RoundTripStat {
    std::size_t tensors = 0, values = 0, changed = 0, inf = 0, zeroed = 0;
    double maxRel = 0.0;
    std::size_t bytesSrc = 0, bytesDst = 0;
    bool ok = false;
};

/*
 * 把 v2 文本权重文件逐行改写：张量行按 fp16 往返后重新 base64 + CRC32。
 * 非张量行（`CHWGT2` 头 / `#` 标记行 / 空行）**原样保留**（`codec::parseLine` 判不出来）。
 */
RoundTripStat roundTripFile(const std::string &src, const std::string &dst, bool doRound)
{
    RoundTripStat st;
    std::FILE *fi = std::fopen(src.c_str(), "rb");
    if (!fi) { std::printf("  [FAIL] 打不开 %s\n", src.c_str()); return st; }
    std::FILE *fo = std::fopen(dst.c_str(), "wb");
    if (!fo) { std::fclose(fi); std::printf("  [FAIL] 写不了 %s\n", dst.c_str()); return st; }

    std::string line, out;
    std::vector<unsigned char> raw;
    const double t0 = now_ms();
    std::size_t lineNo = 0;
    while (true) {
        /* 逐行读（权重行可能有几十 MB，getline 会扩容，但只保留一行） */
        line.clear();
        int ch;
        bool got = false;
        while ((ch = std::fgetc(fi)) != EOF) {
            got = true;
            if (ch == '\n') { break; }
            if (ch != '\r') { line.push_back((char)ch); }
        }
        if (!got && line.empty()) { break; }
        lineNo++;

        RL::codec::LineView lv;
        const bool isTensor = RL::codec::parseLine(line.data(), line.size(), lv) && lv.v2;
        if (!isTensor) {
            /* 元信息 / 空行：原样写回（保留换行） */
            std::fwrite(line.data(), 1, line.size(), fo);
            std::fputc('\n', fo);
            st.bytesDst += line.size() + 1;
            st.bytesSrc += line.size() + 1;
            if (std::feof(fi)) { break; }
            continue;
        }

        const char *payload = RL::codec::v2Payload(lv);
        const std::size_t plen = RL::codec::v2PayloadLen(lv);
        /* 张量元素个数 = CRC 校验通过时的解码字节数 / 4；先按 payload 长度估 */
        const std::size_t groups = plen / 4;
        std::size_t rawBytes = groups * 3;
        if (rawBytes == 0) { std::fprintf(stderr, "  [FAIL] 第 %zu 行 payload 太短\n", lineNo); break; }
        /* 尾部 '=' 的个数决定真实字节数 */
        if (plen >= 1 && payload[plen - 1] == '=') { rawBytes -= 1; }
        if (plen >= 2 && payload[plen - 2] == '=') { rawBytes -= 1; }
        raw.assign(rawBytes, 0);
        if (!RL::codec::base64DecodeInto(payload, plen, raw.data(), rawBytes, lv.crcWant)) {
            std::fprintf(stderr, "  [FAIL] 第 %zu 行 base64/CRC 解码失败（跳过该行，原样写回）\n", lineNo);
            std::fwrite(line.data(), 1, line.size(), fo);
            std::fputc('\n', fo);
            continue;
        }
        const std::size_t nFloats = rawBytes / sizeof(float);
        float *vals = reinterpret_cast<float *>(raw.data());
        if (doRound) { roundToFp16(vals, nFloats, st.changed, st.inf, st.zeroed, st.maxRel); }
        st.tensors++;
        st.values += nFloats;

        const std::uint32_t crc = RL::codec::crc32(raw.data(), rawBytes);
        const std::string b64 = RL::codec::base64Encode(raw.data(), rawBytes);
        std::string shape(line.data(), (std::size_t)(RL::codec::v2Payload(lv) - line.data()));
        /* shape 段已经含 "b64:<crc8>:"，这里要重写 CRC ⇒ 截到第一个 '|' 之后重建 */
        const std::size_t bar = line.find('|');
        out.assign(line.data(), bar + 1);
        char hdr[32];
        std::snprintf(hdr, sizeof(hdr), "b64:%08x:", (unsigned)crc);
        out += hdr;
        out += b64;
        std::fwrite(out.data(), 1, out.size(), fo);
        std::fputc('\n', fo);
        st.bytesSrc += line.size() + 1;
        st.bytesDst += out.size() + 1;
        (void)shape;
        if (std::feof(fi)) { break; }
    }
    std::fclose(fi);
    std::fclose(fo);
    st.ok = (st.tensors > 0);
    std::printf("  %s -> %s: %zu 张量 / %zu 值, 改了 %zu 个 (%.1f%%), inf %zu, 变 0 %zu, max rel %.2e\n",
                src.c_str(), dst.c_str(), st.tensors, st.values, st.changed,
                st.values ? 100.0 * (double)st.changed / (double)st.values : 0.0,
                st.inf, st.zeroed, st.maxRel);
    std::printf("      字节: %zu MB -> %zu MB (%.2fx)  用时 %.1f s\n",
                st.bytesSrc >> 20, st.bytesDst >> 20,
                st.bytesSrc ? (double)st.bytesSrc / (double)st.bytesDst : 0.0,
                (now_ms() - t0) / 1000.0);
    return st;
}

void openingFor(Chess &c, int plies, unsigned seed)
{
    c.reset();
    std::mt19937 rng(seed);
    int turn = Stone::COLOR_RED;
    for (int i = 0; i < plies; i++) {
        std::vector<Step *> legal;
        c.sample(turn, legal);
        if (legal.empty()) { Steps::instance().put(legal); return; }
        std::uniform_int_distribution<std::size_t> pick(0, legal.size() - 1);
        const Step chosen(*legal[pick(rng)]);
        Steps::instance().put(legal);
        double dummy = 0.0;
        c.moveForward(&chosen, dummy);
        turn = (turn == Stone::COLOR_RED) ? Stone::COLOR_BLACK : Stone::COLOR_RED;
    }
}

}  // namespace

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);

    std::string loadPrefix;
    int positions = 12;
    int sims = 80;
    bool control = false;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        auto val = [&](const char *k) -> const char * {
            const std::size_t n = std::strlen(k);
            return (std::strncmp(a, k, n) == 0) ? (a + n) : nullptr;
        };
        if (const char *v = val("--load="))     { loadPrefix = v; }
        else if (const char *v = val("--positions=")) { positions = std::atoi(v); }
        else if (const char *v = val("--sims="))      { sims = std::atoi(v); }
        else if (const char *v = val("--control="))   { control = (std::atoi(v) != 0); }
    }
    if (positions <= 0) { positions = 1; }

    std::printf("=== probe_fp16_parity — FP16 旁挂副本的 parity 闸门 ===\n");
#if defined(__AVX2__)
    std::printf("[ISA] AVX2    ");
#else
    std::printf("[ISA] SSE2 基线    ");
#endif
    std::printf("权重=%s  局面=%d  selectMove sims=%d\n\n",
                loadPrefix.empty() ? "(随机初始化)" : loadPrefix.c_str(), positions, sims);

    RL::Random::setSeed(20241201u);

    /* ---------------- ① 造一个 agent 并把权重落盘（v2 文本） ---------------- */
    Chess cA;
    openingFor(cA, 2, 424242u);
    const unsigned ctorSeed = 20241201u;
    RL::Random::setSeed(ctorSeed);
    PPOMCTSAgent base(cA, 64, 0.99f, 0.001f, 1.414f);

    const std::string tmpPref = "fp16parity_tmp";
    const std::string tmpActor = tmpPref + "_actor";
    const std::string tmpCritic = tmpPref + "_critic";
    const std::string h16Actor = tmpPref + "_fp16_actor";
    const std::string h16Critic = tmpPref + "_fp16_critic";

    if (!loadPrefix.empty()) {
        const double t0 = now_ms();
        if (!base.loadModel(loadPrefix)) {
            std::printf("[FAIL] loadModel(%s) 失败\n", loadPrefix.c_str());
            return 1;
        }
        std::printf("[1] 载入真实权重 %s (%.1f s)\n", loadPrefix.c_str(), (now_ms() - t0) / 1000.0);
        /*
           [2026-12 R1.9 修] 这里**不能直接改写原始权重文件** —— `weights/*.dat_actor`
           里除了 222 个张量行还有别的内容（实测: 文件 530 MiB, 而 222 个张量行的
           base64 合计只有 266 MiB），我的逐行改写会把后者当"非张量行"原样拷贝、
           同时把它前面的张量行读错位。改成先 `saveModel()` 落一份**规范格式**，
           再对那份做往返 —— 与随机权重那条路径完全一致（那条路径已经验证过）。
        */
        const double ts = now_ms();
        if (!base.saveModel(tmpPref)) { std::printf("[FAIL] saveModel 失败\n"); return 1; }
        std::printf("    已存一份规范格式 %s (%.1f s)\n", tmpPref.c_str(), (now_ms() - ts) / 1000.0);
        std::printf("[2] 生成 fp16 旁挂副本 (规范格式 → 就地 fp16 往返 → 新文件)\n");
        const RoundTripStat a = roundTripFile(tmpActor, h16Actor, !control);
        const RoundTripStat b = roundTripFile(tmpCritic, h16Critic, !control);
        if (!a.ok || !b.ok) { std::printf("[FAIL] 旁挂副本生成失败\n"); return 1; }
        std::printf("      合计前向权重字节: %.1f MB -> %.1f MB (%.2fx)\n\n",
                    (double)(a.bytesSrc + b.bytesSrc) / 1048576.0,
                    (double)(a.bytesDst + b.bytesDst) / 1048576.0,
                    (double)(a.bytesSrc + b.bytesSrc) / (double)(a.bytesDst + b.bytesDst));
    } else {
        const double t0 = now_ms();
        if (!base.saveModel(tmpPref)) { std::printf("[FAIL] saveModel 失败\n"); return 1; }
        std::printf("[1] 随机权重落盘 %s (%.1f s)\n", tmpPref.c_str(), (now_ms() - t0) / 1000.0);
        std::printf("[2] 生成 fp16 旁挂副本\n");
        const RoundTripStat a = roundTripFile(tmpActor, h16Actor, !control);
        const RoundTripStat b = roundTripFile(tmpCritic, h16Critic, !control);
        if (!a.ok || !b.ok) { std::printf("[FAIL] 旁挂副本生成失败\n"); return 1; }
        std::printf("      合计前向权重字节: %.1f MB -> %.1f MB (%.2fx)\n\n",
                    (double)(a.bytesSrc + b.bytesSrc) / 1048576.0,
                    (double)(a.bytesDst + b.bytesDst) / 1048576.0,
                    (double)(a.bytesSrc + b.bytesSrc) / (double)(a.bytesDst + b.bytesDst));
    }

    /* ---------------- ③ 第二个 agent：从 fp16 副本载入 ---------------- */
    Chess cB;
    openingFor(cB, 2, 424242u);
    RL::Random::setSeed(ctorSeed);
    PPOMCTSAgent half(cB, 64, 0.99f, 0.001f, 1.414f);
    {
        const double t0 = now_ms();
        const std::string h16Pref = tmpPref + "_fp16";
        if (!half.loadModel(h16Pref)) {
            std::printf("[FAIL] 从 fp16 副本载入失败 (%s)\n", h16Pref.c_str());
            return 1;
        }
        std::printf("[3] 从 fp16 副本载入 (%.1f s)\n\n", (now_ms() - t0) / 1000.0);
    }

    /* ---------------- ④ parity: 策略 / 价值 / 决策 ----------------
       分三**相**记录再比对（不在同一循环里交错调用两个 agent）:
         为什么: 第一版交错调用 (base.encode → half.encode → base.value → half.value …)
         在**对照通道**(两边权重逐字节相同)下就出现 cos 0.26–0.53, 说明两个 agent
         之间会通过进程级全局状态互相污染 (`Steps::instance()` 的步池、`RL::Random`
         流、RL 内核的静态暂存)。分相记录就没有这个问题 —— 一相里只碰一个 agent。
       这也与本仓库"配对测法"的纪律一致: 先各自录, 再比。
       ------------------------------------------------------------------ */
    struct Rec {
        bool   ok = false;
        std::size_t branch = 0;
        int    arg = -1;
        double v = 0.0;
        double maxP = 0.0, secondP = 0.0;
        std::vector<float> p;
    };

    RL::Tensor st((std::size_t)1710, 1);
    std::vector<Step *> legal;
    std::vector<int> idx;

    auto record = [&](PPOMCTSAgent &ag, Chess &board, int i, Rec &r) {
        openingFor(board, 2 + (i % 6), 1000u + (unsigned)i * 7919u);
        const int turn = board.sideToMove;
        ag.encodeStateFor(turn, st);
        /* ⚠ `chess.sample()` 是**追加**语义 ⇒ `legal` 必须先清空, 否则合法集会被
           跨局面累积（第一版就是这样: 第二个 agent 的 branch 从 41 涨到 201） */
        Steps::instance().put(legal);
        legal.clear();
        ag.getLegalActionsBare(turn, legal, idx);
        Steps::instance().put(legal);
        legal.clear();
        r.branch = idx.size();
        r.v = (double)ag.ppo.value(st);
        r.p.clear();
        r.ok = ag.ppo.actionMasked(st, idx, r.p) && !r.p.empty();
        if (r.ok) {
            int best = 0;
            for (std::size_t k = 1; k < r.p.size(); k++) { if (r.p[k] > r.p[(std::size_t)best]) { best = (int)k; } }
            r.arg = best;
            std::vector<float> srt = r.p;
            std::sort(srt.begin(), srt.end(), std::greater<float>());
            r.maxP = srt[0];
            r.secondP = (srt.size() > 1) ? (double)srt[1] : 0.0;
        }
    };

    std::vector<Rec> ra((std::size_t)positions), rb((std::size_t)positions);
    std::printf("[4] parity 相 1/3: fp32 权重侧记录\n");
    for (int i = 0; i < positions; i++) { record(base, cA, i, ra[(std::size_t)i]); }
    std::printf("    相 2/3: fp16 权重侧记录\n");
    for (int i = 0; i < positions; i++) { record(half, cB, i, rb[(std::size_t)i]); }

    std::printf("\n    %-5s %-7s %10s %10s %10s %8s  %s\n",
                "pos", "分支", "max|dp|", "max|dv|", "argmax", "cos(p)", "top1/top2 (fp32)");
    std::size_t nArgSame = 0, nArgTotal = 0, nValueClose = 0;
    double maxDp = 0.0, maxDv = 0.0, minCos = 1.0;
    for (int i = 0; i < positions; i++) {
        const Rec &A = ra[(std::size_t)i];
        const Rec &B = rb[(std::size_t)i];
        double dp = 0.0, cos = 1.0;
        bool argSame = false;
        if (A.ok && B.ok && A.p.size() == B.p.size()) {
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (std::size_t k = 0; k < A.p.size(); k++) {
                dp = std::max(dp, (double)std::fabs(A.p[k] - B.p[k]));
                dot += (double)A.p[k] * (double)B.p[k];
                na += (double)A.p[k] * (double)A.p[k];
                nb += (double)B.p[k] * (double)B.p[k];
            }
            cos = (na > 0 && nb > 0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
            minCos = std::min(minCos, cos);
            argSame = (A.arg == B.arg);
            nArgTotal++;
            if (argSame) { nArgSame++; }
        }
        const double dv = std::fabs(A.v - B.v);
        maxDp = std::max(maxDp, dp);
        maxDv = std::max(maxDv, dv);
        if (dv < 1e-6) { nValueClose++; }
        std::printf("    %-5d %-7zu %10.2e %10.2e %10s %8.5f  %.4f/%.4f  [ok=%d/%d sz=%zu/%zu arg=%d/%d]\n",
                    i, A.branch, dp, dv, argSame ? "同" : "异", cos, A.maxP, A.secondP,
                    (int)A.ok, (int)B.ok, A.p.size(), B.p.size(), A.arg, B.arg);
    }

    /* 相 3/3: 真的 MCTS 决策（每相里仍只碰一个 agent） */
    std::printf("\n[5] parity 相 3/3: MCTS 选点（各自 %d 模拟）\n", sims);
    std::vector<Step> mvA((std::size_t)positions), mvB((std::size_t)positions);
    for (int i = 0; i < positions; i++) {
        openingFor(cA, 2 + (i % 6), 1000u + (unsigned)i * 7919u);
        mvA[(std::size_t)i] = base.selectMove(cA.sideToMove, sims, 0.0f);
    }
    for (int i = 0; i < positions; i++) {
        openingFor(cB, 2 + (i % 6), 1000u + (unsigned)i * 7919u);
        mvB[(std::size_t)i] = half.selectMove(cB.sideToMove, sims, 0.0f);
    }
    std::size_t sameMove = 0, moveTotal = 0;
    for (int i = 0; i < positions; i++) {
        const Step &a = mvA[(std::size_t)i];
        const Step &b = mvB[(std::size_t)i];
        if (!a.valid || !b.valid) { continue; }
        moveTotal++;
        const bool same = (a.pos.x == b.pos.x && a.pos.y == b.pos.y &&
                           a.nextPos.x == b.nextPos.x && a.nextPos.y == b.nextPos.y);
        if (same) { sameMove++; }
    }
    const double moveAgree = moveTotal ? 100.0 * (double)sameMove / (double)moveTotal : 0.0;
    /* ---------- ⑥ 生产路径: fp16 **常驻**（RL::Random::setFp16Resident）----------
       [2026-12 R1.10] 上面前三步验的是"权重文件往返"；真正落地的是本步:
       同一个 agent 从**同一份 fp32 权重文件**载入，只是载入时把各 FC 层的权重
       另存一份 fp16（常驻），前向走 gemvHalf（vcvtph2ps 现场转 float）。
       这里同时给出**耗时**（这是"少读一半字节"唯一能量到的地方）与前向 parity。
       ------------------------------------------------------------------ */
    std::printf("\n[6] fp16 常驻（生产路径）: 与 fp32 常驻比 parity + 前向耗时\n");
    {
        Chess cR;
        openingFor(cR, 2, 424242u);
        RL::Random::setSeed(ctorSeed);
        PPOMCTSAgent res(cR, 64, 0.99f, 0.001f, 1.414f);
        /* [2026-12 R1.14] 位宽是**每 agent 一份**（R1.14 之后全局开关会被 agent 的成员覆盖）*/
        res.useFp16Resident = true;
        const bool okR = loadPrefix.empty() ? res.loadModel(tmpPref)
                                            : res.loadModel(loadPrefix);
        if (!okR) { std::printf("    [FAIL] fp16 常驻 agent 载入失败\n"); }
        else {
            /* 前向耗时: 同一个 state，两个 agent 各跑 N 次取最优 */
            RL::Tensor s1((std::size_t)1710, 1);
            openingFor(cA, 2, 1000u);
            base.encodeStateFor(cA.sideToMove, s1);
            auto bench = [](std::function<double()> fn, int reps) {
                double best = 1e30;
                for (int r = 0; r < 3; r++) {
                    const double t0 = now_ms();
                    for (int i = 0; i < reps; i++) { (void)fn(); }
                    const double dt = now_ms() - t0;
                    if (dt < best) { best = dt; }
                }
                return best / (double)reps;
            };
            const double tF32 = bench([&] { return (double)base.ppo.value(s1); }, 20);
            const double tF16 = bench([&] { return (double)res.ppo.value(s1); }, 20);
            std::printf("    critic 前向: fp32 %.3f ms  vs  fp16 常驻 %.3f ms  =>  %.2fx\n",
                        tF32, tF16, (tF16 > 0.0) ? tF32 / tF16 : 0.0);

            /* parity: 同一批局面上比策略/价值 */
            std::printf("    %-5s %10s %10s %10s %8s\n", "pos", "max|dp|", "max|dv|", "argmax", "cos(p)");
            std::size_t same = 0, tot = 0;
            double mdp = 0.0, mdv = 0.0, mncos = 1.0;
            for (int i = 0; i < positions; i++) {
                Rec A, C;
                record(base, cA, i, A);
                record(res, cR, i, C);
                double dp = 0.0, cos = 1.0;
                bool ag = false;
                if (A.ok && C.ok && A.p.size() == C.p.size()) {
                    double dot2 = 0.0, na2 = 0.0, nb2 = 0.0;
                    for (std::size_t k = 0; k < A.p.size(); k++) {
                        dp = std::max(dp, (double)std::fabs(A.p[k] - C.p[k]));
                        dot2 += (double)A.p[k] * (double)C.p[k];
                        na2 += (double)A.p[k] * (double)A.p[k];
                        nb2 += (double)C.p[k] * (double)C.p[k];
                    }
                    cos = (na2 > 0 && nb2 > 0) ? dot2 / (std::sqrt(na2) * std::sqrt(nb2)) : 0.0;
                    mncos = std::min(mncos, cos);
                    ag = (A.arg == C.arg);
                    tot++;
                    if (ag) { same++; }
                }
                const double dv = std::fabs(A.v - C.v);
                mdp = std::max(mdp, dp);
                mdv = std::max(mdv, dv);
                if (i < 8) {
                    std::printf("    %-5d %10.2e %10.2e %10s %8.5f\n", i, dp, dv,
                                ag ? "同" : "异", cos);
                }
            }
            std::printf("    小计: argmax 一致 %zu/%zu、max|dp|=%.2e、max|dv|=%.2e、最差 cos=%.7f\n",
                        same, tot, mdp, mdv, mncos);
        }
    }

    /* ---------- ⑦ 生产路径: INT8 / Q8_0 **常驻**（R1.13） ---------- */
    std::printf("\n[7] Q8_0 常驻（生产路径）: 与 fp32 常驻比 parity + 前向耗时\n");
    {
        Chess cQ;
        openingFor(cQ, 2, 424242u);
        RL::Random::setSeed(ctorSeed);
        PPOMCTSAgent qz(cQ, 64, 0.99f, 0.001f, 1.414f);
        qz.useQ8Resident = true;
        const double tLoad = now_ms();
        const bool okQ = loadPrefix.empty() ? qz.loadModel(tmpPref) : qz.loadModel(loadPrefix);
        if (!okQ) { std::printf("    [FAIL] Q8 常驻 agent 载入失败\n"); }
        else {
            std::printf("    （含权重量化耗时 %.1f s）\n", (now_ms() - tLoad) / 1000.0);
            RL::Tensor s1((std::size_t)1710, 1);
            openingFor(cA, 2, 1000u);
            base.encodeStateFor(cA.sideToMove, s1);
            auto bench2 = [](std::function<double()> fn, int reps) {
                double best = 1e30;
                for (int r = 0; r < 3; r++) {
                    const double t0 = now_ms();
                    for (int i = 0; i < reps; i++) { (void)fn(); }
                    const double dt = now_ms() - t0;
                    if (dt < best) { best = dt; }
                }
                return best / (double)reps;
            };
            const double t32 = bench2([&] { return (double)base.ppo.value(s1); }, 20);
            const double tq8 = bench2([&] { return (double)qz.ppo.value(s1); }, 20);
            std::printf("    critic 前向: fp32 %.3f ms  vs  Q8 %0.3f ms  =>  %.2fx\n",
                        t32, tq8, (tq8 > 0.0) ? t32 / tq8 : 0.0);

            std::printf("    %-5s %10s %10s %10s %8s\n", "pos", "max|dp|", "max|dv|", "argmax", "cos(p)");
            std::size_t same = 0, tot = 0;
            double mdp = 0.0, mdv = 0.0, mncos = 1.0;
            for (int i = 0; i < positions; i++) {
                Rec A, C;
                record(base, cA, i, A);
                record(qz, cQ, i, C);
                double dp = 0.0, cos = 1.0;
                bool ag = false;
                if (A.ok && C.ok && A.p.size() == C.p.size()) {
                    double dot2 = 0.0, na2 = 0.0, nb2 = 0.0;
                    for (std::size_t k = 0; k < A.p.size(); k++) {
                        dp = std::max(dp, (double)std::fabs(A.p[k] - C.p[k]));
                        dot2 += (double)A.p[k] * (double)C.p[k];
                        na2 += (double)A.p[k] * (double)A.p[k];
                        nb2 += (double)C.p[k] * (double)C.p[k];
                    }
                    cos = (na2 > 0 && nb2 > 0) ? dot2 / (std::sqrt(na2) * std::sqrt(nb2)) : 0.0;
                    mncos = std::min(mncos, cos);
                    ag = (A.arg == C.arg);
                    tot++;
                    if (ag) { same++; }
                }
                const double dv = std::fabs(A.v - C.v);
                mdp = std::max(mdp, dp);
                mdv = std::max(mdv, dv);
                if (i < 8) {
                    std::printf("    %-5d %10.2e %10.2e %10s %8.5f\n", i, dp, dv,
                                ag ? "同" : "异", cos);
                }
            }
            std::printf("    小计: argmax 一致 %zu/%zu、max|dp|=%.2e、max|dv|=%.2e、最差 cos=%.7f\n",
                        same, tot, mdp, mdv, mncos);
        }
    }

    /* ---------- ⑧ 向量化 softmax（R1.18 / Part 20 A6）----------
       [2026-12 R1.18] 与 fp16/q8 不同，这一项**不改权重**，只把 softmax 里的标量
       `std::exp` 换成 8 宽的 Cephes exp（`simdops::exp`）。它不是量化，精度对照
       fp64 反而更好（见 probe_softmax_vec 的 [A2]），但它**会改 fp32 舍入**，
       所以同样要过这道闸门：策略/价值/真的 MCTS 选点三件一起看。
       同一个 `base` agent、同一份权重，只翻全局开关 ⇒ 这是最干净的对照。
       ------------------------------------------------------------------ */
    std::printf("\n[8] 向量化 softmax（CHESS_SOFTMAX_VEC）: 与标量 libm exp 比 parity + 前向耗时\n");
    {
        const bool oldFlag = RL::simdops::softmaxVec();
        auto bench3 = [](std::function<double()> fn, int reps) {
            double best = 1e30;
            for (int r = 0; r < 3; r++) {
                const double t0 = now_ms();
                for (int i = 0; i < reps; i++) { (void)fn(); }
                const double dt = now_ms() - t0;
                if (dt < best) { best = dt; }
            }
            return best / (double)reps;
        };
        RL::Tensor s1((std::size_t)1710, 1);
        openingFor(cA, 2, 1000u);
        base.encodeStateFor(cA.sideToMove, s1);
        RL::simdops::setSoftmaxVec(false);
        const double tScal = bench3([&] { return (double)base.ppo.value(s1); }, 20);
        RL::simdops::setSoftmaxVec(true);
        const double tVec = bench3([&] { return (double)base.ppo.value(s1); }, 20);
        std::printf("    critic 前向: 标量 %.3f ms  vs  向量 %.3f ms  =>  %.3fx\n",
                    tScal, tVec, (tVec > 0.0) ? tScal / tVec : 0.0);

        std::printf("    %-5s %10s %10s %10s %8s\n", "pos", "max|dp|", "max|dv|", "argmax", "cos(p)");
        std::size_t same8 = 0, tot8 = 0;
        double mdp8 = 0.0, mdv8 = 0.0, mncos8 = 1.0;
        for (int i = 0; i < positions; i++) {
            Rec A, C;
            RL::simdops::setSoftmaxVec(false);
            record(base, cA, i, A);
            RL::simdops::setSoftmaxVec(true);
            record(base, cA, i, C);
            double dp = 0.0, cos = 1.0;
            bool ag = false;
            if (A.ok && C.ok && A.p.size() == C.p.size()) {
                double dot2 = 0.0, na2 = 0.0, nb2 = 0.0;
                for (std::size_t k = 0; k < A.p.size(); k++) {
                    dp = std::max(dp, (double)std::fabs(A.p[k] - C.p[k]));
                    dot2 += (double)A.p[k] * (double)C.p[k];
                    na2 += (double)A.p[k] * (double)A.p[k];
                    nb2 += (double)C.p[k] * (double)C.p[k];
                }
                cos = (na2 > 0 && nb2 > 0) ? dot2 / (std::sqrt(na2) * std::sqrt(nb2)) : 0.0;
                mncos8 = std::min(mncos8, cos);
                ag = (A.arg == C.arg);
                tot8++;
                if (ag) { same8++; }
            }
            const double dv = std::fabs(A.v - C.v);
            mdp8 = std::max(mdp8, dp);
            mdv8 = std::max(mdv8, dv);
            if (i < 8) {
                std::printf("    %-5d %10.2e %10.2e %10s %8.5f\n", i, dp, dv,
                            ag ? "同" : "异", cos);
            }
        }
        std::printf("    小计: argmax 一致 %zu/%zu、max|dp|=%.2e、max|dv|=%.2e、最差 cos=%.7f\n",
                    same8, tot8, mdp8, mdv8, mncos8);

        /* 真的 MCTS 决策：同一 agent、同一批局面与种子，只翻开关 */
        std::vector<Step> m8A((std::size_t)positions), m8B((std::size_t)positions);
        RL::simdops::setSoftmaxVec(false);
        for (int i = 0; i < positions; i++) {
            openingFor(cA, 2 + (i % 6), 1000u + (unsigned)i * 7919u);
            m8A[(std::size_t)i] = base.selectMove(cA.sideToMove, sims, 0.0f);
        }
        RL::simdops::setSoftmaxVec(true);
        for (int i = 0; i < positions; i++) {
            openingFor(cA, 2 + (i % 6), 1000u + (unsigned)i * 7919u);
            m8B[(std::size_t)i] = base.selectMove(cA.sideToMove, sims, 0.0f);
        }
        std::size_t sameMove8 = 0, moveTotal8 = 0;
        for (int i = 0; i < positions; i++) {
            const Step &a = m8A[(std::size_t)i];
            const Step &b = m8B[(std::size_t)i];
            if (!a.valid || !b.valid) { continue; }
            moveTotal8++;
            if (a.pos.x == b.pos.x && a.pos.y == b.pos.y &&
                a.nextPos.x == b.nextPos.x && a.nextPos.y == b.nextPos.y) { sameMove8++; }
        }
        std::printf("    MCTS 选点一致率        : %.1f%%  (%zu/%zu)\n",
                    moveTotal8 ? 100.0 * (double)sameMove8 / (double)moveTotal8 : 0.0,
                    sameMove8, moveTotal8);
        RL::simdops::setSoftmaxVec(oldFlag);
    }

    /* ---------------- ⑤ 汇总 ---------------- */
    std::printf("\n=== 汇总 ===\n");
    std::printf("  策略 argmax 一致率     : %.1f%%  (%zu/%zu)\n",
                nArgTotal ? 100.0 * (double)nArgSame / (double)nArgTotal : 0.0, nArgSame, nArgTotal);
    std::printf("  MCTS 选点一致率        : %.1f%%  (%zu/%zu)\n", moveAgree, sameMove, moveTotal);
    std::printf("  价值 |dv| < 1e-6 的局面 : %zu/%d\n", nValueClose, positions);
    std::printf("  max|Δp| / max|Δv|      : %.3e / %.3e\n", maxDp, maxDv);
    std::printf("  最差 probs 余弦        : %.7f\n", minCos);
    std::printf("\n判读: 本探针只**量**不改 —— 阈值由 Part 5 的口径定（建议 argmax 一致率、\n");
    std::printf("      MCTS 选点一致率、以及 bench_anchor 的 Elo 置信区间三件一起看）。\n");
    return 0;
}
