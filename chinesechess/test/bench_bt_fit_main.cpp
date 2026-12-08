#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

/*
   ================================================================
   [2026-11 R8] Bradley-Terry 拟合: 把"两两对局"合成**一个排序**
   ================================================================
   为什么需要它 (R8 的全部理由):
   单点裁决是"一次 1 小时判一个开关"。R8 的做法是反过来 —— 把 N 支候选各训一支,
   然后**在同一批对局里两两互打**, 用 BT 一次拟合出所有相对强度。
   统计效率的来源: 每一局都被用来同时约束**两个**参数 (而不是只比较一对),
   N 支的 round-robin 有 N(N-1)/2 个组合, 但总对局数只线性增长。

   输入 (每行一对的聚合结果, `#` 开头是注释):
       <i> <j> <i胜> <j胜> <和>
   接受任意空白分隔 (空格/逗号/tab), 所以 arena 的输出可以直接粘过来。

   模型与求解:
       P(i 胜 j) = θ_i / (θ_i + θ_j)          (和棋按"半胜"计入两方的得分)
       MM (minorization-maximization) 迭代:
           θ_i ← (Σ_j s_ij) / (Σ_j n_ij / (θ_i + θ_j))
       它在 BT 似然上单调上升 (不是梯度下降, 不需要步长)。固定 Σθ = N 消除尺度不定性。
       Elo: `Elo_i − Elo_ref = −400·log10(1/p − 1)`, 其中 p = θ_i/(θ_i + θ_ref)。

   置信区间: 用 Fisher 信息的近似 (对角化, 忽略 θ 之间的相关):
       Var(ln θ_i) ≈ 1 / Σ_j n_ij · p_ij(1−p_ij)
   再把 ln θ 的区间按 400/ln10 折算成 Elo。**这是近似** (真正的联合 CI 要解信息矩阵),
   所以输出里标成 `≈95%`, 并同时给出每对的原始得分率供对照 —— 本工程的惯例是
   "读数宁可粗, 不许假装精确"。
   ================================================================ */

namespace {

struct Pair {
    int i = 0, j = 0;
    long long wi = 0, wj = 0, d = 0;
};

constexpr double kEloScale = 400.0 / 2.302585092994046;   /* 400 / ln(10) */

} // namespace

int main(int argc, char *argv[])
{
    std::string inPath;
    std::vector<std::string> names;
    for (int a = 1; a < argc; a++) {
        const std::string s = argv[a];
        if (s.rfind("--in=", 0) == 0) { inPath = s.substr(5); }
        else if (s.rfind("--name=", 0) == 0) { names.push_back(s.substr(7)); }
    }
    if (inPath.empty()) {
        std::printf("用法: bench_bt_fit --in=<pairs.txt> [--name=臂0] [--name=臂1] ...\n"
                    "  文件每行: <i> <j> <i胜> <j胜> <和>   (i/j 从 0 开始的整数下标)\n");
        return 2;
    }

    std::ifstream fin(inPath);
    if (!fin) {
        std::printf("[错误] 打不开 %s\n", inPath.c_str());
        return 2;
    }
    std::vector<Pair> pairs;
    int maxIdx = -1;
    std::string line;
    while (std::getline(fin, line)) {
        if (line.empty() || line[0] == '#') { continue; }
        for (std::size_t k = 0; k < line.size(); k++) {
            if (line[k] == ',' || line[k] == '\t') { line[k] = ' '; }
        }
        std::istringstream is(line);
        Pair p;
        if (!(is >> p.i >> p.j >> p.wi >> p.wj >> p.d)) { continue; }
        if (p.i == p.j || p.wi < 0 || p.wj < 0 || p.d < 0) { continue; }
        pairs.push_back(p);
        maxIdx = std::max(maxIdx, std::max(p.i, p.j));
    }
    if (pairs.empty()) {
        std::printf("[错误] 没有可用数据行\n");
        return 2;
    }
    const int n = maxIdx + 1;
    if ((int)names.size() < n) {
        for (int i = (int)names.size(); i < n; i++) { names.push_back("arm" + std::to_string(i)); }
    }

    /* ---- 每对的样本量矩阵与得分 ---- */
    std::vector<double> score((std::size_t)n * (std::size_t)n, 0.0);
    std::vector<double> counts((std::size_t)n * (std::size_t)n, 0.0);
    for (std::size_t k = 0; k < pairs.size(); k++) {
        const Pair &p = pairs[k];
        const double nij = (double)(p.wi + p.wj + p.d);
        /* 和棋按半胜: 对两方各记 0.5 */
        score[(std::size_t)p.i * n + p.j] += (double)p.wi + 0.5 * (double)p.d;
        score[(std::size_t)p.j * n + p.i] += (double)p.wj + 0.5 * (double)p.d;
        counts[(std::size_t)p.i * n + p.j] += nij;
        counts[(std::size_t)p.j * n + p.i] += nij;
    }

    /* ---- MM 迭代 ---- */
    std::vector<double> theta((std::size_t)n, 1.0);
    for (int it = 0; it < 2000; it++) {
        double maxDelta = 0.0;
        for (int i = 0; i < n; i++) {
            double num = 0.0, den = 0.0;
            for (int j = 0; j < n; j++) {
                if (i == j) { continue; }
                num += score[(std::size_t)i * n + j];
                const double nn = counts[(std::size_t)i * n + j];
                if (nn > 0.0) { den += nn / (theta[(std::size_t)i] + theta[(std::size_t)j]); }
            }
            if (den > 0.0 && num > 0.0) {
                const double nt = num / den;
                maxDelta = std::max(maxDelta, std::fabs(nt - theta[(std::size_t)i]));
                theta[(std::size_t)i] = nt;
            }
        }
        /* 固定 Σθ = n (BT 的尺度不定性) */
        double sum = 0.0;
        for (int i = 0; i < n; i++) { sum += theta[(std::size_t)i]; }
        if (sum > 0.0) { for (int i = 0; i < n; i++) { theta[(std::size_t)i] *= (double)n / sum; } }
        if (maxDelta < 1e-10) { break; }
    }

    /* ---- Elo (以 θ 均值几何中心为 0) 与对角 Fisher 近似 CI ---- */
    std::vector<double> elo((std::size_t)n, 0.0);
    std::vector<double> seElo((std::size_t)n, 0.0);
    double logSum = 0.0;
    for (int i = 0; i < n; i++) { logSum += std::log(theta[(std::size_t)i]); }
    const double logMean = logSum / (double)n;
    for (int i = 0; i < n; i++) {
        elo[(std::size_t)i] = kEloScale * (std::log(theta[(std::size_t)i]) - logMean);
        double info = 0.0;
        for (int j = 0; j < n; j++) {
            if (i == j) { continue; }
            const double nn = counts[(std::size_t)i * n + j];
            if (nn <= 0.0) { continue; }
            const double p = theta[(std::size_t)i] / (theta[(std::size_t)i] + theta[(std::size_t)j]);
            info += nn * p * (1.0 - p);
        }
        const double seLog = (info > 1e-9) ? (1.0 / std::sqrt(info)) : 0.0;
        seElo[(std::size_t)i] = kEloScale * seLog;
    }

    /* ---- 输出 ---- */
    std::vector<int> order((std::size_t)n);
    for (int i = 0; i < n; i++) { order[(std::size_t)i] = i; }
    std::sort(order.begin(), order.end(),
              [&](int a, int b) { return elo[(std::size_t)a] > elo[(std::size_t)b]; });
    std::printf("=== Bradley-Terry 拟合 (%zu 对, %d 支) ===\n", pairs.size(), n);
    std::printf("  %-18s %5s %5s %5s %5s %8s %16s\n",
                "臂", "局数", "胜", "和", "负", "Elo", "≈95% 区间");
    for (int k = 0; k < n; k++) {
        const int i = order[(std::size_t)k];
        long long g = 0, w = 0, dr = 0, l = 0;
        for (std::size_t q = 0; q < pairs.size(); q++) {
            const Pair &p = pairs[q];
            if (p.i == i)      { g += p.wi + p.wj + p.d; w += p.wi; dr += p.d; l += p.wj; }
            else if (p.j == i) { g += p.wi + p.wj + p.d; w += p.wj; dr += p.d; l += p.wi; }
        }
        const double half = 1.96 * seElo[(std::size_t)i];
        std::printf("  %-18s %5lld %5lld %5lld %5lld %8.1f  [%+7.1f, %+7.1f]\n",
                    names[(std::size_t)i].c_str(), g, w, dr, l,
                    elo[(std::size_t)i], elo[(std::size_t)i] - half, elo[(std::size_t)i] + half);
    }
    std::printf("  说明: 和棋按半胜计入; Elo 以各臂几何均值为 0; 区间用对角 Fisher 近似\n");
    std::printf("        (忽略 θ 之间的相关) —— 它是**粗读数**, 精确区间要解信息矩阵。\n");

    /* ---- 逐对原始得分率 + [R5] 多重比较校正 ---- */
    /*
       [2026-11 R5] 为什么必须有这一段:
       round-robin 一次比 N(N-1)/2 对。若每对都用 α=0.05 判"显著", 那么多比几次就必然撞出
       假阳 —— N=5 时有 10 对, 即使所有臂完全等价, 期望也有 10×0.05 = 0.5 个"显著"。
       而本工程的历史病正是"从一堆读数里挑出好看的那个" (见 docs 里多次记录的"全 inconclusive")。
       做法: 每对算一个两比例近似的 z (和棋按半胜), 再给两种校正:
         * Bonferroni: p_adj = min(1, p × m) —— 保守, 家族错误率 (FWER) ≤ α;
         * BH (Benjamini-Hochberg): 按 p 升序, 第 k 个的临界值是 k/m·α —— 控制错误发现率 (FDR),
           比 Bonferroni 有功效得多, 适合"筛哪几个值得再看"这种场景。
       `--correct=none` 时只打印未校正的 p (留给"我就想看原始读数"的场合, 但默认是 BH)。
    */
    std::printf("\n  ---- 逐对原始读数 + 多重比较校正 ----\n");
    struct Test { std::size_t q; double z; double p; double pAdj; bool sig; };
    std::vector<Test> tests;
    for (std::size_t q = 0; q < pairs.size(); q++) {
        const Pair &p = pairs[q];
        const double nn = (double)(p.wi + p.wj + p.d);
        const double si = (nn > 0.0) ? (((double)p.wi + 0.5 * (double)p.d) / nn) : 0.5;
        /* Var(单局得分) ≈ 0.25 × (胜率 + 负率) (和棋贡献 0 方差) */
        const double pw = (double)p.wi / (nn > 0.0 ? nn : 1.0);
        const double pl = (double)p.wj / (nn > 0.0 ? nn : 1.0);
        const double varX = 0.25 * (pw + pl);
        const double se = (nn > 0.0 && varX > 1e-12) ? std::sqrt(varX / nn) : 0.0;
        const double z = (se > 1e-12) ? ((si - 0.5) / se) : 0.0;
        const double p2 = 2.0 * (1.0 - 0.5 * (1.0 + std::erf(std::fabs(z) / std::sqrt(2.0))));
        Test t;
        t.q = q; t.z = z; t.p = p2; t.pAdj = p2; t.sig = false;
        tests.push_back(t);
    }
    const std::size_t m = tests.size();
    const char *corr = "bh";
    for (int a = 1; a < argc; a++) {
        const std::string s = argv[a];
        if (s.rfind("--correct=", 0) == 0) { corr = (s.substr(10) == "none") ? "none"
                                                 : (s.substr(10) == "bonferroni") ? "bonferroni" : "bh"; }
    }
    if (std::strcmp(corr, "bonferroni") == 0) {
        for (std::size_t k = 0; k < m; k++) {
            tests[k].pAdj = std::min(1.0, tests[k].p * (double)m);
            tests[k].sig = (tests[k].pAdj < 0.05);
        }
    } else if (std::strcmp(corr, "bh") == 0) {
        std::vector<std::size_t> ord(m);
        for (std::size_t k = 0; k < m; k++) { ord[k] = k; }
        std::sort(ord.begin(), ord.end(),
                  [&](std::size_t a, std::size_t b) { return tests[a].p < tests[b].p; });
        double running = 1.0;
        for (std::size_t rank = m; rank > 0; rank--) {          /* 从大到小保证单调 */
            const std::size_t k = ord[rank - 1];
            const double adj = std::min(1.0, tests[k].p * (double)m / (double)rank);
            running = std::min(running, adj);
            tests[k].pAdj = running;
            tests[k].sig = (tests[k].pAdj < 0.05);
        }
    } else {
        for (std::size_t k = 0; k < m; k++) {
            tests[k].pAdj = tests[k].p;
            tests[k].sig = (tests[k].p < 0.05);
        }
    }
    for (std::size_t k = 0; k < m; k++) {
        const Pair &p = pairs[tests[k].q];
        const double nn = (double)(p.wi + p.wj + p.d);
        const double si = (nn > 0.0) ? (((double)p.wi + 0.5 * (double)p.d) / nn) : 0.5;
        std::printf("  %-16s vs %-16s  %3lld-%3lld-%3lld  i 得分率 %5.1f%%  z=%+5.2f  p=%.4f  "
                    "p_adj=%.4f  %s\n",
                    names[(std::size_t)p.i].c_str(), names[(std::size_t)p.j].c_str(),
                    p.wi, p.d, p.wj, 100.0 * si, tests[k].z, tests[k].p, tests[k].pAdj,
                    tests[k].sig ? "**显著**" : "不显著");
    }
    int sigCount = 0;
    for (std::size_t k = 0; k < m; k++) { if (tests[k].sig) { sigCount++; } }
    std::printf("  校正口径: %s | %zu 对里显著 %d 对 (α=0.05)\n", corr, m, sigCount);
    if (sigCount == 0 && std::strcmp(corr, "none") != 0) {
        std::printf("  判读: **一对都没显著** ⇒ 不要从这 %zu 对里挑\"最好的那一支\" ——\n"
                    "        不校正时 %zu 次比较的期望假阳就是 %.1f 个, 挑出来的多半是噪声。\n",
                    m, m, 0.05 * (double)m);
    }

    /*
       ================================================================
       [2026-11 R7] 阶梯单调性 (ladder): 裁决工具本身的**标定**
       ================================================================
       为什么必须做这一条: 本工程前几轮所有"某开关有没有用"的结论, 全部建立在
       "对局 + 统计"这套裁决工具上; 而那套工具**从没被标定过** ——
       如果它连一个**已知单调**的阶梯 (模拟次数 8 < 32 < 128) 都排不对,
       那么它对"两臂之差"的判读就没有意义。这是仪器的阳性对照。
       做法: `--ladder=s0,s1,...` 给每支臂一个**已知强度序** (越大越强, 允许缺省 -1 = 不参与),
       然后报三件事:
         1. Spearman ρ (BT 拟合出的 Elo vs 已知强度) + t 近似 p 值;
         2. 相邻档位之间 Elo 是否**严格递增** (违例逐个列出 —— 它们就是"仪器分辨不了");
         3. 相邻档位的 Elo 间隔与各自的 CI 宽度对比 ⇒ "这套协议能不能分辨该档差"。
       ⚠ 这是**元读数**: 它评的是协议的信息量, 不是任何一支棋力。
    */
    std::vector<double> ladder;
    for (int a = 1; a < argc; a++) {
        const std::string s = argv[a];
        if (s.rfind("--ladder=", 0) != 0) { continue; }
        const std::string body = s.substr(9);
        std::string cur;
        for (std::size_t k = 0; k <= body.size(); k++) {
            if (k == body.size() || body[k] == ',') {
                ladder.push_back(cur.empty() ? -1.0 : std::atof(cur.c_str()));
                cur.clear();
            } else {
                cur.push_back(body[k]);
            }
        }
    }
    if (!ladder.empty()) {
        if ((int)ladder.size() != n) {
            std::printf("\n  [R7] --ladder 给了 %zu 个数, 但数据里有 %d 支 ⇒ 跳过阶梯检验\n",
                        ladder.size(), n);
        } else {
            std::vector<int> idx;
            for (int i = 0; i < n; i++) {
                if (ladder[(std::size_t)i] >= 0.0) { idx.push_back(i); }
            }
            const std::size_t L = idx.size();
            std::printf("\n  ---- [R7] 阶梯单调性 (手段 = 裁决工具的阳性对照) ----\n");
            if (L < 3) {
                std::printf("  参评臂只有 %zu 支 ⇒ 至少 3 支才能谈单调性\n", L);
            } else {
                /* 强度升序 (同强度按 Elo 排, 只为了让表格好读) */
                std::sort(idx.begin(), idx.end(), [&](int a2, int b2) {
                    if (ladder[(std::size_t)a2] != ladder[(std::size_t)b2]) {
                        return ladder[(std::size_t)a2] < ladder[(std::size_t)b2];
                    }
                    return elo[(std::size_t)a2] < elo[(std::size_t)b2];
                });
                /* 1) Spearman: 秩 = 已知强度的秩 (直接就是名次, 因为已升序且要求互不相同) */
                bool ties = false;
                for (std::size_t k = 1; k < L; k++) {
                    if (ladder[(std::size_t)idx[k]] == ladder[(std::size_t)idx[k - 1]]) {
                        ties = true;
                    }
                }
                /* 1) Spearman: **带并列修正**的秩相关 (Pearson on average ranks)。
                   第一版直接用排名差算 ρ, 于是"四档 Elo 全相等"时会得到 ρ=1.0 ——
                   那是把“完全不可分辨”读成了“完美单调”。并列必须取平均秩,
                   全相等时 ρ 就是 0 (与"没有信息"一致)。 */
                int inv = 0;      /* 严格逆序: 强度更高但 Elo 更低 */
                int flat = 0;     /* 并档: Elo 间隔 ≈ 0 ⇒ 该档差不可分辨 */
                std::printf("  %-18s %8s %8s %10s %14s\n", "臂(按已知强度升序)", "已知强度",
                            "Elo", "与下档差", "≈95% 区间宽");
                for (std::size_t k = 0; k < L; k++) {
                    const int i = idx[k];
                    const double gap = (k + 1 < L)
                                           ? (elo[(std::size_t)idx[k + 1]] - elo[(std::size_t)i])
                                           : 0.0;
                    if (k + 1 < L) {
                        if (gap < -1e-9) { inv++; }
                        else if (gap <= 1e-9) { flat++; }
                    }
                    char gapBuf[32];
                    if (k + 1 < L) { std::snprintf(gapBuf, sizeof(gapBuf), "%+.1f", gap); }
                    else           { std::snprintf(gapBuf, sizeof(gapBuf), "%s", "—"); }
                    std::printf("  %-18s %8.0f %8.1f %10s %14.1f\n",
                                names[(std::size_t)i].c_str(), ladder[(std::size_t)i],
                                elo[(std::size_t)i], gapBuf,
                                2.0 * 1.96 * seElo[(std::size_t)i]);
                }
                auto avgRanks = [](const std::vector<double> &v) {
                    const std::size_t m2 = v.size();
                    std::vector<std::size_t> o(m2);
                    for (std::size_t k = 0; k < m2; k++) { o[k] = k; }
                    std::sort(o.begin(), o.end(), [&](std::size_t a2, std::size_t b2) {
                        return v[a2] < v[b2];
                    });
                    std::vector<double> r(m2, 0.0);
                    std::size_t k = 0;
                    while (k < m2) {
                        std::size_t j = k;
                        while (j + 1 < m2 && v[o[j + 1]] == v[o[k]]) { j++; }
                        const double avg = (double)(k + j + 2) / 2.0;   /* 1-based 平均秩 */
                        for (std::size_t q = k; q <= j; q++) { r[o[q]] = avg; }
                        k = j + 1;
                    }
                    return r;
                };
                std::vector<double> vElo((std::size_t)L, 0.0), vLad((std::size_t)L, 0.0);
                for (std::size_t k = 0; k < L; k++) {
                    vElo[k] = elo[(std::size_t)idx[k]];
                    vLad[k] = ladder[(std::size_t)idx[k]];
                }
                const std::vector<double> rE = avgRanks(vElo), rL = avgRanks(vLad);
                double mE = 0.0, mL = 0.0;
                for (std::size_t k = 0; k < L; k++) { mE += rE[k]; mL += rL[k]; }
                mE /= (double)L;
                mL /= (double)L;
                double sxy = 0.0, sxx = 0.0, syy = 0.0;
                for (std::size_t k = 0; k < L; k++) {
                    sxy += (rE[k] - mE) * (rL[k] - mL);
                    sxx += (rE[k] - mE) * (rE[k] - mE);
                    syy += (rL[k] - mL) * (rL[k] - mL);
                }
                const double rho = (sxx > 1e-12 && syy > 1e-12) ? (sxy / std::sqrt(sxx * syy)) : 0.0;
                /* t 近似: t = rho·sqrt((L-2)/(1-rho²)), 自由度 L-2 (L≥3) */
                const double denom = 1.0 - rho * rho;
                const double tStat = (denom > 1e-12) ? (rho * std::sqrt((double)(L - 2) / denom)) : 0.0;
                const double p2 = 2.0 * (1.0 - 0.5 * (1.0 + std::erf(std::fabs(tStat) / std::sqrt(2.0))));
                std::printf("  Spearman ρ = %+.3f (t=%.2f, p=%.4f, n=%zu%s)\n", rho, tStat, p2, L,
                            ties ? ", 有并列强度" : "");
                std::printf("  相邻档位: 严格逆序 **%d**, 并档(间隔≈0) %d, 共 %zu 处\n",
                            inv, flat, L - 1);
                if (inv == 0 && flat == 0 && rho >= 0.9) {
                    std::printf("  判读: 阶梯**单调成立** ⇒ 这套协议能分辨该档差, 其对两臂之差的判读有意义。\n");
                } else if (inv == 0 && flat > 0) {
                    std::printf("  判读: 无逆序但有 **%d 处并档** ⇒ 排序对、间距被压缩; 该档差在本协议下不可分辨。\n",
                                flat);
                } else {
                    std::printf("  判读: **阶梯排不对 (严格逆序 %d 处)** ⇒ 该协议在这个档差上分辨力不足,\n"
                                "        此后凡是用它做\"某开关有没有用\"的结论都要打折 (R8 已见 Elo 全重叠)。\n",
                                inv);
                }
            }
        }
    }
    return 0;
}
