#ifndef RL_SAMPLEBANK_HPP
#define RL_SAMPLEBANK_HPP

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <string>
#include <vector>

#include "rl/tensor.hpp"

namespace RL {

/*
   ================================================================
   [2026-11 D8] 样本库 (cold storage): 一次生成、多次消费
   ================================================================
   为什么需要它: 现在一轮自对弈的样本**进程退出就没了** ——
   生成一条实测 1101 ms (生产 400 sims 口径)、重放一条 41 ms (26.9x),
   而这份已经付过钱的数据无法摊销到: 下一次会话 / 另一支骨干 / BC 与蒸馏实验。

   三条设计决定 (都有理由, 不是随手):

   1. **稀疏存 state, 不存稠密**。
      `state` 是 `STATE_DIM` 个 float (1440 x 4B = 5.76 KB/条), 但棋盘平面里绝大多数格是 0。
      这里只存**非零项** `(uint16 下标, float32 值)`, 实测约 200 项 ≈ 0.8 KB/条 (约 7x 压缩),
      且往返**逐位相同** (零就是精确的 0, 非零值按原样拷贝)。
      为什么不用"只存走法、事后重放重建": 那需要棋盘 + 走法序列 + 编码器版本三条同时对,
      容量小得多但**重建代价高**; 对训练热路径要的只是"把样本装回 deque", 稀疏存更直接。

   2. **口径指纹, 不匹配就拒绝** (照 `chinesechess/docs/agent_optimization_plan_2026_11.md` O9 的纪律)。
      样本只在"同一套口径"下才可比: `stateDim/actionDim`、`maskedTrainHead`、`mirrorAugment`、
      以及最重要的 **π 目标是怎么生成的**(sims / 温度 / 塑形 alpha / 对手类型)。
      文件头里放一个 64 位指纹, 加载时算当前口径的指纹去比 ——
      不足就 `return false` 并把两边都打出来, 绝不"差不多就用"。

   3. **不存 `addSerial`**: 它是池内的年龄序号, 跨会话重放时必须由**接收方**重新发号,
      否则池年龄读数会跳变 (D0.1 的 R / 年龄读数直接依赖它)。

   格式 (`CHSMPL1`):
     magic[8] | version:u32 | stateDim:u32 | actionDim:u32 | fingerprint:u64
     sampleCount:u64
     然后逐条:
       nz:u16 | nz x (idx:u16, val:f32)
       nLegal:u16 | nLegal x u16
       nAct:u16 | nAct x u16 | nAct x f32 (actionProb)
       nOld:u16 | nOld x f32 (oldProb; 0 = 没有信任域分母)
       valueTarget:f32 | flags:u8
   ================================================================ */
namespace SampleBank {

constexpr char kMagic[8] = { 'C', 'H', 'S', 'M', 'P', 'L', '1', '\0' };
constexpr std::uint32_t kVersion = 1u;

/* 口径描述 —— 只放"会影响样本含义"的字段 */
struct Meta {
    int stateDim = 0;
    int actionDim = 0;
    int sims = 0;                 /* 生成 π 时每步的模拟次数 */
    float shapingAlpha = 0.0f;    /* 势能塑形强度 (它是退火的!) */
    float tempRoot = 0.0f;
    float tempFinal = 0.0f;
    int maskedTrainHead = 1;      /* R2 口径: 合法列 masked */
    int mirrorAugment = 0;
    int opponentKind = 0;         /* 0=self 1=mcts 2=ab 3=mixed */
    /* [2026-11 M2c] critic 头类型 (0=Linear 1=Tanh) —— 它决定样本的 valueTarget
       是在"无界 V"还是"有界 V"下算出来的, 混池就是混口径 ⇒ 必须进指纹 */
    int boundedHead = 0;
};

/* 64 位口径指纹 (FNV-1a 混合所有字段; **带浮点**, 因为 alpha 是决定性的) */
inline std::uint64_t fingerprintOf(const Meta &m)
{
    std::uint64_t h = 1469598103934665603ull;
    auto mix64 = [&h](std::uint64_t v) {
        h ^= v;
        h *= 1099511628211ull;
    };
    auto mixf = [&mix64](float f) {
        /* 用 memcpy 取位模式: 不用 (int)f —— 那会把 0.001 与 0.0010001 混成一个 */
        std::uint32_t u = 0;
        std::memcpy(&u, &f, sizeof(u));
        mix64((std::uint64_t)u);
    };
    mix64((std::uint64_t)m.stateDim);
    mix64((std::uint64_t)m.actionDim);
    mix64((std::uint64_t)m.sims);
    mixf(m.shapingAlpha);
    mixf(m.tempRoot);
    mixf(m.tempFinal);
    mix64((std::uint64_t)m.maskedTrainHead);
    mix64((std::uint64_t)m.mirrorAugment);
    mix64((std::uint64_t)m.opponentKind);
    mix64((std::uint64_t)m.boundedHead);
    return h;
}

/* ---------------- 写 ---------------- */
inline bool save(const std::string &path,
                 const std::deque<PPO::ReplaySample> &pool,
                 const Meta &meta,
                 std::string *err = nullptr)
{
    std::FILE *f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) {
        if (err) { *err = "打不开输出文件"; }
        return false;
    }
    const std::uint64_t fp = fingerprintOf(meta);
    std::fwrite(kMagic, 1, sizeof(kMagic), f);
    std::fwrite(&kVersion, sizeof(kVersion), 1, f);
    std::fwrite(&meta.stateDim, sizeof(meta.stateDim), 1, f);
    std::fwrite(&meta.actionDim, sizeof(meta.actionDim), 1, f);
    std::fwrite(&fp, sizeof(fp), 1, f);
    const std::uint64_t count = (std::uint64_t)pool.size();
    std::fwrite(&count, sizeof(count), 1, f);

    std::vector<std::uint16_t> nzIdx;
    std::vector<float> nzVal;
    for (std::size_t k = 0; k < pool.size(); k++) {
        const PPO::ReplaySample &s = pool[k];
        /* 1) state (稀疏) */
        nzIdx.clear();
        nzVal.clear();
        for (std::size_t i = 0; i < s.state.numel(); i++) {
            const float v = s.state[i];
            if (v != 0.0f) {
                if (i > 0xFFFFu) {         /* 下标用 u16: 1440/1710 都够; 超了就不写, 报错 */
                    if (err) { *err = "state 下标超出 uint16"; }
                    std::fclose(f);
                    return false;
                }
                nzIdx.push_back((std::uint16_t)i);
                nzVal.push_back(v);
            }
        }
        const std::uint16_t nz = (std::uint16_t)nzIdx.size();
        std::fwrite(&nz, sizeof(nz), 1, f);
        for (std::size_t i = 0; i < nzIdx.size(); i++) {
            std::fwrite(&nzIdx[i], sizeof(std::uint16_t), 1, f);
            std::fwrite(&nzVal[i], sizeof(float), 1, f);
        }
        /* 2) legalIdx */
        const std::uint16_t nl = (std::uint16_t)s.legalIdx.size();
        std::fwrite(&nl, sizeof(nl), 1, f);
        for (std::size_t i = 0; i < s.legalIdx.size(); i++) {
            const std::uint16_t v = (std::uint16_t)s.legalIdx[i];
            std::fwrite(&v, sizeof(v), 1, f);
        }
        /* 3) actionIdx + actionProb */
        const std::uint16_t na = (std::uint16_t)s.actionIdx.size();
        std::fwrite(&na, sizeof(na), 1, f);
        for (std::size_t i = 0; i < s.actionIdx.size(); i++) {
            const std::uint16_t v = (std::uint16_t)s.actionIdx[i];
            std::fwrite(&v, sizeof(v), 1, f);
        }
        for (std::size_t i = 0; i < s.actionProb.size(); i++) {
            std::fwrite(&s.actionProb[i], sizeof(float), 1, f);
        }
        /* 4) oldProb (长度 0 = 没有信任域分母) */
        const std::uint16_t no = (std::uint16_t)s.oldProb.size();
        std::fwrite(&no, sizeof(no), 1, f);
        for (std::size_t i = 0; i < s.oldProb.size(); i++) {
            std::fwrite(&s.oldProb[i], sizeof(float), 1, f);
        }
        /* 5) 标量 */
        std::fwrite(&s.valueTarget, sizeof(float), 1, f);
        const std::uint8_t flags = (std::uint8_t)((s.isDecision ? 1 : 0) | (s.done ? 2 : 0));
        std::fwrite(&flags, sizeof(flags), 1, f);
    }
    std::fclose(f);
    return true;
}

/* ---------------- 读 ---------------- */
inline bool load(const std::string &path,
                 std::deque<PPO::ReplaySample> &out,
                 const Meta &expected,
                 std::string *err = nullptr)
{
    out.clear();
    std::FILE *f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        if (err) { *err = "打不开输入文件"; }
        return false;
    }
    char magic[8] = { 0 };
    if (std::fread(magic, 1, sizeof(magic), f) != sizeof(magic) ||
        std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) {
        if (err) { *err = "magic 不符 (不是 CHSMPL1)"; }
        std::fclose(f);
        return false;
    }
    std::uint32_t ver = 0, sd = 0, ad = 0;
    std::uint64_t fp = 0, count = 0;
    if (std::fread(&ver, sizeof(ver), 1, f) != 1 ||
        std::fread(&sd, sizeof(sd), 1, f) != 1 ||
        std::fread(&ad, sizeof(ad), 1, f) != 1 ||
        std::fread(&fp, sizeof(fp), 1, f) != 1 ||
        std::fread(&count, sizeof(count), 1, f) != 1) {
        if (err) { *err = "头部读不全"; }
        std::fclose(f);
        return false;
    }
    if (ver != kVersion) {
        if (err) { *err = "版本不符 (文件 " + std::to_string(ver) + ", 当前 " + std::to_string(kVersion) + ")"; }
        std::fclose(f);
        return false;
    }
    const std::uint64_t want = fingerprintOf(expected);
    if (fp != want) {
        /* 口径不匹配 ⇒ 拒绝, 并把两边都写出来 (不要"差不多就用") */
        if (err) {
            char buf[192];
            std::snprintf(buf, sizeof(buf),
                          "口径指纹不符 (文件 %llu, 当前 %llu); stateDim %u/%d"
                          " —— 拒绝加载 (见 samplebank.hpp 第 2 条)",
                          (unsigned long long)fp, (unsigned long long)want,
                          (unsigned)sd, expected.stateDim);
            *err = buf;
        }
        std::fclose(f);
        return false;
    }
    if ((int)sd != expected.stateDim || (int)ad != expected.actionDim) {
        if (err) { *err = "stateDim/actionDim 不符"; }
        std::fclose(f);
        return false;
    }

    std::vector<std::uint16_t> idx;
    std::vector<float> val;
    for (std::uint64_t k = 0; k < count; k++) {
        PPO::ReplaySample s;
        /* ⚠ [2026-12 迁移修正] 必须 `Tensor::zeros`：v1 的 `Tensor(n,1)` 是零填充
           （所以"只写稀疏非零位"的载入天然把其余位留成 0）；v2 的 `init()` 只分配
           不清零 ⇒ 没被稀疏列表覆盖的位置会是**堆垃圾**，`state` 往返不再逐位相同
           （实测 `test_decision_channel` 的 `[5] state 往返`：|dstate|max = 1.0）。
           生产侧 `denseMaskAndTarget` 等调用也依赖"其余为 0"这条口径。 */
        s.state = Tensor::zeros(Shape({(int)expected.stateDim, 1}));
        std::uint16_t nz = 0;
        if (std::fread(&nz, sizeof(nz), 1, f) != 1) { break; }
        idx.resize(nz);
        val.resize(nz);
        for (std::uint16_t i = 0; i < nz; i++) {
            if (std::fread(&idx[i], sizeof(std::uint16_t), 1, f) != 1) { break; }
            if (std::fread(&val[i], sizeof(float), 1, f) != 1) { break; }
        }
        for (std::uint16_t i = 0; i < nz; i++) {
            if ((std::size_t)idx[i] < s.state.numel()) {
                s.state[(std::size_t)idx[i]] = val[i];
            }
        }
        std::uint16_t nl = 0;
        if (std::fread(&nl, sizeof(nl), 1, f) != 1) { break; }
        idx.resize(nl);
        for (std::uint16_t i = 0; i < nl; i++) {
            if (std::fread(&idx[i], sizeof(std::uint16_t), 1, f) != 1) { break; }
        }
        s.legalIdx.assign(idx.begin(), idx.end());
        std::uint16_t na = 0;
        if (std::fread(&na, sizeof(na), 1, f) != 1) { break; }
        idx.resize(na);
        for (std::uint16_t i = 0; i < na; i++) {
            if (std::fread(&idx[i], sizeof(std::uint16_t), 1, f) != 1) { break; }
        }
        s.actionIdx.assign(idx.begin(), idx.end());
        s.actionProb.resize(na);
        for (std::uint16_t i = 0; i < na; i++) {
            if (std::fread(&s.actionProb[i], sizeof(float), 1, f) != 1) { break; }
        }
        std::uint16_t no = 0;
        if (std::fread(&no, sizeof(no), 1, f) != 1) { break; }
        s.oldProb.resize(no);
        for (std::uint16_t i = 0; i < no; i++) {
            if (std::fread(&s.oldProb[i], sizeof(float), 1, f) != 1) { break; }
        }
        if (std::fread(&s.valueTarget, sizeof(float), 1, f) != 1) { break; }
        std::uint8_t flags = 0;
        if (std::fread(&flags, sizeof(flags), 1, f) != 1) { break; }
        s.isDecision = (flags & 1u) != 0u;
        s.done       = (flags & 2u) != 0u;
        /* addSerial 刻意留 0: 由接收方发号 (见文件头第 3 条) */
        out.push_back(std::move(s));
    }
    std::fclose(f);
    if (out.size() != (std::size_t)count) {
        if (err) { *err = "样本条数与文件头不符 (截断?)"; }
        out.clear();
        return false;
    }
    return true;
}

} // namespace SampleBank
} // namespace RL

#endif // RL_SAMPLEBANK_HPP
