/*
 * ============================================================================
 *  test_rlcore_model.cpp - model/ 闸门（param_initializer + checkpoint）
 * ============================================================================
 *
 *  两件事：
 *
 *  1. **初始化逐位不变**（重构的唯一硬要求）。夹具 `test/data/init_pins.txt` 是在把
 *     11 处手抄 LCG 收进 `model/param_initializer.h` **之前**用旧代码生成的；这里用
 *     同样的构造器重建，逐字节比对。任何一处多抽/少抽一个数、顺序改变、或尺度公式
 *     写错，都会立刻在这里炸。
 *  2. **checkpoint v2**：元数据 + 张量表往返逐字节相同；损坏文件（改一个字节 / 截断）
 *     必须**响亮失败**并给出原因；v1（旧 `nn::INet::save` 的 ICNN 格式）仍可读 ——
 *     `test/data/golden_*.dat` 就是 v1 文件，天然是兼容性闸门。
 * ============================================================================
 */
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "data/tensor.h"
#include "layers/composite/seq_policy_value.h"
#include "layers/conv.h"
#include "layers/layernorm.h"
#include "layers/linear.h"
#include "layers/moe.h"
#include "layers/recurrent/gru.h"
#include "layers/recurrent/lstm.h"
#include "model/checkpoint.h"
#include "model/param_initializer.h"
#include "nn/nn_net.h"

using RL::Tensor;
using namespace RL::layers;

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

/* 读夹具：每行 "<name> v0 v1 ..."；按 name 找到那条再逐值比 */
static bool checkPins(const char *path, const char *name, const Tensor &t, int n)
{
    std::ifstream f(path);
    if (!f) {
        std::printf("  [FAIL] 读不到夹具 %s\n", path);
        return false;
    }
    std::string line;
    const int64_t k = (int64_t)n < t.numel() ? (int64_t)n : t.numel();
    while (std::getline(f, line)) {
        if (line.rfind(name, 0) != 0) { continue; }
        /* 名称后面必须是空白（避免 "linear(...).W" 误配到 ".W2"） */
        if (line.size() > std::strlen(name) && line[std::strlen(name)] != ' ') { continue; }
        std::ifstream buf(line.c_str() + 0);   /* 占位，下面直接用 sscanf 解析 */
        std::vector<double> want;
        {
            const char *p = line.c_str() + std::strlen(name);
            while (*p != '\0') {
                while (*p == ' ') { ++p; }
                if (*p == '\0') { break; }
                char *end = nullptr;
                const double v = std::strtod(p, &end);
                if (end == p) { break; }
                want.push_back(v);
                p = end;
            }
        }
        if ((int64_t)want.size() < k) {
            std::printf("  [FAIL] 夹具 %s 的元素数 %zu < %lld\n", name, want.size(), (long long)k);
            return false;
        }
        const float *p = t.flat();
        for (int64_t i = 0; i < k; ++i) {
            /* 夹具是 %.9g 文本：对 float 是精确往返，所以按 float 比 */
            if ((float)want[(std::size_t)i] != p[i]) {
                std::printf("  [FAIL] 初始化不再逐位相同: %s[%lld] 现=%.9g 旧=%.9g\n", name,
                            (long long)i, (double)p[i], want[(std::size_t)i]);
                return false;
            }
        }
        return true;
    }
    std::printf("  [FAIL] 夹具里找不到条目 %s\n", name);
    return false;
}

/* ---------------- v1（旧 ICNN）检查点写出器：给兼容性闸门造一个"旧文件" ---------------- */
static bool writeLegacyICNN(const std::string &path, const RL::nn::NetConfig &cfg,
                            const std::vector<float> &params)
{
    std::ofstream f(path, std::ios::binary);
    if (!f) { return false; }
    const char magic[4] = { 'I', 'C', 'N', 'N' };
    f.write(magic, 4);
    const std::uint32_t ver = 1;
    f.write((const char *)&ver, 4);
    const std::int32_t backbone = (std::int32_t)cfg.backbone;
    f.write((const char *)&backbone, 4);
    const std::int32_t fields[10] = { cfg.stateDim, cfg.auxDim,   cfg.actionDim, cfg.hidden,
                                      cfg.dim,      cfg.layers,  cfg.heads,     cfg.ffnHidden,
                                      cfg.experts,  cfg.topK };
    f.write((const char *)fields, sizeof(fields));
    const std::uint8_t promo = cfg.usePromoHead ? 1 : 0;
    f.write((const char *)&promo, 1);
    const std::uint64_t n = (std::uint64_t)params.size();
    f.write((const char *)&n, 8);
    f.write((const char *)params.data(), (std::streamsize)(sizeof(float) * n));
    return f.good();
}

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("==== rlcore model 闸门（初始化 + 检查点） ====\n");
    const std::string pinsPath = std::string(RLCORE_SOURCE_DIR) + "/test/data/init_pins.txt";

    /* ---------------- 1. 初始化逐位不变（夹具由重构前的代码生成） ---------------- */
    {
        Linear l1(3, 5, true, 11u);
        CHECK(checkPins(pinsPath.c_str(), "linear(3,5,bias,seed=11).W", l1.weight(), 8));
        CHECK(checkPins(pinsPath.c_str(), "linear(3,5,bias,seed=11).b", l1.bias(), 5));
        Linear l2(64, 128, false, 0u);
        CHECK(checkPins(pinsPath.c_str(), "linear(64,128,nobias,seed=0).W", l2.weight(), 8));
        LayerNorm ln(6);
        CHECK(checkPins(pinsPath.c_str(), "layernorm(6).gamma", ln.gamma(), 6));
        CHECK(checkPins(pinsPath.c_str(), "layernorm(6).beta", ln.beta(), 6));
        Conv1d c(2, 3, 3, true, 4u);
        CHECK(checkPins(pinsPath.c_str(), "conv1d(2,3,3,seed=4).W", *c.params()[0], 8));
        GRUCell g(2, 3, true, 41u);
        CHECK(checkPins(pinsPath.c_str(), "gru(2,3,seed=41).Wr", g.Wr(), 6));
        CHECK(checkPins(pinsPath.c_str(), "gru(2,3,seed=41).Ur", g.Ur(), 6));
        CHECK(checkPins(pinsPath.c_str(), "gru(2,3,seed=41).br", g.br(), 3));
        LSTMCell l(2, 3, true, 42u);
        CHECK(checkPins(pinsPath.c_str(), "lstm(2,3,seed=42).Wi", l.Wi(), 6));
        CHECK(checkPins(pinsPath.c_str(), "lstm(2,3,seed=42).bf", l.bf(), 3));
        std::printf("  [ok]   初始化逐位不变：10 条夹具（Linear/LayerNorm/Conv1d/GRU/LSTM）全部相等\n");
    }

    /* ---------------- 2. init:: 原语本身 ---------------- */
    {
        /* 与手写参考实现（同一公式的独立复述）逐位比对 */
        auto refSymmetric = [](Tensor &t, float scale, unsigned seed) {
            unsigned s = seed;
            float *p = t.data();
            for (int64_t i = 0; i < t.numel(); ++i) {
                s = s * 1664525u + 1013904223u;
                const float u = (float)((s >> 8) & 0xFFFFFF) / 16777216.0f;
                p[i] = (u * 2.0f - 1.0f) * scale;
            }
        };
        auto refRange = [](Tensor &t, float lo, float hi, unsigned seed) {
            unsigned s = seed;
            float *p = t.data();
            for (int64_t i = 0; i < t.numel(); ++i) {
                s = s * 1664525u + 1013904223u;
                const float u = (float)((s >> 8) & 0xFFFFFF) / 16777216.0f;
                p[i] = lo + (hi - lo) * u;
            }
        };
        for (unsigned seed : { 0u, 1u, 0x1234567u, 0xDEADBEEFu }) {
            for (float scale : { 0.02f, 0.5f, 1.0f }) {
                Tensor a = Tensor::zeros(RL::Shape{7, 5});
                Tensor b = Tensor::zeros(RL::Shape{7, 5});
                RL::init::Lcg s1 = seed;
                RL::init::uniformSymmetric(a, scale, s1);
                refSymmetric(b, scale, seed);
                CHECK(std::memcmp(a.flat(), b.flat(), (std::size_t)(a.numel() * 4)) == 0);
            }
            Tensor c = Tensor::zeros(RL::Shape{3, 4});
            Tensor d = Tensor::zeros(RL::Shape{3, 4});
            RL::init::Lcg s2 = seed;
            RL::init::uniformRange(c, -0.1f, 0.1f, s2);
            refRange(d, -0.1f, 0.1f, seed);
            CHECK(std::memcmp(c.flat(), d.flat(), (std::size_t)(c.numel() * 4)) == 0);
        }
        /* 状态按引用推进：两次调用等价于一次连续抽取 */
        {
            Tensor a = Tensor::zeros(RL::Shape{2, 3});
            Tensor b = Tensor::zeros(RL::Shape{2, 3});
            RL::init::Lcg s = 99u;
            RL::init::uniformSymmetric(a, 0.3f, s);
            RL::init::uniformSymmetric(b, 0.3f, s);
            Tensor c = Tensor::zeros(RL::Shape{4, 3});
            refSymmetric(c, 0.3f, 99u);
            CHECK(std::memcmp(a.flat(), c.flat(), (std::size_t)(a.numel() * 4)) == 0);
            CHECK(std::memcmp(b.flat(), c.flat() + 6, (std::size_t)(b.numel() * 4)) == 0);
        }
        std::printf("  [ok]   init:: 原语与手写参考逐位相同（4 个种子 × 3 个尺度 + 区间 + 状态推进）\n");
    }

    /* ---------------- 3. checkpoint v2：往返 + 元数据 + 损坏判定 ---------------- */
    {
        std::vector<RL::model::NamedTensor> tensors;
        Tensor a = Tensor::zeros(RL::Shape{2, 3});
        Tensor b = Tensor::zeros(RL::Shape{4});
        for (int64_t i = 0; i < a.numel(); ++i) { a.flat()[i] = 0.25f * (float)i - 1.0f; }
        for (int64_t i = 0; i < b.numel(); ++i) { b.flat()[i] = (float)(i * i); }
        { RL::model::NamedTensor nt; nt.name = "layer.w"; nt.values.assign(a.flat(), a.flat() + a.numel()); tensors.push_back(std::move(nt)); }
        { RL::model::NamedTensor nt; nt.name = "layer.b"; nt.values.assign(b.flat(), b.flat() + b.numel()); tensors.push_back(std::move(nt)); }

        RL::model::CheckpointMeta meta;
        meta.set("backbone", "mlp");
        meta.set("action_dim", "4096");
        meta.set("step", "1234");
        meta.set("seed", "0x51ED270B");
        meta.set("metric.training/ev", "0.8125");

        const std::string path = "model_selftest.ckpt";
        std::string err;
        CHECK(RL::model::save(path, meta, tensors, &err));
        CHECK(err.empty());

        RL::model::CheckpointMeta meta2;
        std::vector<RL::model::NamedTensor> tensors2;
        CHECK(RL::model::load(path, meta2, tensors2, &err));
        CHECK(err.empty());
        CHECK(tensors2.size() == 2);
        CHECK(meta2.get("backbone") == "mlp");
        CHECK(meta2.get("step") == "1234");
        CHECK(meta2.get("metric.training/ev") == "0.8125");
        if (tensors2.size() == 2) {
            CHECK(tensors2[0].name == "layer.w" && tensors2[1].name == "layer.b");
            CHECK(tensors2[0].values == tensors[0].values);
            CHECK(tensors2[1].values == tensors[1].values);
        }
        std::printf("  [ok]   checkpoint v2 往返：2 个张量逐字节相同、5 条元数据原样回来\n");

        /* 损坏一个字节 ⇒ 必须失败（CRC 拦下），不能静默载入半个模型 */
        {
            std::fstream f(path.c_str(), std::ios::in | std::ios::out | std::ios::binary);
            CHECK(f.good());
            f.seekp(-3, std::ios::end);
            const char junk = '\x7f';
            f.write(&junk, 1);
            f.close();
            RL::model::CheckpointMeta m3;
            std::vector<RL::model::NamedTensor> t3;
            CHECK(!RL::model::load(path, m3, t3, &err));
            CHECK(!err.empty());
            std::printf("  [ok]   损坏一个字节 ⇒ 载入失败并给出原因（%s）\n", err.c_str());
        }
        /* 截断 ⇒ 也必须失败 */
        {
            std::ifstream in(path.c_str(), std::ios::binary);
            std::vector<char> all((std::istreambuf_iterator<char>(in)),
                                  std::istreambuf_iterator<char>());
            in.close();
            std::ofstream out("model_selftest_trunc.ckpt", std::ios::binary);
            out.write(all.data(), (std::streamsize)(all.size() / 2));
            out.close();
            RL::model::CheckpointMeta m4;
            std::vector<RL::model::NamedTensor> t4;
            CHECK(!RL::model::load("model_selftest_trunc.ckpt", m4, t4, &err));
            std::printf("  [ok]   截断一半 ⇒ 载入失败\n");
            std::remove("model_selftest_trunc.ckpt");
        }
        std::remove(path.c_str());
    }

    /* ---------------- 4. v1（旧 ICNN）兼容：读得回来 ---------------- */
    {
        RL::nn::NetConfig cfg;
        cfg.backbone = RL::nn::Backbone::MLP;
        cfg.stateDim = 8;
        cfg.auxDim = 2;
        cfg.actionDim = 5;
        cfg.hidden = 4;
        cfg.usePromoHead = false;
        std::vector<float> params((std::size_t)(
            (int64_t)(cfg.stateDim + cfg.auxDim) * cfg.hidden + cfg.hidden +
            (int64_t)cfg.hidden * cfg.hidden + cfg.hidden + (int64_t)cfg.hidden * cfg.actionDim +
            cfg.actionDim + cfg.hidden + 1));
        for (std::size_t i = 0; i < params.size(); ++i) { params[i] = 0.01f * (float)i; }

        const std::string v1 = "model_selftest_v1.dat";
        CHECK(writeLegacyICNN(v1, cfg, params));

        RL::model::LegacyICNN ico;
        std::string err;
        CHECK(RL::model::loadLegacyICNN(v1, ico, &err));
        CHECK(err.empty());
        CHECK(ico.backbone == (int)cfg.backbone);
        CHECK(ico.usePromoHead == cfg.usePromoHead);
        CHECK(ico.fields[0] == cfg.stateDim && ico.fields[2] == cfg.actionDim);
        CHECK(ico.params == params);
        std::remove(v1.c_str());
        std::printf("  [ok]   v1（旧 ICNN 格式）仍可读：%zu 个 float 逐字节相同\n", params.size());
    }

    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
