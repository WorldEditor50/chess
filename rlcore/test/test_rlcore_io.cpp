/*
 * ============================================================================
 *  test_rlcore_io.cpp - Tensor 序列化与文件 I/O (权重 save/load 往返)
 * ============================================================================
 *
 *  口径:
 *    * **v2 往返逐位相同**: 用 memcmp 比原始字节 (含 NaN / ±Inf / -0.0 / 次正规数) ——
 *      这正是 v1 十进制格式做不到的 (它 6 位有效数字, 一存一读就漂);
 *    * **v1 老格式仍可读** (存量权重兼容): 手工构造十进制行, 断言形状/数值/元素数校验;
 *    * **损坏必须响亮失败**: 改一个 base64 字符 / 截断 payload / 元素数不配 ⇒ 返回 false
 *      且 decodeFailed 置位 (不允许"静默载入半个模型");
 *    * 文件层: 原子写 + 往返 + 缺文件返回 false; 多张量按行序还原。
 */
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "data/tensor.h"
#include "data/tensor_io.h"

using RL::Tensor;
using namespace RL::codec;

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

static bool bitEqual(const Tensor &a, const Tensor &b)
{
    if (!a.valid() || !b.valid() || a.numel() != b.numel()) { return false; }
    return std::memcmp(a.flat(), b.flat(), (std::size_t)(a.numel() * 4)) == 0;
}

static std::string tempPath(const char *name)
{
    return std::string("rlcore_io_test_") + name + ".txt";
}

/* --------------------------------------------------------------------------
 * 1) v2 往返逐位相同 (含特殊值)
 * ------------------------------------------------------------------------ */
static void testV2RoundTrip()
{
    std::printf("[1] v2 往返逐位相同 (含 NaN / Inf / -0 / 次正规数)\n");

    struct Case { int a, b; };
    const std::vector<Case> shapes = {{2, 3}, {19, 1}, {90, 64}, {1, 7}, {2, 90}};
    for (const auto &s : shapes) {
        Tensor t{s.a, s.b};
        float *p = t.flat();
        for (int64_t i = 0; i < t.numel(); ++i) { p[i] = (float)((i % 13) - 6) * 0.125f; }
        /* 特殊值: 第一位 NaN, 第二位 +Inf, 第三位 -Inf, 第四位 -0.0, 第五位次正规 */
        if (t.numel() > 4) {
            p[0] = std::nanf("");
            p[1] = INFINITY;
            p[2] = -INFINITY;
            p[3] = -0.0f;
            p[4] = 1e-40f;
        }
        const std::string line = encodeTensorLine(t);
        CHECK(line.size() > 0);
        CHECK(line.find("|b64:") != std::string::npos);
        /* CRC 是 8 位十六进制 + ':' */
        const std::size_t b64 = line.find("|b64:");
        CHECK(line[b64 + 5 + 8] == ':');

        Tensor back;
        CHECK(decodeTensorLine(line.data(), line.size(), back));
        CHECK(!decodeFailedRef());
        CHECK(back.valid());
        CHECK(back.shape() == t.shape());
        CHECK(bitEqual(back, t));                       /* 逐位: NaN 的位型也要一致 */
    }

    /* rank1 与标量 (rank0 -> rank1, 值不变) */
    Tensor v{4};
    v.flat()[0] = 1.5f; v.flat()[1] = -2.5f; v.flat()[2] = 0.0f; v.flat()[3] = 3.25f;
    Tensor vb;
    const std::string lv = encodeTensorLine(v);
    CHECK(decodeTensorLine(lv.data(), lv.size(), vb));
    CHECK(vb.numel() == 4);
    CHECK(bitEqual(vb, v));

    Tensor scalar;
    Tensor sc = Tensor::zeros({1});
    sc.flat()[0] = 42.5f;
    const std::string ls = encodeTensorLine(sc);
    Tensor sb;
    CHECK(decodeTensorLine(ls.data(), ls.size(), sb));
    CHECK(sb.numel() == 1 && sb.flat()[0] == 42.5f);
    (void)scalar;

    /* 非连续视图: 编码结果与它的连续副本完全相同 */
    Tensor big{4, 4};
    for (int i = 0; i < 16; ++i) { big.flat()[i] = (float)i; }
    Tensor view = big.transpose(0, 1);
    CHECK(!view.isContiguous());
    CHECK(encodeTensorLine(view) == encodeTensorLine(view.contiguous()));
    Tensor vb2;
    CHECK(decodeTensorLine(encodeTensorLine(view).data(), encodeTensorLine(view).size(), vb2));
    CHECK(bitEqual(vb2, view.contiguous()));
}

/* --------------------------------------------------------------------------
 * 2) v1 老格式 (十进制) 仍可读 + 元素数校验
 * ------------------------------------------------------------------------ */
static void testLegacyV1()
{
    std::printf("[2] v1 十进制老格式仍可读\n");

    const std::string line = "2,3|1,2,3,4,5.5,6";
    Tensor t;
    CHECK(decodeTensorLine(line.data(), line.size(), t));
    CHECK(!decodeFailedRef());
    CHECK(t.valid());
    CHECK((t.shape() == RL::Shape{2, 3}));
    CHECK(t.at(0, 0) == 1.0f && t.at(1, 1) == 5.5f && t.at(1, 2) == 6.0f);

    /* 元素数与形状乘积不配 -> 失败 */
    const std::string bad = "2,3|1,2";
    Tensor t2;
    CHECK(!decodeTensorLine(bad.data(), bad.size(), t2));
    CHECK(decodeFailedRef());

    /* 完全没有 '|' -> 失败 */
    const std::string junk = "not-a-tensor";
    Tensor t3;
    CHECK(!decodeTensorLine(junk.data(), junk.size(), t3));
    CHECK(decodeFailedRef());
}

/* --------------------------------------------------------------------------
 * 3) 损坏检测: 改字符 / 截断 / CRC 不符
 * ------------------------------------------------------------------------ */
static void testCorruption()
{
    std::printf("[3] 损坏必须响亮失败 (CRC/截断)\n");

    Tensor t{3, 5};
    for (int i = 0; i < 15; ++i) { t.flat()[i] = (float)i * 0.5f; }
    std::string line = encodeTensorLine(t);

    /* 改最后一个 base64 字符 */
    std::string corrupt = line;
    const char last = corrupt.back();
    corrupt.back() = (last == 'A') ? 'B' : 'A';
    Tensor out;
    CHECK(!decodeTensorLine(corrupt.data(), corrupt.size(), out));
    CHECK(decodeFailedRef());

    /* 截断 (少 8 个字符) */
    std::string trunc = line.substr(0, line.size() - 8);
    Tensor out2;
    CHECK(!decodeTensorLine(trunc.data(), trunc.size(), out2));
    CHECK(decodeFailedRef());

    /* 形状乘积与 payload 长度不配: 把形状改大 (CRC 也会不符) */
    std::string shapeUp = line;
    shapeUp[0] = '4';                        /* 3,5 -> 4,5 */
    Tensor out3;
    CHECK(!decodeTensorLine(shapeUp.data(), shapeUp.size(), out3));
    CHECK(decodeFailedRef());
}

/* --------------------------------------------------------------------------
 * 4) 文件层: 原子写 + 往返 + 缺失文件 + 多张量行序
 * ------------------------------------------------------------------------ */
static void testFileIo()
{
    std::printf("[4] 文件 save/load (单张量 + 多张量行序)\n");

    Tensor t{8, 6};
    for (int64_t i = 0; i < t.numel(); ++i) { t.flat()[i] = (float)(i % 7) * 0.3f - 0.9f; }
    const std::string p1 = tempPath("single");
    CHECK(saveTensor(t, p1));
    Tensor back;
    CHECK(loadTensor(p1, back));
    CHECK(bitEqual(back, t));
    std::remove(p1.c_str());

    /* 缺文件 */
    Tensor missing;
    CHECK(!loadTensor(tempPath("nope"), missing));

    /* 多张量: 顺序即结构描述 */
    Tensor a{2, 3}, b{4}, c{1, 2, 2};
    for (int64_t i = 0; i < a.numel(); ++i) { a.flat()[i] = (float)i + 0.25f; }
    for (int64_t i = 0; i < b.numel(); ++i) { b.flat()[i] = (float)i - 1.5f; }
    for (int64_t i = 0; i < c.numel(); ++i) { c.flat()[i] = (float)i * 2.0f; }
    const std::string p2 = tempPath("multi");
    std::vector<const Tensor *> ts = {&a, &b, &c};
    CHECK(saveTensorLines(ts, p2));
    std::vector<Tensor> outs;
    CHECK(loadTensorLines(p2, outs));
    CHECK(outs.size() == 3);
    if (outs.size() == 3) {
        CHECK(bitEqual(outs[0], a));
        CHECK(bitEqual(outs[1], b));
        CHECK(bitEqual(outs[2], c));
        CHECK(outs[0].shape() == a.shape() && outs[1].shape() == b.shape() &&
              outs[2].shape() == c.shape());
    }
    /* 同一文件里有一行坏了 -> 整体失败 (不静默返回半个列表) */
    {
        std::FILE *f = std::fopen(p2.c_str(), "rb");
        CHECK(f != nullptr);
        std::string text;
        if (f != nullptr) {
            char buf[4096];
            std::size_t got = 0;
            while ((got = std::fread(buf, 1, sizeof(buf), f)) > 0) { text.append(buf, got); }
            std::fclose(f);
        }
        const std::size_t pos = text.find('\n');
        if (pos != std::string::npos && pos + 2 < text.size()) {
            text[pos + 1] = (text[pos + 1] == 'A') ? 'B' : 'A';
            std::FILE *w = std::fopen(p2.c_str(), "wb");
            CHECK(w != nullptr);
            if (w != nullptr) {
                std::fwrite(text.data(), 1, text.size(), w);
                std::fclose(w);
            }
            std::vector<Tensor> bad;
            CHECK(!loadTensorLines(p2, bad));
        }
    }
    std::remove(p2.c_str());
}

int main()
{
    std::printf("==== RL::codec: Tensor I/O (v2 无损 / v1 兼容 / 损坏检测) ====\n");
    testV2RoundTrip();
    testLegacyV1();
    testCorruption();
    testFileIo();
    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
