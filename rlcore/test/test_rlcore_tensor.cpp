/*
 * ============================================================================
 *  test_rlcore_tensor.cpp - rlcore::Tensor 的语义测试 (T1)
 * ============================================================================
 *
 *  用例来源: **从 chinesechess/test 的内核探针迁移过来** —— 那些探针里的形状表
 *  就是生产实际使用的张量形状, 用它来钉住新张量的"形状/步长/索引映射/视图"语义:
 *    * probe_matmul64_bitexact_main.cpp 的 20 组 (zRow,zCol,xCol) + 5 组
 *      (zR,zC,xR,xC) 形状 (MM::matMul64 / kikj 的逐位对拍表);
 *    * probe_gemv_bits_main.cpp 的 4 组 GEMV 权重形状 (1710x1710 / 114x1710 /
 *      360x1710 / 8100x64);
 *    * probe_alloc_main.cpp 的 (19,1) / (90,64) / (2,90,64) / 秩 5 的 (2,3,4,5,6)。
 *
 *  验收口径 (见 rlcore/docs/tensor_design_2026_12.md §6 T1):
 *    对每个形状, `at(ids)` 的偏移必须等于 chinesechess `posOf` 的公式
 *    (行主序, 步长 = 后缀积) —— 即**与现 Tensor_ 逐位相同的索引映射**;
 *    视图 / contiguous() / clone() 的取值与手工参考实现逐位一致。
 */
#include <cstdio>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "data/tensor.h"
#include "data_copy/device_buffer.h"

using rlcore::Shape;
using rlcore::Tensor;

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

#define CHECK_NEAR(a, b)                                                        \
    do {                                                                        \
        const double va = (a), vb = (b);                                        \
        if (va == vb) {                                                         \
            ++g_pass;                                                           \
        } else {                                                                \
            ++g_fail;                                                           \
            std::printf("  [FAIL] %s:%d  %.9g vs %.9g\n", __FILE__, __LINE__, va, vb); \
        }                                                                       \
    } while (0)

#define CHECK_THROWS(expr, ExT)                                                 \
    do {                                                                        \
        bool thrown = false;                                                    \
        try {                                                                   \
            (void)(expr);                                                       \
        } catch (const ExT &) {                                                 \
            thrown = true;                                                      \
        } catch (...) {                                                         \
            thrown = false;                                                     \
        }                                                                       \
        if (thrown) {                                                           \
            ++g_pass;                                                           \
        } else {                                                                \
            ++g_fail;                                                           \
            std::printf("  [FAIL] %s:%d  期望抛出 %s: %s\n", __FILE__, __LINE__, \
                        #ExT, #expr);                                           \
        }                                                                       \
    } while (0)

/* chinesechess Tensor_::posOf 的参考公式: 行主序, 步长 = 后缀积 */
static std::int64_t refOffset(const std::vector<int> &ids, const std::vector<int> &dims)
{
    std::int64_t off = 0;
    std::int64_t step = 1;
    for (int d = (int)ids.size() - 1; d >= 0; --d) {
        off += (std::int64_t)ids[d] * step;
        step *= dims[(std::size_t)d];
    }
    return off;
}

/* 用确定性值填满连续张量: v[i] = i % 1000 */
static void fillSeq(Tensor &t)
{
    float *p = t.flat();
    const int64_t n = t.numel();
    for (int64_t i = 0; i < n; ++i) { p[i] = (float)(i % 1000); }
}

/* 在 [0,n) 上取"首/中/尾"三个代表下标 (去重) */
static std::vector<int> sampleIndices(int n)
{
    std::vector<int> v{0};
    if (n > 1) { v.push_back(n / 2); }
    if (n > 2) { v.push_back(n - 1); }
    return v;
}

/* ---------------------------------------------------------------------------
 * 1) Shape / Stride 基础: 行主序步长公式, 秩 0..8, 超秩响亮失败
 * ------------------------------------------------------------------------- */
static void testShapeStride()
{
    std::printf("[1] Shape/Stride 公式与秩上限\n");

    CHECK(Shape().rank() == 0);
    CHECK(Shape().numel() == 1);            /* 秩 0 = 标量 */

    struct Case { std::vector<int> dims; std::vector<int> strides; };
    const std::vector<Case> cases = {
        {{2}, {1}},
        {{2, 3}, {3, 1}},
        {{2, 3, 4}, {12, 4, 1}},
        {{19, 1}, {1, 1}},
        {{90, 64}, {64, 1}},
        {{2, 3, 4, 5}, {60, 20, 5, 1}},
        {{2, 3, 4, 5, 6}, {360, 120, 30, 6, 1}},
        {{2, 3, 4, 5, 6, 7}, {2520, 840, 210, 42, 7, 1}},
        {{2, 3, 4, 5, 6, 7, 8}, {20160, 6720, 1680, 336, 56, 8, 1}},
        {{2, 3, 4, 5, 6, 7, 8, 9}, {181440, 60480, 15120, 3024, 504, 72, 9, 1}},
    };
    for (const auto &c : cases) {
        Tensor t(Shape(c.dims));
        CHECK(t.rank() == (int)c.dims.size());
        CHECK(t.isContiguous());
        for (int d = 0; d < t.rank(); ++d) {
            CHECK(t.shape()[d] == c.dims[(std::size_t)d]);
            CHECK(t.stride()[d] == c.strides[(std::size_t)d]);
        }
        std::int64_t n = 1;
        for (int d : c.dims) { n *= d; }
        CHECK(t.numel() == n);
    }

    /* 超秩 (9 维) 必须响亮失败 —— 与 chinesechess 的 RL_SHAPE_MAX 策略一致 */
    CHECK_THROWS(Shape(std::vector<int>(9, 1)), std::invalid_argument);
    CHECK_THROWS((Shape{1, 1, 1, 1, 1, 1, 1, 1, 1}), std::invalid_argument);
}

/* ---------------------------------------------------------------------------
 * 2) 迁移: probe_matmul64_bitexact 的 20 组 (zRow,zCol,xCol) 与 5 组 kikj 形状
 * ------------------------------------------------------------------------- */
static void testMatMulShapeTable()
{
    std::printf("[2] 迁移 probe_matmul64_bitexact 的 25 组形状\n");

    struct Case { int zRow, zCol, xCol; };
    const std::vector<Case> cases = {
        {1, 1, 8},     {3, 3, 3},       {5, 7, 9},      {6, 8, 8},
        {6, 16, 8},    {6, 16, 9},      {7, 17, 9},     {12, 9, 17},
        {91, 63, 19},  {90, 64, 64},    {90, 192, 64},  {90, 90, 48},
        {90, 192, 192},{90, 360, 90},   {90, 8100, 64}, {64, 192, 64},
        {60, 64, 60},  {90, 360, 1710}, {90, 64, 1710}, {90, 1710, 360},
    };
    for (const auto &c : cases) {
        Tensor z{c.zRow, c.zCol};       /* z = zRow × zCol */
        Tensor x{c.xCol, c.xCol};       /* x = xCol × xCol */
        Tensor y{c.zRow, c.xCol};       /* y = zRow × xCol */
        CHECK(z.numel() == (std::int64_t)c.zRow * c.zCol);
        CHECK(x.numel() == (std::int64_t)c.xCol * c.xCol);
        CHECK(y.numel() == (std::int64_t)c.zRow * c.xCol);
        CHECK(z.isContiguous());
        fillSeq(z);

        /* 索引映射 == posOf 公式 (整数精确比较) */
        for (int i : sampleIndices(c.zRow)) {
            for (int j : sampleIndices(c.zCol)) {
                CHECK_NEAR((double)(&z.at(i, j) - z.data()),
                           (double)refOffset({i, j}, {c.zRow, c.zCol}));
            }
        }

        /* 转置视图: 形状/步长对调, 取值与原张量一致 */
        Tensor zt = z.transpose(0, 1);
        CHECK(zt.shape()[0] == c.zCol && zt.shape()[1] == c.zRow);
        CHECK(zt.stride()[0] == 1 && zt.stride()[1] == c.zCol);
        CHECK(zt.sharesStorageWith(z));
        for (int i : sampleIndices(c.zRow)) {
            for (int j : sampleIndices(c.zCol)) {
                CHECK_NEAR(zt.at(j, i), z.at(i, j));
                /* 视图与源共享内存: 偏移应等于源张量 (i,j) 的 posOf 值 —— 而不是
                   "转置形状的连续步长" (转置视图本身就不连续) */
                CHECK_NEAR((double)(&zt.at(j, i) - zt.data()),
                           (double)refOffset({i, j}, {c.zRow, c.zCol}));
            }
        }
        if (c.zRow > 1 && c.zCol > 1) {
            CHECK(!zt.isContiguous());
            /* 非连续张量上的 view/flat 必须响亮失败 */
            CHECK_THROWS(zt.view(Shape{c.zRow, c.zCol}), std::logic_error);
            CHECK_THROWS(zt.flat(), std::logic_error);
        }

        /* contiguous(): 与手工读原张量逐位一致; 非连续源会另开缓冲, 连续源零拷贝共享 */
        Tensor zc = zt.contiguous();
        CHECK(zc.isContiguous());
        CHECK(zc.shape() == zt.shape());
        if (!zt.isContiguous()) {
            CHECK(!zc.sharesStorageWith(z));
        } else {
            CHECK(zc.sharesStorageWith(z));          /* 已连续 -> 直接共享 */
        }
        for (int i : sampleIndices(c.zRow)) {
            for (int j : sampleIndices(c.zCol)) { CHECK_NEAR(zc.at(j, i), z.at(i, j)); }
        }
    }

    /* kikj 的 5 组 (zR,zC,xR,xC): z = x^T*y */
    struct CaseK { int zR, zC, xR, xC; };
    const std::vector<CaseK> kcases = {
        {90, 90, 360, 90}, {64, 192, 90, 192}, {192, 64, 90, 64},
        {90, 192, 90, 64}, {7, 17, 9, 9},
    };
    for (const auto &c : kcases) {
        Tensor z{c.zR, c.zC};
        Tensor x{c.xR, c.xC};
        Tensor y{c.xR, c.zC};
        CHECK(z.numel() == (std::int64_t)c.zR * c.zC);
        CHECK(x.numel() == (std::int64_t)c.xR * c.xC);
        CHECK(y.numel() == (std::int64_t)c.xR * c.zC);
        CHECK_NEAR((double)(&z.at(c.zR - 1, c.zC - 1) - z.data()),
                   (double)refOffset({c.zR - 1, c.zC - 1}, {c.zR, c.zC}));
        CHECK_NEAR((double)(&x.at(c.xR - 1, c.xC - 1) - x.data()),
                   (double)refOffset({c.xR - 1, c.xC - 1}, {c.xR, c.xC}));
    }
}

/* ---------------------------------------------------------------------------
 * 3) 迁移: probe_gemv_bits 的 4 组权重形状 + 行/列切片视图
 * ------------------------------------------------------------------------- */
static void testGemvShapeTable()
{
    std::printf("[3] 迁移 probe_gemv_bits 的 4 组 GEMV 权重形状\n");

    struct W { int M, K; };
    const std::vector<W> shapes = {
        {1710, 1710},   /* TB 输出投影 */
        {114, 1710},    /* 单头 wq */
        {360, 1710},    /* FFN */
        {8100, 64},     /* 策略头 (K 小) */
    };
    for (const auto &s : shapes) {
        Tensor w{s.M, s.K};
        CHECK(w.numel() == (std::int64_t)s.M * s.K);
        CHECK(w.isContiguous());
        CHECK(w.stride()[0] == s.K && w.stride()[1] == 1);

        /* 第 r 行作为视图: (1,K) -> squeeze -> (K,), 起点 r*K */
        const int rows[2] = {0, s.M - 1};
        for (int r : rows) {
            Tensor row = w.slice(0, r, r + 1);
            CHECK(row.shape()[0] == 1 && row.shape()[1] == s.K);
            CHECK(row.sharesStorageWith(w));
            CHECK_NEAR((double)(row.data() - w.data()), (double)r * s.K);
            Tensor v = row.squeeze();
            CHECK(v.rank() == 1 && v.shape()[0] == s.K);
            CHECK(v.isContiguous());
            CHECK_NEAR((double)(&v.at(s.K - 1) - v.data()), (double)(s.K - 1));
        }

        /* 最后一列作为视图: (M,1), 行步长仍是 K */
        Tensor col = w.slice(1, s.K - 1, s.K);
        CHECK(col.shape()[0] == s.M && col.shape()[1] == 1);
        CHECK(col.stride()[0] == s.K);
        Tensor colv = col.squeeze();
        CHECK(colv.rank() == 1 && colv.shape()[0] == s.M);
        CHECK(colv.stride()[0] == s.K);
        CHECK(!colv.isContiguous() || s.M == 1);
        CHECK_NEAR((double)(&colv.at(s.M - 1) - colv.data()), (double)(s.M - 1) * s.K);
    }
}

/* ---------------------------------------------------------------------------
 * 4) 迁移: probe_alloc 的形状 + 秩 5 的 permute 往返
 * ------------------------------------------------------------------------- */
static void testAllocShapes()
{
    std::printf("[4] 迁移 probe_alloc 的形状与索引映射\n");

    Tensor a{19, 1};
    CHECK(a.numel() == 19);
    CHECK(a.isContiguous());                  /* 行主序 (19,1) 的连续步长正是 (1,1) */

    Tensor b{90, 64};
    CHECK(b.numel() == 5760);
    CHECK(b.isContiguous());

    Tensor c{2, 90, 64};
    CHECK(c.numel() == 11520);
    CHECK(c.stride()[0] == 5760 && c.stride()[1] == 64 && c.stride()[2] == 1);
    CHECK_NEAR((double)(&c.at(1, 89, 63) - c.data()),
               (double)refOffset({1, 89, 63}, {2, 90, 64}));

    Tensor d{2, 3, 4, 5, 6};                  /* 秩 5 */
    CHECK(d.rank() == 5);
    CHECK(d.numel() == 720);
    CHECK_NEAR((double)(&d.at(1, 2, 3, 4, 5) - d.data()),
               (double)refOffset({1, 2, 3, 4, 5}, {2, 3, 4, 5, 6}));

    Tensor p = d.permute({4, 3, 2, 1, 0});
    CHECK((p.shape() == Shape{6, 5, 4, 3, 2}));
    CHECK_NEAR(p.at(5, 4, 3, 2, 1), d.at(1, 2, 3, 4, 5));
    Tensor pr = p.permute({4, 3, 2, 1, 0});
    CHECK(pr.shape() == d.shape());
    CHECK(pr.isContiguous());
    CHECK_NEAR(pr.at(1, 2, 3, 4, 5), d.at(1, 2, 3, 4, 5));
}

/* ---------------------------------------------------------------------------
 * 5) 视图语义: permute / squeeze / unsqueeze / broadcastTo / view
 * ------------------------------------------------------------------------- */
static void testViews()
{
    std::printf("[5] 视图语义 (O(1), 共享 Storage)\n");

    Tensor a{2, 3, 4};
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 3; ++j) {
            for (int k = 0; k < 4; ++k) { a.at(i, j, k) = (float)(i * 100 + j * 10 + k); }
        }
    }

    Tensor p = a.permute({2, 0, 1});
    CHECK((p.shape() == Shape{4, 2, 3}));
    CHECK(p.stride()[0] == 1 && p.stride()[1] == 12 && p.stride()[2] == 4);
    CHECK(p.at(3, 1, 2) == a.at(1, 2, 3));
    CHECK(!p.isContiguous());

    /* unsqueeze/squeeze 往返 (在非连续张量上也成立)
       ⚠ unsqueeze(3) 是在**当前第 3 维之前**插入: (1,4,2,3) -> (1,4,2,1,3) (PyTorch 口径) */
    Tensor s = p.unsqueeze(0).unsqueeze(3);
    CHECK((s.shape() == Shape{1, 4, 2, 1, 3}));
    Tensor s2 = s.squeeze();
    CHECK(s2.shape() == p.shape());
    CHECK(s2.stride()[0] == p.stride()[0]);
    CHECK(s2.stride()[2] == p.stride()[2]);
    CHECK(s2.at(3, 1, 2) == a.at(1, 2, 3));

    /* broadcastTo: 尺寸 1 的维 -> stride 0 */
    Tensor one{1, 3, 4};
    Tensor bc = one.broadcastTo(Shape{2, 3, 4});
    CHECK(bc.stride()[0] == 0);
    CHECK(bc.at(1, 2, 3) == bc.at(0, 2, 3));
    CHECK(bc.sharesStorageWith(one));
    CHECK_THROWS(one.broadcastTo(Shape{2, 4, 4}), std::invalid_argument);   /* 3 -> 4 不可广播 */

    /* view 要求连续 + 元素数不变 */
    Tensor v = a.view(Shape{6, 4});
    CHECK((v.shape() == Shape{6, 4}));
    CHECK(v.at(5, 3) == a.at(1, 2, 3));
    CHECK_THROWS(a.view(Shape{5, 4}), std::invalid_argument);
    CHECK_THROWS(p.view(Shape{24, 1}), std::logic_error);

    /* 非法 permute / 越界访问都要响亮失败 */
    CHECK_THROWS(a.permute({0, 0, 1}), std::invalid_argument);
    CHECK_THROWS(a.permute({0, 1}), std::invalid_argument);
    CHECK_THROWS(a.at(2, 0, 0), std::out_of_range);
    CHECK_THROWS(a.at(0, 0), std::invalid_argument);
}

/* ---------------------------------------------------------------------------
 * 6) 拷贝 / 别名 / 版本号 / 设备
 * ------------------------------------------------------------------------- */
static void testCopyAliasVersion()
{
    std::printf("[6] 拷贝 / 别名 / 版本号 / 设备\n");

    Tensor a = Tensor::zeros({2, 3});
    CHECK(a.numel() == 6);
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 3; ++j) { CHECK(a.at(i, j) == 0.0f); }
    }
    a.at(1, 2) = 7.0f;
    CHECK(a.at(1, 2) == 7.0f);

    /* clone: 独立缓冲 */
    Tensor cl = a.clone();
    CHECK(!cl.sharesStorageWith(a));
    cl.at(0, 0) = 5.0f;
    CHECK(a.at(0, 0) == 0.0f);
    CHECK(cl.at(1, 2) == 7.0f);

    /* 视图共享 + version: 基址改写后, 视图读到新值且版本号一致 */
    Tensor v = a.slice(0, 1, 2).squeeze();
    CHECK(v.sharesStorageWith(a));
    const std::uint32_t ver0 = a.version();
    a.at(1, 0) = 9.0f;
    a.markMutated();
    CHECK(a.version() == ver0 + 1);
    CHECK(v.version() == a.version());
    CHECK(v.at(0) == 9.0f);

    /* fill 自增版本号 */
    const std::uint32_t ver1 = a.version();
    a.fill(2.0f);
    CHECK(a.version() == ver1 + 1);
    CHECK(a.at(1, 1) == 2.0f);

    /* contiguous() 对已连续张量零拷贝 */
    CHECK(a.contiguous().sharesStorageWith(a));

    /* to(CPU) = 拷贝 (与设备无关的语义, T1 就钉住) */
    Tensor cpuCopy = a.to(rlcore::Device::CPU);
    CHECK(!cpuCopy.sharesStorageWith(a));

    /* to(GPU): 有设备时往返逐位相同; 没设备时必须响亮失败 (两条都要断, 不能静默跳过)。
       设备维度的完整用例在 test_rlcore_device.cpp (T3)。 */
    if (rlcore::data_copy::available()) {
        Tensor g = a.to(rlcore::Device::GPU);
        CHECK(g.device() == rlcore::Device::GPU);
        Tensor gback = g.to(rlcore::Device::CPU);
        CHECK(!gback.sharesStorageWith(a));
        CHECK(gback.at(1, 1) == a.at(1, 1));
    } else {
        CHECK_THROWS(a.to(rlcore::Device::GPU), std::runtime_error);
    }

    /* fromHost: 别名外部缓冲, 不接管所有权 */
    float external[6] = {1, 2, 3, 4, 5, 6};
    Tensor h = Tensor::fromHost(external, Shape{2, 3});
    CHECK(h.at(1, 2) == 6.0f);
    external[0] = 42.0f;
    CHECK(h.at(0, 0) == 42.0f);
    CHECK(h.numel() == 6);
}

/* ---------------------------------------------------------------------------
 * 7) contiguous() 的值语义 (非连续源) 与 slice 视图的起点
 * ------------------------------------------------------------------------- */
static void testContiguousValues()
{
    std::printf("[7] contiguous() 对非连续源的值语义\n");

    Tensor a{2, 3, 4};
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 3; ++j) {
            for (int k = 0; k < 4; ++k) { a.at(i, j, k) = (float)(i * 100 + j * 10 + k); }
        }
    }

    /* p = permute(2,1,0): 形状 (4,3,2), p(k,j,i) == a(i,j,k) */
    Tensor p = a.permute({2, 1, 0});
    Tensor c = p.contiguous();
    CHECK(c.isContiguous());
    CHECK(!c.sharesStorageWith(p));
    for (int k = 0; k < 4; ++k) {
        for (int j = 0; j < 3; ++j) {
            for (int i = 0; i < 2; ++i) {
                CHECK_NEAR(c.at(k, j, i), p.at(k, j, i));
                CHECK_NEAR(c.at(k, j, i), (float)(i * 100 + j * 10 + k));
            }
        }
    }
    const float *f = c.flat();
    /* c 的形状是 (4,3,2) = (k,j,i), 行主序下标 = (k*3 + j)*2 + i */
    CHECK(f[0] == 0.0f);                 /* (k,j,i)=(0,0,0) -> a(0,0,0)=0   */
    CHECK(f[1] == 100.0f);               /* (0,0,1) -> a(1,0,0)=100: i 变化最快 */
    CHECK(f[4] == 20.0f);                /* (0,2,0) -> a(0,2,0)=20: 然后是 j   */

    /* slice 视图: 起点偏移 + contiguous 展开 */
    Tensor sl = a.slice(1, 1, 3);        /* 形状 (2,2,4) */
    CHECK((sl.shape() == Shape{2, 2, 4}));
    CHECK_NEAR((double)(sl.data() - a.data()), 4.0);   /* j=1 -> 偏移 4 */
    Tensor slc = sl.contiguous();
    CHECK(slc.isContiguous());
    CHECK(slc.numel() == sl.numel());
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            for (int k : sampleIndices(4)) {
                CHECK_NEAR(slc.at(i, j, k), sl.at(i, j, k));
                CHECK_NEAR(slc.at(i, j, k), (float)(i * 100 + (j + 1) * 10 + k));
            }
        }
    }
}

int main()
{
    std::printf("==== rlcore::Tensor 语义测试 (T1; 形状表迁移自 chinesechess/test) ====\n");
    testShapeStride();
    testMatMulShapeTable();
    testGemvShapeTable();
    testAllocShapes();
    testViews();
    testCopyAliasVersion();
    testContiguousValues();
    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
