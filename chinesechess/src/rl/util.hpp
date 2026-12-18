#ifndef UTIL_HPP
#define UTIL_HPP
#include <atomic>
#include <cstdlib>   /* [2026-11 R1] std::getenv / std::atol / std::srand (见 seedLegacySrand) */
#include <vector>
#include <random>
#include <ctime>
#include <cmath>
#include <cstddef>
#include "tensor.hpp"
/* [2026-12 D1] simd 内核与批量算子现在都在 rlcore：
   本文件用 `simdops::`（逐元素就地内核，与 v1 的 op= 是同一组实现）与
   `linalg::`（归约自由函数，v1 的 max/argmax/mean 等成员）。 */
#include "simd_ops.hpp"
#include "linalg/reduce.h"

namespace RL {

constexpr static float pi = 3.1415926535898;

struct Random {
    /*
       线程安全: 引擎改成**每条线程一份**。

       以前 engine / generator 是进程级全局静态量, 而 uniform()/categorical()/normal()
       会被多处并发调用 —— 至少包括 GUI 的 m_bgTrainThread 与主线程 (chessboard.cpp
       的自对弈/后台训练), 以及本项目新增的多线程分身自对弈 worker。std::minstd_rand
       与 std::mt19937 都不是线程安全的, 并发使用是数据竞争 (UB), 症状是偶发的权重
       初始化错乱、采样序列异常, 而且极难复现。这是**修一个既有缺陷**, 不只是为多线程
       让路。

       单线程行为完全不变: 所有访问都在同一条线程, 拿到的还是同一个引擎、同一条序列。
       多线程下每条线程有独立引擎; 默认种子由线程身份派生, 所以两条线程**不会**退化成
       同一条随机序列 (worker 忘了播种也不会跑出一样的棋); 需要整轮可复现时, worker
       入口显式调 seedCurrentThread(index) —— index 由调用方给, 不依赖线程创建顺序,
       因此并行跑也完全可复现。

       **thread_local 的初始化式必须是"纯函数"** —— 这是踩过坑的硬约束:
       初始化的值只能来自 threadSalt() 这种普通函数调用, 不能涉及任何静态对象、
       std::call_once 或 std::random_device。原因写在 util.cpp 里 threadSalt() 的注释:
       UCRT 的 _Init_thread_header/_Init_thread_footer 之间跑用户初始化代码, 而那把锁
       不可重入, 在初始化式里再触发一次静态/TLS 初始化就会死锁。实测症状是
       test_sparse_moe 在 main 之前挂死 (CPU 不再增长、线程全部 Wait), 而且**间歇**发作。
    */
    static std::atomic<unsigned> baseSeed;
    static thread_local std::default_random_engine engine;
    static thread_local std::mt19937 generator;

    /* 设定进程级基种子并立即播种当前线程。用它替代 Random::engine.seed(x) */
    static void setSeed(unsigned s);
    /* worker 线程入口调用: 用 (baseSeed, index) 确定性地播种本线程 */
    static void seedCurrentThread(unsigned index);
    /*
       ================================================================
       [2026-11 R1] 进程级种子的唯一来源 (给还在用 std::rand() 的老代码用)
       ================================================================
       背景 (本工程实测过的一次事故): `MCTS` 与 `PPOMCTSAgent` 的构造函数里都有一句
       `std::srand((unsigned)std::time(nullptr))`。种子取**墙钟** ⇒ 同进程内可复现,
       **跨进程不可复现** —— `chinesechess/docs/mcts_sims_scaling.md` §4 记的 `800 次选点 vs 800 次
       重跑 = 0/12 相同` 就是它 (两次运行 = 两个进程)。而 `dev_sacmoetb_strength_2026_09.md`
       §5.0 记过更狠的后果: 锚点随机流不一致把一条不存在的单调趋势"量"了出来。

       做法: 环境变量 `CHESS_SEED` 是唯一入口。
         * 设了 (例如 `CHESS_SEED=12345`) ⇒ 所有随机源都由它派生 ⇒ **跨进程可复现**;
         * 没设 ⇒ 保持改动前口径 (墙钟播种), GUI 的"每局都不一样"不受影响。
       这样"默认逐位不变"与"CI/对局可复现"两件事同时成立。
       ⚠ 只覆盖 std::rand() 那一路; `RL::Random` 自己那条路仍然要显式 `setSeed()`
         (工具已经都这么做了)。
    */
    /*
       ⚠ 这两个函数刻意是 **header-only inline**: `mcts.cpp` 被十几个目标直接链接,
       而那些目标里有一半**不含** `rl/util.cpp`(例如 test_mcts 只链 mcts.cpp + chess.cpp)。
       放在 .cpp 里会让它们全部 LNK2019 —— 第一次构建就是这样炸的。
       函数内的 `static bool` 在 inline 语义下全进程只有一份, 所以"只播一次"仍然成立。
    */
    static bool envSeed(unsigned *out)
    {
        const char *s = std::getenv("CHESS_SEED");
        if (s == nullptr || s[0] == '\0') { return false; }
        const long v = std::atol(s);
        if (v <= 0) { return false; }
        if (out != nullptr) { *out = (unsigned)v; }
        return true;
    }
    /*
       [2026-12-19] std::rand() 那一支的**显式**种子 —— 让工具能"只给 --seed"就整轮可复现。

       为什么需要它 (实测, chinesechess/docs/tjong_style_training_2026_12.md §10.7):
       `MCTS` 的 EXPANSION/模拟、`Chess::sample`(随机开局)、`ABAgent` 的 tie-break 全走
       `std::rand()`，而 `bench_vs_mcts --seed=N` 只调了 `RL::Random::setSeed(N)` ——
       `std::rand` 那一支仍然由墙钟播种 ⇒ **同一个检查点、同一个 --seed，两次运行的
       ① 训练前读数不同**（实测 66.7% vs 91.7% vs 91.7%，12 局）。
       以前只能靠外部 `CHESS_SEED=N` 环境变量; 现在工具里一行 `setLegacySeed(seed)` 就够。

       默认 (没人调用) **完全不变**: `legacySeedRef()` 为 0 ⇒ 走原来的 CHESS_SEED / 墙钟。
       函数内 static ⇒ inline 语义下全进程只有一份，且不引入 util.cpp 的链接依赖
       (同 `seedLegacySrand` / `fp16ResidentRef` 的理由)。
    */
    inline static std::atomic<unsigned>& legacySeedRef()
    {
        static std::atomic<unsigned> v{ 0u };
        return v;
    }
    static void setLegacySeed(unsigned s)
    {
        const unsigned v = (s != 0u) ? s : 1u;   /* 0 会被 seedLegacySrand 当成"没设" */
        legacySeedRef().store(v);
        std::srand(v);
    }
    static void seedLegacySrand()
    {
        if (legacySeedRef().load() != 0u) { return; }  /* 已被 setLegacySeed 显式播过 */
        static bool seeded = false;
        if (seeded) { return; }
        seeded = true;
        unsigned s = 0u;
        if (envSeed(&s)) {
            std::srand(s);
            return;
        }
        std::srand((unsigned int)std::time(nullptr));
    }

    /* ------------------------------------------------------------------
       [2026-12 R1.10] fp16 常驻权重开关

       为什么放在这里: 它是 **header-only inline** 的同一个理由 —— 用到它的 TU
       有一半不链 `rl/util.cpp`（`layer.h` 被所有 agent/测试直接包含）。

       默认**关** ⇒ 与改动前逐位相同（存量 golden 指纹全部不动）。
       打开方式: `RL::setFp16Resident(true)` 或环境变量 `CHESS_FP16=1`。
       打开后 FC 层的 `w` 会额外存一份 fp16 副本，前向走 `gemvHalf`
       （权重以 fp16 常驻 ⇒ 每次前向少读一半字节）。数值口径见
       `chinesechess/docs/llm_asm_borrow_plan_2026_12.md` Part 14（有损但已过 parity 闸门）。
       ------------------------------------------------------------------ */
    inline static bool& fp16ResidentRef()
    {
        static bool on = false;
        static bool inited = false;
        if (!inited) {
            inited = true;
            const char *s = std::getenv("CHESS_FP16");
            if (s != nullptr && s[0] != '\0' && s[0] != '0') { on = true; }
        }
        return on;
    }
    inline static bool fp16Resident() { return fp16ResidentRef(); }
    /*
       [2026-12 R1.13] INT8/Q8_0 常驻开关（env `CHESS_Q8=1`）。优先级高于 fp16:
       两者都开时走 Q8。**默认关 ⇒ 与改动前逐位相同。**
       数值: 权重与激活都被量化（相对误差 ~2e-3）⇒ 必须过 parity 门槛。
    */
    inline static bool& q8ResidentRef()
    {
        static bool on = false;
        static bool inited = false;
        if (!inited) {
            inited = true;
            const char *s = std::getenv("CHESS_Q8");
            if (s != nullptr && s[0] != '\0' && s[0] != '0') { on = true; }
        }
        return on;
    }
    inline static bool q8Resident() { return q8ResidentRef(); }
    inline static void setQ8Resident(bool on) { q8ResidentRef() = on; }
    inline static void setFp16Resident(bool on) { fp16ResidentRef() = on; }
    inline static int categorical(const Tensor& p)
    {
        /* v1: `p.begin(), p.end()`；新 API 没有成员迭代器 ⇒ 用 data()+numel() 裸指针区间 */
        std::discrete_distribution<int> distribution(p.data(), p.data() + p.numel());
        return distribution(Random::generator);
    }
    inline static void uniform(Tensor &x, float x1, float x2)
    {
        std::uniform_real_distribution<float> distribution(x1, x2);
        for (std::size_t i = 0; i < x.numel(); i++) {
            x[i] = distribution(Random::engine);
        }
        return;
    }
    inline static void bernoulli(Tensor &x, float p)
    {
        std::bernoulli_distribution distribution(p);
        for (std::size_t i = 0; i <x.numel(); i++) {
            x[i] = distribution(Random::engine) / (1 - p);
        }
        return;
    }
    inline static void normal(Tensor &x, float u, float sigma)
    {
        std::normal_distribution<float> distribution(u, sigma);
        for (std::size_t i = 0; i <x.numel(); i++) {
            x[i] = distribution(Random::generator);
        }
        return;
    }

    /*
       ---- Gamma(alpha, 1) 采样 (Marsaglia-Tsang) ----

       存在的理由: AlphaZero 的根节点探索噪声是 Dirichlet, 而 Dirichlet(alpha) 的标准
       构造就是"K 个独立 Gamma(alpha,1) 归一化"。内核里原来只有 uniform / normal /
       categorical, **没有任何 Gamma 采样器** —— 这正是全仓两个 MCTS agent
       (PPOMCTSAgent / SACAZAgent) 都没有根噪声的直接原因: 不是不想要, 是没工具。

       算法: alpha >= 1 用 Marsaglia-Tsang 的 squeeze + 对数接受/拒绝; alpha < 1 借
       恒等式 G(alpha) = G(alpha+1)·U^(1/alpha) 提升 (标准做法, 避免小 alpha 时拒绝率
       爆炸)。期望迭代数约 1.03 (squeeze 命中率 ~97%), 与 alpha 无关。
    */
    inline static float gamma(float alpha)
    {
        if (!(alpha > 0.0f)) {
            return 0.0f;
        }
        const bool boost = (alpha < 1.0f);
        const float a = boost ? (alpha + 1.0f) : alpha;
        const float d = a - 1.0f / 3.0f;
        const float c = 1.0f / std::sqrt(9.0f * d);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        float x = 0.0f;
        float v = 0.0f;
        for (;;) {
            do {
                x = nd(Random::generator);
                v = 1.0f + c * x;
            } while (v <= 0.0f);
            v = v * v * v;
            const float u = ud(Random::generator);
            if (u < 1.0f - 0.0331f * x * x * x * x) {
                break;                      /* squeeze: 直接接受 */
            }
            if (std::log(u) < 0.5f * x * x + d * (1.0f - v + std::log(v))) {
                break;                      /* 精确的对数接受判据 */
            }
        }
        float g = d * v;
        if (boost) {
            g *= std::pow(ud(Random::generator), 1.0f / alpha);
        }
        return g;
    }

    /*
       ---- Dirichlet(alpha) 采样, 写进 out 并归一化 ----

       用 float 累加足够: K 最多 ~50 (中局合法着法数), 结果随后要与 float 先验做凸组合。

       **零样本兜底**: Gamma(alpha) 在 alpha 很小或 U 取到 0 时可能返回 0/非规格化数。
       个别分量为 0 本身无害 (混完噪声那条着法的先验就是 (1-eps)P); 但若**全部**为 0,
       归一化会除以 0 产生 NaN, 而 NaN 会顺着 PUCT 污染整棵树的 Q。所以显式兜底成均匀
       分布 —— 绝不产生 NaN。
    */
    inline static void dirichlet(std::vector<float> &out, float alpha)
    {
        const std::size_t n = out.size();
        if (n == 0) {
            return;
        }
        double sum = 0.0;
        for (std::size_t i = 0; i < n; i++) {
            float g = gamma(alpha);
            if (!(g > 0.0f)) {
                g = 1e-8f;                  /* 0 / 非规格化 / NaN 一律兜底 */
            }
            out[i] = g;
            sum += (double)g;
        }
        if (!(sum > 0.0)) {
            const float u = 1.0f / (float)n;
            for (std::size_t i = 0; i < n; i++) {
                out[i] = u;
            }
            return;
        }
        const float inv = (float)(1.0 / sum);
        for (std::size_t i = 0; i < n; i++) {
            out[i] *= inv;
        }
    }
};

namespace Norm {
    inline float l1(const Tensor &x1, const Tensor& x2)
    {
        float s = 0;
        for (std::size_t i = 0; i < x1.numel(); i++) {
            float d = std::abs(x1[i] - x2[i]);
            s += d;
        }
        return s;
    }
    inline float l2(const Tensor &x1, const Tensor& x2)
    {
        float s = 0;
        for (std::size_t i = 0; i < x1.numel(); i++) {
            float d = x1[i] - x2[i];
            s += d*d;
        }
        return std::sqrt(s);
    }
    inline float lp(const Tensor &x1, const Tensor& x2, float p)
    {
        float s = 0;
        for (std::size_t i = 0; i < x1.numel(); i++) {
            float d = x1[i] - x2[i];
            s += std::pow(d, p);
        }
        return std::pow(s, 1.0/p);
    }
    inline float l8(const Tensor &x1, const Tensor& x2)
    {
        float s = x1[0] - x2[0];
        for (std::size_t i = 1; i < x1.numel(); i++) {
            float d = x1[i] - x2[i];
            if (d > s) {
                s = d;
            }
        }
        return s;
    }
}
inline float sigmoid(float x)
{
    return 1.0/(1 + std::exp(-x));
}
inline Tensor& sqrt(Tensor& x)
{
    for (std::size_t i = 0; i < x.numel(); i++) {
        x[i] = std::sqrt(x[i]);
    }
    return x;
}

inline Tensor& exp(Tensor& x)
{
    for (std::size_t i = 0; i < x.numel(); i++) {
        x[i] = std::exp(x[i]);
    }
    return x;
}

inline Tensor& log(Tensor& x)
{
    for (std::size_t i = 0; i < x.numel(); i++) {
        x[i] = std::log(x[i]);
    }
    return x;
}

inline Tensor& tanh(Tensor& x)
{
    for (std::size_t i = 0; i < x.numel(); i++) {
        x[i] = std::tanh(x[i]);
    }
    return x;
}

inline Tensor& sin(Tensor& x)
{
    for (std::size_t i = 0; i < x.numel(); i++) {
        x[i] = std::sin(x[i]);
    }
    return x;
}

inline Tensor& cos(Tensor& x)
{
    for (std::size_t i = 0; i < x.numel(); i++) {
        x[i] = std::cos(x[i]);
    }
    return x;
}

/*
   ============================================================
    [2026-10 P2-附] 删掉 6 个**按值返回**版单目函数
   ============================================================
   这里原来是 `Tensor sqrt/exp/log/tanh/sin/cos(const Tensor& x)`: 每个都
   `Tensor y(x.shape)` 再逐元素算 —— 也就是**每次调用整块深拷贝一个张量**
   (正是 `chinesechess/docs/tensor_optimization_plan.md` §1.2 里"拷贝构造 vs 赋值 11×"那一类成本)。

   为什么可以删（判据 = `src/` + `test/` 双零命中 + 重载决议）: 全仓只有 2 处
   `RL::tanh(...)` 调用 —— `src/rl/layer.h:927`(`TanhNorm::forward`) 与
   `test/probe_tanh_norm_ops_main.cpp:119`，而**两处的实参都是非 const 左值**
   (`o1`)，所以重载决议选中的一直是**就地版** `Tensor& tanh(Tensor&)`（上面那一组），
   按值版**一次都没有被调用过**。

   还在用的是上面 6 个**就地版** (`inline Tensor& sqrt(Tensor&)` 等) 与下面的
   `normalize/zscore/clamp/...`。删除后由编译器确认无遗漏（全量构建 0 error）。
*/

inline Tensor upTriangle(int rows, int cols)
{
    Tensor x = Tensor::zeros(Shape({rows, cols}));   /* v1 构造是零填充，只写上半三角 */
    for (int i = 0; i < rows; i++) {
        for (int j = i + 1; j < cols; j++) {
            x.at(i, j) = 1;
        }
    }
    return x;
}

inline Tensor lowTriangle(int rows, int cols)
{
    Tensor x = Tensor::zeros(Shape({rows, cols}));   /* v1 构造是零填充，只写下半三角 */
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < i; j++) {
            x.at(i, j) = 1;
        }
    }
    return x;
}

/*
   exponential moving average

   ⚠ [2026-10] 第二个参数原来是 `const Tensor xi` —— **按值传** ⇒ 每次调用把源张量
   整块深拷贝一遍。它是 `softUpdateTo` 的唯一实现路径 (Polyak 软更新), 调用点密集:
   `layer.h:254,256`、`attention.hpp:338-340,579-581,975`、`concat.hpp`、`transformer.hpp:442-445`、
   `moe.hpp:340-341`。按 SACAZ MoE TB 的 MHA 尺寸 (一个投影 1263² = 6.38 MB, 四个投影)
   算, 一层每次软更新白拷 ≈25.5 MB、4 个专家 ≈102 MB【推理·算式, 未做 A/B】。
   改成 `const Tensor &` 是**零语义变化**的一行改动。
*/
inline void lerp(Tensor &x, const Tensor &xi, float r)
{
    for (std::size_t i = 0; i < x.numel(); i++) {
        x[i] = (1 - r) * x[i] + r * xi[i];
    }
    return;
}

inline Tensor onehot(const Tensor &xi)
{
    Tensor xo = Tensor::zeros(xi.shape());   /* v1 构造是零填充（只写一个 one-hot 位） */
    int k = (int)linalg::argmax(xi);
    xo[k] = 1;
    return xo;
}

float gaussian(float x, float u, float sigma);
/* Clamp x into [lo, hi]. The parameters used to be named (sup, inf), which
   read as the opposite bounds of what they actually are. */
float clip(float x, float lo, float hi);
float hmean(const Tensor &x);
float gmean(const Tensor &x);
float variance(const Tensor &x, float u);
float covariance(const Tensor& x1, const Tensor& x2);
void zscore(Tensor &x);
void normalize(Tensor &x);

inline float entropy(float p)
{
    return -p*std::log(p + 1e-7);
}
namespace Metrics {
/* Kullback Leibler Divergence: KL(p||q) = Σ p*log(p/q) */
inline float KL(float p, float q)
{
    return p*std::log(p/q);
}

/* Jensen-Shannon */
inline float JS(float p, float q)
{
    float r = (p + q)/2;
    return (KL(p, r) + KL(q, r))/2;
}

}


inline float M3(const Tensor &x, float u)
{
    float s = 0;
    for (std::size_t i = 0; i < x.numel(); i++) {
        float d = x[i] - u;
        s += d*d*d;
    }
    return s/float(x.numel());
}

inline float M4(const Tensor &x, float u)
{
    float s = 0;
    for (std::size_t i = 0; i < x.numel(); i++) {
        float d = x[i] - u;
        s += d*d*d*d;
    }
    return s/float(x.numel());
}

inline void clamp(Tensor &x, float x1, float x2)
{
    std::uniform_real_distribution<float> uniform(x1, x2);
    for (std::size_t i = 0; i < x.numel(); i++) {
        float xi = x[i];
        x[i] = xi < x1 ? x1 : xi;
        x[i] = xi > x2 ? x2 : xi;
    }
    return;
}

template<typename T>
inline void uniformRand(T &x, float x1, float x2)
{
    std::uniform_real_distribution<float> uniform(x1, x2);
    for (std::size_t i = 0; i < x.numel(); i++) {
        x[i] = uniform(Random::engine);
    }
    return;
}

inline Tensor& eGreedy(Tensor& x, float exploringRate, bool hard)
{
    std::uniform_real_distribution<float> uniformReal(0, 1);
    float p = uniformReal(Random::engine);
    if (p < exploringRate) {
        if (hard) {
            x.fill(0.0f);   /* v1: x.zero() */
        }
        std::uniform_int_distribution<int> uniform(0, x.numel() - 1);
        int index = uniform(Random::engine);
        x[index] = 1;
    }
    return x;
}

inline Tensor& noise(Tensor& x)
{
    Tensor epsilon = Tensor::zeros(x.shape());   /* v1 构造是零填充 */
    Random::uniform(epsilon, 0, 2);
    simdops::add(x.data(), x.data(), epsilon.data(), (std::size_t)x.numel());  /* v1: x += epsilon */
    float m = linalg::maxValue(x);
    /* Guard the normalization: dividing by a zero max produced inf/NaN. */
    if (std::fabs(m) > 1e-12f) {
        simdops::div(x.data(), x.data(), m, (std::size_t)x.numel());              /* v1: x /= m */
    }
    return x;
}

inline Tensor& noise(Tensor& x, float exploringRate)
{
    std::uniform_real_distribution<float> uniform(0, 1);
    float p = uniform(Random::engine);
    if (p < exploringRate) {
        Tensor epsilon = Tensor::zeros(x.shape());   /* v1 构造是零填充 */
        Random::uniform(epsilon, 0, 2);
        simdops::add(x.data(), x.data(), epsilon.data(), (std::size_t)x.numel());  /* v1: x += epsilon */
        float m = linalg::maxValue(x);
        if (std::fabs(m) > 1e-12f) {
        simdops::div(x.data(), x.data(), m, (std::size_t)x.numel());          /* v1: x /= m */
        }
    }
    return x;
}

inline Tensor& softmax(Tensor &x)
{
    /* [2026-12 R1.18 / Part 20] 向量化分支：注意力真正走的是**这个**原地版本
       （`attention.hpp:281` 的 `softmax(z)`），不是 `activate.h` 的 `Softmax::f`。
       打开 `simdops::softmaxVec()`（env `CHESS_SOFTMAX_VEC=1`）时把标量
       `std::exp` 循环换成 8 宽 Cephes exp —— **会改舍入**，所以默认关。 */
    if (simdops::softmaxVec()) {
        const std::size_t n = x.numel();
        if (n == 0) { return x; }
        float *p = x.data();
        const float maxValue = linalg::maxValue(x);
        simdops::sub(p, p, maxValue, n);
        simdops::exp(p, p, n);
        const float s = simdops::sum(p, n);
        simdops::div(p, p, s, n);
        return x;
    }
    float s = 0;
    float maxValue = linalg::maxValue(x);
    simdops::sub(x.data(), x.data(), maxValue, (std::size_t)x.numel());         /* v1: x -= maxValue */
    for (std::size_t i = 0; i < x.numel(); i++) {
        x[i] = std::exp(x[i]);
        s += x[i];
    }
    simdops::div(x.data(), x.data(), s, (std::size_t)x.numel());               /* v1: x /= s */
    return x;
}

inline Tensor& gumbelSoftmax(Tensor &x, float tau)
{
    Tensor epsilon = Tensor::zeros(x.shape());   /* v1 构造是零填充 */
    Random::uniform(epsilon, 0, 1);
    for (std::size_t i = 0; i < epsilon.numel(); i++) {
        epsilon[i] = -std::log(-std::log(epsilon[i] + 1e-7) + 1e-7);
    }
    simdops::add(x.data(), x.data(), epsilon.data(), (std::size_t)x.numel());  /* v1: x += epsilon */
    simdops::div(x.data(), x.data(), tau, (std::size_t)x.numel());             /* v1: x /= tau */
    softmax(x);   /* v1: x = softmax(x) —— 就地版返回 *this，赋值是自我拷贝，删掉 */

    return x;
}

inline Tensor& gumbelSoftmax(Tensor &x, const Tensor& tau)
{
    Tensor epsilon = Tensor::zeros(x.shape());   /* v1 构造是零填充 */
    Random::uniform(epsilon, 0, 1);
    for (std::size_t i = 0; i < epsilon.numel(); i++) {
        epsilon[i] = -std::log(-std::log(epsilon[i] + 1e-7) + 1e-7);
    }
    simdops::add(x.data(), x.data(), epsilon.data(), (std::size_t)x.numel());  /* v1: x += epsilon */
    /* v1: x /= tau —— 这个重载的 tau 是**张量**，走逐元素的 div（逐位同 v1 的 operator/(T)） */
    simdops::div(x.data(), x.data(), tau.data(), (std::size_t)x.numel());
    softmax(x);
    return x;
}

}
#endif // UTIL_HPP
