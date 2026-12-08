# rlcore Tensor 设计（参考 simple-tensor，2026-12 评估稿）

> 状态：**T1 / T3 已实现，v1 已弃用**（2026-12）—— 新张量在 `rlcore/src/data/{shape.h,
> storage.h, tensor.h, tensor.cpp}`，**命名空间统一为 `RL`、类名就是 `RL::Tensor`**
> （`Shape` / `Stride` / `Storage` / `Block` 同样用正式名）。旧的 v1 值语义张量
> （`tensor_v1.hpp`，含 MM 内核与 codec）已按用户口径**删除**：它与新类同名同签名，
> 共存会造成 chess.exe 里两份 `RL::Tensor`（ODR 冲突）。
> 测试：`rlcore/test/test_rlcore_tensor.cpp`（1308 断言）与 `test_rlcore_device.cpp`
> （真机 RTX 4060 上 5851 断言）全部通过；rlcore ctest 6/6。
> **已知破坏**：`chinesechess` 侧因 API 未迁移而**编译不过**（待 T2 重接，用户口径是
> 先专注 rlcore）。T2（视图接入热路径）与 chess 侧重接仍未实施。
> 参考实现：`E:\home\code\simple-tensor`（C++17，约 4 k 行：`Storage` + `Shape/IndexArray`
> + 表达式模板 + 动态图 autograd）。本文只吸收它**关于 Tensor 本体的设计**，
> 数据层（MNIST/Cifar）与 `nn/` 模块不借鉴。
> 落点：`rlcore/data/tensor.hpp`（见 `architecture.md` §1）。

---

## 0. 结论先行

| 项 | 结论 |
|---|---|
| 共享存储 + 引用计数 | **采纳**（`simple-tensor` 的 `Storage`：`shared_ptr<Block>` + `offset` + `version`） |
| Shape / Stride 值类型 | **采纳**（复用现有 `SmallShapeVec` 的内联小向量思路，避免堆分配） |
| O(1) 视图（view/reshape/transpose/permute/slice/squeeze/unsqueeze） | **采纳** —— 这是本次重设计的**主要收益** |
| `stride = 0` 表示广播 | **采纳**（算子层用；梯度侧不引入动态广播反传） |
| `is_contiguous()` / 显式 `contiguous()` | **采纳**（唯一允许拷贝的路径，必须显式调用） |
| 惰性表达式模板（`Exp<TensorImpl>` 外壳） | **不默认采纳**（与"默认路径逐位不变"冲突，见 §5-D3）；预留独立命名空间 |
| 动态图 autograd（`grad_fn` / `gradcount` / `from_view`） | **不采纳首版**（现有显式 `iLayer::backward` 是 42 项 ctest 的基础，见 §5-D4） |
| `version` 计数（视图存活时检测"原地改写"） | **采纳**（防静默别名 bug） |
| 设备维度（CPU/GPU 标签 + `data_copy`） | **新增采纳**（simple-tensor 只有 CPU，我们的 GPU 内核是既有资产） |
| 元素类型 `data_t = double` | **不采纳**（我们生产是 `float`；fp16/Q8 是**存储/内核格式**而非类型维度） |

一句话：**结构学 simple-tensor（Storage + Shape/Stride + 零拷贝视图 + 显式 contiguous），
执行语义保持本仓库的立即求值与显式 backward。**

---

## 1. 硬约束（来自本仓库规则与历史，不是偏好）

1. **默认路径逐位不变**（规则 9/10）。`matMul64`(6×16)、`MM::kikj`、`MM::ikjk` 在 40+ 形状上
   与既有实现 `max|err|` **每一位相同**；任何重排（分块、K 方向、累加顺序）都要重做对拍。
2. **后端分派不变**：AVX2 / SSE2 / 标量（`simd_ops.hpp` 分派，运行期 `RLCORE_NO_SIMD=1` 回退）；
   GPU 为 OpenCL **运行期加载**、只吃 `float*` / 设备句柄（`gpu/` 自包含，实测对 `RL::` 无类型依赖）。
3. **形状来自生产调用点**（规则 5b）：`90×64×192`、`90×48×48`、逐张量归一化
   n = 195k / 518k / 615k / 2.9M（部分缓存驻留）、GEMV 权重 2.4 MB / 16 MB。
   视图必须**零拷贝**，否则这些形状的访存模式会被改掉。
4. **无 Qt、无游戏头**；不带数据加载层；不引入第三方依赖。
5. **索引保持 32 位**：2026-10 实测把 `operator()` 的下标提到 64 位在二维密集循环上**慢 34%**
   （5.25 → 3.48 GB/s），改回 32 位 + 显式 `static_cast<int>`。新设计不得回退这条。
6. **对齐分配**：`AlignAllocator32/64` 已有，`probe_alloc` 有读数；新 Storage 必须能接入。

---

## 2. 现状测绘（2026-12 实测）

`chinesechess/src/rl/tensor.hpp`（2 000 行）的结构：

```
class SmallShapeVec            // 内联小向量 (RL_SHAPE_MAX), 免堆分配
class Tensor_ {                // 值语义, 拥有 std::vector<float> val
    SmallShapeVec shape;       // 形状
    std::vector<float>  val;   // 数据 (始终连续)
    // 形状→步长只在内部算: stridesInto()/strideOf(), 不对外暴露 stride
    Tensor_ block(offset, blockShape) const;   // ★ 拷贝 (逐元素 gather)
    void    embedding(offset, x);              // ★ scatter 拷贝
    Tensor_ tr() const;                        // ★ 拷贝 (转置)
    Tensor_ flatten() const;                   // ★ 拷贝 (且强制 2-D)
    Tensor_& reshape(...);                     // 原地改 shape 元数据 (要求长度不变)
    T sum/mean/variance/max/argmax/norm2();     // 立即求值
    struct MM { matMul64 / kikj / ikjk ... );   // 逐位钉住的内核
};
```

**缺口（与 simple-tensor 对照）**

| 能力 | 现状 | 后果 |
|---|---|---|
| 共享存储 / 视图 | 无 —— 一切"取子张量"都是拷贝 | MHA 的 q/k/v、MoE 的 gather、批 GEMM 切片都在拷数据 |
| 任意 stride | 无（只有连续布局） | 无法表达转置视图/切片视图 |
| 广播 | 无（`broadcast` 仅 2 处注释） | 逐元素算子要自己对齐形状 |
| 设备标签 | 无（`device`/`handle` 0 命中） | GPU 侧只能靠把 `std::vector<float>` 拷成 `float*` |
| 别名/改写保护 | 无 version 计数 | 视图一旦引入，难发现"视图存活时被原地改写" |
| 元素访问 | `operator()`/`operator[]`，32 位下标 | ✅ 保留（有实测依据） |

**形状容器的现状（决定能否换 `std::array`）**：`SmallShapeVec<N>` 是**真正的小向量** ——
`N=4`（`RL_SHAPE_INLINE`）时内联、秩 **5–8 时 `grow()` 退化成堆分配**；它还提供
`push_back/resize/reserve/assign` 与 `operator std::vector<int>` 兼容桥。秩上限另由
`RL_SHAPE_MAX=8` 把关（`stridesInto` 超秩响亮失败）。实测调用点：

- `shape.push_back` 仅 **1 处**（`tensor.hpp:1940`，作用于 codec 解码时的临时 `std::vector<int>`，
  然后 `Tensor_(std::vector<int>)` 转换）——**没有任何调用点对 Shape 做增量构造**；
- `shape.resize/reserve/assign/clear` **全 0 处**；
- 3+ 参数的 `Tensor(...)`/`reshape(...)` 只有 4 处（两处 3 秩、一处 5 秩 —— `probe_alloc` 的
  `RL::Tensor t(2,3,4,5,6)`、一处函数签名噪声）。

⇒ 秩在构造后**不再变化**，定长数组足够；`probe_alloc` 的注释也记着"A11 后 rank≤4 是 1 次
分配（只有数据）"，而 5–8 秩仍会多一次 shape 分配 —— 换 `std::array` 把这段也变成 0 次。

---

## 3. 从 simple-tensor 借什么（逐条，附出处）

| simple-tensor 的做法 | 出处 | 我们怎么做 | 为什么 |
|---|---|---|---|
| `Storage` 持有 `shared_ptr<Vdata>`，`dptr_` 带 offset 指向基址内部 | `include/tensor/storage.h` | `rlcore::Storage`：`shared_ptr<Block>` + `int64_t offset`；`Block` 带 `version` | 零拷贝视图的底座；引用计数保证视图比 Tensor 活得久 |
| `Shape` 包 `IndexArray`，`stride` 用同一个 `IndexArray` | `shape.h` / `utils/array.h` | `Shape`、`Stride` 各一个 `std::array<int,kMaxRank> + uint8_t rank`（POD） | 秩构造后不变，定长数组即可；顺带去掉 inline/heap 双路径（见 D10） |
| view/transpose/permute/slice/squeeze/unsqueeze 只改元数据，O(1) | `docs/01_Basic_Ideas...md` §2 | 全部按 O(1) 实现；`data()` 不变，只改 `offset/shape/stride` | 生产形状需要零拷贝 |
| `is_contiguous()` 按"stride 是否等于形状后缀积"判定；`contiguous()` 才拷贝 | 同上 §2.3 | 同样判定；内核入口要求"连续"时**显式**调用 `contiguous()` | 逐位不变：内核只吃连续布局，语义不变 |
| 广播用 `stride=0`（尺寸为 1 的维 stride 置 0） | 同上 §2.6 | 算子层按此实现逐元素广播；**不**把它做成 Tensor 的默认语义 | 免每条路径判 shape；但梯度侧暂不做动态广播反传 |
| `version_` 计数（原地改写时自增） | `storage.h` | `Block::version`；调试断言"视图存活时不得原地改" | 防别名静默 bug（与仓库"静默失败"历史一致） |
| `Exp<TensorImpl>` 外壳（表达式持有堆上 impl，防悬垂） | `include/exp/exp.h` | **不默认启用**；将来若做惰性图，外壳思路可借用 | 惰性求值会改变求值顺序 → 与逐位不变冲突（§5-D3） |
| 动态 autograd：`grad_fn` + `gradcount_` + `from_view_` | `docs/03_AutoGrad.md` | **不采纳首版**；文档化它的三个坑供将来参考 | 现有显式 backward 是 ctest 基础（§5-D4） |

**simple-tensor 的 autograd 三个坑**（若将来做动态图，必须逐条对应）：
1. 同一张量在图中出现多次 ⇒ 用 `gradcount` 保证只往前驱传一次；
2. 视图共享梯度存储 ⇒ `from_view` 标记，避免重复累加；
3. 广播参与反传 ⇒ 必须把"下游形状"一起传回去，否则梯度漏加。

---

## 4. 新设计（草案）

### 4.1 类图

```
rlcore::dtype::DType  { F32, F16, Q8_0 }        // 只作为存储/内核格式
rlcore::Device        { CPU, GPU }

Block {                                         // 物理缓冲
  void*    data;            // 对齐分配 (32/64)
  int64_t  bytes;
  Device   device;
  DType    dtype;
  uint32_t version;         // 原地改写计数 (别名保护)
};

Storage {                                       // 逻辑缓冲 (引用计数)
  std::shared_ptr<Block> block;
  int64_t offset;           // 元素偏移 (不是字节)
};

Shape  { std::array<int, kMaxRank> dims; uint8_t rank; };   // kMaxRank=8, POD, 无堆兜底
Stride { std::array<int, kMaxRank> steps; uint8_t rank; bool hasZero; };

class Tensor {                                  // 值语义的"视图描述"
 public:
  // --- 构造：拥有型 / 零拷贝别名 ---
  static Tensor zeros(const Shape&, DType=F32, Device=CPU);
  static Tensor fromHostPtr(void* p, const Shape&, Stride, DType);   // 不接管所有权

  // --- O(1) 视图 (全部共享 Storage) ---
  Tensor view(const Shape&) const;              // 要求原张量连续
  Tensor reshape(const Shape&) const;
  Tensor transpose(int d0, int d1) const;
  Tensor permute(span<const int>) const;
  Tensor slice(int dim, int begin, int end) const;
  Tensor squeeze() const;  Tensor unsqueeze(int dim) const;

  // --- 布局语义 ---
  bool isContiguous() const;
  Tensor contiguous() const;                    // 唯一允许拷贝的路径

  // --- 访问 (CPU；32 位下标，见约束 5) ---
  float&      at(int i0);            float  at(int i0, int i1) const;   // ...
  float*      data();                const float* data() const;
  span<float> flat();                // 仅连续时有效
  const Shape& shape() const;  const Stride& stride() const;
  int64_t numel() const;
  DType dtype() const;  Device device() const;

  // --- 设备 (data_copy 层) ---
  Tensor to(Device) const;             // CPU<->GPU 拷贝
  void*  deviceHandle() const;         // GPU: 设备缓冲句柄 (无 != CPU)
};

// 算子不在 Tensor 里：rlcore/operation/* 只吃 Tensor 的 (data, shape, stride, device)
```

### 4.2 关键 API 语义表

| 操作 | 复杂度 | 是否拷贝 |
|---|---|---|
| `view/reshape`（连续时） | O(rank) | 否 |
| `transpose/permute` | O(rank) | 否（结果不连续） |
| `slice/squeeze/unsqueeze` | O(rank) | 否 |
| `contiguous()` | O(numel) | **是**（内核入口显式调用） |
| `to(CPU/GPU)` | O(bytes) | **是**（`data_copy`） |
| `flat()/data()` | O(1) | 否（连续断言；不连续则失败并提示 contiguous） |

### 4.3 与内核的接缝（逐位不变的关键）

- 内核签名保持"连续 + 已知形状"：`gemm(const Tensor& A, const Tensor& B, Tensor& C)`
  内部先 `A.isContiguous() && ...`，否则 `const Tensor& ac = A.contiguous();`
  ——**语义与现在"本来就只有连续张量"完全一致**，不引入新的求和顺序。
- `MM::kikj/ikjk/matMul64` 的 K 升序、6×16 分块、fp16/Q8 解包顺序**一律不动**。
- GPU 路径沿用现状：`backend.hpp` 只认 `float*` + 形状 + 句柄；Tensor 只提供 `deviceHandle()`。

---

## 5. 关键决策（每条都写了推荐与理由，供评估）

| # | 决策 | 推荐 | 理由 / 代价 |
|---|---|---|---|
| D1 | dtype 维度 | 只 `F32` 为真类型；`F16/Q8_0` 是**存储格式**（packed 权重），不是模版参数 | 现网内核按格式分支；做成类型维度会翻倍实例化且与逐位对拍冲突 |
| D2 | device 维度 | 运行期 `Device` 字段（不做模板参数） | GPU 是运行期可选能力（OpenCL 运行期加载），模板化会让 42 项 ctest 全部重编 |
| D3 | 惰性表达式模板 | **不做默认路径**；如需，放 `rlcore::exp`，并且只允许在"显式开启"的路径上 | 求值顺序改变 ⇒ 逐位不变无法保证；且现有 kernel 已是显式反向 |
| D4 | 动态 autograd | **不做首版**；保留 `iLayer::backward` 显式反向 | 现有 `test_grad`/`test_ppo` 等 42 项基线全建立在此语义上；动态图是另一个大工程 |
| D5 | 零拷贝视图 | **做** | 主要收益：MHA q/k/v、MoE gather、批 GEMM 切片、`block()` 不再拷贝 |
| D6 | 广播 | 算子层 `stride=0` | 简单；梯度侧不做动态广播反传 |
| D7 | version/别名保护 | 做（`Block::version`） | 防"视图存活时被原地改写"这类静默 bug |
| D8 | 32 位下标 | 保留 | 已有实测：改 64 位在二维密集循环慢 34% |
| D9 | `std::vector<float>` 兼容 | 首版保留 `value()` 兼容 shim，P4 后删除 | 现状大量 `std::vector<float>` 形参（tensor.hpp:593 有过警告注释） |
| D10 | Shape/Stride 的容器 | **`std::array<int, kMaxRank=8> + uint8_t rank`**，不用 `SmallShapeVec` | 秩构造后不变；实测无增量构造调用点（见 §2）；变 POD ⇒ Tensor 可 memcpy/move 无分支、消灭"运行时 `grow()` 分配"这条兜底路径。代价：需显式 `rank ≤ kMaxRank` 响亮失败（与现行 `RL_SHAPE_MAX` 策略一致），且 `const std::vector<int>&` 形参要改成 `span`/`Shape` |

---

## 6. 迁移与验收（分 4 步，每步都要读数）

| 步 | 内容 | 验收 |
|---|---|---|
| **T1** ✅ | 新 `Tensor`（CPU/F32 + 视图骨架）+ 单测 | **已完成 (2026-12)**：迁移 25 组 MM 形状 + 4 组 GEMV 形状 + 4 组 probe_alloc 形状，逐点校验 `at(ids)` 偏移 == `posOf` 公式；视图/广播/别名/版本各有断言 —— **1308 断言 0 失败**（`rlcore_tensor` 0.02 s）；rlcore ctest 5/5；chinesechess `test_xiangqi_env` 通过 |
| **T2** | 视图接入热路径：MHA q/k/v、MoE gather/scatter、批 GEMM 切片 | 逐位对拍；生产形状读数（90×64×192 / 90×48×48 / 195k / 2.9M）同轮比值 |
| **T3** ✅ | 设备维度：`data_copy` + GPU 句柄接入（gpu/ 自包含，预期低风险） | **已完成 (2026-12)**：`gpu/` 9 文件 5.4 k 行整体迁入 `rlcore/src/backends/gpu`（namespace → `rlcore::gpu`；象棋侧留 `rl/gpu/*.hpp` 兼容 shim，`RL::gpu` 走命名空间别名，调用点零改动）；新增 `data_copy/device_buffer`（OpenCL 运行期加载）与 `Tensor::to(Device)` / `deviceHandle()`。读数：`test_rlcore_device` **5851 断言 0 失败**（RTX 4060；19x1 / 90x64 / 8100x64 / 90x64x192 / 2x90x64 往返**逐位相同**；4 MB 往返 2.20 ms ≈ **4.0 GB/s**）；`probe_gpu_softmax` 全部 PASS（\|Δ\| ≤ 7.45e-09，行式 64×8100 前向 1.83 ms / 反向 2.96 ms）；chinesechess `ctest` 仍 42 项、`test_gpudevice` + `test_xiangqi_env` 通过 |
| **T4** | 旧 `Tensor_` 降级为 shim（`using Tensor = rlcore::Tensor`），删拷贝型 `block/tr/flatten` | 42 项 ctest + 编码门禁；`src/rl` 内不再有实现体 |

---

## 7. 风险

| 风险 | 缓解 |
|---|---|
| 视图引入后，某内核拿到不连续张量而未 `contiguous()` | 内核入口断言 `isContiguous()`；T2 用"故意注入"的不连续张量做负对照 |
| 视图 + 原地写导致别名错乱 | `Block::version` 断言；调试构建下"写不连续张量"直接失败 |
| `contiguous()` 被意外频繁调用，把零拷贝收益吃掉 | T2 必须打印"每步 contiguous 拷贝次数 + 字节数"（规则 7：数计数器） |
| 32 位下标上限 | 现网张量元素数远小于 2^31；`numel()` 用 int64，索引仍 int32，加断言 |
| GPU 句柄生命周期与 Storage 引用计数交错 | 句柄由 `Block` 持有、析构释放；`to()` 与视图共存需 T3 单独对拍 |

---

## 8. 待你评估的 5 个点

1. **D3/D4（惰性表达式模板 + 动态 autograd）**：确认"首版不做"？还是希望一步到位（代价：逐位不变要重做，42 项 ctest 的语义要重新论证）。
2. **D5（零拷贝视图）**：确认要做？这是本次重设计最大的改动面 —— 实测现存 31 处调用点
   （`.block(` 8 / `flatten()` 10 / `.embedding(` 5 / `.reshape(` 6 / `.tr()` 2），
   另有 `Tensor_` 类型名 **86 处**（改名或走 shim 都要过一遍）。
3. **D1（dtype）**：确认 fp16/Q8 只作存储格式，不引入模板类型维度。
4. **T2 的优先接入点**：先做 MHA q/k/v，还是先做 `block()` 的 MoE/批 GEMM 切片？
5. **`Tensor_` 命名**：新类叫 `rlcore::Tensor`（旧名经 shim 兼容），还是保留 `Tensor_` 以零改动调用点？
6. **D10（Shape/Stride 用 `std::array`，已按你的提问改为定长数组）**：确认后需要一并决定
   `const std::vector<int>&` 形参的处置 —— 现在 `block/embedding/Tensor_(vector<int>)/posOf/indexOf`
   都靠 `operator std::vector<int>` 兼容桥接收形状；换成 `std::array` 后这些形参要改成
   `span<const int>`（C++17 无 `std::span`，用一个 16 字节的小视图类型或 `const int*, size_t`）。
   T1 只做"新类 + 单测"，此改动落在 T2 的接缝里。
