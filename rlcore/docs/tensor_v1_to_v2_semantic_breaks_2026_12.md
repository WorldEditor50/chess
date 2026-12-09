# v1 → v2 张量迁移的 7 条**静默错误**陷阱（D1 实测清单）

> 来源：2026-12 D1（把 `chinesechess/src/rl/` 从弃用的 v1 张量成员 API 迁到
> `rlcore` 新 `RL::Tensor`）的实测。每一条都是**编译能过、结果错、且不报错**的坑，
> 比"编不过"危险一个数量级。凡是迁移张量语义的活，先照这张表过一遍。

## 两条根因

| # | v1 语义 | v2 语义 | 迁移口径 |
|---|---|---|---|
| A | `Tensor_(Shape)` / `Tensor_(Dim...)` 是 `vector(n, T(0))` **零填充** | `init()` 只 `Storage::allocate()`，**内存未初始化** | 构造一律 `Tensor::zeros(...)`（或 `zerosTensor`）；栅栏缓冲尤其不能漏 |
| B | 拷贝构造是 `val(r.val)` **深拷贝（值语义）** | 拷贝只共享引用计数的 `Storage`；`clone()` 才深拷 | 拷贝一律 `x.clone()`（与 v1 深拷贝同开销，无性能回归） |

## 七条具体陷阱（按"错了会怎样"排序）

| # | 位置 | 代码形状 | 不改会怎样 |
|---|---|---|---|
| 1 | `convdqn.cpp:97`、`qlstm.cpp:77` | `Tensor qTarget = out; qTarget[i] = tdTarget;` 再 `Loss::MSE::df(out, qTarget)` | TD 目标写进了**前向输出本身**，loss 变成"自己减自己" ⇒ **TD 梯度恒 0，学习完全失效且不报错** |
| 2 | `activate.h` `Softmax::f/fVec` | `Tensor y = x; y -= max; y /= s;` | 就地缩放**输入的 logits**（策略头输出层会把上游张量改掉） |
| 3 | `rl_basic.h` `Transition`/`Step` | 回放缓冲里存 state/action | 整条轨迹的样本**全部指向调用方同一块缓冲**（一条轨迹变成一份数据） |
| 4 | `layer.h` `iFcLayer`/`FcGrad` 拷贝 + `copyTo()` | `pLayer->w = w` | 浅赋值 ⇒ "按值返回 Layer / copyTo 目标网络"后两个层**共用权重**，目标网络不再是目标网络 |
| 5 | `parameter.hpp` `GradValue` 拷贝构造 | 两个 GradValue 共用 val/g/v | 一份梯度被两处优化器同时写 |
| 6 | `layer.h` `TanhNorm::forward` | `o2 = RL::tanh(o1)` | o2/o1 别名 ⇒ 反向里 `o1.zero()` 把 o2 一起清零，tanh′ 读到 0 |
| 7 | 构造不填零 | `upTriangle/lowTriangle` 非对角元素、`onehot`、`layer.h` 的 26 处 `Tensor dy/dy/dL`、`parameter.hpp` 的 w/g/v | v1 全是 0，新 Tensor 是**未初始化内存** ⇒ 垃圾值/NaN、优化器第一步就发散 |

## 迁移时用到的对照关系（实测有效）

| v1 | v2 |
|---|---|
| `.size()` | `.numel()` |
| `.zero()` | `.fill(0.0f)` |
| `.empty()` | `!valid()` |
| `.shape`（成员） | `.shape()` |
| `.strideOf(d)` | `.stride()[d]` |
| `x(i,j)` | `x.at(i,j)` |
| `MM::ikkj/kikj/ikjk` | `linalg::gemvAcc / matmulTnAcc / matmulNtAcc` |
| `toString/fromString` | `codec::encodeTensorLine/decodeTensorLine` |
| `a += b` / `a /= s`（426 处） | `RL::linalg`/`simdops` 的对应就地内核（v1 用的就是这组，逐位不变） |
| `flatten()` | 棋侧 `RL::flatten(t)` = `t.clone().view({n,1})`（**组合**，故不放 rlcore） |
| `copyValuesFrom` | `linalg::copyTo`（棋侧保留一个纯转发） |

## 唯一一处口径变化（记在案）

`x.mean()`：v1 是 `simdops::sum/n`（float 顺序累加），v2 的 `linalg::mean` 用 double 累加
⇒ 末位可能差 1 ulp。`chinesechess/src/rl/util.cpp:78` 有 `TODO(D1)` 与逐位不变的替代写法。
**其余全部保持逐位相同**（就地内核与矩阵乘的累加顺序都对齐到 v1）。

## 给下一批迁移者的提醒

- 判断"是否真的要 clone"：v1 里凡是**拷完之后还要写**的地方都必须 clone；只读的别名可以共享。
- 判断"是否需要 zeros"：v1 里凡是 `Tensor x(shape)` 之后**先写后读**的可以省；但梯度缓冲、
  掩码、上/下三角这类"部分写满"的必须 zeros，否则残留垃圾会进第一次累加。
- 别指望 MSVC 的错误数当规模：每个 TU 报满 100 条就 `C1003` 停止。用
  **唯一 `file:line` 去重数**做读数（本轮：160 → 430，增长是修复进入深层 TU 的正常现象）。
