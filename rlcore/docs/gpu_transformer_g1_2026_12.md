# G1 · 设备侧 Transformer 直通（与 `layers::Transformer` 对齐）2026-12

> 规则 2/10 的落盘：本轮的测绘、落点、逐项读数与待决策点。
> 结论一句话：**token 级 attention 的设备直通已与 CPU 逐项对拍通过（30/30），
> 但小形状下设备端比 CPU 慢 11–41 倍**（含每步 upload/download），所以默认不启用。

---

## 1. 现状测绘（为什么不能复用 `DeviceTB`）

| 项 | `backends/gpu/block.hpp::DeviceTB` | `layers/transformer.h::Transformer` |
|---|---|---|
| 输入几何 | 每样本**一条** d_model 向量（`[S][d_model]`） | **(B,T,D)**，T 个 token 逐 token 注意力 |
| attention | 每头按 `d_k` 做"伪注意力"：`outer_device` + `softmax` + `matvec` | `scores = Q·Kᵀ/√d_k`（**T×T**）→ 行 softmax → `P·V` |
| 因果掩码 | 无 | `setCausal`，上三角置 −1e30 |
| LayerNorm eps | 内联硬编码 `sqrt(var + 1e-9)` | `LayerNorm(dim, eps=1e-5)` |
| 参数顺序 | `TbTensor`/`TbVector` 枚举 + 每头 Wq/Wk/Wv | `params()` 扁平 13 张（attnBias=false） |

⇒ 「仿真旧棋工程的 TB」与「新栈的 Transformer」是两个不同的层，不能靠改 `DeviceTB` 得到；
新增一份设备实现，`DeviceTB` 保持原样（老调用点读数不变）。

牵引出的两个能力缺口：
1. **没有形状随 T 变的 GEMM**：`GpuMatrix::gemm_batch*` 是给固定形状权重用的，
   attention 的 `Q·Kᵀ`、`P·V`、`dP`、`dQ/dK/dV` 的操作数都是 `GpuAct`（T×T / T×d_k）。
2. **没有因果掩码内核**。

## 2. 落点与契约

| 新增 | 位置 | 契约 |
|---|---|---|
| `rl_mm_nt` / `rl_mm_nn` / `rl_mm_tn` 内核 + `mm_nt_device/mm_nn_device/mm_tn_device` | `backends/gpu/backend.{hpp,cpp}` | `C += scale·op(A,B)`，**累加**语义；三者只差操作数是否转置（同 `RL::linalg` 的 gemm_nn/nt/tn 口径）；显式 `M,N,K` + 三个行跨距（`cols_pad`）；一个 workitem 一个输出点 |
| `rl_mask_causal` + `mask_causal_device` | 同上 | `C(r,c) = −1e30 for c > r`（与 `MHA::setCausal` 同口径，softmax 后**严格 0**，反向无需额外处理） |
| `layernorm_forward(..., float eps = 1e-9f)` | 同上 | eps 参数化：默认 1e-9 保持老棋口径（`DeviceTB` 的 4 个调用点不变），新栈显式传 1e-5 |
| `gpu::DeviceTransformer` | `backends/gpu/transformer.{hpp,cpp}` | `Spec{dim,heads,ffnHidden,seqLen,eps,causal}` + 13 项 `HostParams`/`HostGrads`；`forward(x,out)` / `backward(dOut,dX)`（dX 为**覆盖**语义）/ `downloadGrads` |

`DeviceTransformer` 的权重顺序 = `layers::Transformer::params()`：
`ln1.γ, ln1.β, Wq, Wk, Wv, Wo, o.b, up.W(F,D), up.b, down.W(D,F), down.b, ln2.γ, ln2.β`
（attnBias=false 形态；q/k/v 无偏置）。`paramCount()` 与 CPU 逐项相等（本轮 D16/H4/F32 → 2176）。

## 3. 逐项读数

### 3.1 微内核闸门（先证基础件，再看整层）

| 闸门 | 最坏点 |Δ| | 判据 | 比值 |
|---|---|---|---|
| `mm_nt(3x2,4x2)` | 1.49e-08 | 1.22e-06 | 0.01 |
| `mm_nn(3x2,2x5)` | 5.96e-08 | 1.69e-06 | 0.04 |
| `mm_tn(2x3)ᵀ,2x4` | 5.59e-09 | 1.03e-06 | 0.01 |
| `copy_cols(6x8 → 6x4)` | 0 | — | 0.00 |

### 3.2 整层对拍（D=16, H=4, F=32, T=6, causal=false，30 项全绿）

| 项 | 设备 | CPU | 比值 |
|---|---|---|---|
| forward out | 0.00579589605 | 0.00579619408 | 0.03 |
| backward dX | −0.01871714 | −0.0187173486 | 0.02 |
| grad ln1.γ | −0.0199797619 | −0.0199788343 | 0.19 |
| grad Wq | 0.013760074 | 0.0137613751 | 0.35 |
| grad Wk | 0.0218675751 | 0.0218681004 | 0.10 |
| grad Wv | −0.000843026617 | −0.000842899084 | 0.11 |
| grad Wo / o.b / ffn.up.W / up.b / down.W / down.b / ln2.γ / ln2.β | — | — | ≤ 0.07 |

中心差分仲裁（第三独立证据，`L = Σ out·dOut`，步长 1e-3）：

```
Wv[0]: 差分=0.728092 设备=0.727877 CPU=0.727877
Wq[0]: 差分=-0.101423 设备=-0.101175 CPU=-0.101175
```

### 3.3 计时（同一轮内，规则 3；设备侧**含**每步 upload/download）

| 形状 | 前向 CPU / 设备 | 反向 CPU / 设备 |
|---|---|---|
| D=16,H=4,F=32,T=6（96 float） | 22.7 µs / 917.1 µs（**40.4×**） | 32.6 µs / 1330.4 µs（**40.8×**） |
| D=64,H=4,F=128,T=16（1024 float） | 85.0 µs / 948.4 µs（**11.2×**） | 89.0 µs / 1315.7 µs（**14.8×**） |

结论：**这条路径目前是"正确性直通"，不是"性能加速"**。设备时间几乎与形状无关
（≈0.9–1.3 ms），说明完全是内核启动次数 + 主机往返在主导；T·D 每增大 10 倍，比值才掉一档。

## 4. 本轮踩到的两个真实 bug（留档，避免复现）

1. **逐头临时缓冲越权**：`qh/kh/vh/sh/ph` 在**前向**被逐头复用，前向结束时只保留
   **最后一个头**的值；反向若直接读它们，每个头都会用错头条目。症状极具欺骗性：
   `grad Wo`/`o.bias`/FFN/LN2 全绿，只有 `Wq/Wk/Wv`、`dX`、`ln1.γ/β` 全红，且两个不同权重的
   设备梯度数值异常接近（都 ≈0.41）。修法：反向**逐头重算前向**（拷切片 → scores → 掩码 → softmax）。
2. **`dX` 漏了残差直通**：图是 `x → LN1 → attn → y1 = x + attn`，`dL/dx` 有两路。
   只回传 LN1 反向时，因为 LN1 的雅可比"行和为零"，`dX` 几乎全错（0.382 vs −0.395）。
   修法：`dx = dy1 + LN1_backward(...)`。

另：LayerNorm 的 eps 不一致（内核 1e-9 vs 新栈 1e-5）会让前向差 4e-5（判据 1.46e-05，
比值 2.77）——量级小到容易误判成"浮点噪声"，但两次 LN 会把它放大，所以必须参数化。

## 5. 风险与待决策点

1. **默认关闭**：`DeviceTransformer` 只在测试里使用；`layers::Transformer` 不自动走设备。
   若要接入训练，需要先把"每步 upload/download"消掉（见下）。
2. **逐头重算前向**多花 `H×`（copy×3 + mm_nt + mask + softmax）个内核启动。
   备选：为每个头分配独立缓冲（`qh[h]/ph[h]...`，设备内存 ×H，但省掉重算）。
   小 T 下建议前者（内存小、代码少）；大 T/大 H 需要实测再定。
3. **内核粒度太细**：一次前向约 20+ 次内核启动 + 4 次内存搬运。真正的加速要把
   「LN+GEMM+GELU」融合或按批打包（batching 多条序列），这是下一轮的事，
   本轮只做"直通 + 对拍"。
4. **`GpuMatrix` 复用口径**：`set()` 每次调用都重新上传权重；训练步里应改成一次 `set`、
   之后只更新设备缓冲（`rmsprop_update` 已在设备侧），否则每步多 6 次上传。

## 6. 验收命令

```powershell
cmd /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul && "C:\Qt\Tools\CMake_64\bin\cmake.exe" --build rlcore\build --target test_rlcore_gputransformer'
rlcore\build\test_rlcore_gputransformer.exe     # 30 项全绿；GPU 不可用时整测跳过
```
