#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""pool_arena_csv.py —— 把多场 `bench_agent_arena --csv=` 的**汇总行**合并成一份总账。

用法:
    python chinesechess/tools/pool_arena_csv.py <csv1> [<csv2> ...]

为什么要它: 单场的 Wilson 区间在 6–8 局时宽到没法判读（"CI 跨 50%"），
而每场只写一行汇总。把多场的 a_wins / b_wins / draws 相加再算一次 Wilson，
就能在不重跑的情况下把既有读数并账。**前提**：并账的那些场次要真同口径
（同样的预算、对手、seed 规则、plies 上限）—— 所以脚本会把关键列打出来核对。

读的列（见 bench_agent_arena_main.cpp 的 CSV 头）:
    mode,a,b,games,sims,plies_limit,opening,seed,a_wins,b_wins,draws,broken,
    score_rate,wilson_lo,wilson_hi,elo_diff,verdict,a_ms_per_move,b_ms_per_move,
    ...,a_material_diff_avg
"""
from __future__ import annotations

import csv
import math
import sys
from typing import Any


def wilson(k: float, n: int, z: float = 1.959963985) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    d = 1.0 + z * z / n
    c = p + z * z / (2.0 * n)
    r = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return (max(0.0, (c - r) / d), min(1.0, (c + r) / d))


def num(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    rows: list[tuple[str, dict[str, str]]] = []
    for p in argv[1:]:
        try:
            with open(p, "r", encoding="utf-8", errors="replace", newline="") as f:
                for r in csv.DictReader(f):
                    if r.get("a_wins") is None:
                        continue
                    rows.append((p, r))
        except OSError as e:
            print(f"[跳过] {p}: {e}")
    if not rows:
        print("没有可用数据行")
        return 1

    w = d = l = 0
    broken = 0
    mat_sum = 0.0
    mat_n = 0
    ms_a: list[float] = []
    ms_b: list[float] = []
    print(f"{'文件':<44} {'局':>3} {'胜':>3} {'负':>3} {'和':>3} {'得分率':>7}  "
          f"{'seed':>10} {'plies':>5} {'sims':>6} {'A ms/步':>8} {'B ms/步':>8} {'材料':>6}")
    for p, r in rows:
        aw, bw, dr = int(num(r.get("a_wins"))), int(num(r.get("b_wins"))), int(num(r.get("draws")))
        n = aw + bw + dr
        w += aw
        l += bw
        d += dr
        broken += int(num(r.get("broken")))
        mv = r.get("a_material_diff_avg")
        if mv not in (None, "", "-"):
            mat_sum += num(mv)
            mat_n += 1
        ms_a.append(num(r.get("a_ms_per_move")))
        ms_b.append(num(r.get("b_ms_per_move")))
        name = p.replace("\\", "/").split("/")[-1]
        ma, mb = num(r.get("a_ms_per_move")), num(r.get("b_ms_per_move"))
        ratio = (mb / ma) if ma > 1e-9 else 0.0
        flag = "" if 0.6 <= ratio <= 1.6 or ratio == 0.0 else "  <**不等时**"
        print(f"{name:<44} {n:>3} {aw:>3} {bw:>3} {dr:>3} "
              f"{100.0 * (aw + 0.5 * dr) / n if n else 0:>6.1f}% "
              f"{r.get('seed',''):>10} {r.get('plies_limit',''):>5} {r.get('sims',''):>6} "
              f"{ma:>8.1f} {mb:>8.1f} {num(mv):>+6.2f}  B/A={ratio:.2f}{flag}")

    n = w + l + d
    k = w + 0.5 * d
    lo, hi = wilson(k, n)
    print("\n=== 合并 ===")
    print(f"  局数 {n} | {w} 胜 / {l} 负 / {d} 和 | 非法/坏局 {broken}")
    print(f"  得分率 **{100.0 * k / n:.1f}%**  Wilson 95% [{100 * lo:.1f}, {100 * hi:.1f}]")
    if ms_a and ms_b:
        print(f"  A 平均 {sum(ms_a) / len(ms_a):.1f} ms/步 | B 平均 {sum(ms_b) / len(ms_b):.1f} ms/步"
              f" -> B/A = {(sum(ms_b) / len(ms_b)) / max(1e-9, sum(ms_a) / len(ms_a)):.2f}x（跨场平均, 仅供粗看）")
    if mat_n:
        print(f"  终局材料差(A−B) 各场平均 = {mat_sum / mat_n:+.2f}（单位=子力值）")
    if lo > 0.5:
        print("  判读: **显著高于 50%**（decisive）")
    elif hi < 0.5:
        print("  判读: **显著低于 50%**（decisive）")
    else:
        print("  判读: inconclusive（CI 跨 50%）")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main(sys.argv))
