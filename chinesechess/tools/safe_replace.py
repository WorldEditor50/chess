#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
safe_replace.py —— 脚本化改文件时唯一允许的写法

为什么需要它
------------
2026-12 R1.23 轮，一次 `avx2func.hpp` 的"插入一段内核"是用 PowerShell 行拼接做的：
  $i = $t.IndexOf($anchor)          # 锚点没匹配 -> -1
  $new = $t.Substring(0,$i) + ...   # 抛异常, 但 PowerShell 默认 Continue, 脚本不中断
  [IO.File]::WriteAllText($p, $new) # $new 是 $null -> 文件被写成 0 字节
结果：623 行内核全丢，且没有任何副本可恢复（全部未提交）。

换成 Python **不是自动安全**。实测三种写法（锚点故意找不到）：
  A) t.index(anchor)            -> ValueError, 脚本中止, 文件原样未动   ✅
  B) t.find(anchor) 返回 -1, 而 t[:-1] 是**合法切片** -> 静默改写、无异常 ❌
  C) open(p,'w') 之后才出错      -> **open 那一刻已截断**, 文件 0 字节    ❌

所以真正的防线是这三条，本脚本把它们做成硬约束：
  1. 锚点必须**恰好出现 1 次**（0 次或多次都报错退出，不写盘）；
  2. **绝不原地写**：先写 <name>.tmp，自检通过后才 os.replace 原子替换；
  3. 替换后**重新读回**，校验关键标记与长度都符合预期。
任何一步不满足 -> 非零退出，原文件一个字节都不动。

用法
----
  改文件（默认 dry-run，只看不改）：
    python tools/safe_replace.py --file src/rl/simd/avx2func.hpp \
        --old-file old.txt --new-file new.txt

  真要落盘：
    python tools/safe_replace.py --file ... --old-file old.txt --new-file new.txt --apply

  old/new 也可以直接给字符串（适合短片段）：
    python tools/safe_replace.py --file a.txt --old "X" --new "Y" --apply

  额外自检：--expect-count 1（默认） --must-contain "gemvQ8" --must-contain "geluF"

  写回 UTF-8 BOM（默认 keep = 跟着原文件）：
    python tools/safe_replace.py --file README.md --old "X" --new "X" --bom on --apply
    [2026-12-26] 为什么加这个开关：规则 8 要求"改之前先读字节、保持原样"，但 `edit`
    工具读进来会把 BOM 剥掉再写回 —— 实测 README.md（带 BOM）改完之后文件头就变成了
    `#`，BOM 丢了而内容看着没问题（编码闸门也不查 BOM，查不出来）。原来本脚本只会
    **跟着原文件**决定写不写 BOM（`expect_bom = raw.startswith(BOM)`），所以文件一旦
    被剥掉就再也补不回来。`--bom on` 就是那条补回的路（仍是本脚本的三条硬约束：
    dry-run 默认、.tmp 自检、os.replace 原子替换）。

退出码
------
  0 成功（dry-run 或已替换）；2 锚点数量不符；3 自检失败；4 IO/编码错误
"""

import argparse
import hashlib
import os
import sys
import tempfile


def die(code, msg):
    print("ERROR: " + msg, file=sys.stderr)
    sys.exit(code)


def read_text(path):
    """原样读成 str（保留原始换行；不做 newline 归一化）。"""
    with open(path, "r", encoding="utf-8", newline="") as f:
        return f.read()


def write_atomic(path, text, expect_bom):
    """写 <path>.tmp -> 自检 -> os.replace 原子替换。"""
    d = os.path.dirname(os.path.abspath(path)) or "."
    fd, tmp = tempfile.mkstemp(prefix=".saferep_", suffix=".tmp", dir=d)
    os.close(fd)
    try:
        # read_text() 用 encoding="utf-8" 解码, 带 BOM 的文件读回来时**首字符就是
        # U+FEFF**。若这里再补写一个 BOM 就成了双 BOM, 回读自检永远不等 (2026-12 修:
        # 8 个带 BOM 的 .ps1 全部因此被拒写)。所以先剥掉文本里的 BOM, 只从文件头写一份。
        body = text[1:] if text.startswith("\ufeff") else text
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            if expect_bom:
                f.write("\ufeff")
            f.write(body)
        # 自检: 回读比对（防编码/换行被悄悄改掉）
        back = read_text(tmp)
        if expect_bom:
            back = back.lstrip("\ufeff")
        if back != body:
            die(3, "回读内容与待写内容不一致（编码或换行被改动），已放弃替换")
        os.replace(tmp, path)          # 同目录 rename —— 原子
        tmp = None
    finally:
        if tmp is not None and os.path.exists(tmp):
            os.unlink(tmp)


def main():
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("--file", required=True, help="要修改的文件")
    ap.add_argument("--old", default=None, help="被替换的字面文本")
    ap.add_argument("--new", default=None, help="替换成的字面文本")
    ap.add_argument("--old-file", default=None, help="从文件读被替换文本（保换行）")
    ap.add_argument("--new-file", default=None, help="从文件读替换文本（保换行）")
    ap.add_argument("--expect-count", type=int, default=1,
                    help="锚点必须出现的次数（默认 1；0 次/多次都失败）")
    ap.add_argument("--must-contain", action="append", default=[],
                    help="替换后文件必须包含的标记，可重复")
    ap.add_argument("--apply", action="store_true", help="真的落盘（默认 dry-run）")
    ap.add_argument("--newline", choices=("auto", "keep"), default="auto",
                    help="auto=按目标文件主换行符对齐新片段（默认）; keep=原样")
    ap.add_argument("--bom", choices=("keep", "on", "off"), default="keep",
                    help="UTF-8 BOM: keep=跟着原文件（默认）; on=写回时补上; off=剥掉")
    args = ap.parse_args()

    if (args.old is None) == (args.old_file is None):
        die(4, "必须且只能给 --old 或 --old-file 之一")
    if (args.new is None) == (args.new_file is None):
        die(4, "必须且只能给 --new 或 --new-file 之一")

    try:
        old = read_text(args.old_file) if args.old_file else args.old
        new = read_text(args.new_file) if args.new_file else args.new
        raw = open(args.file, "rb").read()
        expect_bom = raw.startswith(b"\xef\xbb\xbf")
        if args.bom == "on":
            expect_bom = True
        elif args.bom == "off":
            expect_bom = False
        text = read_text(args.file)
    except (IOError, OSError, UnicodeDecodeError) as e:
        die(4, "读取失败: %s" % e)

    # 【硬约束 1】锚点必须恰好出现 expect_count 次
    n = text.count(old)
    if n != args.expect_count:
        where = "未找到" if n == 0 else ("出现 %d 次" % n)
        crlf = text.count("\r\n")
        lf = text.count("\n")
        die(2, "锚点%s（要求恰好 %d 次）。本文件换行: CRLF=%d / LF 总数=%d "
               "—— 多半是 --old 里的换行符与文件不一致，用 --old-file 传更可靠。"
               % (where, args.expect_count, crlf, lf))

    #
    # 【2026-12-24 修】原来这里是 `text.replace(old, new, 1)` —— **只替第一处**,
    # 而上面的 `--expect-count N` 允许 N>1。于是 `--expect-count 4 --apply` 会
    # 报告"OK: 已原子替换"**并只改掉 1 处**, 剩下 3 处静默留在文件里。
    # 实测 (2026-12-24 改 test_match_main.cpp 的分桶键): 连跑两次才改掉 2 处,
    # 靠事后 grep 才发现还剩 2 处 —— 这正是本文件头要防的"静默半成品"。
    # 现在: 数量已经由 expect_count 校验过 ⇒ 直接替换**全部** N 处。
    out = text.replace(old, new)

    # 【换行对齐】本仓库 CRLF/LF 混用。若目标文件以 CRLF 为主，而新片段里是裸 LF，
    # 把新片段的 LF 转成 CRLF，免得把一个文件搞成三种换行。--newline keep 可关闭。
    if args.newline == "auto":
        crlf_file = text.count("\r\n")
        lf_total = text.count("\n")
        if lf_total > 0 and crlf_file * 2 > lf_total:
            bare_lf = out.count("\n") - out.count("\r\n")
            if bare_lf > 0:
                out = out.replace("\r\n", "\n").replace("\n", "\r\n")
                print("newline: 文件以 CRLF 为主，已把 %d 个裸 LF 转成 CRLF" % bare_lf)

    # 【硬约束 3】写前做结构自检（长度/Markdown 标记/关键符号）
    for tag in args.must_contain:
        if tag not in out:
            die(3, "自检失败: 替换后不再包含标记 %r" % tag)
    if out == text:
        die(3, "替换后内容与原文相同（--new 和 --old 一样？）")

    print("file=%s  bytes=%d -> %d  BOM=%s  anchors=%d"
          % (args.file, len(raw), len(out.encode("utf-8")) + (3 if expect_bom else 0),
             "yes" if expect_bom else "no", n))
    print("sha256(old)=%s" % hashlib.sha256(text.encode("utf-8")).hexdigest()[:16])
    print("sha256(new)=%s" % hashlib.sha256(out.encode("utf-8")).hexdigest()[:16])

    if not args.apply:
        print("DRY-RUN: 未写盘。确认无误后加 --apply。")
        return 0

    write_atomic(args.file, out, expect_bom)
    # 落盘后再核一次（防止别的东西同时改了它）
    # [2026-12-26 修] BOM 要在**两侧**都剥掉再比: 原来只比 `read_text(file) != out`,
    # 而 read_text 会把文件头的 BOM 读成首字符 U+FEFF —— 于是"--bom on 给一个原本没 BOM
    # 的文件补 BOM"这一路一定假失败 (文件其实已经写对了: 实测 README.md 补 BOM 时
    # 就报了 "落盘后回读与预期不符", 而字节里 BOM 确实回来了)。写盘逻辑没动, 只是把
    # 这条自检改成比对"去掉 BOM 之后的正文"。
    back = read_text(args.file)
    if expect_bom:
        back = back.lstrip("\ufeff")
    want = out[1:] if out.startswith("\ufeff") else out
    if back != want:
        die(3, "落盘后回读与预期不符")
    print("OK: 已原子替换 %s" % args.file)
    return 0


if __name__ == "__main__":
    sys.exit(main())
