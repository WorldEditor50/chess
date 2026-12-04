import os
import sys

# 从文件里按"函数起点到下一个已知函数起点"抽出**字节级精确**的片段。
# 为什么这么做: 仓库文件 CRLF/LF 混用, 手打锚点必然错; 抽出来再喂给 safe_replace.py
# 才能保证 --old-file 与文件内容逐字节一致。
src, out, start_marker, end_marker = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
with open(src, "r", encoding="utf-8", newline="") as f:
    t = f.read()
i = t.index(start_marker)
j = t.index(end_marker, i)
frag = t[i:j]
with open(out, "w", encoding="utf-8", newline="") as f:
    f.write(frag)
crlf = frag.count("\r\n")
print("extracted %d chars, CRLF=%d, LF=%d -> %s"
      % (len(frag), crlf, frag.count("\n"), out))
