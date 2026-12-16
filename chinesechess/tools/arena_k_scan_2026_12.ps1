# K dose scan after the 2026-12 leafHandK scale fix (leafHandK was 400 = ~200x too large):
#   each arm = "candidate K" vs the anchor K=2.0
#   same round / same binary / equal time 150 ms per move / 20 paired games, same anchor
#   => arms are comparable with each other (shared anchor),
#      and the paired test has higher resolution than a pooled Wilson interval.
# protocol: b=1.0 (leaf value = hand eval only), seq/2d checkpoint, plies=160.
# Readings: chinesechess/docs/agent_strength_eval_2026_12.md section 9.5.
# NOTE: ASCII-only on purpose -- Windows PowerShell 5.1 reads UTF-8 scripts without BOM as
# ANSI, so non-ASCII literals can break the parser.
# NOTE: the log goes to %TEMP% (NOT the repo): the exe prints CP936 and the text-encoding
# gate would reject it.
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP 'k_scan_2026_12.log'
Set-Location $bin
"=== K scan (anchor K=2.0) start $(Get-Date -Format o) ===" | Out-File -FilePath $log -Encoding utf8
foreach ($k in @(0.5, 1, 4, 8)) {
    "--- arm: A K=$k  vs  B K=2.0 ---" | Out-File -FilePath $log -Append -Encoding utf8
    $out = & .\bench_agent_arena.exe --mode=match --a=ppo --b=ppo --games=20 `
        --timebox-a=150 --timebox-b=150 --plies=160 --opening=4 `
        --seed=20261221 --paired-openings `
        --backbone-ppo-a=seq --pos-ppo-a=2d --backbone-ppo-b=seq --pos-ppo-b=2d `
        --load-a=../../weights/ppomcts_seq_agent.dat `
        --load-b=../../weights/ppomcts_seq_agent.dat `
        --hand-blend-ppo-a=1.0 --hand-k-ppo-a=$k `
        --hand-blend-ppo-b=1.0 --hand-k-ppo-b=2.0 2>&1
    $out | Out-File -FilePath $log -Append -Encoding utf8
    "arm K=$k exit=$LASTEXITCODE" | Out-File -FilePath $log -Append -Encoding utf8
}
"=== K scan done $(Get-Date -Format o) ===" | Out-File -FilePath $log -Append -Encoding utf8
