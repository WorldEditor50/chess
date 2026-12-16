# c_puct dose scan after the 2026-12 leafHandK scale fix (leaf value = tanh(evaluate()/2.0)).
#   anchor = 0.7 (it beat the old default 1.414 with 81.2%, paired t=+3.42)
#   each arm: candidate c_puct vs anchor 0.7, equal time 150 ms per move,
#   16 paired games, b=1.0 K=2.0 on both sides, same checkpoint.
# Readings: chinesechess/docs/agent_strength_eval_2026_12.md section 10.2.
# NOTE: ASCII-only (Windows PowerShell 5.1 reads BOM-less UTF-8 as ANSI);
#       the log goes to %TEMP% (the exe prints CP936 -> the encoding gate would reject it).
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP 'cpuct_scan_2026_12.log'
$w   = '../../weights/ppomcts_seq_agent.dat'
Set-Location $bin
"=== cpuct scan (anchor 0.7) start $(Get-Date -Format o) ===" | Out-File -FilePath $log -Encoding utf8
foreach ($c in @('0.35', '0.5', '1.0')) {
    "--- arm: A c=$c  vs  B c=0.7 ---" | Out-File -FilePath $log -Append -Encoding utf8
    $out = & .\bench_agent_arena.exe --mode=match --a=ppo --b=ppo --games=16 `
        --timebox-a=150 --timebox-b=150 --plies=160 --opening=4 `
        --seed=20261221 --paired-openings `
        --backbone-ppo-a=seq --pos-ppo-a=2d --backbone-ppo-b=seq --pos-ppo-b=2d `
        --load-a=$w --load-b=$w `
        --hand-blend-ppo-a=1.0 --hand-k-ppo-a=2.0 `
        --hand-blend-ppo-b=1.0 --hand-k-ppo-b=2.0 `
        --cpuct-ppo-a=$c --cpuct-ppo-b=0.7 2>&1
    $out | Out-File -FilePath $log -Append -Encoding utf8
    "arm c=$c exit=$LASTEXITCODE" | Out-File -FilePath $log -Append -Encoding utf8
}
"=== cpuct scan done $(Get-Date -Format o) ===" | Out-File -FilePath $log -Append -Encoding utf8
