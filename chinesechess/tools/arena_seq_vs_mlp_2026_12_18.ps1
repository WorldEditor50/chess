# 2026-12-18  seq-transformer agent vs mlp agent: head-to-head with ALIGNED sim budget.
#   A = seq   (`ppomcts_seq_agent.dat`,  SeqExperts       E=4 top-1,   991,596 params)
#   B = mlp   (`_temp_train_ppomcts_mlp_cot`, MlpExperts  E=8 top-2, 2,448,204 params)
#   both: b=1.0 (K=2.0 / evaluatePositional / c_puct=0.7); mlp side also --cot-ppo-a=2 (GUI wiring)
# arms: equal sims 400 / equal sims 1600 / equal time 1056 ms / swapped sides at 400.
# NOTE: ASCII-ONLY on purpose -- Windows PowerShell 5.1 reads BOM-less UTF-8 as ANSI, and a
#       Chinese literal in the script swallows the closing quote (parse error, hit twice now).
#       So: dump the arena output verbatim and filter when reading the log.
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP 'seq_vs_mlp.log'
Set-Location $bin
"=== seq vs mlp start $(Get-Date -Format o) ===" | Out-File -FilePath $log -Encoding utf8

$wSeq = '../../weights/ppomcts_seq_agent.dat'
$wMlp = 'weights/_temp_train_ppomcts_mlp_cot'

function RunBench {
    param([string]$tag, [string[]]$argv)
    "--- $tag ---" | Out-File -FilePath $log -Append -Encoding utf8
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $out = & .\bench_agent_arena.exe @argv 2>&1
    $out | Out-File -FilePath $log -Append -Encoding utf8
    "wall=$([math]::Round($sw.Elapsed.TotalSeconds,1))s exit=$LASTEXITCODE" |
        Out-File -FilePath $log -Append -Encoding utf8
}

$base = @(
    '--mode=match', '--a=ppo', '--b=ppo', '--plies=200', '--opening=4',
    '--seed=20261218', '--paired-openings',
    '--backbone-ppo-a=seq', '--pos-ppo-a=2d', "--load-a=$wSeq",
    '--backbone-ppo-b=mlp', "--load-b=$wMlp",
    '--hand-blend-ppo-a=1.0', '--hand-blend-ppo-b=1.0', '--cot-ppo-b=2'
)

RunBench -tag 'A=seq vs B=mlp  equal sims=400  8g' -argv ($base + @('--games=8', '--sims=400'))
RunBench -tag 'A=seq vs B=mlp  equal sims=1600 8g' -argv ($base + @('--games=8', '--sims=1600'))
RunBench -tag 'A=seq vs B=mlp  equal time 1056ms 8g' -argv ($base + @('--games=8', '--timebox-a=1056', '--timebox-b=1056'))

$swapped = @(
    '--mode=match', '--a=ppo', '--b=ppo', '--plies=200', '--opening=4',
    '--seed=20261218', '--paired-openings',
    '--backbone-ppo-a=mlp', "--load-a=$wMlp", '--cot-ppo-a=2',
    '--backbone-ppo-b=seq', '--pos-ppo-b=2d', "--load-b=$wSeq",
    '--hand-blend-ppo-a=1.0', '--hand-blend-ppo-b=1.0',
    '--games=8', '--sims=400'
)
RunBench -tag 'A=mlp vs B=seq  equal sims=400  8g (swapped)' -argv $swapped
"=== seq vs mlp done $(Get-Date -Format o) ===" | Out-File -FilePath $log -Append -Encoding utf8
