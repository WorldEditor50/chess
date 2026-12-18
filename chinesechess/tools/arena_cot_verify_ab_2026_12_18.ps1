# 2026-12-18  Is the CoT "verify pass" (C2, --cot-ppo-a=2) worth adding to other agents?
#   Same weights on both sides (so the ONLY difference is the flag), b=1.0 both sides.
#   arms: (a) equal input sims 1600/1600 ; (b) equal TOTAL sims: cot=2 @1160 vs cot=0 @1600
#         (the verify pass costs ~+37.5% sims -> 1160*1.375 ~= 1600, per docs section 12)
#   weights: the user's two trained mlp checkpoints (plain vs cot).
# NOTE: ASCII-only; the log goes to %TEMP%.
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP 'cot_verify_ab.log'
Set-Location $bin
"=== CoT verify-pass A/B start $(Get-Date -Format o) ===" | Out-File -FilePath $log -Encoding utf8

function RunBench {
    param([string]$tag, [string[]]$argv)
    "--- $tag ---" | Out-File -FilePath $log -Append -Encoding utf8
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $out = & .\bench_agent_arena.exe @argv 2>&1
    $out | Select-String -Pattern 'searching|nodes' | Out-Null
    $out | Out-File -FilePath $log -Append -Encoding utf8
    "wall=$([math]::Round($sw.Elapsed.TotalSeconds,1))s exit=$LASTEXITCODE" |
        Out-File -FilePath $log -Append -Encoding utf8
}

foreach ($w in 'weights/_temp_train_ppomcts_mlp_cot', 'weights/_temp_train_ppomcts_mlp') {
    foreach ($mode in 'equal-in', 'equal-total') {
        $simsA = if ($mode -eq 'equal-in') { 1600 } else { 1160 }
        $simsB = 1600
        RunBench -tag "$w | $mode | A cot=2 @$simsA vs B cot=0 @$simsB | 16g" -argv @(
            '--mode=match', '--a=ppo', '--b=ppo', '--plies=120', '--opening=4',
            '--seed=20261218', '--paired-openings', '--games=16',
            '--backbone-ppo-a=mlp', '--backbone-ppo-b=mlp',
            "--load-a=$w", "--load-b=$w",
            '--hand-blend-ppo-a=1.0', '--hand-blend-ppo-b=1.0',
            '--cot-ppo-a=2', '--cot-ppo-b=0',
            "--sims-a=$simsA", "--sims-b=$simsB"
        )
    }
}
"=== done $(Get-Date -Format o) ===" | Out-File -FilePath $log -Append -Encoding utf8
