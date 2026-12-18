# 2026-12-18  can pure SEARCH BUDGET beat ab-agent-4?
#   A = the recorded mlp+cot weights at larger sim budgets (GUI default is 1600),
#       B = AB depth 4 (152 ms/move measured).
#   arms: sims 6400 (about 2.6x ab-4's time budget) and sims 20000.
# NOTE: ASCII-only; the log goes to %TEMP%.
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP 'ab4_budget.log'
Set-Location $bin
"=== ab-4 budget sweep start $(Get-Date -Format o) ===" | Out-File -FilePath $log -Encoding utf8
$w = 'weights/_temp_train_ppomcts_mlp_cot'
foreach ($sims in 6400, 20000) {
    "--- sims=$sims vs ab-4 (8 games paired) ---" | Out-File -FilePath $log -Append -Encoding utf8
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $out = & .\bench_agent_arena.exe --mode=match --a=ppo --b=ab --depth=4 --games=8 `
        "--sims=$sims" '--plies=200' '--opening=4' '--seed=20261217' '--paired-openings' `
        '--backbone-ppo-a=mlp' "--load-a=$w" '--hand-blend-ppo-a=1.0' '--cot-ppo-a=2' 2>&1
    $out | Out-File -FilePath $log -Append -Encoding utf8
    "wall=$([math]::Round($sw.Elapsed.TotalSeconds,1))s exit=$LASTEXITCODE" |
        Out-File -FilePath $log -Append -Encoding utf8
}
"=== done $(Get-Date -Format o) ===" | Out-File -FilePath $log -Append -Encoding utf8
