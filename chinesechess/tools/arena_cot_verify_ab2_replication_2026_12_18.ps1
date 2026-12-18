# 2026-12-18  replication of the C2 verify-pass A/B on a NEW seed (independent sample).
#   same weights both sides, b=1.0 both, equal INPUT sims 1600/1600, 24 paired games.
# NOTE: ASCII-only; the log goes to %TEMP%.
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP 'cot_verify_ab2.log'
Set-Location $bin
"=== CoT verify-pass A/B replication (seed 20261219) start $(Get-Date -Format o) ===" |
    Out-File -FilePath $log -Encoding utf8
foreach ($w in 'weights/_temp_train_ppomcts_mlp_cot', 'weights/_temp_train_ppomcts_mlp') {
    "--- $w | A cot=2 vs B cot=0 | 24g | sims 1600/1600 ---" | Out-File -FilePath $log -Append -Encoding utf8
    $out = & .\bench_agent_arena.exe --mode=match --a=ppo --b=ppo --plies=120 --opening=4 `
        '--seed=20261219' '--paired-openings' '--games=24' `
        '--backbone-ppo-a=mlp' '--backbone-ppo-b=mlp' `
        "--load-a=$w" "--load-b=$w" `
        '--hand-blend-ppo-a=1.0' '--hand-blend-ppo-b=1.0' `
        '--cot-ppo-a=2' '--cot-ppo-b=0' '--sims-a=1600' '--sims-b=1600' 2>&1
    $out | Out-File -FilePath $log -Append -Encoding utf8
}
"=== done $(Get-Date -Format o) ===" | Out-File -FilePath $log -Append -Encoding utf8
