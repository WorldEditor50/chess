# 2026-12-18  A/B screen for the Tjong-style training knobs (P25 / S1+S2):
#    arm 0 "base"   : no env          (old mouth: PPO ratio/clip, draw value 0)
#    arm 1 "reward" : drawDense=0.30 + fanBack=0.15
#    arm 2 "awr"    : beta=0.5 (Advantage-Weighted Regression replaces learnFromReplay)
#    arm 3 "both"   : all three
# Tool: bench_vs_mcts (train against the fixed anchor MCTS-800 for K games, then re-test
# the SAME pairs).  Sims-based budgets, so wall-clock contention does not change how much
# search each side gets -- only how long the run takes.
# NOTE: ASCII-ONLY on purpose (PS 5.1 reads BOM-less UTF-8 as ANSI; a Chinese literal
#       inside a double-quoted string swallows the closing quote).
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP 'tjong_ab_2026_12_18.log'
Set-Location $bin
"=== Tjong A/B screen start $(Get-Date -Format o) ===" | Out-File -FilePath $log -Encoding utf8

$arms = @(
    @{ name = 'base';   env = @{} },
    @{ name = 'reward'; env = @{ CHESS_PPO_DRAW_DENSE = '0.30'; CHESS_PPO_FAN_BACK = '0.15' } },
    @{ name = 'awr';    env = @{ CHESS_PPO_AWR_BETA = '0.5' } },
    @{ name = 'both';   env = @{ CHESS_PPO_AWR_BETA = '0.5'; CHESS_PPO_DRAW_DENSE = '0.30'; CHESS_PPO_FAN_BACK = '0.15' } }
)

$names = 'CHESS_PPO_AWR_BETA','CHESS_PPO_AWR_CLIP','CHESS_PPO_DRAW_DENSE','CHESS_PPO_FAN_BACK'
foreach ($arm in $arms) {
    foreach ($n in $names) { Remove-Item ("Env:" + $n) -ErrorAction SilentlyContinue }
    foreach ($k in $arm.env.Keys) { Set-Item -Path ("Env:" + $k) -Value $arm.env[$k] }
    "--- arm $($arm.name) ---" | Out-File -FilePath $log -Append -Encoding utf8
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $out = & .\bench_vs_mcts.exe --load=weights/_temp_train_ppomcts_mlp_cot `
        '--pairs=6' '--moves=60' '--mcts-sims=800' '--ppo-sims=1600' '--train=12' `
        '--train-sims=800' '--train-moves=60' '--seed=20261218' 2>&1
    "arm=$($arm.name) wall=$([math]::Round($sw.Elapsed.TotalMinutes,1))min exit=$LASTEXITCODE" |
        Out-File -FilePath $log -Append -Encoding utf8
    $out | Out-File -FilePath $log -Append -Encoding utf8
}
foreach ($n in $names) { Remove-Item ("Env:" + $n) -ErrorAction SilentlyContinue }
"=== done $(Get-Date -Format o) ===" | Out-File -FilePath $log -Append -Encoding utf8
