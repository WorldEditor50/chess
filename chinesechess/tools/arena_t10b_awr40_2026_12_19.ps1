# 2026-12-19  T24 (= part 1 of the "verify the recommendation" round):
#             re-measure the AWR arm at **40 eval games per stage** (was 12).
#
# Why: docs 10.7(e) -- with the RNG stream pinned per stage and the [self-check] showing
# stage 3 == stage 1 bit-identically, the 12-game reading said
#     awr2  (critic TRAINED) : 90.0% -> 50.0%   (delta -40.0 pp)
#     both2 (critic TRAINED) : 90.0% -> 58.3%   (delta -31.7 pp)
#     awr0c (critic FROZEN)  : 90.0% -> 91.7%   (delta  +1.7 pp)
# n=12 is small, so the recommendation was: confirm at >=40 games before believing it.
# With --pairs=20 each stage plays 40 games (same openings, colours swapped).
# Cost: ~3 stages x 25 min + 8 min training per arm => ~85 min per arm (run in parallel).
#
# Arms: awr2 (CHESS_PPO_AWR_BETA=0.5) and awr0c (same + CHESS_PPO_AWR_CRITIC=0, control).
param(
    [string]$Arm = 'awr2',
    [int]$Pairs = 20,
    [int]$TrainGames = 12
)
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP ("t24_" + $Arm + ".log")
Set-Location $bin

$envNames = 'CHESS_PPO_AWR_BETA','CHESS_PPO_AWR_CLIP','CHESS_PPO_AWR_BETA_START',
    'CHESS_PPO_AWR_ANNEAL_EPISODES','CHESS_PPO_AWR_CRITIC','CHESS_PPO_DRAW_DENSE',
    'CHESS_PPO_FAN_BACK','CHESS_PPO_AUX_OPP','CHESS_PPO_AUX_EVAL','CHESS_PPO_AUX_DANGER',
    'CHESS_PPO_AUX_TERMEVAL','CHESS_PPO_AUX_TACTICS','CHESS_PPO_AUX_END',
    'CHESS_PPO_AUX_ANNEAL_EPISODES','CHESS_PPO_RESIDUAL_EVAL'
foreach ($n in $envNames) { Remove-Item ("Env:" + $n) -ErrorAction SilentlyContinue }

switch ($Arm) {
    'awr2'  { $env:CHESS_PPO_AWR_BETA = '0.5' }
    'awr0c' { $env:CHESS_PPO_AWR_BETA = '0.5'; $env:CHESS_PPO_AWR_CRITIC = '0' }
    default { Write-Host "unknown arm $Arm"; exit 2 }
}

"=== T24 arm $Arm (pairs=$Pairs = $($Pairs*2) games/stage, train=$TrainGames) start $(Get-Date -Format o) ===" |
    Out-File -FilePath $log -Append -Encoding utf8
$sw = [System.Diagnostics.Stopwatch]::StartNew()
$toolOut = & .\bench_vs_mcts.exe --load=weights/_temp_train_ppomcts_mlp_cot `
    "--pairs=$Pairs" '--moves=60' '--mcts-sims=800' '--ppo-sims=1600' "--train=$TrainGames" `
    '--train-sims=800' '--train-moves=60' '--seed=20261218' 2>&1
"arm=$Arm wall=$([math]::Round($sw.Elapsed.TotalMinutes,1))min exit=$LASTEXITCODE" |
    Out-File -FilePath $log -Append -Encoding utf8
$toolOut | Out-File -FilePath $log -Append -Encoding utf8
foreach ($n in $envNames) { Remove-Item ("Env:" + $n) -ErrorAction SilentlyContinue }
Write-Host ("done $Arm")
