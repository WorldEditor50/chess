# 2026-12-19  T38: hand-eval weights fitted to GAME OUTCOMES (Texel-style logistic), judged
#             on 120 games vs ab-3 and ab-4.
#
# Why this target (docs 11.10): fitting the same 14 feature weights to ab-4's STATIC root
# score raised R^2 0.351 -> 0.460 but made the agent WORSE on games (ab-4 14.2 -> 10.8%,
# ab-3 42.9 -> 34.6%). So the target, not the parameterisation, was wrong.
#   bench_eval_fit --from-games=200 --game-plies=100 --game-depths=34 --game-k=2.0 \
#                  --ridge=0.05 --holdout-games=5 --seed=20261218
#   => 128 finished games (110 decisive / 18 draws), 7794 labelled positions
#      default  logloss 0.60635 (holdout 0.62178)  direction 75.0% (holdout 64.6%)
#      fitted   logloss 0.50369 (holdout 0.53373)  direction 80.3% (holdout 71.5%)
# The fitted weights scale everything up ~2x and lift mobility/space/hanging/guards 4-27x
# while cutting mat_ma (0.70x) and mat_bing (0.79x).
#
# References (120 games, hand-eval leaf, default weights):
#   vs ab-3 : 42.9% (26/43/51)     vs ab-4 : 14.2% (11/97/12)
param(
    [string]$Arm = 'd3',
    [string]$Prefix = 'weights/_temp_train_ppomcts_mlp_cot',
    [int]$Games = 120
)
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP ("t38_" + $Arm + ".log")
Set-Location $bin

$envNames = 'CHESS_EVAL_WEIGHTS','CHESS_PPO_HAND_BLEND','CHESS_PPO_HAND_K','CHESS_PPO_HAND_POS',
    'CHESS_PPO_CPUCT','CHESS_PPO_RESIDUAL_EVAL'
foreach ($n in $envNames) { Remove-Item ("Env:" + $n) -ErrorAction SilentlyContinue }

$FITG = '1.303696,0.210885,0.635347,0.079444,0.477880,0.480561,1.824796,0.637135,0.273971,1.105659,0.279610,0.040973,0.053883,0.046545'
switch ($Arm) {
    'd3'     { $depth = 3; $env:CHESS_EVAL_WEIGHTS = $FITG }
    'd4'     { $depth = 4; $env:CHESS_EVAL_WEIGHTS = $FITG }
    'd3_def' { $depth = 3 }
    'd4_def' { $depth = 4 }
    default  { Write-Host "unknown arm $Arm"; exit 2 }
}

"=== T38 arm $Arm (vs ab-$depth, games=$Games, hand-blend=1.0, env=$(if ($env:CHESS_EVAL_WEIGHTS) {'GAME-FIT'} else {'default'})) start $(Get-Date -Format o) ===" |
    Out-File -FilePath $log -Append -Encoding utf8
$sw = [System.Diagnostics.Stopwatch]::StartNew()
$toolOut = & .\bench_agent_arena.exe --mode=match --a=ppo --b=ab "--depth=$depth" `
    "--games=$Games" '--sims-a=1600' '--sims-b=1' '--plies=200' '--opening=4' `
    '--seed=20261218' '--paired-openings' '--backbone-ppo-a=mlp' "--load-a=$Prefix" `
    '--hand-blend-ppo-a=1.0' '--cot-ppo-a=2' 2>&1
"arm=$Arm wall=$([math]::Round($sw.Elapsed.TotalMinutes,1))min exit=$LASTEXITCODE" |
    Out-File -FilePath $log -Append -Encoding utf8
$toolOut | Out-File -FilePath $log -Append -Encoding utf8
foreach ($n in $envNames) { Remove-Item ("Env:" + $n) -ErrorAction SilentlyContinue }
Write-Host ("done " + $Arm)
