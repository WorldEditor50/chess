# 2026-12-19  T39: scale-matched control for the game-outcome fitted weights.
#
# T38 measured: game-outcome fitted weights (which are ~2x the hand weights in absolute
# scale) score 25.0% vs ab-3 where the default gives 42.9%. Two different explanations:
#   (a) the fitted SHAPE is bad for search, or
#   (b) the fitted SCALE is ~2x, and the leaf is tanh(eval / leafHandK) with K = 2.0
#       fixed => the tanh saturates twice as early => Q loses discrimination.
# This arm keeps the fitted weights but doubles leafHandK (2.0 -> 4.0) so the leaf range
# matches the default regime: if the score comes back toward 42.9% it was (b), the scale.
#   default weights + K=2.0 : 42.9% vs ab-3 (reference)
#   fitted weights  + K=2.0 : 25.0% (T38)
#   fitted weights  + K=4.0 : this arm
param(
    [string]$Arm = 'd3k4',
    [string]$Prefix = 'weights/_temp_train_ppomcts_mlp_cot',
    [int]$Games = 120
)
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP ("t39_" + $Arm + ".log")
Set-Location $bin

$envNames = 'CHESS_EVAL_WEIGHTS','CHESS_PPO_HAND_BLEND','CHESS_PPO_HAND_K','CHESS_PPO_HAND_POS',
    'CHESS_PPO_CPUCT','CHESS_PPO_RESIDUAL_EVAL'
foreach ($n in $envNames) { Remove-Item ("Env:" + $n) -ErrorAction SilentlyContinue }

$FITG = '1.303696,0.210885,0.635347,0.079444,0.477880,0.480561,1.824796,0.637135,0.273971,1.105659,0.279610,0.040973,0.053883,0.046545'
$k = '4.0'
switch ($Arm) {
    'd3k4'   { $depth = 3; $env:CHESS_EVAL_WEIGHTS = $FITG; $k = '4.0' }
    'd3k3'   { $depth = 3; $env:CHESS_EVAL_WEIGHTS = $FITG; $k = '3.0' }
    'd3defk4'{ $depth = 3; $k = '4.0' }         # default weights with K=4 (control)
    default  { Write-Host "unknown arm $Arm"; exit 2 }
}

"=== T39 arm $Arm (vs ab-$depth, games=$Games, hand-blend=1.0, hand-k=$k, env=$(if ($env:CHESS_EVAL_WEIGHTS) {'GAME-FIT'} else {'default'})) start $(Get-Date -Format o) ===" |
    Out-File -FilePath $log -Append -Encoding utf8
$sw = [System.Diagnostics.Stopwatch]::StartNew()
$toolOut = & .\bench_agent_arena.exe --mode=match --a=ppo --b=ab "--depth=$depth" `
    "--games=$Games" '--sims-a=1600' '--sims-b=1' '--plies=200' '--opening=4' `
    '--seed=20261218' '--paired-openings' '--backbone-ppo-a=mlp' "--load-a=$Prefix" `
    '--hand-blend-ppo-a=1.0' "--hand-k-ppo-a=$k" '--cot-ppo-a=2' 2>&1
"arm=$Arm wall=$([math]::Round($sw.Elapsed.TotalMinutes,1))min exit=$LASTEXITCODE" |
    Out-File -FilePath $log -Append -Encoding utf8
$toolOut | Out-File -FilePath $log -Append -Encoding utf8
foreach ($n in $envNames) { Remove-Item ("Env:" + $n) -ErrorAction SilentlyContinue }
Write-Host ("done " + $Arm)
