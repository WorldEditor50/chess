# 2026-12-19  T36: fitted hand-eval weights judged against ab-4 / ab-3 at 120 games.
#
# Why not MCTS-800 (T35): with the hand-eval leaf (--hand-blend=1.0, the GUI configuration)
# ALL four checkpoints score 40/40 = 100% vs MCTS-800 => the anchor saturates and cannot
# discriminate. The discriminating references are ABAgent depth 4 (baseline 16.7% at 24
# games) and depth 3 (baseline 35.4%).
#
# Arms (120 paired games, sims-a=1600, seed 20261218, hand-blend-ppo-a=1.0):
#   d4_def / d4_fit : vs ab-4, default vs FITTED weights
#   d3_def / d3_fit : vs ab-3, default vs FITTED weights
param(
    [string]$Arm = 'd4_def',
    [string]$Prefix = 'weights/_temp_train_ppomcts_mlp_cot',
    [int]$Games = 120
)
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP ("t36_" + $Arm + ".log")
Set-Location $bin

$envNames = 'CHESS_EVAL_WEIGHTS','CHESS_PPO_HAND_BLEND','CHESS_PPO_HAND_K','CHESS_PPO_HAND_POS',
    'CHESS_PPO_CPUCT','CHESS_PPO_RESIDUAL_EVAL'
foreach ($n in $envNames) { Remove-Item ("Env:" + $n) -ErrorAction SilentlyContinue }

$FIT = '0.487242,0.288445,0.350260,0.118856,0.097318,0.082387,0.695494,-0.044365,-0.044365,0.390860,0.089456,0.002099,0.006901,-0.005020'
$depth = 4
$weights = 'default'
switch ($Arm) {
    'd4_def' { $depth = 4; $weights = 'default' }
    'd4_fit' { $depth = 4; $weights = 'fitted'; $env:CHESS_EVAL_WEIGHTS = $FIT }
    'd3_def' { $depth = 3; $weights = 'default' }
    'd3_fit' { $depth = 3; $weights = 'fitted'; $env:CHESS_EVAL_WEIGHTS = $FIT }
    # T30's "training degrades" was measured with b=0 (critic leaf); this arm re-checks it
    # under the interface mouth (b=1.0, hand-eval leaf).
    'p90_b1' { $depth = 4; $weights = 'default'; $Prefix = 'weights/_t27_p90' }
    default  { Write-Host "unknown arm $Arm"; exit 2 }
}

"=== T36 arm $Arm (vs ab-$depth, games=$Games, hand-blend=1.0, weights=$weights) start $(Get-Date -Format o) ===" |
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
