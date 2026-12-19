# 2026-12-19  T32: does a DISTILLED critic beat the hand eval at the leaf?
#
# Why (docs 11.6 / 11.7): the value channel is the only entry left for training, and today's
# measurement said the critic is worthless -- with the *undistilled* critic
# `--hand-blend-ppo-a` gave ab-4 score 16.7% (b=1.0, pure hand eval) / 6.2% (b=0.5) /
# 2.1% (b=0.0, pure critic). So: distill the critic from ABAgent depth-4 root scores
# (`bench_ppo_distill --backbone=mlp --load=<base> --depth=4`, holdout MSE 0.0418 -> 0.0093,
# actor hash verified identical), then sweep b again with the SAME protocol.
#
# Arms (24 games vs ab-4 and vs ab-3, sims-a=1600, paired openings, seed 20261218):
#   b0   : --hand-blend-ppo-a=0.0   (pure distilled critic)      <- was 2.1%
#   b05  : --hand-blend-ppo-a=0.5                               <- was 6.2%
#   b1   : --hand-blend-ppo-a=1.0   (pure hand eval = unchanged actor) <- was 16.7%, SELF-CHECK
param(
    [string]$Arm = 'b0',
    [string]$Prefix = 'weights/_t31_critic_d4',
    [int]$EvalGames = 24,
    [int]$EvalSims = 1600
)
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP ("t32_" + $Arm + ".log")
Set-Location $bin

$envNames = 'CHESS_PPO_AWR_BETA','CHESS_PPO_AWR_CLIP','CHESS_PPO_AWR_BETA_START',
    'CHESS_PPO_AWR_ANNEAL_EPISODES','CHESS_PPO_AWR_CRITIC','CHESS_PPO_AWR_ADV_BASELINE',
    'CHESS_PPO_DRAW_DENSE','CHESS_PPO_FAN_BACK','CHESS_PPO_AUX_OPP','CHESS_PPO_AUX_EVAL',
    'CHESS_PPO_AUX_DANGER','CHESS_PPO_AUX_TERMEVAL','CHESS_PPO_AUX_TACTICS','CHESS_PPO_AUX_END',
    'CHESS_PPO_AUX_ANNEAL_EPISODES','CHESS_PPO_RESIDUAL_EVAL','CHESS_PPO_HAND_BLEND',
    'CHESS_PPO_HAND_K','CHESS_PPO_HAND_POS','CHESS_PPO_CPUCT'
foreach ($n in $envNames) { Remove-Item ("Env:" + $n) -ErrorAction SilentlyContinue }

$b = '0.0'
switch ($Arm) {
    'b0'  { $b = '0.0' }
    'b05' { $b = '0.5' }
    'b1'  { $b = '1.0' }
    default { Write-Host "unknown arm $Arm"; exit 2 }
}
function Note([string]$s) {
    $s | Out-File -FilePath $log -Append -Encoding utf8
    Write-Host $s
}
function Eval-Ab([string]$tag, [string]$prefix, [int]$depth) {
    $toolOut = & .\bench_agent_arena.exe --mode=match --a=ppo --b=ab "--depth=$depth" `
        "--games=$EvalGames" "--sims-a=$EvalSims" '--sims-b=1' '--plies=200' `
        '--opening=4' '--seed=20261218' '--paired-openings' '--backbone-ppo-a=mlp' `
        "--load-a=$prefix" "--hand-blend-ppo-a=$b" '--cot-ppo-a=2' 2>&1
    $v = ($toolOut | Select-String -Pattern 'VERDICT' | Select-Object -Last 1)
    $line = if ($null -ne $v) { $v.Line.Trim() } else { '(no VERDICT)' }
    Note ("    eval[{0}] vs ab-{1}: {2}" -f $tag, $depth, ($line -replace '^VERDICT: PASS \| ppo vs ab \| ', ''))
    $toolOut | Out-File -FilePath $log -Append -Encoding utf8
}
Note ("=== T32 arm {0} (hand-blend={1}, distilled critic) start {2} ===" -f $Arm, $b, (Get-Date -Format o))
Eval-Ab $Arm $Prefix 4
Eval-Ab $Arm $Prefix 3
Note ("ARM {0} (b={1}) done {2}" -f $Arm, $b, (Get-Date -Format o))
