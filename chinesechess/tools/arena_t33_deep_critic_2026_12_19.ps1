# 2026-12-19  T33: the critic distilled from DEEP random openings (30 plies) -- does the
#             leaf valuation finally carry information?
#
# Why (docs 11.7 / 11.8): the shallow distillation (opening=8, positions near the start)
# fit its target well (holdout MSE 0.0418 -> 0.0093, R^2 ~ 0.78) yet b=0.0 in search was
# still 2.1% vs ab-4 -- identical to the undistilled critic (whose MSE ~ target variance,
# i.e. it outputs ~0 everywhere: the leaf had no information at all). Hypothesis: the 8-ply
# random openings are a completely different domain from real play (20..60 plies, material
# already exchanged).
#   T33 distil: --opening=30 --positions=2000 --depth=4 (holdout MSE 0.1244 -> 0.0395,
#   R^2 ~ 0.68; target variance is 3x larger because deep positions spread much more).
param(
    [string]$Arm = 'b0',
    [string]$Prefix = 'weights/_t33_critic_d4_op30',
    [int]$EvalGames = 24,
    [int]$EvalSims = 1600
)
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP ("t33_" + $Arm + ".log")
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
    'b025'{ $b = '0.25' }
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
Note ("=== T33 arm {0} (hand-blend={1}, DEEP distilled critic) start {2} ===" -f $Arm, $b, (Get-Date -Format o))
Eval-Ab $Arm $Prefix 4
Eval-Ab $Arm $Prefix 3
Note ("ARM {0} (b={1}) done {2}" -f $Arm, $b, (Get-Date -Format o))
