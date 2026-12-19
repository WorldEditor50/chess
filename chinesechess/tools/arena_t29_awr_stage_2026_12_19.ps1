# 2026-12-19  T29: the AWR stage as its own stage (SFT -> AWR -> RL), per the user's call:
#             "AWR 应该在 SFT 之后执行, 不应该和 RL 算法并发执行".
#
# Background (docs 11.3 / 11.4):
#   * in-loop AWR (learnFromReplayDispatch, beta>0) DESTROYS the SFT prior:
#       20 games: 22.0% -> 18.5% (beta=2.0 17.5%, critic frozen 16.0%, lr=1e-4 21.5%)
#   * in-loop online PPO (beta unset) IMPROVES it: 22.0% -> 25.5% (from-move 35.0% -> 45.5%)
#   * AWR that also trains the critic: -24.8pp over 40 self-checked games (frozen: +0.8pp)
#   So the stage split is: SFT gives the prior, AWR re-weights ONE fixed dataset with a FIXED
#   critic V, then the RL stage runs online PPO.
#
# Arms (collect with the same shape as T26: MCTS-800 anchor, 400 sims, 60 moves, opening 6):
#   s20   : collect 20 games, 200 AWR updates, beta=0.5, critic FROZEN
#   s20b2 : same but beta=2.0
#   s60   : collect 60 games, 200 AWR updates, beta=0.5
# Reference (probe, same 200 positions, 80 sims, reference = ABAgent depth 4):
#   SFT / untrained : 22.0% +- 2.9  (from-move 35.0%)     vs ab-4 16.7% (2/18/4)
param(
    [string]$Arm = 's20',
    [string]$Base = 'weights/_temp_train_ppomcts_mlp_cot',
    [int]$EvalGames = 24,
    [int]$EvalSims = 1600
)
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP ("t29_" + $Arm + ".log")
Set-Location $bin

$envNames = 'CHESS_PPO_AWR_BETA','CHESS_PPO_AWR_CLIP','CHESS_PPO_AWR_BETA_START',
    'CHESS_PPO_AWR_ANNEAL_EPISODES','CHESS_PPO_AWR_CRITIC','CHESS_PPO_AWR_ADV_BASELINE',
    'CHESS_PPO_DRAW_DENSE','CHESS_PPO_FAN_BACK','CHESS_PPO_AUX_OPP','CHESS_PPO_AUX_EVAL',
    'CHESS_PPO_AUX_DANGER','CHESS_PPO_AUX_TERMEVAL','CHESS_PPO_AUX_TACTICS','CHESS_PPO_AUX_END',
    'CHESS_PPO_AUX_ANNEAL_EPISODES','CHESS_PPO_RESIDUAL_EVAL'
foreach ($n in $envNames) { Remove-Item ("Env:" + $n) -ErrorAction SilentlyContinue }
function Note([string]$s) {
    $s | Out-File -FilePath $log -Append -Encoding utf8
    Write-Host $s
}
function Probe([string]$tag, [string]$prefix) {
    $o = & .\bench_policy_agreement.exe --backbone=mlp "--load=$prefix" --positions=200 --sims=80 --depth=4 2>&1
    $full = ($o | Select-String -Pattern '完整着法一致率' | Select-Object -First 1).Line.Trim()
    $fm = ($o | Select-String -Pattern '起点一致率' | Select-Object -First 1).Line.Trim()
    Note ("    probe[{0}]: {1} | {2}" -f $tag, $full, $fm)
}
function Eval-Ab([string]$tag, [string]$prefix, [int]$depth) {
    $toolOut = & .\bench_agent_arena.exe --mode=match --a=ppo --b=ab "--depth=$depth" `
        "--games=$EvalGames" "--sims-a=$EvalSims" '--sims-b=1' '--plies=200' `
        '--opening=4' '--seed=20261218' '--paired-openings' '--backbone-ppo-a=mlp' `
        "--load-a=$prefix" '--hand-blend-ppo-a=1.0' '--cot-ppo-a=2' 2>&1
    $v = ($toolOut | Select-String -Pattern 'VERDICT' | Select-Object -Last 1)
    $line = if ($null -ne $v) { $v.Line.Trim() } else { '(no VERDICT)' }
    Note ("    eval[{0}] vs ab-{1}: {2}" -f $tag, $depth, ($line -replace '^VERDICT: PASS \| ppo vs ab \| ', ''))
    $toolOut | Out-File -FilePath $log -Append -Encoding utf8
}

$games = 20; $beta = '0.5'
switch ($Arm) {
    's20'   { $games = 20; $beta = '0.5' }
    's20b2' { $games = 20; $beta = '2.0' }
    's60'   { $games = 60; $beta = '0.5' }
    default { Write-Host "unknown arm $Arm"; exit 2 }
}

$work = 'weights/_t29_' + $Arm
foreach ($suf in '_actor', '_critic') { Copy-Item ($Base + $suf) ($work + $suf) -Force }
Note ("=== T29 arm {0} (AWR stage: collect {1} games, 200 updates, beta={2}, critic frozen) start {3} ===" -f `
      $Arm, $games, $beta, (Get-Date -Format o))
$sw = [System.Diagnostics.Stopwatch]::StartNew()
$toolOut = & .\train_awr.exe "--load=$work" "--save=$work" "--games=$games" '--updates=200' `
    '--sims=400' '--moves=60' '--opening=6' '--seed=20261218' "--beta=$beta" '--clip=5.0' `
    '--batch=64' '--epochs=2' '--lr=0.001' '--opponents=mixed' '--mcts-share=1' `
    '--ab-max-depth=0' '--backbone=mlp' '--critic-train=0' '--quiet' 2>&1
Note ("    stage wall={0:N1}min exit={1}" -f $sw.Elapsed.TotalMinutes, $LASTEXITCODE)
$toolOut | Out-File -FilePath $log -Append -Encoding utf8
($toolOut | Select-String -Pattern 'AWR\]|警告') | ForEach-Object { Write-Host $_.Line.Trim() }
foreach ($n in $envNames) { Remove-Item ("Env:" + $n) -ErrorAction SilentlyContinue }
Probe $Arm $work
Eval-Ab $Arm $work 4
Eval-Ab $Arm $work 3
Note ("ARM {0} done {1}" -f $Arm, (Get-Date -Format o))
