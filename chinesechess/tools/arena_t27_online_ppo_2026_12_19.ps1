# 2026-12-19  T27: follow the only positive signal of the round -- the ONLINE PPO mouth
#             (AWR off) improves the prior, AWR destroys it.
#
# Readings this is built on (docs 10.10 / 10.11):
#   move-agreement probe (bench_policy_agreement --backbone=mlp, 200 positions, 80 sims,
#   reference = ABAgent depth 4), untrained = 22.0% +- 2.9 / from-move 35.0%
#     g20ppo (20 games, AWR OFF)        : 25.5% / 45.5%   <- IMPROVES
#     g20    (20 games, AWR beta 0.5)   : 18.5% / 34.5%
#     g20b2  (20 games, AWR beta 2.0)   : 17.5% / 32.5%
#     g20cf  (20 games, critic frozen)  : 16.0% / 31.0%
#     60 games AWR (d4_all)             : 20.0%;  300 games 10.5%; 590 updates 2.5%
#   and the critic is worthless in search: leaf hand-blend 0.0 -> 2.1% vs ab-4 (blend 1.0 = 16.7%)
#
# So: train with the online PPO mouth (no CHESS_PPO_AWR_BETA) on the same shape as g20ppo,
# then measure BOTH (a) the slow-but-real 24-game W/L vs ab-4/ab-3 and (b)
# (c) a head-to-head against the UNTRAINED checkpoint (ppo vs ppo, paired openings) -- the
#     cleanest "did training make it stronger" comparison.
# Arms: p30 (30 games) and p90 (90 games); pool = MCTS-800 anchor only, like g20ppo.
param(
    [string]$Arm = 'p30',
    [string]$Base = 'weights/_temp_train_ppomcts_mlp_cot',
    [int]$EvalGames = 24,
    [int]$EvalSims = 1600
)
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP ("t27_" + $Arm + ".log")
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

$games = 30
switch ($Arm) {
    'p30' { $games = 30 }
    'p90' { $games = 90 }
    default { Write-Host "unknown arm $Arm"; exit 2 }
}
$work = 'weights/_t27_' + $Arm
foreach ($suf in '_actor', '_critic') { Copy-Item ($Base + $suf) ($work + $suf) -Force }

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
function Eval-H2H([string]$tag, [string]$newPrefix, [string]$oldPrefix) {
    $toolOut = & .\bench_agent_arena.exe --mode=match --a=ppo --b=ppo `
        "--games=$EvalGames" "--sims-a=$EvalSims" "--sims-b=$EvalSims" '--plies=200' `
        '--opening=4' '--seed=20261218' '--paired-openings' `
        '--backbone-ppo-a=mlp' '--backbone-ppo-b=mlp' `
        "--load-a=$newPrefix" "--load-b=$oldPrefix" `
        '--hand-blend-ppo-a=1.0' '--hand-blend-ppo-b=1.0' '--cot-ppo-a=2' '--cot-ppo-b=2' 2>&1
    $v = ($toolOut | Select-String -Pattern 'VERDICT' | Select-Object -Last 1)
    $line = if ($null -ne $v) { $v.Line.Trim() } else { '(no VERDICT)' }
    Note ("    h2h[{0}] trained vs untrained: {1}" -f $tag, ($line -replace '^VERDICT: PASS \| .*\| ', ''))
    $toolOut | Out-File -FilePath $log -Append -Encoding utf8
}

Note ("=== T27 arm {0} (online PPO mouth, {1} games, pool = MCTS-800) start {2} ===" -f `
      $Arm, $games, (Get-Date -Format o))
$sw = [System.Diagnostics.Stopwatch]::StartNew()
$toolOut = & .\train_ppo.exe "--games=$games" '--sims=400' '--moves=60' '--opening=6' `
    '--seed=20261218' "--load=$work" "--save=$work" '--opponents=mixed' '--mcts-share=1' `
    '--ab-max-depth=0' '--backbone=mlp' '--quiet' 2>&1
Note ("    train wall={0:N1}min exit={1}" -f $sw.Elapsed.TotalMinutes, $LASTEXITCODE)
$toolOut | Out-File -FilePath $log -Append -Encoding utf8
($toolOut | Select-String -Pattern 'AWR/BC' | Select-Object -Last 1) | ForEach-Object { Write-Host $_.Line.Trim() }
Clear-Item Env:CHESS_PPO_AWR_BETA -ErrorAction SilentlyContinue
Probe $Arm $work
Eval-Ab $Arm $work 4
Eval-Ab $Arm $work 3
Eval-H2H $Arm $work $Base
Probe 'base' $Base
Note ("ARM {0} done {1}" -f $Arm, (Get-Date -Format o))
