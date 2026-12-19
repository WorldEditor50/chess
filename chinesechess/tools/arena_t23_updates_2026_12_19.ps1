# 2026-12-19  T23: update COUNT per episode (--learn-per-episode), the one knob that the
#             train_ppo report itself points at.
#
# Why (docs 10.8): 60 games == 59 optimizer updates (one batch of 64 per game), 300 games ==
# 299 updates and the 300-update arm came back with the EXACT untrained baseline record
# (ab-4 2/18/4 = 16.7%, ab-3 4/11/9 = 35.4%). `train_ppo` prints:
#   "critic/actor 的位移被逐张量 L2 归一化定死成 ~lr, 所以步数是唯一杠杆"
# and ppomcts_agent.cpp:3542 documents the same thing ("一局 = 1 步 ... 20 局之后权重几乎没动").
# `--learn-per-episode=K` loops the dispatch K times per episode (each on a fresh batch),
# which multiplies the update count WITHOUT paying for more self-play games.
#
# Arms (all: pool = depth 4 only, the docs 7.6 `all` knob set --games=60 --sims=400):
#   l10 : --learn-per-episode=10   (~590 updates)
#   l30 : --learn-per-episode=30   (~1770 updates)
# Reference (same protocol):
#   untrained baseline  ab-4 16.7% (2/18/4) | ab-3 35.4% (4/11/9)
#   d4_all (59 updates) ab-4 10.4% (2/21/1) | ab-3 37.5% (5/11/8)
#   g300  (299 updates) ab-4 16.7% (2/18/4) | ab-3 35.4% (4/11/9)   <- identical to baseline
param(
    [string]$Arm = 'l10',
    [string]$Base = 'weights/_temp_train_ppomcts_mlp_cot',
    [int]$EvalGames = 24,
    [int]$EvalSims = 1600
)
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP ("t23_" + $Arm + ".log")
Set-Location $bin

$envNames = 'CHESS_PPO_AWR_BETA','CHESS_PPO_AWR_CLIP','CHESS_PPO_AWR_BETA_START',
    'CHESS_PPO_AWR_ANNEAL_EPISODES','CHESS_PPO_AWR_CRITIC','CHESS_PPO_DRAW_DENSE',
    'CHESS_PPO_FAN_BACK','CHESS_PPO_AUX_OPP','CHESS_PPO_AUX_EVAL','CHESS_PPO_AUX_DANGER',
    'CHESS_PPO_AUX_TERMEVAL','CHESS_PPO_AUX_TACTICS','CHESS_PPO_AUX_END',
    'CHESS_PPO_AUX_ANNEAL_EPISODES','CHESS_PPO_RESIDUAL_EVAL'
function Clear-Knobs { foreach ($n in $envNames) { Remove-Item ("Env:" + $n) -ErrorAction SilentlyContinue } }
function Note([string]$s) {
    $s | Out-File -FilePath $log -Append -Encoding utf8
    Write-Host $s
}

$k = 10
switch ($Arm) {
    'l10' { $k = 10 }
    'l30' { $k = 30 }
    default { Write-Host "unknown arm $Arm"; exit 2 }
}

Clear-Knobs
$env:CHESS_PPO_AWR_BETA = '0.5'
$env:CHESS_PPO_AWR_BETA_START = '1000000'
$env:CHESS_PPO_AWR_ANNEAL_EPISODES = '60'
$env:CHESS_PPO_DRAW_DENSE = '0.30'
$env:CHESS_PPO_FAN_BACK = '0.15'
$env:CHESS_PPO_AUX_OPP = '0.5'
$env:CHESS_PPO_AUX_EVAL = '0.25'
$env:CHESS_PPO_AUX_DANGER = '0.25'

function Eval-Ab([string]$tag, [string]$prefix, [int]$depth) {
    $toolOut = & .\bench_agent_arena.exe --mode=match --a=ppo --b=ab "--depth=$depth" `
        "--games=$EvalGames" "--sims-a=$EvalSims" '--sims-b=1' '--plies=200' `
        '--opening=4' '--seed=20261218' '--paired-openings' '--backbone-ppo-a=mlp' `
        "--load-a=$prefix" '--hand-blend-ppo-a=1.0' '--cot-ppo-a=2' 2>&1
    $v = ($toolOut | Select-String -Pattern 'VERDICT' | Select-Object -Last 1)
    $line = if ($null -ne $v) { $v.Line.Trim() } else { '(no VERDICT)' }
    Note ("    eval[{0}] vs ab-{1}: {2}" -f $tag, $depth, ($line -replace '^VERDICT: PASS \| ppo vs ab \| ', ''))
    $toolOut | Out-File -FilePath $log -Append -Encoding utf8
    return ([regex]::Match($line, '\d+/\d+/\d+')).Value
}

Note ("=== T23 arm {0} (learn-per-episode={1}) start {2} ===" -f $Arm, $k, (Get-Date -Format o))
$work = 'weights/_t23_' + $Arm
foreach ($suf in '_actor', '_critic') { Copy-Item ($Base + $suf) ($work + $suf) -Force }

$common = @('--games=60', '--sims=400', '--moves=60', '--opening=8',
            '--seed=20261218', "--load=$work", "--save=$work", '--opponents=mixed',
            '--mcts-share=0', '--ab-max-depth=4', '--ab-min-depth=4',
            '--backbone=mlp', "--snapshot=$work", '--snapshot-share=0.3',
            "--learn-per-episode=$k", '--quiet')

$sw = [System.Diagnostics.Stopwatch]::StartNew()
$toolOut = & .\train_ppo.exe @common 2>&1
Note ("    train wall={0:N1}min exit={1}" -f $sw.Elapsed.TotalMinutes, $LASTEXITCODE)
$toolOut | Out-File -FilePath $log -Append -Encoding utf8
($toolOut | Select-String -Pattern 'AWR/BC' | Select-Object -Last 1) | ForEach-Object { Write-Host $_.Line.Trim() }
Clear-Knobs
$a4 = Eval-Ab $Arm $work 4
$a3 = Eval-Ab $Arm $work 3
Note ("ARM {0}: ab-4 {1} | ab-3 {2}   (untrained baseline: 2/18/4 = 16.7% / 4/11/9 = 35.4%)" -f $Arm, $a4, $a3)
