# 2026-12-19  T21: the optimizer, not the label shape.
#
# Why (docs 10.6 / 10.8):
#   * 60 games == 59 optimizer updates; 300 games == 299 updates;
#   * the 300-update arm came back with the EXACT untrained baseline record
#     (vs ab-4 2/18/4 = 16.7%, vs ab-3 4/11/9 = 35.4% on the same 24 paired openings)
#     => 300 updates did not change a single game outcome.
#   * train_ppo prints: "critic/actor 的位移被逐张量 L2 归一化定死成 ~lr" --
#     the default grad-clip mode is GRAD_CLIP_PER_TENSOR_UNIT_NORM ("legacy"), which
#     throws away the gradient MAGNITUDE; --grad-clip=none keeps it, --adam=1 switches
#     the optimizer to Adam (per-coordinate moment scaling).
#
# Arms (all: pool = depth 4 only, the docs 7.6 `all` knob set, 60 games, --sims=400):
#   clipnone : --grad-clip=none           (gradient magnitude no longer normalized away)
#   adam     : --adam=1 --lr=0.001        (RMSProp -> Adam)
#   adam3    : --adam=1 --lr=0.0003
# Reference (same protocol, 60 games, legacy clip + RMSProp):
#   untrained baseline ab-4 16.7% (2/18/4) | ab-3 35.4% (4/11/9)
#   d4_all                ab-4 10.4% (2/21/1) | ab-3 37.5% (5/11/8)
param(
    [string]$Arm = 'clipnone',
    [string]$Base = 'weights/_temp_train_ppomcts_mlp_cot',
    [int]$EvalGames = 24,
    [int]$EvalSims = 1600
)
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP ("t21_" + $Arm + ".log")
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

$extra = @()
switch ($Arm) {
    'clipnone' { $extra = @('--grad-clip=none') }
    'adam'     { $extra = @('--adam=1', '--lr=0.001') }
    'adam3'    { $extra = @('--adam=1', '--lr=0.0003') }
    default    { Write-Host "unknown arm $Arm"; exit 2 }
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

Note ("=== T21 arm {0} (extra: {1}) start {2} ===" -f $Arm, ($extra -join ' '), (Get-Date -Format o))
$work = 'weights/_t21_' + $Arm
foreach ($suf in '_actor', '_critic') { Copy-Item ($Base + $suf) ($work + $suf) -Force }

$common = @('--games=60', '--sims=400', '--moves=60', '--opening=8',
            '--seed=20261218', "--load=$work", "--save=$work", '--opponents=mixed',
            '--mcts-share=0', '--ab-max-depth=4', '--ab-min-depth=4',
            '--backbone=mlp', "--snapshot=$work", '--snapshot-share=0.3', '--quiet') + $extra

$sw = [System.Diagnostics.Stopwatch]::StartNew()
$toolOut = & .\train_ppo.exe @common 2>&1
Note ("    train wall={0:N1}min exit={1}" -f $sw.Elapsed.TotalMinutes, $LASTEXITCODE)
$toolOut | Out-File -FilePath $log -Append -Encoding utf8
($toolOut | Select-String -Pattern 'AWR/BC' | Select-Object -Last 1) | ForEach-Object { Write-Host $_.Line.Trim() }
Clear-Knobs
$a4 = Eval-Ab $Arm $work 4
$a3 = Eval-Ab $Arm $work 3
Note ("ARM {0}: ab-4 {1} | ab-3 {2}   (untrained baseline: 2/18/4 = 16.7% / 4/11/9 = 35.4%)" -f $Arm, $a4, $a3)
