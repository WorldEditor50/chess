# 2026-12-19  T18/T19 follow-up created by the T11/T12 reading (docs 10.6):
#             60 games == 59 optimizer updates -- the quantity that moves a 1.1M-param net
#             is the UPDATE COUNT and the LR, not the label shape.
#
# Protocol identical to arena_t11_t12_train_2026_12_19.ps1 (so the numbers line up):
#   train : train_ppo --games=G --sims=S --moves=60 --opening=8 --opponents=mixed
#           --mcts-share=0 --ab-max-depth=4 --ab-min-depth=4 --snapshot=<work>
#           --snapshot-share=0.3 --backbone=mlp --lr=L
#   eval  : bench_agent_arena --mode=match --games=24 --sims-a=1600 (vs ab-4 and ab-3)
#   baseline (same protocol, untrained): ab-4 16.7% (2/18/4) | ab-3 35.4% (4/11/9)
#   T11 arms (60 games, lr=1e-3): d4_all ab-4 10.4% / ab-3 37.5%
#
# Arms:
#   lr1e4  : all knobs, pool = depth 4 only, 60 games, --lr=0.0001   (1/10 the step size)
#   lr3e4  : all knobs, pool = depth 4 only, 60 games, --lr=0.0003
#   g300   : all knobs, pool = depth 4 only, 300 games, --lr=0.001   (5x the updates)
param(
    [string]$Arm = 'lr1e4',
    [string]$Base = 'weights/_temp_train_ppomcts_mlp_cot',
    [int]$EvalGames = 24,
    [int]$EvalSims = 1600
)
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP ("t18_" + $Arm + ".log")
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

$games = 60; $lr = '0.001'; $sims = 400
switch ($Arm) {
    'lr1e4' { $games = 60;  $lr = '0.0001' }
    'lr3e4' { $games = 60;  $lr = '0.0003' }
    'g300'  { $games = 300; $lr = '0.001'  }
    'sims1600' { $games = 60; $lr = '0.001'; $sims = 1600 }
    default { Write-Host "unknown arm $Arm"; exit 2 }
}

Clear-Knobs
$env:CHESS_PPO_AWR_BETA = '0.5'
$env:CHESS_PPO_AWR_BETA_START = '1000000'
$env:CHESS_PPO_AWR_ANNEAL_EPISODES = "$games"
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

Note ("=== T18 arm {0} (games={1} sims={2} lr={3}) start {4} ===" -f $Arm, $games, $sims, $lr, (Get-Date -Format o))
$work = 'weights/_t18_' + $Arm
foreach ($suf in '_actor', '_critic') { Copy-Item ($Base + $suf) ($work + $suf) -Force }

$common = @("--games=$games", "--sims=$sims", '--moves=60', '--opening=8',
            '--seed=20261218', "--load=$work", "--save=$work", '--opponents=mixed',
            '--mcts-share=0', '--ab-max-depth=4', '--ab-min-depth=4',
            '--backbone=mlp', "--lr=$lr", "--snapshot=$work", '--snapshot-share=0.3', '--quiet')

$sw = [System.Diagnostics.Stopwatch]::StartNew()
$toolOut = & .\train_ppo.exe @common 2>&1
Note ("    train wall={0:N1}min exit={1}" -f $sw.Elapsed.TotalMinutes, $LASTEXITCODE)
$toolOut | Out-File -FilePath $log -Append -Encoding utf8
($toolOut | Select-String -Pattern 'AWR/BC' | Select-Object -Last 1) | ForEach-Object { Write-Host $_.Line.Trim() }
Clear-Knobs
$a4 = Eval-Ab $Arm $work 4
$a3 = Eval-Ab $Arm $work 3
Note ("ARM {0}: ab-4 {1} | ab-3 {2}   (untrained baseline: 2/18/4 = 16.7% / 4/11/9 = 35.4%)" -f $Arm, $a4, $a3)
