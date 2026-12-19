# 2026-12-19  T26: where does the prior damage start, and which lever causes it?
#
# Context (docs 10.10): the move-agreement probe (bench_policy_agreement --backbone=mlp,
# 200 fixed positions, 80 sims, reference = ABAgent depth 4) is ~10x more sensitive than a
# 24-game W/L reading and shows that TRAINING DESTROYS THE SFT PRIOR:
#     untrained 22.0% +- 2.9  ->  59 updates 20.0%  ->  299 updates 10.5%
#     -> 590 updates 2.5%  -> 1770 updates 5.0%        (random level 3.5%)
# The 24-game readings (10.4..16.7% vs ab-4) could NOT see this.
#
# Arms (all: AGENT=mlp, --opponents=mixed --mcts-share=1 --ab-max-depth=0 = MCTS anchor only,
#       --games=20 --sims=400 --moves=60 --opening=6 --seed=20261218):
#   g5      : 5 games,  AWR beta=0.5, lr=1e-3         (where does damage start?)
#   g20     : 20 games, AWR beta=0.5, lr=1e-3
#   g20lr4  : 20 games, AWR beta=0.5, lr=1e-4         (is it the step size?)
#   g20cf   : 20 games, AWR beta=0.5, critic FROZEN   (is it the critic?)
#   g20ppo  : 20 games, NO AWR (= online PPO mouth)   (is it AWR itself?)
#   g20b2   : 20 games, AWR beta=2.0 (softer weights) (is it beta?)
param(
    [string]$Arm = 'g5',
    [string]$Base = 'weights/_temp_train_ppomcts_mlp_cot',
    [int]$Games = 20,
    [int]$Sims = 400
)
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP ("t26_" + $Arm + ".log")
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

$lr = '0.001'
$games = $Games
$beta = '0.5'
$critic = $null
switch ($Arm) {
    'g5'     { $games = 5;  $beta = '0.5' }
    'g20'    { $games = 20; $beta = '0.5' }
    'g20lr4' { $games = 20; $beta = '0.5'; $lr = '0.0001' }
    'g20cf'  { $games = 20; $beta = '0.5'; $critic = '0' }
    'g20ppo' { $games = 20; $beta = '' }
    'g20b2'  { $games = 20; $beta = '2.0' }
    default  { Write-Host "unknown arm $Arm"; exit 2 }
}
if ($beta -ne '') { $env:CHESS_PPO_AWR_BETA = $beta }
if ($null -ne $critic) { $env:CHESS_PPO_AWR_CRITIC = $critic }

$work = 'weights/_t26_' + $Arm
foreach ($suf in '_actor', '_critic') { Copy-Item ($Base + $suf) ($work + $suf) -Force }

$sw = [System.Diagnostics.Stopwatch]::StartNew()
$toolOut = & .\train_ppo.exe "--games=$games" "--sims=$Sims" '--moves=60' '--opening=6' `
    '--seed=20261218' "--load=$work" "--save=$work" '--opponents=mixed' '--mcts-share=1' `
    '--ab-max-depth=0' '--backbone=mlp' "--lr=$lr" '--quiet' 2>&1
$trainMin = [math]::Round($sw.Elapsed.TotalMinutes, 2)
$steps = ($toolOut | Select-String -Pattern 'AWR/BC' | Select-Object -Last 1)
$stepTxt = if ($steps) { ($steps.Line -replace '^.*\+ (\d+) 步.*$', '$1') } else { '?' }
foreach ($n in $envNames) { Remove-Item ("Env:" + $n) -ErrorAction SilentlyContinue }

$probe = & .\bench_policy_agreement.exe --backbone=mlp "--load=$work" --positions=200 --sims=80 --depth=4 2>&1
$full = ($probe | Select-String -Pattern '完整着法一致率' | Select-Object -First 1).Line.Trim()
$first = ($probe | Select-String -Pattern '起点一致率' | Select-Object -First 1).Line.Trim()
Note ("ARM {0,-8} games={1} lr={2} beta={3} critic={4} | train {5}min {6} 步 | {7} | {8}" -f `
      $Arm, $games, $lr, $beta, $(if ($null -eq $critic) { 'train' } else { 'frozen' }), `
      $trainMin, $stepTxt, $full, $first)
