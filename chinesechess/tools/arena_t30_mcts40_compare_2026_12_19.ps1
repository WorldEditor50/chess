# 2026-12-19  T30: settle "does any training stage make it stronger?" with the SENSITIVE
#             game protocol (bench_vs_mcts, 40 paired games, self-check on).
#
# Why: the 24-game bench_agent_arena reading vs ab-4 sits on a floor (baseline 16.7%,
# CI +-15pp) and cannot resolve these effect sizes; the move-agreement probe is sensitive
# but dissociates from games (docs 11.4: AWR stage raised agreement 22.0 -> 24.5% yet scored
# 2.1% vs ab-4). The protocol that DID resolve a real effect today was bench_vs_mcts with
# --pairs=20 (40 games/stage) + the [self-check] gate: it measured the untrained checkpoint
# at 84.2% (32W/2D/6L of 40) vs MCTS-800, and the AWR+cricit arm at 59.4% (-24.8pp).
#
# So: run EVERY candidate checkpoint through `--pairs=20 --train=0` (stage 1 only, 40 games,
# same openings, same RNG, self-check printed) and compare against the untrained 84.2%.
# Arms:
#   base   : weights/_temp_train_ppomcts_mlp_cot   (known 84.2% = 32/2/6)
#   s20    : AWR stage, 20 games collected / 200 updates, beta=0.5, critic frozen
#   s20b2  : AWR stage, beta=2.0
#   p30    : online PPO, 30 games (AWR off)
#   d4all  : old in-loop AWR mouth, 60 games   (control: expected to be worse)
param(
    [string]$Arm = 'base',
    [int]$Pairs = 20
)
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP ("t30_" + $Arm + ".log")
Set-Location $bin

$envNames = 'CHESS_PPO_AWR_BETA','CHESS_PPO_AWR_CLIP','CHESS_PPO_AWR_BETA_START',
    'CHESS_PPO_AWR_ANNEAL_EPISODES','CHESS_PPO_AWR_CRITIC','CHESS_PPO_AWR_ADV_BASELINE',
    'CHESS_PPO_DRAW_DENSE','CHESS_PPO_FAN_BACK','CHESS_PPO_AUX_OPP','CHESS_PPO_AUX_EVAL',
    'CHESS_PPO_AUX_DANGER','CHESS_PPO_AUX_TERMEVAL','CHESS_PPO_AUX_TACTICS','CHESS_PPO_AUX_END',
    'CHESS_PPO_AUX_ANNEAL_EPISODES','CHESS_PPO_RESIDUAL_EVAL'
foreach ($n in $envNames) { Remove-Item ("Env:" + $n) -ErrorAction SilentlyContinue }

switch ($Arm) {
    'base'  { $w = 'weights/_temp_train_ppomcts_mlp_cot' }
    's20'   { $w = 'weights/_t29_s20' }
    's20b2' { $w = 'weights/_t29_s20b2' }
    's60'   { $w = 'weights/_t29_s60' }
    'p30'   { $w = 'weights/_t27_p30' }
    'p90'   { $w = 'weights/_t27_p90' }
    'd4all' { $w = 'weights/_t11_d4_all' }
    default { Write-Host "unknown arm $Arm"; exit 2 }
}

"=== T30 arm $Arm (load=$w, pairs=$Pairs = $($Pairs*2) games, train=0) start $(Get-Date -Format o) ===" |
    Out-File -FilePath $log -Append -Encoding utf8
$sw = [System.Diagnostics.Stopwatch]::StartNew()
$toolOut = & .\bench_vs_mcts.exe "--load=$w" "--pairs=$Pairs" '--moves=60' '--mcts-sims=800' `
    '--ppo-sims=1600' '--train=0' '--seed=20261218' 2>&1
"arm=$Arm wall=$([math]::Round($sw.Elapsed.TotalMinutes,1))min exit=$LASTEXITCODE" |
    Out-File -FilePath $log -Append -Encoding utf8
$toolOut | Out-File -FilePath $log -Append -Encoding utf8
$line = ($toolOut | Select-String -Pattern 'Elo|/ \d+ .*/ \d+ .*/ \d+' | ForEach-Object { $_.Line.Trim() }) -join ' ;; '
"ARM $Arm :: $line" | Out-File -FilePath $log -Append -Encoding utf8
Write-Host ("ARM {0} :: {1}" -f $Arm, $line)
