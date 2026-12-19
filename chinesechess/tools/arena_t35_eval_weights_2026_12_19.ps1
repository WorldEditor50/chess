# 2026-12-19  T35: the hand-eval weights, fitted to ab-4 depth-4 root scores, judged on games.
#
# Context (docs 11.8 / 11.9):
#   * the leaf in the GUI is `evaluatePositional()` (leafHandBlend = 1.0), and that IS the
#     learnable object whose channel is actually open (the critic route is dead: rho(V,Q)=0.18);
#   * `evaluatePositional()` is a LINEAR combination of 14 features
#     (Chess::evalFeatureVector) => least squares works;
#   * fit on 2000 deep random positions (--opening=30, labels = ABAgent depth-4 root score):
#       default weights  MSE 0.102055  R2 0.3506
#       fitted  weights  MSE 0.084883  R2 0.4599   (holdout 0.095466 -> 0.084145, 1.13x)
#     NOTE the first fit attempt was garbage (R2 < 0) because `guards` == `mat_shi + mat_xiang`
#     EXACTLY (degenerate design matrix); the tool now standardizes + ridges.
#   * ⚠ bench_vs_mcts had NO --hand-blend flag, so its 40-game readings so far were taken with
#     the CLASS DEFAULT leafHandBlend=0 (**critic leaf**), not the hand eval. The flag was
#     added (default 0 = old behaviour), and every arm here passes --hand-blend=1.0.
#
# Arms (40 paired games vs MCTS-800, sims 1600/800, seed 20261218, train=0):
#   base_b1 : SFT checkpoint, hand-eval leaf, DEFAULT weights      <- the reference
#   fit_b1  : SFT checkpoint, hand-eval leaf, FITTED weights (CHESS_EVAL_WEIGHTS)
#   p90_b1  : the 90-game online-PPO checkpoint, hand-eval leaf    <- are T30's conclusions
#   d4_b1   : the 60-game in-loop-AWR checkpoint, hand-eval leaf   <-   the same under b=1?
param(
    [string]$Arm = 'base_b1',
    [int]$Pairs = 20
)
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP ("t35_" + $Arm + ".log")
Set-Location $bin

$envNames = 'CHESS_PPO_AWR_BETA','CHESS_PPO_AWR_CLIP','CHESS_PPO_AWR_BETA_START',
    'CHESS_PPO_AWR_ANNEAL_EPISODES','CHESS_PPO_AWR_CRITIC','CHESS_PPO_AWR_ADV_BASELINE',
    'CHESS_PPO_DRAW_DENSE','CHESS_PPO_FAN_BACK','CHESS_PPO_AUX_OPP','CHESS_PPO_AUX_EVAL',
    'CHESS_PPO_AUX_DANGER','CHESS_PPO_AUX_TERMEVAL','CHESS_PPO_AUX_TACTICS','CHESS_PPO_AUX_END',
    'CHESS_PPO_AUX_ANNEAL_EPISODES','CHESS_PPO_RESIDUAL_EVAL','CHESS_EVAL_WEIGHTS'
foreach ($n in $envNames) { Remove-Item ("Env:" + $n) -ErrorAction SilentlyContinue }

$FIT = '0.487242,0.288445,0.350260,0.118856,0.097318,0.082387,0.695494,-0.044365,-0.044365,0.390860,0.089456,0.002099,0.006901,-0.005020'
$w = 'weights/_temp_train_ppomcts_mlp_cot'
switch ($Arm) {
    'base_b1' { $w = 'weights/_temp_train_ppomcts_mlp_cot' }
    'fit_b1'  { $w = 'weights/_temp_train_ppomcts_mlp_cot'; $env:CHESS_EVAL_WEIGHTS = $FIT }
    'p90_b1'  { $w = 'weights/_t27_p90' }
    'd4_b1'   { $w = 'weights/_t11_d4_all' }
    default   { Write-Host "unknown arm $Arm"; exit 2 }
}

$logLine = "=== T35 arm $Arm (load=$w, pairs=$Pairs, hand-blend=1.0, env=$(if ($env:CHESS_EVAL_WEIGHTS) {'FIT'} else {'default'})) start $(Get-Date -Format o) ==="
$logLine | Out-File -FilePath $log -Append -Encoding utf8
$sw = [System.Diagnostics.Stopwatch]::StartNew()
$toolOut = & .\bench_vs_mcts.exe "--load=$w" "--pairs=$Pairs" '--moves=60' '--mcts-sims=800' `
    '--ppo-sims=1600' '--train=0' '--seed=20261218' '--hand-blend=1.0' 2>&1
"arm=$Arm wall=$([math]::Round($sw.Elapsed.TotalMinutes,1))min exit=$LASTEXITCODE" |
    Out-File -FilePath $log -Append -Encoding utf8
$toolOut | Out-File -FilePath $log -Append -Encoding utf8
foreach ($n in $envNames) { Remove-Item ("Env:" + $n) -ErrorAction SilentlyContinue }
Write-Host ("done " + $Arm)
