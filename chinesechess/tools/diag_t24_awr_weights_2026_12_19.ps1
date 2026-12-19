# 2026-12-19  T24 diagnosis: does the AWR weight collapse towards 1.0 when the critic is
#             trained?  Reads the new `AWR 权重:` line (ppo.awrLast*).
#
# Mechanism under test (docs §10.9):
#     w = exp(clamp((G - V)/beta))  -- if the critic fits G, |G - V| -> 0 => w -> 1.0
#     => AWR degenerates into UNWEIGHTED BC on the agent's own self-play data.
# Prediction: with the critic trained (default) the last batch shows small |G-V| and a narrow
#     weight range; with CHESS_PPO_AWR_CRITIC=0 (frozen) |G-V| stays large and the range wide.
#
# Arms (same training shape as bench_vs_mcts --train: 20 games vs MCTS-800, beta 0.5):
#   critic_on  : default (awrTrainCritic = true)
#   critic_off : CHESS_PPO_AWR_CRITIC=0 (frozen critic)
#   ref_on     : default + CHESS_PPO_AWR_ADV_BASELINE=0.01 (EMA baseline, critic STILL trained)
param(
    [string]$Arm = 'critic_on',
    [string]$Base = 'weights/_temp_train_ppomcts_mlp_cot',
    [int]$Games = 20
)
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP ("t24d_" + $Arm + ".log")
Set-Location $bin

$envNames = 'CHESS_PPO_AWR_BETA','CHESS_PPO_AWR_CLIP','CHESS_PPO_AWR_BETA_START',
    'CHESS_PPO_AWR_ANNEAL_EPISODES','CHESS_PPO_AWR_CRITIC','CHESS_PPO_AWR_ADV_BASELINE',
    'CHESS_PPO_DRAW_DENSE','CHESS_PPO_FAN_BACK','CHESS_PPO_AUX_OPP','CHESS_PPO_AUX_EVAL',
    'CHESS_PPO_AUX_DANGER','CHESS_PPO_AUX_TERMEVAL','CHESS_PPO_AUX_TACTICS','CHESS_PPO_AUX_END',
    'CHESS_PPO_AUX_ANNEAL_EPISODES','CHESS_PPO_RESIDUAL_EVAL'
foreach ($n in $envNames) { Remove-Item ("Env:" + $n) -ErrorAction SilentlyContinue }
$env:CHESS_PPO_AWR_BETA = '0.5'
switch ($Arm) {
    'critic_on'  { }
    'critic_off' { $env:CHESS_PPO_AWR_CRITIC = '0' }
    'ref_on'     { $env:CHESS_PPO_AWR_ADV_BASELINE = '0.01' }
    default      { Write-Host "unknown arm $Arm"; exit 2 }
}

$work = 'weights/_t24d_' + $Arm
foreach ($suf in '_actor', '_critic') { Copy-Item ($Base + $suf) ($work + $suf) -Force }
$sw = [System.Diagnostics.Stopwatch]::StartNew()
$toolOut = & .\train_ppo.exe "--games=$Games" '--sims=800' '--moves=60' '--opening=6' `
    '--seed=20261218' "--load=$work" "--save=$work" '--opponents=mixed' '--mcts-share=1' `
    '--ab-max-depth=0' '--backbone=mlp' '--quiet' 2>&1
$wall = $sw.Elapsed.TotalMinutes
"=== T24 diagnosis arm=$Arm games=$Games wall=$([math]::Round($wall,1))min exit=$LASTEXITCODE ===" |
    Out-File -FilePath $log -Append -Encoding utf8
$toolOut | Out-File -FilePath $log -Append -Encoding utf8
$toolOut | Select-String -Pattern 'AWR' | ForEach-Object { Write-Host ("[{0}] {1}" -f $Arm, $_.Line.Trim()) }
foreach ($n in $envNames) { Remove-Item ("Env:" + $n) -ErrorAction SilentlyContinue }
