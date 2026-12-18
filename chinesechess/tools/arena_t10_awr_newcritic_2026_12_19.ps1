# 2026-12-19  T10: re-measure AWR with the **new** mouth (critic is trained now).
#
# Protocol is EXACTLY the one of arena_tjong_ab_2026_12_18.ps1 (bench_vs_mcts, --train=12,
# pairs=6, MCTS-800 anchor, seed 20261218) so the numbers line up with the old readings
# (which were taken while AWR left the critic FROZEN, see docs 7.1 / 7.5):
#     base   (old mouth)              : 91.7% -> 41.7%  (delta -50.0 pp)
#     reward (draw-dense + fan-back)  : 81.8% -> 54.5%  (delta -27.3 pp)
#     awr    (beta 0.5, critic FROZEN): 83.3% -> 81.8%  (delta  -1.5 pp)
#     both   (awr + reward, FROZEN)   : 81.8% -> 81.8%  (delta  +0.0 pp)
#
# Arms here (critic training ON = the new default since 7.5):
#     awr2  : CHESS_PPO_AWR_BETA=0.5
#     both2 : CHESS_PPO_AWR_BETA=0.5 + CHESS_PPO_DRAW_DENSE=0.30 + CHESS_PPO_FAN_BACK=0.15
#     awr0c : CHESS_PPO_AWR_BETA=0.5 + CHESS_PPO_AWR_CRITIC=0   (old frozen-critic mouth, control)
param([string]$Arm = 'awr2')
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP ("t10_" + $Arm + ".log")
Set-Location $bin

$envNames = 'CHESS_PPO_AWR_BETA','CHESS_PPO_AWR_CLIP','CHESS_PPO_AWR_BETA_START',
    'CHESS_PPO_AWR_ANNEAL_EPISODES','CHESS_PPO_AWR_CRITIC','CHESS_PPO_DRAW_DENSE',
    'CHESS_PPO_FAN_BACK','CHESS_PPO_AUX_OPP','CHESS_PPO_AUX_EVAL','CHESS_PPO_AUX_DANGER',
    'CHESS_PPO_AUX_TERMEVAL','CHESS_PPO_AUX_TACTICS','CHESS_PPO_AUX_END',
    'CHESS_PPO_AUX_ANNEAL_EPISODES','CHESS_PPO_RESIDUAL_EVAL'
foreach ($n in $envNames) { Remove-Item ("Env:" + $n) -ErrorAction SilentlyContinue }

switch ($Arm) {
    'awr2'  { $env:CHESS_PPO_AWR_BETA = '0.5' }
    'both2' { $env:CHESS_PPO_AWR_BETA = '0.5'; $env:CHESS_PPO_DRAW_DENSE = '0.30';
              $env:CHESS_PPO_FAN_BACK = '0.15' }
    'awr0c' { $env:CHESS_PPO_AWR_BETA = '0.5'; $env:CHESS_PPO_AWR_CRITIC = '0' }
    default { Write-Host "unknown arm $Arm"; exit 2 }
}

"=== T10 arm $Arm start $(Get-Date -Format o) ===" | Out-File -FilePath $log -Append -Encoding utf8
$sw = [System.Diagnostics.Stopwatch]::StartNew()
$toolOut = & .\bench_vs_mcts.exe --load=weights/_temp_train_ppomcts_mlp_cot `
    '--pairs=6' '--moves=60' '--mcts-sims=800' '--ppo-sims=1600' '--train=12' `
    '--train-sims=800' '--train-moves=60' '--seed=20261218' 2>&1
"arm=$Arm wall=$([math]::Round($sw.Elapsed.TotalMinutes,1))min exit=$LASTEXITCODE" |
    Out-File -FilePath $log -Append -Encoding utf8
$toolOut | Out-File -FilePath $log -Append -Encoding utf8
($toolOut | Select-String -Pattern '-> ' | Select-Object -Last 1) | ForEach-Object {
    $_.Line | Out-File -FilePath $log -Append -Encoding utf8
    Write-Host ("ARM {0}: {1}" -f $Arm, $_.Line.Trim())
}
foreach ($n in $envNames) { Remove-Item ("Env:" + $n) -ErrorAction SilentlyContinue }
