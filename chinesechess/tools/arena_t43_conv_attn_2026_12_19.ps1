# 2026-12-19  T43: PPO + MCTS + AlphaZero + MoE + ConvResNet + spatial-attention agent
#             -- strength of the three conv checkpoints built by T41/T42.
#
# The agent under test: Backbone::ConvExperts (MoE over ConvResNetExpert experts),
# optionally with the P26 spatial-attention branch (CHESS_CONV_SPATIAL_ATTN=1, +19 params
# per expert: conv3x3 2->1 on the expert features, sigmoid mask).
#
# Checkpoints (all trained by BC from ab-4 depth-4 soft targets, 2000 positions, 8 epochs):
#   base   : weights/../../weights/ppomcts_conv_agent.dat  (the one on disk since 2026-10)
#   noattn : weights/_t41_conv_noattn  (BC from scratch, attention OFF)
#   attn   : weights/_t41_conv_attn    (BC from scratch, attention ON)   <- T15 A/B vs noattn
#   warm   : weights/_t41_conv_warm    (BC warm-started from the 2026-10 checkpoint)
#
# Agreement probe (100 positions / 80 sims / ref ab-4):
#   on-disk 24.0% +-4.3 (from-move 40.0) | noattn 27.0 / 46.0 | attn 26.0 / 44.0 | warm 26.0 / 44.0
# BC holdout KL (lower is better): noattn 2.0106 | attn 1.9910 | warm 1.9496
# Judge: 120 games vs ABAgent depth 3, sims-a=1600, hand-blend=1.0, cot=2, paired openings.
#   reference for the same protocol with the MLP checkpoint: 42.9% (26/43/51).
param(
    [string]$Arm = 'noattn',
    [int]$Games = 120
)
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP ("t43_" + $Arm + ".log")
Set-Location $bin

foreach ($n in 'CHESS_CONV_SPATIAL_ATTN','CHESS_EVAL_WEIGHTS','CHESS_PPO_HAND_BLEND','CHESS_PPO_CPUCT') {
    Remove-Item ("Env:" + $n) -ErrorAction SilentlyContinue
}
switch ($Arm) {
    'base'   { $w = '../../weights/ppomcts_conv_agent.dat' }
    'noattn' { $w = 'weights/_t41_conv_noattn' }
    'attn'   { $w = 'weights/_t41_conv_attn'; $env:CHESS_CONV_SPATIAL_ATTN = '1' }
    'warm'   { $w = 'weights/_t41_conv_warm' }
    default  { Write-Host "unknown arm $Arm"; exit 2 }
}

"=== T43 arm $Arm (conv backbone, load=$w, attention=$($env:CHESS_CONV_SPATIAL_ATTN), games=$Games) start $(Get-Date -Format o) ===" |
    Out-File -FilePath $log -Append -Encoding utf8
$sw = [System.Diagnostics.Stopwatch]::StartNew()
$toolOut = & .\bench_agent_arena.exe --mode=match --a=ppo --b=ab '--depth=3' `
    "--games=$Games" '--sims-a=1600' '--sims-b=1' '--plies=200' '--opening=4' `
    '--seed=20261218' '--paired-openings' '--backbone-ppo-a=conv' "--load-a=$w" `
    '--hand-blend-ppo-a=1.0' '--cot-ppo-a=2' 2>&1
"arm=$Arm wall=$([math]::Round($sw.Elapsed.TotalMinutes,1))min exit=$LASTEXITCODE" |
    Out-File -FilePath $log -Append -Encoding utf8
$toolOut | Out-File -FilePath $log -Append -Encoding utf8
Remove-Item Env:CHESS_CONV_SPATIAL_ATTN -ErrorAction SilentlyContinue
Write-Host ("done " + $Arm)
