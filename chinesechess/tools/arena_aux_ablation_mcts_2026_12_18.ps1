# 2026-12-18  ABLATION: do the AUXILIARY HEADS by themselves change the win rate?
#
# User's question (translated): "so far, can the auxiliary heads raise the agent's win rate?"
# The problem with everything measured so far: the `all` arm of the teacher-gap screen had
# AWR annealing + reward densification + all three aux heads TOGETHER, so nothing isolated
# the aux heads. This script isolates them, one head at a time.
#
# Protocol = EXACTLY the one of arena_tjong_ab_2026_12_18.ps1 (bench_vs_mcts, --train=12,
# pairs=6, MCTS-800 anchor, seed 20261218), so the numbers line up directly with the arms
# already measured:
#     base   (old mouth)              : 91.7% -> 41.7%   (delta -50.0 pp)
#     reward (draw-dense + fan-back)  : 81.8% -> 54.5%   (delta -27.3 pp)
#
# Arms here (aux heads ONLY, no AWR, no reward knobs):
#     aux_opp    CHESS_PPO_AUX_OPP=0.5
#     aux_eval   CHESS_PPO_AUX_EVAL=0.25
#     aux_danger CHESS_PPO_AUX_DANGER=0.25
#     aux_all    all three
#
# NOTE: ASCII-ONLY on purpose (PS 5.1 reads BOM-less UTF-8 as ANSI).
param([string]$Tag = 'mcts')
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP 'aux_ablation_mcts_2026_12_18.log'
Set-Location $bin
"=== aux ablation (MCTS-800 protocol) start $(Get-Date -Format o) ===" |
    Out-File -FilePath $log -Append -Encoding utf8

$envNames = 'CHESS_PPO_AWR_BETA','CHESS_PPO_AWR_CLIP','CHESS_PPO_AWR_BETA_START', `
    'CHESS_PPO_AWR_ANNEAL_EPISODES','CHESS_PPO_DRAW_DENSE','CHESS_PPO_FAN_BACK', `
    'CHESS_PPO_AUX_OPP','CHESS_PPO_AUX_EVAL','CHESS_PPO_AUX_DANGER'

$arms = @(
    @{ n = 'aux_opp';    e = @{ CHESS_PPO_AUX_OPP = '0.5' } },
    @{ n = 'aux_eval';   e = @{ CHESS_PPO_AUX_EVAL = '0.25' } },
    @{ n = 'aux_danger'; e = @{ CHESS_PPO_AUX_DANGER = '0.25' } },
    @{ n = 'aux_all';    e = @{ CHESS_PPO_AUX_OPP = '0.5'; CHESS_PPO_AUX_EVAL = '0.25';
                                CHESS_PPO_AUX_DANGER = '0.25' } }
)

foreach ($arm in $arms) {
    foreach ($n in $envNames) { Remove-Item ("Env:" + $n) -ErrorAction SilentlyContinue }
    foreach ($k in $arm.e.Keys) { Set-Item -Path ("Env:" + $k) -Value $arm.e[$k] }
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $toolOut = & .\bench_vs_mcts.exe --load=weights/_temp_train_ppomcts_mlp_cot `
        '--pairs=6' '--moves=60' '--mcts-sims=800' '--ppo-sims=1600' '--train=12' `
        '--train-sims=800' '--train-moves=60' '--seed=20261218' 2>&1
    "--- arm $($arm.n) wall=$([math]::Round($sw.Elapsed.TotalMinutes,1))min exit=$LASTEXITCODE ---" |
        Out-File -FilePath $log -Append -Encoding utf8
    $toolOut | Out-File -FilePath $log -Append -Encoding utf8
    $delta = ($toolOut | Select-String -Pattern '-> ' | Select-Object -Last 1)
    if ($null -ne $delta) { $delta.Line | Out-File -FilePath $log -Append -Encoding utf8 }
}
foreach ($n in $envNames) { Remove-Item ("Env:" + $n) -ErrorAction SilentlyContinue }
"=== done $(Get-Date -Format o) ===" | Out-File -FilePath $log -Append -Encoding utf8
