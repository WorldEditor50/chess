# 2026-12-18  A/B screen #2 for the Tjong-style knobs (S5 aux-eval / aux-danger + S6 annealing).
#   arm 0 "base"   : no env (old mouth)
#   arm 1 "auxed"  : CHESS_PPO_AUX_EVAL=0.25 + CHESS_PPO_AUX_DANGER=0.25
#   arm 2 "anneal" : AWR beta 0.5 annealed from 1e6 over the training episodes of this run
#                    (beta -> infinity is pure supervised CE, so this IS the SFT -> RL handover)
#   arm 3 "all"    : aux-eval + aux-danger + annealed AWR + draw-densify + fan-back + aux-opp
#
# Same protocol as arena_tjong_ab_2026_12_18.ps1 (--train=12 --pairs=6 at MCTS-800), so the
# numbers of the two screens are directly comparable.
# NOTE: ASCII-ONLY on purpose (PS 5.1 reads BOM-less UTF-8 as ANSI).
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP 'tjong_ab2_2026_12_18.log'
Set-Location $bin
"=== Tjong A/B screen2 start $(Get-Date -Format o) ===" | Out-File -FilePath $log -Encoding utf8

$arms = @(
    @{ name = 'base';   env = @{} },
    @{ name = 'auxed';  env = @{ CHESS_PPO_AUX_EVAL = '0.25'; CHESS_PPO_AUX_DANGER = '0.25' } },
    @{ name = 'anneal'; env = @{ CHESS_PPO_AWR_BETA = '0.5'; CHESS_PPO_AWR_BETA_START = '1000000';
                                 CHESS_PPO_AWR_ANNEAL_EPISODES = '12' } },
    @{ name = 'all';    env = @{ CHESS_PPO_AWR_BETA = '0.5'; CHESS_PPO_AWR_BETA_START = '1000000';
                                 CHESS_PPO_AWR_ANNEAL_EPISODES = '12';
                                 CHESS_PPO_DRAW_DENSE = '0.30'; CHESS_PPO_FAN_BACK = '0.15';
                                 CHESS_PPO_AUX_OPP = '0.5'; CHESS_PPO_AUX_EVAL = '0.25';
                                 CHESS_PPO_AUX_DANGER = '0.25' } }
)

$names = 'CHESS_PPO_AWR_BETA','CHESS_PPO_AWR_CLIP','CHESS_PPO_AWR_BETA_START', `
    'CHESS_PPO_AWR_ANNEAL_EPISODES','CHESS_PPO_DRAW_DENSE','CHESS_PPO_FAN_BACK', `
    'CHESS_PPO_AUX_OPP','CHESS_PPO_AUX_EVAL','CHESS_PPO_AUX_DANGER'
foreach ($arm in $arms) {
    foreach ($n in $names) { Remove-Item ("Env:" + $n) -ErrorAction SilentlyContinue }
    foreach ($k in $arm.env.Keys) { Set-Item -Path ("Env:" + $k) -Value $arm.env[$k] }
    "--- arm $($arm.name) ---" | Out-File -FilePath $log -Append -Encoding utf8
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $toolOut = & .\bench_vs_mcts.exe --load=weights/_temp_train_ppomcts_mlp_cot `
        '--pairs=6' '--moves=60' '--mcts-sims=800' '--ppo-sims=1600' '--train=12' `
        '--train-sims=800' '--train-moves=60' '--seed=20261218' 2>&1
    "arm=$($arm.name) wall=$([math]::Round($sw.Elapsed.TotalMinutes,1))min exit=$LASTEXITCODE" |
        Out-File -FilePath $log -Append -Encoding utf8
    $toolOut | Out-File -FilePath $log -Append -Encoding utf8
}
foreach ($n in $names) { Remove-Item ("Env:" + $n) -ErrorAction SilentlyContinue }
"=== done $(Get-Date -Format o) ===" | Out-File -FilePath $log -Append -Encoding utf8
