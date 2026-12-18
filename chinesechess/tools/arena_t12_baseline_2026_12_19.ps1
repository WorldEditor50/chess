# 2026-12-19  T12 control: the UNTRAINED baseline at the SAME 24-game eval protocol
#             that arena_t11_t12_train_2026_12_19.ps1 uses.
#
# Why: the old baseline reading (37.5% vs ab-4, 31.2% vs ab-3) came from 8 eval games
#      (CI +-25pp). The T11 arms were then evaluated with 24 games. Comparing a 12.5%
#      reading against a 37.5% reading taken with a different protocol is not a delta.
#      This script measures the base checkpoint itself with the EXACT Eval-Ab of the
#      train script (24 games, sims-a=1600, paired openings, seed 20261218).
param(
    [string]$Base = 'weights/_temp_train_ppomcts_mlp_cot',
    [int]$EvalGames = 24,
    [int]$EvalSims = 1600
)
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP 't12_baseline.log'
Set-Location $bin

$envNames = 'CHESS_PPO_AWR_BETA','CHESS_PPO_AWR_CLIP','CHESS_PPO_AWR_BETA_START',
    'CHESS_PPO_AWR_ANNEAL_EPISODES','CHESS_PPO_AWR_CRITIC','CHESS_PPO_DRAW_DENSE',
    'CHESS_PPO_FAN_BACK','CHESS_PPO_AUX_OPP','CHESS_PPO_AUX_EVAL','CHESS_PPO_AUX_DANGER',
    'CHESS_PPO_AUX_TERMEVAL','CHESS_PPO_AUX_TACTICS','CHESS_PPO_AUX_END',
    'CHESS_PPO_AUX_ANNEAL_EPISODES','CHESS_PPO_RESIDUAL_EVAL'
foreach ($n in $envNames) { Remove-Item ("Env:" + $n) -ErrorAction SilentlyContinue }

function Note([string]$s) {
    $s | Out-File -FilePath $log -Append -Encoding utf8
    Write-Host $s
}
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

Note ("=== T12 baseline control (untrained, games={0} sims={1}) start {2} ===" -f `
      $EvalGames, $EvalSims, (Get-Date -Format o))
$a4 = Eval-Ab 'base' $Base 4
$a3 = Eval-Ab 'base' $Base 3
Note ("BASELINE(untrained, 24 games): ab-4 {0} | ab-3 {1}" -f $a4, $a3)
