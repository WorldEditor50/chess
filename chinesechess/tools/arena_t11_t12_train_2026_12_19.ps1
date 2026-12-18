# 2026-12-19  T11 + T12: opponent pool only the strongest bucket + bigger train/eval counts
#
# T11: ab-agent pool restricted to the TEACHER's own depth (`--ab-min-depth=4`)
#      vs the old pool (depths 1..4, 75% weak buckets).
#      Motivation (docs 7.4): the mixed pool pulled the policy toward beating weak buckets
#      (ab-3 31.2% -> 50..62.5%) while the TEACHER ab-4 got WORSE (37.5% -> 6.2..12.5%).
# T12: bigger counts: 60 training games (was 16) and 24 eval games (was 8) -- the old
#      readings had CI +-25pp and the PFSP weights had not converged.
#
# Tool: train_ppo --opponents=mixed --mcts-share=0 --ab-max-depth=4 --ab-min-depth=N
#       --snapshot=<work> --snapshot-share=0.3
#       (+ --pfsp=1 when -Pfsp)
# Arms (knobs as in docs 7.6 `all`):
#   p14_all : pool 1..4, all Tjong knobs (AWR anneal + reward + 3 old aux heads)
#   d4_all  : pool = depth 4 ONLY, same knobs
#   d4_base : pool = depth 4 ONLY, OLD mouth (no knobs)   <- isolates the pool effect
param(
    [string]$Arm = 'd4_all',
    [string]$Base = 'weights/_temp_train_ppomcts_mlp_cot',
    [int]$Games = 60,
    [int]$Sims = 400,
    [int]$Moves = 60,
    [int]$Opening = 8,
    [double]$SnapshotShare = 0.3,
    [int]$EvalGames = 24,
    [int]$EvalSims = 1600,
    [switch]$Pfsp
)
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP ("t11_" + $Arm + ".log")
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

$minDepth = 1
switch ($Arm) {
    'p14_all' { $minDepth = 1 }
    'd4_all'  { $minDepth = 4 }
    'd4_base' { $minDepth = 4 }
    default   { Write-Host "unknown arm $Arm"; exit 2 }
}
Clear-Knobs
if ($Arm -ne 'd4_base') {
    # the `all` knob set of docs 7.6
    $env:CHESS_PPO_AWR_BETA = '0.5'
    $env:CHESS_PPO_AWR_BETA_START = '1000000'
    $env:CHESS_PPO_AWR_ANNEAL_EPISODES = "$Games"
    $env:CHESS_PPO_DRAW_DENSE = '0.30'
    $env:CHESS_PPO_FAN_BACK = '0.15'
    $env:CHESS_PPO_AUX_OPP = '0.5'
    $env:CHESS_PPO_AUX_EVAL = '0.25'
    $env:CHESS_PPO_AUX_DANGER = '0.25'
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

Note ("=== T11/T12 arm {0} (minDepth={1} games={2} evalGames={3} pfsp={4}) start {5} ===" -f `
      $Arm, $minDepth, $Games, $EvalGames, $Pfsp, (Get-Date -Format o))
$work = 'weights/_t11_' + $Arm
foreach ($suf in '_actor', '_critic') { Copy-Item ($Base + $suf) ($work + $suf) -Force }
$sp = 'weights/_t11_sp_' + $Arm

$common = @("--games=$Games", "--sims=$Sims", "--moves=$Moves", "--opening=$Opening",
            '--seed=20261218', "--load=$work", "--save=$work", '--opponents=mixed',
            '--mcts-share=0', '--ab-max-depth=4', "--ab-min-depth=$minDepth",
            '--backbone=mlp', '--quiet')
if ($SnapshotShare -gt 0) { $common += @("--snapshot=$work", "--snapshot-share=$SnapshotShare") }
if ($Pfsp) { $common += @('--pfsp=1', '--pfsp-eta=2', '--pfsp-min-share=0.05', '--pfsp-refresh=1') }

$sw = [System.Diagnostics.Stopwatch]::StartNew()
$toolOut = & .\train_ppo.exe @common 2>&1
Note ("    train wall={0:N1}min exit={1}" -f $sw.Elapsed.TotalMinutes, $LASTEXITCODE)
$toolOut | Out-File -FilePath $log -Append -Encoding utf8
Clear-Knobs
$a4 = Eval-Ab $Arm $work 4
$a3 = Eval-Ab $Arm $work 3
Note ("ARM {0}: ab-4 {1} | ab-3 {2}   (baseline: 2/4/2 = 37.5% / 1/4/3 = 31.2%)" -f $Arm, $a4, $a3)
