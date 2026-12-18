# 2026-12-18  Can SELF-PLAY push the agent PAST its SFT teacher?
#
# The SFT teacher is ab-agent-4 (depth 4). Question: after N games of RL self-play
# (--a=ppo --b=ppo, no external opponent), does the agent move UP or DOWN against ab-4?
#
# Why this needed its own screen: the first screen (arena_tjong_ab) trains against the
# fixed anchor MCTS-800, and its `base` arm showed plain PPO **destroying** the checkpoint
# (91.7% -> 41.7% vs MCTS-800 in 12 training games). Self-play (opponent = itself) is a
# different regime, and the teacher gap is the number the user asked about.
#
# Protocol (identical for every arm):
#   stage A  baseline eval of the untouched checkpoint     -> the "before" row
#   stage B  N games of self-play with arm knobs; keep the A side's weights
#   stage C  eval again (same seed / same pair of openings) -> the "after" row
# Opponents: ab-4 (the teacher, depth 4) and ab-3 (depth 3, cheap resolution check).
# PPO budget on the ab evals: 1600 sims/move (the GUI budget), ab depth as given.
#
# NOTE: ASCII-ONLY on purpose (PS 5.1 reads BOM-less UTF-8 as ANSI).
param(
    [string]$Base = 'weights/_temp_train_ppomcts_mlp_cot',
    [int]$Games = 8,             # self-play games (each side plays this many)
    [int]$SpSims = 400,          # self-play sims per move
    [int]$SpPlies = 80,
    [int]$EvalGames = 8,
    [int]$EvalSims = 1600
)
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP 'teacher_gap_2026_12_18.log'
Set-Location $bin
# -Append: a re-run must never truncate the raw log of an earlier run
"=== teacher-gap screen run start $(Get-Date -Format o) ===" | Out-File -FilePath $log -Append -Encoding utf8

$envNames = 'CHESS_PPO_AWR_BETA','CHESS_PPO_AWR_CLIP','CHESS_PPO_AWR_BETA_START', `
    'CHESS_PPO_AWR_ANNEAL_EPISODES','CHESS_PPO_DRAW_DENSE','CHESS_PPO_FAN_BACK', `
    'CHESS_PPO_AUX_OPP','CHESS_PPO_AUX_EVAL','CHESS_PPO_AUX_DANGER'

function Clear-Knobs {
    foreach ($n in $envNames) { Remove-Item ("Env:" + $n) -ErrorAction SilentlyContinue }
}

function Note([string]$s) {
    $s | Out-File -FilePath $log -Append -Encoding utf8
    Write-Host $s
}

# eval one checkpoint against ab-depth D; returns the score line
function Eval-Ab([string]$tag, [string]$prefix, [int]$depth) {
    $toolOut = & .\bench_agent_arena.exe --mode=match --a=ppo --b=ab "--depth=$depth" `
        "--games=$EvalGames" "--sims-a=$EvalSims" '--sims-b=1' '--plies=200' `
        '--opening=4' '--seed=20261218' '--paired-openings' '--backbone-ppo-a=mlp' `
        "--load-a=$prefix" '--hand-blend-ppo-a=1.0' '--cot-ppo-a=2' 2>&1
    $verdict = ($toolOut | Select-String -Pattern 'VERDICT' | Select-Object -Last 1)
    $line = if ($null -ne $verdict) { $verdict.Line.Trim() } else { '(no VERDICT line)' }
    Note ("    eval[{0}] vs ab-{1}: {2}" -f $tag, $depth, $line)
    $toolOut | Out-File -FilePath $log -Append -Encoding utf8
    return $line
}

function Scores-Of([string]$verdictLine) {
    # the VERDICT line carries the score triple as " W/L/D " digits (ASCII, safe to regex)
    $m = [regex]::Match($verdictLine, '\d+/\d+/\d+')
    return $m.Value
}

# ---------------------------------------------------------------- stage A: baseline
Clear-Knobs
Note "--- baseline (untouched checkpoint) ---"
$b4 = Eval-Ab 'before' $Base 4
$b3 = Eval-Ab 'before' $Base 3
Note ("baseline: ab-4 {0} | ab-3 {1}" -f (Scores-Of $b4), (Scores-Of $b3))

# ---------------------------------------------------------------- arms
$arms = @(
    @{ name = 'base';        env = @{} },
    @{ name = 'awr';         env = @{ CHESS_PPO_AWR_BETA = '0.5' } },
    @{ name = 'awr_reward';  env = @{ CHESS_PPO_AWR_BETA = '0.5'; CHESS_PPO_DRAW_DENSE = '0.30'; CHESS_PPO_FAN_BACK = '0.15' } },
    @{ name = 'anneal';      env = @{ CHESS_PPO_AWR_BETA = '0.5'; CHESS_PPO_AWR_BETA_START = '1000000';
                                      CHESS_PPO_AWR_ANNEAL_EPISODES = "$Games" } },
    @{ name = 'all';         env = @{ CHESS_PPO_AWR_BETA = '0.5'; CHESS_PPO_AWR_BETA_START = '1000000';
                                      CHESS_PPO_AWR_ANNEAL_EPISODES = "$Games";
                                      CHESS_PPO_DRAW_DENSE = '0.30'; CHESS_PPO_FAN_BACK = '0.15';
                                      CHESS_PPO_AUX_OPP = '0.5'; CHESS_PPO_AUX_EVAL = '0.25';
                                      CHESS_PPO_AUX_DANGER = '0.25' } }
)

foreach ($arm in $arms) {
    Clear-Knobs
    foreach ($k in $arm.env.Keys) { Set-Item -Path ("Env:" + $k) -Value $arm.env[$k] }
    $work = 'weights/_tg_' + $arm.name
    foreach ($suf in '_actor', '_critic') { Copy-Item ($Base + $suf) ($work + $suf) -Force }
    $sp = 'weights/_tg_sp_' + $arm.name
    Note ("--- arm {0} : self-play {1} games @ {2} sims ---" -f $arm.name, $Games, $SpSims)
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $toolOut = & .\bench_agent_arena.exe --mode=train --a=ppo --b=ppo `
        "--games=$Games" "--sims=$SpSims" "--plies=$SpPlies" '--seed=20261218' `
        '--backbone-ppo-a=mlp' '--backbone-ppo-b=mlp' `
        "--load-a=$work" "--load-b=$work" "--save-prefix=$sp" 2>&1
    Note ("    self-play wall={0:N1}min exit={1}" -f $sw.Elapsed.TotalMinutes, $LASTEXITCODE)
    $toolOut | Out-File -FilePath $log -Append -Encoding utf8
    # keep the A side's weights as the new working checkpoint
    $cand = Get-ChildItem ($sp + '_a_*_actor') -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if ($null -eq $cand) {
        Note ("    FAIL arm {0}: no {1}_a_*_actor produced" -f $arm.name, $sp)
        continue
    }
    $stem = $cand.FullName.Substring(0, $cand.FullName.Length - 6)
    foreach ($suf in '_actor', '_critic') { Copy-Item ($stem + $suf) ($work + $suf) -Force }
    Clear-Knobs
    $a4 = Eval-Ab $arm.name $work 4
    $a3 = Eval-Ab $arm.name $work 3
    Note ("ARM {0}: ab-4 {1} (before {2}) | ab-3 {3} (before {4})" -f `
        $arm.name, (Scores-Of $a4), (Scores-Of $b4), (Scores-Of $a3), (Scores-Of $b3))
}

Clear-Knobs
Note "=== done $(Get-Date -Format o) ==="
