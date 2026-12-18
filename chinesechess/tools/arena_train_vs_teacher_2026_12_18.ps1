# 2026-12-18  "Can RL training push the agent PAST its SFT teacher?"
#
# The SFT teacher is ab-agent-4. Two screening questions:
#   (1) self-play (opponent = itself)        -> arena_teacher_gap_2026_12_18.ps1
#   (2) training against the TEACHER itself  -> this script
# Why (2) is the more direct attack: the RL gradient has to point at "beat ab-4". Self-play
# only points at "beat my current self", and the anchor MCTS-800 is much weaker than ab-4.
#
# Tool: train_ppo (the headless long-running trainer). It can hold THREE kinds of opponent:
#   --opponents=mixed --mcts-share=0 --ab-max-depth=4   -> AB depths 1..4 (teacher included)
#   --snapshot=<prefix> --snapshot-share=0.3            -> a FROZEN copy of the starting
#       weights = "past self" (the standard anti-forgetting opponent; the strongest anchor
#       that gets stronger with you)
# NOTE: `train_ppo` builds the agent itself, so the Tjong knobs reach it through the same
# env vars as everywhere else (applyTjongTrainingEnv is called there since this commit).
#
# Protocol per arm: copy the base checkpoint -> K games of mixed training -> eval vs ab-4
# and ab-3 with the SAME seed/opening pair as the "before" row.
# NOTE: ASCII-ONLY on purpose (PS 5.1 reads BOM-less UTF-8 as ANSI).
param(
    [string]$Base = 'weights/_temp_train_ppomcts_mlp_cot',
    [int]$Games = 16,
    [int]$Sims = 400,
    [int]$Moves = 60,
    [int]$Opening = 8,
    [double]$SnapshotShare = 0.3,
    [int]$EvalGames = 8,
    [int]$EvalSims = 1600,
    # -Pfsp: let the opponent pool weights adapt to the WIN RATE per bucket
    #   w_i ~ (1 - scoreRate_i)^eta (eta=2) + per-bucket floor 0.05 + Laplacian prior
    #   (see src/rl/mixed_opponents.hpp pfspWeights). This is the "YOLO-style rare-data
    #   resampling" the user asked for: buckets that are rarely beaten get upsampled,
    #   buckets we already crush get downweighted, and a floor keeps any bucket from
    #   starving. NOTE: it is OFF by default, so the earlier screen (7.4) used UNIFORM sampling.
    [switch]$Pfsp,
    [double]$PfspEta = 2.0,
    [double]$PfspMinShare = 0.05,
    [int]$PfspRefresh = 1,
    [string]$Tag = 'train_vs_teacher'
)
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP ($Tag + '_2026_12_18.log')
Set-Location $bin
"=== train-vs-teacher start $(Get-Date -Format o) pfsp=$Pfsp tag=$Tag ===" |
    Out-File -FilePath $log -Append -Encoding utf8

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
function Eval-Ab([string]$tag, [string]$prefix, [int]$depth) {
    $toolOut = & .\bench_agent_arena.exe --mode=match --a=ppo --b=ab "--depth=$depth" `
        "--games=$EvalGames" "--sims-a=$EvalSims" '--sims-b=1' '--plies=200' `
        '--opening=4' '--seed=20261218' '--paired-openings' '--backbone-ppo-a=mlp' `
        "--load-a=$prefix" '--hand-blend-ppo-a=1.0' '--cot-ppo-a=2' 2>&1
    $verdict = ($toolOut | Select-String -Pattern 'VERDICT' | Select-Object -Last 1)
    $line = if ($null -ne $verdict) { $verdict.Line.Trim() } else { '(no VERDICT line)' }
    Note ("    eval[{0}] vs ab-{1}: {2}" -f $tag, $depth, $line)
    $toolOut | Out-File -FilePath $log -Append -Encoding utf8
    return ([regex]::Match($line, '\d+/\d+/\d+')).Value
}

Clear-Knobs
Note "--- baseline (untouched checkpoint) ---"
$b4 = Eval-Ab 'before' $Base 4
$b3 = Eval-Ab 'before' $Base 3
Note ("baseline: ab-4 {0} | ab-3 {1}" -f $b4, $b3)

$arms = @(
    @{ name = 'base';       env = @{} },
    @{ name = 'awr';        env = @{ CHESS_PPO_AWR_BETA = '0.5' } },
    @{ name = 'reward';     env = @{ CHESS_PPO_DRAW_DENSE = '0.30'; CHESS_PPO_FAN_BACK = '0.15' } },
    @{ name = 'all';        env = @{ CHESS_PPO_AWR_BETA = '0.5'; CHESS_PPO_AWR_BETA_START = '1000000';
                                     CHESS_PPO_AWR_ANNEAL_EPISODES = "$Games";
                                     CHESS_PPO_DRAW_DENSE = '0.30'; CHESS_PPO_FAN_BACK = '0.15';
                                     CHESS_PPO_AUX_OPP = '0.5'; CHESS_PPO_AUX_EVAL = '0.25';
                                     CHESS_PPO_AUX_DANGER = '0.25' } }
)

foreach ($arm in $arms) {
    Clear-Knobs
    foreach ($k in $arm.env.Keys) { Set-Item -Path ("Env:" + $k) -Value $arm.env[$k] }
    $work = 'weights/_vt_' + $arm.name
    foreach ($suf in '_actor', '_critic') { Copy-Item ($Base + $suf) ($work + $suf) -Force }
    $common = @("--games=$Games", "--sims=$Sims", "--moves=$Moves", "--opening=$Opening",
                '--seed=20261218', "--load=$work", "--save=$work", '--opponents=mixed',
                '--mcts-share=0', '--ab-max-depth=4', '--backbone=mlp', '--quiet')
    if ($SnapshotShare -gt 0) {
        $common += @("--snapshot=$work", "--snapshot-share=$SnapshotShare")
    }
    if ($Pfsp) {
        $common += @('--pfsp=1', "--pfsp-eta=$PfspEta", "--pfsp-min-share=$PfspMinShare",
                     "--pfsp-refresh=$PfspRefresh")
    }
    Note ("--- arm {0}: {1} games vs AB(1..4) @ {2} sims, snapshot share {3} ---" -f `
          $arm.name, $Games, $Sims, $SnapshotShare)
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $toolOut = & .\train_ppo.exe @common 2>&1
    Note ("    train wall={0:N1}min exit={1}" -f $sw.Elapsed.TotalMinutes, $LASTEXITCODE)
    $toolOut | Out-File -FilePath $log -Append -Encoding utf8
    Clear-Knobs
    $a4 = Eval-Ab $arm.name $work 4
    $a3 = Eval-Ab $arm.name $work 3
    Note ("ARM {0}: ab-4 {1} (before {2}) | ab-3 {3} (before {4})" -f `
          $arm.name, $a4, $b4, $a3, $b3)
}

Clear-Knobs
Note "=== done $(Get-Date -Format o) ==="
