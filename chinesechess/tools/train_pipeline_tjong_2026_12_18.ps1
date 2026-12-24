# 2026-12-18  Unified training pipeline (user's wording: "SFT warmup + RL self-play + auxiliary tasks").
#
#   stage 0  seed    : copy the base checkpoint into the working prefix (resumable)
#   stage 1  SFT     : train_bc.exe, SOFT targets (multi-depth vote, depths 1..N)
#   stage 2  RL      : bench_agent_arena --mode=train --a=ppo --b=ppo  (self-play, loads+saves)
#                      [2026-12-23] -Objective ppo switches THIS stage from supervised
#                      distillation to the real PPO (clipped surrogate on the sampled action
#                      + GAE advantages). Default `distill` = the old behaviour, bit-identical.
#                      --> this stage is where the Tjong knobs live:
#                          CHESS_PPO_AWR_BETA / CHESS_PPO_DRAW_DENSE / CHESS_PPO_FAN_BACK /
#                          CHESS_PPO_AUX_OPP   (all default 0 = the old mouth)
#   stage 3  eval    : vs mcts-800 (equal sims of the GUI budget) and vs ab-2
#
# Why the stages look like this (measured facts, not taste):
#   * SFT is the only stage that uses `bcGradSparse` => the reward knobs (draw/fan) and AWR
#     do NOT apply there (BC has no rewards); it only shapes the policy prior.
#   * RL self-play is where `commitEpisode` runs => that is where AWR / draw-densify /
#     fan-backward / the opponent-decision auxiliary head all take effect.
#   * `--mode=train` used to ignore `--load-a/--load-b` (weights loaded only in match mode)
#     => "continue from the last checkpoint" was impossible; that is fixed in this same commit
#     and this script is the reason it had to be fixed.
#
# NOTE: ASCII-ONLY on purpose (PS 5.1 reads BOM-less UTF-8 as ANSI; a Chinese literal inside
#       a double-quoted string swallows the closing quote). All tool output is dumped verbatim.
#
# Typical smoke run (about 15-25 min):
#   powershell -NoProfile -File chinesechess/tools/train_pipeline_tjong_2026_12_18.ps1
# Full run:
#   ... -SftRounds=20 -RlRounds=4 -RlGames=10 -RlSims=800 -Awr=0.5 -DrawDense=0.3 -FanBack=0.15 -AuxOpp=0.5
param(
    [string]$Out      = 'weights/_tjong_mlp',
    [string]$Base     = 'weights/_temp_train_ppomcts_mlp_cot',
    [int]$SftRounds   = 4,
    [int]$SftPositions = 32,
    [int]$SftDepth    = 4,
    [int]$RlRounds    = 1,
    [int]$RlGames     = 8,
    [int]$RlSims      = 400,
    [int]$RlPlies     = 80,
    # [2026-12-19] stage 1b: AWR as its own stage (SFT -> AWR -> RL). 0 updates = skipped.
    [int]$AwrStageGames   = 20,
    [int]$AwrStageUpdates = 0,
    [double]$AwrStageBeta = 0.5,
    [double]$Awr      = 0.0,
    [double]$AwrStart = 0.0,
    [int]$AwrAnnealEpisodes = 0,
    [double]$DrawDense = 0.0,
    [double]$FanBack  = 0.0,
    [double]$AuxOpp   = 0.0,
    [double]$AuxEval  = 0.0,
    [double]$AuxDanger = 0.0,
    [int]$EvalGames   = 8,
    [int]$EvalSimsPpo = 1600,
    [int]$EvalSimsMcts = 800,
    # [2026-12-23] Stage 2 (RL self-play) policy objective.
    #   distill = supervised distillation (dL/dz = p - t on the search visit distribution).
    #             This is what the old "PPO" mouth actually did => default, bit-identical.
    #   ppo     = the REAL PPO: ratio only on the SAMPLED action (rho = p(a)/p_old(a)),
    #             advantage = GAE(V_critic), clipped surrogate min(rho*A, clip(rho)*A).
    # Stage 1 (SFT) is unchanged -- this switch only affects stage 2.
    # See chinesechess/docs/ppo_vs_distill_split_2026_12.md.
    [string]$Objective = 'distill',
    [double]$GaeLambda = 0.95,
    # [2026-12-25 P13-gap] The three REAL-PPO knobs, forwarded to the arena (stage 2 drives
    # training through bench_agent_arena --mode=train, whose library defaults are the CONTROL
    # configuration: critic baseline / no AWR weight / no drop). The only configuration that
    # measured a gain (4 seeds 41.8% vs 36.1% control = +5.7pp, t=3.97) is
    #   searchq + beta 1.0 + drop-below 0
    # and it is the DEFAULT of train_ppo since 2026-12-24 (P13) -- but NOT of the arena, so
    # before this fix "pipeline -Objective ppo" ran the control config without saying so.
    # See docs/opt_ledger_2026_12.md 8.1.
    [string]$AdvSource = 'searchq',
    [double]$AdvBeta = 1.0,
    [double]$AdvDropBelow = 0.0
)
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP ('pipeline_tjong_' + (Get-Date -Format 'yyyyMMdd_HHmmss') + '.log')
Set-Location $bin

function Say([string]$s) {
    $line = "[{0}] {1}" -f (Get-Date -Format 'HH:mm:ss'), $s
    $line | Out-File -FilePath $log -Append -Encoding utf8
    Write-Host $line
}

Say ("pipeline start. out={0} base={1} sft={2} rl={3}x{4}games@{5}sims awr={6} start={7}/{8} draw={9} fan={10} aux(opp/eval/danger)={11}/{12}/{13}" -f `
    $Out, $Base, $SftRounds, $RlRounds, $RlGames, $RlSims, $Awr, $AwrStart, $AwrAnnealEpisodes, `
    $DrawDense, $FanBack, $AuxOpp, $AuxEval, $AuxDanger)
Say "log = $log"

# ---------------------------------------------------------------- stage 0: seed
if (-not (Test-Path ($Out + '_actor'))) {
    if (-not (Test-Path ($Base + '_actor'))) {
        Say ("FAIL: base checkpoint not found: " + $Base + "_actor")
        exit 1
    }
    foreach ($suf in '_actor', '_critic') { Copy-Item ($Base + $suf) ($Out + $suf) -Force }
    Say "stage0: seeded $Out from $Base"
} else {
    Say "stage0: working checkpoint already exists, keeping it (resumable)"
}

# ---------------------------------------------------------------- stage 3 helper (eval)
function Eval-Against([string]$tag, [string]$prefix, [string]$opp, [int]$depth) {
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    if ($opp -eq 'mcts') {
        $toolOut = & .\bench_agent_arena.exe --mode=match --a=ppo --b=mcts `
            "--games=$EvalGames" "--sims-a=$EvalSimsPpo" "--sims-b=$EvalSimsMcts" `
            '--plies=200' '--opening=4' '--seed=20261218' '--paired-openings' `
            '--backbone-ppo-a=mlp' "--load-a=$prefix" 2>&1
    } else {
        $toolOut = & .\bench_agent_arena.exe --mode=match --a=ppo --b=ab "--depth=$depth" `
            "--games=$EvalGames" "--sims-a=$EvalSimsPpo" "--sims-b=1" `
            '--plies=200' '--opening=4' '--seed=20261218' '--paired-openings' `
            '--backbone-ppo-a=mlp' "--load-a=$prefix" 2>&1
    }
    Say ("eval[{0}] vs {1}: wall={2:N1}s exit={3}" -f $tag, $opp, $sw.Elapsed.TotalSeconds, $LASTEXITCODE)
    $toolOut | Out-File -FilePath $log -Append -Encoding utf8
    # ASCII-only match on purpose: PS 5.1 reads a BOM-less UTF-8 script as ANSI, so a Chinese
    # literal here is both mojibake and (worse) it breaks parsing when it swallows a quote.
    $toolOut | Where-Object { $_ -match 'VERDICT|Elo|ms/' } | ForEach-Object { Write-Host ("    " + $_) }
}

Eval-Against 'stage0' $Out 'mcts' 0
Eval-Against 'stage0' $Out 'ab' 2

# ---------------------------------------------------------------- stage 1: SFT warmup
$t1 = Get-Date
for ($r = 1; $r -le $SftRounds; $r++) {
    $seed = 20261400 + $r
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $toolOut = & .\train_bc.exe --agent=ppo-mlp "--positions=$SftPositions" "--depth=$SftDepth" `
        '--epochs=1' '--batch=16' '--lr=0.001' '--opening=8' "--seed=$seed" '--holdout=0' `
        '--soft=1' "--soft-depths=$SftDepth" "--load=$Out" "--save=$Out" 2>&1
    Say ("sft round {0} seed={1} wall={2:N1}s exit={3}" -f $r, $seed, $sw.Elapsed.TotalSeconds, $LASTEXITCODE)
    $toolOut | Out-File -FilePath $log -Append -Encoding utf8
}
Say ("stage1 done in {0:N1} min" -f ((Get-Date) - $t1).TotalMinutes)
Eval-Against 'stage1-SFT' $Out 'mcts' 0

# ---------------------------------------------------------------- stage 1b: AWR (offline)
# [2026-12-19] AWR belongs BETWEEN SFT and RL -- NOT concurrent with the RL loop (user's
# call, and the readings agree):
#   * in-loop AWR (CHESS_PPO_AWR_BETA during self-play) DESTROYS the SFT prior:
#     move-agreement probe 22.0% -> 18.5% (20 games), 10.5% (300 games), 2.5% (590 updates);
#   * the online PPO mouth of the SAME 20 games went 22.0% -> 25.5% (from-move 35% -> 45.5%);
#   * AWR that also trains the critic: -24.8pp over 40 self-checked games (frozen: +0.8pp).
# So: collect a FIXED dataset with the SFT policy, run weighted regression with a FROZEN
# critic (train_awr), then let stage 2 run plain online PPO (CHESS_PPO_AWR_BETA unset).
$envNames = 'CHESS_PPO_AWR_BETA', 'CHESS_PPO_AWR_CLIP', 'CHESS_PPO_AWR_BETA_START', `
    'CHESS_PPO_AWR_ANNEAL_EPISODES', 'CHESS_PPO_AWR_CRITIC', 'CHESS_PPO_AWR_ADV_BASELINE', `
    'CHESS_PPO_DRAW_DENSE', 'CHESS_PPO_FAN_BACK', `
    'CHESS_PPO_AUX_OPP', 'CHESS_PPO_AUX_EVAL', 'CHESS_PPO_AUX_DANGER'
if ($AwrStageUpdates -gt 0) {
    $t1b = Get-Date
    foreach ($n in $envNames) { Remove-Item ("Env:" + $n) -ErrorAction SilentlyContinue }
    if ($DrawDense -gt 0) { Set-Item -Path 'Env:CHESS_PPO_DRAW_DENSE' -Value "$DrawDense" }
    if ($FanBack -gt 0)   { Set-Item -Path 'Env:CHESS_PPO_FAN_BACK'   -Value "$FanBack" }
    if ($AuxOpp -gt 0)    { Set-Item -Path 'Env:CHESS_PPO_AUX_OPP'    -Value "$AuxOpp" }
    if ($AuxEval -gt 0)   { Set-Item -Path 'Env:CHESS_PPO_AUX_EVAL'   -Value "$AuxEval" }
    if ($AuxDanger -gt 0) { Set-Item -Path 'Env:CHESS_PPO_AUX_DANGER' -Value "$AuxDanger" }
    $hBefore = (Get-FileHash ($Out + '_actor')).Hash
    $toolOut = & .\train_awr.exe "--load=$Out" "--save=$Out" "--games=$AwrStageGames" `
        "--updates=$AwrStageUpdates" "--sims=$RlSims" '--moves=60' '--opening=6' `
        '--seed=20261218' "--beta=$AwrStageBeta" '--clip=5.0' '--batch=64' '--epochs=2' `
        '--lr=0.001' '--opponents=mixed' '--mcts-share=1' '--ab-max-depth=0' `
        '--backbone=mlp' '--critic-train=0' '--quiet' 2>&1
    Say ("stage1b AWR wall={0:N1}s exit={1}" -f ((Get-Date) - $t1b).TotalSeconds, $LASTEXITCODE)
    $toolOut | Out-File -FilePath $log -Append -Encoding utf8
    $toolOut | Where-Object { $_ -match 'AWR\]|pool|WARN' } | ForEach-Object { Write-Host ("    " + $_) }
    foreach ($n in $envNames) { Remove-Item ("Env:" + $n) -ErrorAction SilentlyContinue }
    $hAfter = (Get-FileHash ($Out + '_actor')).Hash
    if ($hAfter -eq $hBefore) { Say "WARN stage1b: AWR stage changed nothing (pool < batch?)" }
    Eval-Against 'stage1b-AWR' $Out 'mcts' 0
} else {
    Say "stage1b: skipped (AwrStageUpdates=0) -- pass -AwrStageUpdates=200 to run the AWR stage"
}

# ---------------------------------------------------------------- stage 2: RL self-play
foreach ($n in $envNames) { Remove-Item ("Env:" + $n) -ErrorAction SilentlyContinue }
if ($Awr -gt 0) {
    Say "WARN: -Awr (CHESS_PPO_AWR_BETA inside the RL loop) is the OLD mouth: measured to DESTROY"
    Say "      the SFT prior (agreement 22.0% -> 18.5% at 20 games). Prefer -AwrStageUpdates."
}
if ($Awr -gt 0)       { Set-Item -Path 'Env:CHESS_PPO_AWR_BETA'   -Value "$Awr" }
if ($DrawDense -gt 0) { Set-Item -Path 'Env:CHESS_PPO_DRAW_DENSE' -Value "$DrawDense" }
if ($FanBack -gt 0)   { Set-Item -Path 'Env:CHESS_PPO_FAN_BACK'   -Value "$FanBack" }
if ($AuxOpp -gt 0)    { Set-Item -Path 'Env:CHESS_PPO_AUX_OPP'    -Value "$AuxOpp" }
if ($AuxEval -gt 0)   { Set-Item -Path 'Env:CHESS_PPO_AUX_EVAL'   -Value "$AuxEval" }
if ($AuxDanger -gt 0) { Set-Item -Path 'Env:CHESS_PPO_AUX_DANGER' -Value "$AuxDanger" }
# SFT -> RL annealing: beta starts huge (= pure supervised CE) and decays to $Awr over
# $AwrAnnealEpisodes episodes. Both default 0 = no annealing (bit-identical to before).
if ($AwrStart -gt 0) {
    Set-Item -Path 'Env:CHESS_PPO_AWR_BETA_START' -Value "$AwrStart"
    if ($AwrAnnealEpisodes -gt 0) {
        Set-Item -Path 'Env:CHESS_PPO_AWR_ANNEAL_EPISODES' -Value "$AwrAnnealEpisodes"
    }
}

$t2 = Get-Date
for ($r = 1; $r -le $RlRounds; $r++) {
    $sp = 'weights/_tjong_rl'
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    # Hash BEFORE training: a round that changes nothing looks identical to a successful round
    # in every log line. Measured cause of a zero-change round: the replay pool stays smaller
    # than `replayBatchSize` (=64) => `learnFromReplay` / `awrLearnFromReplay` returns false and
    # NO optimizer step happens (pool after 2 games x 20 plies is ~40 samples). So keep
    # RlGames x RlPlies well above 64, and check the hash.
    $hBefore = (Get-FileHash ($Out + '_actor')).Hash
    # --a=ppo --b=ppo: each side runs its OWN self-play half; the A side's weights are kept.
    # (same kind on both sides now gets an `_a_` / `_b_` prefix -- before this commit the two
    #  sides wrote the SAME file and A's work was silently overwritten by B's.)
    # [2026-12-23] --objective-ppo-a/b picks the POLICY OBJECTIVE for this self-play round:
    #   distill (default) = supervised distillation;  ppo = the real PPO (clipped surrogate
    #   + GAE). Both sides get the same value so the self-play round is symmetric.
    # [2026-12-25 P13-gap] ...and the three REAL-PPO knobs are now forwarded too (-AdvSource /
    #   -AdvBeta / -AdvDropBelow, defaults = searchq / 1.0 / 0 = the only configuration that
    #   measured a gain). Before this, the arena's library defaults applied silently, i.e.
    #   "--Objective ppo" ran the CONTROL configuration (36.1% instead of 41.8%).
    Say ("rl round {0}: objective={1} gae={2} adv-source={3} beta={4} drop-below={5}" -f `
        $r, $Objective, $GaeLambda, $AdvSource, $AdvBeta, $AdvDropBelow)
    # The run prints a "real PPO" counter block (steps / clipped share / |A| mean) when ppo
    # is active -- grep the log for it before believing a PPO round did anything.
    $toolOut = & .\bench_agent_arena.exe --mode=train --a=ppo --b=ppo `
        "--games=$RlGames" "--sims=$RlSims" "--plies=$RlPlies" '--seed=20261218' `
        '--backbone-ppo-a=mlp' '--backbone-ppo-b=mlp' `
        "--objective-ppo-a=$Objective" "--objective-ppo-b=$Objective" `
        "--gae-lambda-a=$GaeLambda" "--gae-lambda-b=$GaeLambda" `
        "--adv-source-ppo-a=$AdvSource" "--adv-source-ppo-b=$AdvSource" `
        "--adv-beta-ppo-a=$AdvBeta" "--adv-beta-ppo-b=$AdvBeta" `
        "--adv-drop-below-ppo-a=$AdvDropBelow" "--adv-drop-below-ppo-b=$AdvDropBelow" `
        "--load-a=$Out" "--load-b=$Out" "--save-prefix=$sp" 2>&1
    Say ("rl round {0} wall={1:N1}s exit={2}" -f $r, $sw.Elapsed.TotalSeconds, $LASTEXITCODE)
    $toolOut | Out-File -FilePath $log -Append -Encoding utf8
    if (Test-Path ($sp + '_a_ppo_actor')) {
        foreach ($suf in '_actor', '_critic') {
            Copy-Item ($sp + '_a_ppo' + $suf) ($Out + $suf) -Force
        }
        Say "rl round ${r}: A side weights copied back to $Out"
    } else {
        # kindName(PPO) is the agent LABEL (e.g. "PPO+MCTS"), not the string "ppo", so glob for it.
        $cand = Get-ChildItem ($sp + '_a_*_actor') -ErrorAction SilentlyContinue |
            Sort-Object LastWriteTime -Descending | Select-Object -First 1
        if ($null -ne $cand) {
            $stem = $cand.FullName.Substring(0, $cand.FullName.Length - 6)   # strip "_actor"
            foreach ($suf in '_actor', '_critic') {
                Copy-Item ($stem + $suf) ($Out + $suf) -Force
            }
            Say "rl round ${r}: A side weights copied back to $Out (from $stem)"
        } else {
            Say ("FAIL: rl round {0} produced no {1}_a_*_actor (see log)" -f $r, $sp)
            break
        }
    }
    if (($r % 2) -eq 0) { Eval-Against ("stage2-r$r") $Out 'mcts' 0 }
    $hAfter = (Get-FileHash ($Out + '_actor')).Hash
    if ($hAfter -eq $hBefore) {
        Say ("WARN rl round {0}: weights are BIT-IDENTICAL to before => no optimizer step happened" -f $r)
        Say "     (most likely: replay pool < replayBatchSize=64 => games x plies too small)"
    }
}
foreach ($n in $envNames) { Remove-Item ("Env:" + $n) -ErrorAction SilentlyContinue }
Say ("stage2 done in {0:N1} min" -f ((Get-Date) - $t2).TotalMinutes)

# ---------------------------------------------------------------- stage 3: final eval
Eval-Against 'final' $Out 'mcts' 0
Eval-Against 'final' $Out 'ab' 2
Say "pipeline done. log = $log"
