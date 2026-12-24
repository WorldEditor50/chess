# 2026-12-25  Search-DEPTH experiments, round 2 (docs/opt_ledger_2026_12.md §2 S7 / §8.8).
#
# Already measured (60 games each, same weights build/_arm_dose_sq_300x1600, seed 20261220):
#   our sims ladder vs ab-3 (11.2 ms/move):  100 -> 1.7% | 400 -> 19.2% | 1600 -> 48.3% | 6400 -> 59.2%
#   ab depth ladder at our 1600 sims:        ab-2 (1.5 ms) 78.3% | ab-3 (11.2 ms) 48.3% | ab-4 (114 ms) 18.3%
#
# This script fills the two gaps that the equal-time claim still had, plus the one
# depth-related TRAINING knob that was never pushed past 1600 sims:
#
#   (1) EQUAL-TIME ladder: give OUR side the same ms/move as the ab opponent it faces.
#         vs ab-2 (~1.5 ms) -> --sims-a=20   (100 sims ~ 6.9 ms => 0.069 ms/sim)
#         vs ab-3 (~11  ms) -> --sims-a=160
#         vs ab-4 (~114 ms) -> --sims-a=1600 (already measured: 18.3% at 108.8 ms)
#       (2) DEEPER TEST-TIME BUDGET: --sims-a=12800 vs ab-3 (does the 59.2% curve saturate?)
#       (3) DEEPER TRAINING LABELS: train_ppo --sims=6400 (default 400; 1600 was +4.2pp on
#           one seed) then evaluate the resulting weights at the standard 1600 sims.
#
# ASCII only; Out-File everywhere (never pipe a native exe into Select-Object: it kills the child).
param([string]$Bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release',
      [string]$Weights = 'build/_arm_dose_sq_300x1600')
$ErrorActionPreference = 'Continue'
Set-Location 'E:\home\code\chess\chinesechess'
$logDir = 'build'
$evalBase = @('--mode=match','--a=ppo','--b=ab','--backbone-ppo-a=mlp',
              "--load-a=$Weights",'--sims-b=1','--hand-blend-ppo-a=1.0','--cot-ppo-a=2',
              '--games=60','--plies=200','--opening=4','--seed=20261220','--paired-openings')

function Run-Eval([string]$name, [string[]]$extra) {
    $t0 = Get-Date
    $a = $evalBase + $extra + @("--games-csv=$logDir/_${name}_60.csv",
                                "--csv=$logDir/_${name}_sum.csv")
    & "$Bin\bench_agent_arena.exe" @a 2>&1 | Out-File "$logDir/depth_${name}.txt" -Encoding utf8
    ("[{0}] {1} done: exit={2} wall={3:N0}s" -f (Get-Date -Format 'HH:mm:ss'), $name,
        $LASTEXITCODE, ((Get-Date) - $t0).TotalSeconds) |
        Out-File "$logDir/depth_${name}_status.txt" -Encoding utf8
}

# ---- (1) equal-time ladder (cheap: 20 / 160 sims are milliseconds per move) ----------------
Run-Eval 'eq_ab2_s20'   @('--depth=2','--sims-a=20')
Run-Eval 'eq_ab3_s160'  @('--depth=3','--sims-a=160')

# ---- (2) deeper test-time budget -----------------------------------------------------------
Run-Eval 'ab3_s12800'   @('--depth=3','--sims-a=12800')

# ---- (3) deeper TRAINING labels: 6400 sims per move in self-play ---------------------------
$t0 = Get-Date
& "$Bin\train_ppo.exe" --objective=ppo --leaf-protocol=prod --backbone=mlp `
    '--load=build/_ppo_sft' '--games=100' '--sims=6400' '--moves=200' '--opening=4' `
    '--seed=20261223' '--save=build/_arm_deep6400' 2>&1 |
    Out-File "$logDir/arm_deep6400_train.txt" -Encoding utf8
$trainExit = $LASTEXITCODE
("[{0}] deep6400 train done: exit={1} wall={2:N0}s" -f (Get-Date -Format 'HH:mm:ss'),
    $trainExit, ((Get-Date) - $t0).TotalSeconds) |
    Out-File "$logDir/arm_deep6400_status.txt" -Encoding utf8

$t1 = Get-Date
& "$Bin\bench_agent_arena.exe" --mode=match --a=ppo --b=ab --depth=3 --backbone-ppo-a=mlp `
    '--load-a=build/_arm_deep6400' '--sims-a=1600' '--sims-b=1' '--hand-blend-ppo-a=1.0' `
    '--cot-ppo-a=2' '--games=120' '--plies=200' '--opening=4' '--seed=20261220' `
    '--paired-openings' "--games-csv=$logDir/_ab3_deep6400_120.csv" `
    "--csv=$logDir/_ab3_deep6400_sum.csv" 2>&1 |
    Out-File "$logDir/arm_deep6400_eval.txt" -Encoding utf8
("[{0}] deep6400 eval done: exit={1} wall={2:N0}s" -f (Get-Date -Format 'HH:mm:ss'),
    $LASTEXITCODE, ((Get-Date) - $t1).TotalSeconds) |
    Out-File "$logDir/arm_deep6400_evalstatus.txt" -Encoding utf8

"DEPTH ROUND2 DONE" | Out-File "$logDir\depth2_DONE.txt" -Encoding utf8
