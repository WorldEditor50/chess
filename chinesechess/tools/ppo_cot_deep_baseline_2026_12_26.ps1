# 2026-12-26  CoT "deeper thinking chain" experiment, PHASE 0 = baseline replication.
#
# Question: does making the CoT (C2 "verify after proposing a move") DEEPER raise win rate?
# Before touching any code we re-measure the two reference arms at 120 games (the recorded
# reading 47.9% for --cot-ppo-a=2 --sims-a=1600 is 120 games *with* verify on top, i.e. total
# sims = 1600 + 2*200 = 2000, NOT an equal-budget arm).
#
#   arm off    : --cot-ppo-a=0 --sims-a=1600   -> total 1600 (control, no verify at all)
#   arm c2_eq  : --cot-ppo-a=2 --sims-a=1280   -> total 1280 + 2*(1280/8=160) = 1600
#                                                (production tier, EQUAL TOTAL SIMS to `off`)
#
# Protocol is byte-identical to tools/ppo_s3_s4_m4_eval_2026_12_24.ps1 (same checkpoint,
# ab-3, 1600 sims scale, 120 games, 60 paired openings, seed=20261220) so the recorded
# 47.9% production-tier reading stays comparable.
#
# ASCII only; Out-File everywhere (never pipe a native exe into Select-Object: it kills it).
param([string]$Bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release',
      [string]$Weights = 'build/_arm_dose_sq_300x1600')
$ErrorActionPreference = 'Continue'
Set-Location 'E:\home\code\chess\chinesechess'
$logDir = 'build'
$common = @('--mode=match','--a=ppo','--b=ab','--depth=3','--backbone-ppo-a=mlp',
            "--load-a=$Weights",'--sims-b=1',
            '--hand-blend-ppo-a=1.0','--games=120','--plies=200','--opening=4',
            '--seed=20261220','--paired-openings')

function Run-Arm([string]$name, [string[]]$extra) {
    $t0 = Get-Date
    $args1 = $common + $extra + @("--games-csv=$logDir/_cotdeep_${name}_120.csv",
                                  "--csv=$logDir/_cotdeep_${name}_sum.csv")
    & "$Bin\bench_agent_arena.exe" @args1 2>&1 | Out-File "$logDir/cotdeep_${name}_eval.txt" -Encoding utf8
    ("[{0}] arm {1} done: exit={2} wall={3:N0}s" -f (Get-Date -Format 'HH:mm:ss'), $name,
        $LASTEXITCODE, ((Get-Date) - $t0).TotalSeconds) |
        Out-File "$logDir/cotdeep_${name}_status.txt" -Encoding utf8
}

Run-Arm 'off'   @('--cot-ppo-a=0','--sims-a=1600')
Run-Arm 'c2_eq' @('--cot-ppo-a=2','--sims-a=1280')

"COT DEEP PHASE 0 BASELINE DONE" | Out-File "$logDir\cotdeep_p0_DONE.txt" -Encoding utf8
