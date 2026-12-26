# 2026-12-26  CoT "deeper thinking chain" experiment, PHASE 2 = the sim-count control.
#
# The recorded "production CoT tier" reading (47.9%, --cot-ppo-a=2 --sims-a=1600) is NOT an
# equal-budget arm: the verify pass adds 2 x (1600/8) = 400 simulations on top, so that arm
# actually ran 1600 + 400 = 2000 simulations per move. To separate "the thinking chain helps"
# from "37.5% more simulations help", we need the no-CoT control at the SAME total:
#
#   off_2000 : --cot-ppo-a=0 --sims-a=2000   (no verify, 2000 total)
#
# vs
#   off      : --cot-ppo-a=0 --sims-a=1600   (already measured: 40.8%)
#   prod_ref : --cot-ppo-a=2 --sims-a=1600   (already recorded: 47.9%, total 2000)
#
# If off_2000 lands on ~48% the whole production-tier gain is the simulation budget, not
# the chain of thought. Same protocol as phase 0/1 (120 games, 60 paired openings,
# seed=20261220, ab-3, checkpoint build/_arm_dose_sq_300x1600).
#
# ASCII only; Out-File everywhere (never pipe a native exe into Select-Object: it kills it).
param([string]$Bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release',
      [string]$Weights = 'build/_arm_dose_sq_300x1600')
$ErrorActionPreference = 'Continue'
Set-Location 'E:\home\code\chess\chinesechess'
$logDir = 'build'
$common = @('--mode=match','--a=ppo','--b=ab','--depth=3','--backbone-ppo-a=mlp',
            "--load-a=$Weights",'--sims-a=2000','--sims-b=1',
            '--hand-blend-ppo-a=1.0','--games=120','--plies=200','--opening=4',
            '--seed=20261220','--paired-openings')

$t0 = Get-Date
$args1 = $common + @('--cot-ppo-a=0',
                     "--games-csv=$logDir/_cotdeep_off_2000_120.csv",
                     "--csv=$logDir/_cotdeep_off_2000_sum.csv")
& "$Bin\bench_agent_arena.exe" @args1 2>&1 | Out-File "$logDir/cotdeep_off_2000_eval.txt" -Encoding utf8
("[{0}] arm off_2000 done: exit={1} wall={2:N0}s" -f (Get-Date -Format 'HH:mm:ss'), $LASTEXITCODE,
    ((Get-Date) - $t0).TotalSeconds) | Out-File "$logDir/cotdeep_off_2000_status.txt" -Encoding utf8

"COT DEEP PHASE 2 DONE" | Out-File "$logDir\cotdeep_p2_DONE.txt" -Encoding utf8
