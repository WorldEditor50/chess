# 2026-12-26  CoT "deeper thinking chain" experiment, PHASE 3 = the production tier re-run
#            IN THIS ROUND (so it is paired with off_2000 opening-by-opening).
#
# PHASE 2 (off_2000: --cot-ppo-a=0 --sims-a=2000, total 2000) came out 42.5%, while the
# RECORDED production-tier reading (--cot-ppo-a=2 --sims-a=1600, total 1600+2*200 = 2000)
# is 47.9% -- but that one was measured on 2026-12-24, i.e. in another round.
# Rule 3: readings are only comparable inside one round. So re-run the production tier now:
#
#   prod_in  : --cot-ppo-a=2 --sims-a=1600   (total 1600 + 2*200 = 2000, EQUAL to off_2000)
#
# That makes the decisive pair "equal total budget 2000: CoT tier vs no CoT at all", measured
# with the same binary, same checkpoint, same 60 paired openings, in the same round.
#
# ASCII only; Out-File everywhere (never pipe a native exe into Select-Object: it kills it).
param([string]$Bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release',
      [string]$Weights = 'build/_arm_dose_sq_300x1600')
$ErrorActionPreference = 'Continue'
Set-Location 'E:\home\code\chess\chinesechess'
$logDir = 'build'
$common = @('--mode=match','--a=ppo','--b=ab','--depth=3','--backbone-ppo-a=mlp',
            "--load-a=$Weights",'--sims-a=1600','--sims-b=1',
            '--hand-blend-ppo-a=1.0','--games=120','--plies=200','--opening=4',
            '--seed=20261220','--paired-openings')

$t0 = Get-Date
$args1 = $common + @('--cot-ppo-a=2',
                     "--games-csv=$logDir/_cotdeep_prod_in_120.csv",
                     "--csv=$logDir/_cotdeep_prod_in_sum.csv")
& "$Bin\bench_agent_arena.exe" @args1 2>&1 | Out-File "$logDir/cotdeep_prod_in_eval.txt" -Encoding utf8
("[{0}] arm prod_in done: exit={1} wall={2:N0}s" -f (Get-Date -Format 'HH:mm:ss'), $LASTEXITCODE,
    ((Get-Date) - $t0).TotalSeconds) | Out-File "$logDir/cotdeep_prod_in_status.txt" -Encoding utf8

"COT DEEP PHASE 3 DONE" | Out-File "$logDir\cotdeep_p3_DONE.txt" -Encoding utf8
