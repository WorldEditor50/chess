# 2026-12-26  CoT "deeper thinking chain" experiment, PHASE 1 = the deepened arms.
#
# Question: is a DEEPER C2 verify ("propose -> verify", re-check the shortlist before
# committing) worth its budget? Deeper = more candidates (`--cot-verify-cands-ppo-a`)
# or more simulations per candidate (`--cot-verify-sims-ppo-a`).
#
# All arms are EVAL-ONLY on the SAME checkpoint (build/_arm_dose_sq_300x1600), 120 games,
# 60 paired openings, seed=20261220, ab-3 -- identical protocol to PHASE 0.
#
# BUDGET ACCOUNTING (this is the whole point): every arm below keeps
#       main search + cands * verifySims == 1600
# so the only free variable is *where* the 1600 simulations are spent.
#   v240_c2 : 1120 + 2*240 = 1600   (slightly deeper verify)
#   v320_c2 :  960 + 2*320 = 1600   (verify budget x2)
#   v640_c2 :  320 + 2*640 = 1600   (verify budget x4 -- extreme; main search gutted)
#   c4_v160 :  960 + 4*160 = 1600   (wider: 4 candidates instead of 2)
# Reference arms from PHASE 0 (same protocol):
#   off     :    0 + 0     = 1600   (no verify at all)
#   c2_eq   : 1280 + 2*160 = 1600   (production tier = the current CoT, equal budget)
#
# ASCII only; Out-File everywhere (never pipe a native exe into Select-Object: it kills it).
param([string]$Bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release',
      [string]$Weights = 'build/_arm_dose_sq_300x1600')
$ErrorActionPreference = 'Continue'
Set-Location 'E:\home\code\chess\chinesechess'
$logDir = 'build'
$common = @('--mode=match','--a=ppo','--b=ab','--depth=3','--backbone-ppo-a=mlp',
            "--load-a=$Weights",'--sims-b=1','--cot-ppo-a=2',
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

Run-Arm 'v240_c2' @('--sims-a=1120','--cot-verify-sims-ppo-a=240','--cot-verify-cands-ppo-a=2')
Run-Arm 'v320_c2' @('--sims-a=960', '--cot-verify-sims-ppo-a=320','--cot-verify-cands-ppo-a=2')
Run-Arm 'v640_c2' @('--sims-a=320', '--cot-verify-sims-ppo-a=640','--cot-verify-cands-ppo-a=2')
Run-Arm 'c4_v160' @('--sims-a=960', '--cot-verify-sims-ppo-a=160','--cot-verify-cands-ppo-a=4')

"COT DEEP PHASE 1 DONE" | Out-File "$logDir\cotdeep_p1_DONE.txt" -Encoding utf8
