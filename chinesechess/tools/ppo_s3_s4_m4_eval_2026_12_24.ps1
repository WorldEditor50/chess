# 2026-12-24  Batch 3 (eval-only): S3 root alpha-beta verification, S4 candidate-band k scan,
#                                  M4 long-check / long-chase rule impact.
#
# All arms are EVAL-ONLY on the SAME checkpoint (build/_arm_dose_sq_300x1600), so the
# control is the already-recorded production-profile reading: 48.3% (18/20/22) with
# --cot-ppo-a=2, 1600 sims, ab-3, 120 games, 60 paired openings, seed=20261220.
#
#   s3_k3_d2 : --root-ab-verify-ppo-a=3 --root-ab-depth-ppo-a=2   (equal SIMS first;
#              then, if it helps, an equal-TIME pair via --budget-a/--budget-b)
#   s4_k2    : --cot-ppo-a=1 --cot-band-ppo-a=2
#   s4_k4    : --cot-ppo-a=1 --cot-band-ppo-a=4   (== the k=4 arm already measured: 44.2%)
#   s4_k8    : --cot-ppo-a=1 --cot-band-ppo-a=8
#   m4_on    : --long-check=1   (the RULE changes: repeated positions where one side checks /
#              chases every move become a LOSS for that side instead of a draw)
#
# ASCII only; Out-File everywhere (never pipe a native exe into Select-Object: it kills the child).
param([string]$Bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release',
      [string]$Weights = 'build/_arm_dose_sq_300x1600')
$ErrorActionPreference = 'Continue'
Set-Location 'E:\home\code\chess\chinesechess'
$logDir = 'build'
$common = @('--mode=match','--a=ppo','--b=ab','--depth=3','--backbone-ppo-a=mlp',
            "--load-a=$Weights",'--sims-a=1600','--sims-b=1',
            '--hand-blend-ppo-a=1.0','--games=120','--plies=200','--opening=4',
            '--seed=20261220','--paired-openings')

function Run-Arm([string]$name, [string[]]$extra) {
    $t0 = Get-Date
    $args1 = $common + $extra + @("--games-csv=$logDir/_ab3_${name}_120.csv",
                                  "--csv=$logDir/_ab3_${name}_sum.csv")
    & "$Bin\bench_agent_arena.exe" @args1 2>&1 | Out-File "$logDir/arm_${name}_eval.txt" -Encoding utf8
    ("[{0}] arm {1} done: exit={2} wall={3:N0}s" -f (Get-Date -Format 'HH:mm:ss'), $name,
        $LASTEXITCODE, ((Get-Date) - $t0).TotalSeconds) |
        Out-File "$logDir/arm_${name}_status.txt" -Encoding utf8
}

Run-Arm 's3_k3_d2' @('--cot-ppo-a=2','--root-ab-verify-ppo-a=3','--root-ab-depth-ppo-a=2')
Run-Arm 's4_k2'    @('--cot-ppo-a=1','--cot-band-ppo-a=2')
Run-Arm 's4_k8'    @('--cot-ppo-a=1','--cot-band-ppo-a=8')
Run-Arm 'm4_on'    @('--cot-ppo-a=2','--long-check=1')

"S3 S4 M4 EVAL DONE" | Out-File "$logDir\s3s4m4_DONE.txt" -Encoding utf8
