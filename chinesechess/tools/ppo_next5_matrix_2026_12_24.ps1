# 2026-12-24  Follow-up #3 of docs/ppo_vs_distill_split_2026_12.md §10.4:
#   (a) 2x2 cells still on ONE seed:
#         wt_only     = critic baseline  + adv-beta (no drop)      -> seeds 20261225, 20261226
#         sq_no_beta  = searchQ baseline + no weight               -> seeds 20261225, 20261226
#       (the other two cells already have 4 seeds: control 4, searchQ+weight 4)
#   (b) DOSE: the winning config (searchQ + weight) at 300 games x 1600 sims
#       (the historic target 47.5% used 300 games x 1600-sim LABELS with the distill mouth)
#
# Evaluation identical to every other arm: ab-3, 120 games, 1600 sims, 60 paired openings,
# seed=20261220 (same opening set -> every arm is paired by opening).
#
# ASCII only. Out-File everywhere (never pipe a native exe into Select-Object).
param([string]$Bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release')
$ErrorActionPreference = 'Continue'
Set-Location 'E:\home\code\chess\chinesechess'
$logDir = 'build'
$evalCommon = @('--mode=match','--a=ppo','--b=ab','--depth=3','--backbone-ppo-a=mlp',
                '--sims-a=1600','--sims-b=1','--hand-blend-ppo-a=1.0','--cot-ppo-a=2',
                '--games=120','--plies=200','--opening=4','--seed=20261220','--paired-openings')

function Run-Arm([string]$name, [int]$seed, [int]$games, [int]$sims, [string[]]$extra) {
    $t0 = Get-Date
    $trainArgs = @('--objective=ppo','--leaf-protocol=prod','--backbone=mlp',
                   '--load=build/_ppo_sft','--moves=200','--opening=4',
                   "--games=$games","--sims=$sims","--seed=$seed",
                   "--save=build/_arm_$name") + $extra
    & "$Bin\train_ppo.exe" @trainArgs 2>&1 | Out-File "$logDir/arm3_${name}_train.txt" -Encoding utf8
    $trainExit = $LASTEXITCODE
    $evalArgs = $evalCommon + @("--load-a=build/_arm_$name",
                                "--games-csv=$logDir/_ab3_${name}_120.csv",
                                "--csv=$logDir/_ab3_${name}_sum.csv")
    & "$Bin\bench_agent_arena.exe" @evalArgs 2>&1 | Out-File "$logDir/arm3_${name}_eval.txt" -Encoding utf8
    $evalExit = $LASTEXITCODE
    ("[{0}] arm {1} done: train_exit={2} eval_exit={3} wall={4:N0}s" -f
        (Get-Date -Format 'HH:mm:ss'), $name, $trainExit, $evalExit,
        ((Get-Date) - $t0).TotalSeconds) | Out-File "$logDir/arm3_${name}_status.txt" -Encoding utf8
}

# (a) 2x2 cells
Run-Arm 'wt_only_s2'   20261225 100 400 @('--adv-beta=1.0')
Run-Arm 'wt_only_s3'   20261226 100 400 @('--adv-beta=1.0')
Run-Arm 'sq_nob_s2'    20261225 100 400 @('--adv-source=searchq')
Run-Arm 'sq_nob_s3'    20261226 100 400 @('--adv-source=searchq')

# (b) dose: the winning config at 300 games x 1600 sims
Run-Arm 'dose_sq_300x1600' 20261223 300 1600 @('--adv-source=searchq','--adv-beta=1.0','--adv-drop-below=0')

"ALL ARMS DONE" | Out-File "$logDir/arm3_ALL_DONE.txt" -Encoding utf8
