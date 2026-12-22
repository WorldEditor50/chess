# 2026-12-24  Follow-up #2 of docs/ppo_vs_distill_split_2026_12.md §9.4:
#   (a) replicate the SEARCH-Q baseline arm (+10.4pp, t=2.36 on ONE seed) on 3 more seeds
#   (b) give the CONTROL arm (real PPO, critic baseline) 3 more seeds too
#       -- comparison was previously "4-seed mean vs a 1-seed control" which is not a fair base
#   (c) fill the missing cell of the 2x2  (searchq x adv-beta):
#         control        = critic  baseline, beta 0   (exists: 35.0%)
#         n4_weight_only = critic  baseline, beta 1.0 (exists: 40.8%)
#         sq_noBETA      = searchQ baseline, beta 0   (NEW -> this script)
#         n1_searchq     = searchQ baseline, beta 1.0 (exists: 45.4%)
#
# All arms: same SFT start (build/_ppo_sft), 100 games x 400 sims, --moves=200, --leaf-protocol=prod.
# Evaluation: identical protocol to §7/§8/§9 (ab-3, 120 games, 1600 sims, 60 paired openings,
# seed=20261220) so every arm shares the same opening set and can be paired by opening.
#
# ASCII only; Out-File everywhere (never pipe a native exe into Select-Object: it kills the child).
param([string]$Bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release')
$ErrorActionPreference = 'Continue'
Set-Location 'E:\home\code\chess\chinesechess'
$logDir = 'build'
$evalCommon = @('--mode=match','--a=ppo','--b=ab','--depth=3','--backbone-ppo-a=mlp',
                '--sims-a=1600','--sims-b=1','--hand-blend-ppo-a=1.0','--cot-ppo-a=2',
                '--games=120','--plies=200','--opening=4','--seed=20261220','--paired-openings')
$trainCommon = @('--objective=ppo','--leaf-protocol=prod','--backbone=mlp',
                 '--load=build/_ppo_sft','--games=100','--sims=400','--moves=200','--opening=4')

function Run-Arm([string]$name, [int]$seed, [string[]]$extra) {
    $t0 = Get-Date
    $trainArgs = $trainCommon + @("--seed=$seed", "--save=build/_arm_$name") + $extra
    & "$Bin\train_ppo.exe" @trainArgs 2>&1 | Out-File "$logDir/arm_${name}_train.txt" -Encoding utf8
    $trainExit = $LASTEXITCODE
    $evalArgs = $evalCommon + @("--load-a=build/_arm_$name",
                                "--games-csv=$logDir/_ab3_${name}_120.csv",
                                "--csv=$logDir/_ab3_${name}_sum.csv")
    & "$Bin\bench_agent_arena.exe" @evalArgs 2>&1 | Out-File "$logDir/arm_${name}_eval.txt" -Encoding utf8
    $evalExit = $LASTEXITCODE
    ("[{0}] arm {1} done: train_exit={2} eval_exit={3} wall={4:N0}s" -f
        (Get-Date -Format 'HH:mm:ss'), $name, $trainExit, $evalExit,
        ((Get-Date) - $t0).TotalSeconds) | Out-File "$logDir/arm_${name}_status.txt" -Encoding utf8
}

# ---- (a) searchQ baseline + AWR weight, seeds 2..4 ------------------------------------------
Run-Arm 'sq_s2' 20261225 @('--adv-source=searchq','--adv-beta=1.0','--adv-drop-below=0')
Run-Arm 'sq_s3' 20261226 @('--adv-source=searchq','--adv-beta=1.0','--adv-drop-below=0')
Run-Arm 'sq_s4' 20261227 @('--adv-source=searchq','--adv-beta=1.0','--adv-drop-below=0')

# ---- (b) control arm (critic baseline, no selection), seeds 2..4 ---------------------------
Run-Arm 'ct_s2' 20261225 @()
Run-Arm 'ct_s3' 20261226 @()
Run-Arm 'ct_s4' 20261227 @()

# ---- (c) the missing 2x2 cell: searchQ baseline WITHOUT the AWR weight ---------------------
Run-Arm 'sq_no_beta' 20261223 @('--adv-source=searchq')

"ALL ARMS DONE" | Out-File "$logDir/arm2_ALL_DONE.txt" -Encoding utf8
