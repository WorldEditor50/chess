# 2026-12-23  PPO optimisation matrix: the four follow-ups from docs/ppo_vs_distill_split_2026_12.md §8.5
#
#   N4  AWR ablation      : drop-only  (adv-drop-below=0, beta=0)
#                           weight-only (adv-beta=1.0, no drop)
#   N1  advantage source  : AWR + search-root-Q baseline (--adv-source=searchq)
#   N2  multi-seed        : AWR config, two more training seeds (20261226 / 20261227)
#                           (seed 20261223 -> 44.6%, seed 20261225 -> 36.2% already measured)
#   N3  dose              : AWR config, 200 games x 800 sims (4x the sims of the 100x400 arms)
#
# Every arm: train (train_ppo, real PPO) -> evaluate vs ab-3 with the SAME protocol as §7/§8
# (120 games, 1600 sims, 60 paired openings, seed=20261220) so all arms share one opening set.
#
# NOTE: ASCII only. `Out-File` everywhere (never a native pipeline into Select-Object: that
#       truncates the pipe and KILLS the child process -- AGENTS.md rule 8.0-bis item 9).
param(
    [string]$Bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
)
$ErrorActionPreference = 'Continue'
Set-Location 'E:\home\code\chess\chinesechess'
$logDir = 'build'
$evalCommon = @('--mode=match','--a=ppo','--b=ab','--depth=3','--backbone-ppo-a=mlp',
                '--sims-a=1600','--sims-b=1','--hand-blend-ppo-a=1.0','--cot-ppo-a=2',
                '--games=120','--plies=200','--opening=4','--seed=20261220','--paired-openings')
$trainCommon = @('--objective=ppo','--leaf-protocol=prod','--backbone=mlp',
                 '--load=build/_ppo_sft','--moves=200','--opening=4')

function Run-Arm([string]$name, [int]$seed, [int]$games, [int]$sims, [string[]]$extra) {
    $t0 = Get-Date
    $trainArgs = $trainCommon + @("--games=$games", "--sims=$sims", "--seed=$seed",
                                  "--save=build/_arm_$name") + $extra
    & "$Bin\train_ppo.exe" @trainArgs 2>&1 | Out-File "$logDir/arm_${name}_train.txt" -Encoding utf8
    $trainExit = $LASTEXITCODE
    $evalArgs = $evalCommon + @("--load-a=build/_arm_$name",
                                "--games-csv=$logDir/_ab3_${name}_120.csv",
                                "--csv=$logDir/_ab3_${name}_sum.csv")
    & "$Bin\bench_agent_arena.exe" @evalArgs 2>&1 | Out-File "$logDir/arm_${name}_eval.txt" -Encoding utf8
    $evalExit = $LASTEXITCODE
    $dt = ((Get-Date) - $t0).TotalSeconds
    ("[{0}] arm {1} done: train_exit={2} eval_exit={3} wall={4:N0}s" -f
        (Get-Date -Format 'HH:mm:ss'), $name, $trainExit, $evalExit, $dt) |
        Out-File "$logDir/arm_${name}_status.txt" -Encoding utf8
}

# ---- N4: AWR ablation (which half does the work?) -------------------------------------------
Run-Arm 'n4_drop_only'   20261223 100 400 @('--adv-drop-below=0')
Run-Arm 'n4_weight_only' 20261223 100 400 @('--adv-beta=1.0')

# ---- N1: advantage baseline = search root Q (with the AWR selection on) ---------------------
Run-Arm 'n1_searchq'     20261223 100 400 @('--adv-source=searchq','--adv-beta=1.0','--adv-drop-below=0')

# ---- N2: multi-seed for the AWR config (seeds 20261223 / 20261225 already measured) ---------
Run-Arm 'n2_awr_s3'      20261226 100 400 @('--adv-beta=1.0','--adv-drop-below=0')
Run-Arm 'n2_awr_s4'      20261227 100 400 @('--adv-beta=1.0','--adv-drop-below=0')

# ---- N3: dose (200 games x 800 sims = 4x the sims of the 100x400 arms) ----------------------
Run-Arm 'n3_dose'        20261223 200 800 @('--adv-beta=1.0','--adv-drop-below=0')

"ALL ARMS DONE" | Out-File "$logDir/arm_ALL_DONE.txt" -Encoding utf8
