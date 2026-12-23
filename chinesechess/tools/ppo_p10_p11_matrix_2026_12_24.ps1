# 2026-12-24  Batch 3: P10 (in-batch ratio / p_old refresh) and P11 (batch-wise advantage norm).
#
#   control (SAME seed 20261223) = build/_arm_vect_base : 45.4%
#     It was trained with --adv-source=searchq --adv-beta=1.0 --adv-drop-below=0,
#     which since P13 IS the default of train_ppo -> the arms below just use the defaults.
#
#   p10_refresh   : --refresh-old-prob=1   (p_old recomputed by the current actor at draw time
#                                           = "in-batch ratio"; target: clipped share < 15%;
#                                           it also means rho == 1 -> no clipping at all)
#   p11_batchnorm : --adv-normalize-batch=1 (advantages standardized on the minibatch instead of
#                                           inside one episode)
#
# Train: 100 games x 400 sims, SFT start build/_ppo_sft, --moves=200, --leaf-protocol=prod.
# Eval : ab-3, 120 games, 1600 sims, 60 paired openings, seed=20261220 (shared opening set).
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
                 '--load=build/_ppo_sft','--games=100','--sims=400','--moves=200','--opening=4',
                 '--seed=20261223')

function Run-Arm([string]$name, [string[]]$extra) {
    $t0 = Get-Date
    $trainArgs = $trainCommon + @("--save=build/_arm_$name") + $extra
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

Run-Arm 'p10_refresh'   @('--refresh-old-prob=1')
Run-Arm 'p11_batchnorm' @('--adv-normalize-batch=1')

"P10 P11 DONE" | Out-File "$logDir\p10p11_DONE.txt" -Encoding utf8
