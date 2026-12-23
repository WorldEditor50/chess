# 2026-12-24  P9 / VECT: verify the GAE-horizon truncation (--gae-horizon=L) A/B.
#
#   base : --gae-horizon=0   (the whole-trajectory sum = every earlier arm)
#   l8   : --gae-horizon=8
#   l16  : --gae-horizon=16
#
# All three arms are the SAME seed (20261223) and the SAME validated config
#   (--objective=ppo --adv-source=searchq --adv-beta=1.0 --adv-drop-below=0),
# so 'base' is the same-seed control the lambda scan (lam00/lam05/lam10) did NOT have.
# Unit gate for the flag itself: test_policy_objective  [5b]  (L=0 bitwise, L=1 == lambda 0,
# monotone convergence, L=n-1 bound) -- 66 assertions / 0 fail.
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
                 '--seed=20261223','--adv-source=searchq','--adv-beta=1.0','--adv-drop-below=0')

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

Run-Arm 'vect_base' @('--gae-horizon=0')
Run-Arm 'vect_l8'   @('--gae-horizon=8')
Run-Arm 'vect_l16'  @('--gae-horizon=16')

"P9 VECT DONE" | Out-File "$logDir/vect_DONE.txt" -Encoding utf8
