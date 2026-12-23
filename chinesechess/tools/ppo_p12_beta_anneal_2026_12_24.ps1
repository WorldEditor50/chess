# 2026-12-24  P12 / beta annealing: A/B the AWR weight schedule.
#
#   control : --adv-beta=1.0 (constant)  == build/_arm_vect_base, SAME seed 20261223
#   arm     : --adv-beta=1.0 --adv-beta-start=4.0 --adv-beta-episodes=100
#             (beta 4 -> 1 linearly over the 100 self-play games; the LAST game already
#              trains at beta = 1.0, so the saved weights are comparable)
#
# Hypothesis: A's sign is least trustworthy early (critic rho(V, search Q) = 0.176~0.224,
# and the SFT critic was trained on AB root scores, not on search Q), so a strong
# exp(A/beta) weight early amplifies noise. Annealing = "weak selection first".
# Verdict can only come from equal-time paired games, never from the code.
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

Run-Arm 'anneal_b4_1' @('--adv-beta-start=4.0','--adv-beta-episodes=100')

"P12 ANNEAL DONE" | Out-File "$logDir/anneal_DONE.txt" -Encoding utf8
