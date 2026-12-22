# 2026-12-24  Follow-up #4 of docs/ppo_vs_distill_split_2026_12.md §12.4 / §13.5:
#   (a) DOSE seeds: the 47.9% arm (searchQ + weight, 300 games x 1600 sims) on 2 more seeds
#         -> turns a one-seed reading into a dosage EFFECT test
#   (b) HEAD-TO-HEAD (the strongest test for "does the trained policy actually play better"):
#         dose weights  VS  the SFT starting point, SAME search budget on both sides
#         (120 games, 1600 sims, 60 paired openings) -- a direct paired comparison,
#         no anchor (ab-3) in the middle.
#
# ASCII only. Out-File everywhere (never pipe a native exe into Select-Object).
param([string]$Bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release')
$ErrorActionPreference = 'Continue'
Set-Location 'E:\home\code\chess\chinesechess'
$logDir = 'build'
$evalCommon = @('--mode=match','--a=ppo','--b=ab','--depth=3','--backbone-ppo-a=mlp',
                '--sims-a=1600','--sims-b=1','--hand-blend-ppo-a=1.0','--cot-ppo-a=2',
                '--games=120','--plies=200','--opening=4','--seed=20261220','--paired-openings')

function RunDose([string]$name, [int]$seed) {
    $t0 = Get-Date
    $trainArgs = @('--objective=ppo','--leaf-protocol=prod','--backbone=mlp',
                   '--load=build/_ppo_sft','--moves=200','--opening=4',
                   '--games=300','--sims=1600',"--seed=$seed",
                   '--adv-source=searchq','--adv-beta=1.0','--adv-drop-below=0',
                   "--save=build/_arm_$name")
    & "$Bin\train_ppo.exe" @trainArgs 2>&1 | Out-File "$logDir/arm4_${name}_train.txt" -Encoding utf8
    $te = $LASTEXITCODE
    $evalArgs = $evalCommon + @("--load-a=build/_arm_$name",
                                "--games-csv=$logDir/_ab3_${name}_120.csv",
                                "--csv=$logDir/_ab3_${name}_sum.csv")
    & "$Bin\bench_agent_arena.exe" @evalArgs 2>&1 | Out-File "$logDir/arm4_${name}_eval.txt" -Encoding utf8
    ("[{0}] {1}: train_exit={2} eval_exit={3} wall={4:N0}s" -f (Get-Date -Format 'HH:mm:ss'),
        $name, $te, $LASTEXITCODE, ((Get-Date) - $t0).TotalSeconds) |
        Out-File "$logDir/arm4_${name}_status.txt" -Encoding utf8
}

# (a) two more seeds of the dose arm
RunDose 'dose_s2' 20261225
RunDose 'dose_s3' 20261226

# (b) head-to-head: dose weights vs SFT start, same search budget both sides
& "$Bin\bench_agent_arena.exe" --mode=match --a=ppo --b=ppo `
    '--backbone-ppo-a=mlp' '--backbone-ppo-b=mlp' `
    '--load-a=build/_arm_dose_sq_300x1600' '--load-b=build/_ppo_sft' `
    '--sims-a=1600' '--sims-b=1600' `
    '--hand-blend-ppo-a=1.0' '--hand-blend-ppo-b=1.0' `
    '--cot-ppo-a=2' '--cot-ppo-b=2' `
    '--games=120' '--plies=200' '--opening=4' '--seed=20261220' '--paired-openings' `
    "--games-csv=$logDir/_h2h_dose_vs_sft_120.csv" "--csv=$logDir/_h2h_dose_vs_sft_sum.csv" `
    2>&1 | Out-File "$logDir/h2h_dose_vs_sft.txt" -Encoding utf8
("[{0}] h2h dose vs sft exit={1}" -f (Get-Date -Format 'HH:mm:ss'), $LASTEXITCODE) |
    Out-File "$logDir/h2h_status.txt" -Encoding utf8

"ALL ARMS DONE" | Out-File "$logDir/arm4_ALL_DONE.txt" -Encoding utf8
