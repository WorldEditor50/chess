# 2026-12-24  Consolidate + verify: the remaining UNTESTED suggestions from the whole session.
#
#   (1) S4 candidate band  : --cot-ppo-a=1 (verify + band k=4)  vs  the production profile
#                            --cot-ppo-a=2 (verify only, = every earlier arm)  -- 60 games
#   (2) GAE lambda scan    : lambda = 0 / 0.5 / 1.0 under the validated config
#                            (--objective=ppo --adv-source=searchq --adv-beta=1.0), 100x400 train
#                            lambda=0.95 is already measured (sqw: 45.4/40.8/42.1/38.8, mean 41.8%)
#                            NOTE: lambda=1.0 + Q baseline is EXACTLY A_t = G_t - Q_t (the
#                            external advice's "MC advantage"), lambda=0 is TD(Q).
#
# All evaluations: ab-3, 1600 sims, 60 paired openings, seed=20261220 (same opening set as
# every other arm). ASCII only; Out-File everywhere.
param([string]$Bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release',
      [string]$Weights = 'build/_arm_dose_sq_300x1600')
$ErrorActionPreference = 'Continue'
Set-Location 'E:\home\code\chess\chinesechess'
$logDir = 'build'

# ---- (1) S4: candidate band on top of the production search profile -------------------------
$t0 = Get-Date
& "$Bin\bench_agent_arena.exe" --mode=match --a=ppo --b=ab --depth=3 --backbone-ppo-a=mlp `
    "--load-a=$Weights" '--sims-a=1600' '--sims-b=1' `
    '--hand-blend-ppo-a=1.0' '--cot-ppo-a=1' `
    '--games=60' '--plies=200' '--opening=4' '--seed=20261220' '--paired-openings' `
    "--games-csv=$logDir/_s4_band_60.csv" "--csv=$logDir/_s4_band_sum.csv" `
    2>&1 | Out-File "$logDir/s4_band.txt" -Encoding utf8
("[{0}] s4_band exit={1} wall={2:N0}s" -f (Get-Date -Format 'HH:mm:ss'), $LASTEXITCODE,
    ((Get-Date) - $t0).TotalSeconds) | Out-File "$logDir/s4_band_status.txt" -Encoding utf8

# ---- (2) lambda scan (train + eval per lambda) ---------------------------------------------
foreach ($lam in @('0.0', '0.5', '1.0')) {
    $tag = "lam$($lam.Replace('.',''))"
    $t1 = Get-Date
    & "$Bin\train_ppo.exe" --objective=ppo --leaf-protocol=prod --backbone=mlp `
        '--load=build/_ppo_sft' '--games=100' '--sims=400' '--moves=200' '--opening=4' `
        '--seed=20261223' '--adv-source=searchq' '--adv-beta=1.0' '--adv-drop-below=0' `
        "--gae-lambda=$lam" "--save=build/_arm_$tag" `
        2>&1 | Out-File "$logDir/${tag}_train.txt" -Encoding utf8
    $te = $LASTEXITCODE
    & "$Bin\bench_agent_arena.exe" --mode=match --a=ppo --b=ab --depth=3 --backbone-ppo-a=mlp `
        "--load-a=build/_arm_$tag" '--sims-a=1600' '--sims-b=1' `
        '--hand-blend-ppo-a=1.0' '--cot-ppo-a=2' `
        '--games=120' '--plies=200' '--opening=4' '--seed=20261220' '--paired-openings' `
        "--games-csv=$logDir/_ab3_${tag}_120.csv" "--csv=$logDir/_ab3_${tag}_sum.csv" `
        2>&1 | Out-File "$logDir/${tag}_eval.txt" -Encoding utf8
    ("[{0}] {1}: train_exit={2} eval_exit={3} wall={4:N0}s" -f (Get-Date -Format 'HH:mm:ss'),
        $tag, $te, $LASTEXITCODE, ((Get-Date) - $t1).TotalSeconds) |
        Out-File "$logDir/${tag}_status.txt" -Encoding utf8
}

"LEDGER VERIFY DONE" | Out-File "$logDir/ledger_DONE.txt" -Encoding utf8
