# 2026-12-24  Question 2: is the low win rate vs ab-3 a SEARCH-DEPTH problem?
#
#   Fixed: the best weights so far (build/_arm_dose_sq_300x1600 = the 47.9% arm), opponent ab-3
#          (depth 3, ~10 ms/move), 60 paired openings (seed 20261220), 200-ply cap.
#   Varied: OUR side's simulation budget --sims-a = 100 / 400 / 1600 / 6400
#           (100 sims ~ 7 ms/move, 1600 ~ 95 ms/move, 6400 ~ 400 ms/move)
#   If the win rate rises with sims -> it is a budget/depth problem;
#   if it stays flat while the wall-clock grows 60x -> the gap is STRUCTURAL
#   (alpha-beta + pruning + quiescence vs plain MCTS).
#
# NOTE: --sims-a only; ab side ignores sims (--sims-b=1). ASCII only; Out-File everywhere.
param([string]$Bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release',
      [string]$Weights = 'build/_arm_dose_sq_300x1600')
$ErrorActionPreference = 'Continue'
Set-Location 'E:\home\code\chess\chinesechess'
$logDir = 'build'

foreach ($s in @(100, 400, 1600, 6400)) {
    $t0 = Get-Date
    $args2 = @('--mode=match','--a=ppo','--b=ab','--depth=3','--backbone-ppo-a=mlp',
               "--load-a=$Weights","--sims-a=$s",'--sims-b=1',
               '--hand-blend-ppo-a=1.0','--cot-ppo-a=2',
               '--games=60','--plies=200','--opening=4','--seed=20261220','--paired-openings',
               "--games-csv=$logDir/_sims${s}_60.csv","--csv=$logDir/_sims${s}_sum.csv")
    & "$Bin\bench_agent_arena.exe" @args2 2>&1 | Out-File "$logDir/sims_${s}.txt" -Encoding utf8
    ("[{0}] sims={1} exit={2} wall={3:N0}s" -f (Get-Date -Format 'HH:mm:ss'), $s, $LASTEXITCODE,
        ((Get-Date) - $t0).TotalSeconds) | Out-File "$logDir/sims_${s}_status.txt" -Encoding utf8
}

# depth ladder: our side at 1600 sims vs ab depth 2 / 3 / 4 (same openings)
foreach ($d in @(2, 4)) {
    $t0 = Get-Date
    $args3 = @('--mode=match','--a=ppo','--b=ab',"--depth=$d",'--backbone-ppo-a=mlp',
               "--load-a=$Weights",'--sims-a=1600','--sims-b=1',
               '--hand-blend-ppo-a=1.0','--cot-ppo-a=2',
               '--games=60','--plies=200','--opening=4','--seed=20261220','--paired-openings',
               "--games-csv=$logDir/_abdepth${d}_60.csv","--csv=$logDir/_abdepth${d}_sum.csv")
    & "$Bin\bench_agent_arena.exe" @args3 2>&1 | Out-File "$logDir/abdepth_${d}.txt" -Encoding utf8
    ("[{0}] ab_depth={1} exit={2} wall={3:N0}s" -f (Get-Date -Format 'HH:mm:ss'), $d, $LASTEXITCODE,
        ((Get-Date) - $t0).TotalSeconds) | Out-File "$logDir/abdepth_${d}_status.txt" -Encoding utf8
}

"SCAN DONE" | Out-File "$logDir/sims_SCAN_DONE.txt" -Encoding utf8
