# 2026-12-24  P2 A/B: do the two "search cannot see capture sequences" guards help?
#
#   Fixed: weights build/_arm_dose_sq_300x1600, opponent ab-3, 1600 sims, 60 paired openings
#          (seed 20261220), 200-ply cap.  SAME settings as the sims-scan baseline (48.3%).
#   Arms:  A  baseline (no guard)          -- reference = the 48.3% of the sims scan
#          B  --leaf-mate1-ppo-a=1         (leaf mate-in-1 terminal detection)
#          C  --root-guard-ppo-a=1         (root: do not walk into mate-in-1)
#          D  both
# Also measures the WALL-CLOCK cost of each guard (the arena prints A ms/move).
#
# ASCII only; Out-File everywhere.
param([string]$Bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release',
      [string]$Weights = 'build/_arm_dose_sq_300x1600')
$ErrorActionPreference = 'Continue'
Set-Location 'E:\home\code\chess\chinesechess'
$logDir = 'build'

function RunArm([string]$name, [string[]]$extra) {
    $t0 = Get-Date
    $args2 = @('--mode=match','--a=ppo','--b=ab','--depth=3','--backbone-ppo-a=mlp',
               "--load-a=$Weights",'--sims-a=1600','--sims-b=1',
               '--hand-blend-ppo-a=1.0','--cot-ppo-a=2',
               '--games=60','--plies=200','--opening=4','--seed=20261220','--paired-openings',
               "--games-csv=$logDir/_p2_${name}_60.csv","--csv=$logDir/_p2_${name}_sum.csv") + $extra
    & "$Bin\bench_agent_arena.exe" @args2 2>&1 | Out-File "$logDir/p2_${name}.txt" -Encoding utf8
    ("[{0}] p2 {1} exit={2} wall={3:N0}s" -f (Get-Date -Format 'HH:mm:ss'), $name, $LASTEXITCODE,
        ((Get-Date) - $t0).TotalSeconds) | Out-File "$logDir/p2_${name}_status.txt" -Encoding utf8
}

RunArm 'base'   @()
RunArm 'leaf'   @('--leaf-mate1-ppo-a=1')
RunArm 'guard'  @('--root-guard-ppo-a=1')
RunArm 'both'   @('--leaf-mate1-ppo-a=1','--root-guard-ppo-a=1')

"P2 DONE" | Out-File "$logDir/p2_DONE.txt" -Encoding utf8
