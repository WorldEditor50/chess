# 2026-12-20  R16: >=300-game verdict for the conv arm (settling the 120-game T43 reading)
#
# Why this script exists: T43 measured four conv arms over 120 games vs ABAgent depth 3
#   base 37.9% / noattn 40.0% / attn 41.2% / warm 37.9%  (sims-a=1600, cot=2, hand-blend=1.0)
# and the CI was +-9pp with every arm overlapping, so neither "did BC help" nor "does the
# spatial attention help" could be answered (docs/tjong_style_training_2026_12.md R16).
# This script runs the same protocol at >=300 games per arm.
#
# Two protocols:
#   1) -Arm <name>  (default): one arm vs ab-3, 300 games, same protocol as T43 so the new
#      reading continues that series. Cost on an idle machine: ~35-50 min per arm.
#   2) -Head2Head: attn vs noattn, paired openings, 300 games.
#      Needs the per-agent spatial-attention switch (R14, 2026-12-20): before that the flag
#      was a process-wide env var, so a conv+attn arm and a conv arm could not coexist
#      (the attention-ON side would reject the other side's checkpoint).
#      WARNING measured cost: ~3.3 min/game => 300 games is ~16 h. Prefer protocol 1,
#      or run it overnight.
#
# Usage:
#   powershell -NoProfile -File chinesechess/tools/arena_r16_conv300_2026_12_20.ps1 -Arm attn
#   powershell -NoProfile -File chinesechess/tools/arena_r16_conv300_2026_12_20.ps1 -Head2Head
#
# NOTE keep this file ASCII-only: Windows PowerShell 5.1 reads .ps1 as ANSI, and CJK
# mojibake in comments can break the parser (that is why the comments here are English).
param(
    [string]$Arm = 'noattn',
    [switch]$Head2Head,
    [int]$Games = 300,
    [int]$Seed = 20261220
)
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$tag = if ($Head2Head) { 'h2h_attn_vs_noattn' } else { $Arm }
$log = Join-Path $env:TEMP ("r16_" + $tag + ".log")
$csv = "weights/_t_r16_" + $tag + "_$Games.csv"
Set-Location $bin

foreach ($n in 'CHESS_CONV_SPATIAL_ATTN','CHESS_EVAL_WEIGHTS','CHESS_PPO_HAND_BLEND','CHESS_PPO_CPUCT') {
    Remove-Item ("Env:" + $n) -ErrorAction SilentlyContinue
}

"=== R16 conv 300-game verdict: arm=$tag games=$Games seed=$Seed start=$(Get-Date -Format o) ===" |
    Out-File -FilePath $log -Append -Encoding utf8
$sw = [System.Diagnostics.Stopwatch]::StartNew()

if ($Head2Head) {
    # attn(A) vs noattn(B), each side loads its own checkpoint (per-agent switch, R14)
    $out = & .\bench_agent_arena.exe --mode=match --a=ppo --b=ppo `
        '--backbone-ppo-a=conv' '--backbone-ppo-b=conv' `
        '--spatial-attn-ppo-a=1' '--spatial-attn-ppo-b=0' `
        '--load-a=weights/_t41_conv_attn' '--load-b=weights/_t41_conv_noattn' `
        '--sims=1600' '--hand-blend-ppo-a=1.0' '--hand-blend-ppo-b=1.0' `
        '--cot-ppo-a=2' '--cot-ppo-b=2' "--games=$Games" '--plies=200' '--opening=4' `
        "--seed=$Seed" '--paired-openings' "--games-csv=$csv" 2>&1
} else {
    switch ($Arm) {
        'base'   { $w = '../../weights/ppomcts_conv_agent.dat'; $attn = '0' }
        'noattn' { $w = 'weights/_t41_conv_noattn'; $attn = '0' }
        'attn'   { $w = 'weights/_t41_conv_attn';   $attn = '1' }
        'warm'   { $w = 'weights/_t41_conv_warm';   $attn = '0' }
        default  { Write-Host "unknown arm $Arm (base|noattn|attn|warm)"; exit 2 }
    }
    # one arm vs ab-3: exactly the T43 protocol, only the game count is raised to 300
    $out = & .\bench_agent_arena.exe --mode=match --a=ppo --b=ab '--depth=3' `
        "--games=$Games" '--sims-a=1600' '--sims-b=1' '--plies=200' '--opening=4' `
        "--seed=$Seed" '--paired-openings' '--backbone-ppo-a=conv' "--load-a=$w" `
        "--spatial-attn-ppo-a=$attn" '--hand-blend-ppo-a=1.0' '--cot-ppo-a=2' `
        "--games-csv=$csv" 2>&1
}

"arm=$tag wall=$([math]::Round($sw.Elapsed.TotalMinutes,1))min exit=$LASTEXITCODE" |
    Out-File -FilePath $log -Append -Encoding utf8
$out | Out-File -FilePath $log -Append -Encoding utf8
Write-Host ("done " + $tag + " -> " + $log)
