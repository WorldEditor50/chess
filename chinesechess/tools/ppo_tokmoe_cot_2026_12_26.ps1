# 2026-12-26  Is the CoT tier worth anything on the **token-MoE** backbone?
# (ledger section 11 left "token-MoE" as the one empty cell: every earlier CoT reading was
#  measured on the MLP checkpoint build/_arm_dose_sq_300x1600, not on SeqTokenMoe.)
#
# Protocol copied from the section-11 round (EQUAL TOTAL SIMULATIONS, 120 games,
# 60 paired openings x colour swap, seed 20261220, opponent ab-3, plies 200):
#   off  : --cot-ppo-a=0 --sims-a=1750                      (1750 main, no verify)
#   c2   : --cot-ppo-a=2 --sims-a=1400                      (1400 main + 2x175 verify = 1750)
# 1750 is the GUI's own total for this agent with the CoT tier on (PPO_TOKMOE_SIMS 1400
# input + verify 2 x S/8), so "off" is given the same total budget as "c2".
#
# Weights: weights/ppomcts_tokmoe_agent.dat (the GUI's token-MoE checkpoint, 2d pos mode).
# Measured cost of this backbone (same round, 4-game probe): 364.7 ms/move @1750 sims
# (= ~208 us/sim, ~40x the MLP backbone) => 120 games/arm takes tens of minutes.
#
# ASCII only (PS 5.1 reads BOM-less UTF-8 as ANSI). Out-File everywhere.
param([string]$Bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release',
      [string]$Weights = 'weights/ppomcts_tokmoe_agent.dat',
      [int]$Games = 120,
      [switch]$AnalyzeOnly)
$ErrorActionPreference = 'Continue'
Set-Location 'E:\home\code\chess\chinesechess'
$logDir = 'build'

function Run-Arm([string]$tag, [int]$cot, [int]$sims) {
    $t0 = Get-Date
    # NOTE: build "--cot-ppo-a=<n>" from the argument (the first version wrote a fixed 2 at
    # index 8 and then poked "$a[9]" for the off arm -- which is "--sims-a", so the off arm
    # ran with sims=64 (the arena's default) and 120 games finished in 40 s. Fixed here by
    # generating the flag string directly and by printing what was actually passed.)
    $a = @('--mode=match','--a=ppo','--b=ab','--depth=3','--backbone-ppo-a=tok-moe',
           '--pos-ppo-a=2d',"--load-a=$Weights",'--sims-b=1',
           "--cot-ppo-a=$cot","--sims-a=$sims",
           '--hand-blend-ppo-a=1.0',
           "--games=$Games",'--plies=200','--opening=4','--seed=20261220','--paired-openings',
           "--games-csv=$logDir/_tokcot_${tag}_$Games.csv","--csv=$logDir/_tokcot_${tag}_sum.csv")
    ("  args: " + ($a -join ' ')) | Out-File "$logDir/tokcot_${tag}_args.txt" -Encoding utf8
    & "$Bin\bench_agent_arena.exe" @a 2>&1 | Out-File "$logDir/tokcot_${tag}.txt" -Encoding utf8
    ("[{0}] tag={1} cot={2} sims={3} games={4} exit={5} wall={6:N0}s" -f
        (Get-Date -Format 'HH:mm:ss'), $tag, $cot, $sims, $Games, $LASTEXITCODE,
        ((Get-Date) - $t0).TotalSeconds) | Out-File "$logDir/tokcot_${tag}_status.txt" -Encoding utf8
    Get-Content "$logDir/tokcot_${tag}_status.txt" -Encoding utf8 | ForEach-Object { $_ }
}

if (-not $AnalyzeOnly) {
    Run-Arm 'off' 0 1750
    Run-Arm 'c2'  2 1400
    "TOKCOT DONE" | Out-File "$logDir/tokcot_DONE.txt" -Encoding utf8
}

# ---------------------------------------------------------------- analysis
function Rate([string]$games) {
    if (-not (Test-Path $games)) { return $null }
    $g = Import-Csv $games
    $w = 0; $d = 0; $l = 0
    foreach ($x in $g) { if ($x.a_score -eq '1') { $w++ } elseif ($x.a_score -eq '-1') { $l++ } else { $d++ } }
    $n = $w + $d + $l
    if ($n -eq 0) { return $null }
    return [pscustomobject]@{ n = $n; w = $w; l = $l; d = $d; rate = 100.0 * ($w + 0.5 * $d) / $n }
}
function PerOpening([string]$games) {
    $g = Import-Csv $games
    $out = @{}
    foreach ($op in ($g | Select-Object -ExpandProperty opening | Sort-Object -Unique)) {
        $gg = @($g | Where-Object { $_.opening -eq $op })
        $s = 0.0
        foreach ($x in $gg) { $s += if ($x.a_score -eq '1') { 1 } elseif ($x.a_score -eq '-1') { 0 } else { 0.5 } }
        $out[$op] = $s / [Math]::Max(1, $gg.Count)
    }
    return $out
}

$off = Rate "$logDir/_tokcot_off_$Games.csv"
$c2  = Rate "$logDir/_tokcot_c2_$Games.csv"
"=== token-MoE: CoT tier on vs off (equal TOTAL sims 1750, $Games games, ab-3, seed 20261220) ==="
foreach ($pair in @(@('off (1750 main)', $off), @('c2  (1400 + 2x175 verify)', $c2))) {
    $r = $pair[1]
    if ($r) { "  {0,-28} {1,6:F1}%  W/L/D={2}/{3}/{4}" -f $pair[0], $r.rate, $r.w, $r.l, $r.d }
    else { "  {0,-28} (not run)" -f $pair[0] }
}
if ($off -and $c2) {
    $a = PerOpening "$logDir/_tokcot_c2_$Games.csv"
    $b = PerOpening "$logDir/_tokcot_off_$Games.csv"
    $d = @()
    foreach ($k in ($a.Keys | Sort-Object)) { if ($b.ContainsKey($k)) { $d += ($a[$k] - $b[$k]) } }
    $m = ($d | Measure-Object -Average).Average
    $sd = 0.0; foreach ($x in $d) { $sd += ($x - $m) * ($x - $m) }
    $sd = [Math]::Sqrt($sd / [Math]::Max(1, $d.Count - 1))
    $se = $sd / [Math]::Sqrt($d.Count)
    $t = if ($se -gt 0) { $m / $se } else { 0.0 }
    "  paired (c2 - off) = {0,6:F1}pp  SE {1,4:F1}pp  t={2,6:F2}  n={3} openings" -f (100 * $m), (100 * $se), $t, $d.Count
}
"  (verification actually ran? grep '[verify-A]' / '复核' lines in $logDir/tokcot_c2.txt)"
