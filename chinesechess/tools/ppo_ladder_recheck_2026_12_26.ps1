# 2026-12-26  Re-verify the PPO agent's LADDER record (reproduce 2026-12-24/25, docs
# section 15 of agent_strength_eval_2026_12.md) after the GUI-side changes of 12-25
# (BC switch => SFT/RL, clone leaf protocol, model renaming). All of those were meant to
# be behavior-neutral for the bench path, and this run is the check of that claim:
#
#   A. ab DEPTH ladder at our fixed 1600 sims:  ab-1 / ab-2 / ab-3 / ab-4
#   B. OUR sims ladder vs ab-3:                 100 / 400 / (1600 = the ab-3 arm) / 6400
#
# Protocol is copied from tools/ppo_sims_scan_2026_12_24.ps1 + ppo_depth_ladder_2026_12_25.ps1
# verbatim (same weights, same 60 games, same 60 paired openings, same seed 20261220,
# 200-ply cap) so the fresh numbers are directly comparable with the recorded ones, and
# the per-game results are expected to be IDENTICAL (deterministic given the seed).
#
# Each arm writes build/_rc_<tag>_60.csv (per game) + build/_rc_<tag>_sum.csv (summary);
# the recorded twin of each arm keeps its own historical file under build/.
# ASCII only (PS 5.1 decodes BOM-less UTF-8 as ANSI). Out-File everywhere.
param([string]$Bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release',
      [string]$Weights = 'build/_arm_dose_sq_300x1600',
      [switch]$AnalyzeOnly)
$ErrorActionPreference = 'Continue'
Set-Location 'E:\home\code\chess\chinesechess'
$logDir = 'build'

function Run-Arm([string]$tag, [int]$abDepth, [int]$sims) {
    $t0 = Get-Date
    $a = @('--mode=match','--a=ppo','--b=ab',"--depth=$abDepth",'--backbone-ppo-a=mlp',
           "--load-a=$Weights","--sims-a=$sims",'--sims-b=1',
           '--hand-blend-ppo-a=1.0','--cot-ppo-a=2',
           '--games=60','--plies=200','--opening=4','--seed=20261220','--paired-openings',
           "--games-csv=$logDir/_rc_${tag}_60.csv","--csv=$logDir/_rc_${tag}_sum.csv")
    & "$Bin\bench_agent_arena.exe" @a 2>&1 | Out-File "$logDir/rc_${tag}.txt" -Encoding utf8
    ("[{0}] tag={1} ab={2} sims={3} exit={4} wall={5:N0}s" -f (Get-Date -Format 'HH:mm:ss'), $tag,
        $abDepth, $sims, $LASTEXITCODE, ((Get-Date) - $t0).TotalSeconds) |
        Out-File "$logDir/rc_${tag}_status.txt" -Encoding utf8 -Append
    Get-Content "$logDir/rc_${tag}_status.txt" -Encoding utf8 | ForEach-Object { $_ }
}

if (-not $AnalyzeOnly) {
    # ---- A. ab depth ladder at 1600 sims (ab-1 is new; ab-3 doubles as the 1600 point of B)
    Run-Arm 'ab1' 1 1600
    Run-Arm 'ab2' 2 1600
    Run-Arm 'ab3' 3 1600
    Run-Arm 'ab4' 4 1600
    # ---- B. our sims ladder vs ab-3
    Run-Arm 's100' 3 100
    Run-Arm 's400' 3 400
    Run-Arm 's6400' 3 6400
    # ---- C. the two EQUAL-TIME arms (our sims cut down to the opponent's ms/move)
    Run-Arm 'eq2' 2 20
    Run-Arm 'eq3' 3 160
    "RECHECK DONE" | Out-File "$logDir/rc_DONE.txt" -Encoding utf8
}

# ---------------------------------------------------------------- analysis
function Rate([string]$games, [string]$sum) {
    if (-not (Test-Path $games)) { return $null }
    $g = Import-Csv $games
    $w = 0; $d = 0; $l = 0
    foreach ($x in $g) { if ($x.a_score -eq '1') { $w++ } elseif ($x.a_score -eq '-1') { $l++ } else { $d++ } }
    $n = $w + $d + $l
    if ($n -eq 0) { return $null }
    $aMs = 0.0; $bMs = 0.0; $aNodes = 0; $bNodes = 0; $mat = 0.0
    if (Test-Path $sum) {
        $s = Import-Csv $sum
        $aMs = [double]$s[0].a_ms_per_move
        $bMs = [double]$s[0].b_ms_per_move
        $aNodes = [double]$s[0].a_nodes
        $bNodes = [double]$s[0].b_nodes
        $mat = [double]$s[0].a_material_diff_avg
    }
    return [pscustomobject]@{
        n = $n; w = $w; l = $l; d = $d
        rate = 100.0 * ($w + 0.5 * $d) / $n
        a_ms = $aMs; b_ms = $bMs; a_nodes = $aNodes; b_nodes = $bNodes; mat = $mat
    }
}

# Per-opening score vector (our side), 0..1 per game -> 0.5 = draw. Paired by opening.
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

# How many games came out with the same a_score as the recorded run (same seed => expect all)
function SameGames([string]$fresh, [string]$old) {
    if (-not (Test-Path $old)) { return $null }
    $f = Import-Csv $fresh; $o = Import-Csv $old
    if ($f.Count -ne $o.Count) { return "count differs ($($f.Count) vs $($o.Count))" }
    $same = 0; $n = 0
    for ($i = 0; $i -lt $f.Count; $i++) {
        if ($f[$i].opening -eq $o[$i].opening) {
            $n++
            if ($f[$i].a_score -eq $o[$i].a_score) { $same++ }
        }
    }
    return "$same/$n"
}

function PairedT([string]$freshGames, [string]$oldGames, [string]$label) {
    if (-not (Test-Path $freshGames) -or -not (Test-Path $oldGames)) { return }
    $a = PerOpening $freshGames
    $b = PerOpening $oldGames
    $d = @()
    foreach ($k in ($a.Keys | Sort-Object)) { if ($b.ContainsKey($k)) { $d += ($a[$k] - $b[$k]) } }
    if ($d.Count -lt 2) { return }
    $m = ($d | Measure-Object -Average).Average
    $sd = 0.0; foreach ($x in $d) { $sd += ($x - $m) * ($x - $m) }
    $sd = [Math]::Sqrt($sd / [Math]::Max(1, $d.Count - 1))
    $se = $sd / [Math]::Sqrt($d.Count)
    $t = if ($se -gt 0) { $m / $se } else { 0.0 }
    "  paired ({0}) = {1,6:F1}pp  SE {2,4:F1}pp  t={3,6:F2}  (n={4} openings)" -f `
        $label, (100 * $m), (100 * $se), $t, $d.Count
}

"`n=== A. ab DEPTH ladder at our 1600 sims (60 games, 60 paired openings, seed 20261220) ==="
"  arm   fresh-rate   W/L/D      our ms   ab ms   time-ratio   matDiff   recorded-rate   same-games"
$pairs = @(
    @('ab-1', 'build/_rc_ab1_60.csv',  'build/_rc_ab1_sum.csv',  ''),
    @('ab-2', 'build/_rc_ab2_60.csv',  'build/_rc_ab2_sum.csv',  'build/_abdepth2_60.csv'),
    @('ab-3', 'build/_rc_ab3_60.csv',  'build/_rc_ab3_sum.csv',  'build/_sims1600_60.csv'),
    @('ab-4', 'build/_rc_ab4_60.csv',  'build/_rc_ab4_sum.csv',  'build/_abdepth4_60.csv')
)
foreach ($p in $pairs) {
    $r = Rate $p[1] $p[2]
    if (-not $r) { "  {0}  (not run)" -f $p[0]; continue }
    $old = if ($p[3] -ne '') { Rate $p[3] (($p[3] -replace '_60\.csv$', '_sum.csv')) } else { $null }
    $same = if ($p[3] -ne '') { SameGames $p[1] $p[3] } else { 'n/a' }
    $oldRate = if ($old) { "{0,6:F1}%" -f $old.rate } else { '   n/a' }
    "  {0,-5} {1,6:F1}%   {2,2}/{3,2}/{4,2}   {5,7:F1} {6,6:F1}   {7,8:F2}x   {8,7:F3}   {9}   {10}" -f `
        $p[0], $r.rate, $r.w, $r.l, $r.d, $r.a_ms, $r.b_ms,
        ($r.a_ms / [Math]::Max(0.001, $r.b_ms)), $r.mat, $oldRate, $same
}

"`n=== B. OUR sims ladder vs ab-3 (60 games) ==="
"  sims   fresh-rate   W/L/D      our ms   ab ms   recorded-rate   same-games"
foreach ($p in @(
        @('100',  'build/_rc_s100_60.csv',  'build/_rc_s100_sum.csv',  'build/_sims100_60.csv'),
        @('400',  'build/_rc_s400_60.csv',  'build/_rc_s400_sum.csv',  'build/_sims400_60.csv'),
        @('1600', 'build/_rc_ab3_60.csv',   'build/_rc_ab3_sum.csv',   'build/_sims1600_60.csv'),
        @('6400', 'build/_rc_s6400_60.csv', 'build/_rc_s6400_sum.csv', 'build/_sims6400_60.csv'))) {
    $r = Rate $p[1] $p[2]
    if (-not $r) { "  {0,5}  (not run)" -f $p[0]; continue }
    $old = Rate $p[3] (($p[3] -replace '_60\.csv$', '_sum.csv'))
    $same = if ($p[3] -ne '') { SameGames $p[1] $p[3] } else { 'n/a' }
    $oldRate = if ($old) { "{0,6:F1}%" -f $old.rate } else { '   n/a' }
    "  {0,5}  {1,6:F1}%   {2,2}/{3,2}/{4,2}   {5,7:F1} {6,6:F1}   {7}   {8}" -f `
        $p[0], $r.rate, $r.w, $r.l, $r.d, $r.a_ms, $r.b_ms, $oldRate, $same
}

"`n=== C. EQUAL-TIME arms (our sims cut to about the opponent's ms/move) ==="
"  arm        fresh-rate   W/L/D      our ms   ab ms   time-ratio   recorded-rate   same-games"
foreach ($p in @(
        @('ab-2 @20sims',  'build/_rc_eq2_60.csv', 'build/_rc_eq2_sum.csv', 'build/_eq_ab2_s20_60.csv'),
        @('ab-3 @160sims', 'build/_rc_eq3_60.csv', 'build/_rc_eq3_sum.csv', 'build/_eq_ab3_s160_60.csv'),
        @('ab-4 @1600',    'build/_rc_ab4_60.csv', 'build/_rc_ab4_sum.csv', 'build/_abdepth4_60.csv'))) {
    $r = Rate $p[1] $p[2]
    if (-not $r) { "  {0,-13} (not run)" -f $p[0]; continue }
    $old = Rate $p[3] (($p[3] -replace '_60\.csv$', '_sum.csv'))
    $same = SameGames $p[1] $p[3]
    $oldRate = if ($old) { "{0,6:F1}%" -f $old.rate } else { '   n/a' }
    "  {0,-13} {1,6:F1}%   {2,2}/{3,2}/{4,2}   {5,7:F1} {6,6:F1}   {7,8:F2}x   {8}   {9}" -f `
        $p[0], $r.rate, $r.w, $r.l, $r.d, $r.a_ms, $r.b_ms,
        ($r.a_ms / [Math]::Max(0.001, $r.b_ms)), $oldRate, $same
}

"`n=== reproducibility: fresh vs recorded, paired by opening ==="
PairedT 'build/_rc_ab2_60.csv'  'build/_abdepth2_60.csv' 'fresh - recorded, ab-2 @1600'
PairedT 'build/_rc_ab3_60.csv'  'build/_sims1600_60.csv' 'fresh - recorded, ab-3 @1600'
PairedT 'build/_rc_ab4_60.csv'  'build/_abdepth4_60.csv' 'fresh - recorded, ab-4 @1600'
PairedT 'build/_rc_s100_60.csv' 'build/_sims100_60.csv'  'fresh - recorded, sims=100'
PairedT 'build/_rc_s400_60.csv' 'build/_sims400_60.csv'  'fresh - recorded, sims=400'
PairedT 'build/_rc_s6400_60.csv' 'build/_sims6400_60.csv' 'fresh - recorded, sims=6400'
PairedT 'build/_rc_eq2_60.csv'  'build/_eq_ab2_s20_60.csv'  'fresh - recorded, equal-time ab-2 @20'
PairedT 'build/_rc_eq3_60.csv'  'build/_eq_ab3_s160_60.csv' 'fresh - recorded, equal-time ab-3 @160'
"  (a difference of exactly 0pp with same-games = 60/60 means the run reproduced bit for bit;"
"   Rule 3: timings are only comparable inside this one run.)"
