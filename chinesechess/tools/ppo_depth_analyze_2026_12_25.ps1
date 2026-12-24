# 2026-12-25  Analysis for the search-depth batch (round 2).
# Reads BOTH rounds of depth readings from the per-arm summary CSVs and prints:
#   (1) our sims ladder vs ab-3      (round 1: 100/400/1600/6400 + round 2: 12800)
#   (2) the ab depth ladder at 1600  (round 1: ab-2/3/4)
#   (3) the EQUAL-TIME table         (each ab depth vs our sims that cost about the same ms)
#   (4) the deeper-training-label arm (deep6400) vs the validated base, paired by opening
#
# NOTE: every arm has its own CSV pair (games CSV + sum CSV). The first version of this
# script derived the sum path by string replacement and used the ab-3 ladder CSV for the
# ab-4 row => two wrong readings (ms printed 0.0, and "equal time vs ab-4" was really the
# ab-3 arm). Both are fixed here by naming the pair explicitly.
# ASCII only (PS 5.1 reads BOM-less UTF-8 as ANSI).
$ErrorActionPreference = 'Continue'
Set-Location 'E:\home\code\chess\chinesechess'

function Rate([string]$games, [string]$sum) {
    if (-not (Test-Path $games)) { return $null }
    $g = Import-Csv $games
    $w = 0; $d = 0; $l = 0
    foreach ($x in $g) { if ($x.a_score -eq '1') { $w++ } elseif ($x.a_score -eq '-1') { $l++ } else { $d++ } }
    $n = $w + $d + $l
    if ($n -eq 0) { return $null }
    $aMs = 0.0; $bMs = 0.0
    if (Test-Path $sum) {
        $s = Import-Csv $sum
        $aMs = [double]$s[0].a_ms_per_move
        $bMs = [double]$s[0].b_ms_per_move
    }
    return [pscustomobject]@{
        n = $n; w = $w; l = $l; d = $d
        rate = 100.0 * ($w + 0.5 * $d) / $n
        a_ms = $aMs; b_ms = $bMs
    }
}

"=== (1) OUR sims ladder vs ab-3 (60 games, seed 20261220, weights _arm_dose_sq_300x1600) ==="
foreach ($pair in @(
        @('100',   'build/_sims100_60.csv',  'build/_sims100_sum.csv'),
        @('400',   'build/_sims400_60.csv',  'build/_sims400_sum.csv'),
        @('1600',  'build/_sims1600_60.csv', 'build/_sims1600_sum.csv'),
        @('6400',  'build/_sims6400_60.csv', 'build/_sims6400_sum.csv'),
        @('12800', 'build/_ab3_s12800_60.csv', 'build/_ab3_s12800_sum.csv'))) {
    $r = Rate $pair[1] $pair[2]
    if ($r) { "  sims={0,5}  rate={1,6:F1}%  W/L/D={2}/{3}/{4}  our {5,7:F1} ms/move  ab-3 {6,5:F1} ms" -f $pair[0], $r.rate, $r.w, $r.l, $r.d, $r.a_ms, $r.b_ms }
    else { "  sims={0,5}  (not run)" -f $pair[0] }
}

"`n=== (2) ab depth ladder at OUR 1600 sims (60 games) ==="
foreach ($pair in @(
        @('ab-2', 'build/_abdepth2_60.csv', 'build/_abdepth2_sum.csv'),
        @('ab-3', 'build/_sims1600_60.csv', 'build/_sims1600_sum.csv'),
        @('ab-4', 'build/_abdepth4_60.csv', 'build/_abdepth4_sum.csv'))) {
    $r = Rate $pair[1] $pair[2]
    if ($r) { "  {0}  rate={1,6:F1}%  W/L/D={2}/{3}/{4}  our {5,7:F1} ms  ab {6,7:F1} ms  (time ratio {7:F2}x)" -f $pair[0], $r.rate, $r.w, $r.l, $r.d, $r.a_ms, $r.b_ms, ($r.a_ms / [Math]::Max(0.001, $r.b_ms)) }
}

"`n=== (3) EQUAL-TIME table: our side given the same ms/move as the ab opponent ==="
foreach ($pair in @(
        @('ab-2', 'build/_eq_ab2_s20_60.csv',  'build/_eq_ab2_s20_sum.csv'),
        @('ab-3', 'build/_eq_ab3_s160_60.csv', 'build/_eq_ab3_s160_sum.csv'),
        @('ab-4', 'build/_abdepth4_60.csv',    'build/_abdepth4_sum.csv'))) {
    $r = Rate $pair[1] $pair[2]
    if ($r) { "  vs {0}  rate={1,6:F1}%  W/L/D={2}/{3}/{4}  our {5,7:F1} ms  ab {6,7:F1} ms  (time ratio {7:F2}x)" -f $pair[0], $r.rate, $r.w, $r.l, $r.d, $r.a_ms, $r.b_ms, ($r.a_ms / [Math]::Max(0.001, $r.b_ms)) }
    else { "  vs {0}  (not run)" -f $pair[0] }
}

"`n=== (4) deeper TRAINING labels: --sims=6400 in self-play vs the validated base ==="
$base = Rate 'build/_ab3_vect_base_120.csv' 'build/_ab3_vect_base_sum.csv'
$deep = Rate 'build/_ab3_deep6400_120.csv'  'build/_ab3_deep6400_sum.csv'
foreach ($pr in @(@('base (labels @400 sims)',$base), @('deep (labels @6400 sims)',$deep))) {
    $r = $pr[1]
    if ($r) { "  {0,-28} rate={1,6:F1}%  W/L/D={2}/{3}/{4}  our {5,7:F1} ms" -f $pr[0], $r.rate, $r.w, $r.l, $r.d, $r.a_ms }
    else { "  {0,-28} (not run)" -f $pr[0] }
}
if ($base -and $deep) {
    foreach ($name in @('base','deep')) {
        $csv = if ($name -eq 'base') { 'build/_ab3_vect_base_120.csv' } else { 'build/_ab3_deep6400_120.csv' }
        $g = Import-Csv $csv
        $p = @()
        foreach ($op in ($g | Select-Object -ExpandProperty opening | Sort-Object -Unique)) {
            $gg = $g | Where-Object { $_.opening -eq $op }
            if ($gg.Count -eq 2) {
                $s = 0.0
                foreach ($x in $gg) { $s += if ($x.a_score -eq '1') { 1 } elseif ($x.a_score -eq '-1') { 0 } else { 0.5 } }
                $p += ($s / 2.0)
            }
        }
        Set-Variable -Name ("per_" + $name) -Value $p
    }
    $n = [math]::Min($per_base.Count, $per_deep.Count)
    $d = @(); for ($i = 0; $i -lt $n; $i++) { $d += ($per_deep[$i] - $per_base[$i]) }
    $m = ($d | Measure-Object -Average).Average
    $sd = 0.0; foreach ($x in $d) { $sd += ($x - $m) * ($x - $m) }
    $sd = [math]::Sqrt($sd / [math]::Max(1, $d.Count - 1)); $se = $sd / [math]::Sqrt($d.Count)
    "  paired (deep - base) = {0,6:F1}pp  SE {1,4:F1}pp  t={2,6:F2}  95%CI [{3,6:F1},{4,6:F1}]pp  (n={5} openings)" -f `
        (100 * $m), (100 * $se), ($m / $se), (100 * ($m - 1.96 * $se)), (100 * ($m + 1.96 * $se)), $n
}

"`n=== training logs: real-PPO counters (deep6400 vs base) ==="
foreach ($f in @('arm_vect_base_train.txt','arm_deep6400_train.txt')) {
    $p = "build/$f"
    if (-not (Test-Path $p)) { "  {0,-26} MISSING" -f $f; continue }
    $lines = Get-Content $p -Encoding utf8 | Select-String -Pattern 'sampledAction|AWR'
    foreach ($l in $lines) { "  {0,-26} {1}" -f $f, $l.Line.Trim() }
}
