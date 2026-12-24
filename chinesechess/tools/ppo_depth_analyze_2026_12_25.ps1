# 2026-12-25  Analysis for the search-depth batch (round 2).
# Reads BOTH rounds of depth readings from the per-arm summary CSVs and prints:
#   (1) our sims ladder vs ab-3      (round 1: 100/400/1600/6400 + round 2: 12800)
#   (2) the ab depth ladder at 1600  (round 1: ab-2/3/4)
#   (3) the EQUAL-TIME table         (each ab depth vs our sims that cost about the same ms)
#   (4) the deeper-training-label arm (deep6400) vs the validated base, paired by opening
# ASCII only (PS 5.1 reads BOM-less UTF-8 as ANSI).
$ErrorActionPreference = 'Continue'
Set-Location 'E:\home\code\chess\chinesechess'

function Rate([string]$csv) {
    if (-not (Test-Path $csv)) { return $null }
    $g = Import-Csv $csv
    $w = 0; $d = 0; $l = 0
    foreach ($x in $g) { if ($x.a_score -eq '1') { $w++ } elseif ($x.a_score -eq '-1') { $l++ } else { $d++ } }
    $n = $w + $d + $l
    if ($n -eq 0) { return $null }
    $s = Import-Csv ($csv -replace '_120\.csv$','_sum.csv')
    return [pscustomobject]@{
        n = $n; w = $w; l = $l; d = $d
        rate = 100.0 * ($w + 0.5 * $d) / $n
        a_ms = if ($s) { [double]$s[0].a_ms_per_move } else { 0 }
        b_ms = if ($s) { [double]$s[0].b_ms_per_move } else { 0 }
    }
}

"=== (1) OUR sims ladder vs ab-3 (60 games, seed 20261220, weights _arm_dose_sq_300x1600) ==="
foreach ($s in @(100, 400, 1600, 6400)) {
    $r = Rate "build/_sims${s}_60.csv"
    if ($r) { "  sims={0,5}  rate={1,6:F1}%  W/L/D={2}/{3}/{4}  our {5,7:F1} ms/move  ab-3 {6,5:F1} ms" -f $s, $r.rate, $r.w, $r.l, $r.d, $r.a_ms, $r.b_ms }
}
$r = Rate 'build/_ab3_s12800_60.csv'
if ($r) { "  sims=12800  rate={0,6:F1}%  W/L/D={1}/{2}/{3}  our {4,7:F1} ms/move  ab-3 {5,5:F1} ms" -f $r.rate, $r.w, $r.l, $r.d, $r.a_ms, $r.b_ms }
else { "  sims=12800  (not run yet)" }

"`n=== (2) ab depth ladder at OUR 1600 sims (60 games) ==="
foreach ($d in @(2, 3, 4)) {
    $csv = if ($d -eq 3) { 'build/_sims1600_60.csv' } else { "build/_abdepth${d}_60.csv" }
    $r = Rate $csv
    if ($r) { "  ab-{0}  rate={1,6:F1}%  W/L/D={2}/{3}/{4}  our {5,7:F1} ms  ab {6,7:F1} ms" -f $d, $r.rate, $r.w, $r.l, $r.d, $r.a_ms, $r.b_ms }
}

"`n=== (3) EQUAL-TIME table: our side given the same ms/move as the ab opponent ==="
foreach ($pair in @(@('ab-2','build/_eq_ab2_s20_60.csv'), @('ab-3','build/_eq_ab3_s160_60.csv'), @('ab-4','build/_sims1600_60.csv'))) {
    $r = Rate $pair[1]
    if ($r) { "  vs {0}  rate={1,6:F1}%  W/L/D={2}/{3}/{4}  our {5,7:F1} ms  ab {6,7:F1} ms" -f $pair[0], $r.rate, $r.w, $r.l, $r.d, $r.a_ms, $r.b_ms }
    else { "  vs {0}  (not run yet)" -f $pair[0] }
}

"`n=== (4) deeper TRAINING labels: --sims=6400 in self-play vs the validated base ==="
$base = Rate 'build/_ab3_vect_base_120.csv'      # 45.4%, seed 20261223, --sims=400 labels
$deep = Rate 'build/_ab3_deep6400_120.csv'       # same seed, --sims=6400 labels
foreach ($pr in @(@('base (labels @400 sims)',$base), @('deep (labels @6400 sims)',$deep))) {
    $r = $pr[1]
    if ($r) { "  {0,-28} rate={1,6:F1}%  W/L/D={2}/{3}/{4}" -f $pr[0], $r.rate, $r.w, $r.l, $r.d }
    else { "  {0,-28} (not run yet)" -f $pr[0] }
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
