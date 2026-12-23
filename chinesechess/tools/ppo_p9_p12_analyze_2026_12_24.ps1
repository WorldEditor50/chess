# 2026-12-24  Analysis for the second batch: P9 (VECT) and P12 (beta annealing).
# Recomputes every rate from the per-game CSVs and pairs each arm against vect_base
# (SAME seed 20261223, same config --adv-source=searchq --adv-beta=1.0 --adv-drop-below=0).
# ASCII only (PS 5.1 reads BOM-less UTF-8 as ANSI).
$ErrorActionPreference = 'Continue'
Set-Location 'E:\home\code\chess\chinesechess'

$arms = [ordered]@{
    'vect_base' = 'build/_ab3_vect_base_120.csv'
    'vect_l8'   = 'build/_ab3_vect_l8_120.csv'
    'vect_l16'  = 'build/_ab3_vect_l16_120.csv'
    'beta4'     = 'build/_ab3_beta4_120.csv'          # constant beta=4 (hook was not wired: see ledger 7.3)
    'anneal'    = 'build/_ab3_anneal_b4_1_120.csv'    # beta 4 -> 1 over 100 games (fixed hook)
}

$rate = @{}; $per = @{}
foreach ($k in $arms.Keys) {
    $csv = $arms[$k]
    if (-not (Test-Path $csv)) { "{0,-10} MISSING ({1})" -f $k, $csv; continue }
    $g = Import-Csv $csv
    $w = 0; $d = 0; $l = 0
    foreach ($x in $g) { if ($x.a_score -eq '1') { $w++ } elseif ($x.a_score -eq '-1') { $l++ } else { $d++ } }
    $n = $w + $d + $l
    $r = ($w + 0.5 * $d) / $n
    $rate[$k] = 100.0 * $r
    $p = @()
    foreach ($op in ($g | Select-Object -ExpandProperty opening | Sort-Object -Unique)) {
        $gg = $g | Where-Object { $_.opening -eq $op }
        if ($gg.Count -eq 2) {
            $s = 0.0
            foreach ($x in $gg) { $s += if ($x.a_score -eq '1') { 1 } elseif ($x.a_score -eq '-1') { 0 } else { 0.5 } }
            $p += ($s / 2.0)
        }
    }
    $per[$k] = $p
    $dec = $w + $l
    "{0,-10} n={1} W/L/D={2}/{3}/{4} decisive={5} rate={6,5:F1}%" -f $k, $n, $w, $l, $d, $dec, $rate[$k]
}

function PairDiff([string]$a, [string]$b) {
    if (-not ($per.ContainsKey($a) -and $per.ContainsKey($b))) { return }
    $n = [math]::Min($per[$a].Count, $per[$b].Count)
    if ($n -lt 5) { return }
    $d = @(); for ($i = 0; $i -lt $n; $i++) { $d += ($per[$a][$i] - $per[$b][$i]) }
    $m = ($d | Measure-Object -Average).Average
    $sd = 0.0; foreach ($x in $d) { $sd += ($x - $m) * ($x - $m) }
    $sd = [math]::Sqrt($sd / [math]::Max(1, $d.Count - 1)); $se = $sd / [math]::Sqrt($d.Count)
    "{0,-10} - {1,-10} = {2,6:F1}pp  SE {3,4:F1}pp  t={4,6:F2}  95%CI [{5,6:F1},{6,6:F1}]pp  (n={7} openings)" -f
        $a, $b, (100 * $m), (100 * $se), ($m / $se), (100 * ($m - 1.96 * $se)), (100 * ($m + 1.96 * $se)), $n
}

"`n=== paired by opening (same 60 opening pairs as every earlier arm) ==="
PairDiff 'vect_l8'  'vect_base'
PairDiff 'vect_l16' 'vect_base'
PairDiff 'beta4'    'vect_base'
PairDiff 'anneal'   'vect_base'

"`n=== real-PPO counters from the training logs (ASCII patterns only) ==="
foreach ($f in @('arm_vect_base_train.txt','arm_vect_l8_train.txt','arm_vect_l16_train.txt','arm_beta4_train.txt','arm_anneal_b4_1_train.txt')) {
    $p = "build/$f"
    if (-not (Test-Path $p)) { "{0,-26} MISSING" -f $f; continue }
    $lines = Get-Content $p -Encoding utf8 | Select-String -Pattern 'sampledAction|meanAbs|AWR|beta|horizon'
    foreach ($l in $lines) { "{0,-26} {1}" -f $f, $l.Line.Trim() }
}
