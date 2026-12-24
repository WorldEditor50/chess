# 2026-12-24  Analysis for batch-3 part 2 (eval-only arms on the SAME checkpoint):
#             S3 root alpha-beta verification / S4 candidate-band k scan / M4 long-check rule.
#   base = build/_ab3_dose_sq_300x1600_120.csv  (the production-profile reading of the very
#          same weights: 47.9%, 120 games, same 60 paired openings, seed 20261220)
# ASCII only (PS 5.1 reads BOM-less UTF-8 as ANSI).
$ErrorActionPreference = 'Continue'
Set-Location 'E:\home\code\chess\chinesechess'

$arms = [ordered]@{
    'base'     = 'build/_ab3_dose_sq_300x1600_120.csv'
    's3_k3_d2' = 'build/_ab3_s3_k3_d2_120.csv'
    's4_k2'    = 'build/_ab3_s4_k2_120.csv'
    's4_k8'    = 'build/_ab3_s4_k8_120.csv'
    'm4_on'    = 'build/_ab3_m4_on_120.csv'
}

$rate = @{}; $per = @{}
foreach ($k in $arms.Keys) {
    $csv = $arms[$k]
    if (-not (Test-Path $csv)) { "{0,-10} MISSING" -f $k; continue }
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
    "{0,-10} n={1} W/L/D={2}/{3}/{4} decisive={5} rate={6,5:F1}%" -f $k, $n, $w, $l, $d, ($w + $l), $rate[$k]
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

"`n=== paired by opening (all arms share the same 60 openings) ==="
PairDiff 's3_k3_d2' 'base'
PairDiff 's4_k2'    'base'
PairDiff 's4_k8'    'base'
PairDiff 'm4_on'    'base'

"`n=== wall clock (ms/move) + rule/guard counters from the eval logs ==="
foreach ($k in $arms.Keys) {
    $log = "build/arm_${k}_eval.txt"
    if ($k -eq 'base') { $log = 'build/dose_sq_300x1600_eval.txt' }
    if (-not (Test-Path $log)) { continue }
    $c = Get-Content $log -Encoding utf8 | Select-String -Pattern 'ms/步|A 根层AB复核|长将|规则'
    $last = ($c | Select-Object -Last 1)
    if ($last) { "{0,-10} {1}" -f $k, $last.Line.Trim() }
}
