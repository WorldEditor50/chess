# 2026-12-24  Analysis for batch-3 part 1: P10 (in-batch ratio / p_old refresh) and
#             P11 (batch-wise advantage normalisation). Paired by opening vs vect_base
#             (SAME seed 20261223, same validated config).
# ASCII only (PS 5.1 reads BOM-less UTF-8 as ANSI).
$ErrorActionPreference = 'Continue'
Set-Location 'E:\home\code\chess\chinesechess'

$arms = [ordered]@{
    'vect_base'     = 'build/_ab3_vect_base_120.csv'
    'p10_refresh'   = 'build/_ab3_p10_refresh_120.csv'
    'p11_batchnorm' = 'build/_ab3_p11_batchnorm_120.csv'
}

$rate = @{}; $per = @{}
foreach ($k in $arms.Keys) {
    $csv = $arms[$k]
    if (-not (Test-Path $csv)) { "{0,-14} MISSING" -f $k; continue }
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
    "{0,-14} n={1} W/L/D={2}/{3}/{4} decisive={5} rate={6,5:F1}%" -f $k, $n, $w, $l, $d, ($w + $l), $rate[$k]
}

function PairDiff([string]$a, [string]$b) {
    if (-not ($per.ContainsKey($a) -and $per.ContainsKey($b))) { return }
    $n = [math]::Min($per[$a].Count, $per[$b].Count)
    if ($n -lt 5) { return }
    $d = @(); for ($i = 0; $i -lt $n; $i++) { $d += ($per[$a][$i] - $per[$b][$i]) }
    $m = ($d | Measure-Object -Average).Average
    $sd = 0.0; foreach ($x in $d) { $sd += ($x - $m) * ($x - $m) }
    $sd = [math]::Sqrt($sd / [math]::Max(1, $d.Count - 1)); $se = $sd / [math]::Sqrt($d.Count)
    "{0,-14} - {1,-14} = {2,6:F1}pp  SE {3,4:F1}pp  t={4,6:F2}  95%CI [{5,6:F1},{6,6:F1}]pp  (n={7} openings)" -f
        $a, $b, (100 * $m), (100 * $se), ($m / $se), (100 * ($m - 1.96 * $se)), (100 * ($m + 1.96 * $se)), $n
}

"`n=== paired by opening (same 60 opening pairs as every earlier arm) ==="
PairDiff 'p10_refresh'   'vect_base'
PairDiff 'p11_batchnorm' 'vect_base'

"`n=== real-PPO counters from the training logs (ASCII patterns only) ==="
foreach ($f in @('arm_vect_base_train.txt','arm_p10_refresh_train.txt','arm_p11_batchnorm_train.txt')) {
    $p = "build/$f"
    if (-not (Test-Path $p)) { "{0,-30} MISSING" -f $f; continue }
    $lines = Get-Content $p -Encoding utf8 | Select-String -Pattern 'sampledAction|AWR|p_old'
    foreach ($l in $lines) { "{0,-30} {1}" -f $f, $l.Line.Trim() }
}
