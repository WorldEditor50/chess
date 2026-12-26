# 2026-12-26  Analysis for the "deeper CoT" batch (phase 0 baseline + phase 1 deepened arms).
#
# Every arm is EVAL-ONLY on the SAME checkpoint (build/_arm_dose_sq_300x1600), 120 games,
# 60 paired openings, seed=20261220, ab-3 -- so arms are paired opening-by-opening.
#
#   off      : --cot-ppo-a=0 --sims-a=1600                     total 1600
#   c2_eq    : --cot-ppo-a=2 --sims-a=1280                     total 1600 (production tier)
#   v240_c2  : --cot-ppo-a=2 --sims-a=1120 --cot-verify-sims=240  total 1600
#   v320_c2  : --cot-ppo-a=2 --sims-a=960  --cot-verify-sims=320  total 1600
#   v640_c2  : --cot-ppo-a=2 --sims-a=320  --cot-verify-sims=640  total 1600
#   c4_v160  : --cot-ppo-a=2 --sims-a=960  --cot-verify-sims=160 --cot-verify-cands=4  total 1600
#   prod_ref : the recorded production reading (--cot-ppo-a=2 --sims-a=1600, total 2000)
#              = build/_ab3_dose_sq_300x1600_120.csv  (NOT an equal-budget arm!)
#
# ASCII only (PS 5.1 reads BOM-less UTF-8 as ANSI). Missing arms are skipped, so the same
# script re-runs after phase 1 finishes.
$ErrorActionPreference = 'Continue'
Set-Location 'E:\home\code\chess\chinesechess'

$arms = [ordered]@{
    'off'      = 'build/_cotdeep_off_120.csv'
    'c2_eq'    = 'build/_cotdeep_c2_eq_120.csv'
    'v240_c2'  = 'build/_cotdeep_v240_c2_120.csv'
    'v320_c2'  = 'build/_cotdeep_v320_c2_120.csv'
    'v640_c2'  = 'build/_cotdeep_v640_c2_120.csv'
    'c4_v160'  = 'build/_cotdeep_c4_v160_120.csv'
    'off_2000' = 'build/_cotdeep_off_2000_120.csv'
    'prod_ref' = 'build/_ab3_dose_sq_300x1600_120.csv'
}

$rate = @{}; $per = @{}; $dec = @{}
foreach ($k in $arms.Keys) {
    $csv = $arms[$k]
    if (-not (Test-Path $csv)) { "{0,-9} MISSING" -f $k; continue }
    $g = Import-Csv $csv
    $w = 0; $d = 0; $l = 0
    foreach ($x in $g) { if ($x.a_score -eq '1') { $w++ } elseif ($x.a_score -eq '-1') { $l++ } else { $d++ } }
    $n = $w + $d + $l
    $r = ($w + 0.5 * $d) / $n
    $rate[$k] = 100.0 * $r
    $dec[$k] = $w + $l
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
    "{0,-9} n={1} W/L/D={2}/{3}/{4} decisive={5} rate={6,5:F1}%" -f $k, $n, $w, $l, $d, ($w + $l), $rate[$k]
}

function PairDiff([string]$a, [string]$b) {
    if (-not ($per.ContainsKey($a) -and $per.ContainsKey($b))) { return }
    $n = [math]::Min($per[$a].Count, $per[$b].Count)
    if ($n -lt 5) { return }
    $d = @(); for ($i = 0; $i -lt $n; $i++) { $d += ($per[$a][$i] - $per[$b][$i]) }
    $m = ($d | Measure-Object -Average).Average
    $sd = 0.0; foreach ($x in $d) { $sd += ($x - $m) * ($x - $m) }
    $sd = [math]::Sqrt($sd / [math]::Max(1, $d.Count - 1)); $se = $sd / [math]::Sqrt($d.Count)
    "{0,-9} - {1,-9} = {2,6:F1}pp  SE {3,4:F1}pp  t={4,6:F2}  95%CI [{5,6:F1},{6,6:F1}]pp  (n={7} openings)" -f
        $a, $b, (100 * $m), (100 * $se), ($m / $se), (100 * ($m - 1.96 * $se)), (100 * ($m + 1.96 * $se)), $n
}

"`n=== paired by opening (all arms share the same 60 openings) ==="
PairDiff 'c2_eq'   'off'
PairDiff 'v240_c2' 'c2_eq'
PairDiff 'v320_c2' 'c2_eq'
PairDiff 'v640_c2' 'c2_eq'
PairDiff 'c4_v160' 'c2_eq'
"`n=== vs the 'no thinking chain at all' control ==="
PairDiff 'v240_c2' 'off'
PairDiff 'v320_c2' 'off'
PairDiff 'v640_c2' 'off'
PairDiff 'c4_v160' 'off'
"`n=== vs the recorded production reading (NOT equal budget: total 2000 vs 1600) ==="
PairDiff 'off'     'prod_ref'
PairDiff 'c2_eq'   'prod_ref'
"`n=== the sim-count control: does 'more simulations' alone explain the production reading? ==="
PairDiff 'off_2000' 'off'
PairDiff 'off_2000' 'prod_ref'
PairDiff 'off_2000' 'c2_eq'

"`n=== wall clock (ms/move) + verify counters from the eval logs ==="
# NOTE: patterns must be ASCII-only -- PS 5.1 reads this BOM-less file as ANSI, so a
# Chinese literal in -Pattern would be mojibake and never match (the bench prints the
# verify readout with the ASCII tags [verify-A] / [verify-B] for exactly this reason).
foreach ($k in $arms.Keys) {
    $log = "build/cotdeep_${k}_eval.txt"
    if ($k -eq 'prod_ref') { $log = 'build/dose_sq_300x1600_eval.txt' }
    if (-not (Test-Path $log)) { continue }
    # 'ms/.*-> B' = only the summary timing line (per-game lines have no '->');
    # '[verify-' = only the verify readout (new bench binary).
    $c = Get-Content $log -Encoding utf8 | Select-String -Pattern 'ms/.*-> B|\[verify-A\]'
    foreach ($line in $c) { "{0,-9} {1}" -f $k, $line.Line.Trim() }
}
