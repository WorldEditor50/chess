# 2026-12-23  Analyse the PPO optimisation matrix from the per-game CSVs.
#
# For every arm CSV it prints: games / W-L-D / score rate / Wilson 95% / paired t vs 50%.
# Then it prints paired-BY-OPENING differences (n=60 openings x 2 games each) against
# two references: the real-PPO control arm and the SFT starting point.
#
# Everything is recomputed from the per-game CSV (a_score: +1 win / 0 draw / -1 loss,
# a_color: 1 = A played red), NOT read from the arena summary.
$ErrorActionPreference = 'Continue'
Set-Location 'E:\home\code\chess\chinesechess'

$arms = [ordered]@{
    'control(真PPO,critic每步)' = 'build/_ab3_rl_120.csv'
    'sft起点'                   = 'build/_ab3_sft_120.csv'
    'c4(critic-every=4)'        = 'build/_ab3_c4_120.csv'
    'awr_s1(seed=20261223)'     = 'build/_ab3_awr_120.csv'
    'awr_s2(seed=20261225)'     = 'build/_ab3_awr2_120.csv'
    'n4_drop_only'              = 'build/_ab3_n4_drop_only_120.csv'
    'n4_weight_only'            = 'build/_ab3_n4_weight_only_120.csv'
    'n1_searchq'                = 'build/_ab3_n1_searchq_120.csv'
    'n2_awr_s3(seed=20261226)'  = 'build/_ab3_n2_awr_s3_120.csv'
    'n2_awr_s4(seed=20261227)'  = 'build/_ab3_n2_awr_s4_120.csv'
    'n3_dose(200x800)'          = 'build/_ab3_n3_dose_120.csv'
}

$data = @{}      # arm -> per-opening mean score (0..1)
$rows = @()
foreach ($k in $arms.Keys) {
    if (-not (Test-Path $arms[$k])) { $rows += ("{0,-26} MISSING ({1})" -f $k, $arms[$k]); continue }
    $g = Import-Csv $arms[$k]
    $w = 0; $d = 0; $l = 0; $trunc = 0
    foreach ($x in $g) {
        if ($x.a_score -eq '1') { $w++ } elseif ($x.a_score -eq '-1') { $l++ } else { $d++ }
        if ($x.truncated -eq '1') { $trunc++ }
    }
    $n = $w + $d + $l
    $rate = ($w + 0.5 * $d) / $n
    # Wilson 95%
    $z = 1.959963984540054
    $den = 1.0 + $z * $z / $n
    $ctr = ($rate + $z * $z / (2.0 * $n)) / $den
    $half = ($z / $den) * [math]::Sqrt($rate * (1.0 - $rate) / $n + $z * $z / (4.0 * $n * $n))
    $lo = [math]::Max(0.0, $ctr - $half); $hi = [math]::Min(1.0, $ctr + $half)
    # paired t vs 50% (pair the two games of each opening)
    $per = @()
    foreach ($op in ($g | Select-Object -ExpandProperty opening | Sort-Object -Unique)) {
        $gg = $g | Where-Object { $_.opening -eq $op }
        if ($gg.Count -eq 2) {
            $s = 0.0
            foreach ($x in $gg) { $s += if ($x.a_score -eq '1') { 1 } elseif ($x.a_score -eq '-1') { 0 } else { 0.5 } }
            $per += ($s / 2.0)
        }
    }
    $data[$k] = $per
    $m = ($per | Measure-Object -Average).Average
    $sd = 0.0; foreach ($x in $per) { $sd += ($x - $m) * ($x - $m) }
    $sd = [math]::Sqrt($sd / ([math]::Max(1, $per.Count - 1)))
    $se = $sd / [math]::Sqrt($per.Count)
    $t50 = ($m - 0.5) / $se
    $rows += ("{0,-26} n={1,3} W/L/D={2,2}/{3,2}/{4,2} trunc={5,2} rate={6,5:F1}% Wilson[{7,4:F1},{8,4:F1}] paired_t50={9,5:F2}" -f
        $k, $n, $w, $l, $d, $trunc, (100 * $rate), (100 * $lo), (100 * $hi), $t50)
}
$rows | ForEach-Object { $_ }

function PairDiff([string]$a, [string]$b) {
    if (-not ($data.ContainsKey($a) -and $data.ContainsKey($b))) { return }
    $n = [math]::Min($data[$a].Count, $data[$b].Count)
    if ($n -lt 5) { return }
    $d = @(); for ($i = 0; $i -lt $n; $i++) { $d += ($data[$a][$i] - $data[$b][$i]) }
    $m = ($d | Measure-Object -Average).Average
    $sd = 0.0; foreach ($x in $d) { $sd += ($x - $m) * ($x - $m) }
    $sd = [math]::Sqrt($sd / [math]::Max(1, $d.Count - 1))
    $se = $sd / [math]::Sqrt($d.Count)
    $t = $m / $se
    ("{0,-26} - {1,-26} = {2,6:F1}pp  SE {3,4:F1}pp  t={4,5:F2}  95%CI [{5,6:F1},{6,6:F1}]pp" -f
        $a, $b, (100 * $m), (100 * $se), $t, (100 * ($m - 1.96 * $se)), (100 * ($m + 1.96 * $se)))
}

"`n--- paired-by-opening differences vs CONTROL (real PPO, critic every step) ---"
foreach ($k in $arms.Keys) {
    if ($k -eq 'control(真PPO,critic每步)') { continue }
    PairDiff $k 'control(真PPO,critic每步)'
}
"`n--- paired-by-opening differences vs the AWR seed-1 arm (44.6%) ---"
foreach ($k in $arms.Keys) {
    if ($k -eq 'awr_s1(seed=20261223)') { continue }
    PairDiff $k 'awr_s1(seed=20261223)'
}
"`n--- paired-by-opening differences vs SFT start ---"
foreach ($k in $arms.Keys) {
    if ($k -eq 'sft起点') { continue }
    PairDiff $k 'sft起点'
}
