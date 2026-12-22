# 2026-12-24  Analyse the seed-replication matrix: searchQ baseline vs control (4 seeds each)
#            plus the completed 2x2 (advantage baseline x AWR weight).
#
# ASCII-ONLY on purpose: PS 5.1 reads BOM-less UTF-8 as ANSI and a non-ASCII literal can
# swallow the closing quote (see train_pipeline_tjong_2026_12_18.ps1 header).
#
# All numbers are recomputed from the per-game CSV (a_score: +1 win / 0 draw / -1 loss, A view).
#   (1) per arm   : score rate, Wilson 95%, paired t vs 50% (pair = the two games of one opening)
#   (2) per config: mean over seeds, sd, and a two-sample t between configs' seed means
$ErrorActionPreference = 'Continue'
Set-Location 'E:\home\code\chess\chinesechess'

# name -> (csv, config)
$arms = [ordered]@{
    'ctl_s1'   = @('build/_ab3_rl_120.csv',               'control')
    'ctl_s2'   = @('build/_ab3_ct_s2_120.csv',            'control')
    'ctl_s3'   = @('build/_ab3_ct_s3_120.csv',            'control')
    'ctl_s4'   = @('build/_ab3_ct_s4_120.csv',            'control')
    'sq_s1'    = @('build/_ab3_n1_searchq_120.csv',       'searchq')
    'sq_s2'    = @('build/_ab3_sq_s2_120.csv',            'searchq')
    'sq_s3'    = @('build/_ab3_sq_s3_120.csv',            'searchq')
    'sq_s4'    = @('build/_ab3_sq_s4_120.csv',            'searchq')
    'sq_nob'   = @('build/_ab3_sq_no_beta_120.csv',       'searchq_nobeta')
    'sft'      = @('build/_ab3_sft_120.csv',              'sft')
    'awr_s1'   = @('build/_ab3_awr_120.csv',              'awr')
    'awr_s2'   = @('build/_ab3_awr2_120.csv',             'awr')
    'awr_s3'   = @('build/_ab3_n2_awr_s3_120.csv',        'awr')
    'awr_s4'   = @('build/_ab3_n2_awr_s4_120.csv',        'awr')
    'wt_only'  = @('build/_ab3_n4_weight_only_120.csv',   'weight_only')
    'drop_only'= @('build/_ab3_n4_drop_only_120.csv',     'drop_only')
    'c4'       = @('build/_ab3_c4_120.csv',               'critic_every4')
}

$rate = @{}; $per = @{}; $cfg = @{}
foreach ($k in $arms.Keys) {
    $csv = $arms[$k][0]; $cfg[$k] = $arms[$k][1]
    if (-not (Test-Path $csv)) { "{0,-10} MISSING {1}" -f $k, $csv; continue }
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
    $m = ($p | Measure-Object -Average).Average
    $sd = 0.0; foreach ($x in $p) { $sd += ($x - $m) * ($x - $m) }
    $sd = [math]::Sqrt($sd / [math]::Max(1, $p.Count - 1)); $se = $sd / [math]::Sqrt($p.Count)
    $z = 1.959963984540054
    $den = 1.0 + $z * $z / $n
    $ctr = ($r + $z * $z / (2.0 * $n)) / $den
    $half = ($z / $den) * [math]::Sqrt($r * (1 - $r) / $n + $z * $z / (4.0 * $n * $n))
    "{0,-10} {1,-14} n={2} W/L/D={3}/{4}/{5} rate={6,5:F1}% Wilson[{7,4:F1},{8,4:F1}] t50={9,5:F2}" -f
        $k, $cfg[$k], $n, $w, $l, $d, $rate[$k], (100 * [math]::Max(0, $ctr - $half)),
        (100 * [math]::Min(1, $ctr + $half)), (($m - 0.5) / $se)
}

function Pooled([string]$label, [string[]]$keys) {
    $vals = @()
    foreach ($k in $keys) { if ($rate.ContainsKey($k)) { $vals += $rate[$k] } }
    if ($vals.Count -eq 0) { return $null }
    $m = ($vals | Measure-Object -Average).Average
    $sd = 0.0; foreach ($x in $vals) { $sd += ($x - $m) * ($x - $m) }
    $sd = if ($vals.Count -gt 1) { [math]::Sqrt($sd / ($vals.Count - 1)) } else { 0.0 }
    $se = if ($vals.Count -gt 1) { $sd / [math]::Sqrt($vals.Count) } else { [math]::NaN }
    "{0,-14} seeds={1} [{2}] mean={3,5:F1}% sd={4,4:F1}pp se={5,4:F1}pp" -f $label, $vals.Count,
        ((($vals | ForEach-Object { "{0:F1}" -f $_ }) -join ',')), $m, $sd, $se
    return [pscustomobject]@{ mean = $m; sd = $sd; n = $vals.Count }
}

"`n=== pooled over seeds ==="
$ctl = Pooled 'control'   @('ctl_s1','ctl_s2','ctl_s3','ctl_s4')
$sq  = Pooled 'searchq'   @('sq_s1','sq_s2','sq_s3','sq_s4')
$awr = Pooled 'awr'       @('awr_s1','awr_s2','awr_s3','awr_s4')
$sqn = Pooled 'searchq_nob' @('sq_nob')

function TwoSample($A, $B, [string]$na, [string]$nb) {
    if (-not ($A -and $B) -or $A.n -lt 2 -or $B.n -lt 2) { return }
    $df = $A.n + $B.n - 2
    $sp2 = (($A.n - 1) * $A.sd * $A.sd + ($B.n - 1) * $B.sd * $B.sd) / $df
    $seD = [math]::Sqrt($sp2 * (1.0 / $A.n + 1.0 / $B.n))
    $diff = $A.mean - $B.mean
    "{0} vs {1}: {2:F1}% - {3:F1}% = {4,5:F1}pp | pooled sd {5:F1}pp | se {6:F2}pp | t={7,5:F2} | df={8}" -f
        $na, $nb, $A.mean, $B.mean, $diff, [math]::Sqrt($sp2), $seD, ($diff / $seD), $df
}
"`n=== two-sample t across seeds ==="
TwoSample $sq  $ctl 'searchq' 'control'
TwoSample $awr $ctl 'awr'     'control'
"(df=6: t critical 2.45 for p=0.05, 3.71 for p=0.01)"

function PairDiff([string]$a, [string]$b) {
    if (-not ($per.ContainsKey($a) -and $per.ContainsKey($b))) { return }
    $n = [math]::Min($per[$a].Count, $per[$b].Count)
    if ($n -lt 5) { return }
    $d = @(); for ($i = 0; $i -lt $n; $i++) { $d += ($per[$a][$i] - $per[$b][$i]) }
    $m = ($d | Measure-Object -Average).Average
    $sd = 0.0; foreach ($x in $d) { $sd += ($x - $m) * ($x - $m) }
    $sd = [math]::Sqrt($sd / [math]::Max(1, $d.Count - 1)); $se = $sd / [math]::Sqrt($d.Count)
    "{0,-10} - {1,-10} = {2,6:F1}pp  SE {3,4:F1}pp  t={4,5:F2}  95%CI [{5,6:F1},{6,6:F1}]pp" -f
        $a, $b, (100 * $m), (100 * $se), ($m / $se), (100 * ($m - 1.96 * $se)), (100 * ($m + 1.96 * $se))
}
"`n=== 2x2 (advantage baseline x AWR weight), single seed 20261223, paired by opening ==="
PairDiff 'sq_nob' 'ctl_s1'
PairDiff 'sq_nob' 'wt_only'
PairDiff 'sq_s1'  'sq_nob'
PairDiff 'sq_s1'  'wt_only'
PairDiff 'sq_s1'  'ctl_s1'
"`n=== per-opening paired vs control_s1 for every finite arm ==="
foreach ($k in $arms.Keys) { if ($k -ne 'ctl_s1') { PairDiff $k 'ctl_s1' } }
