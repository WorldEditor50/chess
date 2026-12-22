# 2026-12-24  Final analysis of the whole PPOMCTS real-PPO line: 21 arms, 2520 games.
# ASCII only (PS 5.1 reads BOM-less UTF-8 as ANSI). All numbers recomputed from per-game CSVs.
$ErrorActionPreference = 'Continue'
Set-Location 'E:\home\code\chess\chinesechess'

$arms = [ordered]@{
    'ctl_s1'  = @('build/_ab3_rl_120.csv',            'control')
    'ctl_s2'  = @('build/_ab3_ct_s2_120.csv',         'control')
    'ctl_s3'  = @('build/_ab3_ct_s3_120.csv',         'control')
    'ctl_s4'  = @('build/_ab3_ct_s4_120.csv',         'control')
    'sqw_s1'  = @('build/_ab3_n1_searchq_120.csv',    'searchq_wt')
    'sqw_s2'  = @('build/_ab3_sq_s2_120.csv',         'searchq_wt')
    'sqw_s3'  = @('build/_ab3_sq_s3_120.csv',         'searchq_wt')
    'sqw_s4'  = @('build/_ab3_sq_s4_120.csv',         'searchq_wt')
    'sqn_s1'  = @('build/_ab3_sq_no_beta_120.csv',    'searchq_nowt')
    'sqn_s2'  = @('build/_ab3_sq_nob_s2_120.csv',     'searchq_nowt')
    'sqn_s3'  = @('build/_ab3_sq_nob_s3_120.csv',     'searchq_nowt')
    'wto_s1'  = @('build/_ab3_n4_weight_only_120.csv','critic_wt')
    'wto_s2'  = @('build/_ab3_wt_only_s2_120.csv',    'critic_wt')
    'wto_s3'  = @('build/_ab3_wt_only_s3_120.csv',    'critic_wt')
    'awr_s1'  = @('build/_ab3_awr_120.csv',           'critic_wt_drop')
    'awr_s2'  = @('build/_ab3_awr2_120.csv',          'critic_wt_drop')
    'awr_s3'  = @('build/_ab3_n2_awr_s3_120.csv',     'critic_wt_drop')
    'awr_s4'  = @('build/_ab3_n2_awr_s4_120.csv',     'critic_wt_drop')
    'drop_s1' = @('build/_ab3_n4_drop_only_120.csv',  'drop_only')
    'c4_s1'   = @('build/_ab3_c4_120.csv',            'critic_every4')
    'sft'     = @('build/_ab3_sft_120.csv',           'sft_start')
    'dose'    = @('build/_ab3_dose_sq_300x1600_120.csv','searchq_wt_dose')
}

$rate = @{}; $per = @{}; $cfg = @{}; $rows = @()
foreach ($k in $arms.Keys) {
    $csv = $arms[$k][0]; $cfg[$k] = $arms[$k][1]
    if (-not (Test-Path $csv)) { $rows += ("{0,-8} MISSING" -f $k); continue }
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
    $rows += ("{0,-8} {1,-16} n={2} W/L/D={3}/{4}/{5} rate={6,5:F1}%" -f $k, $cfg[$k], $n, $w, $l, $d, $rate[$k])
}
$rows | ForEach-Object { $_ }

function Pooled([string]$label, [string[]]$keys) {
    $v = @(); foreach ($k in $keys) { if ($rate.ContainsKey($k)) { $v += $rate[$k] } }
    if ($v.Count -eq 0) { return $null }
    $m = ($v | Measure-Object -Average).Average
    $sd = 0.0; foreach ($x in $v) { $sd += ($x - $m) * ($x - $m) }
    $sd = if ($v.Count -gt 1) { [math]::Sqrt($sd / ($v.Count - 1)) } else { 0.0 }
    $se = if ($v.Count -gt 1) { $sd / [math]::Sqrt($v.Count) } else { [math]::NaN }
    "{0,-16} seeds={1} [{2}] mean={3,5:F1}%  sd={4,4:F1}pp  se={5,4:F1}pp" -f $label, $v.Count,
        ((($v | ForEach-Object { "{0:F1}" -f $_ }) -join ',')), $m, $sd, $se
    return [pscustomobject]@{ mean = $m; sd = $sd; n = $v.Count }
}
"`n=== pooled over seeds per CONFIG ==="
$ctl = Pooled 'control'        @('ctl_s1','ctl_s2','ctl_s3','ctl_s4')
$sqw = Pooled 'searchq_wt'     @('sqw_s1','sqw_s2','sqw_s3','sqw_s4')
$sqn = Pooled 'searchq_nowt'   @('sqn_s1','sqn_s2','sqn_s3')
$wto = Pooled 'critic_wt'      @('wto_s1','wto_s2','wto_s3')
$awr = Pooled 'critic_wt_drop' @('awr_s1','awr_s2','awr_s3','awr_s4')
$dos = Pooled 'searchq_wt_dose'@('dose')
$sft = Pooled 'sft_start'      @('sft')

function TwoSample($A, $B, [string]$na, [string]$nb) {
    if (-not ($A -and $B) -or $A.n -lt 2 -or $B.n -lt 2) { return }
    $df = $A.n + $B.n - 2
    $sp2 = (($A.n - 1) * $A.sd * $A.sd + ($B.n - 1) * $B.sd * $B.sd) / $df
    $seD = [math]::Sqrt($sp2 * (1.0 / $A.n + 1.0 / $B.n))
    $diff = $A.mean - $B.mean
    "{0} vs {1}: {2:F1}% - {3:F1}% = {4,5:F1}pp | pooled sd {5:F1} | se {6:F2} | t={7,5:F2} | df={8}" -f
        $na, $nb, $A.mean, $B.mean, $diff, [math]::Sqrt($sp2), $seD, ($diff / $seD), $df
}
"`n=== two-sample t across seeds vs CONTROL (36.1%) ==="
TwoSample $sqw $ctl 'searchq_wt'   'control'
TwoSample $wto $ctl 'critic_wt'    'control'
TwoSample $sqn $ctl 'searchq_nowt' 'control'
TwoSample $awr $ctl 'critic_wt_drop' 'control'
"`n=== 2x2 cell means (advantage baseline x AWR weight) ==="
"                      no weight      weight beta=1"
"  critic baseline     {0,5:F1}% (n={1})   {2,5:F1}% (n={3})" -f $ctl.mean, $ctl.n, $wto.mean, $wto.n
"  searchQ baseline    {0,5:F1}% (n={1})   {2,5:F1}% (n={3})" -f $sqn.mean, $sqn.n, $sqw.mean, $sqw.n

function PairDiff([string]$a, [string]$b) {
    if (-not ($per.ContainsKey($a) -and $per.ContainsKey($b))) { return }
    $n = [math]::Min($per[$a].Count, $per[$b].Count)
    if ($n -lt 5) { return }
    $d = @(); for ($i = 0; $i -lt $n; $i++) { $d += ($per[$a][$i] - $per[$b][$i]) }
    $m = ($d | Measure-Object -Average).Average
    $sd = 0.0; foreach ($x in $d) { $sd += ($x - $m) * ($x - $m) }
    $sd = [math]::Sqrt($sd / [math]::Max(1, $d.Count - 1)); $se = $sd / [math]::Sqrt($d.Count)
    "{0,-8} - {1,-8} = {2,6:F1}pp  SE {3,4:F1}pp  t={4,5:F2}  95%CI [{5,6:F1},{6,6:F1}]pp" -f
        $a, $b, (100 * $m), (100 * $se), ($m / $se), (100 * ($m - 1.96 * $se)), (100 * ($m + 1.96 * $se))
}
"`n=== DOSE (300 games x 1600 sims) vs its own seed-1 arm and vs the control arm, paired by opening ==="
PairDiff 'dose' 'sqw_s1'
PairDiff 'dose' 'ctl_s1'
PairDiff 'dose' 'sqw_s2'
"`n=== every arm vs control_s1 (paired by opening) ==="
foreach ($k in $arms.Keys) { if ($k -ne 'ctl_s1') { PairDiff $k 'ctl_s1' } }
