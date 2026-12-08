# ============================================================================
# gate_ppo_round.ps1 -- acceptance gate for one PPO training round (2026-10)
# ============================================================================
#
# WHY THIS EXISTS
#   Every training-side change (mixed opponents / PFSP / sample filter / value
#   mixing / frozen snapshot) can only LOWER the probability of a strength
#   regression. None of them can GUARANTEE it does not happen. The only
#   mechanism that makes a regression impossible-by-construction is a
#   per-round checkpoint gate: play the candidate, roll back if it is not at
#   least as good as the accepted snapshot, or if it fell below a fixed floor.
#
# TWO MATCHES (both via bench_agent_arena's paired-opening protocol):
#   1) candidate vs the last ACCEPTED snapshot (same backbone, same sims,
#      colors swapped) -- the ratchet.
#   2) candidate vs a FROZEN MCTS anchor (same sims, same opening set every
#      round) -- the absolute floor. Comparing only against the previous
#      snapshot creates an "only beats itself" ratchet: style drifts while
#      absolute strength drops, and the gate would not see it.
#
# STATISTICS (2026-10 round 7: paired test instead of pooled Wilson for match 1)
#   Pooled Wilson throws away the pairing: with paired openings, game 2k and
#   2k+1 share the same opening and differ only in color, so they are strongly
#   correlated. The sign test on PAIR SCORES uses that:
#     * pair score = mean of the two games (+1 win / 0.5 draw / 0 loss)
#     * n+ = pairs the candidate won, n- = pairs it lost, ties dropped
#     * p_worse = exact binomial P(X <= n+ | p=0.5)  -- small => candidate is WORSE
#   Decision for match 1: REJECT iff p_worse < Alpha (default 0.05).
#   Pooled Wilson is still printed (secondary readout, comparable to old runs).
#
#   REFUSAL TO CONCLUDE: if there are fewer than -MinPairs decisive pairs
#   (default 10) the protocol carries no information -- e.g. a ply limit that
#   truncates every game into a draw, which is exactly the failure recorded in
#   docs/moe_gate_experiment_2026_10.md Sec 9.4 ("32 games, only 4 decisive").
#   In that case the gate prints INCONCLUSIVE and exits 2 instead of pretending
#   the numbers meant something.
#
# DECISION RULE (thresholds MUST be fixed before looking at the result):
#   * any illegal-move game                      -> BROKEN  (exit 2)
#   * match 1 p_worse < Alpha                     -> REJECT  (exit 1)
#   * decisive pairs < MinPairs                   -> INCONCLUSIVE (exit 2)
#   * match 2 Wilson lower bound < AnchorFloor    -> REJECT  (exit 1)
#   * otherwise                                   -> ACCEPT  (exit 0)
#   ANCHORFloor must be calibrated from the accepted snapshot's own reading
#   minus a small margin; do not hardcode 0.5 blindly.
#
# GAMES: pooled Wilson half-width ~ 1.96*sqrt(0.25/n):
#   n=40 -> +-15.5pp, n=100 -> +-9.8pp, n=400 -> +-4.9pp.
#   The paired sign test is sharper, but it still needs DECISIVE pairs: with
#   70% draws (this repo's normal rate at ply limits) raise -Games, or lower
#   -Plies only if you accept more decisive but shorter games.
#
# EXIT CODES: 0 = ACCEPT, 1 = REJECT, 2 = BROKEN / INCONCLUSIVE / missing tool.
#
# USAGE:
#   powershell -ExecutionPolicy Bypass -File tools\gate_ppo_round.ps1 `
#       -Candidate weights/ppo_round2 -Accepted weights/ppo_round1
#   Absolute floor only (no previous snapshot yet): pass -Candidate alone.
#
# NOTE: this file must stay ASCII-only. Windows PowerShell decodes a .ps1
#   without a BOM as ANSI; non-ASCII bytes break the parsing of everything
#   below them (see the header of tools/verify_moe_load_view.ps1).
# ============================================================================
param(
    [string]$Candidate = "",
    [string]$Accepted = "",
    [ValidateSet("mlp", "tb", "seq", "seq-mlp", "tok-moe", "layer", "conv", "conv-d", "conv-seq")]
    [string]$Backbone = "mlp",
    [int]$Games = 100,
    [int]$Sims = 32,
    [int]$Plies = 120,
    [double]$Temp = 0.0,
    [double]$Alpha = 0.05,
    [int]$MinPairs = 10,
    [double]$AnchorFloor = 0.50,
    [int]$Seed = 20240901,
    [string]$Arena = "",
    [string]$OutDir = "",
    [switch]$SelfTest,
    [switch]$Quiet
)

$ErrorActionPreference = "Stop"

# ---- self test of the paired math (no games needed) -------------------------
# The decision math must be verifiable WITHOUT depending on game outcomes:
# at this repo's draw rate a plain run can be all ties, and then "no evidence
# of regression" and "the math is broken" look identical in the report.
function Run-SelfTest {
    function MkRows([int]$wins, [int]$losses, [int]$ties) {
        $rows = New-Object System.Collections.ArrayList
        $g = 1
        $op = 0
        for ($i = 0; $i -lt $wins; $i++) {
            # a pair the candidate WON: one win as red + one win as black (both a_score=+1)
            $rows.Add([pscustomobject]@{ Game=$g; Opening=$op; AColor=1; AScore=1;  Plies=80; Reason="mate"; Broken=0 }) | Out-Null; $g++
            $rows.Add([pscustomobject]@{ Game=$g; Opening=$op; AColor=0; AScore=1;  Plies=80; Reason="mate"; Broken=0 }) | Out-Null; $g++
            $op++
        }
        for ($i = 0; $i -lt $losses; $i++) {
            $rows.Add([pscustomobject]@{ Game=$g; Opening=$op; AColor=1; AScore=-1; Plies=80; Reason="mate"; Broken=0 }) | Out-Null; $g++
            $rows.Add([pscustomobject]@{ Game=$g; Opening=$op; AColor=0; AScore=-1; Plies=80; Reason="mate"; Broken=0 }) | Out-Null; $g++
            $op++
        }
        for ($i = 0; $i -lt $ties; $i++) {
            $rows.Add([pscustomobject]@{ Game=$g; Opening=$op; AColor=1; AScore=0; Plies=$Plies; Reason="ply limit"; Broken=0 }) | Out-Null; $g++
            $rows.Add([pscustomobject]@{ Game=$g; Opening=$op; AColor=0; AScore=0; Plies=$Plies; Reason="ply limit"; Broken=0 }) | Out-Null; $g++
            $op++
        }
        return $rows
    }
    $script:fail = 0
    function Check([bool]$ok, [string]$what) {
        if ($ok) { Write-Host "  [pass] $what" -ForegroundColor Green }
        else     { Write-Host "  [FAIL] $what" -ForegroundColor Red; $script:fail++ }
    }

    # 15 pairs won / 5 lost => the candidate is BETTER => p_worse = P(X<=15) = 0.994091 (>> alpha)
    $a = Paired-SignTest (MkRows 15 5 0)
    Check ($a.NPlus -eq 15 -and $a.NMinus -eq 5 -and $a.Ties -eq 0) "15 pairs won / 5 lost -> +15 / -5"
    Check ([Math]::Abs($a.PWorse - 0.994091) -lt 1e-6) ("p_worse(15w/5l) = {0:F6} (exact: 1 - 21700/2^20)" -f $a.PWorse)
    Check ($a.PWorse -ge 0.05) "15w/5l: no evidence of being worse => ACCEPT path"

    # 5 pairs won / 15 lost => the candidate is WORSE => p_worse = P(X<=5) = 0.020695 (< alpha)
    $b = Paired-SignTest (MkRows 5 15 0)
    Check ([Math]::Abs($b.PWorse - 0.020695) -lt 1e-6) ("p_worse(5w/15l) = {0:F6} (exact: 21700/2^20)" -f $b.PWorse)
    Check ($b.PWorse -lt 0.05) "5w/15l: significant at alpha=0.05 => REJECT path"

    $c = Paired-SignTest (MkRows 0 0 24)
    Check ($c.NDecisive -eq 0) "all draws -> 0 decisive pairs (the INCONCLUSIVE path)"
    Check ([Math]::Abs($c.MeanPairScore - 0.5) -lt 1e-9) "all draws -> mean pair score 0.5"

    # mixed: one game won, one drawn inside the same opening => pair score 0.75 (>0.5 = counted as +)
    $rows = New-Object System.Collections.ArrayList
    $rows.Add([pscustomobject]@{ Game=1; Opening=0; AColor=1; AScore=1; Plies=80; Reason="mate"; Broken=0 }) | Out-Null
    $rows.Add([pscustomobject]@{ Game=2; Opening=0; AColor=0; AScore=0; Plies=120; Reason="ply limit"; Broken=0 }) | Out-Null
    $d = Paired-SignTest $rows
    Check ($d.Pairs -eq 1 -and $d.NPlus -eq 1 -and [Math]::Abs($d.MeanPairScore - 0.75) -lt 1e-9) `
          "win + draw in one opening -> pair score 0.75, counted as a won pair"

    Write-Host ""
    if ($script:fail -eq 0) { Write-Host "SELFTEST: pass" -ForegroundColor Green }
    else { Write-Host ("SELFTEST: {0} failure(s)" -f $script:fail) -ForegroundColor Red }
    return $script:fail
}

if ($Candidate -eq "" -and -not $SelfTest) {
    Write-Host "[ERROR] -Candidate is required (or use -SelfTest to check the statistics only)" -ForegroundColor Red
    exit 2
}

# ---- locate tool + output dir ----------------------------------------------
$repoRoot = Split-Path -Parent $PSScriptRoot
if ($Arena -eq "") {
    $Arena = Join-Path (Split-Path -Parent $repoRoot) "build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release\bench_agent_arena.exe"
}
if (-not (Test-Path $Arena)) {
    Write-Host "[ERROR] bench_agent_arena.exe not found: $Arena" -ForegroundColor Red
    Write-Host "        build it first: cmake --build <build> --target bench_agent_arena"
    exit 2
}
if ($OutDir -eq "") { $OutDir = Join-Path (Split-Path -Parent $repoRoot) "build\gate_out" }
if (-not (Test-Path $OutDir)) { New-Item -ItemType Directory -Path $OutDir | Out-Null }

function Resolve-Prefix([string]$p) {
    if ($p -eq "") { return "" }
    if ([System.IO.Path]::IsPathRooted($p)) { return $p }
    return (Join-Path $repoRoot $p)
}

$candPath = Resolve-Prefix $Candidate
$accPath = Resolve-Prefix $Accepted

# ---- exact binomial pmf ------------------------------------------------------
function Binom-Pmf([int]$n, [int]$k) {
    if ($k -lt 0 -or $k -gt $n) { return 0.0 }
    $c = 1.0
    for ($i = 1; $i -le $k; $i++) { $c = $c * ($n - $k + $i) / $i }
    return $c * [Math]::Pow(0.5, $n)
}

# ---- read the per-game CSV (game,opening,a_color,a_score,plies,end_reason,broken)
function Read-GamesCsv([string]$path) {
    $rows = New-Object System.Collections.ArrayList
    if (-not (Test-Path $path)) { return $rows }
    $lines = Get-Content $path
    for ($i = 1; $i -lt $lines.Count; $i++) {
        if ([string]::IsNullOrWhiteSpace($lines[$i])) { continue }
        $c = $lines[$i].Split(",")
        if ($c.Count -lt 7) { continue }
        $rows.Add([pscustomobject]@{
            Game    = [int]$c[0]
            Opening = [int]$c[1]
            AColor  = [int]$c[2]
            AScore  = [int]$c[3]
            Plies   = [int]$c[4]
            Reason  = $c[5]
            Broken  = [int]$c[6]
        }) | Out-Null
    }
    return $rows
}

# ---- paired sign test on pair scores ----------------------------------------
function Paired-SignTest($rows) {
    $byOpen = @{}
    foreach ($r in $rows) {
        if ($r.Broken -ne 0) { continue }
        $s = if ($r.AScore -gt 0) { 1.0 } elseif ($r.AScore -eq 0) { 0.5 } else { 0.0 }
        if (-not $byOpen.ContainsKey($r.Opening)) { $byOpen[$r.Opening] = New-Object System.Collections.ArrayList }
        $byOpen[$r.Opening].Add($s) | Out-Null
    }
    $nPlus = 0; $nMinus = 0; $ties = 0; $sum = 0.0; $pairs = 0
    foreach ($k in $byOpen.Keys) {
        $arr = $byOpen[$k]
        if ($arr.Count -eq 0) { continue }
        $ps = 0.0
        foreach ($v in $arr) { $ps += $v }
        $ps = $ps / $arr.Count
        $pairs++; $sum += $ps
        if ($ps -gt 0.5) { $nPlus++ } elseif ($ps -lt 0.5) { $nMinus++ } else { $ties++ }
    }
    $n = $nPlus + $nMinus
    $pWorse = 1.0
    if ($n -gt 0) {
        $pWorse = 0.0
        for ($k = 0; $k -le $nPlus; $k++) { $pWorse += Binom-Pmf $n $k }
        if ($pWorse -gt 1.0) { $pWorse = 1.0 }
    }
    $mean = if ($pairs -gt 0) { $sum / $pairs } else { 0.5 }
    return [pscustomobject]@{
        Pairs = $pairs; NPlus = $nPlus; NMinus = $nMinus; Ties = $ties
        NDecisive = $n; PWorse = $pWorse; MeanPairScore = $mean
    }
}

# ---- one match + CSV parse --------------------------------------------------
function Run-Match {
    param([string]$Tag, [string]$ALoad, [string]$AName, [string]$BName, [string]$BLoad,
          [string]$Csv, [string]$GamesCsv)

    $arenaArgs = @("--mode=match", "--a=$AName", "--b=$BName",
                   "--backbone-ppo-a=$Backbone", "--backbone-ppo-b=$Backbone",
                   "--games=$Games", "--sims=$Sims", "--plies=$Plies",
                   "--paired-openings", "--seed-mcts-rng", "--seed=$Seed",
                   "--csv=$Csv", "--games-csv=$GamesCsv")
    if ($ALoad -ne "") { $arenaArgs += "--load-a=$ALoad" }
    if ($BLoad -ne "") { $arenaArgs += "--load-b=$BLoad" }
    # -Temp: 两边同温 (公平), 只为了让对局散开 —— 同一份权重在 temp=0 下几乎每局同一盘,
    # 于是"决定性配对"少到配对检验没有数据 (实测 40 局只有 3 对分出胜负).
    if ($Temp -gt 0.0) { $arenaArgs += "--temp=$Temp" }
    if ($Quiet) { $arenaArgs += "--quiet" }

    $cmdLine = "$Tag : $Arena " + ($arenaArgs -join " ")
    Write-Host $cmdLine -ForegroundColor DarkGray

    $out = & $Arena @arenaArgs 2>&1
    $exit = $LASTEXITCODE
    $out | Out-File -FilePath ([System.IO.Path]::ChangeExtension($Csv, ".log")) -Encoding ascii

    $res = [ordered]@{ ok = $false; score = 0.0; lo = 0.0; hi = 0.0; broken = 0
                       paired = $null; cmd = $cmdLine }
    if (Test-Path $Csv) {
        $lines = Get-Content $Csv
        if ($lines.Count -ge 2) {
            $cols = $lines[1].Split(",")
            # column order: see the CSV header in bench_agent_arena_main.cpp
            # (11=broken, 12=score_rate, 13=wilson_lo, 14=wilson_hi)
            $res.broken = [int]$cols[11]
            $res.score = [double]$cols[12]
            $res.lo = [double]$cols[13]
            $res.hi = [double]$cols[14]
            $res.ok = $true
        }
    }
    $games = Read-GamesCsv $GamesCsv
    if ($games.Count -gt 0) { $res.paired = Paired-SignTest $games }
    if ($exit -ne 0) { $res.broken = [Math]::Max(1, $res.broken) }
    return $res
}

# ---- self test first (the math must be checkable without playing games) -----
# NOTE: this call must come AFTER the helper functions are defined (PowerShell
# defines a function when its definition statement runs, not at parse time).
if ($SelfTest) {
    $f = Run-SelfTest
    exit ([int]($f -ne 0))
}

# ---- the two matches --------------------------------------------------------
$t0 = Get-Date
Write-Host ""
Write-Host "=== PPO acceptance gate (candidate: $Candidate) ===" -ForegroundColor Cyan
Write-Host ("    backbone={0}  {1} sims x {2} ply limit  paired openings  seed={3}  alpha={4}  temp={5}" -f `
            $Backbone, $Sims, $Plies, $Seed, $Alpha, $Temp)
Write-Host ("    match1: paired sign test (reject if p_worse < {0}, needs >= {1} decisive pairs)" -f `
            $Alpha, $MinPairs)
Write-Host ("    match2: vs MCTS anchor, Wilson lower >= {0}" -f $AnchorFloor)

$vsAcc = $null
$vsAnchor = $null

if ($accPath -ne "") {
    $vsAcc = Run-Match -Tag "vs-accepted" -ALoad $candPath -AName "ppo" `
                       -BName "ppo" -BLoad $accPath `
                       -Csv (Join-Path $OutDir "gate_vs_accepted.csv") `
                       -GamesCsv (Join-Path $OutDir "gate_vs_accepted_games.csv")
}
$vsAnchor = Run-Match -Tag "vs-anchor-MCTS" -ALoad $candPath -AName "ppo" `
                      -BName "mcts" -BLoad "" `
                      -Csv (Join-Path $OutDir "gate_vs_anchor.csv") `
                      -GamesCsv (Join-Path $OutDir "gate_vs_anchor_games.csv")

# ---- decision ---------------------------------------------------------------
$broken = 0
if ($vsAcc -ne $null) {
    if (-not $vsAcc.ok) { $broken = 1 } else { $broken = [Math]::Max($broken, $vsAcc.broken) }
}
if (-not $vsAnchor.ok) { $broken = 1 } else { $broken = [Math]::Max($broken, $vsAnchor.broken) }

Write-Host ""
Write-Host "=== readings ===" -ForegroundColor Cyan
$reasons = @()
$inconclusive = $false

if ($vsAcc -ne $null) {
    $p = $vsAcc.paired
    if ($p -ne $null) {
        Write-Host ("    vs accepted (paired) : mean pair score {0:P1}  pairs={1} (+{2}/-{3}/{4} ties)  p_worse={5:F4}" -f `
                    $p.MeanPairScore, $p.Pairs, $p.NPlus, $p.NMinus, $p.Ties, $p.PWorse)
        if ($p.NDecisive -lt $MinPairs) {
            $inconclusive = $true
            $reasons += ("only {0} decisive pairs (< {1}): the protocol carries no information -- raise -Games, or the ply limit is truncating every game into a draw (see docs/moe_gate_experiment_2026_10.md Sec 9.4)" -f $p.NDecisive, $MinPairs)
        } elseif ($p.PWorse -lt $Alpha) {
            $reasons += ("paired test says the candidate is WORSE (p_worse={0:F4} < {1})" -f $p.PWorse, $Alpha)
        }
    } else {
        $inconclusive = $true
        $reasons += "no per-game CSV: cannot run the paired test (rebuild bench_agent_arena with --games-csv)"
    }
    Write-Host ("    vs accepted (pooled) : score {0:P1}  Wilson[{1:P1}, {2:P1}]  (secondary readout)" -f `
                $vsAcc.score, $vsAcc.lo, $vsAcc.hi)
}
if ($vsAnchor.paired -ne $null) {
    $pa = $vsAnchor.paired
    Write-Host ("    vs MCTS anchor       : score {0:P1}  Wilson[{1:P1}, {2:P1}]  mean pair score {3:P1}  p_worse={4:F4}" -f `
                $vsAnchor.score, $vsAnchor.lo, $vsAnchor.hi, $pa.MeanPairScore, $pa.PWorse)
} else {
    Write-Host ("    vs MCTS anchor       : score {0:P1}  Wilson[{1:P1}, {2:P1}]" -f `
                $vsAnchor.score, $vsAnchor.lo, $vsAnchor.hi)
}
if ($vsAnchor.lo -lt $AnchorFloor) {
    $reasons += ("below the absolute floor (Wilson lower {0:P1} < {1:P1})" -f $vsAnchor.lo, $AnchorFloor)
}

$decision = "ACCEPT"
$exitCode = 0
if ($broken -ne 0) {
    $decision = "BROKEN"
    $exitCode = 2
    $reasons += ("{0} broken game(s): protocol violation, readings are not trustworthy" -f $broken)
} elseif ($inconclusive) {
    $decision = "INCONCLUSIVE"
    $exitCode = 2
} elseif ($reasons.Count -gt 0) {
    $decision = "REJECT"
    $exitCode = 1
}

Write-Host ""
switch ($decision) {
    "ACCEPT"      { Write-Host "DECISION: ACCEPT -- candidate passes, promote it to the accepted snapshot" -ForegroundColor Green }
    "REJECT"      { Write-Host "DECISION: REJECT -- roll back, keep using the accepted snapshot" -ForegroundColor Yellow }
    "INCONCLUSIVE" { Write-Host "DECISION: INCONCLUSIVE -- fix the evaluation protocol first (do not touch training)" -ForegroundColor Red }
    default        { Write-Host "DECISION: BROKEN -- fix the evaluation protocol first (do not touch training)" -ForegroundColor Red }
}
foreach ($r in $reasons) { Write-Host "    - $r" -ForegroundColor Yellow }

Write-Host ""
Write-Host "  reproduction (one command per match):"
foreach ($c in @($vsAcc, $vsAnchor)) {
    if ($c -ne $null) { Write-Host "    $($c.cmd)" }
}
Write-Host ""
if ($decision -eq "REJECT") {
    Write-Host "  rollback (keep the rejected weights for post-mortem):" -ForegroundColor Yellow
    Write-Host ("    Move-Item -Force `"{0}_actor`" `"{0}_actor_rejected`"" -f $candPath)
    Write-Host ("    Move-Item -Force `"{0}_critic`" `"{0}_critic_rejected`"" -f $candPath)
    Write-Host ("    Copy-Item -Force `"{0}_*`" `"weights\`"" -f $accPath)
} elseif ($decision -eq "ACCEPT") {
    Write-Host ("  promoted: {0}_actor / {0}_critic" -f $candPath)
    Write-Host "  next round: pass this prefix as -Accepted, and as --snapshot= to train_ppo"
    Write-Host "              (so the learner plays against the accepted self)"
}

$elapsed = (Get-Date) - $t0
$decisionText = @(
    "decision=$decision",
    ("exit_code={0}" -f $exitCode),
    ("candidate={0}" -f $candPath),
    ("accepted={0}" -f $accPath),
    ("backbone={0}" -f $Backbone),
    ("games={0} sims={1} plies={2} seed={3} temp={4}" -f $Games, $Sims, $Plies, $Seed, $Temp),
    ("alpha={0} min_pairs={1} anchor_floor={2}" -f $Alpha, $MinPairs, $AnchorFloor),
    ("elapsed_s={0:N1}" -f $elapsed.TotalSeconds)
)
if ($vsAcc -ne $null) {
    $decisionText += ("vs_accepted pooled score={0:F4} wilson=[{1:F4},{2:F4}]" -f $vsAcc.score, $vsAcc.lo, $vsAcc.hi)
    if ($vsAcc.paired -ne $null) {
        $p = $vsAcc.paired
        $decisionText += ("vs_accepted paired mean={0:F4} pairs={1} +/-/ties={2}/{3}/{4} decisive={5} p_worse={6:F6}" -f `
                          $p.MeanPairScore, $p.Pairs, $p.NPlus, $p.NMinus, $p.Ties, $p.NDecisive, $p.PWorse)
    }
}
$decisionText += ("vs_anchor pooled score={0:F4} wilson=[{1:F4},{2:F4}]" -f $vsAnchor.score, $vsAnchor.lo, $vsAnchor.hi)
if ($vsAnchor.paired -ne $null) {
    $pa = $vsAnchor.paired
    $decisionText += ("vs_anchor paired mean={0:F4} pairs={1} +/-/ties={2}/{3}/{4} decisive={5} p_worse={6:F6}" -f `
                      $pa.MeanPairScore, $pa.Pairs, $pa.NPlus, $pa.NMinus, $pa.Ties, $pa.NDecisive, $pa.PWorse)
}
foreach ($r in $reasons) { $decisionText += ("reason: {0}" -f $r) }
$decisionText | Out-File -FilePath (Join-Path $OutDir "gate_decision.txt") -Encoding ascii

Write-Host ("    elapsed {0:N1} s | decision written to {1}" -f $elapsed.TotalSeconds, (Join-Path $OutDir "gate_decision.txt"))
exit $exitCode
