# run_ladder.ps1 - R7: ladder monotonicity calibration of the adjudication protocol.
#
# WHY: every "did this switch help" conclusion in this project rides on
#      arena + BT statistics, and that instrument was never calibrated.
#      A known-monotone ladder (MCTS sims 8 < 24 < 72 < 216) is the positive
#      control: if the instrument cannot recover THIS ordering, its verdicts on
#      two-arm differences are not meaningful.
#
# WHAT: all 6 pairs of the 4 tiers, paired openings, temp 0.3, plies 200.
#       Writes pairs.txt (i j wi wj d) then calls bench_bt_fit --ladder=0,1,2,3.
#
# NOTE: ASCII only on purpose - PowerShell 5.1 decodes a BOM-less UTF-8 .ps1 as
#       GBK, which silently breaks any Chinese regex (see R8 post-mortem).

param(
    [int]$Games = 12,
    [int]$Plies = 200,
    [int]$Seed = 1,
    [string]$Out = "build\ladder",
    # Known strength ladder (ascending), comma separated. Pass -Sims 8,8,8,8 for
    # the NEGATIVE control: four identical tiers must come out as rho ~ 0 with
    # violations, otherwise the test is trivially "passing" and proves nothing.
    # NOTE: a [int[]] parameter cannot be fed "8,8,8,8" through `powershell -File`
    # (it arrives as ONE string and .Count becomes 1 => zero pairs, silent no-op),
    # so it is a string we split ourselves.
    [string]$Sims = "8,24,72,216"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$build = Join-Path $root "chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release"
$arena = Join-Path $build "bench_agent_arena.exe"
$bt = Join-Path $build "bench_bt_fit.exe"

if (-not (Test-Path $arena)) { throw "missing $arena" }
if (-not (Test-Path $bt)) { throw "missing $bt" }

New-Item -ItemType Directory -Force -Path (Join-Path $root $Out) | Out-Null
$pairsFile = Join-Path $root (Join-Path $Out "pairs.txt")
"" | Set-Content -Path $pairsFile -Encoding ASCII

# NOTE: PowerShell variables are case-insensitive, so a local `$sims` would clobber
# the `-Sims` parameter (that bug produced a silent "no tiers" abort once).
$tiers = @()
foreach ($s in ($Sims -split ",")) {
    $t = $s.Trim()
    if ($t -ne "") { $tiers += [int]$t }
}
if ($tiers.Count -lt 2) { throw "need at least 2 ladder tiers, got '$Sims'" }
$n = $tiers.Count
$t0 = Get-Date

for ($i = 0; $i -lt $n; $i++) {
    for ($j = $i + 1; $j -lt $n; $j++) {
        $sa = $tiers[$i]
        $sb = $tiers[$j]
        $label = "T$i(vs T$j) sims=$sa/$sb"
        Write-Host ("[{0}] {1} ..." -f (Get-Date -Format "HH:mm:ss"), $label)
        $log = Join-Path $root (Join-Path $Out ("pair_{0}_{1}.log" -f $i, $j))
        $args = @(
            "--a=mcts", "--b=mcts",
            "--sims=$sa", "--sims-b=$sb",
            "--games=$Games", "--plies=$Plies", "--temp=0.3",
            "--paired-openings", "--seed=$Seed"
        )
        & $arena @args 2>&1 | Tee-Object -FilePath $log | Out-Null
        $verdict = Select-String -Path $log -Pattern "VERDICT:" | Select-Object -Last 1
        if ($null -eq $verdict) {
            Write-Host ("  [warn] no VERDICT for {0} - skipped" -f $label)
            continue
        }
        # VERDICT line shape: "... | games=N score=A-win/B-win/DRAW rate=NN.N% [..] Elo.."
        # NOTE the order is A-wins / B-wins / DRAWS (NOT A/draw/B) - reading it as
        # A/draw/B silently turns every draw into a loss and produced a bogus
        # "rho=0.800 ladder" once. So: parse, then CROSS-CHECK against the rate.
        $m = [regex]::Match($verdict.Line, "(\d+)\s*/\s*(\d+)\s*/\s*(\d+)")
        $mr = [regex]::Match($verdict.Line, "=(\d+(?:\.\d+)?)%")
        if (-not $m.Success -or -not $mr.Success) {
            Write-Host ("  [warn] cannot parse VERDICT: {0}" -f $verdict.Line)
            continue
        }
        $wa = [int]$m.Groups[1].Value   # A wins
        $wb = [int]$m.Groups[2].Value   # B wins
        $dd = [int]$m.Groups[3].Value   # draws
        $tot = $wa + $wb + $dd
        $rateFromTriple = if ($tot -gt 0) { 100.0 * ($wa + 0.5 * $dd) / $tot } else { 0.0 }
        $ratePrinted = [double]$mr.Groups[1].Value
        if ([math]::Abs($rateFromTriple - $ratePrinted) -gt 0.15) {
            Write-Host ("  [FATAL] triple {0}/{1}/{2} implies {3:N1}% but VERDICT says {4}% -> wrong field order" -f $wa, $wb, $dd, $rateFromTriple, $ratePrinted)
            throw "score-triple / rate mismatch (refusing to write a wrong pairs file)"
        }
        Add-Content -Path $pairsFile -Value ("{0} {1} {2} {3} {4}" -f $i, $j, $wa, $wb, $dd) -Encoding ASCII
        Write-Host ("  -> A{0}/B{1}/D{2}  A-score={3:N1}%" -f $wa, $wb, $dd, $ratePrinted)
    }
}

$elapsed = [int]((Get-Date) - $t0).TotalSeconds
Write-Host ""
Write-Host ("ladder games done in {0} s; pairs file: {1}" -f $elapsed, $pairsFile)
Write-Host ""

# names + known strengths must follow the SAME order as the tiers (0,1,2,...)
$nameArgs = @()
$lad = @()
for ($k = 0; $k -lt $n; $k++) {
    $nameArgs += ("--name=T{0}({1})" -f $k, $tiers[$k])
    $lad += "$k"
}
& $bt "--in=$pairsFile" @nameArgs ("--ladder=" + ($lad -join ","))
