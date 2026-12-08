# R8 round-robin driver (2026-11) -- ASCII-only on purpose:
#   Windows PowerShell 5.1 reads a UTF-8 .ps1 WITHOUT BOM as ANSI, so Chinese
#   regex literals get mangled and silently match nothing. Keep this file ASCII.
# Usage: & .\run_round_robin.ps1              (default 2026-11 set)
#        & .\run_round_robin.ps1 -Set new    (2026-12 set: M1 + D4/D6/D7)
#        & .\run_round_robin.ps1 -Arms base,M1 -Tag myset
param(
    [string]$Set = 'v1',
    [string]$Pick = '',
    [string]$Tag = ''
)
$ErrorActionPreference = 'Stop'
Set-Location E:\home\code\chess
$tp = 'chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release\train_ppo.exe'
$ar = 'chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release\bench_agent_arena.exe'
$bt = 'chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release\bench_bt_fit.exe'

$env:CHESS_GPU_TRAIN = '0'
# Per-arm switches. NOTE: a new arm needs BOTH a name here and an entry in the
# table, otherwise --save writes weights that differ from what the label claims
# (that is the "knob written but not effective" failure class).
$extra = @{
    base = @()
    D2   = @('--reuse-target=4')
    D3   = @('--recent-share=0.8', '--recent-window=240')
    D5   = @('--refresh-old-prob=1')
    M1   = @('--adam=1')
    M2c  = @('--bounded-head=1')
    D4   = @('--pool-auto=1')
    D6   = @('--info-weight=1.0')
    D7   = @('--reuse-cap=2')
}
# NOTE: never reuse the NAME of a [string] parameter for an array variable here --
# PowerShell coerces the array to "a b c" and every lookup fails (that bug bit once).
$armList = @()
if ($Pick -ne '') {
    $armList = $Pick -split ','
} elseif ($Set -eq 'new') {
    $armList = @('base', 'M1', 'D4', 'D6', 'D7')
} else {
    $armList = @('base', 'D2', 'D3', 'D5', 'M1')
}
foreach ($a in $armList) {
    if (-not $extra.ContainsKey($a)) { throw "unknown arm '$a' (add it to the table)" }
}
if ($Tag -eq '') { $Tag = ($armList -join '_') }

# ---- 1. train (MLP backbone, same seed, 24 games x 8 sims) ----
# The output dir must exist: train_ppo's --save does NOT create it, and its error
# line was being filtered away by the 'V\s' grep (silent no-op class again).
New-Item -ItemType Directory -Force -Path 'rr' | Out-Null
foreach ($a in $armList) {
    if (Test-Path "rr\mlp_${a}_actor") { Write-Host "[train] $a exists, skip"; continue }
    $t0 = Get-Date
    $env:CHESS_SEED = '5150'
    $args2 = @('--games=24', '--sims=8', '--opponents=self', '--backbone=mlp', "--save=rr\mlp_$a") + $extra[$a]
    & $tp @args2 2>&1 | Select-String -Pattern 'V\s' | ForEach-Object { Write-Host ("[train] $a : " + $_.Line.Trim()) }
    if (-not (Test-Path "rr\mlp_${a}_actor")) {
        throw "arm '$a': weights were not written to rr\mlp_${a}_actor (see the train_ppo output above)"
    }
    Write-Host ("[train] $a took " + [int]((Get-Date) - $t0).TotalSeconds + " s")
}

# ---- 2. all pairs (10 pairs x GAMES games; odd/even = color swap) ----
$GAMES = 240          # per pair -> 2400 games total
$env:CHESS_SEED = '777'
$pairsFile = "rr_pairs_$Tag.txt"
"# R8 round-robin: i j iwin jwin draw" | Set-Content -Path $pairsFile -Encoding ASCII
$idx = @{}; for ($k = 0; $k -lt $armList.Count; $k++) { $idx[$armList[$k]] = $k }
$tAll = Get-Date
for ($i = 0; $i -lt $armList.Count; $i++) {
    for ($j = $i + 1; $j -lt $armList.Count; $j++) {
        $A = $armList[$i]; $B = $armList[$j]
        $t0 = Get-Date
        $out = & $ar --a=ppo --b=ppo "--load-a=rr\mlp_$A" "--load-b=rr\mlp_$B" `
                     --sims=16 --plies=120 --temp=0.3 "--games=$GAMES" 2>&1
        $verdict = ($out | Select-String -Pattern 'VERDICT:').Line
        if (-not $verdict) {
            $err = ($out | Select-String -Pattern '\[|error|FAIL').Line
            Write-Host ("[warn] " + $A + " vs " + $B + " no VERDICT; diag: " + ($err -join ' | '))
            continue
        }
        # VERDICT line contains exactly one "d/d/d" triple = A wins / B wins / draws
        $m = [regex]::Match($verdict, '(\d+)/(\d+)/(\d+)')
        if (-not $m.Success) { Write-Host ("[warn] parse fail: " + $verdict); continue }
        $wa = [int]$m.Groups[1].Value; $wb = [int]$m.Groups[2].Value; $d = [int]$m.Groups[3].Value
        "$($idx[$A]) $($idx[$B]) $wa $wb $d" | Add-Content -Path $pairsFile -Encoding ASCII
        $secs = [int]((Get-Date) - $t0).TotalSeconds
        Write-Host ("[match] " + $A + " vs " + $B + " : A_wins=" + $wa + " draws=" + $d + " B_wins=" + $wb + "  (" + $secs + " s)")
    }
}

# ---- 3. Bradley-Terry fit ----
Write-Host ("[total] round-robin took " + [int]((Get-Date) - $tAll).TotalSeconds + " s")
$names = @(); foreach ($a in $armList) { $names += "--name=$a" }
& $bt "--in=$pairsFile" @names 2>&1 | ForEach-Object { Write-Host $_ }
