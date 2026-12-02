# R8 round-robin driver (2026-11) -- ASCII-only on purpose:
#   Windows PowerShell 5.1 reads a UTF-8 .ps1 WITHOUT BOM as ANSI, so Chinese
#   regex literals get mangled and silently match nothing. Keep this file ASCII.
# Usage: & .\run_round_robin.ps1
$ErrorActionPreference = 'Stop'
Set-Location E:\home\code\chess
$tp = 'build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release\train_ppo.exe'
$ar = 'build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release\bench_agent_arena.exe'
$bt = 'build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release\bench_bt_fit.exe'

$env:CHESS_GPU_TRAIN = '0'
$arms  = @('base', 'D2', 'D3', 'D5', 'M1')
$extra = @{ base = @(); D2 = @('--reuse-target=4');
            D3 = @('--recent-share=0.8', '--recent-window=240');
            D5 = @('--refresh-old-prob=1'); M1 = @('--adam=1') }

# ---- 1. train (MLP backbone, same seed, 24 games x 8 sims) ----
foreach ($a in $arms) {
    if (Test-Path "rr\mlp_${a}_actor") { Write-Host "[train] $a exists, skip"; continue }
    $t0 = Get-Date
    $env:CHESS_SEED = '5150'
    $args2 = @('--games=24', '--sims=8', '--opponents=self', '--backbone=mlp', "--save=rr\mlp_$a") + $extra[$a]
    & $tp @args2 2>&1 | Select-String -Pattern 'V\s' | ForEach-Object { Write-Host ("[train] $a : " + $_.Line.Trim()) }
    Write-Host ("[train] $a took " + [int]((Get-Date) - $t0).TotalSeconds + " s")
}

# ---- 2. all pairs (10 pairs x GAMES games; odd/even = color swap) ----
$GAMES = 240          # per pair -> 2400 games total
$env:CHESS_SEED = '777'
$pairsFile = 'rr_pairs.txt'
"# R8 round-robin: i j iwin jwin draw" | Set-Content -Path $pairsFile -Encoding ASCII
$idx = @{}; for ($k = 0; $k -lt $arms.Count; $k++) { $idx[$arms[$k]] = $k }
$tAll = Get-Date
for ($i = 0; $i -lt $arms.Count; $i++) {
    for ($j = $i + 1; $j -lt $arms.Count; $j++) {
        $A = $arms[$i]; $B = $arms[$j]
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
$names = @(); foreach ($a in $arms) { $names += "--name=$a" }
& $bt "--in=$pairsFile" @names 2>&1 | ForEach-Object { Write-Host $_ }
