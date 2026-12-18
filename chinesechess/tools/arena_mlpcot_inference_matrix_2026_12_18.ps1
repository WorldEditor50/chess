# 2026-12-18  which inference config reproduces the user's "beats ab-1/ab-2" claim?
#   A-side = the recorded weights (_temp_train_ppomcts_mlp_cot), B-side = AB depth 2 (and 4).
#   matrix over: --cot-ppo-a=0|2 (C2 verify pass off/on) x --hand-blend-ppo-a 0|1 (critic vs hand)
#   + the resident GUI checkpoint weights/ppomcts_mlp_cot_agent.dat for comparison.
# NOTE: ASCII-only; the log goes to %TEMP%.
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP 'mlpcot_matrix.log'
Set-Location $bin
"=== mlp+cot inference matrix start $(Get-Date -Format o) ===" | Out-File -FilePath $log -Encoding utf8

function Run-B {
    param([string]$tag, [string[]]$argv)
    "--- $tag ---" | Out-File -FilePath $log -Append -Encoding utf8
    $out = & .\bench_agent_arena.exe @argv 2>&1
    $out | Select-String -Pattern '得分率    :|VERDICT|思考时间|材料差 95' |
        ForEach-Object { $_.Line.Trim() } | Out-File -FilePath $log -Append -Encoding utf8
}

$w = 'weights/_temp_train_ppomcts_mlp_cot'
$w2 = 'weights/ppomcts_mlp_cot_agent.dat'

foreach ($d in 2, 4) {
    foreach ($cot in '0', '2') {
        foreach ($hb in '1.0', '0') {
            Run-B -tag "temp-w  vs ab-$d  cot=$cot b=$hb  sims=400" -argv @(
                '--mode=match', '--a=ppo', '--b=ab', "--depth=$d", '--games=8', '--sims=400',
                '--plies=200', '--opening=4', '--seed=20261217', '--paired-openings',
                '--backbone-ppo-a=mlp', "--load-a=$w", "--hand-blend-ppo-a=$hb", "--cot-ppo-a=$cot"
            )
        }
    }
    Run-B -tag "resident-w  vs ab-$d  cot=2 b=1.0  sims=400" -argv @(
        '--mode=match', '--a=ppo', '--b=ab', "--depth=$d", '--games=8', '--sims=400',
        '--plies=200', '--opening=4', '--seed=20261217', '--paired-openings',
        '--backbone-ppo-a=mlp', "--load-a=$w2", '--hand-blend-ppo-a=1.0', '--cot-ppo-a=2'
    )
}
"=== matrix done $(Get-Date -Format o) ===" | Out-File -FilePath $log -Append -Encoding utf8
