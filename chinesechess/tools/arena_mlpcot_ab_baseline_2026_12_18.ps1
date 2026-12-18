# 2026-12-18  baseline: the recorded mlp+cot checkpoint vs AB at depths 1..4 (+ mcts-800).
#   weights: build/weights/_temp_train_ppomcts_mlp_cot  (the user's recorded training result)
#   inference: GUI defaults (--hand-blend-ppo-a=1.0 => K=2.0 / positional / c_puct=0.7)
#              + --cot-ppo-a=2 (the MLP_COT agent's C2 verify pass, as the GUI wires it)
# NOTE: ASCII-only; the log goes to %TEMP%.
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP 'mlpcot_baseline_2026_12_18.log'
$w   = 'weights/_temp_train_ppomcts_mlp_cot'
Set-Location $bin
"=== mlp+cot baseline start $(Get-Date -Format o) ===" | Out-File -FilePath $log -Encoding utf8

function Run-B {
    param([string]$tag, [string[]]$argv)
    "--- $tag ---" | Out-File -FilePath $log -Append -Encoding utf8
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $out = & .\bench_agent_arena.exe @argv 2>&1
    $out | Out-File -FilePath $log -Append -Encoding utf8
    "$tag exit=$LASTEXITCODE wall=$([math]::Round($sw.Elapsed.TotalSeconds,1))s" |
        Out-File -FilePath $log -Append -Encoding utf8
}

foreach ($d in 1, 2, 3, 4) {
    Run-B -tag "vs ab-depth$d  sims=64" -argv @(
        '--mode=match', '--a=ppo', '--b=ab', "--depth=$d", '--games=8', '--sims=64',
        '--plies=200', '--opening=4', '--seed=20261217', '--paired-openings',
        '--backbone-ppo-a=mlp', "--load-a=$w", '--hand-blend-ppo-a=1.0', '--cot-ppo-a=2'
    )
}
Run-B -tag 'vs ab-depth4  sims=1600 (GUI budget)' -argv @(
    '--mode=match', '--a=ppo', '--b=ab', '--depth=4', '--games=8', '--sims=1600',
    '--plies=200', '--opening=4', '--seed=20261217', '--paired-openings',
    '--backbone-ppo-a=mlp', "--load-a=$w", '--hand-blend-ppo-a=1.0', '--cot-ppo-a=2'
)
Run-B -tag 'vs ab-depth5  sims=1600' -argv @(
    '--mode=match', '--a=ppo', '--b=ab', '--depth=5', '--games=4', '--sims=1600',
    '--plies=200', '--opening=4', '--seed=20261217', '--paired-openings',
    '--backbone-ppo-a=mlp', "--load-a=$w", '--hand-blend-ppo-a=1.0', '--cot-ppo-a=2'
)
Run-B -tag 'vs mcts (timebox 1056 ms = mcts-800)' -argv @(
    '--mode=match', '--a=ppo', '--b=mcts', '--games=8', '--timebox-a=1056', '--timebox-b=1056',
    '--plies=120', '--opening=4', '--seed=20261217', '--paired-openings',
    '--backbone-ppo-a=mlp', "--load-a=$w", '--hand-blend-ppo-a=1.0', '--cot-ppo-a=2'
)
"=== baseline done $(Get-Date -Format o) ===" | Out-File -FilePath $log -Append -Encoding utf8
