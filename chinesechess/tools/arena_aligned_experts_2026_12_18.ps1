# 2026-12-18  align the EXPERT COUNT, then compare the seq-family backbones against mlp.
#   seq            : SeqExperts      E=4 top-1   991,596 params   weights/ppomcts_seq_agent.dat
#   mlp            : MlpExperts      E=8 top-2 2,448,204 params   build weights/_temp_train_ppomcts_mlp_cot
#   tok-moe E4K1   : token-MoE       E=4 top-1   802,491 params   weights/ppomcts_tokmoe_agent.dat
#   tok-moe E8K2   : token-MoE       E=8 top-2   897,535 params   weights/tokmoe_e8k2_bc6k
# arms (equal sims=400, 8 paired games):
#   [1] tok-moe E8K2  vs mlp           (expert count ALIGNED at 8/top-2)
#   [2] seq       vs tok-moe E4K1      (expert count ALIGNED at 4/top-1)
# NOTE: ASCII-only; the log goes to %TEMP%.
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP 'aligned_experts.log'
Set-Location $bin
"=== aligned-expert comparisons start $(Get-Date -Format o) ===" | Out-File -FilePath $log -Encoding utf8

function RunBench {
    param([string]$tag, [string[]]$argv)
    "--- $tag ---" | Out-File -FilePath $log -Append -Encoding utf8
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $out = & .\bench_agent_arena.exe @argv 2>&1
    $out | Out-File -FilePath $log -Append -Encoding utf8
    "wall=$([math]::Round($sw.Elapsed.TotalSeconds,1))s exit=$LASTEXITCODE" |
        Out-File -FilePath $log -Append -Encoding utf8
}

RunBench -tag 'A=tok-moe E8K2 vs B=mlp E8top2  equal sims=400' -argv @(
    '--mode=match', '--a=ppo', '--b=ppo', '--plies=200', '--opening=4',
    '--seed=20261218', '--paired-openings',
    '--backbone-ppo-a=tok-moe', '--pos-ppo-a=2d', '--token-e-ppo-a=8', '--token-k-ppo-a=2',
    '--load-a=../../weights/tokmoe_e8k2_bc6k',
    '--backbone-ppo-b=mlp', '--load-b=weights/_temp_train_ppomcts_mlp_cot', '--cot-ppo-b=2',
    '--hand-blend-ppo-a=1.0', '--hand-blend-ppo-b=1.0',
    '--games=8', '--sims=400'
)

RunBench -tag 'A=seq E4top1 vs B=tok-moe E4K1  equal sims=400' -argv @(
    '--mode=match', '--a=ppo', '--b=ppo', '--plies=200', '--opening=4',
    '--seed=20261218', '--paired-openings',
    '--backbone-ppo-a=seq', '--pos-ppo-a=2d', '--load-a=../../weights/ppomcts_seq_agent.dat',
    '--backbone-ppo-b=tok-moe', '--pos-ppo-b=2d', '--load-b=../../weights/ppomcts_tokmoe_agent.dat',
    '--hand-blend-ppo-a=1.0', '--hand-blend-ppo-b=1.0',
    '--games=8', '--sims=400'
)
"=== aligned-expert comparisons done $(Get-Date -Format o) ===" | Out-File -FilePath $log -Append -Encoding utf8
