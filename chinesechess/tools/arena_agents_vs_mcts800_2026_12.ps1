# Other PPO agents vs **mcts-800** (equal time: timebox 1056 ms per move on both sides,
# which is the calibrated time of 800 MCTS playouts).  2026-12.
#   8 paired games per agent, plies=120, opening=4, seed 20261221, b=1.0 on the PPO side
#   (so each agent inherits leafHandK=2.0 / c_puct=0.7 / evaluatePositional()).
# NOTE: ASCII-only (PS 5.1 reads BOM-less UTF-8 as ANSI); the log goes to %TEMP%.
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP 'agents_vs_mcts800_2026_12.log'
Set-Location $bin
"=== agents vs mcts-800 (timebox 1056 ms) start $(Get-Date -Format o) ===" | Out-File -FilePath $log -Encoding utf8

$agents = @(
    @{ tag='tok-moe';      bb='tok-moe';   pos='2d'; w='../../weights/ppomcts_tokmoe_agent.dat';      extra=@() },
    @{ tag='seq-plain';    bb='seq-plain'; pos='2d'; w='../../weights/ppomcts_seqplain_agent.dat';    extra=@() },
    @{ tag='seq-mlp';      bb='seq-mlp';   pos='2d'; w='../../weights/ppomcts_seqmlp_agent.dat';      extra=@() },
    @{ tag='mlp-cot';      bb='mlp';       pos='';   w='../../weights/ppomcts_mlp_cot_agent.dat';     extra=@('--cot-ppo-a=2') },
    @{ tag='mlp-kill';     bb='mlp';       pos='';   w='../../weights/ppomcts_mlp_kill_agent.dat';    extra=@() },
    @{ tag='tok-moe-kill'; bb='tok-moe';   pos='2d'; w='../../weights/ppomcts_tokmoe_kill_agent.dat'; extra=@() }
)

foreach ($a in $agents) {
    $argv = @('--mode=match', '--a=ppo', '--b=mcts', '--games=8',
              '--timebox-a=1056', '--timebox-b=1056', '--plies=120',
              '--opening=4', '--seed=20261221', '--paired-openings',
              "--backbone-ppo-a=$($a.bb)", '--hand-blend-ppo-a=1.0', "--load-a=$($a.w)")
    if ($a.pos -ne '') { $argv += "--pos-ppo-a=$($a.pos)" }
    if ($a.extra.Count -gt 0) { $argv += $a.extra }
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    "--- arm: $($a.tag)  (start $(Get-Date -Format o)) ---" | Out-File -FilePath $log -Append -Encoding utf8
    $out = & .\bench_agent_arena.exe @argv 2>&1
    $out | Out-File -FilePath $log -Append -Encoding utf8
    "$($a.tag) exit=$LASTEXITCODE wall=$([math]::Round($sw.Elapsed.TotalSeconds,1))s" |
        Out-File -FilePath $log -Append -Encoding utf8
}
"=== agents vs mcts-800 done $(Get-Date -Format o) ===" | Out-File -FilePath $log -Append -Encoding utf8
