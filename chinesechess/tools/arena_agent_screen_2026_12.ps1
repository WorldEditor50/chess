# Screen every loadable PPO+MoE/Transformer agent vs MCTS at EQUAL TIME (2026-12).
#   8 paired games, timebox 150 ms per move on both sides, b=1.0 (so each agent inherits
#   leafHandK=2.0 / c_puct=0.7 / evaluatePositional() -- the three 2026-12 fixes).
#   Reference arm = seq (already measured 96.9% vs mcts-800 at 1056 ms).
# NOTE: ASCII-only (PS 5.1 reads BOM-less UTF-8 as ANSI); the log goes to %TEMP%.
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP 'screen_agents_2026_12.log'
Set-Location $bin
"=== screen agents start $(Get-Date -Format o) ===" | Out-File -FilePath $log -Encoding utf8

$agents = @(
    @{ tag='seq';        bb='seq';       pos='2d'; w='../../weights/ppomcts_seq_agent.dat';         extra=@() },
    @{ tag='seq-mlp';    bb='seq-mlp';   pos='2d'; w='../../weights/ppomcts_seqmlp_agent.dat';      extra=@() },
    @{ tag='seq-plain';  bb='seq-plain'; pos='2d'; w='../../weights/ppomcts_seqplain_agent.dat';    extra=@() },
    @{ tag='tok-moe';    bb='tok-moe';   pos='2d'; w='../../weights/ppomcts_tokmoe_agent.dat';      extra=@() },
    @{ tag='tok-moe-kill'; bb='tok-moe'; pos='2d'; w='../../weights/ppomcts_tokmoe_kill_agent.dat'; extra=@() },
    @{ tag='mlp-cot';    bb='mlp';       pos='';   w='../../weights/ppomcts_mlp_cot_agent.dat';     extra=@() },
    @{ tag='mlp-kill';   bb='mlp';       pos='';   w='../../weights/ppomcts_mlp_kill_agent.dat';    extra=@() }
)

foreach ($a in $agents) {
    $argv = @('--mode=match', '--a=ppo', '--b=mcts', '--games=8',
              '--timebox-a=150', '--timebox-b=150', '--plies=160',
              '--opening=4', '--seed=20261221', '--paired-openings',
              "--backbone-ppo-a=$($a.bb)", '--hand-blend-ppo-a=1.0', "--load-a=$($a.w)")
    if ($a.pos -ne '') { $argv += "--pos-ppo-a=$($a.pos)" }
    if ($a.extra.Count -gt 0) { $argv += $a.extra }
    "--- arm: $($a.tag) ---" | Out-File -FilePath $log -Append -Encoding utf8
    $out = & .\bench_agent_arena.exe @argv 2>&1
    $out | Out-File -FilePath $log -Append -Encoding utf8
    "$($a.tag) exit=$LASTEXITCODE" | Out-File -FilePath $log -Append -Encoding utf8
}
"=== screen agents done $(Get-Date -Format o) ===" | Out-File -FilePath $log -Append -Encoding utf8
