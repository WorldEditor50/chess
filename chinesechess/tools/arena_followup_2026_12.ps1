# Follow-up readings after the 2026-12 leafHandK scale fix (see docs section 9.6 / 10):
#   [1]  vs AB(depth 2): b=1.0 K=2.0 at sims=64 and sims=400, 20 paired games each
#        -> result: 0.0% / 2.5% (the AB gap is search structure, not the leaf eval)
#   [2]  T2 re-open: root-pick qmin(N>=3) vs visits (both b=1.0 K=2.0, timebox 150 ms)
#        -> result: 34.4%, paired t=-2.38 => still No-Go
#   [3]  c_puct rescan: 0.7 / 2.5 vs the old default 1.414 (same protocol)
#        -> result: 81.2% / 25.0%  => c_puct default moved to 0.7 (section 10)
# NOTE: ASCII-only (Windows PowerShell 5.1 reads BOM-less UTF-8 as ANSI);
#       the log goes to %TEMP% (the exe prints CP936).
#       NOTE: this script passes --hand-k and --cpuct explicitly, so it replays the
#       measurements from BEFORE the c_puct default change; add/remove flags as needed.
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP 'followup_2026_12.log'
$w   = '../../weights/ppomcts_seq_agent.dat'
Set-Location $bin
"=== followup start $(Get-Date -Format o) ===" | Out-File -FilePath $log -Encoding utf8

function Run-Bench {
    param([string]$tag, [string[]]$argv)
    "--- $tag ---" | Out-File -FilePath $log -Append -Encoding utf8
    $out = & .\bench_agent_arena.exe @argv 2>&1
    $out | Out-File -FilePath $log -Append -Encoding utf8
    "$tag exit=$LASTEXITCODE" | Out-File -FilePath $log -Append -Encoding utf8
}

foreach ($s in @(64, 400)) {
    $ab = @(
        '--mode=match', '--a=ppo', '--b=ab', "--games=20", "--sims=$s", '--plies=200',
        '--opening=4', '--seed=20261221', '--paired-openings',
        '--backbone-ppo-a=seq', '--pos-ppo-a=2d', "--load-a=$w",
        '--hand-blend-ppo-a=1.0', '--hand-k-ppo-a=2.0', '--cpuct-ppo-a=1.414'
    )
    Run-Bench -tag "AB sims=$s" -argv $ab
}

$t2 = @(
    '--mode=match', '--a=ppo', '--b=ppo', '--games=16',
    '--timebox-a=150', '--timebox-b=150', '--plies=160',
    '--opening=4', '--seed=20261221', '--paired-openings',
    '--backbone-ppo-a=seq', '--pos-ppo-a=2d', '--backbone-ppo-b=seq', '--pos-ppo-b=2d',
    "--load-a=$w", "--load-b=$w",
    '--hand-blend-ppo-a=1.0', '--hand-k-ppo-a=2.0',
    '--hand-blend-ppo-b=1.0', '--hand-k-ppo-b=2.0',
    '--cpuct-ppo-a=1.414', '--cpuct-ppo-b=1.414',
    '--root-pick-ppo-a=qmin', '--root-pick-min-ppo-a=3', '--root-pick-ppo-b=visits'
)
Run-Bench -tag 'T2 qmin3 vs visits' -argv $t2

foreach ($c in @('0.7', '2.5')) {
    $cp = @(
        '--mode=match', '--a=ppo', '--b=ppo', '--games=16',
        '--timebox-a=150', '--timebox-b=150', '--plies=160',
        '--opening=4', '--seed=20261221', '--paired-openings',
        '--backbone-ppo-a=seq', '--pos-ppo-a=2d', '--backbone-ppo-b=seq', '--pos-ppo-b=2d',
        "--load-a=$w", "--load-b=$w",
        '--hand-blend-ppo-a=1.0', '--hand-k-ppo-a=2.0',
        '--hand-blend-ppo-b=1.0', '--hand-k-ppo-b=2.0',
        "--cpuct-ppo-a=$c", '--cpuct-ppo-b=1.414'
    )
    Run-Bench -tag "cpuct A=$c vs B=1.414" -argv $cp
}
"=== followup done $(Get-Date -Format o) ===" | Out-File -FilePath $log -Append -Encoding utf8
