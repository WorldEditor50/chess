# 2026-12-18  SFT with teacher = **ab-agent-5** (AB depth 5), 100 rounds, SOFT TARGETS,
# starting from the user's recorded checkpoint `_temp_train_ppomcts_mlp_cot`.
#   recipe per the user's correction: SFT uses SOFT targets (multi-depth consistency,
#   `--soft=1`: the label is the vote distribution of AB-depth-1..N on the same position).
#   each round: 32 fresh positions (random 8-ply openings, seed derived from round#),
#               soft labels over AB depths 1..5 (dominated by depth 5), 1 epoch, batch 16, lr 0.001
#   every 25 rounds: evaluate vs ab-4 / ab-2 (arena, sims=400, 8 paired games)
# Measured cost: soft label at depth 5 ~1.25 s -> ~40 s/round -> ~70 min total.
# NOTE: ASCII-ONLY (PS 5.1 reads BOM-less UTF-8 as ANSI; a Chinese literal in the script
#       swallows the closing quote). The arena/tool output is dumped verbatim.
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP 'sft5_soft_100.log'
Set-Location $bin

$src = 'weights/_temp_train_ppomcts_mlp_cot'
$cur = 'weights/_sft5s_mlp'
# resumable: only seed the working copy from the recorded checkpoint if it does not exist
# (re-running after an interruption continues from the last saved weights instead of
#  throwing the progress away)
if (-not (Test-Path ($cur + '_actor'))) {
    foreach ($suf in '_actor', '_critic') {
        Copy-Item ($src + $suf) ($cur + $suf) -Force
    }
    "seeded $cur from $src" | Out-File -FilePath $log -Append -Encoding utf8
}

"=== SFT(ab-5, soft targets) 100 rounds start $(Get-Date -Format o) ===" | Out-File -FilePath $log -Encoding utf8
$t0 = Get-Date

function Eval-Ab([string]$tag, [string]$prefix, [int]$depth, [int]$sims, [int]$games) {
    $out = & .\bench_agent_arena.exe --mode=match --a=ppo --b=ab "--depth=$depth" `
        "--games=$games" "--sims=$sims" '--plies=200' '--opening=4' '--seed=20261217' `
        '--paired-openings' '--backbone-ppo-a=mlp' "--load-a=$prefix" `
        '--hand-blend-ppo-a=1.0' '--cot-ppo-a=2' 2>&1
    "  [eval-${tag}] ab-$depth sims=$sims games=${games} :" | Out-File -FilePath $log -Append -Encoding utf8
    $out | Out-File -FilePath $log -Append -Encoding utf8
}

"baseline (recorded weights, copied) before any round:" | Out-File -FilePath $log -Append -Encoding utf8
Eval-Ab 'base' $cur 4 400 8
Eval-Ab 'base' $cur 2 400 8

for ($r = 1; $r -le 100; $r++) {
    $seed = 20261300 + $r
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $out = & .\train_bc.exe --agent=ppo-mlp --positions=32 --depth=5 --epochs=1 `
        --batch=16 --lr=0.001 --opening=8 --seed=$seed --holdout=0 `
        --soft=1 --soft-depths=5 `
        --load=$cur --save=$cur 2>&1
    "round $r seed=$seed wall=$([math]::Round($sw.Elapsed.TotalSeconds,1))s exit=$LASTEXITCODE" |
        Out-File -FilePath $log -Append -Encoding utf8
    $out | Out-File -FilePath $log -Append -Encoding utf8
    if (($r % 25) -eq 0) {
        Copy-Item ($cur + '_actor') ($cur + "_r$r" + '_actor') -Force
        Copy-Item ($cur + '_critic') ($cur + "_r$r" + '_critic') -Force
        "--- checkpoint r$r saved; evaluating ---" | Out-File -FilePath $log -Append -Encoding utf8
        Eval-Ab "r$r" $cur 4 400 8
        Eval-Ab "r$r" $cur 2 400 8
    }
}
"=== SFT(ab-5, soft) done $(Get-Date -Format o)  total=$([math]::Round(((Get-Date) - $t0).TotalMinutes,1)) min ===" |
    Out-File -FilePath $log -Append -Encoding utf8
Eval-Ab 'final' $cur 4 1600 8
