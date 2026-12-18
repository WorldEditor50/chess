# 2026-12-18  ABLATION (teacher side): do the AUXILIARY HEADS by themselves close the gap
# to the SFT teacher (ab-agent-4)?
#
# Same protocol as arena_teacher_gap_2026_12_18.ps1 so the numbers line up with:
#     untouched checkpoint : ab-4 37.5% (2/4/2) | ab-3 31.2% (1/4/3)
#     base  (old mouth)    : ab-4  6.2%         | ab-3 50.0%
#     awr   (beta 0.5)     : ab-4 25.0%         | ab-3 43.8%
#     awr+reward           : ab-4  0.0%         | ab-3 25.0%
#     anneal               : ab-4 12.5%         | ab-3 25.0%
#     all (anneal+reward+aux): ab-4 18.8%       | ab-3 43.8%
# Arms here = aux heads ONLY (no AWR, no reward knobs), one head at a time.
#
# NOTE: ASCII-ONLY on purpose (PS 5.1 reads BOM-less UTF-8 as ANSI).
param(
    [string]$Base = 'weights/_temp_train_ppomcts_mlp_cot',
    [int]$Games = 8,
    [int]$SpSims = 400,
    [int]$SpPlies = 80,
    [int]$EvalGames = 8,
    [int]$EvalSims = 1600,
    # comma-separated arm names to run; empty = all four.
    # Use '-Only aux_danger,aux_all' to re-run after a LABEL-SEMANTICS change
    # (2026-12-18: the danger head was changed to "my pieces that will be captured").
    [string]$Only = ''
)
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
# The log MUST be written with -Append: the first version used Out-File (default = overwrite),
# so re-running with -Only aux_danger TRUNCATED the raw log of the earlier four arms (their
# readings survive only in the conversation and in docs/tjong_style_training_2026_12.md).
# Every run now appends a run header instead.
$log = Join-Path $env:TEMP 'aux_ablation_teacher_2026_12_18.log'
Set-Location $bin
"=== aux ablation (teacher side) run start $(Get-Date -Format o) only='$Only' ===" |
    Out-File -FilePath $log -Append -Encoding utf8

$envNames = 'CHESS_PPO_AWR_BETA','CHESS_PPO_AWR_CLIP','CHESS_PPO_AWR_BETA_START', `
    'CHESS_PPO_AWR_ANNEAL_EPISODES','CHESS_PPO_DRAW_DENSE','CHESS_PPO_FAN_BACK', `
    'CHESS_PPO_AUX_OPP','CHESS_PPO_AUX_EVAL','CHESS_PPO_AUX_DANGER'

function Note([string]$s) {
    $s | Out-File -FilePath $log -Append -Encoding utf8
    Write-Host $s
}
function Eval-Ab([string]$tag, [string]$prefix, [int]$depth) {
    $toolOut = & .\bench_agent_arena.exe --mode=match --a=ppo --b=ab "--depth=$depth" `
        "--games=$EvalGames" "--sims-a=$EvalSims" '--sims-b=1' '--plies=200' `
        '--opening=4' '--seed=20261218' '--paired-openings' '--backbone-ppo-a=mlp' `
        "--load-a=$prefix" '--hand-blend-ppo-a=1.0' '--cot-ppo-a=2' 2>&1
    $v = ($toolOut | Select-String -Pattern 'VERDICT' | Select-Object -Last 1)
    $line = if ($null -ne $v) { $v.Line.Trim() } else { '(no VERDICT)' }
    # ASCII-only regex: the verdict prefix is plain ASCII, the rest of the line is Chinese
    Note ("    eval[{0}] vs ab-{1}: {2}" -f $tag, $depth, ($line -replace '^VERDICT: PASS \| ppo vs ab \| ', ''))
    $toolOut | Out-File -FilePath $log -Append -Encoding utf8
    return ([regex]::Match($line, '\d+/\d+/\d+')).Value
}

$arms = @(
    @{ n = 'aux_opp';    e = @{ CHESS_PPO_AUX_OPP = '0.5' } },
    @{ n = 'aux_eval';   e = @{ CHESS_PPO_AUX_EVAL = '0.25' } },
    @{ n = 'aux_danger'; e = @{ CHESS_PPO_AUX_DANGER = '0.25' } },
    @{ n = 'aux_all';    e = @{ CHESS_PPO_AUX_OPP = '0.5'; CHESS_PPO_AUX_EVAL = '0.25';
                                CHESS_PPO_AUX_DANGER = '0.25' } }
)

foreach ($arm in $arms) {
    if ($Only -ne '') {
        $want = $Only -split ','
        if (-not ($want -contains $arm.n)) { continue }
    }
    foreach ($n in $envNames) { Remove-Item ("Env:" + $n) -ErrorAction SilentlyContinue }
    foreach ($k in $arm.e.Keys) { Set-Item -Path ("Env:" + $k) -Value $arm.e[$k] }
    $work = 'weights/_ax_' + $arm.n
    foreach ($suf in '_actor', '_critic') { Copy-Item ($Base + $suf) ($work + $suf) -Force }
    $sp = 'weights/_ax_sp_' + $arm.n
    Note ("--- arm {0}: self-play {1} games @ {2} sims ---" -f $arm.n, $Games, $SpSims)
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $toolOut = & .\bench_agent_arena.exe --mode=train --a=ppo --b=ppo `
        "--games=$Games" "--sims=$SpSims" "--plies=$SpPlies" '--seed=20261218' `
        '--backbone-ppo-a=mlp' '--backbone-ppo-b=mlp' `
        "--load-a=$work" "--load-b=$work" "--save-prefix=$sp" 2>&1
    Note ("    self-play wall={0:N1}min exit={1}" -f $sw.Elapsed.TotalMinutes, $LASTEXITCODE)
    $toolOut | Out-File -FilePath $log -Append -Encoding utf8
    $cand = Get-ChildItem ($sp + '_a_*_actor') -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if ($null -eq $cand) {
        Note ("    FAIL arm {0}: no {1}_a_*_actor" -f $arm.n, $sp)
        continue
    }
    $stem = $cand.FullName.Substring(0, $cand.FullName.Length - 6)
    foreach ($suf in '_actor', '_critic') { Copy-Item ($stem + $suf) ($work + $suf) -Force }
    foreach ($n in $envNames) { Remove-Item ("Env:" + $n) -ErrorAction SilentlyContinue }
    $a4 = Eval-Ab $arm.n $work 4
    $a3 = Eval-Ab $arm.n $work 3
    Note ("ARM {0}: ab-4 {1} (baseline 2/4/2) | ab-3 {2} (baseline 1/4/3)" -f $arm.n, $a4, $a3)
}
foreach ($n in $envNames) { Remove-Item ("Env:" + $n) -ErrorAction SilentlyContinue }
Note "=== done $(Get-Date -Format o) ==="
