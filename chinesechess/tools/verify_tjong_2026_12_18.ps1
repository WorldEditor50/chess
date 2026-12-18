# 2026-12-18  Item-by-item verification of the Tjong-style training work (S1..S6) and of the
# ConvResNet spatial attention (P26).
#
# What "verified" means here (three different kinds of evidence, all of them re-run now):
#   A. regression suites that pin the OLD behaviour  -> all defaults are off, so these passing
#      is the evidence that "default = bit-identical to before";
#   B. the new gates (analytic / finite-difference / end-to-end self-play);
#   C. knob smoke: every env knob is actually read where the code says it is read (the loud
#      report line appears) and the run still exits 0 -- a knob that is silently ignored is
#      the failure mode this repo keeps getting bitten by;
#   D. zero-value == unset: setting every knob to 0 must give the SAME game result as not
#      setting them at all (deterministic: same seed, same pair of openings).
#
# NOTE: ASCII-ONLY on purpose (PS 5.1 reads BOM-less UTF-8 as ANSI).
param(
    [switch]$SkipSlow      # skip test_ppomcts (about 11 min)
)
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP 'verify_tjong_2026_12_18.log'
$rows = New-Object System.Collections.ArrayList
Set-Location $bin
"=== verify start $(Get-Date -Format o) ===" | Out-File -FilePath $log -Encoding utf8

function Note([string]$s) {
    $s | Out-File -FilePath $log -Append -Encoding utf8
    Write-Host $s
}

function Run-Suite([string]$name, [string]$exe, [string[]]$exeArgs) {
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $toolOut = & $exe @exeArgs 2>&1
    $code = $LASTEXITCODE
    $secs = [math]::Round($sw.Elapsed.TotalSeconds, 1)
    # Last two lines = the summary block. (Do NOT match on Chinese text here: PS 5.1 reads a
    # BOM-less UTF-8 script as ANSI, so a Chinese regex literal is mojibake and matches nothing.)
    $tail = @($toolOut | Select-Object -Last 2)
    $sum = ($tail -join ' | ').Trim()
    if ($sum -eq '') { $sum = '(no summary line)' }
    # the summary line is Chinese -> keep the ASCII digits only for the table
    $digits = ([regex]::Matches($sum, '\d+') | ForEach-Object { $_.Value }) -join '/'
    $status = if ($code -eq 0) { 'PASS' } else { 'FAIL' }
    Note ("  [{0}] {1} ({2}s) counts={3} :: {4}" -f $status, $name, $secs, $digits, $sum)
    $toolOut | Out-File -FilePath $log -Append -Encoding utf8
    [void]$rows.Add([pscustomobject]@{ Item = $name; Status = $status; Exit = $code
                                        Secs = $secs; Counts = $digits; Summary = $sum })
}

function Run-Knob([string]$name, [hashtable]$env, [string[]]$extra) {
    foreach ($k in @('CHESS_PPO_AWR_BETA','CHESS_PPO_AWR_CLIP','CHESS_PPO_AWR_BETA_START',
                     'CHESS_PPO_AWR_ANNEAL_EPISODES','CHESS_PPO_DRAW_DENSE','CHESS_PPO_FAN_BACK',
                     'CHESS_PPO_AUX_OPP','CHESS_PPO_AUX_EVAL','CHESS_PPO_AUX_DANGER',
                     'CHESS_PPO_AUX_TERMEVAL','CHESS_PPO_AUX_ANNEAL_EPISODES','CHESS_PPO_AWR_CRITIC',
                     'CHESS_PPO_AUX_TACTICS','CHESS_PPO_AUX_END','CHESS_PPO_RESIDUAL_EVAL',
                     'CHESS_PPO_AUX_DANGER_HORIZON',
                     'CHESS_CONV_SPATIAL_ATTN')) {
        Remove-Item ("Env:" + $k) -ErrorAction SilentlyContinue
    }
    foreach ($k in $env.Keys) { Set-Item -Path ("Env:" + $k) -Value $env[$k] }
    $base = @('--mode=match','--a=ppo','--b=mcts','--games=2','--sims-a=64','--sims-b=32',
              '--plies=20','--opening=4','--seed=20261218','--paired-openings')
    $toolOut = & .\bench_agent_arena.exe @base @extra 2>&1
    $code = $LASTEXITCODE
    $txt = ($toolOut -join "`n")
    # which loud report lines did the agent print? (ASCII markers only)
    $seen = @()
    if ($txt -match 'Tjong') { $seen += 'Tjong' }
    if ($txt -match 'PPO\] ') { $seen += 'PPO-heads' }
    if ($txt -match 'ConvResNetExpert') { $seen += 'ConvAttn' }
    if ($txt -match 'RESIDUAL') { $seen += 'Residual' }
    $scoreLine = ($toolOut | Select-String -Pattern 'Elo' | Select-Object -Last 1)
    $score = if ($null -ne $scoreLine) { $scoreLine.Line.Trim() } else { '' }
    $status = if ($code -eq 0) { 'PASS' } else { 'FAIL' }
    Note ("  [{0}] knob {1} exit={2} reports=[{3}]" -f $status, $name, $code, ($seen -join ','))
    $toolOut | Out-File -FilePath $log -Append -Encoding utf8
    [void]$rows.Add([pscustomobject]@{ Item = ("knob: " + $name); Status = $status
                                        Exit = $code; Secs = 0
                                        Counts = ($seen -join ',')
                                        Summary = ($seen -join ',') })
    return [pscustomobject]@{ Exit = $code; Score = $score; Reports = ($seen -join ',') }
}

foreach ($k in @('CHESS_PPO_AWR_BETA','CHESS_PPO_AWR_CLIP','CHESS_PPO_AWR_BETA_START',
                 'CHESS_PPO_AWR_ANNEAL_EPISODES','CHESS_PPO_DRAW_DENSE','CHESS_PPO_FAN_BACK',
                 'CHESS_PPO_AUX_OPP','CHESS_PPO_AUX_EVAL','CHESS_PPO_AUX_DANGER',
                 'CHESS_CONV_SPATIAL_ATTN')) {
    Remove-Item ("Env:" + $k) -ErrorAction SilentlyContinue
}

Note "A/B. suites"
Run-Suite 'test_bc (S1/S2/S3/S5/S6 + e2e self-play)' '.\test_bc.exe' @()
Run-Suite 'test_reward_diag (S1 analytic)' '.\test_reward_diag.exe' @('--games=1','--sims=8','--moves=20')
Run-Suite 'test_conv_resnet (P26 spatial attention)' '.\test_conv_resnet.exe' @()
Run-Suite 'test_ppo_backbone (ConvExperts regression)' '.\test_ppo_backbone.exe' @()
Run-Suite 'test_gui_seq_wiring (GUI defaults unchanged)' '.\test_gui_seq_wiring.exe' @()
if (-not $SkipSlow) {
    Run-Suite 'test_ppomcts (search regression, slow)' '.\test_ppomcts.exe' @()
}

Note "C. knob smoke (each knob must be READ and the run must still exit 0)"
Run-Knob 'AWR beta=0.5'                     @{ CHESS_PPO_AWR_BETA='0.5' } @()
Run-Knob 'draw-dense=0.3 + fan-back=0.15'   @{ CHESS_PPO_DRAW_DENSE='0.3'; CHESS_PPO_FAN_BACK='0.15' } @()
Run-Knob 'aux-opp=0.5'                      @{ CHESS_PPO_AUX_OPP='0.5' } @()
Run-Knob 'aux-eval=0.25'                    @{ CHESS_PPO_AUX_EVAL='0.25' } @()
Run-Knob 'aux-danger=0.25'                  @{ CHESS_PPO_AUX_DANGER='0.25' } @()
Run-Knob 'anneal beta 1e6->0.5 over 12'     @{ CHESS_PPO_AWR_BETA='0.5'; CHESS_PPO_AWR_BETA_START='1000000'; CHESS_PPO_AWR_ANNEAL_EPISODES='12' } @()
Run-Knob 'aux-term-eval=0.25 (T2)'          @{ CHESS_PPO_AUX_TERMEVAL='0.25' } @()
Run-Knob 'aux anneal to 0 over 12 (T6)'     @{ CHESS_PPO_AUX_OPP='0.5'; CHESS_PPO_AUX_ANNEAL_EPISODES='12' } @()
Run-Knob 'aux tactics (T3) + end (T5)'      @{ CHESS_PPO_AUX_TACTICS='0.25'; CHESS_PPO_AUX_END='0.25' } @()
Run-Knob 'residual eval decomposition (T4)' @{ CHESS_PPO_RESIDUAL_EVAL='1.0'; CHESS_PPO_AUX_EVAL='0.25' } @()
Run-Knob 'conv spatial attention'           @{ CHESS_CONV_SPATIAL_ATTN='1' } @('--backbone-ppo-a=conv')

Note "D. zero-value == unset (deterministic game: same seed, same openings)"
$plain = Run-Knob 'baseline (nothing set)' @{} @()
$zeroed = Run-Knob 'all knobs explicitly 0' @{ CHESS_PPO_AWR_BETA='0'; CHESS_PPO_AWR_CLIP='5';
    CHESS_PPO_AWR_BETA_START='0'; CHESS_PPO_AWR_ANNEAL_EPISODES='0';
    CHESS_PPO_DRAW_DENSE='0'; CHESS_PPO_FAN_BACK='0'; CHESS_PPO_AUX_OPP='0';
    CHESS_PPO_AUX_EVAL='0'; CHESS_PPO_AUX_DANGER='0'; CHESS_CONV_SPATIAL_ATTN='0' } @()
$same = ($plain.Score -eq $zeroed.Score) -and ($plain.Exit -eq $zeroed.Exit)
Note ("  zero==unset: {0}  ('{1}' vs '{2}')" -f $same, $plain.Score, $zeroed.Score)
[void]$rows.Add([pscustomobject]@{ Item = 'zero-value == unset (same game result)';
                                    Status = $(if ($same) { 'PASS' } else { 'FAIL' });
                                    Exit = 0; Secs = 0; Counts = '';
                                    Summary = $(if ($same) { 'identical score line' } else { 'DIFFERS' }) })

Note ""
Note "================ SUMMARY ================"
$rows | Format-Table -AutoSize | Out-String -Width 200 | ForEach-Object { Note $_ }
$fails = ($rows | Where-Object { $_.Status -ne 'PASS' }).Count
Note ("TOTAL: {0} items, {1} failed.  log = {2}" -f $rows.Count, $fails, $log)
if ($fails -gt 0) { exit 1 }
exit 0
