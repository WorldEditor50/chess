# 2026-12-19  T25: open the inference channel -- how much does the CRITIC contribute to the
#             move choice when it is actually allowed into the search?
#
# Why this is the first thing to measure (docs §10.9):
#   the aux heads all push gradients into the shared trunk h, and h has exactly two exits at
#   inference: the policy prior (PUCT) and the critic V (leaf value). The GUI / bench default
#   is `leafHandBlend = 1.0`, i.e. the leaf value is the HAND eval only -> the critic is
#   bypassed -> every value-side improvement (Phi head, terminal-Phi head, end-class head,
#   draw-dense reward) has **no path** to the move choice. Before investing in better value
#   labels we must know whether V is worth anything at all.
#
# Protocol: identical to the recorded baseline (24 games, sims-a=1600, paired openings,
# seed 20261218, backbone mlp, cot 2), only `--hand-blend-ppo-a` changes:
#   b1  : 1.0  (known: ab-4 16.7% 2/18/4 | ab-3 35.4% 4/11/9)  <- the current default mouth
#   b05 : 0.5  (half hand, half critic)
#   b0  : 0.0  (**pure critic**; the class default before the GUI overrode it)
param(
    [string]$Arm = 'b0',
    [string]$Prefix = 'weights/_temp_train_ppomcts_mlp_cot',
    [int]$EvalGames = 24,
    [int]$EvalSims = 1600
)
$ErrorActionPreference = 'Continue'
$bin = 'E:\home\code\chess\chinesechess\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release'
$log = Join-Path $env:TEMP ("t25_" + $Arm + ".log")
Set-Location $bin

$envNames = 'CHESS_PPO_AWR_BETA','CHESS_PPO_AWR_CLIP','CHESS_PPO_AWR_BETA_START',
    'CHESS_PPO_AWR_ANNEAL_EPISODES','CHESS_PPO_AWR_CRITIC','CHESS_PPO_AWR_ADV_BASELINE',
    'CHESS_PPO_DRAW_DENSE','CHESS_PPO_FAN_BACK','CHESS_PPO_AUX_OPP','CHESS_PPO_AUX_EVAL',
    'CHESS_PPO_AUX_DANGER','CHESS_PPO_AUX_TERMEVAL','CHESS_PPO_AUX_TACTICS','CHESS_PPO_AUX_END',
    'CHESS_PPO_AUX_ANNEAL_EPISODES','CHESS_PPO_RESIDUAL_EVAL','CHESS_PPO_HAND_BLEND',
    'CHESS_PPO_HAND_K','CHESS_PPO_HAND_POS','CHESS_PPO_CPUCT'
foreach ($n in $envNames) { Remove-Item ("Env:" + $n) -ErrorAction SilentlyContinue }

$b = '1.0'
switch ($Arm) {
    'b1'  { $b = '1.0' }
    'b05' { $b = '0.5' }
    'b0'  { $b = '0.0' }
    default { Write-Host "unknown arm $Arm"; exit 2 }
}

function Note([string]$s) {
    $s | Out-File -FilePath $log -Append -Encoding utf8
    Write-Host $s
}
function Eval-Ab([string]$tag, [string]$prefix, [int]$depth) {
    $toolOut = & .\bench_agent_arena.exe --mode=match --a=ppo --b=ab "--depth=$depth" `
        "--games=$EvalGames" "--sims-a=$EvalSims" '--sims-b=1' '--plies=200' `
        '--opening=4' '--seed=20261218' '--paired-openings' '--backbone-ppo-a=mlp' `
        "--load-a=$prefix" "--hand-blend-ppo-a=$b" '--cot-ppo-a=2' 2>&1
    $v = ($toolOut | Select-String -Pattern 'VERDICT' | Select-Object -Last 1)
    $line = if ($null -ne $v) { $v.Line.Trim() } else { '(no VERDICT)' }
    Note ("    eval[{0}] vs ab-{1}: {2}" -f $tag, $depth, ($line -replace '^VERDICT: PASS \| ppo vs ab \| ', ''))
    $toolOut | Out-File -FilePath $log -Append -Encoding utf8
    return ([regex]::Match($line, '\d+/\d+/\d+')).Value
}

Note ("=== T25 arm {0} (hand-blend={1}) start {2} ===" -f $Arm, $b, (Get-Date -Format o))
$a4 = Eval-Ab $Arm $Prefix 4
$a3 = Eval-Ab $Arm $Prefix 3
Note ("ARM {0} (b={1}): ab-4 {2} | ab-3 {3}   (b=1.0 reference: 2/18/4 = 16.7% / 4/11/9 = 35.4%)" -f `
      $Arm, $b, $a4, $a3)
