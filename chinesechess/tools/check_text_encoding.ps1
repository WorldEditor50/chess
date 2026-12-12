# ============================================================================
#  check_text_encoding.ps1 -- guard against "mojibake" text corruption
# ============================================================================
#  Why: this repository once lost roughly two thirds of a Chinese technical
#  document because it was written through a lossy encoding round-trip
#  (UTF-8 bytes decoded as CP936/GBK, invalid pairs replaced by '?', then saved
#  back as UTF-8).  Every such '?' eats TWO bytes, so newlines, spaces, digits
#  and punctuation disappear together with the characters.
#  Rules and the repair procedure: chinesechess/docs/encoding_safety_for_agents_2026_11.md
#
#  HARD problems (exit 1) -- the file content is damaged or unreadable:
#    [NOT-UTF8]   file is not valid UTF-8 (GBK-encoded or byte-damaged)
#    [MOJIBAKE]   >=2% of CJK lines carry mojibake-signature characters
#                 (>=1 such line; see the "quoted samples" note below)
#    [FFFD]       contains U+FFFD replacement characters
#
#  MOJIBAKE counting rule (2026-12, ledger item E2/E2b):
#    A line is a "hit" only if the signature survives the **sample-stripping**
#    below AND dominates that line's CJK content: fenced code blocks, inline
#    `code` spans and quoted spans (ASCII "..." and the full-width forms
#    U+201C/D, U+300C/D, U+300E/F) are removed first, then a line counts only
#    when >=30% of its remaining CJK characters are signature characters.
#    Reason: several docs in this repo *quote* mojibake on purpose
#    (encoding_safety_for_agents_2026_11.md and the ledger itself), and
#    tightening the threshold without this rule flagged exactly those five
#    files instead of real damage (E2b measured: 5 false positives at ratio
#    0.02 / minLines 1).  With the rule, the worst remaining file is 0.11%
#    (one quoted sample in CMakeLists.txt) while a double-encoded file still
#    hits ~86-100%.  Self-test (2026-12): a 12-line fully corrupted file is
#    reported at 86%, a doc quoting the same sample in `code` / “quotes” /
#    a fence passes; the whole repo is green at 0.02/1.
#
#  INFO (printed with -Verbose, never fails the run) -- repo already has these:
#    [BOM]        UTF-8 BOM present (deliberate for MSVC sources and .ps1)
#    [EOL-MIXED]  mixed CRLF and LF endings (git normalises on commit)
#
#  The script source is deliberately ASCII-only: a .ps1 file without a BOM is
#  decoded with the ANSI code page by PowerShell 5.1, so any non-ASCII literal
#  here would be corrupted before it ever runs.
#
#  Usage:
#    powershell -NoProfile -File tools\check_text_encoding.ps1
#    powershell -NoProfile -File tools\check_text_encoding.ps1 -Root .\docs
#    powershell -NoProfile -File tools\check_text_encoding.ps1 -Quiet
#    powershell -NoProfile -File tools\check_text_encoding.ps1 -Verbose
#
#  Exit code: 0 = no hard problem, 1 = hard problem found, 2 = bad arguments.
# ============================================================================
[CmdletBinding()]
param(
    [string]$Root = "",
    [switch]$Quiet,
    [double]$MojibakeRatio = 0.02,
    [int]$MojibakeMinLines = 1
)

$ErrorActionPreference = 'Stop'

# --- mojibake signature alphabet -------------------------------------------
# Characters a UTF-8 Chinese byte stream turns into when it is mis-decoded as
# CP936/GBK.  They are rare in real Chinese prose and extremely frequent in
# corrupted text; the list was derived from this repo's clean docs (see the doc,
# section 4).  Stored as code points so this file stays pure ASCII.
$MojibakeCodePoints = @(
    0x951B, 0x20AC, 0x6D93, 0x9428, 0x9286, 0x9359, 0x935A, 0x93C8, 0x6B91, 0x93C4,
    0x7AF4, 0x7D1D, 0x6D60, 0x7D1A, 0x6769, 0x7039, 0x95B2, 0x9352, 0x69F8, 0x93C9,
    0x934F, 0x6FB6, 0x5D85, 0x7481, 0x7F01, 0x705E, 0x7D19, 0x5C7C, 0x93C1, 0x7B09,
    0x591B, 0x7487, 0x9225, 0x581D, 0x5C7D, 0x93C2, 0x52EB, 0x6D5C, 0x9239, 0x2103,
    0x93B5, 0x5C7E, 0x9366, 0x7D30, 0xE044, 0x7035, 0x669F, 0x52EC, 0x93CD, 0x5BB8,
    0x9354, 0x6D94, 0x93C0, 0x5A06, 0x9429, 0x93C3, 0xE21A, 0x581F, 0x5B2A, 0x9350,
    0x65BA, 0x95AB, 0x701B, 0x9422, 0x5908, 0x7470, 0x5BEE, 0x64B3, 0x6D63, 0x6E6A,
    0x741B, 0x9477, 0x6E41, 0xE1EE, 0x3125, 0x59E3, 0x6093, 0x5744, 0x4F78, 0x93BA,
    0x7EFE, 0x5D86, 0x704F, 0x59DD, 0x5C83, 0xE045, 0x93B6, 0x9365, 0x8133, 0x9351,
    0x5BF0, 0x91DC, 0x5158, 0x6D7C, 0x93B4, 0x9357, 0x6434, 0x6564, 0x6E70, 0x675E,
    0x579A, 0x941C, 0x6402, 0x74BA, 0x3126, 0x7D31, 0x9470, 0x5A0C, 0x30E5, 0x7584,
    0x567A, 0x922C, 0x5D87, 0x4F79, 0x95AD, 0x6924, 0x54C4, 0x52ED, 0x6B0E, 0x95AE,
    0x8930, 0x772C, 0x934A, 0x9A9E, 0x2033, 0x5909, 0x52EA, 0x590B, 0x5A09, 0x578E,
    0x6C2D, 0x52EE, 0x5FD4, 0x5678, 0x58A0, 0x7E56, 0x9473, 0x7455, 0x922D, 0x6960
)
$MojibakeAlphabet = -join ($MojibakeCodePoints | ForEach-Object { [char]$_ })
$MojibakeRegex = [regex]('[' + [regex]::Escape($MojibakeAlphabet) + ']')
$CjkRegex = [regex]('[\u4e00-\u9fff]')
$FffdRegex = [regex]([string][char]0xFFFD)

# --- sample-stripping (see the header note) --------------------------------
# A fenced code block (``` or ~~~) is skipped entirely; inline `code` spans and
# quoted spans are removed from each remaining line before testing.  Quotes
# cover ASCII "..." plus the full-width double/single quotation marks used by
# this repo's prose (U+201C/D, U+300C/D, U+300E/F) -- a sample quoted with
# with the full-width forms must be treated the same as an ASCII-quoted one.
# Rationale: this repo carries docs that QUOTE mojibake samples on purpose.
$FenceRegex = [regex]('^\s*(```|~~~)')
$InlineCodeRegex = [regex]('`[^`]*`')
$Q = @(0x0022, 0x201C, 0x300C, 0x300E)
$Qc = @(0x0022, 0x201D, 0x300D, 0x300F)
$qPat = ''
foreach ($i in 0..3) {
    $l = [string][char]$Q[$i]; $r = [string][char]$Qc[$i]
    if ($qPat.Length -gt 0) { $qPat += '|' }
    $qPat += ('[' + [regex]::Escape($l) + '][^' + [regex]::Escape($r) + ']*[' +
              [regex]::Escape($r) + ']')
}
$QuotedSpanRegex = [regex]($qPat)

$SkipDirRegex = '\\(\.git|node_modules|build[\w\-]*|\.r1build|\.cache|\.vs|__pycache__)(\\|$)'
$SkipExtRegex = '\.(exe|dll|lib|obj|o|a|pdb|ilk|dat|bin|png|jpg|jpeg|gif|ico|zip|7z|zstd|db|so|dylib|pdf|docx|xlsx)$'

if ([string]::IsNullOrWhiteSpace($Root)) {
    $Root = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path))
}
if (-not (Test-Path -LiteralPath $Root)) {
    Write-Error "root not found: $Root"
    exit 2
}
$Root = (Resolve-Path -LiteralPath $Root).Path

$strictUtf8 = New-Object System.Text.UTF8Encoding($false, $true)
$hard = New-Object System.Collections.Generic.List[string]
$info = New-Object System.Collections.Generic.List[string]
$scanned = 0

$files = Get-ChildItem -LiteralPath $Root -Recurse -File -ErrorAction SilentlyContinue | Where-Object {
    $_.Length -gt 0 -and
    $_.Length -lt 16MB -and
    $_.FullName -notmatch $SkipDirRegex -and
    $_.FullName -notmatch $SkipExtRegex
}

foreach ($f in $files) {
    $bytes = [System.IO.File]::ReadAllBytes($f.FullName)
    $rel = $f.FullName.Substring($Root.Length).TrimStart('\')

    if ($bytes.Length -ge 3 -and $bytes[0] -eq 0xEF -and $bytes[1] -eq 0xBB -and $bytes[2] -eq 0xBF) {
        $info.Add("[BOM]        $rel")
    }

    try { $text = $strictUtf8.GetString($bytes) }
    catch {
        $hard.Add("[NOT-UTF8]   $rel")
        continue
    }
    if ($text.IndexOf([char]0) -ge 0) { continue }   # binary after all
    $scanned++

    $fffd = $FffdRegex.Matches($text).Count
    if ($fffd -gt 0) { $hard.Add("[FFFD x$fffd] $rel") }

    $cjkLines = 0; $hitLines = 0
    $inFence = $false
    foreach ($line in ($text -split "`n")) {
        if ($FenceRegex.IsMatch($line)) { $inFence = -not $inFence; continue }
        if ($inFence) { continue }
        # strip deliberately quoted samples, then count (E2/E2b rule)
        $probe = $InlineCodeRegex.Replace($line, '')
        $probe = $QuotedSpanRegex.Replace($probe, '')
        if (-not $CjkRegex.IsMatch($probe)) { continue }
        $cjkLines++
        # a line is a hit only when the signature DOMINATES its CJK content
        # (>=30% of this line's CJK characters are signature characters).
        # A whole-line sample (real damage) is ~100%; a stray quoted sample
        # that survived stripping is a few characters in a long sentence.
        $nc = $CjkRegex.Matches($probe).Count
        $nm = $MojibakeRegex.Matches($probe).Count
        if ($nc -gt 0 -and ($nm / $nc) -ge 0.3) { $hitLines++ }
    }
    if ($cjkLines -ge 5 -and $hitLines -ge $MojibakeMinLines) {
        $ratio = $hitLines / $cjkLines
        if ($ratio -ge $MojibakeRatio) {
            $hard.Add(("[MOJIBAKE {0}%] {1}" -f [math]::Round($ratio * 100, 0), $rel))
        }
    }

    $crlf = ([regex]::Matches($text, "`r`n")).Count
    $lf = ([regex]::Matches($text, "`n")).Count
    if ($crlf -gt 0 -and $lf -gt $crlf) { $info.Add("[EOL-MIXED]  $rel") }
}

if (-not $Quiet) {
    Write-Host ("text files checked: {0}   (root: {1})" -f $scanned, $Root)
    if ($hard.Count -eq 0) {
        Write-Host "OK: every text file is valid UTF-8 with no U+FFFD and no mojibake signature." -ForegroundColor Green
    }
    else {
        Write-Host ("HARD PROBLEMS: {0}" -f $hard.Count) -ForegroundColor Yellow
        $hard | ForEach-Object { Write-Host ("  " + $_) }
        Write-Host ""
        Write-Host "Repair rules: chinesechess/docs/encoding_safety_for_agents_2026_11.md" -ForegroundColor Yellow
    }
    if ($PSBoundParameters.ContainsKey('Verbose') -and $info.Count -gt 0) {
        Write-Host ""
        Write-Host ("INFO (not a failure): {0}" -f $info.Count) -ForegroundColor DarkGray
        $info | ForEach-Object { Write-Host ("  " + $_) -ForegroundColor DarkGray }
    }
}

if ($hard.Count -eq 0) { exit 0 } else { exit 1 }
