# tools/verify_match_ui.ps1
#
# End-to-end check of the Agent-vs-Agent arena through the real GUI
# (see chinesechess/docs/agents_design.md section 9). Launches chess.exe, optionally selects
# the two competing agents in the combo boxes, sets the number of games, starts
# the match, and reads the result text back.
#
# It drives the app through Windows UI Automation instead of simulated
# keystrokes, for two reasons learned the hard way:
#
#   * SendKeys only works when the app owns the foreground, and
#     WScript.Shell.AppActivate fails silently when the console has it. UIA
#     InvokePattern / SelectionItemPattern work regardless of focus.
#   * UIA also hands back the widget rectangles and their text, so the script can
#     *assert on the result label* instead of trying to OCR pixels.
#
# Usage (from the repo root):
#   powershell -ExecutionPolicy Bypass -File tools/verify_match_ui.ps1
#   powershell ... -File tools/verify_match_ui.ps1 -Games 2 -Full
#   powershell ... -File tools/verify_match_ui.ps1 -AIndex 7 -BIndex 0 -Full
#   powershell ... -File tools/verify_match_ui.ps1 -AIndex 9 -BIndex 0 -Full `
#       -LogFile build\match_ui_app.log     # 顺便核对 "[weights] 保存" 的计时行
#   :: 复现"对弈结束的静默保存 x 后台训练"那个崩溃场景 (2026-09 用户报的):
#   powershell ... -File tools/verify_match_ui.ps1 -TrainIndex 5 -AIndex 5 -BIndex 0 `
#       -Games 1 -Full -LogFile build\match_ui_crash.log
#
# Combo order in the window: 0 = 对战AI, 1 = A方, 2 = B方, 3 = 历史对局.
# Agent order inside each agent combo (= MainWindow::kAgents, 2026-09 起):
#   0 Alpha-Beta, 1 MCTS, 2 PG, 3 DQN, 4 PPO+MCTS (TB 专家),
#   5 PPO+MCTS (MLP 专家), 6 DQN+MCTS, 7 EVAB, 8 SAC+MCTS+AlphaZero,
#   9 SAC+MCTS+AlphaZero (稀疏 MoE + TransformerBlock 专家), 10 DQN+AB.
#   第 5 项是"同一套 PPO+MCTS 实现 + 另一种骨干", 所以 4 与 5 可以直接对弈比较。
#   **插入新 agent 时必须同步改这里的 $shortName 表**(它是按下标取短名的)。
#   注: 9 = SAC+AZ-MoE 每步 16 次模拟只是**搜索**约 175 ms, 一手还要跑一次在线
#   learnBatch, 端到端实测 ~2.3 s/手 (chinesechess/docs/agents_design.md 13.6)。
#
# ASCII only in code; the Chinese literals below are matched against the UI, so
# this file must be saved as UTF-8 **with BOM** for Windows PowerShell to
# decode it correctly.
#
# 注意: 有些编辑器/补丁工具保存 UTF-8 时会**丢掉 BOM** (本仓库踩过一次: 改完这个
# 文件再跑, Windows PowerShell 按 ANSI 解码, 中文串被拆成乱码, 报出来的却是一堆
# "Missing expression after ','" 之类**和真正原因毫无关系**的语法错)。
# 改完请确认前三个字节是 EF BB BF:
#   [System.IO.File]::ReadAllBytes("tools\verify_match_ui.ps1")[0..2]

param(
    [string]$Exe = "",
    [int]$Games = 1,
    [switch]$Full,           # wait for the whole match instead of aborting early
    [int]$TimeoutSec = 300,
    # 等"开始对弈"按钮变 enabled (= startupLoad 完成) 的上限, 秒。默认 120。
    # 启动耗时取决于 weights/ 里有什么 (大权重越多越慢), 环境慢就调大 —— 见下面
    # 那段注释: 写死 30 s 会把"还没加载完"误报成"加载失败"。
    # [2026-10] 实测这台机器上冷启动 = 约 40 s (README 记录的同一个数), 其中
    # "PPO+MCTS: 17.1 s / SAC+AZ-MoE 读权重 11.3 s / DQN+AB 3.6 s" 三块就占了大头
    # (日志见 -LogFile 的 [weights] 行) —— 30 s 必然超时, 于是**默认路径**每次都在
    # "start button never became enabled within 30 s" 上假失败。默认值提到 120。
    [int]$StartupTimeoutSec = 120,
    [int]$AIndex = -1,       # agent index for side A (-1 = leave the default)
    [int]$BIndex = -1,       # agent index for side B
    # "对战AI" 组合框 (0) 选哪个 agent —— 它决定**后台训练的目标**。
    # 设成与 A/B 同一个 agent 就能复现"对弈结束的静默保存 × 后台训练"那个崩溃场景
    # (2026-09 用户报的), 所以它是这个脚本里唯一一个"为了压竞态"而存在的参数。
    [int]$TrainIndex = -1,
    [switch]$KeepOpen,
    # 把 chess.exe 的 qInfo/qWarning 输出重定向到这里 (stdout 会写到 "<LogFile>.out")。
    # 默认不重定向: 保持和以前完全一样的启动方式, 免得改了这个脚本的行为。
    # 需要看 "[weights] 保存 ... : N ms" 这类计时行时才传它。
    [string]$LogFile = "",
    # 打完第一场后**在同一进程里再打一场**, 并断言奖励读数里仍然只有两条线。
    # 这是 C12("每跑一场就多挂两条空线")的端到端钉子: 那个 bug 只在第二场之后才看得见
    # (第一场是 2 条, 第二场变 4 条, 两条永远"暂无")。
    [switch]$TwoMatches
)

$ErrorActionPreference = "Stop"
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
Add-Type -AssemblyName System.Windows.Forms
# ---- [2026-09] [W32.MU] 的定义必须放在**顶层** ----
# mouse_event 的定义原来写在 Select-ComboItem() **函数体里**, 而它在别处 (双击放大
# 那一节) 也被用到 —— 于是"不给 -AIndex/-BIndex、让脚本用默认对局"这条**默认路径**
# 从来没调用过那个函数, 类型就不存在, 脚本在跑完全部断言之后抛
#    Unable to find type [W32.MU]
# 并把退出码变成 1 —— 前面所有断言其实都通过了, 却看起来像整次验证失败。
# 放到顶层就与调用顺序无关了。
Add-Type -MemberDefinition @'
[DllImport("user32.dll")] public static extern void mouse_event(uint f,uint dx,uint dy,uint d,int e);
'@ -Name MU -Namespace W32 -PassThru | Out-Null

if ($Exe -eq "") {
    $Exe = Join-Path $PSScriptRoot "..\build\Desktop_Qt_6_9_2_MSVC2022_64bit-Release\chess.exe"
}
$Exe = (Resolve-Path $Exe).Path
$exeDir = Split-Path $Exe -Parent

# 从普通 shell 启动时 PATH 里通常没有 Qt 的 bin, 进程会以 0xC0000135
# (STATUS_DLL_NOT_FOUND) 直接退出 —— 表现出来只是"窗口没起来", 很容易被误判成
# 应用启动崩了。所以这里先确认 Qt6Widgets.dll 能找到, 找不到就在常见的 Qt 安装
# 目录里搜一个并前置到 PATH。ctest 那边是用 ENVIRONMENT_MODIFICATION 解决的
# (见 CMakeLists.txt 的 test_match)。
$qtFound = $false
foreach ($d in ($env:PATH -split ';')) {
    if ($d -ne "" -and (Test-Path (Join-Path $d "Qt6Widgets.dll"))) {
        $qtFound = $true
        break
    }
}
if (-not $qtFound) {
    $hit = Get-ChildItem -Path "C:\Qt\*\msvc*\bin\Qt6Widgets.dll" -ErrorAction SilentlyContinue |
           Select-Object -First 1
    if ($null -ne $hit) {
        $env:PATH = $hit.DirectoryName + ";" + $env:PATH
        Write-Output ("Qt bin prepended = {0}" -f $hit.DirectoryName)
    } else {
        Write-Output "WARNING: Qt6Widgets.dll not found on PATH and not under C:\Qt\*\msvc*\bin"
    }
}

function Find-ByName([string]$name) {
    $cond = New-Object System.Windows.Automation.PropertyCondition(
        [System.Windows.Automation.AutomationElement]::NameProperty, $name)
    return $script:root.FindFirst(
        [System.Windows.Automation.TreeScope]::Descendants, $cond)
}

function All-Texts {
    $cond = New-Object System.Windows.Automation.PropertyCondition(
        [System.Windows.Automation.AutomationElement]::ControlTypeProperty,
        [System.Windows.Automation.ControlType]::Text)
    $all = $script:root.FindAll(
        [System.Windows.Automation.TreeScope]::Descendants, $cond)
    $out = @()
    foreach ($t in $all) { $out += $t.Current.Name }
    return $out
}

# 按 Name 找控件并读它的 HelpText (AccessibleDescription)。
# 曲线控件的内容全是画出来的, UIA 读不到数字 —— 它把状态写进
# AccessibleDescription, 这里就当"曲线的仪表读数"用。
function Get-Desc([string]$name) {
    $e = Find-ByName $name
    if ($null -eq $e) { return "" }
    return [string]$e.Current.HelpText
}

# 按 Name **前缀**找一个控件元素本身 (不是它的 HelpText)。
# 为什么需要它 (2026-10): CurveChart 的 accessibleName 现在是 "<标题> · n=<点数>"
# (把点数放进 Name 是为了让脚本能断言"曲线真的在长" —— Description 在 Qt 的 UIA 桥里
# 读不到)。于是"精确名字查找"会静默返回 null, 症状却是"双击没打开放大窗口"。
function Find-ByNamePrefix([string]$prefix) {
    $cond = New-Object System.Windows.Automation.PropertyCondition(
        [System.Windows.Automation.AutomationElement]::IsControlElementProperty, $true)
    foreach ($t in $script:root.FindAll(
            [System.Windows.Automation.TreeScope]::Descendants, $cond)) {
        if ([string]$t.Current.Name -like "$prefix*") { return $t }
    }
    return $null
}

# 同上, 但按**名字前缀**找 (文案会改: 例 "环境奖励 (每手累计..." 后面挂了口径说明)。
# 找不到时返回 "" 并**打印一条警告** —— 静默返回空会把"文案改了"伪装成"没数据"。
function Get-DescPrefix([string]$prefix) {
    $cond = New-Object System.Windows.Automation.PropertyCondition(
        [System.Windows.Automation.AutomationElement]::IsControlElementProperty, $true)
    $all = $script:root.FindAll(
        [System.Windows.Automation.TreeScope]::Descendants, $cond)
    foreach ($t in $all) {
        if ([string]$t.Current.Name -like "$prefix*") {
            return [string]$t.Current.HelpText
        }
    }
    Write-Output ("[warn] 找不到名字以 '{0}' 开头的控件 (文案改了? 这条读数会是空的)" -f $prefix)
    return ""
}

# 界面上所有列表项的文字 (逐局明细在 QListWidget 里)
function All-ListItems {
    $cond = New-Object System.Windows.Automation.PropertyCondition(
        [System.Windows.Automation.AutomationElement]::ControlTypeProperty,
        [System.Windows.Automation.ControlType]::ListItem)
    $all = $script:root.FindAll(
        [System.Windows.Automation.TreeScope]::Descendants, $cond)
    $out = @()
    foreach ($t in $all) { $out += $t.Current.Name }
    return $out
}

function Set-Games([double]$v) {
    $cond = New-Object System.Windows.Automation.PropertyCondition(
        [System.Windows.Automation.AutomationElement]::ControlTypeProperty,
        [System.Windows.Automation.ControlType]::Spinner)
    $spins = $script:root.FindAll(
        [System.Windows.Automation.TreeScope]::Descendants, $cond)
    if ($spins.Count -lt 1) { throw "no spinner found" }
    $pat = $null
    if (-not $spins.Item(0).TryGetCurrentPattern(
            [System.Windows.Automation.RangeValuePattern]::Pattern, [ref]$pat)) {
        throw "games spinner has no RangeValue pattern"
    }
    $pat.SetValue($v)
}

# Select item n of combo m.
#
# SelectionItemPattern.Select() on a Qt combo popup item silently does nothing:
# the first version of this script printed the item's name, looked like it had
# worked, and then ran the *default* pairing (Alpha-Beta vs EVAB) while claiming
# to test SAC+AZ. So now the item is clicked with the mouse and the combo's own
# current value is verified before returning.
function Select-ComboItem([int]$comboIndex, [int]$itemIndex) {

    $cond = New-Object System.Windows.Automation.PropertyCondition(
        [System.Windows.Automation.AutomationElement]::ControlTypeProperty,
        [System.Windows.Automation.ControlType]::ComboBox)
    $combos = $script:root.FindAll(
        [System.Windows.Automation.TreeScope]::Descendants, $cond)
    if ($combos.Count -le $comboIndex) { throw "combo $comboIndex not found" }
    $cb = $combos.Item($comboIndex)

    $expand = $null
    $canExpand = $cb.TryGetCurrentPattern(
        [System.Windows.Automation.ExpandCollapsePattern]::Pattern, [ref]$expand)
    if (-not $canExpand) { throw "combo $comboIndex cannot be expanded" }
    $expand.Expand()
    Start-Sleep -Milliseconds 500

    $liCond = New-Object System.Windows.Automation.PropertyCondition(
        [System.Windows.Automation.AutomationElement]::ControlTypeProperty,
        [System.Windows.Automation.ControlType]::ListItem)
    $items = $cb.FindAll([System.Windows.Automation.TreeScope]::Descendants, $liCond)
    if ($items.Count -le $itemIndex) {
        $expand.Collapse()
        throw "combo $comboIndex has no item $itemIndex (count=$($items.Count))"
    }
    $target = $items.Item($itemIndex)
    $want = $target.Current.Name
    $r = $target.Current.BoundingRectangle
    if ($r.Width -gt 0 -and $r.Height -gt 0) {
        $x = [int]($r.X + $r.Width / 2)
        $y = [int]($r.Y + $r.Height / 2)
        [System.Windows.Forms.Cursor]::Position =
            New-Object System.Drawing.Point($x, $y)
        Start-Sleep -Milliseconds 150
        [W32.MU]::mouse_event(0x0002, 0, 0, 0, 0)
        Start-Sleep -Milliseconds 60
        [W32.MU]::mouse_event(0x0004, 0, 0, 0, 0)
    }
    Start-Sleep -Milliseconds 500
    if ($cb.Current.ExpandCollapseState -ne
        [System.Windows.Automation.ExpandCollapseState]::Collapsed) {
        $expand.Collapse()
    }
    # 收起弹窗要等一下再收工: 连续选两个下拉框时, 如果第一个弹窗还没收起,
    # 第二次点击会打在那个仍然打开的弹窗上 (实测把 A 方选成了弹窗里同一位置的
    # 另一个 agent —— 结果标签的校验抓到了它, 这就是那一步校验存在的意义)。
    for ($w = 0; $w -lt 10; $w++) {
        if ($cb.Current.ExpandCollapseState -eq
            [System.Windows.Automation.ExpandCollapseState]::Collapsed) { break }
        Start-Sleep -Milliseconds 200
    }
    Start-Sleep -Milliseconds 400

    # 注意: Qt 的 QComboBox 在 UIA 里 Name 是**空的**, 读不回当前选择。
    # 所以这里只返回"想选的那一项", 真正的校验在下面用**对弈结果标签**做
    # (结果标签里会打印两个 agent 的名字)。
    return $want
}

$proc = $null
if ([string]::IsNullOrEmpty($LogFile)) {
    $proc = Start-Process -FilePath $Exe -WorkingDirectory $exeDir -PassThru
} else {
    # Start-Process 不允许 stdout 和 stderr 用同一个文件, 所以用两个。
    # Qt 的日志走 stderr, 关心的计时行都在 "<LogFile>" 里。
    $proc = Start-Process -FilePath $Exe -WorkingDirectory $exeDir -PassThru `
        -RedirectStandardError $LogFile -RedirectStandardOutput ($LogFile + ".out")
}
Write-Output "launched chess.exe pid=$($proc.Id)"
# 等主窗口真的出来 (固定 sleep 在机器忙的时候会不够, 早先就因此报过
# "hwnd cannot be IntPtr.Zero"; 这里改成最多等 30 s)
$hwnd = [IntPtr]::Zero
for ($i = 0; $i -lt 60; $i++) {
    Start-Sleep -Milliseconds 500
    $q = Get-Process -Id $proc.Id -ErrorAction SilentlyContinue
    if ($null -eq $q) { throw "chess.exe exited early (exit code $($q.ExitCode))" }
    $hwnd = $q.MainWindowHandle
    if ($hwnd -ne [IntPtr]::Zero) { break }
}
Write-Output ("main window ready after ~{0:N1} s" -f ($i * 0.5))

$script:root = $null
try {
    $script:root = [System.Windows.Automation.AutomationElement]::FromHandle($hwnd)
    if ($null -eq $script:root) { throw "no main window handle" }

    $btn = Find-ByName "开始对弈"
    if ($null -eq $btn) { throw "start button not found" }
    # 窗口出现 != 可以交互: startupLoad() 完成之前所有控件都是 disabled 的
    # (这时 SetValue 会抛 "operation is not allowed on a nonenabled element")。
    # 所以等到按钮真的 enabled 再往下走。
    #
    # [2026-09] 等待上限从写死的 30 s 改成可配的 $StartupTimeoutSec (默认仍是 30)。
    # 为什么要放开: 启动耗时**取决于 weights/ 里有什么** —— 留下的临时权重越多越慢。
    # 实测本机 (Qt 6.9.2 / Release): 只有几个小权重时 ~2 s, 而 weights/ 里存着
    # SAC+AZ-MoE 的 3 x 146 MB + 59e5233-MoE 的 TB 专家时, 光"建网 + 读权重"就
    # PPO 9.0 s + SAC-MoE 5.1+6.4 s + 59e5233-MoE 5.0 s ⇒ **30 s 不够**,
    # 而那时的表现是"start button never became enabled (startup load failed?)" ——
    # 一句把"还没加载完"误报成"加载失败"的话 (脚本从此处 throw, 应用被关掉,
    # 日志里其实还在正常打印 [weights] 行)。
    # 所以超时不再是常量: 环境慢就调大它, 而**不是**去删权重或放宽断言。
    $startupWaitSec = if ($StartupTimeoutSec -gt 0) { $StartupTimeoutSec } else { 30 }
    $ready = $false
    $k = 0
    $maxTicks = [int]($startupWaitSec * 2)
    for ($k = 0; $k -lt $maxTicks; $k++) {
        if ($btn.Current.IsEnabled) { $ready = $true; break }
        Start-Sleep -Milliseconds 500
    }
    Write-Output ("start button enabled = {0} (waited ~{1:N1} s, 上限 {2} s)" -f `
        $ready, ($k * 0.5), $startupWaitSec)
    if (-not $ready) { throw "start button never became enabled within $startupWaitSec s (startup load failed? 若是环境慢, 用 -StartupTimeoutSec 调大)" }
    Write-Output ("start button rect = {0}" -f $btn.Current.BoundingRectangle)

    # 每个 agent 在下拉框里的序号 -> 结果标签里会出现的短名。
    #
    # [2026-09 修复] 这里原来是**手抄的下标表**, 文件头还写着"插入新 agent 时必须同步改
    # 它"。加了 Alpha-Beta 三档弱等级 (AGENT_AB_L1/L2/L3, 插在 kAgents 的第 1~3 位)
    # 之后, 手抄的表整体错位 3 位: 序号 1 被当成 MCTS (实际是 AB L1)、序号 7 被当成
    # EVAB (实际是 PPO+MCTS) …… 于是 $wantA/$wantB 与实际参赛方对不上, 结果标签断言
    # 开始**误报** (把对的 agent 报成错的, 或反过来把错的当真的), 而 $expectSave 也跟着错。
    #
    # 现在改成**从源码解析**, 不再手抄任何下标:
    #   * 序号 -> 枚举: MainWindow::kAgents 的顺序 (它就是下拉框的顺序);
    #   * 枚举 -> 短名: ChessBoard::agentDisplayName() 里的 QStringLiteral 字面量
    #     (对弈结果标签用的就是这个名字, 见 MatchStats::summary)。
    # 再交叉校验两张表**逐个类型对得上** —— 任何一边新增/改名而另一边没跟上, 这里当场
    # 抛错, 而不是安静地把断言指向别的 agent。
    $kAgentsSrc = Get-Content -Raw -Encoding UTF8 (Join-Path $PSScriptRoot "..\src\mainwindow.cpp")
    $kAgentsBody = [regex]::Match($kAgentsSrc,
        'const AgentChoice kAgents\[\]\s*=\s*\{(?<body>.*?)\n\};',
        [System.Text.RegularExpressions.RegexOptions]::Singleline)
    if (-not $kAgentsBody.Success) { throw "kAgents[] not found in src/mainwindow.cpp" }
    $comboTypes = @()
    # 注意字符类是 [A-Z0-9_]: 枚举名里有数字 (AGENT_AB_L1) —— 写成 [A-Z_] 会**静默漏掉**
    # 带数字的枚举名 (tools/verify_agent_combo.ps1 正是踩过这个坑)。
    #
    # [2026-10] **#if / #else 的成对行只算一个下拉槽位**: kAgents[] 里有三处
    # `#if defined(X) && X ... #else ... #endif`（DQN+MCTS、SAC+AZ-MoE、DQN+AB 的
    # seq/TB 专家），两个分支写的是**同一个枚举**，运行时只编译其中一个。按行数数
    # 会得到 22 项，而界面里只有 19 项 —— 于是 `-AIndex 15` 实际点到了 SAC+AZ，
    # 脚本却拿 EVAB 的名字去断言结果标签（实测 "A side in result = False
    # (want 'EVAB')"）。两个分支枚举相同，所以"跳过与上一项相同的枚举"正好抵掉偏差。
    foreach ($mm in [regex]::Matches($kAgentsBody.Groups['body'].Value,
            'ChessBoard::(?<type>AGENT_[A-Z0-9_]+)')) {
        $t = $mm.Groups['type'].Value
        if ($comboTypes.Count -gt 0 -and $comboTypes[-1] -eq $t) {
            continue;   /* #if/#else 的另一支: 同一个槽位, 不重复计 */
        }
        $comboTypes += $t
    }
    $dispSrc = Get-Content -Raw -Encoding UTF8 (Join-Path $PSScriptRoot "..\src\chessboard.cpp")
    $dispBody = [regex]::Match($dispSrc,
        'QString agentDisplayName\(ChessBoard::AgentType type\)\s*\{(?<body>.*?)\n\}',
        [System.Text.RegularExpressions.RegexOptions]::Singleline)
    if (-not $dispBody.Success) { throw "agentDisplayName() not found in src/chessboard.cpp" }
    $dispMap = @{}
    foreach ($mm in [regex]::Matches($dispBody.Groups['body'].Value,
            'case\s+ChessBoard::(?<type>AGENT_[A-Z0-9_]+):\s*return\s+QStringLiteral\("(?<name>[^"]+)"\)')) {
        $dispMap[$mm.Groups['type'].Value] = $mm.Groups['name'].Value
    }
    $shortName = @()
    foreach ($t in $comboTypes) {
        if (-not $dispMap.ContainsKey($t)) {
            throw ("no agentDisplayName entry for $t -- 结果标签断言没有可比对的短名 " +
                   "(两张表已经漂移, 先修好再跑)")
        }
        $nm = $dispMap[$t]
        # 短名可能是带 .arg() 的格式串 (Alpha-Beta 三档就写成 "Alpha-Beta L2(深%1)"),
        # 那种情况下源码里读不到确定的数字 —— 这里退回到**不带括号的那一段**
        # ("Alpha-Beta L2"), 它既是实际标签的前缀, 又与同族的其它档位可区分。
        $nm = ($nm -split '\(')[0]
        $shortName += $nm
    }
    # 哪些 agent 的奖励曲线是**学习口径**（材质 x0.1 + 每步代价 + 终局±1）。
    # 权威来源是 chessboard.cpp 的 agentHasLearningRewardTable()；脚本不再按
    # "AIndex > 1" 猜 —— EVAB 有可训练权重但口径按设计是引擎口径（见下面的用法注释）。
    $learnRewardTypes = $null
    $learnBody = [regex]::Match($dispSrc,
        'bool agentHasLearningRewardTable\(ChessBoard::AgentType type\)\s*\{(?<body>.*?)\n\}',
        [System.Text.RegularExpressions.RegexOptions]::Singleline)
    if ($learnBody.Success) {
        $learnRewardTypes = @()
        foreach ($mm in [regex]::Matches($learnBody.Groups['body'].Value,
                'case\s+ChessBoard::(?<type>AGENT_[A-Z0-9_]+):')) {
            $learnRewardTypes += $mm.Groups['type'].Value
        }
        Write-Output ("学习口径 agent (parsed): {0}" -f ($learnRewardTypes -join ", "))
    } else {
        Write-Output "   [warn] agentHasLearningRewardTable() 没解析到: 口径断言退回宽松判据"
    }
    Write-Output ("combo order parsed from source: {0} entries -> {1}" -f
                  $shortName.Count, ($shortName -join ", "))
    $wantA = ""
    $wantB = ""
    if ($TrainIndex -ge 0) {
        # 组合框 0 = "对战AI": 它决定的不是对弈参赛者, 而是**后台训练的目标**
        # (backgroundTrainLoop 训的是 m_agentType)。把它设成与 A/B 相同的 agent,
        # 就是"对弈结束的静默保存"与"后台训练那一轮"抢同一张网的现场 ——
        # 2026-09 用户报的崩溃正是这个组合 (修复见 ChessBoard::saveCurrentAgentModel)。
        Write-Output ("training target (对战AI) = {0}" -f (Select-ComboItem 0 $TrainIndex))
    }
    if ($AIndex -ge 0) {
        $wantA = $shortName[$AIndex]
        Write-Output ("A side agent = {0}" -f (Select-ComboItem 1 $AIndex))
    }
    if ($BIndex -ge 0) {
        $wantB = $shortName[$BIndex]
        Write-Output ("B side agent = {0}" -f (Select-ComboItem 2 $BIndex))
    }
    # 这一场有没有"可训练 agent" (0=Alpha-Beta, 1=MCTS 没有可训练参数, 其余都有)。
    # 它决定三件事适不适用: 损失曲线读数、静默保存那一行、保存计时日志 —— 都是
    # "没有可训练参数就本来不该出现"的东西, 拿它们当失败会把配置问题报成产品 bug。
    $expectSave = ($AIndex -gt 1) -or ($BIndex -gt 1)

    Set-Games $Games
    Start-Sleep -Milliseconds 300
    Write-Output "games set to $Games"

    $btn.GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()
    Start-Sleep -Milliseconds 1200

    $running = ($null -ne (Find-ByName "停止对弈"))
    Write-Output ("match_running = {0}  (button switched to the stop label)" -f $running)

    $final = ""
    # ---- 对局进行中: 奖励曲线的点数必须在涨 ----
    # 用户报过"对弈时奖励曲线没有更新": 原来一局只采一个点, 一局几百手、十几分钟
    # 里曲线一动不动。现在每手一个点, 所以只要对局在走, 读数里的"N 点"就会变大。
    # 这里在对局进行中隔一会儿取一次样, 最后要求"最后一次 > 第一次"。
    $rewardPts = @()
    if ($Full) {
        $deadline = (Get-Date).AddSeconds($TimeoutSec)
        while ((Get-Date) -lt $deadline) {
            foreach ($t in All-Texts) {
                if ($t -like "*共 *局*手*") { $final = $t }
            }
            if ($final -ne "" -and $final -notlike "*进行中*") { break }
            foreach ($t in All-Texts) {
                if ($t -like "奖励*" -and $t -match "(\d+)\s*点") {
                    $rewardPts += [int]$Matches[1]
                    break
                }
            }
            Start-Sleep -Milliseconds 700
        }
    } else {
        Start-Sleep -Seconds 3
        $stop = Find-ByName "停止对弈"
        if ($null -ne $stop) {
            $stop.GetCurrentPattern(
                [System.Windows.Automation.InvokePattern]::Pattern).Invoke()
            Write-Output "invoked stop"
        }
        Start-Sleep -Seconds 4
        $deadline = (Get-Date).AddSeconds(30)
        while ((Get-Date) -lt $deadline) {
            foreach ($t in All-Texts) {
                if ($t -like "*共 *局*手*") { $final = $t }
            }
            if ($final -ne "") { break }
            Start-Sleep -Milliseconds 500
        }
    }

    Write-Output ("result label = " + $final)
    foreach ($t in All-Texts) {
        if ($t -like "AI思考时间:*" -or $t -like "探索+预训练:*") {
            Write-Output ("   " + $t)
        }
    }

    # ---- 新增: 实时比分 / 逐局明细 / 两条曲线 ----
    $score = ""
    $scoreEl = Find-ByName "当前比分:*"
    if ($null -ne $scoreEl) { $score = [string]$scoreEl.Current.Name }
    if ($score -eq "") {
        foreach ($t in All-Texts) {
            if ($t -like "当前比分:*" -or $t -like "最终比分:*") { $score = $t }
        }
    }
    $items = All-ListItems
    # 只看"逐局明细"里的行 (第 N 局: ...): 存权重对话框里也会冒出 ListItem
    $gameLines = @()
    foreach ($it in $items) { if ($it -like "第*局*") { $gameLines += $it } }
    $lossDesc = Get-Desc "训练损失 (每完成一次在线训练一个点)"
    # 奖励曲线的标题在 2026-09 换口径时改过 (现在写明了"学习口径")。按**前缀**取,
    # 免得每次改文案就把这条读数变成空字符串 (那时脚本只会"看起来没数据")。
    $rewardDesc = Get-DescPrefix "环境奖励 (每手累计"
    # 曲线内容是画出来的, UIA 读不到数字; 图下面的数字读数标签才是可读的凭据
    $lossText = ""
    $rewardText = ""
    foreach ($t in All-Texts) {
        if ($t -like "损失 *") { $lossText = $t }
        if ($t -like "奖励*") { $rewardText = $t }
    }
    Write-Output ("score label = " + $score)
    # ---- 对局过程中的增长 (取样在对局进行中完成) ----
    if ($rewardPts.Count -ge 2) {
        $grew = ($rewardPts[$rewardPts.Count - 1] -gt $rewardPts[0])
        Write-Output ("reward curve grew during the match = {0}  (n: {1} -> {2}, {3} 次采样)" -f `
            $grew, $rewardPts[0], $rewardPts[$rewardPts.Count - 1], $rewardPts.Count)
        $rewardOk = $rewardOk -and $grew
    } else {
        Write-Output ("reward curve grew during the match = 跳过 (对局太短, 只采到 {0} 次)" -f `
            $rewardPts.Count)
    }
    Write-Output ("game list items = {0} (其中逐局行 {1})" -f $items.Count, $gameLines.Count)
    foreach ($it in $items) { Write-Output ("   | " + $it) }
    Write-Output ("loss readout   = " + $lossText)
    Write-Output ("reward readout = " + $rewardText)
    if ($lossDesc -ne "") { Write-Output ("loss chart   = " + $lossDesc) }
    if ($rewardDesc -ne "") { Write-Output ("reward chart = " + $rewardDesc) }

    # 每局一行明细 (且行里要有奖励信息)。
    # **只有打完的局才会落一行** (chessboard.cpp: emit matchGameFinished(st.games, ...)),
    # 被中止的那一局不落行 —— 于是默认路径 (开局 3 s 就按"停止对弈") 的场次必然
    # `共 0 局` + 0 条逐局行。旧的写法把"没有逐局行"直接当失败, 报出来的是
    # "RESULT: FAIL" 而脚本里**没有任何一条 FAIL 行** —— 2026-10 就是这么被绊住的:
    # 真正的失败原因不是产品, 而是"中止得太早, 这一场的逐局行还没到该出现的时候"。
    # 现在先算出原始结果, 等下面从结果标签里解析出 $gamesDone 再决定是否真的判定。
    $gameLinesOk = ($gameLines.Count -ge 1) -and ($gameLines[0] -like "*奖励*")
    $listOk = $gameLinesOk
    $scoreOk = ($score -match "\d+\s*:\s*\d+")
    # 奖励曲线每手一个点 (局末再多一个含 ±1 的点) -> 点数至少要赶上总手数。
    # 这是用户那个"对弈时奖励曲线没有更新"的**防回归断言**: 点数≈1 就是 bug 复现。
    $rewardOk = ($rewardText -match "(\d+)\s*点") -and ([int]$Matches[1] -ge 1)
    $rewardPtsFinal = -1
    if ($rewardText -match "(\d+)\s*点") { $rewardPtsFinal = [int]$Matches[1] }
    $plies = -1
    if ($final -match "(\d+)\s*手") { $plies = [int]$Matches[1] }
    $gamesDone = -1
    if ($final -match "共\s*(\d+)\s*局") { $gamesDone = [int]$Matches[1] }
    # ---- 逐局明细检查的适用性 (见上面 $gameLinesOk 的注释) ----
    # 只有"这一场真有局打完"时, "列表里该有逐局行"才是产品承诺; 0 局的场次
    # (默认路径按停止按得太早) 本来就一条都不该有, 这时报 FAIL 是检查自己的错。
    if ($gamesDone -eq 0 -and $gameLines.Count -eq 0) {
        Write-Output "   (跳过逐局明细检查: 本场 0 局完成 —— 逐局行只在局末落一条, 走 -Full 才会检查它)"
        $listOk = $true
    } elseif ($gamesDone -gt 0 -and (-not $gameLinesOk)) {
        # 有局打完却没有逐局行 = 真 bug (明细丢失), 这时候必须响。
        Write-Output ("   逐局明细缺失: 已完成 {0} 局, 但列表里 0 条逐局行" -f $gamesDone)
    }
    if ($rewardPtsFinal -ge 0 -and $plies -ge 0 -and $gamesDone -ge 0) {
        # 一手一个点, 每局再多一个"局末含 ±1"的点; 被将死那一手不落子所以每局可能少一个,
        # 于是下界取 (手数 - 局数)。
        $wantPts = $plies - $gamesDone
        $perMoveOk = ($rewardPtsFinal -ge $wantPts)
        Write-Output ("reward points vs plies = {0} 点 / {1} 手 (下界 {2}) -> {3}" -f `
            $rewardPtsFinal, $plies, $wantPts, $perMoveOk)
        $rewardOk = $rewardOk -and $perMoveOk
    }
    # ---- C12 的界面钉子: 奖励读数里只该有**两条**线, 而且不该有"暂无" ----
    # 每开一场就 clearData()+addSeries()x2 的写法会让第 N 场出现 2N 条线 (2N-2 条空的),
    # 读数里就是 "A: 暂无 | B: 暂无 | A: 最新 ... | B: ..." —— 用户在自己的 100 局对弈里
    # 就是这么看到的。每条线的读数末尾是"N 点"或"暂无", 数一数就知道有几条线。
    $seriesChunks = [regex]::Matches($rewardText, "点|暂无").Count
    $noEmpty = ($rewardText -notlike "*暂无*")
    Write-Output ("reward series in readout = {0} 条 (期望 2), 有空线 = {1}" -f `
        $seriesChunks, (-not $noEmpty))
    # 只在真打过点的时候要求"无空线" (一次都没采样过的场次本来就是空线, 不算 bug)
    if ($rewardPtsFinal -ge 1) {
        $rewardOk = $rewardOk -and ($seriesChunks -eq 2) -and $noEmpty
    }
    # ---- [④ 2026-09] 奖励曲线必须**标出口径** ----
    # 奖励曲线现在取 agent 自己的学习口径 (材质 x0.1 + 每步代价 + 终局), 纯搜索 agent
    # (Alpha-Beta / MCTS / EVAB) 没有学习口径、仍是引擎口径 (材质 x1) —— 两个口径差 10 倍,
    # 不标出来两条线就不能直接比大小。曲线名后缀是这件事唯一的提示, 所以在这里钉住:
    # 读数里必须出现 [学习口径] / [引擎口径], 而且**两条线各一次**。
    $learnTags = [regex]::Matches($rewardText, "\[学习口径\]").Count
    $engineTags = [regex]::Matches($rewardText, "\[引擎口径\]").Count
    Write-Output ("reward caliper tags = 学习 {0} / 引擎 {1} (期望合计 2)" -f `
        $learnTags, $engineTags)
    $caliperOk = (($learnTags + $engineTags) -eq 2)
    if (-not $caliperOk) { Write-Output "   [warn] 奖励曲线的口径标签不见了 (曲线名/口径改动后漏了标注?)" }
    $rewardOk = $rewardOk -and $caliperOk
    # "哪几方有学习口径"**不能**按"可训练 ⇒ 有学习口径"推：EVAB 有可训练权重，但它的
    # 奖励口径按设计是**引擎口径**（chessboard.cpp 的 agentHasLearningRewardTable 里
    # 默认分支明确写着 AGENT_ALPHABETA / AGENT_MCTS / AGENT_EVAB）。按 AIndex>1 推的
    # 结果是 EVAB vs Alpha-Beta 这一场要求出现 [学习口径]，而产品正确地只给了引擎口径
    # —— 实测就是这一条把整次验证判成 FAIL。现在从源码里解析那张表来算期望。
    if ($AIndex -ge 0 -and $BIndex -ge 0 -and $null -ne $learnRewardTypes) {
        $wantLearn = 0
        if ($learnRewardTypes -contains $comboTypes[$AIndex]) { $wantLearn++ }
        if ($learnRewardTypes -contains $comboTypes[$BIndex]) { $wantLearn++ }
        $caliperStrict = ($learnTags -eq $wantLearn) -and ($engineTags -eq (2 - $wantLearn))
        Write-Output ("   口径期望 (按 agentHasLearningRewardTable): 学习 x{0} / 引擎 x{1} -> {2}" -f `
            $wantLearn, (2 - $wantLearn), $caliperStrict)
        $rewardOk = $rewardOk -and $caliperStrict
    } elseif ($expectSave) {
        # 没给 AIndex/BIndex (走默认对阵) 时退回原来的宽松判据
        Write-Output ("   (A 方是可训练 agent => 至少应有一个 [学习口径] 标签: {0})" -f `
            ($learnTags -ge 1))
        $rewardOk = $rewardOk -and ($learnTags -ge 1)
    }
    # 损失读数: 会上报损失的 agent 才有数字; 两边都是 Alpha-Beta/MCTS 时读数就是 "-"
    # (没有可训练参数 -> 不上报, 曲线里没有点, 这是**正确**行为, 不能算失败)。
    # 注意 $lossText 是**带前缀**的 ("损失 ..."), 要先把前缀去掉再比 —— 否则
    # "-" 永远匹配不上, 这个跳过分支就是死代码 (第一版就是这么写的)。
    $lossBody = $lossText -replace "^损失\s*", ""
    $lossOk = $true
    if ($lossBody -eq "-" -or $lossBody -eq "") {
        if (-not $expectSave) {
            Write-Output "   (跳过损失读数检查: 两边都没有可训练参数, 本来就不该有曲线)"
        } else {
            $lossOk = $false
        }
    } else {
        $lossOk = ($lossText -match "\d+\s*点")
    }
    # ---- 静默保存: 列表里应出现"已静默保存权重"的行, 且不该有文件对话框的残留 ----
    # 保存跑在后台线程, 而且稀疏 MoE 变体的权重是 3x146 MB, 所以这里要**等**
    # 它出现, 不能在下棋结束的一瞬间就去读列表 (第一版就是这么误报失败的)。
    #
    # 但"该不该有这一行"取决于参赛的是谁: Alpha-Beta 与 MCTS 没有可训练参数、
    # 也就没有权重文件, saveWeightsAfterMatch 会跳过它们。所以两边都是 0/1 的时候
    # **本来就不该有**这一行 —— 不当成失败, 打印跳过原因 (否则脚本会把自己的配置错误
    # 报成产品 bug)。$expectSave 在上面按 A/B 序号算好了。
    $silentSave = $false
    $deferredSave = $false
    $saveDeadline = (Get-Date).AddSeconds(60)
    # [2026-10] 产品在 2026-09 改过口径 (mainwindow.cpp："对局结束**不再保存权重**"，
    # 用户要求"只有程序退出时再保存模型"；代价是未正常退出则这一场丢失)。于是列表里
    # 现在写的是 "—— 本场结束 (权重将在**退出程序时**统一保存) ——"，而不是每场一条
    # "已静默保存权重"。两种都算"落盘路径正常"，关键判据是**没有文件对话框残留**。
    # (PowerShell 的 `while (...)` 条件不能跨行: 第一行以 `)` 结尾会直接报
    #  "Missing closing ')'"，所以这里先抽一个变量, 不写多行条件。)
    $stillWaiting = $expectSave -and (-not $silentSave) -and (-not $deferredSave)
    while ($stillWaiting -and (Get-Date) -lt $saveDeadline) {
        foreach ($it in (All-ListItems)) {
            if ($it -like "*静默保存权重*") { $silentSave = $true; Write-Output ("   | " + $it) }
            if ($it -like "*退出程序时*统一保存*") { $deferredSave = $true; Write-Output ("   | " + $it) }
        }
        $stillWaiting = $expectSave -and (-not $silentSave) -and (-not $deferredSave)
        if ($stillWaiting) { Start-Sleep -Milliseconds 500 }
    }
    if (-not $silentSave -and -not $deferredSave) {
        foreach ($it in $items) {
            if ($it -like "*静默保存权重*") { $silentSave = $true }
            if ($it -like "*退出程序时*统一保存*") { $deferredSave = $true }
        }
    }
    if (-not $expectSave) {
        Write-Output ("   (跳过静默保存检查: A/B 都是无可训练参数的 agent, 本来就不存权重)")
        $silentSave = $true
    }
    $savePathOk = ($silentSave -or $deferredSave)
    # 以前对弈结束会弹一个**模态**文件对话框, 它的文件列表会混进 ListItem 里
    # (目录项、.dat 文件名...)。现在静默保存, 这些"杂物"必须一条都没有。
    $stray = @()
    foreach ($it in $items) {
        if ($it -notlike "第*局*" -and $it -notlike "——*" -and $it -notlike "(*" -and $it -notlike "思考耗时*") { $stray += $it }
    }
    Write-Output ("silent weight save line   = {0}" -f $silentSave)
    Write-Output ("deferred save (exit only) = {0}" -f $deferredSave)
    Write-Output ("save path ok              = {0}" -f $savePathOk)
    Write-Output ("stray list items (dialogs)= {0}" -f $stray.Count)
    foreach ($s in $stray) { Write-Output ("   ? " + $s) }

    Write-Output ("list has per-game lines = {0}  (已完成 {1} 局, 逐局行 {2} 条)" -f `
        $listOk, $gamesDone, $gameLines.Count)
    Write-Output ("score shows a ratio     = {0}" -f $scoreOk)
    Write-Output ("reward chart has points = {0}" -f $rewardOk)
    Write-Output ("loss readout present    = {0}" -f $lossOk)

    $back = ($null -ne (Find-ByName "开始对弈"))
    Write-Output ("button back to start label = {0}" -f $back)

    # ---- 双击曲线 -> 放大窗口 ----
    # 放大窗口是**独立的顶层窗口**, 所以要在桌面根节点下找, main window 的子节点里
    # 是找不到它的。这里顺便读一下窗口里的"读数"标签, 确认放大窗口也拿到了数据。
    #
    # 顺序很重要: 对弈结束后 offerSaveWeights() 会弹一个**模态**文件对话框, 它会吃掉
    # 之后所有的鼠标事件 (第一次跑这个检查时双击就打在它上面了)。先按几次 ESC 把挂起
    # 的对话框关掉, 再做双击。
    for ($i = 0; $i -lt 4; $i++) {
        [System.Windows.Forms.SendKeys]::SendWait("{ESC}")
        Start-Sleep -Milliseconds 300
    }
    Start-Sleep -Milliseconds 600

    $largeOk = $false
    $largeText = ""
    # [2026-10] 按**前缀**找损失图: CurveChart 的 accessibleName 现在是
    # "<标题> · n=<点数>"(点数进 Name 是为了让脚本能断言"曲线真的在长" —— Description
    # 在 Qt 的 UIA 桥里压根读不到, 见 metricsview.cpp 的 updateAccessibility)。
    # 写死全名的话这里会**找不到控件**, 而症状是"双击没打开放大窗口" ——
    # 一条与双击毫无关系的假失败。
    $chartEl = Find-ByNamePrefix "训练损失 (每完成一次在线训练一个点)"
    if ($null -ne $chartEl) {
        $r = $chartEl.Current.BoundingRectangle
        if ($r.Width -gt 4 -and $r.Height -gt 4) {
            [System.Windows.Forms.Cursor]::Position = New-Object System.Drawing.Point(
                ([int]($r.X + $r.Width / 2)), ([int]($r.Y + $r.Height / 2)))
            Start-Sleep -Milliseconds 200
            for ($c = 0; $c -lt 2; $c++) {
                [W32.MU]::mouse_event(0x0002, 0, 0, 0, 0)
                Start-Sleep -Milliseconds 40
                [W32.MU]::mouse_event(0x0004, 0, 0, 0, 0)
                Start-Sleep -Milliseconds 60
            }
            Start-Sleep -Milliseconds 800
            $deskCond = New-Object System.Windows.Automation.PropertyCondition(
                [System.Windows.Automation.AutomationElement]::NameProperty,
                "训练损失 (放大)")
            # 放大窗口的**父窗口**是主窗口 (Qt 的 QDialog(parent)), Windows 把它当
            # "被拥有的顶层窗口", UIA 把它挂在主窗口下面而不是桌面根节点的 Children 里
            # —— 必须用 Descendants 找 (实测: Children=False, Descendants=True)。
            $dlg = [System.Windows.Automation.AutomationElement]::RootElement.FindFirst(
                [System.Windows.Automation.TreeScope]::Descendants, $deskCond)
            if ($null -ne $dlg) {
                $largeOk = $true
                $txtCond = New-Object System.Windows.Automation.PropertyCondition(
                    [System.Windows.Automation.AutomationElement]::ControlTypeProperty,
                    [System.Windows.Automation.ControlType]::Text)
                foreach ($t in $dlg.FindAll(
                        [System.Windows.Automation.TreeScope]::Descendants, $txtCond)) {
                    if ($t.Current.Name -like "读数*") { $largeText = $t.Current.Name }
                }
                # 用 WindowPattern 关掉它 (不依赖焦点)
                $wp = $null
                if ($dlg.TryGetCurrentPattern(
                        [System.Windows.Automation.WindowPattern]::Pattern, [ref]$wp)) {
                    $wp.Close()
                }
                Start-Sleep -Milliseconds 500
            }
        }
    }
    Write-Output ("double-click opens a large chart window = {0}" -f $largeOk)
    if ($largeText -ne "") { Write-Output ("   large window readout = " + $largeText) }
    # 放大窗口要和源控件**逐字一致** (去掉前缀"读数"/"损失"再比): 这同时验证了
    # "窗口打开了"和"数据同步过来了"两件事, 而且源控件没数据时也不会假失败。
    $largeDataOk = $false
    if ($largeText -ne "") {
        $a = $largeText -replace "^读数\s*", ""
        $b = $lossText -replace "^损失\s*", ""
        if (($a -eq "-") -and (-not $expectSave)) {
            # 没有可训练 agent -> 源控件本来就是空的, 放大窗口也只能是空的,
            # 没有"镜像"可比 (报 False 就是把配置问题当成 bug)
            Write-Output "   (跳过放大窗口数据比对: 这一场没有损失曲线)"
            $largeDataOk = $true
        } else {
            $largeDataOk = ($a -eq $b) -and ($a -ne "-")
            Write-Output ("   large window mirrors the source label = {0}" -f $largeDataOk)
        }
    }
    Write-Output ("large window has data = {0}" -f $largeDataOk)

    # dismiss the result box and any weight-save dialog
    for ($i = 0; $i -lt 8; $i++) {
        [System.Windows.Forms.SendKeys]::SendWait("{ESC}")
        Start-Sleep -Milliseconds 350
    }
    Start-Sleep -Seconds 1
    $alive = ($null -ne (Get-Process -Id $proc.Id -ErrorAction SilentlyContinue))
    Write-Output ("app_still_alive = {0}" -f $alive)

    $ok = $running -and $alive -and ($final -ne "") -and $listOk -and $scoreOk -and $rewardOk -and $lossOk -and $largeOk -and $largeDataOk -and $savePathOk -and ($stray.Count -eq 0)

    # 选择是否真的生效: 用结果标签里的 agent 名字核对 (这是唯一可靠的证据)。
    # 必须按**完整词**匹配: "SAC+AZ" 是 "SAC+AZ-MoE" 的前缀, 用 -like "*$want*"
    # 会让 "想选 SAC+AZ、实际选了 SAC+AZ-MoE" 这种情况假通过。
    #
    # [2026-09] 起始处从 "(^|\s)" 改成 "^\s*": 结果标签的第一行是
    #     MatchStats::summary() = "A名称 A分 : B分 B名称 (和 n) ..."
    # 也就是**A 出现在行首** —— 而 $wantA 现在是从 agentDisplayName 解析出来的
    # ("Alpha-Beta", "PPO+MCTS", ...), 行首前面没有空白字符, 旧的 "(^|\s)" 要求
    # "名称前必须有空白或行首"其实成立, 但一旦有人把 summary 的格式改成
    # "  名字 ..." 就会假失败。^\s* 同时接受这两种写法。
    # [2026-10] **界面标签后来多了前缀** "最终比分:" / "当前比分:"（比分改成
    # 比例格式时加的）, 于是 `^\s*EVAB` 再也不成立 —— 实测 EVAB vs Alpha-Beta
    # 跑完整场却报 "A side in result = False (want 'EVAB')"。现在允许
    # 行首/空白/冒号三种前缀。
    # 结尾仍然要求空白/行尾 (挡 "SAC+AZ" 误配 "SAC+AZ-MoE"), 而带 .arg() 的档位
    # ("Alpha-Beta L2") 由解析处退化成不带括号的前缀, 实际标签是 "Alpha-Beta L2(深2)",
    # 中间有空格 -> 结尾那一段天然匹配。
    if ($wantA -ne "") {
        $hitA = ($final -match ("(^|[\s:：])" + [regex]::Escape($wantA) + "(\s|$)"))
        Write-Output ("A side in result = {0} (want '{1}')" -f $hitA, $wantA)
        $ok = $ok -and $hitA
    }
    if ($wantB -ne "") {
        # B 在 "A分 : B分 B名称" 里出现, 前面必有空白 -> "(^|\s)" 对它是对的; 保留。
        $hitB = ($final -match ("(^|\s)" + [regex]::Escape($wantB) + "(\s|$)"))
        Write-Output ("B side in result = {0} (want '{1}')" -f $hitB, $wantB)
        $ok = $ok -and $hitB
    }

    # ---- 可选: 同一进程里再打一场, 钉住 C12("每跑一场就多挂两条空线") ----
    # 那个 bug 在第一场里看不出来 (第一场本来就该是 2 条线), 第二场才会变成 4 条
    # (其中两条永远"暂无")。所以只在 -TwoMatches 时做这一步, 免得日常验证变慢。
    if ($TwoMatches) {
        $btn2 = Find-ByName "开始对弈"
        if ($null -eq $btn2) {
            Write-Output "second match: start button not found -> FAIL"
            $ok = $false
        } else {
            # 先数一下逐局明细的行数: 第二场真的跑了的话, 列表里会多出
            # "—— 第 2 场 ——" + 每局一行 + "本场结束" 至少 3 行。
            # 没有这个证据的话, "第二场只有两条线"也可能是因为**第二场根本没跑**
            # (读数还是第一场留下的) —— 那就是假通过。
            $rowsBefore = (All-ListItems).Count
            $btn2.GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke()
            Start-Sleep -Milliseconds 1200
            $deadline2 = (Get-Date).AddSeconds($TimeoutSec)
            while ((Get-Date) -lt $deadline2) {
                if ($null -eq (Find-ByName "停止对弈")) { break }
                Start-Sleep -Milliseconds 700
            }
            Start-Sleep -Seconds 2
            $rowsAfter = (All-ListItems).Count
            $ran2 = ($rowsAfter -gt $rowsBefore)
            Write-Output ("second match ran = {0}  (逐局明细 {1} -> {2} 行)" -f `
                $ran2, $rowsBefore, $rowsAfter)
            $r2 = ""
            foreach ($t in All-Texts) { if ($t -like "奖励*") { $r2 = $t } }
            $chunks2 = [regex]::Matches($r2, "点|暂无").Count
            $noEmpty2 = ($r2 -notlike "*暂无*")
            Write-Output ("second match reward readout = " + $r2)
            Write-Output ("second match series = {0} 条 (期望 2), 有空线 = {1}" -f `
                $chunks2, (-not $noEmpty2))
            $ok = $ok -and $ran2 -and ($chunks2 -eq 2) -and $noEmpty2
        }
    }

    # ---- 可选的日志校验: 传了 -LogFile 就顺手核对静默保存的**计时** ----
    # 静默保存跑在后台线程, 界面上只能看到"存完了"这一行, 看不到花了多久。
    # 稀疏 MoE 那三个权重是 3x146 MB, 十几秒的写入如果没人量, 下次再动
    # 保存路径就不知道是快了还是慢了 —— 所以让它自己报一行。
    if (-not [string]::IsNullOrEmpty($LogFile) -and (Test-Path $LogFile)) {
        $saveLines = @()
        foreach ($ln in (Get-Content $LogFile)) {
            if ($ln -like "*[weights]*") { $saveLines += $ln; Write-Output ("   log | " + $ln) }
        }
        $timed = $false
        # 只认**保存**那一行: 启动时的 "[weights] PG: 167 ms" 也是 [weights] 开头、
        # 也带 ms, 拿它去满足这个检查就会"对局还没打完也报通过"(第一版就是这么错的)。
        foreach ($ln in $saveLines) {
            if ($ln -like "*保存*" -and $ln -match "\d+\s*ms") { $timed = $true }
        }
        if (-not $expectSave) {
            Write-Output ("   (跳过保存计时检查: 这一场没有可保存权重的 agent)")
            $timed = $true
        }
        Write-Output ("save timing logged = {0}" -f $timed)
        $ok = $ok -and $timed
    }

    Write-Output ""
    if ($ok) { Write-Output "RESULT: PASS" } else { Write-Output "RESULT: FAIL" }
}
finally {
    if (-not $KeepOpen) {
        if (-not $proc.HasExited) { Stop-Process -Id $proc.Id -Force }
    }
}
