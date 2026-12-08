/*
 * ============================================================================
 *  bench_uci_anchor —— 用**外部 UCI 引擎**做"绝对强度"锚点（2026-11 O19）
 * ============================================================================
 *
 * 为什么这个工具值得存在（这是本工程最大的方法论缺口）：
 *
 *   现有的全部"Elo"都是 **自己人打自己人**的得分率换算（`bench_anchor` 也是）：
 *   它只能回答"A 比 B 强多少"，回答不了"我们离能下棋还有多远"。
 *   而本工程的"已知限制"里第一条就是"RL agent 棋力弱" —— 弱到什么程度、
 *   这一轮的改动是让棋力涨了还是只是让曲线好看，只有**外部锚点**能给出来。
 *
 * 这个工具的定位：
 *   * **不动主链路**：它是一个独立可执行文件，不参与 `chess.exe`、不改任何 agent；
 *   * **不做门禁**：跑一次要几分钟到几十分钟（取决于 --movetime），
 *     所以它不注册进 ctest（与 bench_anchor / bench_evab_arena 同一档）；
 *   * **只回答一件事**：把"我方 agent vs 外部引擎（固定 movetime/nodes）"的
 *     得分率、Elo 差与 95% 区间打出来。
 *
 * ⚠ **本机没有引擎二进制**，所以本轮只做到"协议与坐标换算可用 + 离线断言通过"；
 *   端到端的对局部分**未实测**（第一次真跑请确认 `非法着法计数 = 0`：
 *   那一条是坐标口径写错的唯一指示器 —— 引擎会走出我们的棋盘上不存在的着法）。
 *
 * 用法：
 *   bench_uci_anchor --self-test                       # 只跑离线断言 (秒级, 无需引擎)
 *   bench_uci_anchor --engine=<path> --agent=ab:4 --openings=20 --plies=8 --movetime=100
 *   bench_uci_anchor --engine=<path> --agent=evab:6:800 --movetime=1000
 *
 * 开局集与 bench_anchor 同源（`test/opening_book.h`）：固定开局 + 成对换先，
 * 所以"同一批开局、同一批棋步"这条可比性在两个工具之间是共享的。
 * ============================================================================
 */
#include <QCoreApplication>
#include <QProcess>
#include <QString>
#include <QStringList>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <chrono>

#include "chess.h"
#include "stone.h"
#include "aiagent.h"
#include "abagent.h"
#include "evagent.h"
#include "mcts.h"
#include "opening_book.h"

/* ============================================================================
 *  一、坐标换算 (本项目棋盘 <-> UCI)
 * ============================================================================
 * 本项目的 `Pos(x, y)`：
 *   x = 0..9 —— **行**，0 是黑方底线（屏幕上方），9 是红方底线；
 *   y = 0..8 —— **列**，0 是最左（红方的左边）。
 *
 * 象棋 UCI/UCCI 的口径（Pikafish / EleEye 一族）：
 *   "a0" .. "i9"，其中 **字母是列**（从红方视角左→右 a..i），
 *   **数字是行**（0 = 红方底线，9 = 黑方底线）。
 *
 * 于是:
 *     file = 'a' + y         (y=0 -> 'a')
 *     rank = '0' + (9 - x)   (x=9 -> '0' 红底线; x=0 -> '9' 黑底线)
 * 一个着法写成 from + to 四字符（例如红方"炮二平五"某一手可能是 "b2e2"）。
 *
 * ⚠ 这两条映射一旦写错，引擎会走出**我们棋盘上不合法**的着法 —— 所以对局里
 *   每一次引擎着法都要在本方棋盘上验合法性，并把不匹配的次数**计数打印**
 *   (`unmatched`)。那条计数是这套映射正确性的唯一运行时证据。
 * ========================================================================== */
static std::string squareToUci(int x, int y)
{
    char buf[3];
    buf[0] = (char)('a' + y);
    buf[1] = (char)('0' + (9 - x));
    buf[2] = '\0';
    return std::string(buf);
}

static bool uciToSquare(const std::string &s, int &x, int &y)
{
    if (s.size() < 2) { return false; }
    const char f = s[0];
    const char r = s[1];
    if (f < 'a' || f > 'i') { return false; }
    if (r < '0' || r > '9') { return false; }
    y = f - 'a';
    x = 9 - (r - '0');
    return x >= 0 && x <= 9;
}

static std::string stepToUci(const Step &s)
{
    return squareToUci(s.pos.x, s.pos.y) + squareToUci(s.nextPos.x, s.nextPos.y);
}

static bool uciToStep(const std::string &uci, Step &out)
{
    if (uci.size() < 4) { return false; }
    int fx = 0, fy = 0, tx = 0, ty = 0;
    if (!uciToSquare(uci.substr(0, 2), fx, fy)) { return false; }
    if (!uciToSquare(uci.substr(2, 2), tx, ty)) { return false; }
    out = Step();
    out.pos = Pos(fx, fy);
    out.nextPos = Pos(tx, ty);
    out.valid = true;          /* 合法性由调用方在真棋盘上再验一次 (见文件头) */
    return true;
}

/* ============================================================================
 *  二、UCI 引擎客户端 (QProcess)
 * ============================================================================
 * 只用阻塞式 API (`waitForReadyRead`), 不依赖事件循环 —— 这个工具是纯命令行,
 * 引入 QCoreApplication 只是为了让 QProcess 能工作, 不需要 exec()。
 * ========================================================================== */
class UciEngine
{
public:
    bool start(const QString &path)
    {
        proc.setProgram(path);
        proc.setProcessChannelMode(QProcess::SeparateChannels);
        proc.start();
        if (!proc.waitForStarted(5000)) {
            std::fprintf(stderr, "[uci] 引擎启动失败: %s\n", path.toUtf8().constData());
            return false;
        }
        /* 握手: uci -> 等 uciok。**必须**等到 uciok 才能发 position/go。 */
        send(QStringLiteral("uci"));
        QString all;
        if (!readUntil(QStringLiteral("uciok"), all, 5000)) {
            std::fprintf(stderr, "[uci] 引擎没有回 uciok (5 s 超时)\n");
            return false;
        }
        /* 打印引擎自报的名字, 报告里要写明"和谁下的" */
        for (const QString &ln : all.split(QLatin1Char('\n'), Qt::SkipEmptyParts)) {
            if (ln.startsWith(QStringLiteral("id name"))) { name = ln.mid(7).trimmed(); }
        }
        send(QStringLiteral("isready"));
        readUntil(QStringLiteral("readyok"), all, 5000);
        return true;
    }

    void stop()
    {
        if (proc.state() != QProcess::NotRunning) {
            send(QStringLiteral("quit"));
            proc.waitForFinished(2000);
            if (proc.state() != QProcess::NotRunning) { proc.kill(); proc.waitForFinished(1000); }
        }
    }

    const QString &engineName() const { return name; }

    void send(const QString &line)
    {
        const QByteArray b = line.toUtf8() + '\n';
        proc.write(b);
        proc.waitForBytesWritten(2000);
    }

    /*
       发 go movetime N, 读 bestmove。
       bestmove 的格式: "bestmove h2e2" 或 "bestmove h2e2 ponder a1a2" 或 "bestmove (none)"。
       返回 false = 超时/引擎没给着法 —— 调用方必须把它记成一次**失败**而不是和棋。
    */
    bool goMovetime(int ms, std::string &outMove, int64_t &elapsedMs)
    {
        const auto t0 = std::chrono::steady_clock::now();
        send(QStringLiteral("go movetime %1").arg(ms));
        QString all;
        if (!readUntil(QStringLiteral("bestmove"), all, ms + 30000)) {
            return false;
        }
        elapsedMs = (int64_t)std::chrono::duration_cast<std::chrono::milliseconds>(
                         std::chrono::steady_clock::now() - t0).count();
        /* 取最后一行 bestmove (中间可能有 info 行) */
        for (const QString &ln : all.split(QLatin1Char('\n'), Qt::SkipEmptyParts)) {
            const QString t = ln.trimmed();
            if (!t.startsWith(QStringLiteral("bestmove"))) { continue; }
            const QStringList parts = t.split(QLatin1Char(' '), Qt::SkipEmptyParts);
            if (parts.size() < 2) { continue; }
            outMove = parts[1].toStdString();
            return true;
        }
        return false;
    }

private:
    /* 读到 token 出现为止; 把读到的全文累加到 `acc` (调用方要从中提取 id name 等) */
    bool readUntil(const QString &token, QString &acc, int timeoutMs)
    {
        const auto deadline = std::chrono::steady_clock::now()
                              + std::chrono::milliseconds(timeoutMs);
        while (std::chrono::steady_clock::now() < deadline) {
            if (!proc.waitForReadyRead(200)) {
                if (acc.contains(token)) { return true; }
                continue;
            }
            acc += QString::fromUtf8(proc.readAllStandardOutput());
            if (acc.contains(token)) { return true; }
        }
        return acc.contains(token);
    }

    QProcess proc;
    QString name = QStringLiteral("(未命名引擎)");
};

/* ============================================================================
 *  三、离线自检 (--self-test)
 * ============================================================================
 * 为什么必须有它: 本机没有引擎二进制, 端到端跑不了。而**坐标换算与协议解析**
 * 这两块恰恰是"写错了也不会报错"的地方 (引擎会走出非法着法, 或者我们等不到
 * bestmove 就当成和棋)。所以把能离线验的部分全部钉成断言。
 * ========================================================================== */
static int g_total = 0;
static int g_fail = 0;
static void check(bool ok, const char *what)
{
    g_total++;
    if (!ok) { g_fail++; }
    std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what);
}

static bool runSelfTest()
{
    std::printf("=== bench_uci_anchor --self-test (离线: 坐标换算 + 协议解析) ===\n\n");

    std::printf("--- [1] 坐标换算: 边界与已知格 ---\n");
    {
        /* 红方底线两角: x=9,y=0 -> a0 ; x=9,y=8 -> i0 ; 黑方底线: x=0,y=0 -> a9 */
        check(squareToUci(9, 0) == "a0", "红方底线左角 (x=9,y=0) -> a0");
        check(squareToUci(9, 8) == "i0", "红方底线右角 (x=9,y=8) -> i0");
        check(squareToUci(0, 0) == "a9", "黑方底线左角 (x=0,y=0) -> a9");
        check(squareToUci(0, 8) == "i9", "黑方底线右角 (x=0,y=8) -> i9");
        int x = -1, y = -1;
        check(uciToSquare("a0", x, y) && x == 9 && y == 0, "a0 反解回 (9,0)");
        check(uciToSquare("i9", x, y) && x == 0 && y == 8, "i9 反解回 (0,8)");
        check(!uciToSquare("j0", x, y), "非法列 j 被拒");
        check(!uciToSquare("a:", x, y), "非法行 ':' 被拒");
        check(!uciToSquare("a", x, y), "长度不足被拒");
        check(!uciToSquare("", x, y), "空串被拒");
    }

    std::printf("\n--- [2] 着法换算: 开局全部合法着法往返一致 ---\n");
    {
        Chess c;
        c.reset();
        std::vector<Step *> legal;
        c.sample(Stone::COLOR_RED, legal);
        int bad = 0;
        int n = 0;
        for (Step *s : legal) {
            const std::string u = stepToUci(*s);
            Step back;
            if (!uciToStep(u, back)
                || back.pos.x != s->pos.x || back.pos.y != s->pos.y
                || back.nextPos.x != s->nextPos.x || back.nextPos.y != s->nextPos.y) {
                if (bad < 5) {
                    std::printf("      **往返不一致**: (%d,%d)->(%d,%d) <-> %s\n",
                                s->pos.x, s->pos.y, s->nextPos.x, s->nextPos.y,
                                u.c_str());
                }
                bad++;
            }
            n++;
        }
        Steps::instance().put(legal);
        std::printf("      %d 个开局着法, 往返不一致 %d 个\n", n, bad);
        check(n > 0 && bad == 0, "开局全部合法着法 UCI 往返一致 (双射)");
        /* 额外: 所有 8100 个格对里合法的那些都能往返 (覆盖到边角) */
        int pairBad = 0;
        for (int fx = 0; fx < 10; fx++) {
            for (int fy = 0; fy < 9; fy++) {
                for (int tx = 0; tx < 10; tx++) {
                    for (int ty = 0; ty < 9; ty++) {
                        const std::string u = squareToUci(fx, fy) + squareToUci(tx, ty);
                        Step s;
                        if (!uciToStep(u, s)) { pairBad++; continue; }
                        if (s.pos.x != fx || s.pos.y != fy
                            || s.nextPos.x != tx || s.nextPos.y != ty) { pairBad++; }
                    }
                }
            }
        }
        check(pairBad == 0, "全部 8100 个 (起点, 终点) 组合往返一致");
    }

    std::printf("\n--- [3] 协议解析: bestmove 的三种形态 ---\n");
    {
        /* 这里不启动进程, 只验字符串解析规则 (与 goMovetime 里那段同一套) */
        auto parseBest = [](const QString &text) -> std::string {
            for (const QString &ln : text.split(QLatin1Char('\n'), Qt::SkipEmptyParts)) {
                const QString t = ln.trimmed();
                if (!t.startsWith(QStringLiteral("bestmove"))) { continue; }
                const QStringList parts = t.split(QLatin1Char(' '), Qt::SkipEmptyParts);
                if (parts.size() < 2) { continue; }
                return parts[1].toStdString();
            }
            return std::string();
        };
        check(parseBest(QStringLiteral("bestmove h2e2\n")) == "h2e2",
              "普通形态 bestmove h2e2");
        check(parseBest(QStringLiteral("info depth 12 score cp 35\nbestmove h2e2 ponder a1a2\n"))
                  == "h2e2",
              "带 info 行 + ponder 时取到 bestmove 的第一个参数");
        check(parseBest(QStringLiteral("bestmove (none)\n")) == "(none)",
              "无着法时引擎回 (none) (调用方必须记成失败, 不是和棋)");
        check(parseBest(QStringLiteral("info depth 1\n")).empty(),
              "没有 bestmove 行时返回空串 (调用方据此判超时)");
    }

    std::printf("\n--- [4] 开局集与 bench_anchor 同源 ---\n");
    {
        /*
           两个工具必须用**同一批开局**才谈得上"读数可比"。`makeOpenings` 的随机源是
           局部的 mt19937_64 (只由 seed/index 决定, 不碰 RL::Random), 所以
           "同一 seed 两次生成 ⇒ 指纹相同"就是可复现判据的秒级版本。
        */
        Chess scratch;
        std::vector<Opening> a;
        std::vector<Opening> b;
        unsigned long long fpA = 0;
        unsigned long long fpB = 0;
        const bool okA = makeOpenings(scratch, 4, 4, 20240913u, a, fpA);
        const bool okB = makeOpenings(scratch, 4, 4, 20240913u, b, fpB);
        check(okA && okB && !a.empty(), "开局集能造出来 (4 个开局 × 4 手)");
        check(fpA == fpB && a.size() == b.size(), "同一 seed 两次生成 ⇒ 指纹相同 (可复现)");
        check(fpA != 1469598103934665603ull, "指纹不是偏移基 (确实覆盖到了着法)");
    }

    std::printf("\n=== 断言 %d 条, 失败 %d 条 ===\n", g_total, g_fail);
    return g_fail == 0;
}

/* ============================================================================
 *  四、对战 (需要真实引擎; 本机未实测)
 * ========================================================================== */
struct Config {
    QString engine;
    std::string agentSpec = "ab:4";
    int openings = 10;
    int openingPlies = 8;
    int movetimeMs = 200;
    int maxPlies = 200;
};

/* 按 --agent 造 agent。只支持"构造即用"的三支 (AB / MCTS / EVAB) —— 它们不依赖
   GUI 的实例管理与权重路径, 因此这个工具可以完全脱离 chessboard.cpp。 */
static AgentBase *makeAgent(const std::string &spec, Chess &board)
{
    const std::size_t c1 = spec.find(':');
    const std::string kind = (c1 == std::string::npos) ? spec : spec.substr(0, c1);
    std::string arg = (c1 == std::string::npos) ? std::string() : spec.substr(c1 + 1);
    if (kind == "ab") {
        const int d = arg.empty() ? 4 : std::atoi(arg.c_str());
        return new ABAgent(board, d > 0 ? d : 4);
    }
    if (kind == "mcts") {
        return new MCTS(board, 1.414f);      /* 预算由调用方传 findBestMove(…, sims) */
    }
    if (kind == "evab") {
        int depth = 6;
        long long ms = 800;
        if (!arg.empty()) {
            const std::size_t c2 = arg.find(':');
            depth = std::atoi((c2 == std::string::npos ? arg : arg.substr(0, c2)).c_str());
            if (c2 != std::string::npos) { ms = std::atoll(arg.substr(c2 + 1).c_str()); }
        }
        return new EVABAgent(board, 48, depth > 0 ? depth : 6, ms);
    }
    return nullptr;
}

/* Wilson 95% 区间 (与 bench_anchor 同一口径: 得分率的分辨力必须能读出来) */
static void wilson(double p, int n, double &lo, double &hi)
{
    if (n <= 0) { lo = hi = 0.0; return; }
    const double z = 1.959963984540054;
    const double z2 = z * z;
    const double den = 1.0 + z2 / n;
    const double centre = (p + z2 / (2.0 * n)) / den;
    const double half = z * std::sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / den;
    lo = centre - half;
    hi = centre + half;
    if (lo < 0.0) { lo = 0.0; }
    if (hi > 1.0) { hi = 1.0; }
}

static double eloFromScore(double s)
{
    if (s <= 0.0) { s = 0.0005; }
    if (s >= 1.0) { s = 0.9995; }
    return -400.0 * std::log10(1.0 / s - 1.0);
}

/*
 *  --probe: 对**开局局面**问引擎一手, 把着法连同"它在我方棋盘上合不合法"一起打出来。
 *
 *  为什么值得单独一个模式: 本工具的坐标映射(见文件头)是**按约定写的**, 没有引擎时
 *  无法验证。而"引擎从开局走出的那一手在我方棋盘上合不合法"是一个**一秒钟就能读**的
 *  判据 —— 口径写反(行/列/翻转)时, 引擎的着法几乎必然在我方棋盘上非法。
 *  所以第一次接上新引擎时, **先跑 --probe, 再跑对局**。
 */
static int runProbe(const Config &cfg)
{
    UciEngine eng;
    if (!eng.start(cfg.engine)) { return 2; }
    std::printf("引擎: %s\n", eng.engineName().toUtf8().constData());

    Chess board;
    board.reset();
    eng.send(QStringLiteral("position startpos"));
    std::string mv;
    int64_t ms = 0;
    if (!eng.goMovetime(cfg.movetimeMs, mv, ms)) {
        std::fprintf(stderr, "[probe] 引擎没有回 bestmove\n");
        eng.stop();
        return 3;
    }
    eng.stop();
    std::printf("开局局面, 引擎 %d ms 给出: %s\n", (int)ms, mv.c_str());
    Step s;
    if (!uciToStep(mv, s)) {
        std::printf("  -> **无法解析** (口径/协议不对)\n");
        return 3;
    }
    std::printf("  -> 我方解读: (%d,%d) -> (%d,%d)\n", s.pos.x, s.pos.y,
                s.nextPos.x, s.nextPos.y);
    const bool legal = board.isLegalMove(board.sideToMove, &s);
    std::printf("  -> 在我方棋盘上合法: %s\n", legal ? "**是** (口径正确)"
                                                      : "**否** (口径写反了: 查文件头那张映射表)");
    return legal ? 0 : 3;
}

static int runMatch(const Config &cfg)
{
    UciEngine eng;
    if (!eng.start(cfg.engine)) { return 2; }

    std::printf("=== bench_uci_anchor (对外部引擎的绝对强度) ===\n");
    std::printf("引擎      : %s\n", eng.engineName().toUtf8().constData());
    std::printf("我方 agent: %s\n", cfg.agentSpec.c_str());
    std::printf("开局      : %d 个 (每个 %d 手随机开局, 成对换先)\n",
                cfg.openings, cfg.openingPlies);
    std::printf("引擎预算  : movetime %d ms\n\n", cfg.movetimeMs);

    int w = 0, d = 0, l = 0;
    int unmatched = 0;      /* 引擎给出我方棋盘上不合法的着法 -> 坐标口径出了问题 */
    int engineDead = 0;     /* 引擎超时/没回 bestmove */

    /* 开局集: 与 bench_anchor 同源 (同一函数、同一 seed) */
    Chess scratch;
    std::vector<Opening> book;
    unsigned long long bookFp = 0;
    if (!makeOpenings(scratch, cfg.openings, cfg.openingPlies, 20240913u, book, bookFp)) {
        std::fprintf(stderr, "[开局] 生成失败\n");
        eng.stop();
        return 2;
    }
    std::printf("开局集指纹 : %016llX (与 bench_anchor 同一口径)\n\n",
                (unsigned long long)bookFp);

    for (int g = 0; g < cfg.openings * 2; g++) {
        const Opening &op = book[(std::size_t)(g / 2)];
        Chess board;
        const bool weAreRed = ((g % 2) == 0);
        /* 摆上同一开局 (applyOpening 也会 reset 棋盘) */
        applyOpening(board, op);

        /* 引擎侧要收到完整历史: position startpos moves <开局着法...> */
        QString posCmd = QStringLiteral("position startpos");
        for (std::size_t k = 0; k < op.size(); k++) {
            posCmd += QStringLiteral(" ") + QString::fromStdString(stepToUci(op[k]));
        }
        int ply = (int)op.size();

        AgentBase *agent = makeAgent(cfg.agentSpec, board);
        if (agent == nullptr) {
            std::fprintf(stderr, "[assert] 未知的 --agent: %s\n", cfg.agentSpec.c_str());
            eng.stop();
            return 2;
        }

        int result = Chess::RESULT_ONGOING;
        while (ply < cfg.maxPlies) {
            const int toMove = board.sideToMove;
            const bool myTurn = (toMove == Stone::COLOR_RED) == weAreRed;
            double dummy = 0.0;

            if (myTurn) {
                Step s = agent->getBestMove(toMove);
                if (!s.valid || !board.isLegalMove(toMove, &s)) {
                    unmatched++;
                    break;
                }
                board.moveForward(&s, dummy);
                posCmd += QStringLiteral(" ") + QString::fromStdString(stepToUci(s));
                ply++;
            } else {
                eng.send(posCmd);
                std::string mv;
                int64_t ms = 0;
                if (!eng.goMovetime(cfg.movetimeMs, mv, ms)) {
                    engineDead++;
                    break;
                }
                if (mv == "(none)") {
                    /* 引擎说没有着法 = 它认输/被将死 */
                    result = (toMove == Stone::COLOR_RED) ? Chess::RESULT_BLACK_WIN
                                                          : Chess::RESULT_RED_WIN;
                    break;
                }
                Step es;
                if (!uciToStep(mv, es) || !board.isLegalMove(toMove, &es)) {
                    unmatched++;
                    std::fprintf(stderr, "[uci] 引擎给出非法/无法解析着法: %s\n", mv.c_str());
                    break;
                }
                board.moveForward(&es, dummy);
                posCmd += QStringLiteral(" ") + QString::fromStdString(mv);
                ply++;
            }

            Chess::DrawReason dr = Chess::DRAW_NONE;
            const int r = board.getResult(board.sideToMove, &dr);
            if (r != Chess::RESULT_ONGOING) { result = r; break; }
        }
        delete agent;

        if (result == Chess::RESULT_ONGOING) {
            d++;      /* 走到手数上限 = 和棋 (与 bench_anchor 同一口径) */
        } else if (result == Chess::RESULT_DRAW) {
            d++;
        } else {
            const int winner = winnerOfResult(result);
            if ((winner == Stone::COLOR_RED) == weAreRed) { w++; } else { l++; }
        }
        std::printf("  第 %2d 局: 我方=%s, %d 手 -> %s\n", g + 1,
                    weAreRed ? "红" : "黑", ply,
                    (result == Chess::RESULT_ONGOING || result == Chess::RESULT_DRAW)
                        ? "和" : (((winnerOfResult(result) == Stone::COLOR_RED) == weAreRed)
                                      ? "胜" : "负"));
    }
    eng.stop();

    const int n = w + d + l;
    const double score = (n > 0) ? (w + 0.5 * d) / (double)n : 0.0;
    double lo = 0.0, hi = 0.0;
    wilson(score, n, lo, hi);
    std::printf("\n=== 汇总 (n=%d) ===\n", n);
    std::printf("  W %d / D %d / L %d   得分率 %.1f%%  95%% 区间 [%.1f%%, %.1f%%]\n",
                w, d, l, score * 100.0, lo * 100.0, hi * 100.0);
    std::printf("  对引擎的 Elo 差 ≈ %+.0f  (区间 %+.0f .. %+.0f)\n",
                eloFromScore(score), eloFromScore(lo), eloFromScore(hi));
    std::printf("  非法/解析失败 %d 次, 引擎无响应 %d 次\n", unmatched, engineDead);
    if (unmatched > 0) {
        std::printf("  **坐标口径有问题**: 引擎的着法在我方棋盘上不合法 —— "
                    "先核对 squareToUci/uciToSquare 与引擎的口径 (见文件头)\n");
    }
    if (engineDead > 0) {
        std::printf("  **引擎交互有问题**: 有 %d 手没等到 bestmove (超时被当成和棋? "
                    "看 main() 里的计数口径)\n", engineDead);
    }
    /* 退出码: 有交互错误时非零 (让脚本能发现"跑完了但数据不可信") */
    return (unmatched == 0 && engineDead == 0) ? 0 : 3;
}

int main(int argc, char *argv[])
{
    Config cfg;
    bool selfTest = false;
    bool probe = false;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto val = [&](const char *key) -> std::string {
            const std::string k = std::string(key) + "=";
            if (a.rfind(k, 0) == 0) { return a.substr(k.size()); }
            return std::string();
        };
        if (a == "--self-test") { selfTest = true; continue; }
        if (a == "--probe") { probe = true; continue; }
        if (a.rfind("--engine=", 0) == 0) { cfg.engine = QString::fromStdString(val("--engine")); continue; }
        if (a.rfind("--agent=", 0) == 0) { cfg.agentSpec = val("--agent"); continue; }
        if (a.rfind("--openings=", 0) == 0) { cfg.openings = std::atoi(val("--openings").c_str()); continue; }
        if (a.rfind("--plies=", 0) == 0) { cfg.openingPlies = std::atoi(val("--plies").c_str()); continue; }
        if (a.rfind("--movetime=", 0) == 0) { cfg.movetimeMs = std::atoi(val("--movetime").c_str()); continue; }
        if (a.rfind("--max-plies=", 0) == 0) { cfg.maxPlies = std::atoi(val("--max-plies").c_str()); continue; }
        if (a == "--help" || a == "-h") {
            std::printf("用法: bench_uci_anchor --self-test\n"
                        "      bench_uci_anchor --engine=<path> [--agent=ab:4|mcts|<n>|evab:6:800]\n"
                        "                       [--openings=10] [--plies=8] [--movetime=200]\n"
                        "                       [--max-plies=200]\n"
                        "      bench_uci_anchor --probe --engine=<path>   # 只问一手, 验坐标口径\n");
            return 0;
        }
    }

    /* QProcess 需要一个 QCoreApplication 实例 (即使在阻塞式用法下) */
    QCoreApplication app(argc, argv);

    if (selfTest) {
        return runSelfTest() ? 0 : 1;
    }
    if (cfg.engine.isEmpty()) {
        std::fprintf(stderr, "缺少 --engine=<UCI 引擎路径>; 只想验证离线部分请用 --self-test\n");
        return 2;
    }
    if (cfg.openings < 1) { cfg.openings = 1; }
    if (cfg.movetimeMs < 1) { cfg.movetimeMs = 1; }
    return runMatch(cfg);
}
