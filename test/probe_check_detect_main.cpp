/*
 * probe_check_detect_main.cpp — 将军到底能不能被引擎判出来 (2026-11)
 * ============================================================================
 * 为什么需要这个探针: C5-③ 的将军延伸落地时, 计数恒为 0。排查出现了两个
 * 互相矛盾的解释, 而两者在 agent 的日志上**长得一样**:
 *   ① 这个局面根本没有将军着法 (局面摆错了);
 *   ② 有将军着法, 但 `isInCheck(对手色)` 判不出来 (对手色写错 / 接口语义不同)。
 *
 * agent 那一侧一次验证要 25 分钟 (test_ppomcts 全量), 而这个问题的答案只取决于
 * 三行引擎调用。所以把它单独做成一个**秒级**探针:
 *   1. 摆出 红车可平到黑将同列 的 3 子局面;
 *   2. 枚举红方合法着法, 逐手 make/unmake, 打印 这一手是否让黑方被将;
 *   3. 直接对 车平到将列 那一手硬编码验证一次 (不依赖枚举的手气);
 * 任何一步与预期不符, 就当场指明是①还是②。
 *
 * 用法: probe_check_detect   (无参数; 与预期不符时以非 0 退出码报告)
 */
#include <cstdio>
#include <cstring>
#include <vector>

#include "chess.h"
#include "stone.h"

namespace {

int g_fail = 0;

void CHECK(bool ok, const char *what)
{
    if (ok) {
        std::printf("  [ok]   %s\n", what);
    } else {
        g_fail++;
        std::printf("  [FAIL] %s\n", what);
    }
}

/* 与 test_evab 的 clearBoardOf/placeStoneOf 同一套: 清空 32 子后只摆需要的几个 */
void place(Chess &c, Stone &s, int x, int y)
{
    s.alive = true;
    s.pos = Pos(x, y);
    c.m_map[Pos(x, y)] = &s;
}

} // namespace

int main()
{
    setvbuf(stdout, NULL, _IONBF, 0);
    std::printf("probe_check_detect — 引擎的\"将军\"判定能不能被读出来\n");

    /*
       局面 (x = 行 0..9, y = 列 0..8, 见 StoneMap::operator[] 的 data[pos.x][pos.y]):
         红帅 (9,4)   黑将 (0,4)   红车 (1,0)   轮红走
       预期: `车(1,0) -> (1,4)` 与黑将同列相邻 ⇒ 走完之后黑方被将。
       走之前红车不在第 4 列、也不在第 0 行 ⇒ 黑将当时没有被将 (正对照)。
    */
    Chess b;
    b.reset();
    for (int i = 0; i < 32; i++) { b.m_children[(std::size_t)i]->alive = false; }
    b.m_map.clear();
    b.history.clear();
    b.halfMoveClock = 0;
    /* 红帅放 (9,3) 而不是 (9,4): 两个将帅**同列对脸**本身就是"被将" (象棋的将帅对脸规则),
       第一版正是踩了这个, 于是"都没被将"的正对照直接红 —— 那不是引擎错, 是局面退化。 */
    place(b, b.redJiang, 9, 3);
    place(b, b.blackJiang, 0, 4);
    place(b, b.redChe1, 1, 0);
    b.sideToMove = Stone::COLOR_RED;
    b.refreshHash();

    std::printf("\n[1] 局面与 当前是否有人被将 (正对照: 都没被将)\n");
    CHECK(!b.isInCheck(Stone::COLOR_RED), "摆好之后红方没有被将");
    CHECK(!b.isInCheck(Stone::COLOR_BLACK), "摆好之后黑方没有被将 (车还没过去)");
    std::printf("     红帅 pos=(%d,%d) 黑将 pos=(%d,%d) 红车 pos=(%d,%d)\n",
                b.redJiang.pos.x, b.redJiang.pos.y,
                b.blackJiang.pos.x, b.blackJiang.pos.y,
                b.redChe1.pos.x, b.redChe1.pos.y);

    std::printf("\n[2] 枚举红方合法着法, 逐手看 走完谁被将\n");
    std::vector<Step *> sts;
    b.sample(Stone::COLOR_RED, sts);
    std::printf("     sample() 给出 %zu 手\n", sts.size());
    int checks = 0;
    int legalCount = 0;
    int targetId = -1;
    Pos targetFrom(-1, -1), targetTo(-1, -1);
    for (std::size_t i = 0; i < sts.size(); i++) {
        Step s = *sts[i];
        if (!b.isLegalMove(Stone::COLOR_RED, &s)) { continue; }
        legalCount++;
        double r = 0.0;
        b.moveForward(&s, r);
        const bool ck = b.isInCheck(Stone::COLOR_BLACK);
        b.moveBack(&s, r);
        if (ck) {
            checks++;
            if (targetId < 0) {
                targetId = s.id;
                targetFrom = s.pos;
                targetTo = s.nextPos;
            }
        }
    }
    std::printf("     合法 %d 手, 其中走出后黑方被将的 %d 手\n", legalCount, checks);
    if (checks > 0) {
        std::printf("     第一手将军: (%d,%d)->(%d,%d)\n",
                    targetFrom.x, targetFrom.y, targetTo.x, targetTo.y);
    }
    CHECK(legalCount > 0, "红方有合法着法 (局面是活的, 不是死局)");
    CHECK(checks > 0, "**确实存在将军着法** (若为 0, 说明局面摆错或判将军有问题)");

    std::printf("\n[3] 硬编码验证一手: 红车 (1,0) -> (1,4)\n");
    {
        /*
           ⚠ 不要手搓 Step: `moveForward` 要按 `nextId` 更新落子簿记, 手搓一个
           nextId=-1 的 Step 会让"走完之后谁被将"读成什么都没变 (第一版就是这么
           假失败的)。这里直接从 sample() 里挑出那一手。
        */
        Step s;
        bool got = false;
        for (std::size_t i = 0; i < sts.size(); i++) {
            if (sts[i]->id == b.redChe1.id && sts[i]->nextPos == Pos(1, 4) &&
                b.isLegalMove(Stone::COLOR_RED, sts[i])) {
                s = *sts[i];
                got = true;
                break;
            }
        }
        CHECK(got, "在合法着法里找到了 车(1,0)->(1,4)");
        CHECK(b.isLegalMove(Stone::COLOR_RED, &s), "车(1,0)->(1,4) 是合法着法");
        double r = 0.0;
        b.moveForward(&s, r);
        const bool ckBlack = b.isInCheck(Stone::COLOR_BLACK);
        const bool ckRed = b.isInCheck(Stone::COLOR_RED);
        b.moveBack(&s, r);
        std::printf("     走完之后: 黑方被将=%d, 红方被将=%d\n", (int)ckBlack, (int)ckRed);
        CHECK(ckBlack, "**车平到将列 ⇒ 黑方被将** (这是 C5-③ 依赖的唯一前提)");
        CHECK(!ckRed, "同一步不会让红方自己被将 (正对照)");
    }

    std::printf("\n【结论】%s\n",
                (g_fail == 0) ? "引擎能正确判出将军 ⇒ C5-③ 的计数为 0 只能是\"该着法还没被展开\""
                              : "判将军这一层与预期不符 ⇒ 先修它, 再谈延伸");
    return (g_fail == 0) ? 0 : 1;
}
