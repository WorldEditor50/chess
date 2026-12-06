#ifndef INTL_BOARD_H
#define INTL_BOARD_H

/*
 * ============================================================================
 *  intl_board.h - 国际象棋 (FIDE 标准国际象棋) 规则内核
 * ============================================================================
 *
 * 为什么在国际象棋里另起一个 "板子" 抽象, 而不复用 src/chess.h:
 *   src/chess.h 是**中国象棋**: 10x9 格 / 90 维状态 / 士象将帅 / 飞将 / 九宫,
 *   棋子用"一个 Stone 子类一个对象"表达, 走法用 Step{id,nextId,...} 表达。
 *   国际象棋的规则形状完全不同 (马走 L、兵斜吃 + 吃过路兵 + 底线升变、王车
 *   易位、8x8)。共用一套表示会把两边都变成 if-else 泥潭 —— 这里刻意做成
 *   **独立、无依赖**的模块, 只依赖 C++17 标准库。
 *
 * 设计要点 (每一条都有它要解决的坑, 不是风格):
 *
 *   1. **0x88 棋盘**: 64 个真实格 + 另外 64 个哨兵格。index = rank*16 + file,
 *      "出界"判断 = `index & 0x88` 非零。马和滑行子的走法生成因此可以写成
 *      纯查表+loop, 不需要逐条边界比较, 也不会越界读。
 *
 *   2. **走法用 Move 结构体而不是位打包**: 位打包在搜索热路径上更快, 但本模块
 *      的第一目标是"可读、可验、可测" —— 正确性的真正闸门是 perft
 *      (见 test/test_intl_rules.cpp), 它检验的是走法生成, 不是编码效率。
 *
 *   3. **合法性 = 统一过滤**: 走法生成只产生**伪合法**走法; 合法性由
 *      "落子后己方王是否被攻击" 逐个过滤 (make → inCheck → unmake)。
 *      8x8 的局面下这个代价完全可以接受, 而且只有这一条路径, 不存在
 *      "某个走法绕过合法性检查"的漏网可能。
 *
 *   4. **Zobrist 增量哈希**: 每个走法 O(1) 个键; 用于置换表与三次重复。
 *      键表用固定种子生成 —— 同一份程序两次运行键完全一致, "跨运行可复现"
 *      成立。unmakeMove 靠"再 XOR 一次"(XOR 自逆) 还原哈希, 不需要内存里
 *      存旧值。
 *
 *   5. **可撤销**: makeMove 不做整盘拷贝, 状态差异压进 StateInfo 栈;
 *      搜索里 make/unmake 是 O(1), 不需要克隆整个 Board —— 这是能搜深的前提。
 */

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace intl {

/* ---------------------------------------------------------------------------
 *  格子编号 (0x88)
 * ---------------------------------------------------------------------------
 *  rank 0 = 白方底线 ("1" 线), file 0 = 'a' 线, 白方在棋盘"下方"。
 *  合法 sq 是 0..119 里 (sq & 0x88) == 0 的那些。
 */
using Square = int;

constexpr int kNoSquare = -1;
constexpr int kSqA1 = 0,   kSqH1 = 7;
constexpr int kSqA8 = 112, kSqH8 = 119;
constexpr int kSqE1 = 4,  kSqF1 = 5,  kSqG1 = 6;
constexpr int kSqB1 = 1,  kSqC1 = 2,  kSqD1 = 3;
constexpr int kSqE8 = 116, kSqF8 = 117, kSqG8 = 118;
constexpr int kSqB8 = 113, kSqC8 = 114, kSqD8 = 115;

/* 供其它模块 (记谱等) 用的别名 */
Square parseSquareImpl(const std::string &s);

inline bool onBoard(int sq) { return (sq & 0x88) == 0; }
inline int  fileOf(int sq)  { return sq & 7; }
inline int  rankOf(int sq)  { return sq >> 4; }
inline Square makeSquare(int file, int rank) { return rank * 16 + file; }
/* "e4" -> 格子; 解析失败返回 kNoSquare */
Square parseSquare(const std::string &s);
std::string squareName(Square sq);

/* ---------------------------------------------------------------------------
 *  颜色与棋子
 * ---------------------------------------------------------------------------
 *  棋子编码: 低 3 位是类型 (1..6), bit3 是颜色 (0=白, 8=黑), 0 = 空。
 *  于是 `piece & 7` 就是类型下标, `piece & 8` 判颜色。
 */
enum Color : int { WHITE = 0, BLACK = 1 };
enum PieceType : int {
    NO_PIECE_TYPE = 0,
    PAWN = 1, KNIGHT, BISHOP, ROOK, QUEEN, KING
};
enum Piece : int {
    NO_PIECE = 0,
    W_PAWN = 1, W_KNIGHT, W_BISHOP, W_ROOK, W_QUEEN, W_KING,
    B_PAWN = 9, B_KNIGHT, B_BISHOP, B_ROOK, B_QUEEN, B_KING
};

inline Color colorOf(int piece) { return (piece & 8) ? BLACK : WHITE; }
inline int   typeOf(int piece)  { return piece & 7; }
inline int   colorBit(Color c)  { return c == BLACK ? 8 : 0; }
inline Piece makePiece(Color c, int type) { return (Piece)(type | colorBit(c)); }
inline Color opposite(Color c) { return c == WHITE ? BLACK : WHITE; }
/* FEN 字母: 白大写, 黑小写 */
char pieceToChar(int piece);
Piece charToPiece(char c);

/* ---------------------------------------------------------------------------
 *  走法
 * ---------------------------------------------------------------------------
 *  flags 的语义 (makeMove 按这些位做不同的状态变更):
 *    MF_NORMAL        普通走法 / 吃子 / 吃过路兵 (吃子与否由 to 上有无子决定)
 *    MF_PROMOTION     底线升变, to 上的子升成 promote
 *    MF_EN_PASSANT    兵斜走到空格, 吃掉旁边那枚兵 (to 是空格)
 *    MF_CASTLE_K/Q    王车易位 (王 e1→g1/c1, 车同时跳)
 *    MF_DOUBLE_PAWN   兵走两格 (让过路兵格生效; 记谱/撤销用)
 *  `captured` 由 makeMove 回填, 只用于撤销/记谱, 不是生成时的输入。
 */
enum MoveFlag : int {
    MF_NORMAL      = 0,
    MF_PROMOTION   = 1,
    MF_EN_PASSANT  = 2,
    MF_CASTLE_K    = 4,
    MF_CASTLE_Q    = 8,
    MF_DOUBLE_PAWN = 16
};

struct Move {
    Square from = -1;
    Square to   = -1;
    int    promote = NO_PIECE_TYPE;  /* 0 = 不升变 */
    int    flags = MF_NORMAL;
    int    captured = NO_PIECE;      /* makeMove 回填 */

    bool valid() const { return from >= 0 && to >= 0; }
    bool isCapture() const { return captured != NO_PIECE; }
    bool operator==(const Move &o) const
    {
        return from == o.from && to == o.to && promote == o.promote &&
               (flags & (MF_CASTLE_K | MF_CASTLE_Q | MF_EN_PASSANT)) ==
               (o.flags & (MF_CASTLE_K | MF_CASTLE_Q | MF_EN_PASSANT));
    }
    bool operator!=(const Move &o) const { return !(*this == o); }
    /* "e2e4" / "e7e8q" — 内部/调试风格 */
    std::string toUci() const;
};

/* ---------------------------------------------------------------------------
 *  撤销信息
 * ---------------------------------------------------------------------------
 *  只存"下一手无法从棋盘本身推出来的东西": 易位权、过路兵格、被吃子、
 *  半回合时钟。哈希的还原靠 XOR 自逆, 不在栈里占位。
 */
struct StateInfo {
    int  castling = 0;
    int  epSquare = kNoSquare;
    int  halfmove = 0;
    int  captured = NO_PIECE;
    int  capturedSq = kNoSquare;   /* 吃过路兵时被吃兵所在格 != to */
};

/* ---------------------------------------------------------------------------
 *  Board
 * ---------------------------------------------------------------------------
 *  一个 Board = 局面 + 撤销栈。不是线程安全的共享对象: 每个搜索/每个界面
 *  各持一份。三次重复局面需要历史, 历史由调用方维护 (见 repetitionCount)。
 */
class Board
{
public:
    /* 易位权位掩码 */
    enum Castling : int {
        CASTLE_WK = 1, CASTLE_WQ = 2, CASTLE_BK = 4, CASTLE_BQ = 8,
        CASTLE_ALL = 15
    };
    enum Result {
        ONGOING = 0,
        WHITE_WIN,
        BLACK_WIN,
        DRAW
    };
    enum DrawReason {
        NOT_DRAW = 0,
        DRAW_STALEMATE,       /* 困毙: 无合法走法且未被将 */
        DRAW_FIFTY_MOVE,      /* 50 回合 (100 半回合) 无吃子/无兵动 */
        DRAW_THREEFOLD,       /* 同一局面第 3 次出现 */
        DRAW_INSUFFICIENT     /* 子力不足 (K vs K / K+B / K+N / K+B vs K+B 同色格) */
    };

    static constexpr int kMaxPly = 2048;

    Board();

    /* --- 局面装载/导出 --- */
    void reset();                                 /* 标准开局 */
    bool setFen(const std::string &fen);          /* 失败返回 false, 局面不变 */
    std::string fen() const;
    static const std::string &startFen();

    /* --- 查询 --- */
    int  pieceAt(Square sq) const
    {
        return onBoard(sq) ? m_squares[(size_t)sq] : NO_PIECE;
    }
    Color sideToMove() const { return m_side; }
    int  castlingRights() const { return m_castling; }
    int  epSquare() const { return m_epSquare; }
    int  halfmoveClock() const { return m_halfmove; }
    int  fullmoveNumber() const { return m_fullmove; }
    uint64_t hash() const { return m_hash; }
    int  ply() const { return (int)m_states.size(); }
    Square kingSquare(Color c) const;

    bool inCheck(Color c) const;      /* c 方的王是否正被攻击 */
    bool attacked(Square sq, Color by) const;

    /* --- 走法生成 --- */
    void generatePseudo(std::vector<Move> &out) const;  /* 不让王暴露的检查, 搜索内部用 */
    void generateLegal(std::vector<Move> &out) const;   /* 伪合法 + 过滤 */
    bool isLegal(const Move &m) const;

    /* --- 落子/撤销 --- */
    void makeMove(Move &m);           /* 回填 m.captured; 必须是合法走法 */
    void unmakeMove(const Move &m);

    /* --- 终局判定 --- */
    /* 完整终局判定 (将杀/困毙/50 回合/子力不足)。三次重复需要历史,
     * 请用 repetitionCount() 判断; 本函数里三个参数都传 true 时不含三次重复。 */
    Result result(DrawReason *why = nullptr) const;
    DrawReason drawReason() const;
    bool hasLegalMoves() const;
    bool insufficientMaterial() const;
    bool isCheckmate() const;
    bool isStalemate() const;
    /* 当前局面在 recent 里出现了几次 (含当前这一次)。recent 是调用方
     * 维护的哈希历史 (push 顺序: 老 → 新)。只看最近 halfmoveClock 个半回合。 */
    int repetitionCount(const std::vector<uint64_t> &recent) const;

    /* --- 评估 (AI 用) --- */
    /* 白方视角, 单位 1 = 一个兵 (整数, 便于确定性比较) */
    int evaluate() const;
    /* negamax 视角: 轮到谁走就对谁为正 */
    int evaluateForSideToMove() const;

    /* --- 调试/测试 --- */
    uint64_t perft(int depth);                 /* 标准走法生成验证 */
    bool moveGivesCheck(Move m);               /* 走完这一手是否将军 (会改动棋盘后复原) */
    /* 格子到棋盘中心的"距离" (0..3), 残局驱动项用 */
    static int centerDistance(int sq);
    /* 某格半径 radius (方格距离 max(|dx|,|dy|)) 内的合法格; out 容量 >= 24 */
    static int squaresWithin(Square sq, int radius, Square *out);

    const std::vector<StateInfo> &stateStack() const { return m_states; }

private:
    void clearBoard();
    void putPiece(Square sq, int piece);
    void removePiece(Square sq);
    void addPiece(Square sq, int piece);
    void computeHash();
    int  findKing(Color c) const;
    void makeCastlingMove(Move &m, int kingFrom, int kingTo, int rookFrom, int rookTo);

    std::array<int, 128> m_squares{};
    Color   m_side = WHITE;
    int     m_castling = 0;
    int     m_epSquare = kNoSquare;
    int     m_halfmove = 0;
    int     m_fullmove = 1;
    uint64_t m_hash = 0;
    std::vector<StateInfo> m_states;
};

/* Zobrist 键初始化 (幂等; 第一次使用 Board 前必须调过一次) */
void initZobrist();

/* 升变可选的四种棋子 (后/车/象/马) */
extern const int kPromotionTypes[4];

/* 走法排序用的分值 (只用于排序, 不影响正确性) */
int moveScoreForOrdering(const Board &b, const Move &m);

} // namespace intl

#endif // INTL_BOARD_H
