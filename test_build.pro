SOURCES += \
    chinesechess/src/chess.cpp \
    chinesechess/src/gamedb.cpp \
    chinesechess/src/mcts.cpp \
    chinesechess/src/pos.cpp \
    chinesechess/src/stone.cpp \
    chinesechess/src/test_main.cpp

HEADERS += \
    chinesechess/src/chess.h \
    chinesechess/src/gamedb.h \
    chinesechess/src/mcts.h \
    chinesechess/src/stone.h \
    chinesechess/src/pos.h \
    chinesechess/src/test_utils.h

CONFIG += c++17 console
QT = core sql
