/*
 * probe_agent_panel_main.cpp 鈥?鎶婄晫闈?妯″瀷鑷"闈㈡澘閭ｄ竴琛?*鍘熸牱**鎵撳嚭鏉? * ============================================================================
 * 涓轰粈涔堥渶瑕佽繖涓伐鍏?(鑰屼笉鏄潬鏃ュ織): `test_match [2.11]` 鍙嵃瀹屾暣鎶ュ憡鐨?*涓€涓緥瀛?*
 * (Alpha-Beta), 鍏朵綑 19 鏀彧鎶ヨ鏁?瀛楄妭鏁? 鑰?app 鐨勫惎鍔ㄦ棩蹇楀彧鍗?`[selfcheck] ... 鏈€浣冲彉鍖朻銆? * 浜庢槸"闈㈡澘涓婂埌搴曞啓鐫€澶嶆牳寮€涓嶅紑銆佸€欓€夊甫瀹藉嚑銆佸彾瀛愪环鍊肩缉娌＄缉"**娌℃湁浠讳綍涓€鏉¤鏁?*鑳界‘璁ゃ€? *
 * 瀹冭蛋鐨勬鏄晫闈㈤偅鏉¤矾寰? `ChessBoard::getAgentSelfCheck(type)` 鈥斺€?涓庨潰鏉垮悓涓€涓嚱鏁般€? * 鍚屼竴鎶婇攣銆佸悓涓€涓?`PPOMCTSAgent::selfCheckReport()`銆傛墍浠ユ湰宸ュ叿鍗板嚭鏉ョ殑绗?鈶?鑺? * (鎬濈淮閾炬。浣?/ 鍙跺瓙鏉冮噸缂╂斁) 灏辨槸鐢ㄦ埛鍦ㄧ晫闈笂浼氱湅鍒扮殑閭ｅ嚑琛屻€? *
 * 鐢ㄦ硶:  probe_agent_panel [--type=22] [--all]
 *   榛樿鎵撳嵃 AGENT_PPOMCTS_MLP_COT (= 22) 鐨勬姤鍛? `--all` 鎵撳嵃鍏ㄩ儴鏈夊疄渚嬬殑 agent銆? * 閫€鍑虹爜 0 = 姝ｅ父; 2 = 鍙傛暟閿欒銆? */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include <QApplication>

#include "chessboard.h"
#include <QDir>
#include "stone.h"

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    QApplication app(argc, argv);

    int type = ChessBoard::AGENT_PPOMCTS_MLP_COT;
    bool all = false;
    for (int i = 1; i < argc; i++) {
        if (std::strncmp(argv[i], "--type=", 7) == 0) {
            type = std::atoi(argv[i] + 7);
        } else if (std::strcmp(argv[i], "--all") == 0) {
            all = true;
        } else {
            std::printf("[閿欒] 鏈煡鍙傛暟 %s (鍙€?--type=N / --all)\n", argv[i]);
            return 2;
        }
    }

    ChessBoard board;
    /*
       鑷瀹炰緥鏄?*鎸夐渶寤虹殑**: `startupLoad()` 灏辨槸 app 鍚姩鏃惰窇鐨勯偅鏉¤矾寰?       (寤哄疄渚?+ 璇绘潈閲?+ 閫愭敮鑷), 鎵€浠ュ彧瑕佸畠璺戣繃, `getAgentSelfCheck` 灏辨湁鍐呭銆?       鈿?蹇呴』涓庡簲鐢ㄥ悓涓€涓?*宸ヤ綔鐩綍**: `startupLoad()` 浠?`weights/` (鐩稿 CWD) 璇绘枃浠?
         鍦?build 鐩綍閲岃窇浼?鎵句笉鍒版潈閲?鈬?涓嶅缓瀹炰緥 鈬?鎶ュ憡涓虹┖涓?, 鑰岀┖涓蹭細琚璇绘垚
         "杩欎竴鏀病鏈夎嚜妫€" (鏈伐绋嬫渶璁ㄥ帉鐨勯偅绉嶉潤榛?銆傛墍浠ヤ笅闈細鍏堝嵃 CWD銆?    */
    {
        const std::string cwd = QDir::currentPath().toStdString();
        std::printf("宸ヤ綔鐩綍: %s\n", cwd.c_str());
    }
    board.startupLoad();
    /*
       妗ｄ綅鍙ｅ緞鏄?*杩愯鏈?*鐘舵€? 鎵€浠ュ厛鎶婂綋鍓嶅彛寰勫嵃鍑烘潵 鈥斺€?鍚﹀垯"鎶ュ憡閲屽啓 1280"
       涓?鎴戜互涓烘槸 1160"杩欑瀵圭収灏辨病鏈夐敋鐐广€?    */
    std::printf("=== 妗ｄ綅鍙ｅ緞: cotTier=%d (0=Legacy 1=Measured), 鎬濈淮閾句富鎼滅储=%d ===\n",
                ChessBoard::cotTier(), ChessBoard::cotMainSims());

    if (all) {
        int n = 0;
        /* 閫愭敮鎵撳嵃 (娌℃湁瀹炰緥鐨勯偅鍑犳敮浼氱粰鍑?鏆傛棤瀹炰緥"鐨勭┖鎶ュ憡) */
        for (int t = 0; t <= 40; t++) {
            const std::string rep = board.getAgentSelfCheck((ChessBoard::AgentType)t);
            if (rep.empty()) { continue; }
            std::printf("\n----- type=%d -----\n%s", t, rep.c_str());
            n++;
        }
        std::printf("\n(鍏?%d 鏀湁瀹炰緥)\n", n);
        return 0;
    }

    const std::string rep = board.getAgentSelfCheck((ChessBoard::AgentType)type);
    /*
       [2026-11] 先印**权重状态**再印自检报告 —— 这正是界面面板的顺序
       (`getAgentWeightStatus` + `getAgentSelfCheck`)。
       为什么要加: `startupLoad()` **忽略 loadModel 的返回值**, 所以"实例存在"**不能**
       证明权重载入成功 (载入失败时实例照样建出来, 只是随机权重)。这一行是"盘上有文件
       且真的载进来了没有"的唯一可读证据。
    */
    {
        const std::string w = board.getAgentWeightStatus((ChessBoard::AgentType)type);
        if (!w.empty()) {
            std::printf("\n----- 权重状态 (type=%d) -----\n%s", type, w.c_str());
        }
    }
    std::printf("\n----- %s (type=%d) 鐨勮嚜妫€鎶ュ憡 -----\n%s",
                ChessBoard::agentDisplayNameOf((ChessBoard::AgentType)type).toUtf8().constData(),
                type, rep.c_str());
    return 0;
}
