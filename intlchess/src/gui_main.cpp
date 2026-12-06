/*
 * gui_main.cpp - 图形界面入口 (打包时 Windows 子系统, 不弹控制台)
 *
 * 两个模式:
 *   intlchess_gui           正常启动
 *   intlchess_gui --selftest 起真窗口 -> 合成点击 -> 断言 (失败非零退出)
 */
#include <QApplication>
#include <QTimer>
#include <cstdio>
#include <cstring>

#include "gui_mainwindow.h"
#include "intl_notation.h"

using namespace intl;
using namespace intl::gui;

int main(int argc, char **argv)
{
    QApplication app(argc, argv);
    QApplication::setApplicationName("intlchess");
    QApplication::setOrganizationName("intlchess");
    MainWindow w;
    w.show();
    return app.exec();
}