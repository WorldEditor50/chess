/*
 * gui_selftest.cpp - GUI 冒烟测试的**控制台**入口
 *
 * 为什么单独一个 exe: intlchess_gui 是 WIN32 子系统 (双击不弹黑框), 它的
 * stdout 在没挂控制台时不可见, ctest 也只能拿到退出码、看不到断言信息。
 * 所以同一个 selftest 用控制台子系统再编一份: 人能看到哪条断言失败, CI 也能。
 *
 * 用法: intlchess_gui_selftest
 * 退出码: 0 = 通过, 1 = 失败
 */
#include <QApplication>
#include <cstdio>

#include "gui_selftest.h"

int main(int argc, char **argv)
{
    QApplication app(argc, argv);
    QApplication::setApplicationName("intlchess");
    return intl::gui::runGuiSelfTest();
}