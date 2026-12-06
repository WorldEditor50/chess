#ifndef INTL_GUI_SELFTEST_H
#define INTL_GUI_SELFTEST_H

/* GUI 冒烟测试 (被 intlchess_gui --selftest 与 intlchess_gui_selftest 两处调用)。
 * 返回 0 = 通过, 1 = 失败; 失败时把断言信息打到 stdout。 */
namespace intl {
namespace gui {
int runGuiSelfTest();
}
} // namespace intl

#endif // INTL_GUI_SELFTEST_H