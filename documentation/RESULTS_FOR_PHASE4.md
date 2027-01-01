# راهنمای نتایج برای فاز چهارم

برای درج عدد در مقاله از فایل CSV مشخص‌شده استفاده کنید؛ عددهای این یادداشت برای خوانایی گرد شده‌اند و جایگزین فایل اصلی نیستند. خروجی‌های Excel و شکل‌ها با اجرای کد مرحله ۷ مجدداً ساخته می‌شوند.

## ۱. مقایسه روش‌ها — سناریوی مرجع

سقف بودجه 434,129,500 و سقف ECL برابر 14,131,485.80 واحد پولی دیتاست است.

| روش | تعداد منتخب | مبلغ تخصیص‌یافته | ECL | سود خالص تخمینی | بهبود MILP نسبت به روش (%) |
|---|---:|---:|---:|---:|---:|
| MILP | 38,775 | 434,129,000.00 | 14,131,454.70 | 50,271,267.92 | — |
| Greedy Ratio | 31,452 | 355,843,500.00 | 14,131,479.98 | 46,644,410.72 | 7.7755 |
| Profit First | 22,210 | 342,540,000.00 | 14,131,478.84 | 42,817,427.29 | 17.4084 |
| Risk First | 46,237 | 434,126,000.00 | 11,898,839.99 | 39,849,654.65 | 26.1523 |

منبع: outputs_step05/method_comparison.csv. برای بودجه و ریسک مصرفی و slack: outputs_step05/constraint_comparison.csv.

هدف MILP بیشینه‌سازی سود تحت قیود است: Risk First تعداد وام بیشتری انتخاب می‌کند و ECL کمتری دارد. هر چهار روش شدنی‌اند.

## ۲. ماتریس سود MILP در تحلیل حساسیت (میلیون واحد پولی دیتاست)

| بودجه از مرجع | ECL cap 50% | ECL cap 75% | ECL cap 100% |
|---|---:|---:|---:|
| 60% | 38.16 | 39.24 | 39.24 |
| 75% | 40.86 | 44.07 | 44.51 |
| 90% | 41.03 | 46.51 | 48.70 |
| 100% | 41.03 | 46.59 | 50.27 |

منبع: outputs_step06/profit_heatmap.csv. در شبکه آزمایش سود با افزایش هر سقف (با ثابت بودن سایر فرض‌ها) کاهش نمی‌یابد، تا حد تلرانس. در بودجه‌های پایین بعضی سقف‌های ریسک عملاً محدودکننده نیستند. برای درصدهای بهبود نسبت به Greedy Ratio از greedy_gain_heatmap.csv استفاده کنید؛ تفاوت در بعضی سناریوها بسیار اندک است.

## ۳. تحلیل LGD با بودجه و سقف ECL ثابت

| LGD (%) | سود MILP (میلیون) |
|---:|---:|
| 60.0000 | 56.1137 |
| 70.0000 | 53.5598 |
| 81.6820 | 50.2713 |
| 90.0000 | 47.9220 |
| 100.0000 | 45.1904 |

منبع: outputs_step06/lgd_sensitivity.csv. با افزایش LGD و حفظ قیود مطلق، سود تخمینی کاهش می‌یابد.

## ۴. شکل‌های آماده استفاده در مقاله

مسیر تمام شکل‌ها: outputs_step07/figures/. هر stem در جدول دارای دو فایل با پسوند png (300 DPI) و pdf برداری است.

| فایل | کاربرد | داده منبع |
|---|---|---|
| 01_profit_comparison | Expected net profit by method | outputs_step05/method_comparison.csv |
| 02_selected_loans | Selected loans by method | outputs_step05/method_comparison.csv |
| 03_ecl_comparison | Expected credit loss and common risk limit | outputs_step05/method_comparison.csv |
| 04_resource_utilization | Budget and ECL limit utilization | outputs_step05/method_comparison.csv |
| 05_profit_improvement | MILP relative gain over each baseline | outputs_step05/profit_improvement.csv |
| 06_budget_sensitivity | Profit by budget (ECL cap fixed) | outputs_step06/budget_sensitivity.csv |
| 07_risk_sensitivity | Profit by ECL limit (budget fixed) | outputs_step06/risk_sensitivity.csv |
| 08_lgd_sensitivity | Profit by LGD (both caps fixed) | outputs_step06/lgd_sensitivity.csv |
| 09_profit_heatmap | MILP profit by budget and ECL limits | outputs_step06/profit_heatmap.csv |
| 10_greedy_gain_heatmap | MILP gain over Greedy Ratio | outputs_step06/greedy_gain_heatmap.csv |
| 11_selected_loans_sensitivity | Selected loans by budget and ECL limit | outputs_step06/budget_sensitivity.csv; outputs_step06/risk_sensitivity.csv |
| 12_risk_band_composition | Selected principal by credit risk band | outputs_step05/composition_by_risk_band.csv |
| 13_risk_return | Expected net profit versus ECL | outputs_step05/method_comparison.csv |
| 14_candidate_flow | Application filtering and candidate pool | outputs/candidate_flow.csv |

## ۵. فایل‌های کامل برای جدول‌های مقاله

- outputs/candidate_flow.csv: تعداد درخواست‌ها در هر مرحله پاک‌سازی.
- outputs_step03/calibration_summary.csv: LGD و هزینه‌ها.
- outputs_step04/portfolio_summary.csv: نتایج مرجع.
- outputs_step05/method_comparison.csv: معیارهای چهار روش.
- outputs_step06/scenario_results.csv: همه ۶۴ ردیف روش–سناریو.
- outputs_step06/solver_quality.csv: گواه شکاف تمام ۱۶ MILP.
- outputs_step07/Phase3_Results.xlsx: گزارش جامع ۱۵ شیت.

## ۶. بازتولیدپذیری

هر دو اجرای مستقل (۴ worker و ۱ worker) دقیقاً 86/86 خروجی یکسان دادند. همه 64 پرتفوی شدنی و هر 16 جواب MILP در تلرانس قرار دارند. بیشترین شکاف = 0.00006378%. نتیجه بهینگی دقیق بدون شکاف نیست. گزارش‌ها در outputs_step08 و outputs_step09.
