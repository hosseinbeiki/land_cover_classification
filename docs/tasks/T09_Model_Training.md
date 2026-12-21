# T09 — Baseline Model Training

**ID:** T09

**Name:** Baseline Model Training (RF, SVM, XGBoost)

**Assignee:** سهیل عظیمی (Software)

**Reviewers:** رضا خدادوست (Validation), سپهوند (Formal Analysis)

**Priority:** Critical

## Prerequisites

- `data/processed/class_table_29feat_clean.csv`

- `T03_Validation_Protocol.md` (v1.2)

- `configs/config.yaml` (v1.1)

## Task Description

پیاده‌سازی کامل فرآیند آموزش مدل‌های پایه (Random Forest, SVM, XGBoost) با استفاده از Nested Spatial Cross-Validation بر اساس پروتکل T03 v1.2.

### فازهای اجرایی:

1. **Spatial Block Construction:** محاسبه واریوگرام روی NDVI، تعیین بلوک‌های مکانی، انتخاب Independent Test (۲۰٪) و تعیین بافر.

2. **Nested Spatial CV Setup:** پیاده‌سازی `StratifiedGroupKFold` 5×5.

3. **Model Training:** آموزش سه مدل با تنظیم هایپرپارامترها در Inner CV.

4. **Evaluation:** محاسبه Macro F1، ماتریس درهم‌ریختگی و گزارش نهایی.

## Acceptance Criteria

- [ ] Spatial Blocks ساخته و در `data/processed/spatial_blocks.gpkg` ذخیره شد.

- [ ] Independent Test به صورت قطعی (Deterministic) انتخاب و Lock شد.

- [ ] Nested CV با ۵ فولد بیرونی و ۵ فولد درونی پیاده‌سازی شد.

- [ ] حداقل ۷ بلوک مستقل در Development Pool وجود دارد.

- [ ] مدل‌های RF, SVM, XGBoost آموزش دیدند.

- [ ] نتایج در `experiments/T09_*` ذخیره شد.

- [ ] گزارش نهایی در `docs/tasks/T09_Results.md` نوشته شد.
