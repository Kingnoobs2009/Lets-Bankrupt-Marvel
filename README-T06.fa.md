# CinemaRestore — گزارش T06

- سه شبکه MLP با ۴۰ epoch حداکثر برای هر seed، وزن واقعی و checkpoint ذخیره‌شده. ۱۲ صحنه train، ۶ validation و ۲۰ test؛ به ترتیب ۱۷۲۸، ۴۳۲، ۱۴۴۰ قطعه ۴۸×۴۸. صحنه‌ها بین split مشترک نیستند.
- داده جدید از منابع مصنوعی T03 ساخته شد؛ تاری گاوسی ناهمسانگرد در دو محور، نویز، شدت JPEG، موآره سینوسی و تغییر gain. این مدل، CRF یا PSF حقیقی فیلم H264 را تخمین نمی‌زند. confidence از خطای validation، پراکندگی ensemble و هشدار خارج از توزیع به‌صورت ابتکاری محاسبه شده، نه احتمال کالیبره‌شده اصالت.
- خطای تخمین نویز validation از 3.849 به 1.550 و موآره از 2.770 به 1.363 کاهش یافت؛ خطای gain کمی افزایش داشت. آزمون downstream: PSNR ثابت 28.522 و تطبیقی 28.486، روی test به‌ترتیب 27.489 و 27.444. این مدل Gate پذیرش را رد کرد و جایگزین مسیر اصلی نشد. PSNR فقط قطعات LR خراب را می‌سنجد، نه کیفیت 720p.
- انتقال به H264 واقعی T03 (داده مصنوعی فشرده‌شده با H264): ۷۲ فریم validation. خطای نویز 2.244 در مقابل 1.470 ثابت، موآره 1.596 در مقابل 1.256 ثابت. آزمون ridge جداگانه به محدودیت زمان خورد؛ خروجی معتبر ندارد.
- نقشه آزمایشی دو ناحیه: نویز واقعی ۲ و ۱۲، تخمین 1.926 و 11.757؛ فقط یک مثال کنترل‌شده. مدل طبیعی/پرده‌ای اعتبارسنجی نشده. T06 باز است، T07 هنوز شروع نشده است.

## بازتولید
از پوشه t03pkg در بسته ZIP، با Python و torch، numpy، opencv-python، scikit-learn (برای ridge) و ffmpeg:
```
python benchmark/train_t06.py ../t03-dataset-v2 reports/T06
python benchmark/probe_t06.py ../t03-dataset-v2 reports/T06
```
استفاده: `from neural.degradation import LocalEstimator` و سپس `LocalEstimator('reports/T06/estimator.pt').maps(rgb)`؛ ورودی RGB uint8؛ خروجی H×W×6 برای estimate، radius و confidence. این مسیر آزمایشی است.

منابع طراحی: RealBasicVSR (CVPR 2022)، BSRGAN (ICCV 2021). وزن شبکه‌های این دو مقاله در این مرحله استفاده نشده است.
