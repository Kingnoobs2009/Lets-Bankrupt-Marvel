# CinemaRestore — گزارش اجرایی T04 و T05
تاریخ: 2026-12-01. این گزارش بر وضعیت قدیمی README و گزارش T04-v1 مقدم است. تغییرات در بسته محلی انجام شده‌اند؛ مخزن راه دور در زمان تهیه گزارش تغییر نکرده بود؛ این سند بعداً به عنوان گزارش تاریخی منتشر شده است.

## نتیجه
- T03: بازسازی ۳۸ صحنه v2؛ ۳۹۸/۳۹۸ آزمون. فقط داده اصلاحی استفاده شود.
- T04: پذیرش بنچمارک کنترل‌شده. ۲۰ کلیپ مرجع 480p و ۲۰ کلیپ مستقل بومی 720p (مصنوعی)، ۷۶۰ مقایسه و ۴۵۶۰ فریم خروجی. پنج روش روی مجموعه 480p: Lanczos، Bicubic، V0.8 denoise، FSRCNN و V0.8 keyframes. چهار روش روی مجموعه بومی 720p. خروجی 480/540/720 برای مجموعه 480p؛ خروجی 720p برای مجموعه بومی. یک برش سخت کنترل‌شده، آزمون عدم تأثیر فریم پس از برش، bootstrap 4000 بار در سطح کلیپ. مرجع 720p مستقیماً تولید شده و از 480p بزرگ نشده است. اما داده‌ها کلیپ مصنوعی یک‌ثانیه‌ای ۶fps هستند، نه فیلم واقعی.
- T05: یک خانواده مدل عصبی (FSRCNN x2/x4) واقعاً اجرا شده؛ شش مدل خارجی دیگر BLOCKED. وزن‌ها از آرشیو V0.8 با SHA256 ثابت بارگذاری شدند. ناسازگاری DepthToSpace در OpenCV رفع و bias نهایی اضافه شد؛ ۶/۶ تست تطبیق گراف مستقل با PyTorch، بیشینه اختلاف 4.12e-6. تطبیق wrapper رسمی dnn_superres هنوز ممکن نیست.
- خطای رزولوشن معادل مبتنی بر اعوجاج در کالیبراسیون 480p حدود 150 پیکسل است؛ اعداد آن اعتبار کافی برای ادعای جزئیات حقیقی ندارند. معیار جدید مبتنی بر چارت سینوسی عمودی و کنترل MTF دارای خطای صدک ۹۵ برابر 5.37 پیکسل در 126 حالت اعتبارسنجی کنترل‌شده با نویز 0/3/6 است، نه فیلم طبیعی. در چارت ورودی 360p، معادل پاسخ فرکانسی FSRCNN و Lanczos تقریباً 216p بود؛ این تخمین فقط برای چارت مشخص است، نه رزولوشن کلی فیلم.
- انتخاب baseline اولیه از ۶ صحنه validation مستقل: FSRCNN برای 144p، V0.8 denoise برای 360p. زمان اجرای CPU برای 36 فریم با resize و decode، بدون encode و بارگذاری مدل: FSRCNN حدود 2.29 ثانیه و 9.70 ثانیه به‌ترتیب. GPU موجود نبود؛ VRAM گزارش نمی‌شود. زمان‌های per-row بنچمارک قدیمی با cache برای مقایسه latency مناسب نیستند.
- اجرای موازی سه worker در شاخه keyframes با محدودیت 4GB RAM به OOM خورد. سپس با دو worker، بازیافت پردازه و ادامه از 39 نتیجه معتبر، تمام 120 نتیجه به دست آمد. لاگ هر دو تلاش محفوظ است.
- مدل‌های خارجی: BasicVSR++، RealBasicVSR، Real-ESRGAN، SwinIR، VRT و RVRT به‌دلیل فقدان وزن/شبکه و GPU اجرا نشدند. ابزار اجرای upstream و جمع‌آوری metric آماده است؛ ۵ آزمون دریافت خروجی پاس، wrapper اجرای upstream فقط compile شده. جدول رسمی مجوزها و موانع در registry. AMCIR در این مرحله بنچمارک نشده است. T05 همچنان BLOCKED؛ ورود به T06 باید این مانع را در نظر بگیرد.

## نتیجه مرجع بومی 720p (PSNR/SSIM؛ میانگین 20 کلیپ)
| روش | ورودی 144p | ورودی 360p |
|---|---:|---:|
| Lanczos |25.638 / 0.7914|26.036 / 0.7419|
| Bicubic |25.686 / 0.7973|26.067 / 0.7513|
| V0.8 denoise |25.699 / 0.7976|26.124 / 0.7572|
| FSRCNN |25.845 / 0.8125|26.026 / 0.7540|

تفاوت PSNR با Lanczos برای FSRCNN در 144p برابر +0.207 dB (95% CI: +0.073 تا +0.355) و در 360p برابر -0.010 dB (CI: -0.042 تا +0.027). V0.8 denoise در 360p +0.087 dB (CI +0.051 تا +0.126). هیچ‌یک به معنی 720p واقعی بازیابی‌شده نیست. مقایسه‌های T04 بر پایه PSNR/SSIM روشنایی، با برش 8 پیکسل حاشیه و خطای هندسی نیز در امتیاز لحاظ شده است. خطای زمانی از تغییر نقشه خطا در فریم‌های متوالی، نه optical-flow warped metric، محاسبه شده است.

## بازتولید
از پوشه t03pkg، در محیط Linux با Python، numpy، pillow، scipy، opencv-python، torch CPU و ffmpeg/ffprobe:
```bash
unzip rollback-v0.8.zip -d ../base08
python data/verify_dataset_v2.py ../t03-dataset-v2 --report /tmp/t03.json
python benchmark/repeat144360_v2.py ../t03-dataset-v2 ../base08/CinemaRestore /tmp/t04-new
python benchmark/v08_keyframe_full.py ../t03-dataset-v2 ../base08/CinemaRestore /tmp/t04-keyframes --workers 2
python benchmark/native720_control.py /tmp/native720-data ../base08/CinemaRestore /tmp/native720-scores
python benchmark/verify_native720.py ../native720-dataset /tmp/native720-verify.json
python benchmark/chart_resolution.py ../base08/CinemaRestore /tmp/chart.json
python benchmark/fsrcnn_parity.py ../base08/CinemaRestore/models /tmp/parity.json
python benchmark/validation_select.py ../t03-dataset-v2 ../base08/CinemaRestore /tmp/validation.json
python benchmark/test_reference_ingest.py ../t03-dataset-v2 ../base08/CinemaRestore /tmp/ingest.json
```
برای بازتولید از مسیر جدید استفاده کنید؛ فایل‌های تاریخی T04-v1 در reports/T04 صرفاً مستند عیب‌یابی‌اند. نسخه‌های اندازه‌گیری‌شده: OpenCV 4.13.0، PyTorch 2.10.0+cpu. فهرست کامل مدل‌های خارجی و دستورالعمل در reports/T05/UPSTREAM_RUN.fa.md. وضعیت قطعی ۴ تسک از ۳۲، T05 نیمه‌اجرا/مسدود.
