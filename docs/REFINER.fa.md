# راهنمای بازسازی و آموزش CinemaRestore

این راهنما به نسخهٔ توسعهٔ `0.3.0.dev1` مربوط است. برنامه با CPU اجرا می‌شود. در بستهٔ تحویل، فایل نصب در پوشهٔ `dist`، وزن‌های دو مدل در `models` و داده‌های اصلی آموزش در `data/train-v2` هستند. این شاخه داده‌های مصنوعی و وزن‌های آموزش‌دیدهٔ پروژه را دارد. برای دریافت مدل‌های سایر سازندگان یا بازسازی نمونه‌های فیلم به راهنمای انتهای صفحه مراجعه کنید.

## نصب و اجرای سریع

Python 3.11 یا جدیدتر، FFmpeg و ffprobe با پشتیبانی از FFV1، H.264، AAC و FLAC لازم‌اند. در پوشهٔ اصلی بسته، محیط مجازی را بسازید و فعال کنید. در ویندوز به جای دستور فعال‌سازی لینوکس از `.venv\Scripts\Activate.ps1` در PowerShell استفاده کنید.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install dist/cinemarestore-0.3.0.dev1-py3-none-any.whl
python -m pip install "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu
cinemarestore doctor
```

برای نصب از کد، دستور `python -m pip install .` جایگزین نصب فایل wheel است. فرمان نصب PyTorch بالا برای لینوکس یا ویندوز روی CPU است. برای macOS یا CUDA، [بستهٔ مناسب PyTorch](https://pytorch.org/get-started/locally/) را انتخاب کنید. روش پیش‌فرض به PyTorch نیاز ندارد.

این سه فرمان روی یکی از ورودی‌های مصنوعی بسته اجرا می‌شوند. برای یک ویدئوی شخصی، مسیر ورودی را با مسیر فایل مجاز خودتان عوض کنید. هربار یک نام خروجی جدید انتخاب کنید.

```bash
cinemarestore restore data/refiner-benchmark/synthetic/own-fast_motion-7100/degraded.mp4 basic.mkv --audio all
cinemarestore restore data/refiner-benchmark/synthetic/own-fast_motion-7100/degraded.mp4 preview.mkv --method refiner-x2 --weights models/marvel-texture-x2.pt --allow-unvalidated --audio all --progress
cinemarestore restore data/refiner-benchmark/synthetic/own-fast_motion-7100/degraded.mp4 detail.mkv --method refiner-detail-x2 --weights models/marvel-texture-x2.pt --allow-unvalidated --audio all --progress
```

برای نمایش معمولی از خروجی MP4 و برای ارزیابی پیکسل‌ها از MKV بدون اتلاف استفاده کنید. هر خروجی دو فایل همراه با پسوندهای `.report.json` و `.frames.jsonl` دارد. ورودی باید SDR، پیشرونده و با پیکسل‌های مربعی باشد. در خروجی با نرخ ثابت، ویدئوی دارای نرخ متغیر ممکن است فریم تکراری یا حذف‌شده داشته باشد. زیرنویس و پیوست‌ها منتقل نمی‌شوند.

## انتخاب مدل

- `bicubic` پیش‌فرض است. ابعاد هر محور تصویر را دو برابر می‌کند.
- `models/marvel-x2.pt` مدل اول است. روی الگوهای مصنوعی خوب بود ولی روی فیلم افت داشت.
- `models/marvel-texture-x2.pt` مدل دوم است. ویژگی‌های جهت لبه و بافت متحرک چندمقیاسی به آموزش اضافه شده‌اند. از این مدل فقط پس از مقایسه روی بخش کوتاهی از ورودی مدنظر استفاده کنید.
- با همان وزن‌های مدل دوم، حالت `refiner-detail-x2` را برای ثبات تصویر امتحان کنید. این حالت تغییرات آرام روشنایی را از اصلاح مدل جدا می‌کند و اثر مدل را در نواحی صاف کاهش می‌دهد. حالت اصلی `refiner-x2` در بیشتر آزمون‌ها امتیاز جزئیات بالاتری داشت. برای انتخاب بین دو حالت، یک بخش کوتاه دارای حرکت و بافت را با هر دو روش ببینید.
- برای هر وزن، فایل هم‌نام `.train.json` باید کنار آن بماند. مطابقت SHA-256 خرابی فایل را مشخص می‌کند. فقط از وزن و گزارش مورد اعتماد استفاده کنید.

هر دو مدل روشنایی فریم مرکزی و حداکثر دو فریم مجاور همان نما را می‌خوانند. دامنهٔ اصلاح حداکثر ۰٫۱ از بازهٔ روشنایی است. در صورت اطمینان از زمان برش‌ها، یک فایل JSON مانند `{"cuts":[120,240]}` با شمارهٔ فریم از صفر تهیه و با `--context cuts.json` معرفی کنید. تشخیص خودکار ممکن است برخی گذارهای آرام را از دست بدهد. برای کاهش حافظهٔ مدل اندازهٔ کاشی را مثلاً با `--tile 64` کمتر کنید.

## آموزش قابل ادامه

داده شامل ۲۸ ویدئوی مصنوعی ۱۶ فریمی در هفت دسته است. ۲۱ ویدئوی اول برای یادگیری وزن‌ها و ۷ ویدئوی آخر برای گزینش بهترین دورهٔ آموزش کنار گذاشته شدند. دادهٔ فیلم‌ها در آموزش استفاده نشده است. هنگام استفاده از کلیپ‌های بلندتر، نمونه‌بردار فعلی حداکثر ۳۶ فریم اول هر کلیپ را می‌خواند.

```bash
python -m cinemarestore.dataset_forge audit --output data/train-v2 --check-media
cinemarestore train-refiner --dataset data/train-v2 --output models/new-v1.pt --epochs 48 --steps 320 --batch-size 6 --patch 28 --dev-count 7 --seed 241214
cinemarestore train-refiner --dataset data/train-v2 --output models/new-v2.pt --epochs 32 --steps 240 --batch-size 6 --patch 28 --dev-count 7 --seed 241215 --texture
```

در پایان هر دوره، وضعیت مدل، بهینه‌ساز و تاریخچه در فایل `.resume.pt` ذخیره می‌شود. اگر اجرا پیش از تحویل نهایی قطع شد، همان دستور را با `--resume` اجرا کنید. عدد `--epochs` تعداد کل دوره‌هاست. فایل خروجی کامل بازنویسی نمی‌شود. برای ادامهٔ یک آموزش کامل زیر نامی تازه، مثلاً برای چهار دورهٔ اضافه، از وضعیت ذخیره‌شده نسخه بگیرید.

```bash
python -c "from pathlib import Path; Path('models/next.resume.pt').open('xb').write(Path('models/marvel-texture-x2.resume.pt').read_bytes())"
cinemarestore train-refiner --dataset data/train-v2 --output models/next.pt --epochs 36 --steps 240 --batch-size 6 --patch 28 --dev-count 7 --seed 241215 --texture --resume
```

برای آزمون بازتولید، از فایل‌های اصلی بسته استفاده کنید. در بررسی روی ماشین دوم، ۷ فایل H.264 از ۲۸ فایل با همان تنظیمات هش متفاوت داشتند و در ۵ فایل پیکسل‌ها هم تفاوت داشتند. برای ساخت مجموعهٔ تازه با همان دستور ساخت اولیه از مسیر تازه استفاده کنید.

```bash
python -m cinemarestore.dataset_forge forge --output data/fresh --synthetic-fill 28 --width 384 --height 216 --fps 12 --frames 16 --seed 1200
```

## سنجش و محدودیت‌ها

از پوشهٔ اصلی بسته اجرا کنید. برای هر آزمون مسیر خروجی جدید بدهید. اگر نمونه‌های مصنوعی سنجش در دسترس نبودند، ابتدا `python -m benchmark.refiner_quality prepare` را اجرا کنید. روش تهیهٔ نمونه‌های دارای مجوز در [راهنمای فیلم](OPEN_FOOTAGE_VALIDATION.md)، [راهنمای انیمیشن](BBB_VALIDATION.md) و [راهنمای سینتل](SINTEL_VALIDATION.md) آمده است. فیلم‌های کامل در بسته نیستند.

```bash
python -m benchmark.refiner_quality score --weights models/marvel-texture-x2.pt --output data/score-v2
python -m benchmark.refiner_quality score --weights models/marvel-texture-x2.pt --data data/validation-tos --tos-provenance reports/validation-tos-provenance.json --output data/score-tos
python -m benchmark.refiner_quality score --weights models/marvel-texture-x2.pt --data data/independent --bbb-provenance reports/bbb-provenance.json --output data/score-bbb
python -m benchmark.refiner_quality score --method refiner-detail-x2 --weights models/marvel-texture-x2.pt --data data/sintel --sintel-provenance reports/sintel-provenance.json --output data/score-sintel-detail
python scripts/validate_release.py --output reports/local-check
```

در دستورهای سنجش، برای مقایسهٔ حالت جدید روی هر مجموعه، گزینهٔ `--method refiner-detail-x2` را همراه با وزن دوم و پوشهٔ خروجی تازه استفاده کنید.

برای اجرای سخت‌گیرانهٔ تمام آزمون‌ها بدون پرش، نسخهٔ سازگار PyTorch را نصب کنید و وزن‌های رسمی را از طریق `cinemarestore fetch-model` برای `fsrcnn-x2`، `realesrgan-x2plus` و `basicvsr-reds4-x2` بگیرید. سپس از `--require-no-skips` در اجرای اسکریپت بررسی استفاده کنید. نسخهٔ پیش‌فرض فرمان بررسی، نبود این وزن‌ها را به‌عنوان آزمون اجرا‌نشده ثبت می‌کند.

[گزارش نتایج](REFINER_RESULTS.fa.md) اختلاف کیفیت و محدودیت‌های استفاده را شرح می‌دهد.
