# موتور آزمایشی FlashVSR+ Base با محافظ تصویر

## وضعیت واقعی
مدل انتخاب‌شده **FlashVSR+ Base** (وزن از پیش آموزش‌دیدهٔ رسمی) است؛ نه مدل اختصاصی آموزش‌دیدهٔ CinemaRestore و نه قوی‌ترین مدل اثبات‌شده در همهٔ ویدیوها.

منبع رسمی: https://github.com/OpenImagingLab/FlashVSR_Plus
وزن‌های رسمی: https://huggingface.co/ruchangyao/FlashVSR_plus

روند پردازش: ورودی 360p -> FlashVSR+ Base -> بررسی هندسه، تعداد فریم و FPS -> ترکیب محدود با Bicubic -> بازگشت به Bicubic در فریم مشکوک -> تنظیم زمان همهٔ ترک‌های صوتی ورودی و تبدیل به AAC -> فایل MP4 و گزارش JSON.

- سقف شدت اعمال بازسازی پیش‌فرض 0.55 است؛ اگر تصویر پس از کوچک‌سازی با ورودی اختلاف زیاد داشته باشد یا شدت لبه زیاد شود، خروجی محافظه‌کار فعال می‌شود.
- محافظ نوسان زمانی فعلی **ابتدایی و مبتنی بر اختلاف فریم** است. هنگام حرکت دوربین، برای سنجش کیفیت واقعی به معیار فلو/دیداری مستقل نیاز داریم.
- با guidance.json خروجی Whisper/OCR، بخش‌های مرتبط با حرکت لب یا نوشته محافظه‌کار می‌شوند.
- خروجی متحرک چهارستونه: پیکسل‌های اصلی (Nearest)، Bicubic، خروجی خام مدل، خروجی نهایی محافظت‌شده.
- فایل ورودی یا خروجی موجود بازنویسی نمی‌شود.
- اجرای موتور CUDA-only روی کارت RTX 4050 با VRAM شش گیگابایت **تأیید نشده** است؛ اجرای GPU و تست کیفیت مدل اصلی در این مرحله انجام نشده است.

زمان نمایش هر فریم بررسی می‌شود. برای ورودی‌هایی با نرخ فریم متغیر ابتدا باید ویدیو را به نرخ ثابت تبدیل کنید.

## اجرا
ابتدا مخزن رسمی FlashVSR+ را در محیط جداگانه طبق دستور آن نصب و وزن‌های Base را تهیه کنید. این پچ وزن‌ها را همراه ندارد.

```bash
python -m cinemarestore.guarded_vsr input_360p.mp4 restored_720p.mp4 \
  --python /opt/flashvsr-env/bin/python --upstream /opt/FlashVSR_Plus \
  --comparison comparison_4panels.mp4 --report report.json --guidance dialogue.json
```

یا برای بررسی محافظ بدون GPU روی یک خروجی خامِ از پیش رندرشده:

```bash
python -m cinemarestore.guarded_vsr input_360p.mp4 restored_720p.mp4 \
  --candidate raw_model_720p.mp4 \
  --comparison comparison_4panels.mp4 --report report.json
```

```bash
python -m unittest discover -s tests -p test_guarded_vsr.py -v
```

**گیت واقعی کیفیت هنوز پاس نشده است**: آزمایش ویدیوهای واقعی با مرجع مستقل، ثبات چهره و نوشته، حفظ لب، ارزیابی انسان و سنجش سرعت/VRAM باید جدا انجام شوند. پاس‌شدن آزمون فنی به معنای برتری بصری نیست.
