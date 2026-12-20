<div dir="rtl">

**فارسی** | [English](README.md)

# pocket-tts-farsi-v2 — نسخهٔ ONNX (بدون PyTorch)

تبدیل ONNX از مدل [`mehdi-hf/pocket-tts-farsi-v2`](https://huggingface.co/mehdi-hf/pocket-tts-farsi-v2) —
تبدیل متن فارسی به گفتار با **کلونینگ صدا**، کاملاً آفلاین روی **CPU** و **بدون نیاز به PyTorch**.

این پکیج خروجی پروژهٔ [persian_tts](https://github.com/nimaone/persian_tts) است؛ وزنها
**یک تبدیل فرمتی** از مدل اصلی هستند و هیچ تغییری در وزنها انجام نشده است.

## چرا این نسخه؟

<div dir="ltr" style="overflow-x:auto">

| مورد | نسخهٔ ONNX (این پکیج) | مدل اصلی (PyTorch) |
|---|---|---|
| وابستگی‌ها | فایل `requirements.txt` پروژهٔ persian_tts: onnxruntime, numpy, scipy, soundfile, sentencepiece, fastapi, … | torch, transformers, pocket-tts |
| حجم وابستگی‌ها (ویندوز) | ~۲۵۰MB در زمان اجرا (~۴۰۰MB با `requirements.txt`) | ~۱٫۲GB |
| نیاز به GPU | ندارد | ندارد |
| استارتاپ | سریع | کندتر |
| دقت | اختلاف موج **۷٫۵e-۴** در برابر مرجع (ناشنیدنی) | مرجع |
| سرعت (۲٫۸s صدا، CPU) | ۳۲۸۳ms | ۳۴۲۳ms |

</div>

## محتویات پکیج

</div>

```
flow_lm_step.onnx (+.data)        گراف واحد FlowLM — سه حالت در یک گراف (voice/prompt/generation)
mimi_encoder.onnx (+.data)        صدای مرجع → latent
mimi_decoder_step_kv.onnx (+.data) latent → صدا (۱۹۲۰ نمونه در هر گام)
g2p_encoder.onnx                  G2P: encoder مرحلهٔ T5
g2p_decoder.onnx (+.data)         G2P: decoder (حلقهٔ greedy در host)
weights.npz                       ثابتهای host: جدول LUT، speaker_proj، آمارهٔ normalize
decode_state_init.npz             قالب اولیهٔ state دیکدر
manifest.json                     شرح ورودی/خروجی هر گراف
tokenizer_ph.model                توکنایزر فونم (نسخهٔ دست‌نخورده از ریپوی مدل اصلی)
normalize_fa.py                   نرمال‌ساز متن فارسی (نسخهٔ دست‌نخورده از ریپوی مدل اصلی)
```

<div dir="rtl">

> `tokenizer_ph.model` و `normalize_fa.py` نسخهٔ دست‌نخورده از ریپوی مدل اصلی
> (`mehdi-hf/pocket-tts-farsi-v2`) هستند. موتور آن‌ها را از خودِ این پکیج می‌خواند؛ اگر در
> `model/v2/` (مسیر torch) هم باشند، همان‌ها اولویت دارند.

</div>

<div dir="rtl">

## نحوهٔ استفاده

دانلود و اجرا با موتور ONNX پروژهٔ persian_tts:

</div>

```bash
git clone https://github.com/nimaone/persian_tts
cd persian_tts

# پایتون ۳٫۱۱ تا ۳٫۱۴ (onnxruntime برای ۳٫۱۵ wheel ندارد)
python -m venv env
./env/Scripts/python.exe -m pip install -r requirements.txt

# دانلود این پکیج (گراف‌ها، وزن‌ها، توکنایزر و نرمال‌ساز متن، ~۴۶۹MB)
./env/Scripts/python.exe -m pip install -U "huggingface_hub[cli]"
./env/Scripts/hf.exe download Nimaone/pocket-tts-farsi-v2-onnx --local-dir model/onnx
# نسخهٔ قدیمی‌ترش را دارید؟ همین دستور را دوباره اجرا کنید؛ فقط فایل‌های تازه دانلود می‌شوند

# اجرا
./env/Scripts/python.exe scripts/tts_onnx.py "سلام، حال شما چطور است؟"
```

<div dir="rtl">

## مجوز و اعتبارها

> **هشدار مهم — استفادهٔ تجاری ممنوع:** مدل اصلی TTS با مجوز **CC-BY-NC-4.0** منتشر شده
> است و این محدودیت به هر تبدیل فرمتی از آن (از جمله این پکیج ONNX) تعمیم می‌یابد. برای
> استفادهٔ تجاری باید از سازندهٔ مدل اصلی مجوز بگیرید.

<div dir="ltr" style="overflow-x:auto">

| بخش | مدل اصلی | سازنده | مجوز |
|---|---|---|---|
| TTS فارسی + کلونینگ صدا | [`mehdi-hf/pocket-tts-farsi-v2`](https://huggingface.co/mehdi-hf/pocket-tts-farsi-v2) | `mallahyari` — کد و خط لولهٔ آموزش: [`mallahyari/pocket-tts`](https://github.com/mallahyari/pocket-tts) | **CC-BY-NC-4.0** |
| G2P فارسی→فونم | [`mehdi-hf/Homo-GE2PE-Persian-HF`](https://huggingface.co/mehdi-hf/Homo-GE2PE-Persian-HF) | بازبسته‌بندی از [`MahtaFetrat/Homo-GE2PE-Persian`](https://huggingface.co/MahtaFetrat/Homo-GE2PE-Persian) نوشتهٔ **Elnaz Rahmati** و همکاران | MIT |
| کتابخانه و معماری پایه | [`pocket-tts`](https://pypi.org/project/pocket-tts/) | [Kyutai](https://kyutai.org) | MIT |

</div>

**این پکیج حاوی اثر مشتق‌شده از یک اثر CC-BY-NC-4.0 است** و بر اساس شرایط آن مجوز، با همان
مجوز و با ذکر منبع و سازندهٔ اصلی بازنشر شده است. بخش G2P همچنان مشمول مجوز MIT است.

**اعتبار کلی مدل به سازندگان اصلی می‌رسد**؛ اینجا فقط تبدیل فرمتی (PyTorch → ONNX) و یک
runtime سبک انجام شده است.

</div>