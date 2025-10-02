import os
import datetime
import unicodedata
import whisper

def clean_category(s: str) -> str:
    # нормализуем, обрезаем пробелы, в нижний регистр
    s = unicodedata.normalize("NFC", s).strip().lower()
    # пробелы в дефисы
    s = s.replace(" ", "-")
    # оставляем только ascii-символы: a-z, 0-9, -, _
    safe = []
    for ch in s:
        if ch.isascii() and (ch.isalnum() or ch in "-_"):
            safe.append(ch)
    s = "".join(safe)
    # если всё выкинули — используем дефолт
    return s if s else "uncategorized"

def clean_path(p: str) -> str:
    p = unicodedata.normalize("NFC", p).strip()
    # уберём кавычки/управляющие
    for b in ['"', "'", "\n", "\r", "\t"]:
        p = p.replace(b, "")
    return p

def to_time(t: float) -> str:
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = int(t % 60)
    ms = int(round((t - int(t)) * 1000))
    if ms == 1000:
        ms = 0; s += 1
        if s == 60:
            s = 0; m += 1
            if m == 60:
                m = 0; h += 1
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"

# ---- Ввод ----
category_raw = input("Введите категорию (например: interviews, work): ")
file_raw = input("Введите имя файла (например: 2025-09-30 11-47-02.mp4): ")

CATEGORY = clean_category(category_raw)
AUDIO_FILE = clean_path(file_raw)

if not os.path.exists(AUDIO_FILE):
    raise FileNotFoundError(f"Файл не найден: {AUDIO_FILE}")

# ---- Выходные пути ----
BASE_DIR = "transcripts"
OUT_DIR = os.path.join(BASE_DIR, CATEGORY)
os.makedirs(OUT_DIR, exist_ok=True)

timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
base = os.path.splitext(os.path.basename(AUDIO_FILE))[0]
OUT_FILE = os.path.join(OUT_DIR, f"{base}_{timestamp}.txt")

# ---- Расшифровка ----
MODEL_NAME = "medium"  # при желании: "small" быстрее, "large" точнее
print(f"Категория: {CATEGORY}")
print(f"Файл: {AUDIO_FILE}")
print(f"Загружаю модель: {MODEL_NAME}")

model = whisper.load_model(MODEL_NAME)
result = model.transcribe(
    AUDIO_FILE,
    language="ru",
    verbose=False,
    fp16=False,       # на CPU используем FP32
    task="transcribe",
    temperature=0
)

segments = result.get("segments", []) or []
with open(OUT_FILE, "w", encoding="utf-8") as f:
    for seg in segments:
        start = to_time(seg.get("start", 0.0))
        end = to_time(seg.get("end", 0.0))
        text = (seg.get("text") or "").strip()
        f.write(f"[{start}–{end}] {text}\n")

print(f"Готово! Результат в {OUT_FILE}")
# Откроем папку с результатом
os.system(f'open "{OUT_DIR}"')