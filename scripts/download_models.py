"""Pre-download YOLOE-26m prompt-free (~90 MB) into models/ (Ultralytics release asset)."""
from yoloeseg.engine import YoloeSeg, model_ready, models_dir
from yoloeseg.models import YOLOE_MODEL

print(f"YOLOE ({YOLOE_MODEL}) -> {models_dir()}")
YoloeSeg(on_status=print)
print("Done." if model_ready() else "Download failed.")
