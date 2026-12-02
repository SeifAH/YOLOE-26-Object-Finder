"""Model identifiers and where the weights live."""
from pathlib import Path

YOLOE_MODEL = "yoloe-26m-seg-pf.pt"   # YOLOE-26 medium, segmentation, prompt-free (built-in 4,585-word vocabulary)
# Ultralytics downloads the weights on first use; they are kept here (override with YOLOESEG_MODELS)
MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
