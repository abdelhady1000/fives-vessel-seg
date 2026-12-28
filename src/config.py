"""Paths and settings shared by every script."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "Dataset" / "FIVES A Fundus Image Dataset for AI-based Vessel Segmentation"
RESULTS = ROOT / "results"
# Large generated files live outside OneDrive so they are not synced.
WORK = Path.home() / "dl-project"
CACHE = WORK / "cache"

SIZE = 1024          # images are resized 2048 -> 1024 (Dice ceiling about 0.995)
PATCH = 512          # training patch size
SEED = 42
GROUPS = {"A": "AMD", "D": "Diabetic retinopathy", "G": "Glaucoma", "N": "Normal"}
