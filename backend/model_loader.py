from pathlib import Path

import torch

from website_export.hybrid_model import load_hybrid

PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_DIR / "website_export"

# Prefer the calibrated checkpoint for outside images
CHECKPOINT_PATH = PROJECT_DIR / "checkpoints" / "hybrid_finetuned_v2.pt"
if not CHECKPOINT_PATH.is_file():
    CHECKPOINT_PATH = PROJECT_DIR / "checkpoints" / "hybrid.pt"

CONFIG_PATH = MODEL_DIR / "hybrid_config.json"
EXPECTED_CLASSES = ["REAL", "FAKE"]


def load_model():
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"Trained Hybrid checkpoint not found: {CHECKPOINT_PATH}")
    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(f"Hybrid architecture config not found: {CONFIG_PATH}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config = load_hybrid(CHECKPOINT_PATH, CONFIG_PATH, device=str(device))
    config["threshold"] = 0.46
    print(f"[Model Loader] Loaded {CHECKPOINT_PATH.name} on {device} (threshold=0.46)")
    return model, config, device
