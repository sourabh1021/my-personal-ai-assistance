"""Download the lightweight local Vosk English model for offline wake-word detection."""

import urllib.request
import zipfile
from pathlib import Path

MODEL_NAME = "vosk-model-small-en-us-0.15"
MODEL_URL = f"https://alphacephei.com/vosk/models/{MODEL_NAME}.zip"


def ensure_vosk_model(models_root: Path) -> Path:
    """Download and extract the local Vosk model if not already present."""
    models_root.mkdir(parents=True, exist_ok=True)
    target_dir = models_root / MODEL_NAME
    if target_dir.exists() and any(target_dir.iterdir()):
        print(f"Vosk model already present at {target_dir}")
        return target_dir

    zip_path = models_root / f"{MODEL_NAME}.zip"
    print(f"Downloading {MODEL_URL} (~40MB)...")
    urllib.request.urlretrieve(MODEL_URL, zip_path)
    print("Extracting model...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(models_root)
    zip_path.unlink(missing_ok=True)
    print(f"Model ready at {target_dir}")
    return target_dir


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1] / "data" / "models"
    ensure_vosk_model(root)
