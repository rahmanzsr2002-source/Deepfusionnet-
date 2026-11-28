import hashlib
from pathlib import Path
from urllib.request import urlretrieve


PROJECT_DIR = Path(__file__).resolve().parent
CHECKPOINT = PROJECT_DIR / "checkpoints" / "hybrid_finetuned_v2.pt"
CHECKPOINT_URL = (
    "https://media.githubusercontent.com/media/rahmanzsr2002-source/"
    "Deepfusionnet-/f954eb0a0ce1470247ce8b562e343f423e3b12e6/"
    "checkpoints/hybrid_finetuned_v2.pt"
)
EXPECTED_SHA256 = "8d9ff4d83d453b68ea129a0278da57d89cd52d23a04e8d6255c0efefdfec2649"


def main() -> None:
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(CHECKPOINT_URL, CHECKPOINT)

    with CHECKPOINT.open("rb") as checkpoint_file:
        actual_sha256 = hashlib.file_digest(checkpoint_file, "sha256").hexdigest()

    if actual_sha256 != EXPECTED_SHA256:
        raise RuntimeError(f"Checkpoint SHA256 mismatch: {actual_sha256}")

    print(f"Verified Railway checkpoint: {CHECKPOINT}")


if __name__ == "__main__":
    main()
