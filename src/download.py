"""Fetch model/data files from HuggingFace when they are missing locally."""
import os
from pathlib import Path

REPO_ID = "Tush2602/cinemate-v2"
ROOT = Path(__file__).resolve().parent.parent
LFS_HEADER = b"version https://git-lfs.github.com/spec"

REQUIRED_FILES = [
    "models/two_tower_best.pt",
    "data/processed/content_embeddings.pt",
    "data/processed/user_positive_sets.pkl",
    "data/processed/dataset_constants.pkl",
    "data/processed/movies_clean.parquet",
    "data/processed/popularity_lookup.npy",
    "data/processed/encoders/idx2movie.pkl",
    "data/processed/encoders/movie2idx.pkl",
]

# The API still starts without these
OPTIONAL_FILES = [
    "data/processed/low_rated.npz",
    "data/processed/posters.db",
    "app/no_photo.png",
] + [f"data/processed/plots/{name}.png" for name in (
    "01_rating_distribution", "02_ratings_per_user", "03_ratings_per_movie",
    "04_ratings_over_time", "05_genre_distribution", "06_top_tags",
    "07_avg_rating_genre", "08_ncf_training_loss", "08_training_loss",
    "09_model_comparison", "09_ncf_comparison", "10_ab_test_results",
    "12_popularity_bias", "13_genre_bias", "14_personalisation",
    "15_genre_diversity", "_model_comparison",
)]


def is_available(path: Path) -> bool:
    """True if the file exists and is real data, not a Git LFS pointer."""
    if not path.exists():
        return False
    with open(path, "rb") as f:
        return f.read(len(LFS_HEADER)) != LFS_HEADER


def download_large_files():
    missing = [f for f in REQUIRED_FILES + OPTIONAL_FILES if not is_available(ROOT / f)]
    if not missing:
        return

    from huggingface_hub import hf_hub_download

    token = os.getenv("HF_TOKEN") or None
    for name in missing:
        print(f"Downloading {name}...")
        try:
            hf_hub_download(repo_id=REPO_ID, filename=name, local_dir=str(ROOT),
                            repo_type="model", token=token)
        except Exception as e:
            if name in REQUIRED_FILES:
                raise RuntimeError(f"Could not download required file {name}: {e}") from e
            print(f"[WARN] Skipping optional file {name}: {e}")


if __name__ == "__main__":
    download_large_files()
