"""Build data/processed/low_rated.npz from train.parquet.

user_positive_sets.pkl only holds films rated >= 3.5. This file holds the rest,
so films a user has already rated poorly are not recommended to them.

Layout: user u's films are movies[offsets[u]:offsets[u + 1]].
"""
import os
import pickle

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
LOW_RATED_PATH = os.path.join(PROCESSED_DATA_DIR, "low_rated.npz")


def build_low_rated(positive_threshold=3.5):
    with open(os.path.join(PROCESSED_DATA_DIR, "dataset_constants.pkl"), "rb") as f:
        num_users = pickle.load(f)["NUM_USERS"]

    train = pd.read_parquet(os.path.join(PROCESSED_DATA_DIR, "train.parquet"),
                            columns=["user_idx", "movie_idx", "rating"])
    low = train[train["rating"] < positive_threshold].sort_values("user_idx", kind="stable")

    counts = np.bincount(low["user_idx"].to_numpy(), minlength=num_users)
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    np.savez_compressed(LOW_RATED_PATH, offsets=offsets,
                        movies=low["movie_idx"].to_numpy().astype(np.int32))
    print(f"Saved {len(low):,} low ratings to {LOW_RATED_PATH}")


if __name__ == "__main__":
    build_low_rated()
