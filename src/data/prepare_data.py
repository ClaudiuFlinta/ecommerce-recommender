
from pathlib import Path

import pandas as pd
from scipy.sparse import coo_matrix

# Dataset directory
DATA_DIR = Path("data/raw")

# Dataset columns
COLUMNS = ["user_id", "item_id", "rating", "timestamp"]

# Positive interaction threshold
POSITIVE_RATING_THRESHOLD = 4


def load_fold(fold=1):
    """Load one predefined MovieLens training/test split."""

    train = pd.read_csv(
        DATA_DIR / f"u{fold}.base",
        sep="\t",
        names=COLUMNS
    )

    test = pd.read_csv(
        DATA_DIR / f"u{fold}.test",
        sep="\t",
        names=COLUMNS
    )

    return train, test


def create_interaction_matrix(train):
    """Create a user-item sparse matrix from positive ratings."""

    positive_interactions = train[
        train["rating"] >= POSITIVE_RATING_THRESHOLD
    ].copy()

    # Map original IDs to zero-based matrix indices
    user_ids = sorted(train["user_id"].unique())
    item_ids = sorted(train["item_id"].unique())

    user_to_index = {
        user_id: index for index, user_id in enumerate(user_ids)
    }

    item_to_index = {
        item_id: index for index, item_id in enumerate(item_ids)
    }

    rows = positive_interactions["user_id"].map(user_to_index)
    cols = positive_interactions["item_id"].map(item_to_index)

    matrix = coo_matrix(
        (
            positive_interactions["rating"].astype(float),
            (rows, cols)
        ),
        shape=(len(user_ids), len(item_ids))
    ).tocsr()

    return matrix, user_to_index, item_to_index


if __name__ == "__main__":
    train, test = load_fold(fold=1)

    matrix, user_map, item_map = create_interaction_matrix(train)

    print("===== DATA PREPARATION =====")
    print(f"Training ratings: {len(train)}")
    print(f"Test ratings: {len(test)}")
    print(f"Positive training interactions: {(train['rating'] >= 4).sum()}")
    print(f"Users in matrix: {matrix.shape[0]}")
    print(f"Movies in matrix: {matrix.shape[1]}")
    print(f"Non-zero interactions: {matrix.nnz}")
    print(f"Matrix shape: {matrix.shape}")

