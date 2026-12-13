
from itertools import product
from pathlib import Path
import json
import time

import pandas as pd
from implicit.als import AlternatingLeastSquares

from src.data.prepare_data import (
    DATA_DIR,
    COLUMNS,
    create_interaction_matrix
)
from src.evaluation.evaluate_als import evaluate_single_user


# Directories
RESULTS_DIR = Path("results/als")

# Reproducibility
RANDOM_STATE = 42

# Internal validation split
VALIDATION_FRACTION = 0.20

# Evaluation
K = 10

# Hyperparameter search space
FACTORS_VALUES = [20, 50, 100]
REGULARIZATION_VALUES = [0.01, 0.05, 0.1]
ITERATIONS_VALUES = [20, 40]

FOLDS = [1, 2, 3, 4, 5]


def load_training_data(fold):
    """Load the original training portion of a fold."""

    return pd.read_csv(
        DATA_DIR / f"u{fold}.base",
        sep="\t",
        names=COLUMNS
    )


def split_train_validation(data):
    """Split each user's ratings into training and validation data."""

    train_parts = []
    validation_parts = []

    for user_id, user_data in data.groupby("user_id"):
        user_data = user_data.sample(
            frac=1,
            random_state=RANDOM_STATE
        )

        validation_size = max(
            1,
            int(len(user_data) * VALIDATION_FRACTION)
        )

        validation_parts.append(
            user_data.iloc[:validation_size]
        )

        train_parts.append(
            user_data.iloc[validation_size:]
        )

    train = pd.concat(
        train_parts
    ).reset_index(drop=True)

    validation = pd.concat(
        validation_parts
    ).reset_index(drop=True)

    return train, validation


def train_validation_model(
    train_data,
    factors,
    regularization,
    iterations
):
    """Train an ALS model on the internal training data."""

    matrix, user_map, item_map = create_interaction_matrix(
        train_data
    )

    model = AlternatingLeastSquares(
        factors=factors,
        regularization=regularization,
        iterations=iterations,
        random_state=RANDOM_STATE,
        num_threads=1
    )

    model.fit(matrix)

    return model, matrix, user_map, item_map


def evaluate_validation(
    model,
    matrix,
    user_map,
    item_map,
    validation_data
):
    """
    Evaluate ranking metrics and catalog coverage.

    Ranking metrics include users with at least one relevant
    validation movie available in the training catalog.

    Catalog coverage includes all users with at least one
    relevant validation movie.
    """

    user_results = []

    index_to_item = {
        index: item_id
        for item_id, index in item_map.items()
    }

    available_items = set(item_map.keys())

    total_relevant_items = 0
    total_available_relevant_items = 0
    users_with_relevant_items = 0

    for user_id in sorted(validation_data["user_id"].unique()):

        user_validation = validation_data[
            validation_data["user_id"] == user_id
        ]

        relevant_items = set(
            user_validation.loc[
                user_validation["rating"] >= 4,
                "item_id"
            ].tolist()
        )

        if not relevant_items:
            continue

        users_with_relevant_items += 1
        total_relevant_items += len(relevant_items)

        available_relevant_items = (
            relevant_items & available_items
        )

        total_available_relevant_items += len(
            available_relevant_items
        )

        if not available_relevant_items:
            continue

        if user_id not in user_map:
            continue

        user_index = user_map[user_id]

        recommendations, scores = model.recommend(
            userid=user_index,
            user_items=matrix[user_index],
            N=K,
            filter_already_liked_items=True
        )

        recommended_items = [
            (
                index_to_item[int(item_index)],
                float(score)
            )
            for item_index, score in zip(
                recommendations,
                scores
            )
        ]

        result = evaluate_single_user(
            user_id=user_id,
            recommendations=recommended_items,
            test_data=validation_data,
            item_map=item_map,
            k=K
        )

        user_results.append(result)

    if users_with_relevant_items == 0:
        raise ValueError(
            "No users with relevant movies found in validation data."
        )

    if not user_results:
        raise ValueError(
            "No eligible users found for ranking evaluation."
        )

    results_df = pd.DataFrame(user_results)

    catalog_coverage = (
        total_available_relevant_items / total_relevant_items
    )

    return {
        "precision@10": results_df["precision@10"].mean(),
        "recall@10": results_df["recall@10"].mean(),
        "ndcg@10": results_df["ndcg@10"].mean(),
        "catalog_coverage": catalog_coverage,
        "evaluated_users": len(results_df),
        "users_with_relevant_items": users_with_relevant_items,
        "relevant_validation_items": total_relevant_items,
        "available_relevant_items": total_available_relevant_items
    }


def save_fold_results(all_results):
    """Save completed experiments as an incremental checkpoint."""

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    results_path = RESULTS_DIR / "tuning_fold_results.csv"

    pd.DataFrame(all_results).to_csv(
        results_path,
        index=False
    )

    return results_path


def run_tuning():
    """Evaluate all hyperparameter configurations on five folds."""

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    configurations = list(
        product(
            FACTORS_VALUES,
            REGULARIZATION_VALUES,
            ITERATIONS_VALUES
        )
    )

    all_results = []

    print("===== ALS HYPERPARAMETER OPTIMIZATION =====")
    print(f"Configurations: {len(configurations)}")
    print(f"Folds: {len(FOLDS)}")
    print(
        f"Total model trainings: "
        f"{len(configurations) * len(FOLDS)}"
    )

    # Prepare the same internal split for every configuration.
    fold_splits = {}

    for fold in FOLDS:
        print(
            f"\nPreparing validation split for fold {fold}..."
        )

        original_train = load_training_data(fold)

        train_data, validation_data = split_train_validation(
            original_train
        )

        fold_splits[fold] = (
            train_data,
            validation_data
        )

        print(
            f"Training rows: {len(train_data)} | "
            f"Validation rows: {len(validation_data)}"
        )

    for config_number, (
        factors,
        regularization,
        iterations
    ) in enumerate(configurations, start=1):

        print("\n" + "=" * 60)

        print(
            f"Configuration {config_number}/{len(configurations)}"
        )

        print(
            f"Factors={factors}, "
            f"Regularization={regularization}, "
            f"Iterations={iterations}"
        )

        for fold in FOLDS:
            print(
                f"\nTraining and evaluating fold {fold}..."
            )

            train_data, validation_data = fold_splits[fold]

            start_time = time.time()

            model, matrix, user_map, item_map = (
                train_validation_model(
                    train_data=train_data,
                    factors=factors,
                    regularization=regularization,
                    iterations=iterations
                )
            )

            metrics = evaluate_validation(
                model=model,
                matrix=matrix,
                user_map=user_map,
                item_map=item_map,
                validation_data=validation_data
            )

            elapsed_time = time.time() - start_time

            result = {
                "factors": factors,
                "regularization": regularization,
                "iterations": iterations,
                "fold": fold,
                **metrics,
                "training_time_seconds": elapsed_time
            }

            all_results.append(result)

            # Save progress after every completed training.
            results_path = save_fold_results(all_results)

            print(
                f"NDCG@10: {metrics['ndcg@10']:.4f} | "
                f"Precision@10: {metrics['precision@10']:.4f} | "
                f"Recall@10: {metrics['recall@10']:.4f}"
            )

            print(
                f"Catalog coverage: "
                f"{metrics['catalog_coverage']:.2%}"
            )

            print(
                f"Evaluated users: "
                f"{metrics['evaluated_users']}/"
                f"{metrics['users_with_relevant_items']}"
            )

            print(
                f"Training and evaluation time: "
                f"{elapsed_time:.2f} seconds"
            )

            print(
                f"Progress saved to: {results_path}"
            )

    # Calculate mean and standard deviation across folds.
    results_df = pd.DataFrame(all_results)

    summary = (
        results_df
        .groupby(
            ["factors", "regularization", "iterations"]
        )
        .agg(
            ndcg_mean=("ndcg@10", "mean"),
            ndcg_std=("ndcg@10", "std"),
            precision_mean=("precision@10", "mean"),
            recall_mean=("recall@10", "mean"),
            coverage_mean=("catalog_coverage", "mean"),
            training_time_mean=("training_time_seconds", "mean")
        )
        .reset_index()
    )

    summary = summary.sort_values(
        by="ndcg_mean",
        ascending=False
    )

    summary_path = RESULTS_DIR / "tuning_summary.csv"

    summary.to_csv(
        summary_path,
        index=False
    )

    # Select the best configuration using mean NDCG@10.
    best_row = summary.iloc[0]

    best_config = {
        "factors": int(best_row["factors"]),
        "regularization": float(
            best_row["regularization"]
        ),
        "iterations": int(best_row["iterations"]),
        "selection_metric": "mean_ndcg@10",
        "validation_ndcg_mean": float(
            best_row["ndcg_mean"]
        ),
        "validation_ndcg_std": float(
            best_row["ndcg_std"]
        )
    }

    config_path = RESULTS_DIR / "best_config.json"

    with open(config_path, "w") as file:
        json.dump(
            best_config,
            file,
            indent=4
        )

    print("\n" + "=" * 60)
    print("===== OPTIMIZATION COMPLETED =====")

    print("\nBest configuration:")
    print(json.dumps(best_config, indent=4))

    print(
        f"\nFold results saved to: "
        f"{RESULTS_DIR / 'tuning_fold_results.csv'}"
    )
    print(f"Summary saved to: {summary_path}")
    print(f"Best configuration saved to: {config_path}")

    print("\nTop 5 configurations:")
    print(
        summary.head(5).to_string(index=False)
    )


if __name__ == "__main__":
    run_tuning()

