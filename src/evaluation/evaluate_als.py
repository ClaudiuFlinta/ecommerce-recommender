
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.train_als import train_als, recommend_movies


K = 10
FOLDS = [1, 2, 3, 4, 5]

FACTORS = 20
REGULARIZATION = 0.1
ITERATIONS = 40

RESULTS_DIR = Path("results/als")


def precision_at_k(recommended_items, relevant_items, k=10):
    """Calculate Precision@K using a fixed denominator of K."""

    if k <= 0:
        raise ValueError("k must be greater than 0")

    recommended = recommended_items[:k]
    hits = len(set(recommended) & set(relevant_items))

    return hits / k


def recall_at_k(recommended_items, relevant_items, k=10):
    """Calculate Recall@K."""

    if k <= 0:
        raise ValueError("k must be greater than 0")

    if not relevant_items:
        return 0.0

    recommended = recommended_items[:k]
    hits = len(set(recommended) & set(relevant_items))

    return hits / len(relevant_items)


def ndcg_at_k(recommended_items, relevant_items, k=10):
    """Calculate NDCG@K using binary relevance."""

    if k <= 0:
        raise ValueError("k must be greater than 0")

    recommended = recommended_items[:k]

    relevance = np.array([
        1 if item in relevant_items else 0
        for item in recommended
    ])

    discounts = np.log2(np.arange(2, len(relevance) + 2))
    dcg = np.sum(relevance / discounts)

    ideal_length = min(len(relevant_items), k)

    if ideal_length == 0:
        return 0.0

    ideal_relevance = np.ones(ideal_length)
    ideal_discounts = np.log2(
        np.arange(2, ideal_length + 2)
    )

    idcg = np.sum(ideal_relevance / ideal_discounts)

    return float(dcg / idcg)


def evaluate_user(recommended_items, relevant_items, k=10):
    """Calculate Precision@K, Recall@K, and NDCG@K."""

    return {
        f"precision@{k}": precision_at_k(
            recommended_items, relevant_items, k
        ),
        f"recall@{k}": recall_at_k(
            recommended_items, relevant_items, k
        ),
        f"ndcg@{k}": ndcg_at_k(
            recommended_items, relevant_items, k
        )
    }


def evaluate_single_user(
    user_id,
    recommendations,
    test_data,
    item_map,
    k=10
):
    """Evaluate a user using end-to-end and conditional metrics."""

    user_test = test_data[
        (test_data["user_id"] == user_id) &
        (test_data["rating"] >= 4)
    ]

    relevant_items = set(user_test["item_id"].tolist())
    available_items = set(item_map.keys())
    available_relevant = relevant_items & available_items

    recommended_items = [
        movie_id for movie_id, score in recommendations
    ]

    end_to_end_metrics = evaluate_user(
        recommended_items,
        relevant_items,
        k
    )

    conditional_metrics = evaluate_user(
        recommended_items,
        available_relevant,
        k
    )

    catalog_coverage = (
        len(available_relevant) / len(relevant_items)
        if relevant_items else 0.0
    )

    return {
        "user_id": user_id,
        "has_relevant_test_items": len(relevant_items) > 0,

        f"e2e_precision@{k}": end_to_end_metrics[f"precision@{k}"],
        f"e2e_recall@{k}": end_to_end_metrics[f"recall@{k}"],
        f"e2e_ndcg@{k}": end_to_end_metrics[f"ndcg@{k}"],

        f"conditional_precision@{k}": conditional_metrics[f"precision@{k}"],
        f"conditional_recall@{k}": conditional_metrics[f"recall@{k}"],
        f"conditional_ndcg@{k}": conditional_metrics[f"ndcg@{k}"],

        "relevant_test_items": len(relevant_items),
        "available_relevant_items": len(available_relevant),
        "unavailable_relevant_items": (
            len(relevant_items) - len(available_relevant)
        ),
        "catalog_coverage": catalog_coverage
    }


def evaluate_fold(fold):
    """Train and evaluate ALS on one predefined fold."""

    print(f"\n===== EVALUATING FOLD {fold} =====")

    (
        model,
        user_item_matrix,
        user_map,
        item_map,
        train_data,
        test_data
    ) = train_als(
        fold=fold,
        factors=FACTORS,
        regularization=REGULARIZATION,
        iterations=ITERATIONS,
        force_retrain=True
    )

    user_ids = sorted(test_data["user_id"].unique())
    user_results = []

    for position, user_id in enumerate(user_ids, start=1):
        recommendations = recommend_movies(
            model=model,
            user_item_matrix=user_item_matrix,
            user_map=user_map,
            item_map=item_map,
            user_id=user_id,
            train_data=train_data,
            number_of_recommendations=K
        )

        results = evaluate_single_user(
            user_id=user_id,
            recommendations=recommendations,
            test_data=test_data,
            item_map=item_map,
            k=K
        )

        results["fold"] = fold
        user_results.append(results)

        if position % 100 == 0:
            print(f"Evaluated {position}/{len(user_ids)} users")

    results_df = pd.DataFrame(user_results)

    eligible_users = results_df[
        results_df["has_relevant_test_items"]
    ]

    fold_summary = {
        "fold": fold,
        "evaluated_users": len(results_df),
        "users_with_relevant_items": len(eligible_users),
        "users_without_relevant_items": (
            len(results_df) - len(eligible_users)
        ),
        "mean_catalog_coverage": (
            eligible_users["catalog_coverage"].mean()
            if len(eligible_users) else 0.0
        )
    }

    metric_columns = [
        f"e2e_precision@{K}",
        f"e2e_recall@{K}",
        f"e2e_ndcg@{K}",
        f"conditional_precision@{K}",
        f"conditional_recall@{K}",
        f"conditional_ndcg@{K}"
    ]

    for metric in metric_columns:
        fold_summary[metric] = (
            eligible_users[metric].mean()
            if len(eligible_users) else 0.0
        )

    print(f"\nFold {fold} results:")

    for key, value in fold_summary.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    return results_df, fold_summary


def main():
    """Evaluate ALS across all five predefined folds."""

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    all_user_results = []
    fold_summaries = []

    for fold in FOLDS:
        user_results, fold_summary = evaluate_fold(fold)

        all_user_results.append(user_results)
        fold_summaries.append(fold_summary)

        pd.concat(
            all_user_results,
            ignore_index=True
        ).to_csv(
            RESULTS_DIR / "final_als_per_user.csv",
            index=False
        )

        pd.DataFrame(fold_summaries).to_csv(
            RESULTS_DIR / "final_als_fold_summary.csv",
            index=False
        )

    fold_summary_df = pd.DataFrame(fold_summaries)

    metric_columns = [
        f"e2e_precision@{K}",
        f"e2e_recall@{K}",
        f"e2e_ndcg@{K}",
        f"conditional_precision@{K}",
        f"conditional_recall@{K}",
        f"conditional_ndcg@{K}",
        "mean_catalog_coverage"
    ]

    overall_summary = {
        "folds": len(FOLDS),
        "evaluated_users_total": int(
            fold_summary_df["evaluated_users"].sum()
        ),
        "users_with_relevant_items": int(
            fold_summary_df["users_with_relevant_items"].sum()
        ),
        "users_without_relevant_items": int(
            fold_summary_df["users_without_relevant_items"].sum()
        )
    }

    for metric in metric_columns:
        overall_summary[metric] = fold_summary_df[metric].mean()

    summary_df = pd.DataFrame([overall_summary])

    summary_df.to_csv(
        RESULTS_DIR / "final_als_overall_summary.csv",
        index=False
    )

    print("\n===== FINAL ALS RESULTS =====")

    for key, value in overall_summary.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print("\nResults saved in:", RESULTS_DIR)


if __name__ == "__main__":
    main()

