
from pathlib import Path
import pickle

import pandas as pd
from implicit.als import AlternatingLeastSquares

from src.data.prepare_data import load_fold, create_interaction_matrix


DATA_DIR = Path("data/raw")
MODEL_DIR = Path("models/als")

MOVIE_COLUMNS = [
    "movie_id", "title", "release_date", "video_release_date",
    "imdb_url", "unknown", "action", "adventure", "animation",
    "children", "comedy", "crime", "documentary", "drama",
    "fantasy", "film_noir", "horror", "musical", "mystery",
    "romance", "sci_fi", "thriller", "war", "western"
]


def load_movie_metadata():
    """Load movie titles and genres from MovieLens."""

    movies = pd.read_csv(
        DATA_DIR / "u.item",
        sep="|",
        names=MOVIE_COLUMNS,
        encoding="latin-1"
    )

    genre_columns = MOVIE_COLUMNS[5:]

    movies["genres"] = movies.apply(
        lambda row: ", ".join(
            genre.replace("_", " ").title()
            for genre in genre_columns
            if row[genre] == 1
        ),
        axis=1
    )

    return movies[["movie_id", "title", "genres"]]


def get_model_path(fold, factors, regularization, iterations):
    """Build the model filename for a given ALS configuration."""

    filename = (
        f"als_fold{fold}_f{factors}"
        f"_reg{regularization}_iter{iterations}.pkl"
    )

    return MODEL_DIR / filename


def save_als_model(
    model,
    user_item_matrix,
    user_map,
    item_map,
    train_data,
    fold,
    factors,
    regularization,
    iterations
):
    """Save the trained model and supporting data."""

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_path = get_model_path(
        fold, factors, regularization, iterations
    )

    model_data = {
        "model": model,
        "user_item_matrix": user_item_matrix,
        "user_map": user_map,
        "item_map": item_map,
        "train_data": train_data,
        "fold": fold,
        "factors": factors,
        "regularization": regularization,
        "iterations": iterations
    }

    with open(model_path, "wb") as file:
        pickle.dump(model_data, file)

    print(f"Model saved to: {model_path}")

    return model_path


def load_als_model(model_path):
    """Load the trained model and supporting data."""

    with open(model_path, "rb") as file:
        model_data = pickle.load(file)

    return (
        model_data["model"],
        model_data["user_item_matrix"],
        model_data["user_map"],
        model_data["item_map"],
        model_data["train_data"]
    )


def train_als(
    fold=1,
    factors=50,
    regularization=0.01,
    iterations=20,
    force_retrain=False
):
    """Load an existing ALS model or train a new one."""

    model_path = get_model_path(
        fold, factors, regularization, iterations
    )

    if model_path.exists() and not force_retrain:
        print(f"Loading existing model: {model_path}")

        (
            model,
            user_item_matrix,
            user_map,
            item_map,
            train_data
        ) = load_als_model(model_path)

        _, test = load_fold(fold=fold)

        return (
            model,
            user_item_matrix,
            user_map,
            item_map,
            train_data,
            test
        )

    print("Training ALS model...")

    train, test = load_fold(fold=fold)

    user_item_matrix, user_map, item_map = (
        create_interaction_matrix(train)
    )

    model = AlternatingLeastSquares(
        factors=factors,
        regularization=regularization,
        iterations=iterations,
        random_state=42
    )

    model.fit(user_item_matrix)

    save_als_model(
        model=model,
        user_item_matrix=user_item_matrix,
        user_map=user_map,
        item_map=item_map,
        train_data=train,
        fold=fold,
        factors=factors,
        regularization=regularization,
        iterations=iterations
    )

    return (
        model,
        user_item_matrix,
        user_map,
        item_map,
        train,
        test
    )


def recommend_movies(
    model,
    user_item_matrix,
    user_map,
    item_map,
    user_id,
    train_data,
    number_of_recommendations=10
):
    """Generate recommendations while excluding previously rated movies."""

    if user_id not in user_map:
        raise ValueError(
            f"User {user_id} does not exist in the training data."
        )

    user_index = user_map[user_id]

    previously_rated_items = set(
        train_data.loc[
            train_data["user_id"] == user_id,
            "item_id"
        ].tolist()
    )

    recommendations, scores = model.recommend(
        userid=user_index,
        user_items=user_item_matrix[user_index],
        N=len(item_map),
        filter_already_liked_items=False
    )

    index_to_item = {
        index: item_id
        for item_id, index in item_map.items()
    }

    filtered_recommendations = []

    for item_index, score in zip(recommendations, scores):
        movie_id = index_to_item[int(item_index)]

        if movie_id not in previously_rated_items:
            filtered_recommendations.append(
                (movie_id, float(score))
            )

        if len(filtered_recommendations) == number_of_recommendations:
            break

    return filtered_recommendations


if __name__ == "__main__":
    (
        model,
        user_item_matrix,
        user_map,
        item_map,
        train,
        test
    ) = train_als(
        fold=1,
        factors=20,
        regularization=0.1,
        iterations=40
    )

    print("\nModel ready.")
    print("User-item matrix:", user_item_matrix.shape)
    print("User factors:", model.user_factors.shape)
    print("Item factors:", model.item_factors.shape)

    movies = load_movie_metadata().set_index("movie_id")

    user_id = 196

    recommendations = recommend_movies(
        model=model,
        user_item_matrix=user_item_matrix,
        user_map=user_map,
        item_map=item_map,
        user_id=user_id,
        train_data=train,
        number_of_recommendations=10
    )

    print(f"\nRecommendations for user {user_id}:\n")

    for rank, (movie_id, score) in enumerate(recommendations, start=1):
        if movie_id in movies.index:
            title = movies.loc[movie_id, "title"]
            genres = movies.loc[movie_id, "genres"]
        else:
            title = "Unknown title"
            genres = "Unknown genres"

        print(f"{rank}. {title}")
        print(f"   Movie ID: {movie_id}")
        print(f"   Genres: {genres}")
        print(f"   ALS score: {score:.4f}\n")

