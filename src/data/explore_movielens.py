
from pathlib import Path
import pandas as pd

# Project paths
DATA_DIR = Path("data/raw")

# Load ratings
ratings = pd.read_csv(
    DATA_DIR / "u.data",
    sep="\t",
    names=["user_id", "item_id", "rating", "timestamp"]
)

# Load movie information
movie_columns = [
    "movie_id", "title", "release_date", "video_release_date", "imdb_url",
    "unknown", "action", "adventure", "animation", "children",
    "comedy", "crime", "documentary", "drama", "fantasy",
    "film_noir", "horror", "musical", "mystery", "romance",
    "sci_fi", "thriller", "war", "western"
]

movies = pd.read_csv(
    DATA_DIR / "u.item",
    sep="|",
    names=movie_columns,
    encoding="latin-1"
)

# Display dataset information
print("===== MOVIELENS 100K EXPLORATION =====")

print("\nRatings shape:")
print(ratings.shape)

print("\nMovies shape:")
print(movies.shape)

print("\nUnique users:")
print(ratings["user_id"].nunique())

print("\nUnique rated movies:")
print(ratings["item_id"].nunique())

print("\nRating distribution:")
print(ratings["rating"].value_counts().sort_index())

print("\nMissing values in ratings:")
print(ratings.isnull().sum())

print("\nMissing values in movies:")
print(movies.isnull().sum())

print("\nRating statistics:")
print(ratings["rating"].describe())

print("\nFirst five ratings:")
print(ratings.head())

print("\nFirst five movies:")
print(movies[["movie_id", "title"]].head())


# User activity analysis
user_activity = ratings.groupby("user_id")["rating"].count()

print("\n===== USER ACTIVITY =====")
print(user_activity.describe())

# Movie popularity analysis
movie_popularity = ratings.groupby("item_id")["rating"].count()

print("\n===== MOVIE POPULARITY =====")
print(movie_popularity.describe())

# Most rated movies
top_movies = (
    ratings.groupby("item_id")
    .size()
    .sort_values(ascending=False)
    .head(10)
    .reset_index(name="rating_count")
    .merge(movies[["movie_id", "title"]], left_on="item_id", right_on="movie_id")
)

print("\n===== TOP 10 MOST RATED MOVIES =====")
print(top_movies[["title", "rating_count"]].to_string(index=False))

# User-item matrix sparsity
total_possible_ratings = len(user_activity) * len(movies)
actual_ratings = len(ratings)

sparsity = 1 - (actual_ratings / total_possible_ratings)

print("\n===== MATRIX SPARSITY =====")
print(f"Possible user-movie interactions: {total_possible_ratings}")
print(f"Actual ratings: {actual_ratings}")
print(f"Sparsity: {sparsity:.2%}")
print(f"Density: {1 - sparsity:.2%}")

# Verify predefined train/test splits

print("\n===== PREDEFINED CROSS-VALIDATION FOLDS =====")

for fold in range(1, 6):
    train = pd.read_csv(
        DATA_DIR / f"u{fold}.base",
        sep="\t",
        names=["user_id", "item_id", "rating", "timestamp"]
    )

    test = pd.read_csv(
        DATA_DIR / f"u{fold}.test",
        sep="\t",
        names=["user_id", "item_id", "rating", "timestamp"]
    )

    total = len(train) + len(test)

    print(f"\nFold {fold}")
    print(f"Training ratings: {len(train)} ({len(train) / total:.1%})")
    print(f"Test ratings: {len(test)} ({len(test) / total:.1%})")
    print(f"Users in training: {train['user_id'].nunique()}")
    print(f"Users in test: {test['user_id'].nunique()}")
