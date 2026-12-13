# 03 — MovieLens 100K Dataset Investigation and Exploratory Data Analysis

## 3.1 Purpose

This chapter investigates the MovieLens 100K dataset before and during implementation of the recommendation model.

The analysis covers:

- Dataset structure and scale.
- Rating distribution.
- User and movie activity.
- Missing metadata.
- User-item matrix sparsity.
- Predefined training and test partitions.
- Implications for implicit-feedback ALS and evaluation.

The findings are used to establish the data preparation and evaluation decisions.

## 3.2 Dataset Source and Files

The project uses the MovieLens 100K dataset distributed by GroupLens.

The dataset contains 100,000 ratings collected from 943 users on 1,682 movies. Ratings use an integer scale from 1 to 5.

The raw files are stored in `data/raw/`.

Important files include:

| File | Contents |
|---|---|
| `u.data` | User ID, movie ID, rating, timestamp |
| `u.item` | Movie ID, title, release information, IMDb URL, genre indicators |
| `u.user` | User demographic information |
| `u.genre` | Genre names and identifiers |
| `u.info` | Dataset dimensions |
| `u1.base`–`u5.base` | Training partitions |
| `u1.test`–`u5.test` | Corresponding test partitions |
| `ua.base`, `ua.test`, `ub.base`, `ub.test` | Alternative predefined partitions |

The original files are preserved in `data/raw/`. Data processing is performed on data loaded into memory or on derived data rather than modifying the original files.

## 3.3 Dataset Structure

### 3.3.1 Ratings

The `u.data` file contains four tab-separated fields and does not include a header row:

| Field | Description |
|---|---|
| `user_id` | User identifier |
| `item_id` | Movie identifier |
| `rating` | Explicit rating from 1 to 5 |
| `timestamp` | Time at which the rating was recorded |

The data is loaded using pandas with explicitly supplied column names.

### 3.3.2 Movie Metadata

The `u.item` file uses the pipe (`|`) character as a separator and contains 24 columns:

- Movie ID.
- Movie title.
- Release date.
- Video release date.
- IMDb URL.
- Nineteen binary genre indicators.

The file is read using the `latin-1` encoding to handle the character set used by the source data.

The genre columns include categories such as Action, Adventure, Animation, Children's, Comedy, Crime, Documentary, Drama, Fantasy, Film-Noir, Horror, Musical, Mystery, Romance, Sci-Fi, Thriller, War, and Western, together with the `unknown` indicator.

## 3.4 Dataset Dimensions

The dataset dimensions reported by the supplied dataset information and confirmed during exploration are:

| Measure | Count |
|---|---:|
| Users | 943 |
| Movies | 1,682 |
| Ratings | 100,000 |

The average number of ratings per user is approximately 106.04.

The average number of ratings per movie is approximately 59.45.

These averages hide substantial differences in activity between users and movies, which are examined below.

## 3.5 Rating Distribution

The distribution of explicit ratings is:

| Rating | Number of ratings | Percentage |
|---:|---:|---:|
| 1 | 6,110 | 6.11% |
| 2 | 11,370 | 11.37% |
| 3 | 27,145 | 27.15% |
| 4 | 34,174 | 34.17% |
| 5 | 21,201 | 21.20% |
| **Total** | **100,000** | **100.00%** |

Summary statistics:

| Statistic | Rating |
|---|---:|
| Mean | 3.52986 |
| Standard deviation | 1.125674 |
| Minimum | 1 |
| Median | 4 |
| Maximum | 5 |

Ratings of 4 are the most frequent, followed by ratings of 5. Ratings of 1 are the least frequent.

The mean rating is approximately 3.53, indicating that the dataset contains a relatively positive overall rating tendency.

## 3.6 User Activity

The number of ratings per user has the following descriptive statistics:

| Statistic | Ratings per user |
|---|---:|
| Count | 943 |
| Mean | 106.0445 |
| Standard deviation | 100.9317 |
| Minimum | 20 |
| 25th percentile | 33 |
| Median | 65 |
| 75th percentile | 148 |
| Maximum | 737 |

The distribution is uneven. Some users have rated substantially more movies than others.

The minimum of 20 ratings per user is an important property of MovieLens 100K. It means the dataset does not contain users with zero historical ratings in its original evaluation population.

This limitation is relevant to the later cold-start investigation: users with no ratings must be simulated or evaluated through a separate experimental setup rather than treated as naturally occurring users in the standard dataset.

## 3.7 Movie Activity

The number of ratings per movie has the following descriptive statistics:

| Statistic | Ratings per movie |
|---|---:|
| Count | 1,682 |
| Mean | 59.453 |
| Standard deviation | 80.3838 |
| Minimum | 1 |
| Median | 27 |
| 75th percentile | 80 |
| Maximum | 583 |

The most frequently rated movies include:

| Movie | Number of ratings |
|---|---:|
| Star Wars (1977) | 583 |
| Contact (1997) | 509 |
| Fargo (1996) | 508 |
| Return of the Jedi (1983) | 507 |
| Liar Liar (1997) | 485 |
| English Patient, The (1996) | 481 |
| Scream (1996) | 478 |
| Toy Story (1995) | 452 |
| Air Force One (1997) | 431 |
| Independence Day (ID4) (1996) | 429 |

The popularity distribution is uneven. A relatively small group of movies receives many ratings, while many movies receive considerably fewer ratings.

This is a common characteristic of recommendation datasets and can influence the ranking performance of collaborative filtering models.

## 3.8 Missing Values

The inspection of the rating and movie metadata files found:

### Ratings (`u.data`)

No missing values were found in the four rating fields.

### Movie metadata (`u.item`)

The following missing values were identified:

| Field | Missing values |
|---|---:|
| `release_date` | 1 |
| `video_release_date` | 1,682 |
| `imdb_url` | 3 |

The missing video release dates are present for all movies in this dataset version. They are not required by the current ALS model.

Movie titles and genre indicators provide the main descriptive movie information intended for later use by the LLM component.

Missing metadata should not be replaced with invented information.

## 3.9 User-Item Matrix Sparsity

A complete user-item matrix would contain one entry for every possible user-movie pair.

The number of possible entries is:

\[
943 \times 1682 = 1,586,126
\]

The dataset contains 100,000 observed ratings.

Therefore:

- Observed density: approximately 6.30%.
- Sparsity: approximately 93.70%.

The matrix is highly sparse: most users have not rated most movies.

Sparse matrix representations are therefore appropriate for the ALS implementation. The project uses SciPy sparse matrices rather than constructing a dense matrix.

## 3.10 Predefined Training and Test Folds

MovieLens 100K provides five predefined folds:

- `u1.base` and `u1.test`
- `u2.base` and `u2.test`
- `u3.base` and `u3.test`
- `u4.base` and `u4.test`
- `u5.base` and `u5.test`

Each fold contains:

| Partition | Ratings |
|---|---:|
| Training (`.base`) | 80,000 |
| Test (`.test`) | 20,000 |
| Total | 100,000 |

The five test partitions are disjoint and collectively cover the 100,000 ratings.

The folds are used as a five-fold evaluation procedure. They should not be interpreted as chronological splits. Although `u.data` contains timestamps, the predefined `u1`–`u5` partitions are not assumed to represent a time-ordered evaluation.

### 3.10.1 User Coverage per Fold

The number of users with ratings in each test partition differs:

| Fold | Training ratings | Test ratings | Users in training | Users in test |
|---:|---:|---:|---:|---:|
| 1 | 80,000 | 20,000 | 943 | 459 |
| 2 | 80,000 | 20,000 | 943 | 653 |
| 3 | 80,000 | 20,000 | 943 | 869 |
| 4 | 80,000 | 20,000 | 943 | 923 |
| 5 | 80,000 | 20,000 | 943 | 927 |

All 943 users are represented in every training partition. Only users with ratings in the corresponding test partition are evaluated in that fold.

A user can appear in more than one test fold. Therefore, the total number of user-fold evaluation cases is not the number of unique users.

## 3.11 Data Preparation Decisions

The current data preparation implementation uses the following decisions.

### 3.11.1 Positive Interaction Threshold

The original dataset contains explicit ratings from 1 to 5. The ALS implementation uses an implicit-feedback formulation.

A rating threshold of 4 is used:

\[
positive(u,i) =
\begin{cases}
1, & rating(u,i) \geq 4\\
0, & rating(u,i) < 4
\end{cases}
\]

In the current implementation, ratings of 4 and 5 are retained as positive interaction values in the sparse matrix. Ratings of 1, 2, and 3 are not included as positive interactions.

Consequently, a missing entry in the ALS interaction matrix does not distinguish between a movie that was never rated and a movie that received a rating below the positive threshold.

The original training data is preserved separately. It is used to prevent movies already rated by a user, including movies rated below 4, from being recommended again.

The threshold is an experimental design choice. It defines what counts as a positive preference for the purpose of this implicit-feedback model.

### 3.11.2 User and Movie Index Mappings

The original user and movie identifiers are not assumed to be contiguous matrix indices.

The preparation script creates mappings from original IDs to zero-based matrix indices:

- `user_to_index`
- `item_to_index`

These mappings are required to construct the sparse matrix and to translate between model indices and original dataset identifiers.

The movie mapping is based on movie IDs present in the training partition. It defines the movie catalogue available to the model in that fold.

### 3.11.3 Sparse Matrix Construction

The positive interactions are represented using a SciPy COO matrix and then converted to CSR format.

The matrix dimensions are determined by the number of distinct users and movies in the training partition.

The sparse representation avoids allocating memory for all user-movie combinations, most of which have no positive interaction.

### 3.11.4 Separation of Training and Test Data

For each fold:

- The `.base` file is used to construct the interaction matrix and train ALS.
- The `.test` file is used only for evaluation.
- Test ratings are not used to train ALS.
- Test ratings are not used to construct the user preference profile.
- Previously rated movies are identified using the training history only.

This separation prevents test information from leaking into model training.

## 3.12 Implications for Recommendation and Evaluation

The dataset characteristics have several implications.

1. **High sparsity:** The user-item matrix is approximately 93.70% sparse, making sparse matrix operations appropriate.
2. **Uneven user activity:** Users have different amounts of training history, which can affect recommendation quality.
3. **Uneven movie popularity:** Popular movies have many more ratings than less popular movies.
4. **No natural zero-history users:** The dataset's users have at least 20 ratings overall, so cold-start users require a separate experiment.
5. **Explicit source ratings, implicit ALS input:** The original ratings are transformed into positive interactions for model training, while the original test ratings define relevance.
6. **Available movie metadata:** Titles and genres can support the later LLM component, but generated explanations must remain grounded in these fields.
7. **Predefined rather than temporal folds:** The evaluation uses the supplied five-fold partitions and does not claim to measure future-only recommendation performance.

## 3.13 Dataset Terms and Citation

The MovieLens dataset is provided by GroupLens. The project should acknowledge the dataset and cite the associated publication:

Harper, F. M., & Konstan, J. A. (2015). The MovieLens Datasets: History and Context. *ACM Transactions on Interactive Intelligent Systems*, 5(4), Article 19.

DOI: https://doi.org/10.1145/2827872

The dataset is made available for research use subject to its terms. The project should not imply endorsement by GroupLens. Commercial or revenue-generating use may require additional permission, and redistribution of the dataset should not be assumed to be permitted.

## 3.14 Conclusion

MovieLens 100K contains 100,000 ratings from 943 users on 1,682 movies. The user-item matrix is highly sparse, with approximately 93.70% of possible entries unobserved.

The dataset provides five predefined 80/20 folds, allowing the classical ALS model to be trained and evaluated five times using consistent partitions.

The project treats ratings of 4 and 5 as positive implicit interactions for ALS training, while preserving the original ratings for evaluation. This distinction allows the model to learn from positive feedback while evaluation relevance remains defined from the original test ratings.

The findings support the use of sparse matrix operations, a positive-interaction threshold, strict separation of training and test data, and five-fold evaluation.
