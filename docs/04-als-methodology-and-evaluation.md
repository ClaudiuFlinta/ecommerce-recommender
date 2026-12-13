# 04 — ALS Methodology, Hyperparameter Optimization, and Baseline Evaluation

## 4.1 Purpose

This chapter documents the implemented classical recommendation system based on Alternating Least Squares (ALS).

It describes:

- The distinction between explicit and implicit feedback.
- The conversion of MovieLens ratings into positive interactions.
- Sparse user-item matrix construction.
- ALS model configuration.
- Hyperparameter optimization.
- Five-fold evaluation.
- Ranking metrics.
- Final baseline results and their interpretation.

The LLM component is not yet implemented. The results in this chapter therefore represent the classical ALS baseline only.

## 4.2 Explicit and Implicit Feedback

MovieLens 100K contains explicit feedback: users directly assign ratings to movies on a scale from 1 to 5.

An explicit-feedback model attempts to learn from the numerical ratings themselves. Its objective is typically to estimate a user's rating for a movie.

An implicit-feedback model instead learns from observed positive signals. The absence of a positive interaction is not necessarily a negative preference: it may mean that the user has not interacted with the movie, or that the original rating did not meet the positive-interaction threshold.

The project uses the `implicit` Python library and its ALS implementation. Therefore, the original explicit ratings are transformed into positive implicit-feedback interactions before model training.

This is a deliberate modeling choice. The system is evaluated as a Top-N recommendation task rather than as a rating-prediction task.

## 4.3 Positive Interaction Definition

A rating threshold of 4 is used to identify positive interactions.

For a user \(u\) and movie \(i\):

\[
p_{ui} =
\begin{cases}
1, & r_{ui} \geq 4\\
0, & r_{ui} < 4
\end{cases}
\]

The implementation retains the original rating values of positive interactions in the sparse matrix. Thus, ratings of 4 and 5 are stored as positive interaction values rather than being converted to identical binary values.

Ratings of 1, 2, and 3 are omitted from the positive-interaction matrix.

This has two important consequences:

1. ALS learns from positive interactions only.
2. A zero or absent matrix entry does not mean that the user explicitly disliked the movie. It means that no positive interaction was supplied to ALS for that user-movie pair.

The original training data is also retained separately. It is used to filter out every movie already rated by the user, including movies rated 1, 2, or 3. This prevents the recommendation list from returning movies that the user has already rated.

The threshold and the use of ratings 4 and 5 as interaction values are experimental design decisions and should be considered when interpreting the results.

## 4.4 Sparse User-Item Matrix

For each fold, the training partition is loaded from the corresponding `uN.base` file.

The preparation script:

1. Loads the training ratings.
2. Selects rows with rating greater than or equal to 4.
3. Creates mappings from original user IDs and movie IDs to matrix indices.
4. Constructs a SciPy COO sparse matrix.
5. Converts the matrix to CSR format for model use.

The matrix dimensions are based on the users and movies present in the training partition.

The original IDs are preserved through the mappings:

- `user_to_index`
- `item_to_index`

These mappings are necessary because the original MovieLens identifiers are not used directly as zero-based matrix indices.

The matrix is sparse because most possible user-movie combinations have no positive interaction.

## 4.5 ALS Model

Alternating Least Squares factorizes the user-item interaction matrix into lower-dimensional latent representations.

The model learns:

- A latent factor vector for each user.
- A latent factor vector for each movie.

The user and movie representations are optimized alternately. Once trained, their latent representations are used to calculate recommendation scores.

The implementation uses:

`implicit.als.AlternatingLeastSquares`

The model is trained separately for each predefined fold.

### 4.5.1 Selected Hyperparameters

The selected configuration is:

| Parameter | Value |
|---|---:|
| `factors` | 20 |
| `regularization` | 0.1 |
| `iterations` | 40 |
| `random_state` | 42 |

Parameter interpretation:

- **Factors = 20:** Each user and movie is represented using 20 latent dimensions.
- **Regularization = 0.1:** Controls the strength of regularization to reduce overfitting.
- **Iterations = 40:** Number of alternating optimization iterations.
- **Random state = 42:** Provides a fixed random initialization for reproducibility.

The tuning procedure used a single computational thread for ALS training. The final training script uses the selected configuration. The OpenBLAS thread count was limited during the evaluation command to avoid unnecessary CPU oversubscription in the virtual machine.

## 4.6 Hyperparameter Optimization

### 4.6.1 Search Space

The following grid was investigated:

| Parameter | Values |
|---|---|
| Factors | 20, 50, 100 |
| Regularization | 0.01, 0.05, 0.1 |
| Iterations | 20, 40 |

The grid contains:

\[
3 \times 3 \times 2 = 18
\]

configurations.

Each configuration was evaluated across five folds, resulting in:

\[
18 \times 5 = 90
\]

ALS training runs.

### 4.6.2 Internal Validation

The predefined test partitions were not used for hyperparameter selection.

Instead, an internal validation split was created within each `.base` training partition. The validation procedure used a fixed random seed of 42.

This preserves the supplied `.test` files for the final evaluation and reduces the risk of selecting hyperparameters based on test-set performance.

### 4.6.3 Selection Metric

The primary selection metric was mean NDCG@10 across the validation folds.

NDCG@10 was selected because it evaluates both whether relevant movies are recommended and where they appear in the ranked list.

The best configuration was:

| Parameter | Selected value |
|---|---:|
| Factors | 20 |
| Regularization | 0.1 |
| Iterations | 40 |
| Mean validation NDCG@10 | 0.2029877 |
| Standard deviation | 0.0025449 |

The second-best configuration was factors = 20, regularization = 0.05, and iterations = 40, with mean NDCG@10 of approximately 0.202935.

The difference between the two leading configurations was approximately 0.000052. Their validation performance was therefore very similar.

The configuration with 20 factors, 0.1 regularization, and 40 iterations was selected because it achieved the highest mean validation NDCG@10 while retaining a relatively small latent representation.

The standard deviation across folds was approximately 0.0025, indicating relatively stable validation performance across the five partitions.

## 4.7 Recommendation Generation

For a user, the trained ALS model generates movie scores based on the learned latent representations.

The recommendation procedure requests candidate scores from the model and then filters out movies that the user has already rated in the training partition.

The filtering uses the complete training history, not only positive interactions. Therefore, movies rated 1, 2, or 3 are also excluded from the recommendation list.

The test partition is not used to determine which movies have already been rated.

The resulting ranked list contains previously unrated movies from the model's training catalogue.

## 4.8 Evaluation Protocol

### 4.8.1 Five-Fold Evaluation

The project uses the five predefined MovieLens partitions:

- `u1.base` / `u1.test`
- `u2.base` / `u2.test`
- `u3.base` / `u3.test`
- `u4.base` / `u4.test`
- `u5.base` / `u5.test`

For each fold:

1. The ALS model is trained using the `.base` partition.
2. User recommendations are generated using the trained model.
3. Recommendations are compared with the corresponding `.test` partition.
4. Per-user ranking metrics are calculated.
5. The fold-level metrics are calculated by averaging eligible user results.

This process trains five separate ALS models, one for each fold.

The same person may appear in more than one test fold. Therefore, the 3,831 user-fold evaluation cases reported below must not be interpreted as 3,831 unique users or as statistically independent observations.

The overall metrics are calculated as the arithmetic mean of the five fold-level metrics. Each fold therefore receives equal weight.

### 4.8.2 Relevant Test Movies

A test movie is considered relevant if its original rating is at least 4:

\[
relevant(u,i) = 1 \quad \text{if} \quad rating(u,i) \geq 4
\]

The original test ratings are used only to establish relevance during evaluation.

A user with no relevant movies in a test fold cannot contribute a meaningful user-level ranking score because there are no positive test items to retrieve. Such users are counted and excluded from the macro-average ranking metrics.

### 4.8.3 End-to-End and Conditional Metrics

Some movies in a test partition may not be present in the training catalogue for that fold.

The evaluation therefore reports two perspectives:

- **End-to-end metrics:** Use all relevant test movies as ground truth. Relevant movies unavailable in the training catalogue cannot be recommended and therefore count as missed items.
- **Conditional metrics:** Use only relevant test movies that are available in the training catalogue. These metrics focus on ranking performance conditional on catalogue availability.

Catalogue coverage is reported to show the proportion of relevant test movies that are available in the training catalogue.

In the current experiment, catalogue coverage is approximately 99.96%, so end-to-end and conditional metrics are very similar.

## 4.9 Evaluation Metrics

Let:

- \(R_u\) be the set of relevant test movies for user \(u\).
- \(L_u^K\) be the ordered list of the first \(K\) recommended movies.
- \(rel_j\) be 1 if the movie at rank \(j\) is relevant and 0 otherwise.

The project uses \(K=10\).

### 4.9.1 Precision@10

\[
Precision@K(u) =
\frac{|L_u^K \cap R_u|}{K}
\]

Precision@10 measures the proportion of the first ten recommendations that are relevant.

The denominator is fixed at 10, even if fewer than ten recommendations are returned. Missing positions therefore do not increase the precision score.

### 4.9.2 Recall@10

\[
Recall@K(u) =
\frac{|L_u^K \cap R_u|}{|R_u|}
\]

Recall@10 measures the proportion of relevant test movies retrieved in the first ten recommendations.

For end-to-end Recall, the denominator includes every relevant test movie. For conditional Recall, it includes only relevant movies available in the training catalogue.

### 4.9.3 NDCG@10

Discounted Cumulative Gain is:

\[
DCG@K(u) =
\sum_{j=1}^{K}
\frac{rel_j}{\log_2(j+1)}
\]

Ideal DCG is calculated by placing all available relevant items at the top of the ranking:

\[
IDCG@K(u) =
\sum_{j=1}^{\min(|R_u|,K)}
\frac{1}{\log_2(j+1)}
\]

Normalized Discounted Cumulative Gain is:

\[
NDCG@K(u) =
\frac{DCG@K(u)}{IDCG@K(u)}
\]

NDCG gives more importance to relevant movies appearing near the beginning of the recommendation list.

For end-to-end NDCG, all relevant test movies are considered when calculating the ideal ranking. For conditional NDCG, only relevant movies available in the training catalogue are considered.

### 4.9.4 Catalogue Coverage

Catalogue coverage is calculated as:

\[
Coverage(u) =
\frac{\text{Relevant test movies available in training catalogue}}
{\text{All relevant test movies}}
\]

The reported fold-level coverage is aggregated over users with at least one relevant test movie.

Catalogue coverage measures availability, not whether the model successfully ranks a movie in the top ten.

## 4.10 Baseline Evaluation Results

The final baseline evaluation used the selected ALS configuration:

- Factors: 20
- Regularization: 0.1
- Iterations: 40
- Top-N cutoff: 10

The model was retrained separately for each fold using the corresponding training partition.

### 4.10.1 Fold-Level Results

The following table reports the end-to-end ranking metrics and catalogue coverage.

| Fold | Evaluated users | Users with relevant test items | Users without relevant test items | Precision@10 | Recall@10 | NDCG@10 | Catalogue coverage |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 459 | 456 | 3 | 0.3629 | 0.2200 | 0.4295 | 0.9997 |
| 2 | 653 | 644 | 9 | 0.3056 | 0.2557 | 0.3912 | 0.9996 |
| 3 | 869 | 849 | 20 | 0.2523 | 0.2728 | 0.3465 | 0.9995 |
| 4 | 923 | 890 | 33 | 0.2404 | 0.2702 | 0.3382 | 0.9998 |
| 5 | 927 | 878 | 49 | 0.2372 | 0.2734 | 0.3425 | 0.9994 |

### 4.10.2 Overall Results

The overall values are the arithmetic means of the five fold-level metrics.

| Metric | Overall result |
|---|---:|
| Number of folds | 5 |
| User-fold evaluation cases | 3,831 |
| User-fold cases with relevant test items | 3,717 |
| User-fold cases without relevant test items | 114 |
| End-to-end Precision@10 | 0.2797 |
| End-to-end Recall@10 | 0.2584 |
| End-to-end NDCG@10 | 0.3696 |
| Conditional Precision@10 | 0.2797 |
| Conditional Recall@10 | 0.2586 |
| Conditional NDCG@10 | 0.3696 |
| Mean catalogue coverage | 0.9996 |

The values are rounded to four decimal places.

### 4.10.3 Interpretation

The overall end-to-end NDCG@10 is approximately 0.3696. This indicates that the ALS model places some relevant movies near the top of the recommendation lists, while there remains room for ranking improvement.

The overall Precision@10 is approximately 0.2797. On average, around 2.8 of the first ten recommendations are relevant under the chosen rating threshold.

The overall Recall@10 is approximately 0.2584. The first ten recommendations retrieve roughly 25.8% of the relevant test movies per eligible user, on average under the fold-level macro-averaging procedure.

Catalogue coverage is approximately 99.96%. This means almost all relevant test movies are represented in the training catalogue. The small difference between end-to-end and conditional metrics is consistent with this high coverage.

Fold-level metrics are not identical. Fold 1 has the highest Precision@10 and NDCG@10, while later folds have lower Precision@10 and NDCG@10. These differences show why reporting results across all five predefined partitions is more informative than relying on a single split.

The 3,831 evaluation cases are user-fold observations, not unique users. Since users may appear in multiple folds, these observations should not be treated as statistically independent.

## 4.11 Evaluation Output Files

The evaluation script saves detailed results under `results/als/`.

| File | Contents |
|---|---|
| `final_als_per_user.csv` | Per-user metrics and evaluation details |
| `final_als_fold_summary.csv` | Summary metrics for each fold |
| `final_als_overall_summary.csv` | Overall mean of the five fold-level results |

The hyperparameter tuning procedure saves:

| File | Contents |
|---|---|
| `tuning_fold_results.csv` | Validation results by configuration and fold |
| `tuning_summary.csv` | Aggregated validation results for each configuration |
| `best_config.json` | Selected ALS hyperparameters and selection metric |

These outputs support reproducibility and allow the results to be analyzed without rerunning the complete experiments.

## 4.12 Limitations and Methodological Considerations

Several limitations must be considered when interpreting the baseline.

### 4.12.1 Implicit Conversion of Explicit Ratings

MovieLens contains explicit ratings, but the model is trained using positive implicit interactions. The threshold of 4 is a design decision. Different thresholds or binary interaction values could produce different results.

### 4.12.2 Unobserved Does Not Mean Disliked

Movies absent from the positive-interaction matrix are not necessarily disliked. They may be unrated or may have received ratings below the positive threshold.

The model does not distinguish these cases in its positive-interaction matrix.

### 4.12.3 Catalogue Availability

A movie not present in the training catalogue cannot be recommended by that fold's ALS model. End-to-end metrics penalize these unavailable relevant movies, while conditional metrics isolate ranking performance among available relevant movies.

### 4.12.4 Predefined Folds Are Not Temporal

The supplied `u1`–`u5` folds are used as predefined cross-validation partitions. They are not treated as chronological train/test splits. Consequently, this evaluation does not directly simulate a production scenario in which all recommendations must predict future behavior.

### 4.12.5 Cold-Start Users

Every MovieLens 100K user has at least 20 ratings in the complete dataset. The main five-fold evaluation therefore does not represent users with no historical ratings.

A separate controlled cold-start experiment is planned. It will use synthetic user profiles and independently specified preference ground truth. Results from that experiment will be reported separately from the main MovieLens evaluation.

## 4.13 Next Stage: LLM-Enhanced Recommendation

The classical ALS system and its evaluation provide the baseline for the next stage.

The planned LLM experiments are:

- **E1:** ALS ranking without LLM reranking or explanations.
- **E2:** ALS candidate generation followed by LLM reranking and explanation generation.
- **E3:** Original ALS ranking with LLM-generated explanations only.

The LLM will receive only information derived from the training history and the candidate movie metadata. It will not receive test ratings or test relevance labels.

The LLM will be restricted to the ALS candidate set. Its output will be validated so that it cannot introduce movie identifiers that were not supplied as candidates.

The same folds and evaluation metrics will be used to compare the experiments. Explanation quality and latency will be evaluated separately from ranking metrics.

## 4.14 Conclusion

The classical ALS recommendation system has been implemented, tuned, and evaluated using the five predefined MovieLens 100K folds.

The selected configuration uses 20 latent factors, regularization of 0.1, and 40 training iterations. Hyperparameter selection was performed using internal validation data rather than the predefined test partitions.

The final baseline achieves mean end-to-end Precision@10 of 0.2797, Recall@10 of 0.2584, and NDCG@10 of 0.3696. Mean catalogue coverage is approximately 99.96%.

These results establish the classical recommendation baseline. They will be used as the reference point for the subsequent experiments investigating LLM-based reranking and natural-language explanations.
