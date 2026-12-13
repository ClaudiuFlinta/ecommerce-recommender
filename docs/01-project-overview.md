# 01 — Project Overview

## 1. Project Title

**LLM-Enhanced Movie Recommendation System Using Collaborative Filtering and Explainable Ranking**

## 2. Introduction

Online platforms provide users with access to large collections of movies. As the available catalogue grows, finding movies that match an individual user's interests becomes increasingly difficult.

Recommendation systems address this problem by analyzing user preferences and historical interactions to identify potentially relevant items.

Collaborative filtering is a widely used recommendation approach. It identifies patterns in user-item interactions and uses them to generate personalized recommendations.

One limitation of traditional collaborative filtering systems is that recommendations are not always accompanied by understandable explanations. Users may receive a ranked list of movies without knowing why those movies were selected.

Large Language Models (LLMs) introduce an opportunity to improve the user-facing experience of recommendation systems. They can process contextual information, help rerank candidate recommendations, and generate natural-language explanations.

This project investigates the integration of a traditional collaborative filtering algorithm with a locally running Large Language Model. The implementation and evaluation use the MovieLens 100K dataset.

## 3. Project Objective

The main objective is to develop and evaluate a movie recommendation system that combines an Alternating Least Squares (ALS) collaborative filtering model with an LLM-based enhancement component.

The project investigates the following research question:

**To what extent can integrating an LLM into an ALS-based recommendation system improve recommendation ranking and the quality of explanations offered to users?**

The system will:

1. Analyze historical user-movie ratings.
2. Transform explicit ratings into positive implicit-feedback interactions for ALS.
3. Train an ALS collaborative filtering model.
4. Generate candidate movie recommendations.
5. Use a Large Language Model to rerank a limited set of candidate movies.
6. Generate natural-language explanations for recommended movies.
7. Compare the classical ALS system with different LLM-enhanced configurations.

The evaluation will investigate recommendation ranking performance and the quality of generated explanations.

## 4. Dataset

The project uses the **MovieLens 100K dataset**, provided by GroupLens.

The dataset contains:

- 100,000 movie ratings.
- 943 users.
- 1,682 movies.
- Ratings on a scale from 1 to 5.
- Movie titles and genre information.
- User demographic information.
- Predefined training and test partitions.

Relevant files include:

| File | Description |
|---|---|
| `u.data` | User-movie ratings, including timestamps |
| `u.item` | Movie information, including titles and genre indicators |
| `u.user` | User demographic information |
| `u.genre` | List of movie genres |
| `u1.base`–`u5.base` | Training partitions for five predefined folds |
| `u1.test`–`u5.test` | Corresponding test partitions |

The five predefined folds are used for model evaluation. Each fold contains 80,000 training ratings and 20,000 test ratings. The model is trained independently for each fold and evaluated on the corresponding test partition.

The original ratings are explicit feedback. For the initial ALS implementation, ratings equal to or greater than 4 are treated as positive interactions. The original rating values are preserved and used to define relevant movies during evaluation.

Detailed dataset characteristics and preprocessing decisions are documented in `docs/03-dataset-exploration.md`.

## 5. Proposed System Architecture

### 5.1 Data Processing

The raw MovieLens files are loaded and inspected using Python and pandas.

The data preparation component:

- Loads the predefined training and test folds.
- Identifies positive interactions using a rating threshold of 4.
- Constructs a sparse user-item interaction matrix.
- Creates mappings between original user/movie identifiers and matrix indices.
- Preserves the original training history for filtering previously rated movies from recommendations.

The test ratings are not used to train ALS or construct the user profile.

### 5.2 Classical Recommendation Model

The classical recommendation model uses **Alternating Least Squares (ALS)** for implicit feedback.

The model learns latent representations of users and movies from positive interactions. These representations are used to calculate recommendation scores and generate ranked movie recommendations.

The implementation uses the Python library `implicit`.

The ALS model is evaluated independently on each of the five predefined folds.

### 5.3 Hyperparameter Optimization

The ALS hyperparameters are selected through an internal validation procedure. The parameters investigated include:

- Number of latent factors.
- Regularization strength.
- Number of training iterations.

The validation procedure uses training data only. The predefined test partitions remain reserved for the final evaluation.

### 5.4 LLM Integration

A locally running Large Language Model will be integrated after the classical recommendation system has been completed and evaluated.

The planned local LLM setup is:

- Ollama
- Qwen2.5 3B Instruct

The LLM is planned to receive structured information such as:

- A user preference profile derived from training ratings.
- Candidate movies generated by ALS.
- Movie titles and genres.
- ALS recommendation scores.

Two capabilities will be investigated:

1. Reranking candidate movies based on the available user and movie context.
2. Generating natural-language explanations for recommended movies.

The LLM will not be allowed to introduce movies outside the candidate list generated by ALS. Generated movie identifiers will be validated against the original candidate list.

Explanations must be grounded in the information provided to the model. The LLM must not invent movie characteristics or user preferences.

### 5.5 Experimental Configurations

The evaluation is planned around three configurations:

| Experiment | Recommendation ranking | Explanations |
|---|---|---|
| E1 — ALS baseline | ALS | None |
| E2 — ALS + LLM reranking | ALS candidates reranked by LLM | LLM-generated |
| E3 — ALS + LLM explanations | Original ALS ranking | LLM-generated |

These configurations allow the project to investigate the effect of LLM reranking separately from the effect of generating explanations.

The same training/test partitions and ALS candidate-generation procedure will be used when comparing the configurations.

### 5.6 User Interface

A web interface will be developed using Streamlit. It will allow users to inspect movie recommendations and their explanations, including recommendations from the classical ALS model and the LLM-enhanced configurations.

### 5.7 Evaluation

The recommendation models will be evaluated using:

- Precision@10
- Recall@10
- NDCG@10
- Catalogue coverage
- Recommendation generation latency

The quality of LLM-generated explanations will also be investigated, considering relevance, factual grounding, consistency with the user's available preference history, and faithfulness to the information supplied to the LLM.

## 6. Evaluation Methodology

### 6.1 Dataset Splitting

The five predefined MovieLens folds (`u1` to `u5`) are used.

For each fold:

1. The ALS model is trained using the corresponding `.base` file.
2. Recommendations are generated for users represented in the corresponding `.test` file.
3. Recommendations are compared with relevant test movies.
4. Ranking metrics are calculated for eligible users.

The final ALS results are calculated by averaging the five fold-level results. The same predefined partitions will be used for subsequent LLM experiments.

### 6.2 Relevant Movies

A movie is considered relevant when its original test rating is greater than or equal to 4.

This relevance definition is independent of the positive-interaction matrix used to train ALS. Movies rated below 4 are not considered relevant for the Top-N evaluation.

### 6.3 Ranking Metrics

- **Precision@10:** Proportion of the first ten recommendations that are relevant.
- **Recall@10:** Proportion of relevant test movies retrieved in the first ten recommendations.
- **NDCG@10:** Measures ranking quality by assigning greater importance to relevant movies appearing near the beginning of the recommendation list.
- **Catalogue coverage:** Measures the proportion of relevant test movies available in the model's training catalogue.

The evaluation distinguishes between end-to-end metrics and conditional metrics for relevant movies available in the training catalogue.

### 6.4 Explanation Evaluation

LLM-generated explanations will be evaluated separately from ranking metrics. The analysis will consider whether each explanation refers to the recommended movie, uses available metadata correctly, reflects observed preferences, and avoids unsupported claims.

## 7. Development Environment

The project is developed inside an Oracle VirtualBox virtual machine running Ubuntu 18.04.6 LTS.

A dedicated Python environment named `ecommerce-recommender` is managed using Miniforge and Mamba. The environment uses Python 3.11.

The implementation uses libraries including pandas, NumPy, SciPy, implicit, scikit-learn, Matplotlib, Seaborn, and Jupyter.

Git is used for version control. Detailed configuration is documented in `docs/02-environment-setup.md`.

## 8. Project Structure

```text
ecommerce-recommender/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── docs/
│   └── images/
│
├── models/
├── notebooks/
├── results/
│   └── als/
│
├── src/
│   ├── data/
│   ├── models/
│   ├── recommendation/
│   └── evaluation/
│
├── tests/
├── README.md
├── requirements.txt
└── .gitignore
```

The raw dataset and generated model files are excluded from Git.

## 9. Current Development Status

### Implemented

- Development environment configuration.
- MovieLens 100K dataset acquisition and inspection.
- Dataset structure and quality investigation.
- Loading of predefined training and test folds.
- Construction of the sparse positive-interaction matrix.
- ALS model implementation.
- ALS hyperparameter optimization.
- Five-fold ALS evaluation.
- Calculation of Precision@10, Recall@10, and NDCG@10.
- Calculation of catalogue coverage.
- Export of per-user, per-fold, and overall evaluation results.

### Planned

- LLM integration using Ollama and Qwen2.5 3B Instruct.
- Candidate reranking using the LLM.
- Natural-language explanation generation.
- Evaluation of explanation quality.
- Comparison of the three experimental configurations.
- Streamlit user interface.
- Additional cold-start investigation.

## 10. Conclusion

This project investigates whether a Large Language Model can enhance a traditional collaborative filtering recommendation system.

The classical ALS implementation provides the baseline against which the LLM-enhanced configurations will be evaluated. MovieLens 100K provides predefined evaluation partitions and movie metadata suitable for investigating personalized movie recommendations.

The project separates recommendation ranking from explanation generation so that the contribution of each LLM capability can be analyzed independently.
