# 02 — Development Environment Setup

## 1. Objective

The objective of this stage is to configure a stable and reproducible development environment for implementing the movie recommendation system.

The environment must support:

- Python-based data processing.
- Collaborative filtering recommendation algorithms.
- Local Large Language Model integration in a later stage.
- Data analysis and visualization.
- Version control and project management.

An isolated Python environment is used to avoid modifying the system Python installation and to manage project dependencies independently.

## 2. Virtual Machine and Operating System

Development is performed inside an Oracle VirtualBox virtual machine.

| Component | Configuration |
|---|---|
| Virtualization software | Oracle VirtualBox |
| Operating system | Ubuntu 18.04.6 LTS |
| Architecture | x86_64 |
| Allocated memory | Approximately 8 GB |
| Allocated CPU cores | 4 |
| Virtual disk | 123 GB |

The existing Ubuntu installation was retained. The system Python installation was not modified.

The machine has limited resources compared with a modern workstation. This is relevant when selecting local language models and computational settings.

## 3. Python Environment Management

### 3.1 Miniforge

Miniforge was installed to manage isolated Python environments and project dependencies.

Installation directory:

```text
/home/claudiu/miniforge3
```

Miniforge provides Conda and Mamba for environment and package management.

### 3.2 Creating the Python Environment

A dedicated environment named `ecommerce-recommender` was created using Python 3.11:

```bash
mamba create -n ecommerce-recommender python=3.11
```

The environment is activated using:

```bash
mamba activate ecommerce-recommender
```

The environment was verified to use Python 3.11.18.

### 3.3 Environment Verification

The following commands were used to verify the installed tools:

```bash
python --version
conda --version
mamba --version
```

Verified versions:

| Tool | Version |
|---|---|
| Python | 3.11.18 |
| Conda | 26.9.4 |
| Mamba | 2.9.0 |

The isolated environment remains available after restarting the virtual machine and can be activated whenever project work resumes.

## 4. Python Libraries

The project dependencies are listed in `requirements.txt`:

```text
numpy
pandas
scipy
implicit
scikit-learn
matplotlib
seaborn
jupyter
```

The libraries have the following purposes:

| Library | Purpose |
|---|---|
| pandas | Data loading, manipulation, and analysis |
| NumPy | Numerical operations |
| SciPy | Sparse matrix construction and operations |
| implicit | Implicit-feedback recommendation algorithms, including ALS |
| scikit-learn | Supporting machine-learning utilities |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Jupyter | Interactive analysis |

The installed versions verified in the project environment were:

| Library | Installed version |
|---|---|
| NumPy | 2.4.6 |
| pandas | 3.1.2 |
| SciPy | 1.17.1 |
| implicit | 0.7.3 |
| scikit-learn | 1.9.1 |
| Matplotlib | 3.10.9 |
| Seaborn | 0.13.2 |
| Jupyter | 1.1.1 |

The installation was verified by importing the libraries from the active environment.

## 5. Git Installation and Configuration

Git is used for version control, allowing the development process to be tracked and different recommendation-system implementations to be maintained independently.

Installed version:

```text
git version 2.17.1
```

Git was configured globally with the following identity:

```bash
git config --global user.name "ClaudiuFlinta"
git config --global user.email "claudiu.co.flinta@gmail.com"
```

These settings identify the author of commits.

## 6. Repository Initialization

The project repository was initialized locally and connected to GitHub.

The repository is:

`https://github.com/ClaudiuFlinta/ecommerce-recommender`

The initial repository setup included:

```bash
git init
git add .
git commit -m "Initial project setup"
```

The default branch is named `main`. A separate branch named `classic` was created for the classical recommendation-system implementation.

The current working branch during the ALS implementation is `classic`.

### 6.1 Branch Strategy

| Branch | Purpose |
|---|---|
| `main` | Main project branch |
| `classic` | Classical ALS recommendation system |
| `classic-llm` | Planned LLM-enhanced recommendation system |

The `classic-llm` branch is planned for a later stage, after the classical implementation is completed.

## 7. Project Directory Structure

The project uses the following main directories:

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

### Directory purposes

| Directory | Purpose |
|---|---|
| `data/raw/` | Original downloaded dataset files |
| `data/processed/` | Cleaned and transformed datasets |
| `docs/` | Project documentation |
| `docs/images/` | Charts and images used in documentation |
| `models/` | Saved recommendation models |
| `notebooks/` | Exploratory analysis notebooks |
| `results/` | Evaluation outputs and experiment summaries |
| `src/data/` | Data loading and preprocessing scripts |
| `src/models/` | ALS model training and tuning scripts |
| `src/recommendation/` | Recommendation generation components |
| `src/evaluation/` | Evaluation scripts |
| `tests/` | Automated tests |

## 8. Git Ignore Configuration

A `.gitignore` file prevents temporary files, local environments, and large data/model files from being tracked.

Current configuration:

```gitignore
# Python
__pycache__/
*.py[cod]
*.egg-info/

# Virtual environments
venv/
.env/

# Jupyter
.ipynb_checkpoints/

# IDE
.vscode/

# Data files
data/raw/*
data/processed/*

# Model files
models/*

# OS
.DS_Store
```

The raw dataset and processed datasets are excluded from Git to avoid committing large data files. Generated model files are also excluded.

Evaluation outputs are stored separately under `results/als/`.

## 9. Reproducibility Considerations

Several measures support reproducibility:

- A dedicated Python environment is used.
- Dependencies are listed in `requirements.txt`.
- The MovieLens predefined folds are used consistently.
- The ALS tuning procedure uses a fixed random seed for its internal validation split.
- The ALS model uses a fixed random state.
- Evaluation outputs are saved as CSV files.
- Git tracks source code and documentation changes.

The exact package versions listed in this chapter describe the environment at the time of implementation. For stricter long-term reproducibility, a fully pinned environment specification can be added later.

## 10. Development Environment Summary

| Component | Status |
|---|---|
| Oracle VirtualBox | Configured |
| Ubuntu 18.04.6 LTS | Available |
| Miniforge | Installed |
| Python 3.11 | Installed in isolated environment |
| Conda and Mamba | Available |
| Python libraries | Installed and import-tested |
| Git | Installed and configured |
| GitHub repository | Connected |
| `main` branch | Created |
| `classic` branch | Created |
| Project structure | Created |

## 11. Conclusion

The development environment has been configured successfully.

Using a dedicated Python environment keeps project dependencies separate from the operating system. Git provides version control and supports the planned separation between the classical recommendation system and the LLM-enhanced implementation.

The environment is ready for dataset processing, ALS model development, evaluation, and subsequent local LLM integration.
