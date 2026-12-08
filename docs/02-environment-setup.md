# 02 — Development Environment Setup

## 1. Objective

The objective of this stage is to configure a stable and reproducible development environment for implementing the e-commerce recommendation system.

The environment must support:

- Python-based data processing.
- Collaborative filtering recommendation algorithms.
- Local Large Language Model integration.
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

The existing Ubuntu installation was retained.

The system Python installation was not modified.

## 3. Python Environment Management

### 3.1 Miniforge

Miniforge was installed to manage isolated Python environments and project dependencies.

Installation directory:

```text
/home/claudiu/miniforge3
```

Miniforge provides Conda and Mamba for environment and package management.

### 3.2 Creating the Python Environment

A dedicated environment named `ecommerce-recommender` was created using Python 3.11.

The environment creation command:

```bash
mamba create -n ecommerce-recommender python=3.11
```

The environment is activated using:

```bash
mamba activate ecommerce-recommender
```

The environment was verified to use:

```text
Python 3.11.18
```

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

The following libraries were installed for initial dataset exploration:

```bash
mamba install pandas numpy matplotlib seaborn jupyter
```

Their intended purposes are:

| Library | Purpose |
|---|---|
| pandas | Data loading, manipulation and analysis |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Jupyter | Interactive notebooks |

The installation was verified using:

```bash
python -c 'import pandas, numpy, matplotlib, seaborn; print("All libraries installed successfully")'
```

Expected output:

```text
All libraries installed successfully
```

## 5. Git Installation and Configuration

Git is used for version control, allowing the development process to be tracked and different recommendation system implementations to be maintained independently.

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

The project repository was initialized locally.

The initial repository setup included:

```bash
git init
```

An initial commit was created:

```bash
git add .
git commit -m "Initial project setup"
```

The default branch was renamed to `main`.

A separate branch named `classic` was created for the implementation of the classical recommendation system.

The current branch structure is:

```text
* classic
  main
```

### 6.1 Planned Branch Strategy

| Branch | Purpose |
|---|---|
| `main` | Main project branch |
| `classic` | Classical recommendation system |
| `classic-llm` | LLM-enhanced recommendation system |

The `classic-llm` branch will be created later, after the classical implementation is completed.

## 7. Project Directory Structure

The following directory structure was created:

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
│
├── notebooks/
│
├── src/
│   ├── data/
│   ├── recommendation/
│   └── evaluation/
│
├── tests/
│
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
| `src/data/` | Data loading and preprocessing scripts |
| `src/recommendation/` | Recommendation model implementation |
| `src/evaluation/` | Evaluation scripts |
| `tests/` | Automated tests |

## 8. Git Ignore Configuration

A `.gitignore` file was created to prevent temporary files, local environments and large data/model files from being tracked.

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

The raw dataset and processed datasets are excluded from Git to avoid committing large data files.

## 9. Development Environment Summary

The development environment has been successfully configured.

| Component | Status |
|---|---|
| Oracle VirtualBox | Configured |
| Ubuntu 18.04.6 LTS | Available |
| Miniforge | Installed |
| Python 3.11 | Installed in isolated environment |
| Conda and Mamba | Available |
| Initial Python libraries | Installed and verified |
| Git | Installed and configured |
| Local repository | Initialized |
| `main` branch | Created |
| `classic` branch | Created |
| Project structure | Created |

## 10. Conclusion

The development environment is ready for the next stage of the project.

Using a dedicated Python environment ensures that project dependencies remain separate from the operating system.

Git provides version control and supports the planned separation between the classical recommendation system and the LLM-enhanced implementation.

The next stage focuses on exploring and preparing the RetailRocket dataset.


