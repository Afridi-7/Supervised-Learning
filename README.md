# Fraud Detection — Credit Card Transactions

**Project:** A small fraud-detection pipeline that trains several classifiers on the Credit Card Fraud dataset and provides evaluation utilities (confusion matrix, ROC/PR curves, threshold tuning).

**Quick Start**
- **Install:** `python -m venv .venv && .venv\Scripts\Activate.ps1` (Windows PowerShell)
- **Dependencies:** `pip install -r requirements.txt`
- **Run:** `python src/main.py` — trains models and prints evaluation metrics.

**Dataset**
- Place the original dataset as `creditcard.csv` in the project root. If absent, the code will generate a synthetic dataset for quick testing.

**What it does**
- Loads and preprocesses data (`src/preprocessing.py`): log-transforms `Amount`, scales features, and applies SMOTE.
- Builds models (`src/train.py`): Logistic Regression, Random Forest, KNN, and optional XGBoost.
- Evaluates models (`src/evaluate.py`): metrics, threshold tuning, confusion matrices, ROC/PR curves.

**Files**
- `src/main.py`: main entrypoint to run training + evaluation.
- `src/preprocessing.py`: data loading and preprocessing.
- `src/train.py`: model definitions and hyperparameter helpers.
- `src/evaluate.py`: plotting and metric utilities.

**Notes & Tips**
- The script sets a non-interactive Matplotlib backend to avoid blocking GUI windows when run in headless environments.
- To persist plots, modify the plotting functions in `src/evaluate.py` to call `plt.savefig(...)`.
- For reproducible experiments, adjust `RANDOM_STATE` in `src/preprocessing.py` and `src/train.py`.

If you want, I can add a script to save the plots automatically and a small example of running a single model for CI-friendly tests.
