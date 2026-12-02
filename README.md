# ML Capstone Project - Cafe Sales

A complete machine-learning pipeline on **one dataset** with **three model types**:
**Regression** (Linear Regression), **Classification** (Logistic Regression) and **Clustering** (K-Means).
It covers data acquisition, cleaning, EDA, encoding, scaling, modelling, evaluation and a written report.

## Links
- Final report: [`project_report.pdf`](project_report.pdf)
- Google Colab notebook: https://colab.research.google.com/drive/1VpA4TFDzpE-m6W2Tc6F9r7bWjSPvWLET?usp=sharing
- Notebook (in this repo): [`notebooks/ML_Capstone_Project.ipynb`](notebooks/ML_Capstone_Project.ipynb)

## Dataset
- **Source:** Kaggle - "Cafe Sales - Dirty Data for Cleaning Training" (file dirty_cafe_sales.csv).
- 10,000 cafe transactions from 2023, 8 columns: `Transaction ID`, `Item`, `Quantity`, `Price Per Unit`, `Total Spent`, `Payment Method`, `Location`, `Transaction Date`.
- The data is **deliberately dirty**: missing data hides behind the words `ERROR` and `UNKNOWN`, and numeric columns are stored as text.
- `data/dirty_cafe_sales.csv` is the raw file exactly as downloaded.
- `data/cleaned_cafe_sales.csv` is the cleaned file (9,974 rows) produced by the notebook.

## What we did
| Task | Model | Target | Result (test set) |
|------|-------|--------|-------------------|
| Regression | Linear Regression | `Total Spent` | R2 = 0.897, RMSE = 1.93, MSE = 3.73 |
| Classification | Logistic Regression | high-value order (`Total Spent` >= 12) | Accuracy = 0.736 (baseline 0.671), Precision = 0.594, Recall = 0.624 |
| Clustering | K-Means (K = 4) | none (no labels) | Silhouette = 0.449 |

Key choices (all explained in the notebook):
- **Cleaning with rules, not averages.** Every item has a fixed price and `Total Spent` = `Quantity` x `Price Per Unit` (0 exceptions in 7,732 complete rows),
  so most missing values were recovered exactly. Only 26 rows that could not be recovered were dropped.
  A naive median fill would have produced 1,194 rows whose total contradicts quantity x price.
- `Payment Method` and `Location` have large unknown shares, so they were kept as an honest `Unknown` category.
- **Avoiding leakage:** the bill is exactly quantity x price, so the regression excludes `Price Per Unit`, and the classification excludes `Quantity` as well (with it the task becomes trivial: 99.5%).
- One-Hot Encoding for nominal columns; 80/20 split; the scaler is fitted on the training set only.

## Project structure
```
ML-Capstone-Project/
├── data/
│   ├── dirty_cafe_sales.csv       # raw data
│   └── cleaned_cafe_sales.csv     # cleaned data
├── notebooks/
│   └── ML_Capstone_Project.ipynb  # all the code, with explanations
├── results/                       # figures (PNG) and metrics.json
├── README.md
├── requirements.txt
└── project_report.pdf
```

## How to run
```bash
# 1. clone the repo
git clone https://github.com/<your-username>/ML-Capstone-Project.git
cd ML-Capstone-Project

# 2. create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. install the libraries
pip install -r requirements.txt     # pandas numpy scikit-learn matplotlib seaborn jupyter

# 4. open the notebook and choose Run All
cd notebooks
jupyter notebook ML_Capstone_Project.ipynb
```
The notebook reads `../data/dirty_cafe_sales.csv` and writes the cleaned data and all figures (`../results/`).
Every random step uses `random_state=42`, so the numbers are reproducible.

**On Google Colab:** open the notebook, run all cells, and when the loading cell asks for a file, upload `data/dirty_cafe_sales.csv`.
