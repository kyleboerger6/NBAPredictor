# NBA Outcome Prediction — CIS 4930 Data Mining

**Project:** Mitigating Imbalance in NBA Predictions via Interpretable Ensemble Models  
**Team:** Kyle Boerger, Shezan Chisty, Alejandro Salazar  
**Institution:** Florida State University — Fall 2026

## Project overview

This project evaluates how accurately machine learning models can predict NBA game winners using **only information available before tip-off**. It also investigates whether imbalance-handling methods improve underdog-upset detection, which historical statistics matter most, whether team-performance clusters improve predictions, and how prediction performance and calibration change across NBA seasons.

The end-to-end Python pipeline performs:

1. Data cleaning and leakage-safe pre-game feature engineering (rolling and season-to-date statistics, rest/schedule features, and Elo ratings).
2. Chronological training, validation, and test splits.
3. Classification with Logistic Regression, Random Forest, and XGBoost, compared with an always-home baseline.
4. Upset detection with unweighted Logistic Regression, balanced class weighting, train-only SMOTE, and simple baselines.
5. Feature interpretation using Random Forest impurity importance, permutation importance, SHAP, and LIME.
6. Team-archetype clustering with K-Means and a predictive ablation study.
7. Probability calibration and per-season performance analysis.

All stages run sequentially from one entry point: **`run_all.py`**.

## 1. Requirements

- Python **3.12** recommended (tested on Python 3.12.10).
- Internet access for the initial dataset download and dependency installation.
- No GPU, live NBA API, or web scraping required.

Install the dependencies listed in `requirements.txt`.

### Windows PowerShell

Open a terminal in the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### macOS / Linux

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
```

If you already have a working Python environment, you may instead run `python -m pip install -r requirements.txt` and use `python` for the commands below.

## 2. Download the dataset

Dataset: **NBA games data**, published by Nathan Lauga on Kaggle:  
https://www.kaggle.com/datasets/nathanlauga/nba-games

1. Download the dataset archive from the Kaggle page.
2. Extract the archive.
3. Copy **`games.csv`** into the project folder at **`data/raw/games.csv`**.
4. You may also copy `teams.csv` to `data/raw/teams.csv`, but it is **optional** for the complete `run_all.py` pipeline.

Required project layout:

```text
NBAPredictor-main/
├── data/
│   └── raw/
│       └── games.csv       # Download this separately from Kaggle
├── src/
├── tests/
├── scripts/
├── requirements.txt
├── README.md
└── run_all.py
```

**Important:** The raw CSV files are excluded from the GitHub repository using `.gitignore`. Without `data/raw/games.csv`, the full pipeline stops with a descriptive `FileNotFoundError`.

## 3. Run the automated tests

Run these commands from the project root. The tests use synthetic data and **do not require the Kaggle dataset**.

**Windows:**

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

**macOS / Linux:**

```bash
./.venv/bin/python -m pytest -q
```

The submitted code includes tests for pipeline behavior, historical-feature correctness, and leakage safeguards. The project previously passed all 9 automated tests.

## 4. Run the complete pipeline

After installing dependencies and placing `games.csv` in `data/raw/`, run:

**Windows:**

```powershell
.\.venv\Scripts\python.exe run_all.py
```

**macOS / Linux:**

```bash
./.venv/bin/python run_all.py
```

If using an activated environment, the equivalent command is simply:

```bash
python run_all.py
```

The program prints progress for cleaning, feature engineering, splitting, and the experiment stages. A successful run ends with a message similar to:

```text
PIPELINE FINISHED (completed) in ...s. Results -> .../results
```

**Expected runtime:** On a previously tested Windows environment, the end-to-end run completed in approximately **22 seconds**; actual runtime varies by machine and installed package versions.

**Do not use `--skip-explainers` for the final run.** That option is intended for development checks and omits the full SHAP/LIME interpretation work.

### Windows plotting note

`run_all.py` sets the Matplotlib backend to `Agg` before loading the plotting modules, allowing figures to be saved without opening GUI windows. If you are running other scripts separately on Windows, you can also set:

```powershell
$env:MPLBACKEND = "Agg"
```

## 5. Generated results

The complete pipeline writes tables and charts to `results/`, including:

| Analysis | Main outputs |
|---|---|
| Classification | `04_classification_metrics.csv`, `04_test_predictions.csv`, `figures/04_accuracy.png`, `figures/04_confusion.png` |
| Upset detection | `05_upset_prevalence.csv`, `05_upset_metrics.csv`, `05_upset_predictions.csv`, `figures/05_upsets.png` |
| Interpretability | `06_forest_importance.csv`, `06_permutation_importance.csv`, `06_shap_importance.csv`, `06_lime_examples.csv`, `figures/06_permutation.png`, `figures/06_shap.png` |
| Clustering | `07_archetype_profiles.csv`, `07_clustering_comparison.csv`, `figures/07_archetypes.png` |
| Calibration and seasonal analysis | `08_calibration.csv`, `08_season_metrics.csv`, `figures/08_calibration.png`, `figures/08_seasons.png` |
| Run summary | `summary.json` |

Output files are regenerated when `run_all.py` is executed. `results/` is git-ignored in the development repository; it may be included separately in the final submission archive for easier review.

## 6. Generate optional report and slide drafts

After completing the full pipeline, run:

**Windows:**

```powershell
.\.venv\Scripts\python.exe scripts/build_deliverables.py
```

**macOS / Linux:**

```bash
./.venv/bin/python scripts/build_deliverables.py
```

This generates draft material under `deliverables/`:

- `NBA_Project_Results_Report_DRAFT.pdf`
- `NBA_Project_Results_Presentation.pptx`

These are **automatically generated drafts**, not the team's independently reviewed final report and presentation. Use the separately finalized project report and presentation for submission.

## 7. Experimental design and reproducibility

- **Strictly pre-game information:** Rolling and season-to-date statistics use `shift(1)` so a game's own box score cannot be used to predict that game. Elo ratings are captured before that game's result updates them.
- **Chronological evaluation:** The project separates older training seasons, intermediate validation seasons, and later held-out test seasons. Model selection and decision-threshold tuning use validation results.
- **Training-only transformations:** Scalers, the K-Means model, and SMOTE are fitted using training data only, to avoid leaking test-set information.
- **Upset definition:** An upset occurs when a team identified as a clear underdog by pre-game Elo (at most a 35% implied winning probability) beats a favorite. The 65% favorite threshold is an experimental choice.
- **Interpretability limitations:** Feature-importance measurements describe associations and model behavior, not proof that a statistic causes winning.
- **Repeatability:** Randomness is controlled centrally in `src/config.py`, and the tests use synthetic data to check pre-game feature correctness and leakage protection.

## 8. Key findings from the reported run

These figures describe the team's reported experiment; reproduce them by running the code with the corresponding Kaggle dataset.

- **21,854 games** remained after historical cleaning and early-season feature filtering; **3,225** were reserved for the final test set.
- **Logistic Regression:** 64.47% test accuracy, compared with **54.60%** for the always-home baseline. Random Forest achieved **63.94%**, and XGBoost achieved **64.53%**.
- **Upset detection:** Among **1,809** qualifying test games, **539** were upsets. F1 scores were **0.4644** (unweighted Logistic Regression), **0.4653** (balanced class weighting), and **0.4567** (SMOTE), compared with **0.4591** for the always-predict-upset baseline.
- **Calibration:** Class weighting and SMOTE worsened the upset models' Brier scores relative to the unweighted approach despite comparable F1 scores.
- **Interpretation:** Pre-game Elo measures and historical scoring differences were influential predictors.
- **Clustering:** Adding K-Means archetype indicators increased Random Forest accuracy from **63.94%** to **63.97%** (one additional correct test prediction).

## 9. Source code organization

```text
run_all.py                   End-to-end experiment entry point
src/config.py                Dataset paths, season splits, Elo settings, random seed
src/load.py                  Raw data validation and cleaning
src/features.py              Leakage-safe feature engineering
src/split.py                 Chronological train/validation/test splits
src/classify.py              Baselines and winner-prediction models
src/imbalance.py             Upset definition, weighting, SMOTE, metrics
src/interpret.py             Permutation importance, SHAP, and LIME
src/clustering.py            K-Means archetypes and ablation
src/reliability.py           Probability calibration and seasonal breakdown
src/analysis_utils.py        Shared experiment helpers
scripts/build_deliverables.py  Optional draft report and slide generator
tests/                       Automated correctness and leakage tests
```

## 10. Submission and troubleshooting notes

- Run all commands **from the folder containing `run_all.py`**.
- If Python cannot find `src`, verify that your terminal is in the project root.
- If `games.csv` is missing, download it from the Kaggle URL above and check the exact path `data/raw/games.csv`.
- If a required dependency is missing, reinstall using `requirements.txt` in your active environment.
- For the final submission, include the **final reviewed report PDF**, relevant code, this README, and any required presentation and generated outputs according to the course's Canvas instructions.
- Do not include local virtual environments, `__pycache__`, or unrelated intermediate files in the submission archive.

## Dataset attribution

Nathan Lauga, *NBA games data*, Kaggle: https://www.kaggle.com/datasets/nathanlauga/nba-games
