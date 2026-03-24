"""
Central configuration for the 20 Newsgroups Text Classification project.
All tunable parameters live here for easy experimentation.
"""

import os

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODEL_DIR = os.path.join(OUTPUT_DIR, "models")
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")

# Create directories if they don't exist
for d in [OUTPUT_DIR, MODEL_DIR, PLOT_DIR]:
    os.makedirs(d, exist_ok=True)

# ──────────────────────────────────────────────
# Random seed (reproducibility)
# ──────────────────────────────────────────────
RANDOM_SEED = 42

# ──────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────
# Remove metadata so the model learns from text content, not headers
DATASET_REMOVE = ("headers", "footers", "quotes")
TEST_SIZE = 0.20

# ──────────────────────────────────────────────
# TF-IDF Vectorizer
# ──────────────────────────────────────────────
TFIDF_PARAMS = {
    "max_features": 50_000,
    "ngram_range": (1, 2),       # unigrams + bigrams
    "sublinear_tf": True,        # 1 + log(tf) dampening
    "min_df": 2,                 # ignore ultra-rare terms
    "max_df": 0.95,              # ignore near-universal terms
    "stop_words": "english",
    "norm": "l2",
}

# ──────────────────────────────────────────────
# Models — Naive Bayes & Logistic Regression
# ──────────────────────────────────────────────
NB_PARAMS = {
    "alpha": 1.0,                # Laplace smoothing
}

LR_PARAMS = {
    "C": 1.0,
    "max_iter": 1000,
    "solver": "lbfgs",
    "random_state": RANDOM_SEED,
}

# GridSearchCV tuning grids
LR_TUNE_GRID = {
    "C": [0.01, 0.1, 1.0, 5.0, 10.0],
}

NB_TUNE_GRID = {
    "alpha": [0.01, 0.1, 0.5, 1.0, 2.0],
}
