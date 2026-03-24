"""
Model Training Module
----------------------
Multinomial Naive Bayes & Logistic Regression with tuning support.
"""

import os
import time

import joblib
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV

import config


def get_models() -> dict:
    """
    Return a dictionary of model name → model instance.
    """
    return {
        "Multinomial Naive Bayes": MultinomialNB(**config.NB_PARAMS),
        "Logistic Regression": LogisticRegression(**config.LR_PARAMS),
    }


def train_model(model, X_train, y_train, model_name: str = "Model"):
    """
    Train a single model and report training time.

    Returns
    -------
    model : fitted estimator
    elapsed : float — training time in seconds
    """
    print(f"🚀 Training {model_name} ...")
    start = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - start
    print(f"   ✅ {model_name} trained in {elapsed:.2f}s\n")
    return model, elapsed


def tune_model(model, X_train, y_train, param_grid: dict, model_name: str = "Model"):
    """
    Hyperparameter tuning via 5-fold GridSearchCV.

    Returns
    -------
    best_model : estimator with best parameters
    results   : dict with best_params and best_score
    """
    print(f"🔧 Tuning {model_name} with GridSearchCV (5-fold CV) ...")
    grid = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=5,
        scoring="accuracy",
        n_jobs=-1,
        verbose=0,
    )
    start = time.time()
    grid.fit(X_train, y_train)
    elapsed = time.time() - start

    results = {
        "best_params": grid.best_params_,
        "best_cv_score": grid.best_score_,
    }
    print(f"   ✅ Best params: {results['best_params']}")
    print(f"   ✅ Best CV accuracy: {results['best_cv_score']:.4f}")
    print(f"   ⏱  Tuning took {elapsed:.2f}s\n")
    return grid.best_estimator_, results


def save_model(model, filename: str):
    """Save trained model to disk."""
    path = os.path.join(config.MODEL_DIR, filename)
    joblib.dump(model, path)
    print(f"💾 Model saved → {path}")


def load_model(filename: str):
    """Load model from disk."""
    path = os.path.join(config.MODEL_DIR, filename)
    return joblib.load(path)
