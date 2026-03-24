"""
Feature Engineering Module
---------------------------
TF-IDF vectorization with persistence support.
"""

import joblib
import os

from sklearn.feature_extraction.text import TfidfVectorizer

import config


def build_tfidf_vectorizer() -> TfidfVectorizer:
    """Create a TF-IDF vectorizer from config parameters."""
    return TfidfVectorizer(**config.TFIDF_PARAMS)


def fit_transform_features(vectorizer: TfidfVectorizer, texts: list):
    """
    Fit the vectorizer on training texts and transform them.

    Returns
    -------
    X : sparse matrix of shape (n_docs, max_features)
    """
    print("🔢 Fitting TF-IDF vectorizer on training data ...")
    X = vectorizer.fit_transform(texts)
    print(f"   ✅ Feature matrix shape: {X.shape}")
    print(f"   📝 Vocabulary size: {len(vectorizer.vocabulary_):,}\n")
    return X


def transform_features(vectorizer: TfidfVectorizer, texts: list):
    """Transform new texts using an already-fitted vectorizer."""
    print("🔢 Transforming test data with TF-IDF ...")
    X = vectorizer.transform(texts)
    print(f"   ✅ Feature matrix shape: {X.shape}\n")
    return X


def save_vectorizer(vectorizer: TfidfVectorizer, filename: str = "tfidf_vectorizer.pkl"):
    """Save vectorizer to disk."""
    path = os.path.join(config.MODEL_DIR, filename)
    joblib.dump(vectorizer, path)
    print(f"💾 Vectorizer saved → {path}")


def load_vectorizer(filename: str = "tfidf_vectorizer.pkl") -> TfidfVectorizer:
    """Load vectorizer from disk."""
    path = os.path.join(config.MODEL_DIR, filename)
    return joblib.load(path)
