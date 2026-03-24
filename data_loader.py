"""
Data Loading Module
-------------------
Fetches the 20 Newsgroups dataset and splits it for training/testing.
"""

from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split

import config


def load_dataset():
    """
    Load the full 20 Newsgroups dataset with metadata removed
    to prevent the model from learning shortcuts.

    Returns
    -------
    data : Bunch
        scikit-learn Bunch with .data (list[str]) and .target (ndarray)
    """
    print("📥 Loading 20 Newsgroups dataset ...")
    data = fetch_20newsgroups(
        subset="all",
        remove=config.DATASET_REMOVE,
        shuffle=True,
        random_state=config.RANDOM_SEED,
    )
    print(f"   ✅ Loaded {len(data.data):,} documents across {len(data.target_names)} categories\n")
    return data


def split_data(texts, labels):
    """
    Stratified train/test split.

    Parameters
    ----------
    texts  : list[str]
    labels : ndarray

    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_SEED,
        stratify=labels,
    )
    print(f"📊 Split → Train: {len(X_train):,}  |  Test: {len(X_test):,}\n")
    return X_train, X_test, y_train, y_test
