"""
Evaluation & Visualization Module
-----------------------------------
Metrics, reports, confusion matrices, word clouds, and comparison charts.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from wordcloud import WordCloud

import config


# ──────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────

def evaluate_model(model, X_test, y_test, model_name: str = "Model") -> dict:
    """
    Compute accuracy, precision, recall, F1 for a trained model.
    """
    y_pred = model.predict(X_test)
    metrics = {
        "model": model_name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1_score": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        "y_pred": y_pred,
    }
    return metrics


def print_metrics(metrics: dict):
    """Pretty-print evaluation metrics."""
    print(f"\n{'='*50}")
    print(f"  📊 {metrics['model']}")
    print(f"{'='*50}")
    print(f"  Accuracy  : {metrics['accuracy']:.4f}")
    print(f"  Precision : {metrics['precision']:.4f}")
    print(f"  Recall    : {metrics['recall']:.4f}")
    print(f"  F1-Score  : {metrics['f1_score']:.4f}")
    print(f"{'='*50}\n")


def print_full_report(y_test, y_pred, target_names: list):
    """Print detailed per-class classification report."""
    print("\n📋 Detailed Classification Report:\n")
    print(classification_report(y_test, y_pred, target_names=target_names, zero_division=0))


# ──────────────────────────────────────────────
# Visualizations
# ──────────────────────────────────────────────

def plot_confusion_matrix(y_test, y_pred, target_names: list, model_name: str):
    """
    Generate and save a heatmap confusion matrix.
    """
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(16, 13))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=target_names,
        yticklabels=target_names,
        ax=ax,
        linewidths=0.5,
        linecolor="gray",
    )
    ax.set_xlabel("Predicted", fontsize=13, fontweight="bold")
    ax.set_ylabel("Actual", fontsize=13, fontweight="bold")
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=15, fontweight="bold")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()

    path = os.path.join(config.PLOT_DIR, f"confusion_matrix_{model_name.replace(' ', '_').lower()}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"📈 Confusion matrix saved → {path}")


def plot_model_comparison(all_metrics: list):
    """
    Bar chart comparing models across accuracy, precision, recall, F1.
    """
    model_names = [m["model"] for m in all_metrics]
    metric_names = ["accuracy", "precision", "recall", "f1_score"]
    display_names = ["Accuracy", "Precision", "Recall", "F1-Score"]

    x = np.arange(len(model_names))
    width = 0.18
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#E91E63"]

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, (key, label, color) in enumerate(zip(metric_names, display_names, colors)):
        values = [m[key] for m in all_metrics]
        bars = ax.bar(x + i * width, values, width, label=label, color=color, edgecolor="white")
        # Add value labels on bars
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )

    ax.set_xlabel("Model", fontsize=12, fontweight="bold")
    ax.set_ylabel("Score", fontsize=12, fontweight="bold")
    ax.set_title("Model Comparison — All Metrics", fontsize=14, fontweight="bold")
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(model_names, fontsize=10)
    ax.set_ylim(0, 1.08)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    path = os.path.join(config.PLOT_DIR, "model_comparison.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"📈 Model comparison chart saved → {path}")


def plot_wordcloud(texts: list, category_name: str):
    """
    Generate and save a word cloud for a given category.
    """
    combined = " ".join(texts)
    wc = WordCloud(
        width=1000,
        height=500,
        background_color="white",
        colormap="viridis",
        max_words=150,
        contour_width=1,
        contour_color="steelblue",
    ).generate(combined)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(wc, interpolation="bilinear")
    ax.set_title(f"Word Cloud — {category_name}", fontsize=14, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()

    safe_name = category_name.replace(".", "_").replace(" ", "_").lower()
    path = os.path.join(config.PLOT_DIR, f"wordcloud_{safe_name}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"☁️  Word cloud saved → {path}")


def plot_top_features(vectorizer, model, target_names: list, top_n: int = 15):
    """
    Plot the top TF-IDF features for each class (works with models
    that have .coef_ attribute, e.g. Logistic Regression).
    """
    if not hasattr(model, "coef_"):
        print("⚠️  Model does not have .coef_ — skipping top features plot.")
        return

    feature_names = np.array(vectorizer.get_feature_names_out())
    n_classes = model.coef_.shape[0]

    # Pick 6 representative classes
    step = max(1, n_classes // 6)
    indices = list(range(0, n_classes, step))[:6]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.ravel()

    for idx, class_idx in enumerate(indices):
        ax = axes[idx]
        coefs = model.coef_[class_idx]
        top_idx = np.argsort(coefs)[-top_n:]
        top_features = feature_names[top_idx]
        top_weights = coefs[top_idx]

        ax.barh(range(top_n), top_weights, color="#2196F3", edgecolor="white")
        ax.set_yticks(range(top_n))
        ax.set_yticklabels(top_features, fontsize=8)
        ax.set_title(target_names[class_idx], fontsize=10, fontweight="bold")
        ax.grid(axis="x", alpha=0.3)

    plt.suptitle("Top TF-IDF Features per Category (Logistic Regression)", fontsize=14, fontweight="bold")
    plt.tight_layout()

    path = os.path.join(config.PLOT_DIR, "top_features_per_class.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"📈 Top features plot saved → {path}")


def plot_class_distribution(labels, target_names: list):
    """
    Bar chart of document counts per category.
    """
    unique, counts = np.unique(labels, return_counts=True)
    names = [target_names[i] for i in unique]

    fig, ax = plt.subplots(figsize=(14, 6))
    bars = ax.bar(names, counts, color="#4CAF50", edgecolor="white")
    for bar, cnt in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 10,
                str(cnt), ha="center", fontsize=8, fontweight="bold")

    ax.set_xlabel("Category", fontsize=12, fontweight="bold")
    ax.set_ylabel("Number of Documents", fontsize=12, fontweight="bold")
    ax.set_title("Class Distribution — 20 Newsgroups", fontsize=14, fontweight="bold")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    path = os.path.join(config.PLOT_DIR, "class_distribution.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"📈 Class distribution chart saved → {path}")
