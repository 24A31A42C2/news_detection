"""
Pipeline — End-to-End Training & Evaluation
---------------------------------------------
Run this script to:
  1. Load & preprocess the dataset
  2. Vectorize with TF-IDF
  3. Train Naive Bayes & Logistic Regression
  4. Evaluate both models
  5. Tune the best model via GridSearchCV
  6. Generate all visualizations
  7. Save artifacts (models, vectorizer, plots)
"""

import numpy as np

import config
from data_loader import load_dataset, split_data
from preprocessing import preprocess_corpus
from feature_engineering import (
    build_tfidf_vectorizer,
    fit_transform_features,
    transform_features,
    save_vectorizer,
)
from models import get_models, train_model, tune_model, save_model
from evaluation import (
    evaluate_model,
    print_metrics,
    print_full_report,
    plot_confusion_matrix,
    plot_model_comparison,
    plot_wordcloud,
    plot_top_features,
    plot_class_distribution,
)


def main():
    print("\n" + "=" * 60)
    print("  🧠 20 NEWSGROUPS TEXT CLASSIFICATION PIPELINE")
    print("=" * 60 + "\n")

    # ── 1. Load dataset ────────────────────────────
    data = load_dataset()
    target_names = data.target_names

    # ── 2. Split data ──────────────────────────────
    X_train_raw, X_test_raw, y_train, y_test = split_data(data.data, data.target)

    # ── 3. Preprocess ──────────────────────────────
    X_train_clean = preprocess_corpus(X_train_raw)
    X_test_clean = preprocess_corpus(X_test_raw)

    # ── 4. TF-IDF Vectorization ────────────────────
    vectorizer = build_tfidf_vectorizer()
    X_train = fit_transform_features(vectorizer, X_train_clean)
    X_test = transform_features(vectorizer, X_test_clean)

    # ── 5. Class distribution ──────────────────────
    plot_class_distribution(data.target, target_names)

    # ── 6. Word clouds (3 sample categories) ───────
    print("\n☁️  Generating word clouds for sample categories ...\n")
    sample_categories = [0, 4, 15]  # alt.atheism, comp.sys.mac.hardware, soc.religion.christian
    for cat_idx in sample_categories:
        cat_docs = [doc for doc, label in zip(X_train_clean, y_train) if label == cat_idx]
        if cat_docs:
            plot_wordcloud(cat_docs, target_names[cat_idx])

    # ── 7. Train & evaluate models ─────────────────
    models = get_models()
    all_metrics = []
    trained_models = {}

    for name, model in models.items():
        fitted_model, elapsed = train_model(model, X_train, y_train, model_name=name)
        trained_models[name] = fitted_model

        metrics = evaluate_model(fitted_model, X_test, y_test, model_name=name)
        metrics["train_time"] = elapsed
        all_metrics.append(metrics)

        print_metrics(metrics)
        print_full_report(y_test, metrics["y_pred"], target_names)
        plot_confusion_matrix(y_test, metrics["y_pred"], target_names, name)

    # ── 8. Model comparison chart ──────────────────
    plot_model_comparison(all_metrics)

    # ── 9. Identify best model & tune ──────────────
    best = max(all_metrics, key=lambda m: m["accuracy"])
    print(f"\n🏆 Best model: {best['model']}  (accuracy = {best['accuracy']:.4f})")

    if best["model"] == "Logistic Regression":
        print("\n🔧 Tuning Logistic Regression ...\n")
        tuned_model, tune_results = tune_model(
            LogisticRegression(**{k: v for k, v in config.LR_PARAMS.items() if k != "C"}),
            X_train, y_train,
            config.LR_TUNE_GRID,
            model_name="Logistic Regression",
        )
        # Re-evaluate tuned model
        tuned_metrics = evaluate_model(tuned_model, X_test, y_test, "Logistic Regression (Tuned)")
        print_metrics(tuned_metrics)
        print_full_report(y_test, tuned_metrics["y_pred"], target_names)
        plot_confusion_matrix(y_test, tuned_metrics["y_pred"], target_names, "Logistic Regression (Tuned)")

        # Top features plot
        plot_top_features(vectorizer, tuned_model, target_names)

        # Save tuned model as best
        save_model(tuned_model, "best_model.pkl")
    else:
        print("\n🔧 Tuning Multinomial Naive Bayes ...\n")
        from sklearn.naive_bayes import MultinomialNB
        tuned_model, tune_results = tune_model(
            MultinomialNB(),
            X_train, y_train,
            config.NB_TUNE_GRID,
            model_name="Multinomial Naive Bayes",
        )
        tuned_metrics = evaluate_model(tuned_model, X_test, y_test, "Multinomial NB (Tuned)")
        print_metrics(tuned_metrics)
        print_full_report(y_test, tuned_metrics["y_pred"], target_names)
        plot_confusion_matrix(y_test, tuned_metrics["y_pred"], target_names, "Multinomial NB (Tuned)")

        save_model(tuned_model, "best_model.pkl")

    # Also save the LR model for top-features in Streamlit
    if "Logistic Regression" in trained_models:
        save_model(trained_models["Logistic Regression"], "logistic_regression.pkl")
        plot_top_features(vectorizer, trained_models["Logistic Regression"], target_names)

    # ── 10. Save vectorizer ────────────────────────
    save_vectorizer(vectorizer)

    # ── 11. Save target names ──────────────────────
    import joblib, os
    joblib.dump(target_names, os.path.join(config.MODEL_DIR, "target_names.pkl"))
    print(f"💾 Target names saved → {os.path.join(config.MODEL_DIR, 'target_names.pkl')}")

    # ── Summary ────────────────────────────────────
    print("\n" + "=" * 60)
    print("  ✅ PIPELINE COMPLETE")
    print("=" * 60)
    print(f"\n  📁 Models saved in : {config.MODEL_DIR}")
    print(f"  📁 Plots saved in  : {config.PLOT_DIR}")
    print(f"\n  🚀 Run the Streamlit app:")
    print(f"     streamlit run app.py\n")


# Need this import for the tuning section
from sklearn.linear_model import LogisticRegression


if __name__ == "__main__":
    main()
