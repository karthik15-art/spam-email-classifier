"""
main.py
-------
Entry point: loads data, trains Naive Bayes + SVM, evaluates both,
saves the best model, and demos predictions on new emails.

Usage:
    python main.py                      # uses data/sample_emails.csv
    python main.py path/to/your_data.csv
"""

import sys
import joblib
from sklearn.model_selection import train_test_split

from src.data_loader import load_data
from src.preprocess import clean_dataframe, build_vectorizer
from src.train import get_models, train_models
from src.evaluate import evaluate_model, pick_best_model
from src.predict import predict_emails

DEFAULT_DATA_PATH = "data/sample_emails.csv"


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DATA_PATH

    # 1. Load and clean data
    df = load_data(csv_path)
    df = clean_dataframe(df)
    print(f"Loaded {len(df)} emails from {csv_path}")

    # 2. Split
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["label"], test_size=0.25, random_state=42, stratify=df["label"]
    )

    # 3. Vectorize
    vectorizer = build_vectorizer()
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # 4. Train
    models = get_models()
    models = train_models(models, X_train_vec, y_train)

    # 5. Evaluate
    results = {}
    for name, model in models.items():
        results[name] = evaluate_model(model, X_test_vec, y_test, name=name)
        results[name]["model"] = model

    # 6. Save best model
    best_name, best_result = pick_best_model(results)
    best_model = best_result["model"]
    print(f"\nBest model: {best_name} (highest F1). Saving model + vectorizer...")

    joblib.dump(best_model, "spam_model.joblib")
    joblib.dump(vectorizer, "tfidf_vectorizer.joblib")
    print("Saved: spam_model.joblib, tfidf_vectorizer.joblib")

    # 7. Demo predictions
    demo_emails = [
        "Click here now to claim your free prize, limited time offer!!!",
        "Hi team, attached is the agenda for tomorrow's 9am meeting.",
    ]
    print("\n=== Predictions on new emails ===")
    for r in predict_emails(demo_emails, model=best_model, vectorizer=vectorizer):
        print(f"[{r['prediction']}] {r['email']}")


if __name__ == "__main__":
    main()
