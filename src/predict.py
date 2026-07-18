import joblib
from src.preprocess import clean_text

MODEL_PATH = "spam_model.joblib"
VECTORIZER_PATH = "tfidf_vectorizer.joblib"


def load_artifacts(model_path: str = MODEL_PATH, vectorizer_path: str = VECTORIZER_PATH):
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    return model, vectorizer


def predict_emails(emails, model=None, vectorizer=None):
    if model is None or vectorizer is None:
        model, vectorizer = load_artifacts()

    cleaned = [clean_text(e) for e in emails]
    vecs = vectorizer.transform(cleaned)
    preds = model.predict(vecs)

    return [
        {"email": email, "prediction": "SPAM" if pred == 1 else "HAM"}
        for email, pred in zip(emails, preds)
    ]


if __name__ == "__main__":
    demo_emails = [
    ]
    results = predict_emails(demo_emails)
    for r in results:
        print(f"[{r['prediction']}] {r['email']}")
