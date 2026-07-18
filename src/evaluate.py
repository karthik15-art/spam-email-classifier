from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


def evaluate_model(model, X_test, y_test, name: str = "") -> dict:
    preds = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds, zero_division=0),
        "recall": recall_score(y_test, preds, zero_division=0),
        "f1": f1_score(y_test, preds, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, preds),
    }

    if name:
        print(f"\n=== {name} ===")
        print(f"Accuracy:  {metrics['accuracy']:.3f}")
        print(f"Precision: {metrics['precision']:.3f}  (of emails flagged spam, how many really were)")
        print(f"Recall:    {metrics['recall']:.3f}  (of actual spam, how many were caught)")
        print(f"F1 score:  {metrics['f1']:.3f}")
        print("Confusion matrix [[TN, FP], [FN, TP]]:")
        print(metrics["confusion_matrix"])

    return metrics

def pick_best_model(results: dict):
    best_name = max(results, key=lambda n: results[n]["f1"])
    return best_name, results[best_name]
