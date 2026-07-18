from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC


def get_models() -> dict:
    return {
        "Naive Bayes": MultinomialNB(),
        "SVM (Linear)": LinearSVC(),
    }


def train_models(models: dict, X_train, y_train) -> dict:
    for name, model in models.items():
        model.fit(X_train, y_train)
    return models
