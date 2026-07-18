# Spam Email Classifier
## Live Demo: https://emailapppy-efncm7ugtafyujc3btwbvi.streamlit.app/
## Internship Acknowledgment

This project was developed as part of my internship at **Codec Technology**, 
where I was tasked with building a machine learning model to detect and 
filter spam emails. It demonstrates a complete ML workflow — from text 
preprocessing and feature extraction (TF-IDF) to model training (Naive 
Bayes, SVM), evaluation, and deployment as a live web app.
Detects and filters spam emails using text classification (Naive Bayes and
Linear SVM), trained on TF-IDF features extracted from email content.

## Project Structure

```
spam-email-classifier/
├── data/
│   └── sample_emails.csv     # small labeled sample dataset
├── src/
│   ├── data_loader.py        # CSV loading + label normalization
│   ├── preprocess.py         # text cleaning + TF-IDF vectorizer
│   ├── train.py              # model definitions + training
│   ├── evaluate.py           # metrics: accuracy, precision, recall, F1
│   └── predict.py            # classify new/unseen emails
├── main.py                   # end-to-end pipeline entry point
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

Train and evaluate on the built-in sample data:

```bash
python main.py
```

Train on your own dataset (CSV with `label` and `text` columns, label being
`spam`/`ham` or `1`/`0`):

```bash
python main.py path/to/your_data.csv
```

This will:
1. Load and clean the email text
2. Vectorize it with TF-IDF (unigrams + bigrams)
3. Train Naive Bayes and Linear SVM
4. Print accuracy, precision, recall, F1, and confusion matrix for each
5. Save the better-performing model to `spam_model.joblib` and the
   vectorizer to `tfidf_vectorizer.joblib`
6. Run a demo prediction on two new emails

## Classifying new emails after training

```python
from src.predict import predict_emails

results = predict_emails([
    "Congratulations, you've won a free prize! Click here now.",
    "Hey, are we still on for lunch tomorrow?",
])

for r in results:
    print(r["prediction"], "-", r["email"])
```

Or from the command line:

```bash
python -m src.predict
```

## Getting a real dataset

The included `data/sample_emails.csv` has only 20 emails for demonstration.
For real results, download a public dataset such as the **SMS Spam
Collection Dataset** or **Enron-Spam Dataset** (both searchable on Kaggle),
format it to match the `label,text` column structure, and point `main.py`
at it.

## Notes on the approach

- **TF-IDF**: down-weights common words and up-weights distinctive ones,
  performing better than raw word counts for this kind of task.
- **Naive Bayes**: assumes word independence (a simplification, hence
  "naive"), but is fast and a strong classic baseline for text.
- **Linear SVM**: finds the optimal separating boundary between spam and
  ham in high-dimensional TF-IDF space; often edges out Naive Bayes with
  more training data.
- **Precision vs. recall**: for spam filtering, precision often matters
  most — a false positive means a real email gets lost.
