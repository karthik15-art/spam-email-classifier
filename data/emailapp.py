import streamlit as st
import joblib
import os
from src.preprocess import clean_text
 
st.set_page_config(page_title="Spam Email Classifier", page_icon="📧", layout="centered")
 
MODEL_PATH = "spam_model.joblib"
VECTORIZER_PATH = "tfidf_vectorizer.joblib"
 
 
@st.cache_resource
def load_artifacts():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
        return None, None
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer
 
 
model, vectorizer = load_artifacts()
 
st.title("📧 Spam Email Classifier")
st.write("Paste an email below and the model will tell you if it's **spam** or **legitimate (ham)**.")
st.caption("Built with TF-IDF + Naive Bayes / SVM (scikit-learn)")
 
if model is None:
    st.error(
        "No trained model found. Run `python main.py` first to train and save "
        "`spam_model.joblib` and `tfidf_vectorizer.joblib`, then restart this app."
    )
else:
    email_text = st.text_area(
        "Email content",
        height=180,
        placeholder="Paste the email text here...",
    )
 
    if st.button("Classify", type="primary"):
        if not email_text.strip():
            st.warning("Please paste some email text first.")
        else:
            cleaned = clean_text(email_text)
            vec = vectorizer.transform([cleaned])
            prediction = model.predict(vec)[0]
 
            if prediction == 1:
                st.error("🚨 **SPAM** — this email shows spam-like patterns.")
            else:
                st.success("✅ **HAM** — this looks like a legitimate email.")
 
    st.divider()
    with st.expander("Try example emails"):
        examples = {
            "Spam example": "Congratulations! You've won a $1000 gift card. Click here to claim now!!!",
            "Ham example": "Hi, can we move our meeting to 4pm tomorrow? Let me know.",
        }
        for label, text in examples.items():
            st.code(text, language=None)
 
st.divider()
st.caption("Project: Spam Email Classifier · Naive Bayes & SVM · scikit-learn · TF-IDF")
 
