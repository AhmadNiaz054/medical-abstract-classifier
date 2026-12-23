import re, string
from pathlib import Path
import joblib
import nltk
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

for p in ["punkt", "punkt_tab", "stopwords"]:
    nltk.download(p, quiet=True)

folder = Path(__file__).parent
model = joblib.load(folder / "model.pkl")
vectorizer = joblib.load(folder / "vectorizer.pkl")
stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()

# must be the same steps as in the notebook
def preprocess(text):
    text = text.lower()
    text = re.sub(r"http\S+|\d+", " ", text)
    text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in stop_words and len(t) > 1]
    return " ".join(stemmer.stem(t) for t in tokens)

st.title("Medical Abstract Classifier")
text = st.text_area("Enter medical text")
if st.button("Predict"):
    X = vectorizer.transform([preprocess(text)])
    if X.nnz == 0:
        st.warning("Please enter some medical text in English.")
    else:
        st.success(f"Predicted category: {model.predict(X)[0]}")
        st.bar_chart(dict(zip(model.classes_, model.predict_proba(X)[0])))
