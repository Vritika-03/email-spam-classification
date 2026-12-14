import re
import joblib
import streamlit as st
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

stemmer = PorterStemmer()
stop_words = ENGLISH_STOP_WORDS.union({"subject"})

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z]+", " ", text)
    words = text.split()
    words = [stemmer.stem(w) for w in words if w not in stop_words and len(w) > 2]
    return " ".join(words)

tfidf, model = joblib.load("spam_model.joblib")

st.title("📮 Email Spam Checker")
email = st.text_area("Paste an email here", height=220)

if st.button("Check email"):
    cleaned = clean_text(email)
    if not cleaned:
        st.warning("Please enter some English text.")
    elif model.predict(tfidf.transform([cleaned]))[0] == 1:
        st.error("This email is SPAM")
    else:
        st.success("This email is NOT spam")