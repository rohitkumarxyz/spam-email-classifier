import pickle
import re

import nltk
from fastapi import FastAPI
from nltk.corpus import stopwords
from pydantic import BaseModel

app = FastAPI(title="Spam Email Classifier")

nltk.download("stopwords", quiet=True)
stop_words = set(stopwords.words("english"))

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))


def clean(text: str) -> str:
    """Same preprocessing pipeline used at training time."""
    text = text.lower()
    text = re.sub(r"^subject:\s*", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return " ".join(word for word in text.split() if word not in stop_words)


class EmailIn(BaseModel):
    text: str


class PredictionOut(BaseModel):
    label: str
    is_spam: bool
    spam_probability: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionOut)
def predict(email: EmailIn):
    vec = vectorizer.transform([clean(email.text)])
    is_spam = bool(model.predict(vec)[0])
    spam_prob = float(model.predict_proba(vec)[0][1])
    return PredictionOut(
        label="spam" if is_spam else "ham",
        is_spam=is_spam,
        spam_probability=round(spam_prob, 4),
    )
