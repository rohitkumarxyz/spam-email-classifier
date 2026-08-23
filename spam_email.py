"""Train the spam classifier and save model.pkl + vectorizer.pkl.

Originally developed in Colab:
https://colab.research.google.com/drive/1FKbLrcXUaxiuna2Pj5rmxCYPJX4FYjJr

Run with:  python spam_email.py
"""

import pickle

import kagglehub
import nltk
from kagglehub import KaggleDatasetAdapter
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB

nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
stop_words = set(stopwords.words("english"))

# Load the dataset
df = kagglehub.dataset_load(
    KaggleDatasetAdapter.PANDAS,
    "jackksoncsie/spam-email-dataset",
    "emails.csv",
)
print(df["spam"].value_counts())

# Preprocessing -- must stay in sync with clean() in app.py
df["text"] = df["text"].str.lower()
df["text"] = df["text"].str.replace(r"^subject:\s*", "", regex=True)
df["text"] = df["text"].str.replace(r"[^a-zA-Z\s]", "", regex=True)
df["text"] = df["text"].str.replace(r"\s+", " ", regex=True)
df = df.drop_duplicates(keep="first")
df["text"] = df["text"].apply(
    lambda x: " ".join(word for word in x.split() if word not in stop_words)
)

# Train / test split
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["spam"], test_size=0.2, random_state=42
)

vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = BernoulliNB()
model.fit(X_train_vec, y_train)

# Evaluate
y_pred = model.predict(X_test_vec)
print(f"Accuracy:  {accuracy_score(y_test, y_pred) * 100:.2f}%")
print(f"Precision: {precision_score(y_test, y_pred) * 100:.2f}%")

pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))
print("Model and vectorizer saved successfully!")
