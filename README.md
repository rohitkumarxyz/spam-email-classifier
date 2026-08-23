# Spam Email Classifier API

A spam/ham email classifier served over a REST API. Trained on the
[Kaggle spam email dataset](https://www.kaggle.com/datasets/jackksoncsie/spam-email-dataset)
using TF-IDF features and a Bernoulli Naive Bayes model, and exposed with FastAPI.

## Project structure

| File | Purpose |
|------|---------|
| `app.py` | FastAPI service exposing the model |
| `spam_email.py` | Trains the model and writes the `.pkl` files |
| `model.pkl` | Trained `BernoulliNB` classifier |
| `vectorizer.pkl` | Fitted `TfidfVectorizer` |
| `requirements.txt` | Dependencies |

The trained `.pkl` files are committed so the API runs without retraining.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the API

```bash
uvicorn app:app --reload --port 8000
```

Interactive docs are then available at http://127.0.0.1:8000/docs

## Endpoints

### `GET /health`

```bash
curl http://127.0.0.1:8000/health
```

```json
{ "status": "ok" }
```

### `POST /predict`

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"text":"Subject: WIN a FREE $1000 gift card!!! Click here to claim your prize"}'
```

```json
{
  "label": "ham",
  "is_spam": false,
  "spam_probability": 0.3855
}
```

## Retraining

```bash
python spam_email.py
```

This re-downloads the dataset, retrains, and overwrites `model.pkl` and
`vectorizer.pkl`.

## Notes

- The `clean()` function in `app.py` mirrors the preprocessing in `spam_email.py`
  exactly (lowercase, strip `Subject:`, drop non-letters, collapse whitespace,
  remove English stopwords). If you change one, change the other, or accuracy
  will silently degrade.
- `scikit-learn` is pinned in `requirements.txt` because pickled models are not
  guaranteed to load across versions.
- The model was trained on long-form emails, so very short inputs have little
  overlapping vocabulary after stopword removal and tend to score as ham.
  `MultinomialNB` is likely a better fit for TF-IDF features than `BernoulliNB`,
  which binarizes them.
# spam-email-classifier
# spam-email-classifier
