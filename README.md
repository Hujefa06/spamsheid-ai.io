# 🛡️ SpamShield AI

Detect spam emails and SMS messages instantly using TF-IDF and Multinomial Naive Bayes in an interactive Streamlit web app.

## Features
- Real-time classification of pasted email or SMS text as **SPAM 🚫** or **LEGITIMATE ✅**
- Confidence percentage display with a visual progress bar
- Top 5 suspicious spam-triggering keyword extraction using Naive Bayes log-probability ratios
- Built-in sidebar examples (**Spam Example**, **Ham Example**, **Clear**) for instant testing
- Offline-capable training fallback with synthetic spam/ham samples if dataset download is unavailable

## Tech Stack
- Python 3.10+
- Streamlit
- scikit-learn (`TfidfVectorizer`, `MultinomialNB`, `ENGLISH_STOP_WORDS`)
- pandas & numpy
- pickle

## How to Run Locally

```bash
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

## Offline Usage
- After the first `python train_model.py` (which downloads the dataset once and saves `model.pkl` and `vectorizer.pkl`), the app runs fully offline using those saved artifacts.
- No internet connection is needed to use the Streamlit app locally after that.

## Dataset
- Source: [SMS Spam Collection (PyCon 2016 Tutorial)](https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv)
- Test Accuracy: **~97%** (80/20 train/test split, `random_state=42`)

## Live Demo
- *Coming soon — deploy to Streamlit Community Cloud in Part 2.*
