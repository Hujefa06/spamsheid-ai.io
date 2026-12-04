# SpamShield AI 🛡️

[![Click here to try the Live App](https://img.shields.io/badge/🚀_Click_here_to_try_the_Live_App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://spamsheid-aiio-6wfsgcddnaaz3ptbappdrax.streamlit.app/)

**Live Demo:** https://spamsheid-aiio-6wfsgcddnaaz3ptbappdrax.streamlit.app/

An interactive machine learning web application built with **Streamlit** and **scikit-learn** that classifies pasted emails and SMS messages as **Legitimate Email ✅** or **SPAM Detected 🚫** in real time, complete with a confidence meter and top suspicious keyword highlighting.

---

## Preview

### SpamShield AI – Application Screenshot

![SpamShield AI Application](ETA%20Capstone%20.png)

### Additional Project Screenshot

![SpamShield AI Screenshot 2](ETA%20Capstone%20pic%202.png)

---

## Features

- **Instant Classification:** Paste any email or SMS text and get an immediate **Legitimate Email ✅** or **SPAM Detected 🚫** verdict.
- **Confidence Score & Progress Bar:** Displays prediction probability from `MultinomialNB` alongside a visual progress bar.
- **Suspicious Keyword Highlighting:** Surfaces up to the top 5 spam-triggering words/bigrams found in the message using Naive Bayes log-probability ratios.
- **Built-in Examples:** Test immediately using the sidebar **Spam Example**, **Ham Example**, and **Clear** controls.
- **Offline Ready:** After initial training, runs completely offline from the saved `model.pkl` and `vectorizer.pkl` artifacts.

---

## Tech Stack

- **Frontend:** Streamlit
- **ML & NLP:** scikit-learn (`TfidfVectorizer` with 1–2 n-grams, `MultinomialNB`, `ENGLISH_STOP_WORDS`)
- **Data Processing:** pandas, numpy, pickle (Python 3.10+)

---

## Model Performance

Trained on the [SMS Spam Collection dataset](https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv) (5,572 messages, 80/20 train/test split with `random_state=42`):

| Metric | Score |
| :--- | :--- |
| **Accuracy** | **98.21%** |
| **Precision** | **99.24%** |
| **Recall** | **87.25%** |
| **F1 Score** | **92.86%** |

---

## Run Locally

```bash
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

*(If `streamlit` is not on your `PATH`, run `python -m streamlit run app.py`.)*

## Offline Usage

- Running `python train_model.py` downloads the dataset once and saves `model.pkl` and `vectorizer.pkl` locally (with a built-in synthetic fallback if offline).
- Once generated, `app.py` runs **100% offline** with no external API calls or internet required.
