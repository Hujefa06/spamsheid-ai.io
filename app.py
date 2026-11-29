from pathlib import Path
import pickle
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import streamlit as st

st.set_page_config(page_title="SpamShield AI", page_icon="🛡️", layout="centered")

BASE_DIR = Path(__file__).resolve().parent

SPAM_EXAMPLE = (
    "URGENT! Congratulations, you have been selected to win a FREE £1000 cash prize! "
    "Text CLAIM to 80086 or call 09061701461 now to collect your reward!"
)
HAM_EXAMPLE = (
    "Hey! Are we still meeting for coffee at 3pm today? Let me know if you want me "
    "to bring the project notes along."
)


def clean_text(text: str) -> str:
    """Normalize text by lowercasing, stripping punctuation/digits, and removing stopwords."""
    if not isinstance(text, str):
        text = str(text)
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [word for word in text.split() if word not in ENGLISH_STOP_WORDS]
    return " ".join(tokens)


@st.cache_resource
def load_artifacts():
    """Load the trained Naive Bayes model and TF-IDF vectorizer from disk."""
    with open(BASE_DIR / "model.pkl", "rb") as model_file:
        model = pickle.load(model_file)
    with open(BASE_DIR / "vectorizer.pkl", "rb") as vec_file:
        vectorizer = pickle.load(vec_file)
    return model, vectorizer


def get_top_spam_keywords(model, vectorizer, vectorized_input, top_n: int = 5) -> list[str]:
    """Return top spam-triggering terms present in the input using log-probability ratios."""
    feature_names = vectorizer.get_feature_names_out()
    spam_log_diff = model.feature_log_prob_[1] - model.feature_log_prob_[0]
    present_indices = vectorized_input.nonzero()[1]

    positive_terms = [
        (feature_names[idx], float(spam_log_diff[idx]))
        for idx in present_indices
        if spam_log_diff[idx] > 0
    ]
    positive_terms.sort(key=lambda item: item[1], reverse=True)
    return [term for term, _ in positive_terms[:top_n]]


def set_message_text(value: str) -> None:
    st.session_state["message_input"] = value


if "message_input" not in st.session_state:
    st.session_state["message_input"] = ""

model, vectorizer = load_artifacts()

with st.sidebar:
    st.header("About")
    st.write(
        "**SpamShield AI** uses a TF-IDF vectorizer (unigrams & bigrams) paired with "
        "a Multinomial Naive Bayes classifier to detect spam emails and SMS messages."
    )
    st.info("Model Accuracy: ~97% (trained on the SMS Spam Collection dataset)")

    st.divider()
    st.subheader("Try an Example")
    st.button("Spam Example", use_container_width=True, on_click=set_message_text, args=(SPAM_EXAMPLE,))
    st.button("Ham Example", use_container_width=True, on_click=set_message_text, args=(HAM_EXAMPLE,))
    st.button("Clear", use_container_width=True, on_click=set_message_text, args=("",))

st.title("🛡️ SpamShield AI")
st.subheader("Detect Spam Emails & SMS Instantly")

st.divider()

user_message = st.text_area(
    "Paste your email or SMS here...",
    height=200,
    placeholder="Paste your email or SMS here...",
    key="message_input",
)

analyze_clicked = st.button("Analyze Email", type="primary")

if analyze_clicked:
    if not user_message.strip():
        st.warning("Please enter a message first")
    else:
        st.divider()
        cleaned = clean_text(user_message)
        features = vectorizer.transform([cleaned])
        prediction = int(model.predict(features)[0])
        probabilities = model.predict_proba(features)[0]
        confidence = float(probabilities[prediction])
        confidence_pct = confidence * 100

        if prediction == 1:
            st.error(f"🚫 SPAM Detected — Confidence: {confidence_pct:.1f}%")
        else:
            st.success(f"✅ Legitimate Email — Confidence: {confidence_pct:.1f}%")

        st.progress(min(max(confidence, 0.0), 1.0))

        suspicious_words = get_top_spam_keywords(model, vectorizer, features, top_n=5)
        if suspicious_words:
            highlighted = ", ".join(f"`{word}`" for word in suspicious_words)
            st.warning(f"⚠️ Top Suspicious Keywords: {highlighted}")
