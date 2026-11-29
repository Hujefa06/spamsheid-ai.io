from pathlib import Path
import pickle
import re
import subprocess
import sys

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
VECTORIZER_PATH = BASE_DIR / "vectorizer.pkl"

if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
    subprocess.run([sys.executable, str(BASE_DIR / "train_model.py")], check=True)

st.set_page_config(page_title="Spam & Scam Detector", page_icon="🛡️", layout="centered")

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
    with open(MODEL_PATH, "rb") as model_file:
        model = pickle.load(model_file)
    with open(VECTORIZER_PATH, "rb") as vec_file:
        vectorizer = pickle.load(vec_file)
    return model, vectorizer


def get_top_spam_keywords(
    model, vectorizer, vectorized_input, prediction: int, top_n: int = 5
) -> list[str]:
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
    if positive_terms:
        return [term for term, _ in positive_terms[:top_n]]

    if prediction == 1 and len(present_indices) > 0:
        fallback_terms = [
            (feature_names[idx], float(spam_log_diff[idx])) for idx in present_indices
        ]
        fallback_terms.sort(key=lambda item: item[1], reverse=True)
        return [term for term, _ in fallback_terms[:top_n]]

    return []


def set_message_text(value: str) -> None:
    st.session_state["message_input"] = value


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #f8f9fa;
        }
        [data-testid="stSidebar"] {
            background-color: #ffffff;
            border-right: 1px solid #e2e8f0;
        }
        .block-container {
            padding-top: 2.5rem;
            padding-bottom: 3rem;
            max-width: 760px;
        }
        .hero-badge {
            display: inline-block;
            background-color: #e0f2fe;
            color: #0369a1;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            padding: 0.3rem 0.75rem;
            border-radius: 999px;
            margin-bottom: 0.75rem;
        }
        .hero-title {
            color: #0f172a;
            font-size: 2.45rem;
            font-weight: 800;
            line-height: 1.15;
            margin: 0 0 0.5rem 0;
            letter-spacing: -0.02em;
        }
        .hero-subtitle {
            color: #475569;
            font-size: 1.05rem;
            line-height: 1.55;
            margin: 0 0 1.5rem 0;
        }
        [data-testid="stTextArea"] > div > div {
            background-color: #ffffff;
            border: 1px solid #cbd5e1;
            border-radius: 12px;
            box-shadow: 0 4px 18px rgba(15, 23, 42, 0.06);
            padding: 0.25rem;
        }
        [data-testid="stTextArea"] textarea {
            background-color: #ffffff;
            color: #0f172a;
            font-size: 0.98rem;
            line-height: 1.55;
        }
        [data-testid="stTextArea"] > div > div:focus-within {
            border-color: #2563eb;
            box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.14);
        }
        div.stButton > button[kind="primary"] {
            background-color: #0f172a;
            color: #ffffff;
            border: none;
            border-radius: 10px;
            padding: 0.7rem 1.25rem;
            font-weight: 600;
            font-size: 1rem;
            box-shadow: 0 4px 12px rgba(15, 23, 42, 0.14);
            transition: all 0.15s ease;
        }
        div.stButton > button[kind="primary"]:hover {
            background-color: #1e293b;
            box-shadow: 0 6px 16px rgba(15, 23, 42, 0.2);
        }
        .risk-card {
            border-radius: 14px;
            padding: 1.35rem 1.5rem;
            margin-top: 0.75rem;
            margin-bottom: 0.85rem;
            box-shadow: 0 6px 20px rgba(15, 23, 42, 0.06);
        }
        .risk-card-high {
            background: linear-gradient(135deg, #fef2f2 0%, #fff7ed 100%);
            border: 1px solid #fecaca;
            border-left: 6px solid #dc2626;
        }
        .risk-card-low {
            background: linear-gradient(135deg, #f0fdf4 0%, #ecfdf5 100%);
            border: 1px solid #bbf7d0;
            border-left: 6px solid #16a34a;
        }
        .risk-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-bottom: 0.45rem;
        }
        .risk-title-high {
            color: #991b1b;
            font-size: 1.35rem;
            font-weight: 800;
            margin: 0;
        }
        .risk-title-low {
            color: #166534;
            font-size: 1.35rem;
            font-weight: 800;
            margin: 0;
        }
        .confidence-pill-high {
            background-color: #fee2e2;
            color: #991b1b;
            font-weight: 700;
            font-size: 0.88rem;
            padding: 0.3rem 0.75rem;
            border-radius: 999px;
            border: 1px solid #fca5a5;
        }
        .confidence-pill-low {
            background-color: #dcfce7;
            color: #166534;
            font-weight: 700;
            font-size: 0.88rem;
            padding: 0.3rem 0.75rem;
            border-radius: 999px;
            border: 1px solid #86efac;
        }
        .risk-subtitle {
            color: #334155;
            font-size: 0.98rem;
            margin: 0;
            line-height: 1.5;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


if "message_input" not in st.session_state:
    st.session_state["message_input"] = ""

inject_custom_css()
model, vectorizer = load_artifacts()

with st.sidebar:
    st.header("About this tool")
    st.write(
        "**SpamShield AI** scans emails and SMS messages locally using a TF-IDF "
        "vectorizer and Multinomial Naive Bayes classifier (~98% test accuracy)."
    )
    st.caption("Runs 100% offline using pre-trained local model artifacts.")

    st.divider()
    st.subheader("Quick Test Examples")
    st.button(
        "Spam Example",
        use_container_width=True,
        on_click=set_message_text,
        args=(SPAM_EXAMPLE,),
    )
    st.button(
        "Ham Example",
        use_container_width=True,
        on_click=set_message_text,
        args=(HAM_EXAMPLE,),
    )
    st.button(
        "Clear",
        use_container_width=True,
        on_click=set_message_text,
        args=("",),
    )

st.markdown('<span class="hero-badge">🛡️ AI Risk Assessment</span>', unsafe_allow_html=True)
st.markdown('<h1 class="hero-title">Is this email a threat?</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="hero-subtitle">Paste a suspicious message or email. We\'ll tell you '
    "how risky it looks and what to do next.</p>",
    unsafe_allow_html=True,
)

user_message = st.text_area(
    "Message or Email Content",
    height=250,
    placeholder="Paste your email or SMS text here...",
    label_visibility="collapsed",
    key="message_input",
)

analyze_clicked = st.button("🔍 Analyze for Scams", type="primary", use_container_width=True)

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
            st.markdown(
                f"""
                <div class="risk-card risk-card-high">
                    <div class="risk-header">
                        <h3 class="risk-title-high">🔴 High Risk: Potential Spam</h3>
                        <span class="confidence-pill-high">Confidence: {confidence_pct:.1f}%</span>
                    </div>
                    <p class="risk-subtitle">
                        This message contains patterns commonly found in spam or phishing.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(min(max(confidence, 0.0), 1.0))
            st.info("What to do now: Be cautious and verify the sender before clicking any links.")
        else:
            st.markdown(
                f"""
                <div class="risk-card risk-card-low">
                    <div class="risk-header">
                        <h3 class="risk-title-low">✅ Low Risk: Looks Safe</h3>
                        <span class="confidence-pill-low">Confidence: {confidence_pct:.1f}%</span>
                    </div>
                    <p class="risk-subtitle">
                        We couldn't find common spam patterns in this message.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(min(max(confidence, 0.0), 1.0))
            st.info("What to do now: This looks safe, but always stay alert.")

        suspicious_words = get_top_spam_keywords(
            model, vectorizer, features, prediction=prediction, top_n=5
        )
        if suspicious_words:
            st.warning(f"⚠️ Suspicious keywords detected: {', '.join(suspicious_words)}")
