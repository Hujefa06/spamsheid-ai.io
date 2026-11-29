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

SPAM_SMS_EXAMPLE = (
    "URGENT: Your parcel could not be delivered due to an unpaid fee of $2.99. "
    "Please update your payment details here immediately: http://bit.ly/track-package-now"
)
SPAM_EMAIL_EXAMPLE = (
    "Dear Customer, we detected a login attempt from an unrecognized device. "
    "If this was not you, please secure your account immediately by clicking: "
    "http://secure-bank-login-verify.com"
)
SPAM_PHONE_EXAMPLE = (
    "Congratulations! You've won a $500 gift card. "
    "Call 1-800-555-0199 now to claim your prize before it expires."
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
    if "screenshot_message_input" in st.session_state:
        st.session_state["screenshot_message_input"] = ""


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at 18% 20%, rgba(0, 245, 255, 0.14) 0%, transparent 42%),
                radial-gradient(circle at 82% 75%, rgba(168, 85, 247, 0.2) 0%, transparent 45%),
                linear-gradient(135deg, #0f0c29 0%, #302b63 52%, #24243e 100%);
            background-attachment: fixed;
            color: #f8fafc;
        }
        [data-testid="stHeader"] {
            background: transparent;
        }
        [data-testid="stSidebar"] {
            background: rgba(11, 9, 32, 0.78);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border-right: 1px solid rgba(0, 245, 255, 0.18);
        }
        [data-testid="stSidebar"] * {
            color: #cbd5e1;
        }
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {
            color: #f8fafc;
        }
        [data-testid="stSidebar"] div.stButton > button {
            background: rgba(30, 27, 75, 0.65);
            color: #f8fafc;
            border: 1px solid rgba(0, 245, 255, 0.28);
            border-radius: 12px;
            backdrop-filter: blur(8px);
            transition: all 0.2s ease;
        }
        [data-testid="stSidebar"] div.stButton > button:hover {
            background: rgba(0, 245, 255, 0.16);
            border-color: #00f5ff;
            box-shadow: 0 0 16px rgba(0, 245, 255, 0.28);
            color: #ffffff;
        }
        .block-container {
            margin-top: 1.8rem;
            margin-bottom: 2.5rem;
            padding: 2.2rem 2.2rem 2.4rem 2.2rem;
            max-width: 790px;
            background: rgba(15, 12, 41, 0.56);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(0, 245, 255, 0.24);
            border-radius: 24px;
            box-shadow:
                0 24px 60px rgba(0, 0, 0, 0.55),
                0 0 32px rgba(0, 245, 255, 0.1);
        }
        .hero-badge {
            display: inline-block;
            background: rgba(0, 245, 255, 0.12);
            border: 1px solid rgba(0, 245, 255, 0.45);
            color: #67e8f9;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            padding: 0.35rem 0.9rem;
            border-radius: 999px;
            margin-bottom: 0.85rem;
            box-shadow: 0 0 14px rgba(0, 245, 255, 0.2);
        }
        .hero-title {
            color: #ffffff;
            font-size: 2.6rem;
            font-weight: 800;
            line-height: 1.15;
            margin: 0 0 0.55rem 0;
            letter-spacing: -0.02em;
            text-shadow:
                0 0 14px rgba(0, 245, 255, 0.65),
                0 0 32px rgba(56, 189, 248, 0.35);
        }
        .hero-subtitle {
            color: #cbd5e1;
            font-size: 1.04rem;
            line-height: 1.6;
            margin: 0 0 1.4rem 0;
        }
        /* Tabs styling with neon underline */
        [data-baseweb="tab-list"] {
            gap: 1.25rem;
            border-bottom: 1px solid rgba(148, 163, 184, 0.22);
            margin-bottom: 0.9rem;
        }
        [data-baseweb="tab"] {
            color: #94a3b8 !important;
            font-weight: 600 !important;
            padding: 0.6rem 0.25rem !important;
            background: transparent !important;
        }
        [data-baseweb="tab"][aria-selected="true"] {
            color: #00f5ff !important;
            text-shadow: 0 0 10px rgba(0, 245, 255, 0.45);
        }
        [data-baseweb="tab-highlight"] {
            background: linear-gradient(90deg, #00f5ff 0%, #a855f7 100%) !important;
            height: 3px !important;
            box-shadow: 0 0 12px rgba(0, 245, 255, 0.85);
            border-radius: 999px;
        }
        /* Dark glass text area */
        [data-testid="stTextArea"] > div > div {
            background: rgba(17, 24, 39, 0.68);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(125, 211, 252, 0.28);
            border-radius: 16px;
            box-shadow: inset 0 2px 10px rgba(0, 0, 0, 0.35);
            padding: 0.35rem;
        }
        [data-testid="stTextArea"] textarea {
            background: transparent;
            color: #f8fafc !important;
            caret-color: #00f5ff;
            font-size: 0.98rem;
            line-height: 1.6;
        }
        [data-testid="stTextArea"] textarea::placeholder {
            color: #94a3b8;
        }
        [data-testid="stTextArea"] > div > div:focus-within {
            border-color: #00f5ff;
            box-shadow:
                0 0 0 2px rgba(0, 245, 255, 0.35),
                0 0 22px rgba(0, 245, 255, 0.18);
        }
        [data-testid="stFileUploader"] section {
            background: rgba(17, 24, 39, 0.6);
            border: 1px dashed rgba(0, 245, 255, 0.4);
            border-radius: 16px;
            color: #e2e8f0;
        }
        [data-testid="stFileUploader"] section * {
            color: #e2e8f0;
        }
        /* Neon gradient primary button */
        div.stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #00f5ff 0%, #3b82f6 48%, #a855f7 100%);
            color: #ffffff;
            border: 1px solid rgba(255, 255, 255, 0.35);
            border-radius: 14px;
            padding: 0.85rem 1.4rem;
            font-weight: 800;
            font-size: 1.05rem;
            letter-spacing: 0.02em;
            margin-top: 0.45rem;
            box-shadow:
                0 8px 26px rgba(0, 245, 255, 0.28),
                0 0 22px rgba(168, 85, 247, 0.32);
            transition: transform 0.16s ease, box-shadow 0.16s ease, filter 0.16s ease;
        }
        div.stButton > button[kind="primary"]:hover {
            transform: translateY(-2px);
            filter: brightness(1.1);
            box-shadow:
                0 12px 34px rgba(0, 245, 255, 0.5),
                0 0 30px rgba(168, 85, 247, 0.55);
        }
        div.stButton > button[kind="primary"]:active {
            transform: translateY(0);
        }
        /* Dark glass result dashboard */
        .risk-dashboard {
            display: grid;
            grid-template-columns: 1.5fr 1fr;
            gap: 1rem;
            align-items: stretch;
            margin-top: 0.75rem;
            margin-bottom: 0.9rem;
        }
        .risk-card {
            border-radius: 18px;
            padding: 1.45rem 1.5rem;
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            display: flex;
            flex-direction: column;
            justify-content: center;
        }
        .risk-card-high {
            background: rgba(127, 29, 29, 0.42);
            border: 1px solid rgba(248, 113, 113, 0.52);
            border-left: 6px solid #ff3b5c;
            box-shadow:
                0 14px 36px rgba(0, 0, 0, 0.42),
                0 0 28px rgba(255, 59, 92, 0.28);
        }
        .risk-card-low {
            background: rgba(6, 78, 59, 0.42);
            border: 1px solid rgba(52, 211, 153, 0.52);
            border-left: 6px solid #00f5a0;
            box-shadow:
                0 14px 36px rgba(0, 0, 0, 0.42),
                0 0 28px rgba(0, 245, 160, 0.24);
        }
        .result-icon {
            text-align: center;
            margin-bottom: 0.65rem;
        }
        .result-icon img {
            display: block;
            margin: 0 auto;
            filter: drop-shadow(0 6px 16px rgba(0, 0, 0, 0.45));
        }
        .risk-title-high {
            color: #fecaca;
            font-size: 1.38rem;
            font-weight: 800;
            text-align: center;
            margin: 0 0 0.45rem 0;
            letter-spacing: 0.02em;
            text-shadow: 0 0 14px rgba(255, 59, 92, 0.45);
        }
        .risk-title-low {
            color: #a7f3d0;
            font-size: 1.38rem;
            font-weight: 800;
            text-align: center;
            margin: 0 0 0.45rem 0;
            letter-spacing: 0.02em;
            text-shadow: 0 0 14px rgba(0, 245, 160, 0.45);
        }
        .risk-subtitle {
            color: #e2e8f0;
            font-size: 0.95rem;
            text-align: center;
            margin: 0;
            line-height: 1.5;
        }
        .score-card {
            background: rgba(15, 23, 42, 0.65);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(148, 163, 184, 0.25);
            border-radius: 18px;
            padding: 1.35rem 1.25rem;
            box-shadow: 0 14px 36px rgba(0, 0, 0, 0.4);
            display: flex;
            flex-direction: column;
            justify-content: center;
            align-items: center;
            text-align: center;
        }
        .score-label {
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #94a3b8;
            margin-bottom: 0.4rem;
        }
        .score-value-high {
            font-size: 1.95rem;
            font-weight: 800;
            color: #ff6b81;
            line-height: 1.15;
            margin-bottom: 0.7rem;
            text-shadow: 0 0 14px rgba(255, 59, 92, 0.45);
        }
        .score-value-low {
            font-size: 1.95rem;
            font-weight: 800;
            color: #34d399;
            line-height: 1.15;
            margin-bottom: 0.7rem;
            text-shadow: 0 0 14px rgba(0, 245, 160, 0.45);
        }
        .gauge-track {
            width: 100%;
            height: 10px;
            background: rgba(255, 255, 255, 0.12);
            border-radius: 999px;
            overflow: hidden;
            margin-bottom: 0.7rem;
        }
        .gauge-fill-high {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #f97316 0%, #ff3b5c 100%);
            box-shadow: 0 0 12px rgba(255, 59, 92, 0.65);
        }
        .gauge-fill-low {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #00f5ff 0%, #00f5a0 100%);
            box-shadow: 0 0 12px rgba(0, 245, 160, 0.6);
        }
        .score-confidence {
            font-size: 0.88rem;
            font-weight: 600;
            color: #cbd5e1;
        }
        /* How it works section */
        .how-title {
            color: #f8fafc;
            font-size: 1.25rem;
            font-weight: 700;
            margin: 0.25rem 0 0.9rem 0;
            letter-spacing: 0.01em;
        }
        .how-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.85rem;
        }
        .how-step {
            background: rgba(15, 23, 42, 0.56);
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            border: 1px solid rgba(0, 245, 255, 0.2);
            border-radius: 16px;
            padding: 1.1rem 1rem;
        }
        .how-num {
            display: inline-block;
            font-size: 0.82rem;
            font-weight: 800;
            color: #00f5ff;
            background: rgba(0, 245, 255, 0.12);
            border: 1px solid rgba(0, 245, 255, 0.35);
            padding: 0.2rem 0.55rem;
            border-radius: 8px;
            margin-bottom: 0.55rem;
        }
        .how-text {
            color: #e2e8f0;
            font-size: 0.92rem;
            font-weight: 600;
            line-height: 1.45;
            margin: 0;
        }
        [data-testid="stAlert"] {
            background: rgba(15, 23, 42, 0.72) !important;
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            border-radius: 14px !important;
            border: 1px solid rgba(148, 163, 184, 0.28) !important;
            color: #f8fafc !important;
            box-shadow: 0 10px 26px rgba(0, 0, 0, 0.3);
        }
        [data-testid="stAlert"] * {
            color: #f8fafc !important;
        }
        hr {
            border-color: rgba(148, 163, 184, 0.22) !important;
        }
        @media (max-width: 640px) {
            .block-container {
                padding: 1.4rem 1rem;
            }
            .risk-dashboard,
            .how-grid {
                grid-template-columns: 1fr;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


if "message_input" not in st.session_state:
    st.session_state["message_input"] = ""
if "screenshot_message_input" not in st.session_state:
    st.session_state["screenshot_message_input"] = ""

inject_custom_css()
model, vectorizer = load_artifacts()

with st.sidebar:
    st.header("About this tool")
    st.write(
        "**SpamShield AI** scans suspicious emails, SMS messages, and phone scam alerts "
        "locally using TF-IDF and Multinomial Naive Bayes (~98% test accuracy)."
    )
    st.caption("Runs 100% offline using pre-trained local model artifacts.")

    st.divider()
    st.subheader("Quick Test Examples")
    st.markdown(
        '<div style="text-align: center; margin: 0.35rem 0 0.9rem 0;">'
        '<img src="https://cdn-icons-png.flaticon.com/512/2933/2933245.png" '
        'width="80" alt="Cybersecurity Scan" />'
        "</div>",
        unsafe_allow_html=True,
    )
    st.button(
        "📱 Spam SMS",
        use_container_width=True,
        on_click=set_message_text,
        args=(SPAM_SMS_EXAMPLE,),
    )
    st.button(
        "📧 Spam Email",
        use_container_width=True,
        on_click=set_message_text,
        args=(SPAM_EMAIL_EXAMPLE,),
    )
    st.button(
        "📞 Spam Phone",
        use_container_width=True,
        on_click=set_message_text,
        args=(SPAM_PHONE_EXAMPLE,),
    )

st.markdown('<span class="hero-badge">🛡️ Cyberpunk Threat Scanner</span>', unsafe_allow_html=True)
st.markdown('<h1 class="hero-title">Is this email a threat?</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="hero-subtitle">Paste a suspicious message or upload a screenshot. '
    "We'll evaluate the threat score and highlight red-flag keywords.</p>",
    unsafe_allow_html=True,
)

tab_text, tab_screenshot = st.tabs(["Paste Text", "Upload Screenshot"])

with tab_text:
    user_message = st.text_area(
        "Message or Email Content",
        height=240,
        placeholder="Paste your email or SMS text here...",
        label_visibility="collapsed",
        key="message_input",
    )

with tab_screenshot:
    uploaded_image = st.file_uploader(
        "Upload a screenshot (.png, .jpg, .jpeg)",
        type=["png", "jpg", "jpeg"],
    )
    if uploaded_image is not None:
        st.image(uploaded_image, use_container_width=True)
        st.caption(
            "Note: For accurate ML text analysis, please also paste the text from the screenshot below."
        )
    screenshot_text = st.text_area(
        "Text from Screenshot",
        height=140,
        placeholder="Paste the text from your uploaded screenshot here...",
        label_visibility="collapsed",
        key="screenshot_message_input",
    )

analyze_clicked = st.button("🔍 Analyze for Scams", type="primary", use_container_width=True)

if analyze_clicked:
    active_message = screenshot_text.strip() if screenshot_text.strip() else user_message.strip()
    if not active_message:
        st.warning("Please enter a message first")
    else:
        st.divider()
        cleaned = clean_text(active_message)
        features = vectorizer.transform([cleaned])
        prediction = int(model.predict(features)[0])
        probabilities = model.predict_proba(features)[0]
        confidence = float(probabilities[prediction])
        confidence_pct = confidence * 100
        spam_probability = float(probabilities[1])
        threat_score = max(1, min(99, round(spam_probability * 100)))

        if prediction == 1:
            st.markdown(
                f"""
                <div class="risk-dashboard">
                    <div class="risk-card risk-card-high">
                        <div class="result-icon">
                            <img src="https://cdn-icons-png.flaticon.com/512/564/564619.png" width="100" alt="Spam Warning" />
                        </div>
                        <h3 class="risk-title-high">🚨 SPAM DETECTED</h3>
                        <p class="risk-subtitle">
                            This message contains patterns commonly found in spam or phishing.
                        </p>
                    </div>
                    <div class="score-card">
                        <div class="score-label">Risk Assessment</div>
                        <div class="score-value-high">Threat Score: {threat_score}/100</div>
                        <div class="gauge-track">
                            <div class="gauge-fill-high" style="width: {threat_score}%;"></div>
                        </div>
                        <div class="score-confidence">Model Confidence: {confidence_pct:.1f}%</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(threat_score / 100)
            st.info("What to do now: Be cautious and verify the sender before clicking any links.")
        else:
            st.markdown(
                f"""
                <div class="risk-dashboard">
                    <div class="risk-card risk-card-low">
                        <div class="result-icon">
                            <img src="https://cdn-icons-png.flaticon.com/512/190/190411.png" width="100" alt="Safe Verified" />
                        </div>
                        <h3 class="risk-title-low">✅ LEGITIMATE EMAIL</h3>
                        <p class="risk-subtitle">
                            We couldn't find common spam patterns in this message.
                        </p>
                    </div>
                    <div class="score-card">
                        <div class="score-label">Risk Assessment</div>
                        <div class="score-value-low">Threat Score: {threat_score}/100</div>
                        <div class="gauge-track">
                            <div class="gauge-fill-low" style="width: {threat_score}%;"></div>
                        </div>
                        <div class="score-confidence">Model Confidence: {confidence_pct:.1f}%</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(threat_score / 100)
            st.info("What to do now: This looks safe, but always stay alert.")

        suspicious_words = get_top_spam_keywords(
            model, vectorizer, features, prediction=prediction, top_n=5
        )
        if suspicious_words:
            st.warning(f"⚠️ Suspicious keywords detected: {', '.join(suspicious_words)}")

st.divider()
st.markdown('<h3 class="how-title">How it works</h3>', unsafe_allow_html=True)
st.markdown(
    """
    <div class="how-grid">
        <div class="how-step">
            <span class="how-num">01</span>
            <p class="how-text">Paste Message or Upload Image</p>
        </div>
        <div class="how-step">
            <span class="how-num">02</span>
            <p class="how-text">AI scans for suspicious patterns</p>
        </div>
        <div class="how-step">
            <span class="how-num">03</span>
            <p class="how-text">Review Threat Score and Indicators</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
