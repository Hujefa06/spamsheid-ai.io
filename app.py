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
    "URGENT NOTICE: Congratulations! Your mobile number has been randomly selected as today's "
    "£1,000 CASH PRIZE winner in our weekly customer reward draw. To claim your free prize "
    "before midnight, reply CLAIM to 80086 or call 09061701461 immediately. Standard msg rates apply."
)
SPAM_EMAIL_EXAMPLE = (
    "Dear Valued Customer,\n\n"
    "URGENT SECURITY ALERT: Our automated fraud system detected unusual login activity on your "
    "online banking account, and your account access has been temporarily limited. You have also "
    "been selected to claim a £500 loyalty cash bonus upon verification.\n\n"
    "Please click http://secure-verify-account-claim.com immediately to confirm your account "
    "details and claim your cash reward, or your account will be permanently suspended within 24 hours.\n\n"
    "Customer Security Team"
)
NORMAL_SMS_EXAMPLE = (
    "Hey! Are we still meeting for lunch at 12:30 today near the downtown café? "
    "I just finished my morning class and I'm walking over now. Let me know if you want me "
    "to grab us a table outside before it gets busy."
)
NORMAL_EMAIL_EXAMPLE = (
    "Hi everyone,\n\n"
    "I've uploaded the updated presentation slides and meeting agenda for tomorrow morning's "
    "project review to our shared folder. Could you please look over the timeline section "
    "before our sync on Friday afternoon and let me know if anything needs adjusting?\n\n"
    "Thanks,\nAlex"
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
            background:
                radial-gradient(circle at 12% 18%, rgba(56, 189, 248, 0.35) 0%, transparent 42%),
                radial-gradient(circle at 88% 15%, rgba(168, 85, 247, 0.38) 0%, transparent 45%),
                radial-gradient(circle at 55% 88%, rgba(34, 211, 238, 0.25) 0%, transparent 48%),
                linear-gradient(135deg, #0f172a 0%, #1e1b4b 45%, #2563eb 82%, #0891b2 100%);
            background-attachment: fixed;
            color: #f8fafc;
        }
        [data-testid="stHeader"] {
            background: transparent;
        }
        [data-testid="stSidebar"] {
            background: rgba(10, 15, 35, 0.72);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border-right: 1px solid rgba(255, 255, 255, 0.14);
        }
        [data-testid="stSidebar"] * {
            color: #e2e8f0;
        }
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {
            color: #ffffff;
        }
        [data-testid="stSidebar"] div.stButton > button {
            background: rgba(255, 255, 255, 0.08);
            color: #f8fafc;
            border: 1px solid rgba(255, 255, 255, 0.18);
            border-radius: 10px;
            backdrop-filter: blur(8px);
            transition: all 0.18s ease;
        }
        [data-testid="stSidebar"] div.stButton > button:hover {
            background: rgba(56, 189, 248, 0.22);
            border-color: rgba(125, 211, 252, 0.55);
            color: #ffffff;
        }
        .block-container {
            padding-top: 2.5rem;
            padding-bottom: 3rem;
            max-width: 760px;
        }
        .hero-badge {
            display: inline-block;
            background: rgba(255, 255, 255, 0.14);
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            border: 1px solid rgba(186, 230, 253, 0.4);
            color: #e0f2fe;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            padding: 0.35rem 0.85rem;
            border-radius: 999px;
            margin-bottom: 0.85rem;
        }
        .hero-title {
            color: #ffffff;
            font-size: 2.55rem;
            font-weight: 800;
            line-height: 1.15;
            margin: 0 0 0.55rem 0;
            letter-spacing: -0.02em;
            text-shadow: 0 4px 20px rgba(15, 23, 42, 0.35);
        }
        .hero-subtitle {
            color: #e2e8f0;
            font-size: 1.06rem;
            line-height: 1.55;
            margin: 0 0 1.6rem 0;
        }
        [data-testid="stTextArea"] > div > div {
            background: rgba(255, 255, 255, 0.84);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.55);
            border-radius: 16px;
            box-shadow: 0 12px 32px rgba(15, 23, 42, 0.25);
            padding: 0.35rem;
        }
        [data-testid="stTextArea"] textarea {
            background: transparent;
            color: #0f172a;
            font-size: 1rem;
            line-height: 1.6;
        }
        [data-testid="stTextArea"] textarea::placeholder {
            color: #64748b;
        }
        [data-testid="stTextArea"] > div > div:focus-within {
            border-color: #38bdf8;
            box-shadow:
                0 0 0 3px rgba(56, 189, 248, 0.35),
                0 14px 36px rgba(15, 23, 42, 0.3);
        }
        div.stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #00c6ff 0%, #3b82f6 45%, #8b5cf6 100%);
            color: #ffffff;
            border: 1px solid rgba(255, 255, 255, 0.35);
            border-radius: 14px;
            padding: 0.8rem 1.35rem;
            font-weight: 700;
            font-size: 1.05rem;
            letter-spacing: 0.01em;
            box-shadow:
                0 10px 28px rgba(59, 130, 246, 0.45),
                0 0 18px rgba(139, 92, 246, 0.35);
            transition: transform 0.16s ease, box-shadow 0.16s ease, filter 0.16s ease;
        }
        div.stButton > button[kind="primary"]:hover {
            transform: translateY(-2px);
            filter: brightness(1.08);
            box-shadow:
                0 14px 34px rgba(59, 130, 246, 0.6),
                0 0 26px rgba(139, 92, 246, 0.5);
        }
        div.stButton > button[kind="primary"]:active {
            transform: translateY(0);
        }
        .risk-dashboard {
            display: grid;
            grid-template-columns: 1.55fr 1fr;
            gap: 1rem;
            align-items: stretch;
            margin-top: 0.75rem;
            margin-bottom: 0.9rem;
        }
        .risk-card {
            border-radius: 18px;
            padding: 1.4rem 1.5rem;
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            display: flex;
            flex-direction: column;
            justify-content: center;
        }
        .risk-card-high {
            background: rgba(255, 245, 245, 0.92);
            border: 1px solid rgba(254, 202, 202, 0.95);
            border-left: 7px solid #ef4444;
            box-shadow:
                0 14px 36px rgba(15, 23, 42, 0.28),
                0 0 24px rgba(239, 68, 68, 0.28);
        }
        .risk-card-low {
            background: rgba(240, 253, 244, 0.92);
            border: 1px solid rgba(187, 247, 208, 0.95);
            border-left: 7px solid #10b981;
            box-shadow:
                0 14px 36px rgba(15, 23, 42, 0.28),
                0 0 24px rgba(16, 185, 129, 0.26);
        }
        .result-icon {
            text-align: center;
            margin-bottom: 0.65rem;
        }
        .result-icon img {
            display: block;
            margin: 0 auto;
        }
        .risk-title-high {
            color: #991b1b;
            font-size: 1.38rem;
            font-weight: 800;
            text-align: center;
            margin: 0 0 0.45rem 0;
            letter-spacing: 0.01em;
        }
        .risk-title-low {
            color: #065f46;
            font-size: 1.38rem;
            font-weight: 800;
            text-align: center;
            margin: 0 0 0.45rem 0;
            letter-spacing: 0.01em;
        }
        .risk-subtitle {
            color: #1e293b;
            font-size: 0.95rem;
            text-align: center;
            margin: 0;
            line-height: 1.5;
        }
        .score-card {
            background: rgba(255, 255, 255, 0.9);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.65);
            border-radius: 18px;
            padding: 1.3rem 1.25rem;
            box-shadow: 0 14px 36px rgba(15, 23, 42, 0.24);
            display: flex;
            flex-direction: column;
            justify-content: center;
            align-items: center;
            text-align: center;
        }
        .score-label {
            font-size: 0.8rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #475569;
            margin-bottom: 0.35rem;
        }
        .score-value-high {
            font-size: 2.1rem;
            font-weight: 800;
            color: #dc2626;
            line-height: 1.1;
            margin-bottom: 0.65rem;
        }
        .score-value-low {
            font-size: 2.1rem;
            font-weight: 800;
            color: #059669;
            line-height: 1.1;
            margin-bottom: 0.65rem;
        }
        .gauge-track {
            width: 100%;
            height: 10px;
            background: #e2e8f0;
            border-radius: 999px;
            overflow: hidden;
            margin-bottom: 0.65rem;
        }
        .gauge-fill-high {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #f97316 0%, #dc2626 100%);
        }
        .gauge-fill-low {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #34d399 0%, #059669 100%);
        }
        .score-confidence {
            font-size: 0.86rem;
            font-weight: 600;
            color: #334155;
        }
        @media (max-width: 640px) {
            .risk-dashboard {
                grid-template-columns: 1fr;
            }
        }
        [data-testid="stAlert"] {
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            border-radius: 14px !important;
            box-shadow: 0 10px 26px rgba(15, 23, 42, 0.22);
        }
        hr {
            border-color: rgba(255, 255, 255, 0.2) !important;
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
        "✅ Normal SMS",
        use_container_width=True,
        on_click=set_message_text,
        args=(NORMAL_SMS_EXAMPLE,),
    )
    st.button(
        "💼 Normal Email",
        use_container_width=True,
        on_click=set_message_text,
        args=(NORMAL_EMAIL_EXAMPLE,),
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
