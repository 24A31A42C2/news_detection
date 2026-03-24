"""
Streamlit App — Real-Time News Category Classifier
----------------------------------------------------
Run:  streamlit run app.py
"""

import os
import re
import streamlit as st
import numpy as np
import joblib

# ── Page Config ────────────────────────────────
st.set_page_config(
    page_title="📰 News Category Classifier",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    .main { font-family: 'Inter', sans-serif; }

    .stApp {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    }

    .hero-title {
        text-align: center;
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(90deg, #667eea, #764ba2, #f093fb);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }

    .hero-subtitle {
        text-align: center;
        color: #a0aec0;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }

    .prediction-card {
        background: linear-gradient(135deg, rgba(102,126,234,0.15), rgba(118,75,162,0.15));
        border: 2px solid rgba(102,126,234,0.4);
        border-radius: 16px;
        padding: 2rem;
        backdrop-filter: blur(10px);
        margin: 1rem 0;
        text-align: center;
    }

    .pred-label {
        font-size: 1.6rem;
        font-weight: 700;
        color: #667eea;
    }

    .pred-description {
        color: #a0aec0;
        font-size: 0.95rem;
        margin-top: 0.5rem;
    }

    .confidence-item {
        background: rgba(255,255,255,0.06);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 10px;
        padding: 0.5rem 1rem;
        margin: 0.3rem 0;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }

    .how-it-works {
        background: rgba(255,255,255,0.04);
        border-radius: 12px;
        padding: 1.2rem;
        border: 1px solid rgba(255,255,255,0.06);
        margin-top: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# ── Paths ──────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "outputs", "models")

# ── Category descriptions for friendly output ──
CATEGORY_INFO = {
    "alt.atheism": "🔭 Discussion about atheism",
    "comp.graphics": "🎨 Computer graphics",
    "comp.os.ms-windows.misc": "🪟 Windows OS discussion",
    "comp.sys.ibm.pc.hardware": "🖥️ IBM PC hardware",
    "comp.sys.mac.hardware": "🍎 Mac hardware",
    "comp.windows.x": "🖼️ X Window System",
    "misc.forsale": "🏷️ Items for sale",
    "rec.autos": "🚗 Automobiles",
    "rec.motorcycles": "🏍️ Motorcycles",
    "rec.sport.baseball": "⚾ Baseball",
    "rec.sport.hockey": "🏒 Hockey",
    "sci.crypt": "🔐 Cryptography",
    "sci.electronics": "⚡ Electronics",
    "sci.med": "🏥 Medicine",
    "sci.space": "🚀 Space science",
    "soc.religion.christian": "✝️ Christianity",
    "talk.politics.guns": "🔫 Gun politics",
    "talk.politics.mideast": "🌍 Middle East politics",
    "talk.politics.misc": "🗳️ General politics",
    "talk.religion.misc": "🙏 General religion",
}


@st.cache_resource
def load_artifacts():
    """Load saved model, vectorizer, and target names."""
    model = joblib.load(os.path.join(MODEL_DIR, "best_model.pkl"))
    vectorizer = joblib.load(os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
    target_names = joblib.load(os.path.join(MODEL_DIR, "target_names.pkl"))
    return model, vectorizer, target_names


def clean_text(text: str) -> str:
    """Clean input text (same preprocessing as training pipeline)."""
    text = text.lower()
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def classify_text(text, model, vectorizer, target_names):
    """Classify text and return prediction + confidence scores."""
    cleaned = clean_text(text)
    X = vectorizer.transform([cleaned])

    prediction = model.predict(X)[0]
    predicted_name = target_names[prediction]

    # Get confidence scores
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X)[0]
        exp_scores = np.exp(scores - np.max(scores))
        probs = exp_scores / exp_scores.sum()
    else:
        probs = None

    return predicted_name, probs, target_names


# ── Main App ───────────────────────────────────
def main():
    # Hero Section
    st.markdown('<h1 class="hero-title">🧠 News Category Classifier</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-subtitle">Type or paste any text below → Get instant category prediction</p>',
        unsafe_allow_html=True,
    )

    # Check if model files exist
    if not os.path.exists(os.path.join(MODEL_DIR, "best_model.pkl")):
        st.error("⚠️ No trained model found! Run `python pipeline.py` first to train the models.")
        st.stop()

    model, vectorizer, target_names = load_artifacts()

    # ── Sidebar ────────────────────────────────
    with st.sidebar:
        st.markdown("### 🧠 How It Works")
        st.markdown("""
        1. **You type** any text (news, email, query)
        2. **Text is cleaned** (remove noise, lowercase)
        3. **TF-IDF converts** text → numbers
        4. **ML model predicts** the category
        5. **You see** the result with confidence %
        """)
        st.markdown("---")
        st.markdown("### 📂 All 20 Categories")
        for name in target_names:
            info = CATEGORY_INFO.get(name, name)
            st.markdown(f"- {info}")

    # ── Initialize session state for text input ──
    if "input_text" not in st.session_state:
        st.session_state["input_text"] = ""

    # ── Sample buttons ─────────────────────────
    st.markdown("### 💡 Try a Sample (click any button):")
    sample_cols = st.columns(5)
    samples = {
        "🚀 Space": "NASA launched a new satellite to study the atmosphere of Mars using advanced spectroscopy instruments and telescopes.",
        "💻 Windows": "The new Windows update includes patches for critical security vulnerabilities in the kernel and display driver subsystem.",
        "⚾ Baseball": "The Yankees won the championship series with a dramatic grand slam home run in the bottom of the ninth inning.",
        "🏥 Medicine": "Researchers discovered a new treatment for diabetes that uses gene therapy to restore insulin production in patients.",
        "🔐 Crypto": "The RSA encryption algorithm uses prime factorization to secure data transmission between computers over the network.",
    }
    for col, (label, text) in zip(sample_cols, samples.items()):
        if col.button(label, use_container_width=True):
            st.session_state["input_text"] = text

    # ── Main Input Box ─────────────────────────
    st.markdown("---")
    st.markdown("### ✍️ Enter Your Text Below:")
    user_text = st.text_area(
        "Type or paste any text — news article, email, social media post, question, etc.",
        value=st.session_state.get("input_text", ""),
        height=180,
        placeholder="Example: NASA successfully launched the Artemis mission to the Moon using the Space Launch System rocket...",
        key="text_input_box",
    )

    # ── Classify Button ────────────────────────
    classify_clicked = st.button("🔍 Classify Text", type="primary", use_container_width=True)

    # ── Show Results ───────────────────────────
    if classify_clicked and user_text and user_text.strip():
        st.markdown("---")

        predicted_name, probs, names = classify_text(user_text, model, vectorizer, target_names)
        description = CATEGORY_INFO.get(predicted_name, predicted_name)

        # Prediction Card
        st.markdown(f"""
        <div class="prediction-card">
            <div class="pred-label">📌 Predicted Category: {predicted_name}</div>
            <div class="pred-description">{description}</div>
        </div>
        """, unsafe_allow_html=True)

        # Top-5 Confidence
        if probs is not None:
            st.markdown("#### 📊 Top 5 Predictions by Confidence:")
            top5_idx = np.argsort(probs)[::-1][:5]

            for rank, idx in enumerate(top5_idx, 1):
                pct = probs[idx] * 100
                medals = {1: "🥇", 2: "🥈", 3: "🥉"}
                medal = medals.get(rank, f"  {rank}.")
                cat_name = target_names[idx]

                col_name, col_bar, col_pct = st.columns([3, 5, 1])
                with col_name:
                    st.markdown(f"**{medal} {cat_name}**")
                with col_bar:
                    st.progress(min(pct / 100, 1.0))
                with col_pct:
                    st.markdown(f"**{pct:.1f}%**")

        # Show cleaned text for transparency
        with st.expander("🔍 See cleaned text (what the model sees)"):
            st.code(clean_text(user_text))

    elif classify_clicked:
        st.warning("⚠️ Please enter some text first before clicking Classify!")

    elif not classify_clicked:
        st.info("👆 Enter any text above and click **Classify Text** to see the prediction.")

    # Footer
    st.markdown("---")
    st.markdown(
        '<p style="text-align:center; color:#666; font-size:0.85rem;">'
        '20 Newsgroups Text Classifier • TF-IDF + ML Pipeline • Built with Streamlit'
        '</p>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
