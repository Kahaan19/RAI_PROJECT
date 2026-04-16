"""
Fake News Detection System with Confidence Scoring & Responsible AI Principles
===============================================================================

A Streamlit application that classifies news text as Real or Fake using a
pre-trained HuggingFace transformer model (roberta-base-openai-detector).

Responsible AI features include:
  - Confidence scoring with uncertainty warnings
  - Ethical disclaimers about model limitations
  - Simple keyword-based explainability

Author : Kahaan
Course : Responsible AI Coursework
"""

import streamlit as st
from transformers import pipeline
import re
from collections import Counter

# ──────────────────────────────────────────────
# Configuration Constants
# ──────────────────────────────────────────────

MODEL_NAME = "roberta-base-openai-detector"
CONFIDENCE_THRESHOLD = 0.60  # Below this, we flag low confidence

# Common English stop-words to filter out from keyword extraction
STOP_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "need", "dare", "ought",
    "used", "to", "of", "in", "for", "on", "with", "at", "by", "from",
    "as", "into", "through", "during", "before", "after", "above", "below",
    "between", "out", "off", "over", "under", "again", "further", "then",
    "once", "here", "there", "when", "where", "why", "how", "all", "both",
    "each", "few", "more", "most", "other", "some", "such", "no", "nor",
    "not", "only", "own", "same", "so", "than", "too", "very", "just",
    "don", "now", "and", "but", "or", "if", "because", "while", "that",
    "this", "these", "those", "it", "its", "he", "she", "they", "them",
    "his", "her", "their", "we", "you", "i", "me", "my", "our", "your",
    "what", "which", "who", "whom", "said", "also", "about", "up",
}


# ──────────────────────────────────────────────
# Custom CSS for Modern Styling
# ──────────────────────────────────────────────

def inject_custom_css():
    """Inject custom CSS to give the app a polished, modern appearance."""
    st.markdown("""
    <style>
        /* ── Main container ── */
        .main .block-container {
            max-width: 800px;
            padding-top: 2rem;
        }

        /* ── Header styling ── */
        .app-header {
            text-align: center;
            padding: 1.5rem 1rem;
            background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
            border-radius: 12px;
            margin-bottom: 2rem;
            color: white;
        }
        .app-header h1 {
            font-size: 2rem;
            margin-bottom: 0.3rem;
            color: white;
        }
        .app-header p {
            font-size: 1rem;
            opacity: 0.85;
            color: #cfd8dc;
        }

        /* ── Result cards ── */
        .result-card {
            background: #f8f9fa;
            border-left: 5px solid;
            border-radius: 8px;
            padding: 1.2rem 1.5rem;
            margin: 1rem 0;
        }
        .result-card.real {
            border-color: #2ecc71;
        }
        .result-card.fake {
            border-color: #e74c3c;
        }
        .result-card.uncertain {
            border-color: #f39c12;
        }

        /* ── Confidence bar ── */
        .confidence-bar-container {
            background: #e9ecef;
            border-radius: 10px;
            overflow: hidden;
            height: 24px;
            margin: 0.5rem 0;
        }
        .confidence-bar {
            height: 100%;
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
            color: white;
            font-weight: 600;
            font-size: 0.85rem;
            transition: width 0.5s ease;
        }

        /* ── Keyword chips ── */
        .keyword-chip {
            display: inline-block;
            background: #e3f2fd;
            color: #1565c0;
            padding: 0.3rem 0.7rem;
            border-radius: 16px;
            margin: 0.2rem;
            font-size: 0.85rem;
            font-weight: 500;
        }

        /* ── Sidebar styling ── */
        .sidebar-section {
            background: #fafafa;
            border-radius: 8px;
            padding: 1rem;
            margin-bottom: 1rem;
            border: 1px solid #e0e0e0;
        }
        .sidebar-section h4 {
            margin-top: 0;
            color: #333;
        }
    </style>
    """, unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Model Loading (Cached)
# ──────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_model():
    """
    Load the pre-trained roberta-base-openai-detector model.

    This model was originally trained to distinguish between human-written
    and GPT-2 generated text, making it suitable for fake/real classification.
    The model is loaded once and cached to avoid repeated downloads.

    Returns:
        A HuggingFace text-classification pipeline.
    """
    classifier = pipeline(
        "text-classification",
        model=MODEL_NAME,
        tokenizer=MODEL_NAME,
        top_k=None,  # Return probabilities for all classes
    )
    return classifier


# ──────────────────────────────────────────────
# Core Classification Logic
# ──────────────────────────────────────────────

def classify_text(classifier, text: str) -> dict:
    """
    Classify input text as Real or Fake news.

    The model returns scores for two labels: 'Real' and 'Fake'.
    We pick the label with the higher score as the prediction and
    use that score as the confidence value.

    Args:
        classifier: The HuggingFace pipeline object.
        text: The news text to classify.

    Returns:
        A dictionary with keys: 'label', 'confidence', 'all_scores'.
    """
    # Truncate text to model's max token length (512 tokens ≈ first ~2000 chars)
    truncated_text = text[:2000]

    # Run inference
    results = classifier(truncated_text)

    # results is a list of lists; extract the inner list of score dicts
    scores = results[0]

    # Build a clean mapping: label -> score
    score_map = {entry["label"]: entry["score"] for entry in scores}

    # Determine the predicted label (highest probability)
    predicted_label = max(score_map, key=score_map.get)
    confidence = score_map[predicted_label]

    return {
        "label": predicted_label,
        "confidence": confidence,
        "all_scores": score_map,
    }


# ──────────────────────────────────────────────
# Simple Explainability – Keyword Extraction
# ──────────────────────────────────────────────

def extract_key_phrases(text: str, top_n: int = 10) -> list[str]:
    """
    Extract the most distinctive words from the input text.

    This provides a simple explainability feature by surfacing the
    most frequent non-trivial words. While this is NOT a true
    attribution method (like SHAP or LIME), it gives users a rough
    sense of what content the model is processing.

    Responsible AI Note:
        This is a *proxy* for explainability. True model interpretability
        would require gradient-based or perturbation-based methods.

    Args:
        text: The input news text.
        top_n: Number of top keywords to return.

    Returns:
        A list of the most frequent meaningful words.
    """
    # Tokenize: lowercase, keep only alphabetic words of length > 2
    words = re.findall(r"[a-zA-Z]{3,}", text.lower())

    # Remove stop words
    meaningful_words = [w for w in words if w not in STOP_WORDS]

    # Count word frequencies
    word_counts = Counter(meaningful_words)

    # Return top-N most common words
    top_words = [word for word, _ in word_counts.most_common(top_n)]

    return top_words


# ──────────────────────────────────────────────
# UI Components
# ──────────────────────────────────────────────

def render_header():
    """Render the application header with title and description."""
    st.markdown("""
    <div class="app-header">
        <h1>🔍 Fake News Detector</h1>
        <p>AI-powered news analysis with confidence scoring and Responsible AI principles</p>
    </div>
    """, unsafe_allow_html=True)


def render_results(label: str, confidence: float, keywords: list[str]):
    """
    Display classification results with visual formatting.

    Args:
        label: The predicted label ('Real' or 'Fake').
        confidence: The confidence score (0.0 to 1.0).
        keywords: List of key phrases extracted from the text.
    """
    confidence_pct = confidence * 100
    is_low_confidence = confidence < CONFIDENCE_THRESHOLD

    # ── Prediction Label ──
    if label == "Real":
        emoji = "✅"
        card_class = "real"
        bar_color = "#2ecc71"
    else:
        emoji = "🚨"
        card_class = "fake"
        bar_color = "#e74c3c"

    # Override styling if confidence is low
    if is_low_confidence:
        card_class = "uncertain"
        bar_color = "#f39c12"

    st.markdown(f"""
    <div class="result-card {card_class}">
        <h3>{emoji} Prediction: <strong>{label}</strong></h3>
    </div>
    """, unsafe_allow_html=True)

    # ── Confidence Score Bar ──
    st.markdown("#### 📊 Confidence Score")
    st.markdown(f"""
    <div class="confidence-bar-container">
        <div class="confidence-bar" style="width: {confidence_pct}%; background: {bar_color};">
            {confidence_pct:.1f}%
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Low Confidence Warning ──
    # Responsible AI: Flag uncertain predictions so users don't blindly trust them
    if is_low_confidence:
        st.warning(
            "⚠️ **Low Confidence – Manual Verification Recommended**\n\n"
            "The model's confidence is below the 60% threshold. "
            "This prediction should be treated with caution and verified "
            "through independent fact-checking sources."
        )

    # ── Key Phrases (Explainability) ──
    st.markdown("#### 🔑 Key Phrases Detected")
    st.caption(
        "_These are the most prominent words in the text. They serve as a "
        "simplified proxy for what the model may be attending to._"
    )
    if keywords:
        chips_html = " ".join(
            f'<span class="keyword-chip">{word}</span>' for word in keywords
        )
        st.markdown(chips_html, unsafe_allow_html=True)
    else:
        st.info("No significant keywords could be extracted from the input.")

    st.markdown("---")


def render_responsible_ai_sidebar():
    """
    Render the Responsible AI notes in the sidebar.

    This section fulfills the ethical transparency requirements by
    informing users about model limitations, potential biases,
    and the importance of human oversight.
    """
    with st.sidebar:
        st.markdown("## 🛡️ Responsible AI")
        st.markdown("---")

        # ── Model Limitations ──
        st.markdown("""
        <div class="sidebar-section">
            <h4>⚠️ Model Limitations</h4>
            <ul>
                <li>This model was trained on specific datasets and <strong>may contain inherent biases</strong>.</li>
                <li>Predictions are <strong>not 100% accurate</strong> and should be used as one input among many.</li>
                <li>Performance may vary across languages, topics, and writing styles.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

        # ── Ethical Use Guidelines ──
        st.markdown("""
        <div class="sidebar-section">
            <h4>📋 Ethical Use Guidelines</h4>
            <ul>
                <li>This tool should <strong>not replace human fact-checking</strong>.</li>
                <li>Always cross-reference with trusted news sources.</li>
                <li>Do not use this tool to censor or suppress legitimate reporting.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

        # ── Transparency ──
        st.markdown("""
        <div class="sidebar-section">
            <h4>🔍 Transparency</h4>
            <ul>
                <li><strong>Model:</strong> roberta-base-openai-detector</li>
                <li><strong>Type:</strong> Binary classifier (Real / Fake)</li>
                <li><strong>Confidence threshold:</strong> 60%</li>
                <li><strong>Explainability:</strong> Keyword frequency (simplified proxy)</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

        # ── Responsible AI Principles ──
        st.markdown("""
        <div class="sidebar-section">
            <h4>🌍 RAI Principles Applied</h4>
            <ol>
                <li><strong>Fairness:</strong> Acknowledging potential model biases</li>
                <li><strong>Transparency:</strong> Disclosing model details and limitations</li>
                <li><strong>Accountability:</strong> Encouraging human verification</li>
                <li><strong>Safety:</strong> Warning on low-confidence predictions</li>
                <li><strong>Explainability:</strong> Surfacing key input features</li>
            </ol>
        </div>
        """, unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Main Application Entry Point
# ──────────────────────────────────────────────

def main():
    """
    Main function that orchestrates the Streamlit application.

    Flow:
        1. Configure page and inject styles
        2. Load the classification model (cached)
        3. Render the sidebar with Responsible AI notes
        4. Accept user input
        5. On submission, classify the text and display results
    """
    # ── Page Configuration ──
    st.set_page_config(
        page_title="Fake News Detector – Responsible AI",
        page_icon="🔍",
        layout="centered",
        initial_sidebar_state="expanded",
    )

    # ── Inject Custom CSS ──
    inject_custom_css()

    # ── Load Model ──
    # Display a one-time loading message while the model downloads
    with st.spinner("🔄 Loading AI model... (this may take a moment on first run)"):
        classifier = load_model()

    # ── Render Sidebar ──
    render_responsible_ai_sidebar()

    # ── Render Header ──
    render_header()

    # ── Description ──
    st.markdown(
        "Enter a news article or text below and click **Analyze** to check "
        "whether it appears to be real or potentially fabricated. The system "
        "uses a pre-trained RoBERTa model and applies Responsible AI "
        "principles throughout."
    )

    # ── Text Input ──
    news_text = st.text_area(
        "📝 Paste news text here",
        height=200,
        placeholder=(
            "Enter the full text of a news article or a paragraph you'd "
            "like to analyze for authenticity..."
        ),
    )

    # ── Analyze Button ──
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        analyze_clicked = st.button(
            "🔎 Analyze",
            use_container_width=True,
            type="primary",
        )

    # ── Classification & Results ──
    if analyze_clicked:
        # Validate input
        if not news_text or news_text.strip() == "":
            st.error("❌ Please enter some text to analyze.")
            return

        if len(news_text.strip().split()) < 5:
            st.warning(
                "⚠️ The input is very short. For more reliable results, "
                "please provide a longer passage (at least a few sentences)."
            )

        # Run classification with a spinner
        with st.spinner("🧠 Analyzing text..."):
            result = classify_text(classifier, news_text)
            keywords = extract_key_phrases(news_text)

        # Display results
        st.markdown("---")
        st.markdown("## 📋 Analysis Results")
        render_results(result["label"], result["confidence"], keywords)

        # ── Inline Responsible AI Reminder ──
        with st.expander("ℹ️ Important: Responsible AI Disclaimer", expanded=False):
            st.markdown("""
            **Please note the following before acting on these results:**

            1. 🤖 **AI predictions can be wrong.** This model has a known error rate
               and should never be the sole basis for any decision.
            2. ⚖️ **Potential bias exists.** The training data may not represent all
               perspectives, demographics, or writing styles equally.
            3. 👤 **Human judgement is essential.** Always verify findings with
               trusted fact-checking organizations such as:
               - [Snopes](https://www.snopes.com)
               - [PolitiFact](https://www.politifact.com)
               - [FactCheck.org](https://www.factcheck.org)
            4. 🔒 **Your data is not stored.** Text entered here is processed
               locally and is not saved or transmitted to any external server.
            """)


# ──────────────────────────────────────────────
# Run the Application
# ──────────────────────────────────────────────

if __name__ == "__main__":
    main()
