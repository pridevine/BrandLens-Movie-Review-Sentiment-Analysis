import re
import html
from pathlib import Path

import joblib
import nltk
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# ------------------------------------------------------------
# BrandLens - Streamlit review analysis application
# Uses the SAME raw-text pipelines saved by the notebook.
# ------------------------------------------------------------

st.set_page_config(
    page_title="BrandLens | Review Intelligence",
    page_icon="🎬",
    layout="wide"
)

MODEL_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_nlp_resources():
    try:
        stop_words = set(stopwords.words("english"))
        negations = {
            "no", "not", "nor", "never", "neither", "nobody",
            "nothing", "nowhere", "cannot"
        }
        stop_words = stop_words - negations
        lemmatizer = WordNetLemmatizer()
        lemmatizer.lemmatize("reviews")
        # Ensure tokenizer data is present.
        try:
            word_tokenize("test sentence")
        except LookupError:
            nltk.download("punkt", quiet=True)
            nltk.download("punkt_tab", quiet=True)
            word_tokenize("test sentence")
        return stop_words, negations, lemmatizer, None
    except LookupError as error:
        return None, None, None, str(error)

@st.cache_resource
def load_models():
    required = {
        "sentiment": MODEL_DIR / "brandlens_sentiment_logistic_regression.joblib",
        "lda": MODEL_DIR / "brandlens_lda_topic_model.joblib",
        "vectorizer": MODEL_DIR / "brandlens_lda_vectorizer.joblib",
    }
    missing = [p.name for p in required.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing model file(s): " + ", ".join(missing) +
            ". Copy the latest files from brandlens_artifacts beside app.py."
        )

    loaded = {name: joblib.load(path) for name, path in required.items()}
    intent_path = MODEL_DIR / "brandlens_intent_model_weak_labels.joblib"
    loaded["intent"] = joblib.load(intent_path) if intent_path.exists() else None
    return loaded


def basic_clean(text):
    text = html.unescape(str(text))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def preprocess_text(text, stop_words, negations, lemmatizer):
    """Match notebook preprocessing for display and keyword fallback."""
    text = basic_clean(text).lower()
    tokens = word_tokenize(text)
    result = []
    for token in tokens:
        if not token.isalpha() or token in stop_words:
            continue
        if token not in negations:
            token = lemmatizer.lemmatize(token)
        result.append(token)
    return " ".join(result)

INTENT_KEYWORDS = {
    "Complaint": [
        "bad", "terrible", "awful", "boring", "disappointing",
        "poor", "waste", "hate", "hated", "worst", "problem",
        "issue", "damaged", "late", "broken"
    ],
    "Praise": [
        "great", "amazing", "excellent", "fantastic", "brilliant",
        "love", "loved", "wonderful", "masterpiece", "best"
    ],
    "Recommendation": [
        "recommend", "must watch", "worth watching",
        "should watch", "suggest", "watch this"
    ],
    "Question": ["why", "how", "what", "when", "where", "who"]
}


def fallback_intent(text, cleaned_text):
    original_lower = str(text).lower()
    scores = {}
    for intent, keywords in INTENT_KEYWORDS.items():
        scores[intent] = sum(
            1 for keyword in keywords
            if (
                keyword in original_lower
                if " " in keyword
                else re.search(rf"\b{re.escape(keyword)}\b", original_lower) is not None
            )
        )
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "General Opinion"


def simple_extractive_summary(text, max_sentences=2):
    sentences = [
        s.strip() for s in re.split(r"(?<=[.!?])\s+", str(text).strip()) if s.strip()
    ]
    if len(sentences) <= max_sentences:
        return " ".join(sentences)
    tokenized = [
        set(re.findall(r"\b[a-zA-Z]{3,}\b", sentence.lower()))
        for sentence in sentences
    ]
    all_words = set().union(*tokenized)
    frequencies = {w: sum(w in words for words in tokenized) for w in all_words}
    scores = [
        sum(frequencies.get(w, 0) for w in words) / max(len(words), 1)
        for words in tokenized
    ]
    chosen = sorted(
        sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:max_sentences]
    )
    return " ".join(sentences[i] for i in chosen)


@st.cache_resource
def load_vader():
    return SentimentIntensityAnalyzer()


st.markdown(
    """
    <style>
    .main {background-color: #0b1020;}
    .block-container {padding-top: 2rem; max-width: 1150px;}
    .hero {padding: 1.4rem 1.6rem; border: 1px solid rgba(148,163,184,.25);
           border-radius: 18px; background: linear-gradient(120deg,
           rgba(30,41,59,.95), rgba(15,23,42,.85)); margin-bottom: 1.2rem;}
    .muted {color: #94a3b8;}
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="hero">
      <h1>🎬 MovieLens</h1>
      <p class="muted">Movie review intelligence powered by traditional NLP and machine learning</p>
    </div>
    """,
    unsafe_allow_html=True
)

with st.sidebar:
    st.header("About MovieLens")
    st.write(
        "MovieLens analyzes review text using a TF-IDF Logistic Regression model, "
        "VADER sentiment baseline, LDA topic model and an intent classifier."
    )
    st.caption("Models are trained from your TMDB review dataset.")
    st.divider()
    st.caption("Educational prototype. Predictions depend on the quality and balance of the labelled dataset.")

try:
    stop_words, negations, lemmatizer, nltk_error = load_nlp_resources()
    if nltk_error:
        st.error("Required NLTK resources are unavailable.")
        st.code(nltk_error)
        st.stop()
    models = load_models()
    vader = load_vader()
except Exception as error:
    st.error("MovieLens could not load its resources.")
    st.exception(error)
    st.info("Check that the saved .joblib files and requirements are in the same project folder as app.py.")
    st.stop()

st.subheader("Analyze a movie review")
review = st.text_area(
    "Paste your review here",
    height=180,
    placeholder="Example: The acting was brilliant, but the story felt slow and the ending was disappointing..."
)

col1, col2 = st.columns([1, 4])
with col1:
    analyze = st.button("Analyze review", type="primary", use_container_width=True)
with col2:
    st.caption("The saved TF-IDF pipeline receives the ORIGINAL review and applies its own training-time preprocessing.")

if analyze:
    if not review.strip():
        st.warning("Please paste a review before clicking Analyze.")
    else:
        cleaned = preprocess_text(review, stop_words, negations, lemmatizer)
        if not cleaned:
            st.warning("The review contains no usable words after preprocessing.")
        else:
            sentiment_model = models["sentiment"]

            # IMPORTANT: pass raw review, NOT `cleaned`.
            # The notebook saved a Pipeline whose TF-IDF step preprocesses raw text itself.
            ml_prediction = str(sentiment_model.predict([review])[0])
            probabilities = sentiment_model.predict_proba([review])[0]
            classifier = sentiment_model.named_steps["classifier"]
            classes = classifier.classes_
            ml_confidence = float(probabilities.max()) * 100

            # Hybrid correction for strongly polar short reviews.
            vader_scores = vader.polarity_scores(review)
            compound = float(vader_scores["compound"])
            if compound >= 0.35:
                prediction = "Positive"
                prediction_method = "VADER correction (strong positive signal)"
            elif compound <= -0.35:
                prediction = "Negative"
                prediction_method = "VADER correction (strong negative signal)"
            else:
                prediction = ml_prediction
                prediction_method = "TF-IDF Logistic Regression"

            if models["intent"] is not None:
                # Intent model is also a Pipeline trained on raw review_text.
                intent = str(models["intent"].predict([review])[0])
                intent_method = "Trained weak-label model"
            else:
                intent = fallback_intent(review, cleaned)
                intent_method = "Keyword-based baseline"

            # LDA vectorizer also contains the notebook preprocessing function.
            # Pass raw review to avoid preprocessing it twice.
            topic_vector = models["vectorizer"].transform([review])
            topic_probabilities = models["lda"].transform(topic_vector)[0]
            topic_number = int(topic_probabilities.argmax()) + 1
            topic_confidence = float(topic_probabilities.max()) * 100

            st.divider()
            st.subheader("Analysis results")
            metric1, metric2, metric3 = st.columns(3)
            metric1.metric("Predicted sentiment", prediction)
            metric2.metric("ML model confidence", f"{ml_confidence:.1f}%")
            metric3.metric("Detected intent", intent)

            if prediction == "Positive":
                st.success("The review was classified as POSITIVE.")
            elif prediction == "Negative":
                st.error("The review was classified as NEGATIVE.")
            else:
                st.info(f"The review was classified as {prediction.upper()}.")

            st.caption(
                f"Prediction method: {prediction_method} | "
                f"Raw ML prediction: {ml_prediction} | "
                f"VADER compound score: {compound:.3f}"
            )

            left, right = st.columns(2)
            with left:
                st.markdown("#### Sentiment probabilities (ML model)")
                probability_df = pd.DataFrame({
                    "Sentiment": classes,
                    "Probability": probabilities
                }).sort_values("Probability", ascending=False)
                st.bar_chart(probability_df.set_index("Sentiment"))
                st.dataframe(probability_df, hide_index=True, use_container_width=True)
            with right:
                st.markdown("#### Topic modeling")
                st.metric("Dominant topic", f"Topic {topic_number}")
                st.caption(
                    f"Topic assignment probability: {topic_confidence:.1f}%. "
                    "Interpret this topic using the LDA top-words table from the notebook."
                )
                st.markdown("#### Intent method")
                st.write(intent_method)

            st.markdown("#### Review summary")
            st.write(simple_extractive_summary(review, max_sentences=2))

            with st.expander("View processed text"):
                st.write(cleaned)
            with st.expander("How to interpret these results"):
                st.write(
                    "- The raw review is passed to the saved TF-IDF pipeline; preprocessing is performed once inside that pipeline.\n"
                    "- Strong VADER polarity (compound >= 0.35 or <= -0.35) can correct the displayed final sentiment.\n"
                    "- The probability chart and ML confidence show the Logistic Regression model's raw output, not the VADER-corrected label.\n"
                    "- Intent is based on weak labels generated from keyword rules, so it is a prototype.\n"
                    "- LDA topic numbers are arbitrary identifiers; use the notebook's top-word table to interpret them.\n"
                    "- The summary selects sentences from the original review; it does not generate new text."
                )

st.divider()
st.caption("BrandLens • TMDB review analysis • Traditional NLP mini-project")
