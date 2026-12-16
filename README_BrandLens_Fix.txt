BRANDLENS STREAMLIT SENTIMENT FIX

1. Replace your existing app.py with the supplied app.py.
2. Replace/update requirements.txt with the supplied requirements.txt.
3. Install the updated requirements in the SAME environment used to run Streamlit:
       python -m pip install -r requirements.txt
4. Copy the latest model files produced by the notebook's final save cell from brandlens_artifacts/ into the same folder as app.py:
       brandlens_sentiment_logistic_regression.joblib
       brandlens_lda_topic_model.joblib
       brandlens_lda_vectorizer.joblib
       brandlens_intent_model_weak_labels.joblib (if created)
5. Stop the currently running Streamlit process (Ctrl+C), then restart:
       streamlit run app.py

IMPORTANT TECHNICAL FIXES:
- The notebook's sentiment model is a scikit-learn Pipeline that accepts RAW review text and performs preprocessing internally. The old app passed already-cleaned text, causing preprocessing to happen twice.
- The old app's preprocessing removed negation words such as "not" and "never".
- The intent and LDA vectorizer are also saved preprocessing pipelines, so they now receive raw review text too.
- VADER is included as a transparent hybrid correction for strongly positive/negative reviews. The UI shows the raw Logistic Regression prediction separately from the final displayed sentiment.

If the model files are old, rerun the notebook's training cells and final model-saving cell, then copy the newly saved artifacts. Do not mix models from different notebook runs.
