import joblib
import streamlit as st

from train_model import clean_text

st.set_page_config(page_title="Sentiment Analyzer", page_icon="🧠", layout="centered")

st.markdown(
    """
    <style>
    .main { background-color: #f5f7fb; }
    .stButton>button { width: 100%; border-radius: 20px; background-color: #2c2c30; color: white; }
    .sentiment-box { padding: 20px; border-radius: 15px; text-align: center; font-size: 24px; font-weight: bold; margin-bottom: 1rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🧠 Sentiment Analyzer")
st.write("Type a sentence and the model labels it positive or negative.")

try:
    model = joblib.load("sentiment_model.pkl")
except FileNotFoundError:
    st.error("No model found. Run `python train_model.py` once, then reload this page.")
    st.stop()

user_text = st.text_area("Text to analyze", placeholder="I love this project!")

if st.button("Analyze"):
    if not user_text.strip():
        st.warning("Enter some text first.")
    else:
        cleaned = clean_text(user_text)
        prediction = model.predict([cleaned])[0]
        confidence = max(model.predict_proba([cleaned])[0]) * 100

        if prediction == 1:
            st.markdown(
                f'<div class="sentiment-box" style="background-color:#d4edda;color:#155724;border:1px solid #c3e6cb;">Positive ({confidence:.1f}%)</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="sentiment-box" style="background-color:#f8d7da;color:#721c24;border:1px solid #f5c6cb;">Negative ({confidence:.1f}%)</div>',
                unsafe_allow_html=True,
            )

st.caption("TF-IDF vectorizer + Multinomial Naive Bayes, trained on 10 seed sentences.")
