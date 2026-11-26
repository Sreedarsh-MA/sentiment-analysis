import streamlit as st
import joblib

# Page Config
st.set_page_config(page_title="Jarvis Sentiment AI", page_icon="🧠")

# Custom CSS for a modern look
st.markdown("""
    <style>
    .main { background-color: #f5f7fb; }
    .stButton>button { width: 100%; border-radius: 20px; background-color: #2c2c30; color: white; }
    .sentiment-box { padding: 20px; border-radius: 15px; text-align: center; font-size: 24px; font-weight: bold; }
    </style>
    """, unsafe_allow_html=True)

st.title("🧠 Jarvis Sentiment AI")
st.write("Analyze the emotional tone of your text instantly using a Scikit-Learn Pipeline.")

# Load the trained model
try:
    model = joblib.load('sentiment_model.pkl')
except:
    st.error("Model not found! Please run train_model.py first.")
    st.stop()

# User Input
user_text = st.text_area("Enter text to analyze:", placeholder="Type something like 'I love this project!'")

if st.button("Analyze Sentiment"):
    if user_text.strip() == "":
        st.warning("Please enter some text first!")
    else:
        # Prediction
        prediction = model.predict([user_text])[0]
        probability = model.predict_proba([user_text])[0]

        conf = max(probability) * 100

        if prediction == 1:
            st.markdown(f'<div class="sentiment-box" style="background-color: #d4edda; color: #155724; border: 1px solid #c3e6cb;">Positive ❤️ ({conf:.1f}%)</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="sentiment-box" style="background-color: #f8d7da; color: #721c24; border: 1px solid #f5c6cb;">Negative 💔 ({conf:.1f}%)</div>', unsafe_allow_html=True)

st.info("This model uses a TF-IDF Vectorizer and Logistic Regression.")
