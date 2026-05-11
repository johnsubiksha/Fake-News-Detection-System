import streamlit as st
import joblib

# Load model and vectorizer
model = joblib.load("models/fake_news_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

# Streamlit UI
st.title("Fake News Detection System")

st.write("Enter a news article to check whether it is REAL or FAKE")

# User input
user_input = st.text_area("Enter News Text")

if st.button("Predict"):

    if user_input.strip() != "":

        # Transform text
        input_data = vectorizer.transform([user_input])

        # Prediction
        prediction = model.predict(input_data)

        result = prediction[0]

        # Output
        if result == "FAKE":
            st.error("Fake News Detected")
        else:
            st.success("Real News Detected")

    else:
        st.warning("Please enter some text")