import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download('stopwords')

# Load saved model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

stemmer = PorterStemmer()
stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = re.sub('[^a-zA-Z]', ' ', text)
    text = text.lower().split()
    text = [stemmer.stem(word) for word in text if word not in stop_words]
    return " ".join(text)

# UI
st.set_page_config(page_title="Fake News Detection", page_icon="📰")
st.title("📰 Fake News Detection Web App")
st.write("Enter a news article to check if it is **Fake** or **Real**.")

news_input = st.text_area("📝 Paste News Text Here", height=250)

if st.button("🔍 Predict"):
    if news_input.strip() == "":
        st.warning("Please enter some text")
    else:
        cleaned_text = clean_text(news_input)
        vectorized_text = vectorizer.transform([cleaned_text])
        prediction = model.predict(vectorized_text)

        if prediction[0] == 1:
            st.success("✅ This is REAL News")
        else:
            st.error("🚨 This is FAKE News")
