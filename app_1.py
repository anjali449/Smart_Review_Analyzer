!pip install streamlit
import streamlit as st
import pandas as pd
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from textblob import TextBlob

# Download required NLTK data
nltk.download('stopwords')
nltk.download('wordnet')

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Smart Review Analyzer", page_icon="🧾")

# ---------------- TITLE ----------------
st.title("🧾 Smart Review Analyzer")
st.write("AI-powered system to detect Fake Reviews, Sentiment & Trust Score")

# ---------------- LOAD DATA ----------------
df = pd.read_csv("input_data.csv")

df.columns

# ---------------- TEXT CLEANING ----------------
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()  # lowercase

     # remove punctuation
    text = "".join([c for c in text if c not in string.punctuation])
    
    words = text.split()
    
    # remove stopwords + lemmatization
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
    
    return " ".join(words)

df['clean'] = df['text_'].apply(clean_text)

# ---------------- MODEL ----------------
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['clean'])
y = df['label']

# ---------------- SIDEBAR ----------------
st.sidebar.title("📌 About")
st.sidebar.info("""
This Smart Review Analyzer uses:
- Machine Learning (Logistic Regression)
- NLP (Text Cleaning)
- Sentiment Analysis
""")

model = LogisticRegression()
model.fit(X, y)

# ---------------- INPUT ----------------
review = st.text_area("Enter your review:")

if st.button("Analyze"):
    if review.strip() != "":
        cleaned = clean_text(review)
        vector = vectorizer.transform([cleaned])

        prediction = model.predict(vector)[0]
        prob = model.predict_proba(vector)[0].max()
        trust_score = int(prob * 100)

        # Suspicious words list
spam_words = ["best", "must buy", "100%", "guaranteed", "amazing", "super"]

        # ---------------- BUTTON ----------------
if st.button("🔍 Analyze Review"):
    
    if review.strip() != "":
        
        # Clean input
        cleaned = clean_text(review)
        vector = vectorizer.transform([cleaned])

        # Prediction
        prediction = model.predict(vector)[0]
        prob = model.predict_proba(vector)[0].max()
        trust_score = int(prob * 100)

        # Sentiment
        sentiment_score = TextBlob(review).sentiment.polarity
        sentiment = "Positive 😊" if sentiment_score > 0 else "Negative 😞"

        # Suspicious words
        found_words = [w for w in spam_words if w in review.lower()]

        # ---------------- OUTPUT ----------------
        st.subheader("📊 Analysis Result")

        if prediction == "fake":
            st.error(f"❌ Fake Review ({trust_score}%)")
        else:
            st.success(f"✅ Genuine Review ({trust_score}%)")

        st.write(f"**Sentiment:** {sentiment}")

        st.write("**Trust Score:**")
        st.progress(trust_score)

        if found_words:
            st.warning(f"⚠ Suspicious Words: {', '.join(found_words)}")

        # Explanation
        st.subheader("🧠 Explanation")

        if prediction == "fake":
            st.write("• Contains promotional/spam words")
            st.write("• Overly positive tone detected")
        else:
            st.write("• Natural language used")
            st.write("• Balanced sentiment")

    else:
        st.warning("Please enter a review")

# ---------------- FOOTER ----------------
st.markdown("---")
st.markdown("🚀 Developed using AI, ML & Streamlit")