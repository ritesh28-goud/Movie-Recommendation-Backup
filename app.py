
import streamlit as st
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
import urllib.request
import zipfile
st.set_page_config(
    page_title="Spam Email Classifier",
    page_icon="📧",
    layout="centered"
)

@st.cache_resource
    path = Path(__file__).parent / "dataset" / "SMSSpamCollection"

    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)

        url = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"

        zip_path = path.parent / "dataset.zip"

        urllib.request.urlretrieve(url, zip_path)

        with zipfile.ZipFile(zip_path, "r") as z:
            z.extract("SMSSpamCollection", path.parent)

    path = Path(__file__).parent / "dataset" / "SMSSpamCollection"

    df = pd.read_csv(
        path,
        sep="\t",
        names=["label", "message"],
        quoting=3
    )

    df = df.dropna().drop_duplicates()

    X_train, X_test, y_train, y_test = train_test_split(
        df["message"],
        df["label"],
        test_size=0.2,
        random_state=42,
        stratify=df["label"]
    )

    vectorizer = TfidfVectorizer(stop_words="english")

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = MultinomialNB()
    model.fit(X_train_vec, y_train)

    predictions = model.predict(X_test_vec)
    accuracy = accuracy_score(y_test, predictions)

    return model, vectorizer, accuracy, len(df)

model, vectorizer, accuracy, total = train_model()

st.title("📧 Spam Email Classifier")
st.subheader("AI Powered Spam Detection System")

st.write(
    "Enter a message below to check whether "
    "it is spam or not spam."
)

col1, col2 = st.columns(2)

col1.metric("Model Accuracy", f"{accuracy * 100:.2f}%")
col2.metric("Dataset Messages", total)

message = st.text_area(
    "Enter your email or message",
    height=180,
    placeholder="Type or paste your message here..."
)

if st.button("Detect Spam", use_container_width=True):

    if not message.strip():
        st.warning("Please enter a message.")

    else:
        transformed = vectorizer.transform([message])
        result = model.predict(transformed)[0]

        if result == "spam":
            st.error("🚨 SPAM DETECTED!")
        else:
            st.success("✅ NOT SPAM - Legitimate Message")

st.divider()

st.caption("Machine Learning Internship Project")
st.caption("Algorithm: Multinomial Naive Bayes")
st.caption("Training dataset: UCI SMS Spam Collection")
