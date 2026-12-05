import re
import math
import joblib
import pandas as pd
import streamlit as st

# Page title and icon shown in the browser tab.
st.set_page_config(page_title="SMS Spam Detector", page_icon="📩")

# Load the saved model once and keep it in memory.
@st.cache_resource
def load_model():
    return joblib.load("spam_model.joblib")

# The SAME cleaning we used in train.py.
def clean_text(text):
    text = text.lower()
    return re.sub(r"[^\w\s]", "", text)

model = load_model()

# ---------- Sidebar ----------
st.sidebar.header("About")
st.sidebar.write("Classifies SMS messages as spam or not spam.")
st.sidebar.write("**Model:** TF-IDF + Linear SVM")
st.sidebar.write("**Data:** UCI SMS Spam Collection (5,572 messages)")

# ---------- Header ----------
st.title("📩 SMS Spam Detector")
st.caption("Paste a message and the model will tell you if it looks like spam.")

# Two tabs: one for the checker, one for the comparison table.
tab1, tab2 = st.tabs(["Check a message", "Model comparison"])

# ---------- Tab 1: the checker ----------
with tab1:
    # A dictionary of example messages: name -> text.
    examples = {
        "(write my own)": "",
        "Spam example": "Free entry! Txt WIN to 80082 to claim your prize",
        "Normal message example": "Ok I will call you later",
    }
    choice = st.selectbox("Try an example or write your own:", list(examples.keys()))
    message = st.text_area("SMS message:", value=examples[choice], height=120)

    if st.button("Check", type="primary"):
        if message.strip() == "":
            st.warning("Please type a message first.")
        else:
            cleaned = clean_text(message)
            prediction = model.predict([cleaned])[0]       # 1 = spam, 0 = ham

            # SVM gives a score, not a probability. The sigmoid turns it into 0-1.
            score = model.decision_function([cleaned])[0]
            spam_score = 1 / (1 + math.exp(-score))

            if prediction == 1:
                verdict, confidence = "Spam", spam_score
                st.error("🚨 This looks like spam.")
            else:
                verdict, confidence = "Not Spam", 1 - spam_score
                st.success("✅ This looks like a normal message.")

            # Two big numbers side by side.
            col1, col2 = st.columns(2)
            col1.metric("Verdict", verdict)
            col2.metric("Confidence", f"{confidence * 100:.1f}%")

            # A bar showing how spam-like the message is (0% to 100%).
            st.write("Spam score")
            st.progress(float(spam_score))

# ---------- Tab 2: model comparison ----------
with tab2:
    st.subheader("Model comparison (spam class, test set)")
    results = pd.read_csv("results.csv")
    st.dataframe(results, hide_index=True)
    st.write(
        "Spam is only about 13% of messages, so accuracy alone can mislead. "
        "I chose Linear SVM because it had the best F1 on the spam class: "
        "it caught about 92% of spam while wrongly flagging only 4 real messages."
    )