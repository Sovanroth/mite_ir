import streamlit as st
import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import mutual_info_classif, SelectKBest
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# =========================
# 1. Load Dataset
# =========================
try:
    df = pd.read_csv('data/spam.csv', encoding='latin-1')
except FileNotFoundError:
    st.error("Error: 'spam.csv' not found. Please put the file in the 'data' folder.")
    st.stop()

df = df.drop(columns=['Unnamed: 2', 'Unnamed: 3', 'Unnamed: 4'], axis=1)
df.rename(columns={'v1': 'label', 'v2': 'message'}, inplace=True)
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# =========================
# 2. Clean text function
# =========================
def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df['clean_message'] = df['message'].apply(clean_text)

# =========================
# 3. Split Data
# =========================
X = df['clean_message']
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# =========================
# 4. TF-IDF + Feature Selection
# =========================
tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
X_train_vec = tfidf.fit_transform(X_train)
X_test_vec = tfidf.transform(X_test)

selector = SelectKBest(mutual_info_classif, k=3000)
X_train_vec = selector.fit_transform(X_train_vec, y_train)
X_test_vec = selector.transform(X_test_vec)

# =========================
# 5. Train Random Forest
# =========================
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train_vec, y_train)

# =========================
# 6. Evaluate Model
# =========================
y_pred = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, y_pred)
st.write(f"### Model Accuracy: {accuracy:.4f}")
st.write("#### Classification Report:")
st.text(classification_report(y_test, y_pred))

# =========================
# 7. Prediction Function
# =========================
def predict_sms(text_message):
    clean_msg = clean_text(text_message)
    vec = tfidf.transform([clean_msg])
    vec = selector.transform(vec)
    pred = model.predict(vec)[0]
    return "Spam" if pred == 1 else "Ham"

# =========================
# 8. Streamlit Input
# =========================
st.write("## SMS Spam Detector")
user_input = st.text_area("Enter your message here:")
if st.button("Check Message"):
    if user_input.strip() != "":
        result = predict_sms(user_input)
        st.success(f"Prediction: {result}")
    else:
        st.warning("Please enter a message to check.")
