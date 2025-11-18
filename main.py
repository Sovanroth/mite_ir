import pandas as pd # type: ignore
from sklearn.model_selection import train_test_split # type: ignore
from sklearn.feature_extraction.text import TfidfVectorizer # type: ignore
from sklearn.ensemble import RandomForestClassifier # type: ignore
from sklearn.metrics import accuracy_score, classification_report # type: ignore

# 1. Load the Dataset
# Note: You may need to update the file path/name and encoding depending on your downloaded file.
try:
    df = pd.read_csv('data/spam.csv', encoding='latin-1')
except FileNotFoundError:
    print("Error: 'spam.csv' not found. Please ensure the file is in the correct directory.")
    # Exit or provide placeholder data/handling for the example
    exit()

# Drop unnecessary columns and rename for clarity
df = df.drop(columns=['Unnamed: 2', 'Unnamed: 3', 'Unnamed: 4'], axis=1)
df.rename(columns={'v1': 'label', 'v2': 'message'}, inplace=True)

# Convert labels ('ham'/'spam') to numerical (0/1)
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# 2. Split Data (Training and Testing)
X = df['message']  # Features (the text messages)
y = df['label']    # Target (ham or spam)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# 3. Feature Engineering (TF-IDF Vectorization)
# TF-IDF transforms the text messages into a matrix of token counts and weights.
tfidf = TfidfVectorizer(stop_words='english')
X_train_vec = tfidf.fit_transform(X_train)
X_test_vec = tfidf.transform(X_test)

# 4. Model Training (Random Forest)
model = RandomForestClassifier(n_estimators=100, random_state=42) # n_estimators is the number of trees
model.fit(X_train_vec, y_train)

# 5. Prediction and Evaluation
y_pred = model.predict(X_test_vec)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.4f}\n")
print("Classification Report:")
print(classification_report(y_test, y_pred))

# 6. Example Prediction Function
def predict_sms(text_message):
    # Vectorize the new message
    text_vec = tfidf.transform([text_message])
    # Predict
    prediction = model.predict(text_vec)[0]
    return "Spam" if prediction == 1 else "Ham"

print("\nPrediction Test:")
print(f"Message 1: 'WINNER! You have won a £1,000 cash prize! Call 911 now.' -> {predict_sms('WINNER! You have won a £1,000 cash prize! Call 911 now.')}")
print(f"Message 2: 'Hey, are we still meeting for coffee tomorrow?' -> {predict_sms('Hey, are we still meeting for coffee tomorrow?')}")
print(f"Message 3: 'Hey, I love you' -> {predict_sms('Hey, I love you')}")
print(f"Message 4: 'Congratulations! Your account has been credited with 50 bonus points. Check it out here: bit.ly/spamlink' -> {predict_sms('Congratulations! Your account has been credited with 50 bonus points. Check it out here: bit.ly/spamlink')}")
print(f"Message 5: 'Can you pick up milk and bread on your way home?' -> {predict_sms('Can you pick up milk and bread on your way home?')}")
print(f"Message 6: 'Your PayPal account requires immediate verification. Click the link below or your access will be restricted.' -> {predict_sms('Your PayPal account requires immediate verification. Click the link below or your access will be restricted.')}")
print(f"Message 7: 'Meeting moved to 3 PM in Room B. Please confirm.' -> {predict_sms('Meeting moved to 3 PM in Room B. Please confirm.')}")
print(f"Message 8: 'Urgent! Your phone number has been selected for a free holiday package. Reply YES to claim.' -> {predict_sms('Urgent! Your phone number has been selected for a free holiday package. Reply YES to claim.')}")
print(f"Message 9: 'Thanks for the ride earlier today, I appreciate it.' -> {predict_sms('Thanks for the ride earlier today, I appreciate it.')}")
print(f"Message 10: 'FREE entry to our exclusive club tonight. Text 'JOIN' to 87021 to secure your spot!' -> {predict_sms('FREE entry to our exclusive club tonight. Text \'JOIN\' to 87021 to secure your spot!')}")
print(f"Message 11: 'Did you finish reading the book I lent you last week?' -> {predict_sms('Did you finish reading the book I lent you last week?')}")
print(f"Message 12: 'You have a new voicemail from an unknown number. Click this link to listen: www.vmail.com/listen' -> {predict_sms('You have a new voicemail from an unknown number. Click this link to listen: www.vmail.com/listen')}")
print(f"Message 13: 'The weather forecast says heavy rain. Bring an umbrella!' -> {predict_sms('The weather forecast says heavy rain. Bring an umbrella!')}")
print(f"Message 14: 'LOSE WEIGHT FAST! Limited time offer on revolutionary diet pills. Visit our site now!' -> {predict_sms('LOSE WEIGHT FAST! Limited time offer on revolutionary diet pills. Visit our site now!')}")
print(f"Message 15: 'Just confirming your appointment for Friday at 10:00 AM.' -> {predict_sms('Just confirming your appointment for Friday at 10:00 AM.')}")
print(f"Message 16: 'Cash reward awaiting! To claim your $500, please verify your bank details here: scam.info' -> {predict_sms('Cash reward awaiting! To claim your $500, please verify your bank details here: scam.info')}")
print(f"Message 17: 'Hey boss, the report is finished and ready for your review.' -> {predict_sms('Hey boss, the report is finished and ready for your review.')}")
print(f"Message 18: 'Guaranteed income of $1,000 daily! Work from home with no experience needed. Reply NOW.' -> {predict_sms('Guaranteed income of $1,000 daily! Work from home with no experience needed. Reply NOW.')}")
print(f"Message 19: 'Happy Birthday! Hope you have a wonderful day!' -> {predict_sms('Happy Birthday! Hope you have a wonderful day!')}")
print(f"Message 20: 'Your Amazon order #12345 has been shipped and will arrive tomorrow.' -> {predict_sms('Your Amazon order #12345 has been shipped and will arrive tomorrow.')}")
print(f"Message 21: 'We are expanding! Get 90% off all stock for the next 24 hours. Dont miss out!' -> {predict_sms('We are expanding! Get 90% off all stock for the next 24 hours. Dont miss out!')}")
print(f"Message 22: 'Just landed. See you in 30 minutes.' -> {predict_sms('Just landed. See you in 30 minutes.')}")
print(f"Message 23: 'New subscription charge of £25. If unauthorized, call our support line at 0800-456-7890 immediately.' -> {predict_sms('New subscription charge of £25. If unauthorized, call our support line at 0800-456-7890 immediately.')}")