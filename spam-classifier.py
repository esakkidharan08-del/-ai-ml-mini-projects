import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

# Load dataset
data = pd.read_csv('sms.tsv', sep='\t', header=None, names=['label', 'message'])

# Convert labels to numbers (spam=1, ham=0)
data['label'] = data['label'].map({'ham': 0, 'spam': 1})

# Split into train/test sets
X_train, X_test, y_train, y_test = train_test_split(
    data['message'], data['label'], test_size=0.2, random_state=42
)

# Convert text into numeric features
vectorizer = CountVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train the model
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# Make predictions
predictions = model.predict(X_test_vec)

# Evaluate
accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions)
recall = recall_score(y_test, predictions)

print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))

# Test with your own message
def predict_message(message):
    vec = vectorizer.transform([message])
    result = model.predict(vec)[0]
    return "SPAM" if result == 1 else "HAM (Not Spam)"

test_message = "Congratulations! You've won a free prize, click here to claim now!"
print(f"\nTest message: '{test_message}'")
print(f"Prediction: {predict_message(test_message)}")