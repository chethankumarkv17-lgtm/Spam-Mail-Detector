
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)


# Load dataset
df = pd.read_csv(
    "dataset/SMSSpamCollection.tsv",
    sep="\t",
    names=["label", "message"]
)

# Remove duplicate messages
df = df.drop_duplicates()

# Convert labels into numbers
df["label"] = df["label"].map({
    "ham": 0,
    "spam": 1
})

# Separate features and target
X = df["message"]
y = df["label"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Convert text into numerical features
vectorizer = TfidfVectorizer(max_features=3000)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Train model
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# Predict test messages
y_pred = model.predict(X_test_tfidf)


# 1. Calculate Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")


# 2. Calculate Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)


# 3. Calculate Precision
precision = precision_score(y_test, y_pred)

print("\nModel Precision:", precision * 100, "%")


# 4. Calculate Recall
recall = recall_score(y_test, y_pred)

print("\nModel Recall:", recall * 100, "%")


# 5. Calculate F1-Score
f1 = f1_score(y_test, y_pred)

print("\nModel F1-Score:", f1 * 100, "%")


# 6. Complete Classification Report
print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Ham", "Spam"]
))
