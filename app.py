
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB


# Step 1: Load dataset
df = pd.read_csv(
    "dataset/SMSSpamCollection.tsv",
    sep="\t",
    names=["label", "message"]
)

# Step 2: Remove duplicate messages
df = df.drop_duplicates()

# Step 3: Convert labels into numbers
df["label"] = df["label"].map({
    "ham": 0,
    "spam": 1
})

# Step 4: Separate features and target
X = df["message"]
y = df["label"]

# Step 5: Convert text into numerical features
vectorizer = TfidfVectorizer(max_features=3000)

X_tfidf = vectorizer.fit_transform(X)

# Step 6: Train the model
model = MultinomialNB()
model.fit(X_tfidf, y)

print("\n================================")
print("       SPAM MAIL DETECTOR")
print("================================")

print("\nModel trained successfully!")
print("Enter an SMS message to check it.")
print("Type 'exit' to close the application.")


# Step 7: Accept user input
while True:

    message = input("\nEnter your message: ")

    if message.lower().strip() == "exit":
        print("\nThank you for using Spam Mail Detector!")
        break

    if not message.strip():
        print("Please enter a valid message.")
        continue

    # Step 8: Convert user message into numerical features
    message_tfidf = vectorizer.transform([message])

    # Step 9: Predict message
    prediction = model.predict(message_tfidf)[0]

    # Step 10: Get prediction probabilities
    probabilities = model.predict_proba(message_tfidf)[0]

    confidence = probabilities[prediction] * 100

    # Step 11: Display result
    print("\n---------- RESULT ----------")

    if prediction == 1:
        print("Prediction: SPAM")
    else:
        print("Prediction: HAM")

    print(f"Prediction confidence: {confidence:.2f}%")

    print("----------------------------")
