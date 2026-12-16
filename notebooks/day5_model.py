
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
# ------------------------------------------------
# Part 1: Load the SMS dataset
# ------------------------------------------------

data = pd.read_csv(
    "dataset/SMSSpamCollection.tsv",
    sep="\t",
    header=None,
    names=["label", "message"]
)

# Remove duplicate messages
data = data.drop_duplicates()

# ------------------------------------------------
# Part 2: Separate messages and labels
# ------------------------------------------------

X = data["message"]
y = data["label"]

print("Dataset shape:", data.shape)

print("\nLabel distribution:")
print(y.value_counts())

print("\nFirst five messages:")
print(data.head())

# ------------------------------------------------
# Part 3: Split training and testing data
# ------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining messages:", len(X_train))
print("Testing messages:", len(X_test))


# ------------------------------------------------
# Part 4: Convert text into TF-IDF features
# ------------------------------------------------

vectorizer = TfidfVectorizer(max_features=3000)

# Learn vocabulary and IDF weights from training data
X_train_tfidf = vectorizer.fit_transform(X_train)

# Apply the same vocabulary and weights to test data
X_test_tfidf = vectorizer.transform(X_test)

print("\nTraining TF-IDF shape:", X_train_tfidf.shape)
print("Testing TF-IDF shape:", X_test_tfidf.shape)


# ------------------------------------------------
# Part 5: Train the Naive Bayes model
# ------------------------------------------------

model = MultinomialNB()

# Train using training messages and their labels
model.fit(X_train_tfidf, y_train)

print("\nModel training completed!")

# ------------------------------------------------
# Part 6: Make predictions
# ------------------------------------------------

y_pred = model.predict(X_test_tfidf)

print("\nPredictions completed!")

print("\nFirst 10 actual labels:")
print(y_test.iloc[:10].tolist())

print("\nFirst 10 predicted labels:")
print(y_pred[:10])
# ------------------------------------------------
# Part 7: Compare actual and predicted labels
# ------------------------------------------------

results = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})

print("\nFirst 20 prediction comparisons:")
print(results.head(20).to_string(index=False))

