# Day 4 - Feature Extraction (Bag of Words + TF-IDF)

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------
# Part 1: Bag of Words on toy messages
# ---------------------------------------------------------
messages = [
    "win free prize",
    "free prize now",
    "hello friend"
]

vectorizer_bow = CountVectorizer()
features = vectorizer_bow.fit_transform(messages)

print("Vocabulary:")
print(vectorizer_bow.get_feature_names_out())

print("\nNumerical representation:")
print(features.toarray())

# ---------------------------------------------------------
# Part 2: TF-IDF on toy messages
# ---------------------------------------------------------
tfidf_toy = TfidfVectorizer()
tfidf_features = tfidf_toy.fit_transform(messages)

print("\nTF-IDF Vocabulary:")
print(tfidf_toy.get_feature_names_out())

print("\nTF-IDF Numerical Representation:")
print(np.round(tfidf_features.toarray(), 3))

# ---------------------------------------------------------
# Part 3: TF-IDF on the real SMS dataset
# ---------------------------------------------------------
data = pd.read_csv(
    "dataset/SMSSpamCollection.tsv",
    sep="\t",
    header=None,
    names=["label", "message"]
)

# Remove duplicate messages
data = data.drop_duplicates()

X = data["message"]
y = data["label"]

# Split FIRST to avoid data leakage
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Fit the vectorizer on training data only
# (try stop_words="english" or ngram_range=(1, 2) to experiment)
vectorizer = TfidfVectorizer(max_features=3000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

words = vectorizer.get_feature_names_out()

print("\n--- Dataset info ---")
print("Dataset shape:", data.shape)
print("Training messages:", X_train.shape[0])
print("Test messages:", X_test.shape[0])
print("Number of features:", len(words))

print("\nTrain TF-IDF matrix shape:", X_train_tfidf.shape)
print("Test TF-IDF matrix shape:", X_test_tfidf.shape)

# Inspect the first training message
print("\nFirst training message:")
print(X_train.iloc[0])

row = X_train_tfidf[0].toarray()[0]
nonzero = np.nonzero(row)[0]

print("\nNon-zero TF-IDF terms for the first training message:")
for i in nonzero:
    print(f"{words[i]}: {row[i]:.4f}")

print("\nFirst 20 vocabulary words:")
print(words[:20])