
# Day 4 - Feature Extraction

from sklearn.feature_extraction.text import CountVectorizer

# Sample messages
messages = [
    "win free prize",
    "free prize now",
    "hello friend"
]

# Create Bag of Words vectorizer
vectorizer = CountVectorizer()

# Convert messages into numerical features
features = vectorizer.fit_transform(messages)

# Display vocabulary
print("Vocabulary:")
print(vectorizer.get_feature_names_out())

# Display numerical representation
print("\nNumerical representation:")
print(features.toarray())

# ---------- TF-IDF Experiment ----------


from sklearn.feature_extraction.text import TfidfVectorizer

# Create TF-IDF vectorizer
tfidf_vectorizer = TfidfVectorizer()

# Convert messages into TF-IDF features
tfidf_features = tfidf_vectorizer.fit_transform(messages)

# Display vocabulary
print("\nTF-IDF Vocabulary:")
print(tfidf_vectorizer.get_feature_names_out())

# Display TF-IDF values
print("\nTF-IDF Numerical Representation:")
print(tfidf_features.toarray())



# Day 4 - TF-IDF on the real SMS dataset

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# Load the cleaned dataset
data = pd.read_csv(
    "dataset/SMSSpamCollection.tsv",
    sep="\t",
    header=None,
    names=["label", "message"]
)

# Remove duplicate messages
data = data.drop_duplicates()

# Separate messages and labels
X = data["message"]
y = data["label"]

# Create TF-IDF vectorizer
vectorizer = TfidfVectorizer(
    max_features=3000
)

# Convert text into numerical features
X_tfidf = vectorizer.fit_transform(X)

# Display results
print("Dataset shape:", data.shape)
print("Number of messages:", len(X))
print("Number of features:", len(vectorizer.get_feature_names_out()))

print("\nTF-IDF matrix shape:")
print(X_tfidf.shape)

print("\nFirst message:")
print(X.iloc[0])

print("\nFirst message numerical representation:")
print(X_tfidf[0].toarray())

print("\nFirst 20 vocabulary words:")
print(vectorizer.get_feature_names_out()[:20])
