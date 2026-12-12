# Day 3 - Text Preprocessing

import string

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

# Download NLTK data
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("omw-1.4")

# Tools used throughout the script
stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()


def preprocess_message(message):
    # 1. Lowercase
    message = message.lower()

    # 2. Remove punctuation
    message = message.translate(
        str.maketrans("", "", string.punctuation)
    )

    # 3. Tokenization
    tokens = message.split()

    # 4. Remove stopwords, but preserve important words
    important_words = {"not", "no", "now"}
    filtered_tokens = [
        word for word in tokens
        if word not in stop_words or word in important_words
    ]

    # 5. Lemmatization
    cleaned_tokens = [
        lemmatizer.lemmatize(word, pos="v")
        for word in filtered_tokens
    ]

    return " ".join(cleaned_tokens)


# ---------- Step-by-step demo ----------
message = "WIN a FREE iPhone NOW!!!"

print("Original message:")
print(message)

cleaned_message = message.lower()
print("\nAfter lowercasing:")
print(cleaned_message)

cleaned_message = cleaned_message.translate(
    str.maketrans("", "", string.punctuation)
)
print("\nAfter removing punctuation:")
print(cleaned_message)

tokens = cleaned_message.split()
print("\nAfter tokenization:")
print(tokens)
print("\nNumber of tokens:")
print(len(tokens))

filtered_tokens = [word for word in tokens if word not in stop_words]
print("\nAfter stopword removal:")
print(filtered_tokens)

words = ["playing", "studies", "connected", "running"]

print("\nStemming results:")
for word in words:
    print(word, "->", stemmer.stem(word))

print("\nLemmatization results:")
for word in words:
    print(word, "->", lemmatizer.lemmatize(word, pos="v"))


# ---------- Test the function ----------
sample_message = "WIN a FREE iPhones NOW!!! Claim your prize!"

result = preprocess_message(sample_message)

print("\nFinal preprocessed message:")
print(result)