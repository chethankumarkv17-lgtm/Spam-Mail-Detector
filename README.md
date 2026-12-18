# Spam Mail Detector

## Project Overview
A Machine Learning project that identifies spam and legitimate messages.

## Objective
To classify text messages as Spam or Ham using Natural Language Processing and Machine Learning.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- NLTK
- Matplotlib
- Git and GitHub

## Project Roadmap
- [x] Day 1 - Environment setup
- [x] Day 2 - Dataset exploration and cleaning
- [x] Day 3 - Text preprocessing
- [x] Day 4 - TF-IDF feature extraction
- [x] Day 5 - Model training
- [ ] Day 6 - Model evaluation
- [ ] Day 7 - Application development

## Day 2: Dataset Exploration and Cleaning

### Dataset
This project uses the UCI SMS Spam Collection dataset.

- Original messages: 5,572
- Original columns: `label`, `message`
- Duplicate rows identified: 403
- HAM messages after cleaning: 4,516
- SPAM messages after cleaning: 653
- Final messages: 5,169

### Data Exploration
Using Pandas, I explored:
- Dataset shape and column names
- Data types and missing values
- HAM and SPAM message distribution
- Duplicate records

### Data Cleaning
- Checked for missing values: none found.
- Identified 403 duplicate rows.
- Removed duplicate rows using Pandas `drop_duplicates()`.
- Verified that no duplicate rows remained.

### Final Class Distribution

| Label | Messages | Percentage |
|---|---:|---:|
| HAM | 4,516 | 87.37% |
| SPAM | 653 | 12.63% |

## Day 3: Text Preprocessing

### Objective
To clean and prepare text messages for Machine Learning.

### Techniques Implemented
1. **Lowercasing:** Converted messages to lowercase using Python's `lower()`.
2. **Punctuation removal:** Removed punctuation using Python's `string` module and `translate()`.
3. **Tokenization:** Split messages into individual words using `split()`.
4. **Stopword removal:** Removed common English words using NLTK.
5. **Stemming:** Experimented with NLTK's Porter Stemmer.
6. **Lemmatization:** Used NLTK's WordNet Lemmatizer to convert words into their base forms.

### Reusable Preprocessing Function
Created a `preprocess_message()` function that combines:
- Lowercasing
- Punctuation removal
- Tokenization
- Stopword removal while preserving selected important words such as `not`, `no`, and `now`
- Lemmatization

### Example

**Original message:**
`WIN a FREE iPhones NOW!!! Claim your prize!`

**Preprocessed message:**
`win free iphones now claim prize`

### Key Learning
- Understood the difference between stemming and lemmatization.
- Learned why removing negation words such as `not` can change a message's meaning.
- Practised writing reusable Python functions.
- Learned to debug Python indentation and missing-import errors.

**Progress:** Day 3 completed — text preprocessing.

## Day 4: Feature Extraction using TF-IDF

### What I learned
- Understanding Bag of Words (BoW).
- Converting text messages into numerical representations.
- Understanding Term Frequency (TF) and Inverse Document Frequency (IDF).
- Implementing TF-IDF using Scikit-learn.
- Understanding sparse matrices and vocabulary generation.

### Practical implementation

Created:
- `notebooks/day4_tfidf.py`

Applied TF-IDF to the real SMS Spam Collection dataset.

**Dataset results:**
- Total messages: 5,169
- Maximum vocabulary features: 3,000
- TF-IDF matrix shape: `(5169, 3000)`

### Key concepts
- Bag of Words represents text using word counts.
- TF-IDF assigns weights based on how informative words are across documents.
- Sparse matrices efficiently represent text data containing many zero values.
- `max_features=3000` limits the vocabulary to at most 3,000 features.

### Technologies used
- Python
- Pandas
- NumPy
- Scikit-learn
- TF-IDF Vectorizer

### Day 4 Status
Completed: Bag of Words, TF-IDF and real-world dataset feature extraction.

## Day 5: Model Training using Multinomial Naive Bayes

### What I learned
- Split the dataset into training and testing sets using `train_test_split()`.
- Used `stratify=y` to maintain the original class distribution.
- Converted text messages into numerical features using TF-IDF.
- Learned why the vectorizer must be fitted only on training data to prevent data leakage.
- Trained a Multinomial Naive Bayes classifier using `MultinomialNB()`.
- Generated predictions using `model.predict()`.
- Compared actual labels with predicted labels.

### Implementation
- File: `notebooks/day5_model.py`
- Algorithm: Multinomial Naive Bayes
- Feature extraction: TF-IDF
- Maximum features: 3,000

### Dataset Split
- Total cleaned messages: 5,169
- Training messages: 4,135
- Testing messages: 1,034

### Day 5 Status
- [x] Dataset loading and cleaning
- [x] Training/testing split
- [x] TF-IDF feature extraction
- [x] Model training
- [x] Prediction generation
- [x] Actual vs predicted comparison

## Day 6: Model Evaluation

### Topics Learned
- Model evaluation and performance measurement.
- Accuracy score to measure correct predictions.
- Confusion Matrix to understand model predictions.
- True Positive (TP), True Negative (TN), False Positive (FP), and False Negative (FN).
- Precision to measure the reliability of spam predictions.
- Recall to measure how many actual spam messages are detected.
- F1-score to understand the balance between precision and recall.
- Classification Report for detailed model evaluation.

### Implementation
Created `notebooks/day6_evaluation.py` using Scikit-learn.

Evaluation metrics implemented:
- `accuracy_score()`
- `confusion_matrix()`
- `precision_score()`
- `recall_score()`
- `f1_score()`
- `classification_report()`

### Model Results

- Accuracy: 97.68%
- Confusion Matrix:
  ```
  [[894   0]
   [ 24 116]]
  ```

### Key Learning
Learned how to evaluate a trained Naive Bayes spam detection model using different performance metrics and understand its classification errors.

### Day 6 Status
Completed model evaluation and performance analysis.
