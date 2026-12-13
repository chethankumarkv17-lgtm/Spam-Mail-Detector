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
- [ ] Day 4 - TF-IDF feature extraction
- [ ] Day 5 - Model training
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

## Upcoming Work

Day 4 will be postponed for tomarooww focus on converting cleaned text into numerical features using TF-IDF so that a Machine Learning model can process messages because pk birthday held so .
