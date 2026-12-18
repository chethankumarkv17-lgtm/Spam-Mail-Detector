# Spam Mail Detector

A Machine Learning project that detects whether an SMS message is Spam or Ham using Natural Language Processing (NLP) and Naive Bayes classification.

## Project Overview

The Spam Mail Detector analyses SMS messages and predicts whether they are spam or legitimate messages.

The project uses the SMS Spam Collection dataset and Scikit-learn to train a machine learning model.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- NLP (Natural Language Processing)
- TF-IDF Vectorization
- Multinomial Naive Bayes
- Git and GitHub

<<<<<<< HEAD
## Project Roadmap
- [x] Day 1 - Environment setup
- [x] Day 2 - Dataset exploration and cleaning
- [x] Day 3 - Text preprocessing
- [x] Day 4 - TF-IDF feature extraction
- [x] Day 5 - Model training
- [x] Day 6 - Model evaluation
- [ ] Day 7 - Application development
=======
## Project Structure
>>>>>>> bdbef6f (Day 7: Build spam mail detection application)

```text
Spam-Mail-Detector/
│
├── dataset/
│   └── SMSSpamCollection.tsv
│
├── notebooks/
│   ├── day2_dataset.py
│   ├── day3_preprocessing.py
│   ├── day4_tfidf.py
│   ├── day5_model.py
│   └── day6_evaluation.py
│
├── app.py
├── README.md
├── requirements.txt
└── .gitignore
```

## Dataset

Dataset: SMS Spam Collection

- Total original messages: 5,572
- Original Ham messages: 4,825
- Original Spam messages: 747
- Duplicate rows: 403
- Dataset after removing duplicates: 5,169 messages

## 7-Day Development Journey

### Day 1: Project Setup
- Created the project structure.
- Configured Python virtual environment.
- Installed required libraries.
- Initialized Git and GitHub repository.

### Day 2: Dataset Collection and Exploration
- Downloaded SMS Spam Collection dataset.
- Loaded dataset using Pandas.
- Analysed spam and ham distribution.
- Checked missing values and duplicate messages.
- Removed duplicate rows.

### Day 3: Text Preprocessing
- Learned text lowercasing.
- Removed punctuation.
- Performed tokenization.
- Learned stopword removal.
- Explored stemming and lemmatization.
- Preserved important words such as not and no.

### Day 4: Feature Extraction
- Learned Bag of Words.
- Learned TF-IDF Vectorization.
- Converted text messages into numerical features.
- Used TfidfVectorizer with max_features=3000.

### Day 5: Model Training
- Split dataset into training and testing sets.
- Used Multinomial Naive Bayes.
- Trained the model using TF-IDF features.
- Generated spam and ham predictions.

### Day 6: Model Evaluation
- Learned model evaluation.
- Calculated accuracy.
- Created confusion matrix.
- Learned precision, recall and F1-score.
- Generated classification report.

Evaluation results:

- Accuracy: 97.68%
- Confusion Matrix:

```text
[[894   0]
 [ 24 116]]
```

### Day 7: Application Development
- Created an interactive command-line application.
- Loaded and trained the Naive Bayes model.
- Accepted SMS messages from users.
- Converted user messages using TF-IDF.
- Predicted Spam or Ham.
- Displayed prediction confidence.
- Added an exit option.

## How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/chethankumarkv17-lgtm/Spam-Mail-Detector.git
```

### 2. Navigate into the project

```bash
cd Spam-Mail-Detector
```

### 3. Create virtual environment

```bash
python -m venv venv
```

### 4. Activate virtual environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
python app.py
```

## Application Features

- Detects spam and legitimate SMS messages.
- Uses TF-IDF for text feature extraction.
- Uses Multinomial Naive Bayes for classification.
- Displays prediction confidence.
- Supports multiple message predictions in one session.

## Future Improvements

- Develop a web-based interface.
- Improve spam detection performance.
- Experiment with other machine learning algorithms.
- Save and load trained models instead of training every time the application starts.

## Author

Developed as a 7-day Machine Learning learning project.

GitHub: https://github.com/chethankumarkv17-lgtm/Spam-Mail-Detector
