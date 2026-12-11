
# Spam Mail Detector

## Project Overview
A Machine Learning project that identifies spam and legitimate messages.

## Objective
To classify text messages as Spam or Ham using Natural Language Processing.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- NLTK
- Matplotlib

## Project Roadmap
- [x] Day 1 - Environment setup
- [x] Day 2 - Dataset exploration
- [ ] Day 3 - Text preprocessing
- [ ] Day 4 - TF-IDF feature extraction
- [ ] Day 5 - Model training
- [ ] Day 6 - Model evaluation
- [ ] Day 7 - Application development

## Day 2: Dataset Exploration and Cleaning

### Dataset
This project uses the UCI SMS Spam Collection dataset.

- Original messages: 5,572
- Original columns: `label`, `message`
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

### Tools Used
- Python
- Pandas
- VS Code
- Git and GitHub

**Progress:** Day 2 completed — dataset exploration and cleaning.

