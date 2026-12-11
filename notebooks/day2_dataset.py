
import pandas as pd

data = pd.read_csv(
    "dataset/SMSSpamCollection.tsv",
    sep="\t",
    header=None,
    names=["label", "message"]
)

print(data.head())
print("\nDataset shape:")
print(data.shape)

print("\nColumn names:")
print(data.columns)

print("\nDataset information:")

# Count spam and ham messages
print("\nMessage distribution:")
print(data["label"].value_counts())

# Calculate percentage of each category
print("\nMessage percentages:")
print(data["label"].value_counts(normalize=True) * 100)

# Check missing values
print("\nMissing values:")
print(data.isnull().sum())

# Check duplicate messages
print("\nDuplicate rows:")
# Check duplicate rows
print("\nDuplicate rows:")
print(data.duplicated().sum())
# Display first 10 duplicate rows
print("\nFirst 10 duplicate rows:")
print(data[data.duplicated()].head(10))
# Remove duplicate rows
data = data.drop_duplicates()

# Check dataset after cleaning
print("\nDataset shape after removing duplicates:")
print(data.shape)

print("\nDuplicates remaining:")
print(data.duplicated().sum())
# Check class distribution after cleaning
print("\nMessage distribution after cleaning:")
print(data["label"].value_counts())

print("\nMessage percentages after cleaning:")
print(data["label"].value_counts(normalize=True) * 100)