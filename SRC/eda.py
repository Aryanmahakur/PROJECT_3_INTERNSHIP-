
# ==========================================
# 1. IMPORT LIBRARIES
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
from collections import Counter
from wordcloud import WordCloud

sns.set_theme(style="whitegrid")

# ==========================================
# 2. LOAD DATASET
# ==========================================

DATA_PATH = r"C:\Users\ARYAN MAHAKUR\Desktop\VS CODE\PROJECT_3_INTERNSHIP\Data\extracted_resumes.csv"

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

df.head()

# ============================================================
# SMARTATS - RESUME DATASET EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================

# Install if required:
# pip install pandas numpy matplotlib seaborn wordcloud

# 1. IMPORT LIBRARIES
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re

from collections import Counter
from wordcloud import WordCloud
from IPython.display import display

sns.set_theme(style="whitegrid")

# 2. LOAD DATASET
DATA_PATH = r"C:\Users\ARYAN MAHAKUR\Desktop\VS CODE\PROJECT_3_INTERNSHIP\Data\extracted_resumes.csv"

df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("SMARTATS - RESUME DATASET EDA")
print("=" * 60)

# 3. BASIC DATASET INFORMATION
print("\n1. DATASET OVERVIEW")
print("-" * 40)

print("Dataset Shape:", df.shape)
print("Total Resumes:", len(df))
print("Total Columns:", len(df.columns))
print("Columns:", df.columns.tolist())
print("Total Categories:", df["category"].nunique())

print("\nDataset Information:")
df.info()

print("\nFirst 5 Records:")
display(df.head())

# 4. MISSING VALUES
print("\n2. MISSING VALUE ANALYSIS")
print("-" * 40)

print(df.isnull().sum())

df["resume_text"] = df["resume_text"].fillna("")
df["category"] = df["category"].fillna("UNKNOWN")

empty_resumes = (df["resume_text"].str.strip() == "").sum()

print("\nEmpty Resumes:", empty_resumes)

# 5. DUPLICATE ANALYSIS
print("\n3. DUPLICATE ANALYSIS")
print("-" * 40)

print("Duplicate Rows:", df.duplicated().sum())
print("Duplicate Resume IDs:", df["resume_id"].duplicated().sum())

# 6. CATEGORY DISTRIBUTION
print("\n4. CATEGORY DISTRIBUTION")
print("-" * 40)

category_counts = df["category"].value_counts()
display(category_counts.to_frame("Resume Count"))

plt.figure(figsize=(14, 8))
sns.barplot(x=category_counts.values, y=category_counts.index)
plt.title("Resume Distribution Across Categories")
plt.xlabel("Number of Resumes")
plt.ylabel("Category")
plt.tight_layout()
plt.show()

# Category percentage
category_percentage = (
    df["category"].value_counts(normalize=True) * 100
)

print("\nCategory Distribution (%):")
display(category_percentage.round(2).to_frame("Percentage"))

# 7. RESUME LENGTH ANALYSIS
print("\n5. RESUME LENGTH ANALYSIS")
print("-" * 40)

df["char_count"] = df["resume_text"].str.len()

df["word_count"] = df["resume_text"].apply(
    lambda text: len(text.split())
)

print("\nCharacter Count Statistics:")
display(df["char_count"].describe())

print("\nWord Count Statistics:")
display(df["word_count"].describe())

# Word count histogram
plt.figure(figsize=(12, 6))
sns.histplot(df["word_count"], bins=50, kde=True)
plt.title("Distribution of Resume Word Counts")
plt.xlabel("Number of Words")
plt.ylabel("Number of Resumes")
plt.tight_layout()
plt.show()

# Character count histogram
plt.figure(figsize=(12, 6))
sns.histplot(df["char_count"], bins=50, kde=True)
plt.title("Distribution of Resume Character Counts")
plt.xlabel("Number of Characters")
plt.ylabel("Number of Resumes")
plt.tight_layout()
plt.show()

# 8. CATEGORY-WISE RESUME LENGTH
print("\n6. CATEGORY-WISE WORD COUNT")
print("-" * 40)

category_word_stats = (
    df.groupby("category")["word_count"]
    .agg(["count", "mean", "median", "min", "max"])
    .sort_values("mean", ascending=False)
)

display(category_word_stats.round(2))

plt.figure(figsize=(14, 8))
sns.barplot(
    data=df,
    x="word_count",
    y="category",
    estimator="mean",
    errorbar=None
)
plt.title("Average Resume Word Count by Category")
plt.xlabel("Average Word Count")
plt.ylabel("Category")
plt.tight_layout()
plt.show()

# 9. TOP FREQUENT WORDS
print("\n7. MOST FREQUENT WORDS")
print("-" * 40)

all_text = " ".join(df["resume_text"].astype(str)).lower()

words = re.findall(r"\b[a-zA-Z]{2,}\b", all_text)

stop_words = {
    "the", "and", "for", "with", "from", "this",
    "that", "are", "was", "were", "have", "has",
    "you", "your", "our", "their", "his", "her",
    "will", "can", "not", "but", "all", "any",
    "www", "com", "email", "phone", "address",
    "name", "resume", "curriculum", "vitae"
}

filtered_words = [
    word for word in words
    if word not in stop_words
]

word_counts = Counter(filtered_words)

top_30 = pd.DataFrame(
    word_counts.most_common(30),
    columns=["Word", "Frequency"]
)

display(top_30)

# Top 20 frequent words visualization
top_20 = pd.DataFrame(
    word_counts.most_common(20),
    columns=["Word", "Frequency"]
)

plt.figure(figsize=(12, 7))
sns.barplot(data=top_20, x="Frequency", y="Word")
plt.title("Top 20 Most Frequent Words")
plt.tight_layout()
plt.show()

# 10. WORD CLOUD
print("\n8. WORD CLOUD")
print("-" * 40)

wordcloud = WordCloud(
    width=1200,
    height=600,
    background_color="white",
    max_words=150
).generate(" ".join(filtered_words))

plt.figure(figsize=(14, 7))
plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")
plt.title("Resume Dataset Word Cloud")
plt.show()

# 11. RESUME TEXT SAMPLE
print("\n9. SAMPLE RESUME TEXT")
print("-" * 40)

sample_resume = df[df["resume_text"].str.strip() != ""].iloc[0]

print("Resume ID:", sample_resume["resume_id"])
print("Category:", sample_resume["category"])
print("\nResume Text (First 1500 Characters):\n")
print(sample_resume["resume_text"][:1500])

# 12. FINAL EDA SUMMARY
print("\n" + "=" * 60)
print("FINAL EDA SUMMARY")
print("=" * 60)

print("Total Resumes:", len(df))
print("Total Categories:", df["category"].nunique())
print("Empty Resumes:", empty_resumes)
print("Duplicate Rows:", df.duplicated().sum())
print("Duplicate Resume IDs:", df["resume_id"].duplicated().sum())

print("Average Word Count:", round(df["word_count"].mean(), 2))
print("Median Word Count:", round(df["word_count"].median(), 2))
print("Minimum Word Count:", df["word_count"].min())
print("Maximum Word Count:", df["word_count"].max())

print("\nLargest Category:")
print(category_counts.idxmax(), "-", category_counts.max())

print("\nSmallest Category:")
print(category_counts.idxmin(), "-", category_counts.min())

# 13. SAVE EDA DATA
df.to_csv("Data/resumes_with_eda_features.csv", index=False)

category_word_stats.to_csv("Data/category_word_statistics.csv")

print("\nEDA files saved successfully!")
print("1. Data/resumes_with_eda_features.csv")
print("2. Data/category_word_statistics.csv")h

print("\nEDA COMPLETED!")
