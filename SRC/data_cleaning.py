
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords

# ==========================================
# 1. FILE PATHS
# ==========================================

INPUT_PATH = r"C:\Users\ARYAN MAHAKUR\Desktop\VS CODE\PROJECT_3_INTERNSHIP\Data\extracted_resumes.csv"

OUTPUT_PATH = r"C:\Users\ARYAN MAHAKUR\Desktop\VS CODE\PROJECT_3_INTERNSHIP\Data\processed_resumes.csv"


# ==========================================
# 2. LOAD DATASET
# ==========================================

df = pd.read_csv(INPUT_PATH)

original_shape = df.shape

print("Original Dataset Shape:", original_shape)


# ==========================================
# 3. DATA CLEANING
# ==========================================

df.dropna(
    subset=["resume_id", "category", "resume_text"],
    inplace=True
)

df = df[
    df["resume_text"].astype(str).str.strip() != ""
]

df.drop_duplicates(inplace=True)

df.drop_duplicates(
    subset=["resume_id"],
    inplace=True
)

df.reset_index(drop=True, inplace=True)


# ==========================================
# 4. TEXT NORMALIZATION
# ==========================================

# Preserve original resume text
df["resume_text"] = df["resume_text"].astype(str)

# Convert text to lowercase
df["normalized_text"] = df["resume_text"].str.lower()


# ==========================================
# 5. STOPWORD REMOVAL
# ==========================================

nltk.download("stopwords", quiet=True)

stop_words = set(stopwords.words("english"))

# Preserve negation words
stop_words.difference_update(
    {"no", "not", "nor", "never"}
)

df["clean_text"] = df["normalized_text"].apply(
    lambda text: " ".join(
        word for word in text.split()
        if word not in stop_words
    )
)


# ==========================================
# 6. TOKENIZATION
# ==========================================

df["tokens"] = df["clean_text"].apply(
    lambda text: text.split()
)


# ==========================================
# 7. RESUME SECTION EXTRACTION
# ==========================================

section_headings = {
    "skills": [
        "skills",
        "technical skills",
        "key skills",
        "core competencies",
        "technical competencies"
    ],

    "education": [
        "education",
        "educational qualifications",
        "academic qualifications",
        "academic background"
    ],

    "experience": [
        "experience",
        "work experience",
        "professional experience",
        "employment history"
    ],

    "projects": [
        "projects",
        "academic projects",
        "personal projects",
        "key projects"
    ],

    "certifications": [
        "certifications",
        "certificates",
        "professional certifications"
    ]
}

heading_map = {
    heading: section
    for section, headings in section_headings.items()
    for heading in headings
}


def extract_sections(text):

    result = {
        section: ""
        for section in section_headings
    }

    current_section = None

    for line in text.splitlines():

        heading = line.lower().strip()

        heading = re.sub(
            r"^\d+[\.\)]\s*|[:\-|]+$",
            "",
            heading
        )

        heading = re.sub(
            r"[^a-z\s]",
            "",
            heading
        ).strip()

        if heading in heading_map:

            current_section = heading_map[heading]

            continue

        if current_section:

            result[current_section] += line.strip() + "\n"

    return pd.Series(result)


section_data = df["resume_text"].apply(
    extract_sections
)

df = pd.concat(
    [df, section_data],
    axis=1
)


# ==========================================
# 8. SKILL EXTRACTION
# ==========================================

skills_list = [
    "python", "java", "c++", "c", "c#",
    "javascript", "typescript", "sql",
    "html", "css",

    "machine learning",
    "deep learning",
    "artificial intelligence",
    "natural language processing",
    "computer vision",
    "reinforcement learning",

    "tensorflow", "pytorch", "keras",
    "scikit-learn", "pandas", "numpy",
    "matplotlib", "seaborn", "opencv",

    "flask", "django", "fastapi",
    "streamlit", "react", "node.js",

    "mongodb", "mysql", "postgresql",
    "git", "github", "docker",
    "kubernetes", "aws", "azure",

    "data analysis",
    "data visualization",
    "power bi", "tableau", "excel",
    "agile", "scrum"
]


def extract_skills(text):

    text = text.lower()

    found = []

    for skill in skills_list:

        pattern = (
            r"(?<![a-z0-9])"
            + re.escape(skill)
            + r"(?![a-z0-9])"
        )

        if re.search(pattern, text):

            found.append(skill)

    return found


df["extracted_skills"] = df["skills"].apply(
    extract_skills
)


# ==========================================
# 9. EDUCATION EXTRACTION
# ==========================================

df["extracted_education"] = (
    df["education"].str.strip()
)


# ==========================================
# 10. EXPERIENCE EXTRACTION
# ==========================================

df["extracted_experience"] = (
    df["experience"].str.strip()
)


# ==========================================
# 11. PROJECT EXTRACTION
# ==========================================

df["extracted_projects"] = (
    df["projects"].str.strip()
)


# ==========================================
# 12. CERTIFICATION EXTRACTION
# ==========================================

df["extracted_certifications"] = (
    df["certifications"].str.strip()
)


# ==========================================
# 13. SAVE PROCESSED DATASET
# ==========================================

df.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig"
)


# ==========================================
# 14. FINAL VALIDATION
# ==========================================

print("\n========== PROCESSING SUMMARY ==========")

print("Original Dataset Shape:", original_shape)

print("Processed Dataset Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print(
    "\nDuplicate Resume IDs:",
    df["resume_id"].duplicated().sum()
)

print(
    "\nEmpty Resume Text:",
    (df["resume_text"].str.strip() == "").sum()
)

print("\nExtracted Information Sample:")

print(
    df[[
        "resume_id",
        "extracted_skills",
        "extracted_education",
        "extracted_experience",
        "extracted_projects",
        "extracted_certifications"
    ]].head(3).to_string(index=False)
)


# ==========================================
# 15. COMPLETION
# ==========================================

print("\n====================================")
print("PREPROCESSING COMPLETED SUCCESSFULLY")
print("====================================")

print("Saved Dataset:", OUTPUT_PATH)

print("Original Dataset remains unchanged.")
