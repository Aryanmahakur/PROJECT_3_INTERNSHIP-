
import os
import fitz
import pandas as pd
from tqdm import tqdm

BASE_DIR = r"C:\Users\ARYAN MAHAKUR\Downloads\archive (12)\data\data"

records = []

for category in os.listdir(BASE_DIR):

    category_path = os.path.join(BASE_DIR, category)

    if not os.path.isdir(category_path):
        continue

    pdf_files = [
        f for f in os.listdir(category_path)
        if f.lower().endswith(".pdf")
    ]

    print(f"\nProcessing {category}: {len(pdf_files)} PDFs")

    for filename in tqdm(pdf_files):

        pdf_path = os.path.join(category_path, filename)

        try:
            doc = fitz.open(pdf_path)

            text = "\n".join(
                page.get_text() for page in doc
            )

            doc.close()

            records.append({
                "resume_id": filename.replace(".pdf", ""),
                "category": category,
                "resume_text": text.strip()
            })

        except Exception as e:
            print(f"Error: {filename} - {e}")

df = pd.DataFrame(records)

output_path = "Data/extracted_resumes.csv"
df.to_csv(output_path, index=False, encoding="utf-8-sig")

print("\n========== EXTRACTION SUMMARY ==========")
print("Total resumes:", len(df))
print("Empty resumes:", (df["resume_text"].str.len() == 0).sum())
print("Categories:", df["category"].nunique())
print("Saved to:", output_path)
