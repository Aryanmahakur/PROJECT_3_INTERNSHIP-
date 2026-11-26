
import os

base_folder = r"C:\Users\ARYAN MAHAKUR\Downloads\archive (12)"

pdf_folder = os.path.join(base_folder, "Resume")
data_folder = os.path.join(base_folder, "data", "data")

print("========== PDF RESUMES ==========")

if os.path.exists(pdf_folder):
    pdf_files = [
        f for f in os.listdir(pdf_folder)
        if f.lower().endswith(".pdf")
    ]

    print("Total PDF resumes:", len(pdf_files))

    for file in pdf_files[:10]:
        print(file)
else:
    print("Resume folder not found!")

print("\n========== DATASET FILES ==========")

if os.path.exists(data_folder):
    for file in os.listdir(data_folder):
        print(file)
else:
    print("Dataset folder not found!")

print("\nInspection completed.")
