
import os

base_folder = r"C:\Users\ARYAN MAHAKUR\Downloads\archive (12)"

print("========== RESUME FOLDER STRUCTURE ==========")

for root, dirs, files in os.walk(base_folder):
    pdfs = [f for f in files if f.lower().endswith(".pdf")]

    if pdfs:
        print(f"\nFolder: {root}")
        print("PDF count:", len(pdfs))

        for file in pdfs[:5]:
            print("  ", file)

print("\n========== COMPLETED ==========")
