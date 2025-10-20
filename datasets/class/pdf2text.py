from PyPDF2 import PdfReader
import os
import json

def extract_text_from_pdf(files):
    text = ""
    for pdf in files:
        pdf_reader = PdfReader(pdf, strict=False)
        for page in pdf_reader.pages:
            text += page.extract_text()
    return text

dir = "D"
res = {}
for file in os.listdir(dir):
    if str(file)[0] != str(dir):
        continue
    try:
        file_path = os.path.join(dir, file)
        print(file)
        text = extract_text_from_pdf([file_path])
        res[str(file)] = text
    except TypeError:
        continue

output_dir = os.path.join(dir, "text.json")
with open(output_dir, 'w') as json_file:
    json.dump(res, json_file, indent=4) 