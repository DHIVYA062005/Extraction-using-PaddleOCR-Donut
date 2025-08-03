
# import streamlit as st
# import requests

# # Title
# st.title("Text Extractor 🧠")

# # Radio button to simulate upload types
# upload_mode = st.radio("Choose input method:", ["Upload Image"])

# # Image uploader
# uploaded_file = None
# if upload_mode == "Upload Image":
#     uploaded_file = st.file_uploader("Upload an Image", type=["png", "jpg", "jpeg"])

# if uploaded_file:
#     # Display the image
#     st.image(uploaded_file, caption="Uploaded Image", use_column_width=True)

#     # Show a loading spinner while processing
#     with st.spinner("Extracting text using PaddleOCR..."):
#         # Send image to FastAPI backend
#         files = {"file": uploaded_file.getvalue()}
#         response = requests.post("http://127.0.0.1:8000/ocr", files={"file": uploaded_file})
        
#         if response.status_code == 200:
#             result_data = response.json()
#             recognized = result_data["results"]

#             if recognized:
#                 st.subheader("📝 Extracted Text:")
#                 for item in recognized:
#                     st.write(f"**{item['text']}** (Confidence: {item['confidence']:.2f})")

#                 # Full Text Area
#                 full_text = "\n".join([item["text"] for item in recognized])
#                 st.text_area("Full Text Output", full_text, height=200)
#             else:
#                 st.warning("No text detected.")
#         else:
#             st.error("Failed to extract text. Backend error.")

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from paddleocr import PaddleOCR
from pdf2image import convert_from_bytes
import cv2
import numpy as np
import os
import uvicorn

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ocr = PaddleOCR(use_angle_cls=True, lang='en')

def preprocess_image(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary

@app.post("/ocr_pdf")
async def ocr_pdf(file: UploadFile = File(...)):
    contents = await file.read()

    # Convert PDF pages to images
    try:
        pages = convert_from_bytes(contents, dpi=300)
    except Exception as e:
        return {"error": f"Failed to process PDF: {str(e)}"}

    all_results = []

    for i, page in enumerate(pages):
        # Convert PIL image to OpenCV format
        open_cv_image = np.array(page)
        open_cv_image = open_cv_image[:, :, ::-1].copy()

        # Preprocess
        cleaned = preprocess_image(open_cv_image)

        # Save temp image
        temp_path = f"page_{i}.png"
        cv2.imwrite(temp_path, cleaned)

        # OCR
        results = ocr.predict(temp_path)

        # Collect results with confidence filtering
        for text, score in zip(results[0]['rec_texts'], results[0]['rec_scores']):
            if score >= 0.85:
                all_results.append({"page": i + 1, "text": text, "confidence": score})

        os.remove(temp_path)  # Clean up

    return {"results": all_results}
