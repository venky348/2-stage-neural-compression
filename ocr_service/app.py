from fastapi import FastAPI, File, UploadFile
from PIL import Image
import numpy as np
import cv2
import io

from ocr_service.preprocess import preprocess_image
from ocr_service.model import predict_text

app = FastAPI()

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ocr")
async def ocr(file: UploadFile = File(...)):
    # Read image
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("L")
    image = np.array(image)

    # Preprocess
    processed = preprocess_image(image)

    # OCR prediction (stub for now)
    text = predict_text(processed)

    return {
        "text": text
    }