from __future__ import annotations

import os

import requests
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates


BASE_DIR = os.path.dirname(__file__)
OCR_URL = os.getenv("OCR_URL", "http://127.0.0.1:8000/ocr")
COMPRESSION_URL = os.getenv("COMPRESSION_URL", "http://127.0.0.1:8001")

app = FastAPI(title="Neural Compression Demo UI", version="1.0.0")
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "title": "Neural Compression Demo",
            "ocr_url": OCR_URL,
            "compression_url": COMPRESSION_URL,
        },
    )


@app.get("/health")
def health():
    return {"status": "ok", "ocr_url": OCR_URL, "compression_url": COMPRESSION_URL}


@app.post("/run")
async def run_pipeline(file: UploadFile = File(...)):
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")

    try:
        ocr_response = requests.post(
            OCR_URL,
            params={"decoder": "cnn"},
            files={"file": (file.filename or "document.png", image_bytes, file.content_type or "image/png")},
            timeout=180,
        )
        ocr_response.raise_for_status()
        ocr_payload = ocr_response.json()

        compression_response = requests.post(
            f"{COMPRESSION_URL}/compress",
            json={"text": ocr_payload["text"]},
            timeout=180,
        )
        compression_response.raise_for_status()
        compression_payload = compression_response.json()

        decompression_response = requests.post(
            f"{COMPRESSION_URL}/decompress",
            json={
                "encoded": compression_payload["encoded"],
                "padding": compression_payload["padding"],
            },
            timeout=180,
        )
        decompression_response.raise_for_status()
        decompression_payload = decompression_response.json()
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Failed to contact pipeline services: {exc}") from exc

    return JSONResponse(
        {
            "filename": file.filename,
            "ocr_text": ocr_payload["text"],
            "backend_used": ocr_payload["backend_used"],
            "lines_detected": ocr_payload["lines_detected"],
            "characters_detected": ocr_payload["characters_detected"],
            "compression_ratio": compression_payload["compression_ratio"],
            "entropy": compression_payload["entropy"],
            "encoding_efficiency": compression_payload["encoding_efficiency"],
            "compressed_bits": compression_payload["compressed_bits"],
            "original_bits": compression_payload["original_bits"],
            "recovered_text": decompression_payload["text"],
            "lossless": decompression_payload["text"] == ocr_payload["text"],
        }
    )
