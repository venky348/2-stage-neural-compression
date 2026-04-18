from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from ocr_service.utils import get_device, load_classifier, load_crnn, load_denoiser, run_ocr


app = FastAPI(title="OCR Microservice", version="1.0.0")
device = get_device()
denoiser = load_denoiser(device)
classifier = load_classifier(device)
crnn = load_crnn(device)


@app.get("/")
def home():
    return {"status": "OCR service running"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": str(device),
        "denoiser_loaded": denoiser is not None,
        "classifier_loaded": classifier is not None,
        "crnn_loaded": crnn is not None,
    }


@app.post("/ocr")
async def ocr(
    file: UploadFile = File(...),
    decoder: str = Query(default="cnn", pattern="^(cnn)$"),
):
    try:
        payload = await file.read()
        return run_ocr(payload, denoiser, classifier, crnn, device, decoder=decoder)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
