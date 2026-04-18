from fastapi import FastAPI
from pydantic import BaseModel, Field

from compression_service.huffman import compress_text, decompress_bits
from compression_service.utils import calculate_efficiency, calculate_entropy, from_base64, pack_bits, to_base64, unpack_bits


app = FastAPI(title="Adaptive Huffman Compression Service", version="1.0.0")


class CompressRequest(BaseModel):
    text: str = Field(..., description="Raw OCR text to compress.")


class DecompressRequest(BaseModel):
    encoded: str = Field(..., description="Base64-encoded compressed payload.")
    padding: int = Field(..., ge=0, le=7)


@app.get("/")
def home():
    return {"status": "Compression service running"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/compress")
def compress(request: CompressRequest):
    result = compress_text(request.text)
    payload, padding = pack_bits(result["bitstring"])
    compressed_bits = len(result["bitstring"])
    original_bits = len(request.text.encode("utf-8")) * 8
    return {
        "encoded": to_base64(payload),
        "padding": padding,
        "compressed_bits": compressed_bits,
        "original_bits": original_bits,
        "compression_ratio": (compressed_bits / original_bits) if original_bits else 0.0,
        "entropy": calculate_entropy(request.text),
        "encoding_efficiency": calculate_efficiency(request.text, compressed_bits),
        "symbol_count": result["symbol_count"],
    }


@app.post("/decompress")
def decompress(request: DecompressRequest):
    payload = from_base64(request.encoded)
    bits = unpack_bits(payload, request.padding)
    text = decompress_bits(bits)
    return {"text": text}


@app.post("/roundtrip")
def roundtrip(request: CompressRequest):
    compressed = compress(request)
    restored = decompress(DecompressRequest(encoded=compressed["encoded"], padding=compressed["padding"]))
    return {"compressed": compressed, "restored_text": restored["text"], "lossless": restored["text"] == request.text}
