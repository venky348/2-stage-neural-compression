from __future__ import annotations

import base64
import math
from collections import Counter


def pack_bits(bitstring: str) -> tuple[bytes, int]:
    padding = (8 - (len(bitstring) % 8)) % 8
    padded = bitstring + ("0" * padding)
    if not padded:
        return b"", 0
    data = bytes(int(padded[idx : idx + 8], 2) for idx in range(0, len(padded), 8))
    return data, padding


def unpack_bits(payload: bytes, padding: int) -> str:
    bits = "".join(f"{byte:08b}" for byte in payload)
    return bits[:-padding] if padding else bits


def to_base64(payload: bytes) -> str:
    return base64.b64encode(payload).decode("ascii")


def from_base64(payload: str) -> bytes:
    return base64.b64decode(payload.encode("ascii"))


def calculate_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    total = len(text)
    return -sum((count / total) * math.log2(count / total) for count in counts.values())


def calculate_efficiency(text: str, encoded_bits: int) -> float:
    if not text or encoded_bits == 0:
        return 0.0
    entropy = calculate_entropy(text)
    average_code_length = encoded_bits / len(text)
    if average_code_length == 0:
        return 0.0
    return entropy / average_code_length
