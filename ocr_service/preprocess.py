import cv2
import numpy as np

def preprocess_image(img):
    # 1. Denoise (handles Gaussian + salt-pepper reasonably well)
    img = cv2.medianBlur(img, 3)

    # 2. Normalize contrast
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)

    # 3. Adaptive threshold (important for scanned docs)
    img = cv2.adaptiveThreshold(
        img,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        2
    )

    # 4. Resize to standard height (important for CNN consistency)
    h = 32
    ratio = h / img.shape[0]
    img = cv2.resize(img, (int(img.shape[1] * ratio), h))

    return img