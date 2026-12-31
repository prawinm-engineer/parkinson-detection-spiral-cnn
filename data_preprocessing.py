"""Common image representation for both classifiers."""
import numpy as np
from PIL import Image

LABELS = ("healthy", "parkinson")


def prepare(image):
    gray = image.convert("L").resize((128, 128), Image.Resampling.LANCZOS)
    return np.asarray(gray, dtype=np.float32) / 255


def load_split(path):
    with np.load(path, allow_pickle=False) as archive:
        images = archive["arr_0"]
        labels = archive["arr_1"].astype(str).reshape(-1)
    if len(images) != len(labels) or set(labels) != set(LABELS):
        raise ValueError("Expected matching images and both dataset labels")
    if images.dtype != np.uint8 or images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError("Expected uint8 BGR images")
    x = np.stack([prepare(Image.fromarray(img[:, :, ::-1])) for img in images])
    return x, (labels == LABELS[1]).astype(int)


def features(x):
    return (1 - x).reshape(len(x), 16, 8, 16, 8).mean(axis=(2, 4)).reshape(len(x), 256)


def check_overlap(train, test):
    seen = {row.tobytes() for row in train}
    if any(row.tobytes() in seen for row in test):
        raise ValueError("Duplicate preprocessed image across splits")
