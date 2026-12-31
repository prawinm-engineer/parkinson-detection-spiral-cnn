"""Score a drawing against the two dataset classes."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.special import expit

from data_preprocessing import LABELS, features, prepare


def score(image, cnn=False):
    x = prepare(image)[None, ...]
    if cnn:
        from tensorflow import keras
        model = keras.models.load_model("outputs/cnn.keras")
        return float(model.predict(x[..., None], verbose=0)[0, 0])
    with np.load("outputs/baseline.npz" if Path("outputs/baseline.npz").exists() else "models/baseline.npz") as model:
        return float(expit(features(x)[0] @ model["weights"] + model["bias"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--cnn", action="store_true")
    args = parser.parse_args()
    try:
        with Image.open(args.image) as drawing:
            value = score(drawing, args.cnn)
    except OSError as exc:
        parser.error(f"Check the image and train the selected model first. {exc}")
    print(f"Dataset label: {LABELS[int(value >= .5)]} | parkinson score: {value:.3f}")
    print("Research demonstration only. No clinical interpretation.")
