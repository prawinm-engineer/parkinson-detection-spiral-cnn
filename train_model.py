"""Fit a classifier and evaluate once on the supplied test partition."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

from data_preprocessing import LABELS, check_overlap, features, load_split


def fit_cnn(x, y, test, out):
    from tensorflow import keras
    from cnn_model import build_cnn_model

    keras.utils.set_random_seed(42)
    a, b, c, d = train_test_split(x, y, stratify=y, random_state=42, test_size=.2)
    model = build_cnn_model()
    stop = keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True)
    model.fit(a[..., None], c, validation_data=(b[..., None], d),
              epochs=50, batch_size=8, callbacks=[stop])
    model.save(out / "cnn.keras")
    return model.predict(test[..., None]).ravel()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--cnn", action="store_true")
    args = parser.parse_args()
    x, y = load_split(args.data / "train_set.npz")
    test, target = load_split(args.data / "test_set.npz")
    check_overlap(x, test)
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    if args.cnn:
        scores = fit_cnn(x, y, test, out)
    else:
        model = LogisticRegression(class_weight="balanced", max_iter=1000)
        model.fit(features(x), y)
        np.savez(out / "baseline.npz", weights=model.coef_[0], bias=model.intercept_[0])
        scores = model.predict_proba(features(test))[:, 1]
    predicted = (scores >= .5).astype(int)
    metrics = dict(labels=LABELS, train=len(y), test=len(target),
                   accuracy=accuracy_score(target, predicted),
                   balanced_accuracy=balanced_accuracy_score(target, predicted),
                   confusion_matrix=confusion_matrix(target, predicted).tolist())
    name = "cnn" if args.cnn else "baseline"
    report = json.dumps(metrics, indent=2)
    (out / f"{name}.json").write_text(report + "\n", encoding="utf8")
    print(report)


if __name__ == "__main__":
    main()
