"""Training entry point (skeleton). Fill in the data loader once datasets are downloaded.

Usage: python -m cardionode.ml.train --data data/processed/cinc2017.npz --epochs 30
Expected .npz: X (n, win_len) float32 in mV @250 Hz, y (n,) int labels, groups (n,) patient ids.
IMPORTANT: split by patient (GroupShuffleSplit), never by random windows.
"""
import argparse
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight

from .model import build_cnn, CLASSES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--out", default="models/cnn_float.keras")
    a = ap.parse_args()

    d = np.load(a.data)
    X, y, g = d["X"][..., None], d["y"], d["groups"]
    tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(X, y, g))
    cw = dict(enumerate(compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=y[tr])))

    model = build_cnn(X.shape[1])
    model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    model.summary()
    model.fit(X[tr], y[tr], validation_data=(X[te], y[te]), epochs=a.epochs, batch_size=64, class_weight=cw)
    model.save(a.out)
    np.savez("models/test_split.npz", X=X[te], y=y[te])  # reused by quantize.py


if __name__ == "__main__":
    main()
