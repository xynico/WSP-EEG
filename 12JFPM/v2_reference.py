"""Repeat the original FB-eTRCA baseline on five disjoint calibration groups.

pred[window, subject, fold, trial] stores zero-based class predictions. Windows
are 0.5, 1 and 2 s. Fold k uses blocks 3k+1 through 3k+3 (k starts at 0).
Trials in each test set follow ascending block number and then MAT class order.
"""
import csv
import os

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from decoder import ROOT, WINDOWS, trials
from filterbank import WEIGHTS, bank, train_ensemble, ensemble_scores


ORDER = ("0.5", "1", "2")
SUBJECTS = range(1, 11)
FOLDS = np.arange(180) // 36


def baseline(subject, n):
    # Read each split just once for the given window. Reuse all five independently
    # filtered sub-bands across folds. bank only acts along each trial's time axis.
    cal, yc = trials(subject, n, "cal")
    test, yt = trials(subject, n, "test")
    y = np.concatenate((yc, yt))
    np.testing.assert_array_equal(y, np.tile(np.arange(12), 15))
    bands = bank(np.concatenate((cal, test), axis=0))
    out = np.empty((5, 144), dtype=np.int16)
    for k in range(5):
        train = FOLDS == k
        # Fit entirely new spatial filters and templates for this calibration set.
        scores = np.zeros((144, 12))
        for weight, band in zip(WEIGHTS, bands, strict=True):
            model = train_ensemble(band[train], y[train])
            scores += weight * ensemble_scores(band[~train], model)
        if not np.isfinite(scores).all():
            raise ValueError(f"Non-finite scores for S{subject}, n={n}, k={k}")
        out[k] = scores.argmax(axis=1)
    return out


def main():

    pred = np.empty((len(ORDER), len(SUBJECTS), 5, 144), dtype=np.int16)
    for w, window in enumerate(ORDER):
        for s in SUBJECTS:
            pred[w, s-1] = baseline(s, WINDOWS[window])

        print(f"{window} s: computed all splits.", flush=True)
    dest = ROOT / "v2" / "baseline.npz"
    dest.parent.mkdir(exist_ok=True)
    np.savez_compressed(dest, pred=pred)
    with np.load(dest, allow_pickle=False) as result:
        np.testing.assert_array_equal(result["pred"], pred)
    print(f"Saved and verified {dest.name}, shape={pred.shape}, dtype={pred.dtype}")


if __name__ == "__main__":
    main()
