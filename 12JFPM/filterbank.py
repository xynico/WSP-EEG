"""Five sub-bands for FBCCA and ensemble TRCA on 256 Hz 12JFPM epochs.

Method references: https://github.com/mnakanishi/TRCA-SSVEP
  src/filterbank.m, src/test_fbcca.m, tutorial/tutorial_fbcca.m
  src/trca.m, src/train_model.m, src/test_model.m
Each band is applied independently to each original window at both calibration
and test time. Fuse signed scores linearly with WEIGHTS, without squaring.
"""
import numpy as np
from scipy.signal import cheb1ord, cheby1, sosfiltfilt

from decoder import FREQ

FS = 256
WEIGHTS = np.arange(1, 6, dtype=float) ** (-1.25) + 0.25


def _design(low, stop):
    order, wn = cheb1ord([low, 90], [stop, 100], 3, 40, fs=FS)
    sos = cheby1(order, 0.5, wn, btype="bandpass", fs=FS, output="sos")
    # Each bandpass has degree 2*order. MATLAB filtfilt extends by 3*degree.
    return sos, 6 * order


_FILTERS = tuple(_design(low, stop) for low, stop in
                 zip((6, 14, 22, 30, 38), (4, 10, 16, 24, 32)))


def bank(x):
    """Filter only the supplied samples. Return (5, trials, 8, n), unscaled."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3 or x.shape[1] != 8:
        raise ValueError("Expected EEG of shape (trials, 8, n)")
    out = np.empty((len(_FILTERS), *x.shape), dtype=np.float64)
    for i, (sos, pad) in enumerate(_FILTERS):
        out[i] = sosfiltfilt(sos, x, axis=-1, padtype="odd", padlen=pad)
    return out


def reference(n):
    """Sine/cosine pairs for harmonics 1 to 5, in dataset order (12, 10, n)."""
    t = np.arange(1, n + 1) / FS
    phase = 2 * np.pi * FREQ[:, None, None] * np.arange(1, 6)[:, None] * t
    return np.stack((np.sin(phase), np.cos(phase)), axis=2).reshape(12, 10, n)


def _trca(trials):
    """Dominant generalized eigenvector in the non-null covariance subspace."""
    centered = trials - trials.mean(axis=-1, keepdims=True)
    total = centered.sum(axis=0)
    # Ordered cross-trial covariance sum, excluding all self-products.
    s = total @ total.T - (centered @ centered.swapaxes(1, 2)).sum(axis=0)
    joined = trials.transpose(1, 0, 2).reshape(8, -1)
    joined = joined - joined.mean(axis=1, keepdims=True)
    q = joined @ joined.T
    d, u = np.linalg.eigh(q)
    keep = d > np.finfo(float).eps * max(joined.shape) * d[-1]
    if not keep.any():
        return np.zeros(8)
    whiten = u[:, keep] / np.sqrt(d[keep])
    values, vectors = np.linalg.eigh(whiten.T @ s @ whiten)
    # MATLAB eigs(S,Q) uses descending magnitude, with unit Q-norm.
    w = whiten @ vectors[:, np.argmax(np.abs(values))]
    # Fix sign deterministically before concatenating the projected channels.
    return -w if w[np.argmax(np.abs(w))] < 0 else w


def _project(x, filters):
    """Normalize each whole projected matrix as in two-input MATLAB corrcoef."""
    z = (filters @ x).reshape(len(x), -1)
    z -= z.mean(axis=1, keepdims=True)
    length = np.linalg.norm(z, axis=1, keepdims=True)
    return np.divide(z, length, out=np.zeros_like(z), where=length > 0)


def train_ensemble(x, y):
    """Fit 12 TRCA filters and store projected class means for one band."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y)
    if (x.ndim != 3 or x.shape[1] != 8 or y.shape != (len(x),)
            or not np.array_equal(np.unique(y), np.arange(12))):
        raise ValueError("Expected (trials, 8, n) with labels 0 through 11")
    groups = [x[y == c] for c in range(12)]
    if min(map(len, groups)) < 2:
        raise ValueError("TRCA requires at least two trials per target")
    filters = np.stack([_trca(xc) for xc in groups])
    means = np.stack([xc.mean(axis=0) for xc in groups])
    return filters, _project(means, filters)


def ensemble_scores(x, model):
    """Return signed per-trial correlations against all 12 class templates."""
    filters, templates = model
    x = np.asarray(x, dtype=np.float64)
    scores = _project(x, filters) @ templates.T
    return np.clip(scores, -1.0, 1.0)
