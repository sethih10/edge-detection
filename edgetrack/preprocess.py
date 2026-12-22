"""Levelling of AFM frames before edge detection."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

__all__ = ["clean_frames", "line_noise_ratio", "level_frames", "to_display"]


def clean_frames(frames):
    """Float32 movie with missing values (NaN, +/-inf) set to the median.

    Scanner software marks dropped pixels in several ways; none of them may
    reach the noise estimate, where a single infinite value would hide every
    edge.
    """
    frames = np.asarray(frames)
    if np.iscomplexobj(frames):
        raise ValueError("The movie holds complex numbers. Use the height or the amplitude instead.")
    with np.errstate(over="ignore", invalid="ignore"):
        frames = frames.astype(np.float32, copy=False)
    bad = ~np.isfinite(frames)
    if bad.any():
        if bad.all():
            raise ValueError("The movie contains no valid numbers.")
        frames = frames.copy()
        frames[bad] = np.median(frames[~bad])
    return frames


def _mad_std(a):
    a = np.asarray(a, np.float64).ravel()
    med = np.median(a)
    return 1.4826 * np.median(np.abs(a - med))


def line_noise_ratio(frames, max_frames=12):
    """How much larger scan-line offsets are than white noise alone predicts.

    ~1 means no line noise; values well above 3 mean rows carry their own
    offsets (the usual AFM artefact) and should be aligned.
    """
    T = frames.shape[0]
    idx = np.unique(np.linspace(0, T - 1, min(T, max_frames)).astype(int))
    f = frames[idx].astype(np.float64)
    W = f.shape[2]
    pixel_sigma = _mad_std(f[:, :, 1:] - f[:, :, :-1]) / np.sqrt(2.0)
    row_steps = np.median(f[:, 1:, :] - f[:, :-1, :], axis=2)
    # remove the constant part (tilt along the slow axis) frame by frame
    row_steps = row_steps - np.median(row_steps, axis=1, keepdims=True)
    observed = _mad_std(row_steps)
    expected = pixel_sigma * np.sqrt(2.0) * 1.2533 / np.sqrt(W)
    if expected <= 0:
        return float("inf") if observed > 0 else 1.0
    return float(observed / expected)


def _align_rows(f):
    """Median-of-differences row alignment (robust to steps crossing rows)."""
    d = np.median(f[1:, :] - f[:-1, :], axis=1)
    off = np.concatenate([[0.0], np.cumsum(d)])
    return f - off[:, None].astype(f.dtype)


def _subtract_plane(f, basis, pinv):
    coef = pinv @ f.ravel()
    return f - (basis @ coef).reshape(f.shape).astype(f.dtype)


def level_frames(frames, mode="none"):
    """Level a movie.

    mode
        ``"none"``  leave the data alone
        ``"plane"`` subtract a best-fit plane from every frame
        ``"rows"``  align scan lines, then subtract a plane
        ``"auto"``  ``"rows"`` if line noise is detected, else ``"plane"``

    Returns ``(levelled float32 movie, mode actually used)``.

    Note: row alignment removes any offset shared by a whole scan line, so a
    step running exactly along the scan lines across most of the image would
    be flattened away. Use ``"plane"`` for such data.
    """
    if mode not in ("auto", "none", "plane", "rows"):
        raise ValueError(f"Unknown levelling mode: {mode!r}")
    frames = np.asarray(frames, np.float32)
    if mode == "auto":
        mode = "rows" if line_noise_ratio(frames) > 3.0 else "plane"
    if mode == "none":
        return frames.copy(), mode
    T, H, W = frames.shape
    yy, xx = np.mgrid[0:H, 0:W]
    basis = np.stack(
        [xx.ravel() / W - 0.5, yy.ravel() / H - 0.5, np.ones(H * W)], axis=1
    ).astype(np.float32)
    pinv = np.linalg.pinv(basis)
    out = np.empty_like(frames)
    for i in range(T):
        f = frames[i]
        if mode == "rows":
            f = _align_rows(f)
        out[i] = _subtract_plane(f, basis, pinv)
    return out, mode


def temporal_smooth(frames, sigma):
    if not sigma or sigma <= 0:
        return frames
    return ndi.gaussian_filter1d(frames, sigma, axis=0, mode="nearest")


def to_display(frames, lo_pct=0.3, hi_pct=99.7):
    """Scale a movie to 8 bit using one global contrast window."""
    T = frames.shape[0]
    sample = frames[:: max(1, T // 20)]
    lo, hi = np.percentile(sample, [lo_pct, hi_pct])
    if hi <= lo:
        hi = lo + 1.0
    out = np.clip((frames - lo) / (hi - lo), 0, 1) * 255.0 + 0.5
    return out.astype(np.uint8), (float(lo), float(hi))
