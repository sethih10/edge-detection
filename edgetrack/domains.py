"""Two-level movies: domains that grow on a background (kind ``domains``).

A two-level movie shows two grey levels only, for example black domains
spreading over a white surface.  There are no step heights to read, but areas
and outlines are exact, so the measurements are built on them:

* **coverage** (share of the view that is domain) against time, with a
  straight-line fit and an Avrami fit;
* **mean front speed** = rate of change of area / boundary length;
* **number of domains**, **boundary length**, domains **followed** through the
  movie with the frames in which they appear, merge and vanish;
* the **outlines** of every frame as :class:`edgetrack.detect.FrameEdges`, with
  a front speed at every outline point measured over ``+-window`` frames, and
  from those the **front speed by direction** (growth anisotropy).

One call does everything::

    from edgetrack.domains import analyze_domains, recommend
    result = analyze_domains(frames)          # every setting at its recommended value
    result.frames                             # per-frame table (pandas)
    result.summary["text"]                    # one sentence

Conventions
-----------
* A movie is an array ``(T, H, W)``.  A mask is a boolean array, True = the
  DOMAIN (the level whose area grows; black in ``31.avi``).
* Image coordinates: x to the right, y DOWN, pixel centres at whole numbers.
  Displacements and positions are written ``(x, y)``.
* ``shift[t] = (x, y)`` is where the picture has moved to in frame ``t``: a
  point of the sample seen at ``p`` in the first used frame is seen at
  ``p + shift[t]`` in frame ``t``.
* Every outline point carries a unit normal pointing OUTWARD from the domain,
  the way the domain advances (the "downhill" normal of the other kinds).  A
  front speed is positive when the domain advances.  Walking along an outline
  with ``tangent = (n_y, -n_x)`` the domain is on the left.
* Directions are degrees counter-clockwise from "right" as seen on screen,
  90 = up: the direction of a normal ``(n_x, n_y)`` is ``atan2(-n_y, n_x)``.
* Everything is in pixels and frames.  Conversion to nm and seconds is done
  by the caller.

What "holding the picture still" can and cannot do
--------------------------------------------------
The movement of the picture is measured from the domains themselves, in two
steps: the shift that brings one mask onto another (:func:`drift_path`), then a
correction that brings the quiet majority of the boundary to rest
(:func:`steady_path`).  The second step is needed because a correlation takes
part of the growth for movement when fronts facing one way are longer or
faster than those facing the other way.

It rests on one assumption: MOST of the boundary facing one way advances as
fast as most of the boundary facing the other way.  Fast growth of a minority
of the fronts, even if all of it faces one side, is then measured correctly
(that is how ``31.avi`` grows).  But if every front facing right crept forward
faster than every front facing left, half of that difference would be taken for
movement of the picture; without a fixed mark in the image nothing can tell the
two apart.  Area-based results (coverage, mean front speed, counts) do not depend
on this.
"""

from __future__ import annotations

import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields

import cv2
import numpy as np
import pandas as pd
from scipy import fft as sfft
from scipy import ndimage as ndi
from scipy import sparse
from scipy.optimize import least_squares
from scipy.signal import savgol_filter
from scipy.sparse import csgraph
from scipy.sparse.linalg import lsqr

from .detect import FrameEdges

__all__ = [
    "DomainSettings", "DomainsLook", "DomainsResult",
    "two_level_report", "to_masks", "coverage",
    "pair_shift", "drift_path", "steady_path", "usable_range",
    "despeckle", "outline", "outline_frame",
    "fit_line", "avrami", "fit_avrami",
    "speed_by_direction", "direction_fit",
    "look_domains", "recommend", "analyze_domains",
]

_LAGS = (1, 2, 4, 8, 16, 32)
_SQRT2 = math.sqrt(2.0)


# ====================================================================== #
# settings
# ====================================================================== #
@dataclass
class DomainSettings:
    """Everything a user may change.  ``None`` (or ``"auto"``) = follow the
    recommendation computed from the movie (:func:`recommend`)."""

    threshold: float | None = None  # grey level between the two levels
    domain: str | None = None  # "dark" | "bright": which level is the domain
    first: int | None = None  # first frame to use
    last: int | None = None  # last frame to use (inclusive)
    vote: int | None = None  # remove flicker: majority over this many frames (odd, 1 = off)
    min_area: int | None = None  # remove specks smaller than this many px (0 = off)
    hold_still: str | None = None  # "off" | "automatic"
    window: int | None = None  # front speed of a point over +- this many frames
    rate_window: int | None = None  # frames over which the rate of area change is taken
    direction_bins: int | None = None  # number of direction bins of the polar plot
    min_life: int | None = None  # ignore domains seen in fewer frames than this
    spacing: float = 2.0  # distance between outline points (px)
    smooth: float = 1.0  # smoothing of the outline (Gaussian sigma, px)
    smooth_along: float = 4.0  # smoothing of the front speed along the outline (px)
    avrami_n: float | None = None  # hold the Avrami exponent at this value
    avrami_t0: float | None = None  # hold the Avrami start frame at this value
    threads: int = 8  # worker threads (at most)

    _AUTO = ("threshold", "domain", "first", "last", "vote", "min_area", "hold_still",
             "window", "rate_window", "direction_bins", "min_life")

    @classmethod
    def of(cls, settings):
        """A :class:`DomainSettings` from None, a dict or another instance."""
        if settings is None:
            return cls()
        if isinstance(settings, cls):
            return cls(**asdict(settings))
        names = {f.name for f in fields(cls)}
        unknown = sorted(set(settings) - names)
        if unknown:
            raise ValueError(
                "unknown setting(s) for a two-level movie: " + ", ".join(unknown)
                + ". Known: " + ", ".join(sorted(names))
            )
        return cls(**dict(settings))

    def validate(self):
        for name in self._AUTO:
            v = getattr(self, name)
            if isinstance(v, str) and v.strip().lower() in ("auto", "recommended", ""):
                setattr(self, name, None)
        if self.domain is not None:
            self.domain = str(self.domain).lower()
            if self.domain not in ("dark", "bright"):
                raise ValueError('domain must be "dark" or "bright"')
        if self.hold_still is not None:
            h = self.hold_still
            if isinstance(h, str):
                h = h.strip().lower()
            if h in (True, "automatic", "on", "yes"):
                self.hold_still = "automatic"
            elif h in (False, "off", "no"):
                self.hold_still = "off"
            else:
                raise ValueError('hold_still must be "off" or "automatic"')
        for name in ("first", "last", "vote", "min_area", "window", "rate_window",
                     "direction_bins", "min_life"):
            v = getattr(self, name)
            if v is not None:
                setattr(self, name, int(v))
        for name in ("threshold", "avrami_n", "avrami_t0"):
            v = getattr(self, name)
            if v is not None:
                setattr(self, name, float(v))
        self.spacing, self.smooth = float(self.spacing), float(self.smooth)
        self.smooth_along = float(self.smooth_along)
        self.threads = max(1, min(int(self.threads), os.cpu_count() or 1))
        if self.vote is not None:
            if self.vote < 1:
                raise ValueError("vote must be at least 1 (1 = no flicker removal)")
            self.vote = min(self.vote | 1, 121)  # odd
        if self.min_area is not None and self.min_area < 0:
            raise ValueError("min_area cannot be negative")
        if self.window is not None and self.window < 1:
            raise ValueError("window must be at least 1 frame")
        if self.rate_window is not None and self.rate_window < 3:
            raise ValueError("rate_window must be at least 3 frames")
        if self.direction_bins is not None and not 4 <= self.direction_bins <= 360:
            raise ValueError("direction_bins must be between 4 and 360")
        if not (0.25 <= self.spacing <= 20):
            raise ValueError("spacing must be between 0.25 and 20 px")
        if not (0.5 <= self.smooth <= 5):
            raise ValueError("smooth must be between 0.5 and 5 px")
        if self.avrami_n is not None and not self.avrami_n > 0:
            raise ValueError("avrami_n must be positive")
        return self


@contextmanager
def _one_cv_thread():
    """OpenCV single-threaded while our own worker threads are running."""
    before = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        yield
    finally:
        cv2.setNumThreads(before)


def _num(x, digits=3):
    """A number written the way a person would: 3 significant digits."""
    if x is None or not math.isfinite(x):
        return "?"
    if x == 0:
        return "0"
    a = abs(x)
    if a >= 100:
        return f"{x:.0f}"
    if a >= 10:
        return f"{x:.1f}"
    if a >= 1:
        return f"{x:.2f}"
    if a >= 0.01:
        return f"{x:.{digits}f}".rstrip("0").rstrip(".") if digits > 2 else f"{x:.2f}"
    if a >= 0.0005:
        return f"{x:.4f}"
    return f"{x:.{max(digits - 1, 1)}e}"


def _pct_rate(x):
    """A rate of coverage in % of the view per frame."""
    return f"{100.0 * x:.3f} % of the view per frame"


def _pct(x):
    return f"{100.0 * x:.0f} %" if abs(x) >= 0.1 else f"{100.0 * x:.1f} %"


# ====================================================================== #
# 1. from grey frames to masks
# ====================================================================== #
def _sample_index(T, n):
    return np.unique(np.linspace(0, T - 1, min(T, n)).round().astype(int))


def two_level_report(frames, n_sample=40):
    """Is the movie two-level, and which level is the domain?

    Looks at about ``n_sample`` frames spread over the movie.  Returns a dict:

    ``low``, ``high``       the two grey levels (medians below / above the Otsu split)
    ``threshold``           half way between them
    ``mid_fraction``        share of pixels in the middle half of the range between
                            the two levels (0 for a truly two-level movie)
    ``separation``          gap between the two levels over the spread of the grey
                            within the wider of them (robust s.d.)
    ``rim_fraction``        share of pixels beside a boundary between the levels
                            (on frames cleaned by a 3 x 3 median)
    ``islands``             most patches of one level (9 px or more) lying inside
                            the other, away from the border, in one frame
    ``strict``              ``mid_fraction`` below 1 % and both levels present
    ``relaxed``             both levels present, ``separation`` at least 6 (each
                            level is a narrow peak of the histogram, even with
                            noise), the grey between the levels, once single
                            pixels are cleaned away by a 3 x 3 median, at most
                            half ``rim_fraction`` (a thin rim of grey along the
                            boundaries, as resizing leaves it, is allowed; a
                            height image has whole terraces in between), and at
                            least one island (a height image with one straight
                            step is two-level by its histogram, but has no
                            domains).  A movie blurred by 1 px or more has a rim
                            as wide as the boundary pixels and is not recognised:
                            it cannot be told from a clean height image with
                            islands (choose the image type by hand)
    ``is_two_level``        ``strict`` or ``relaxed``
    ``dark_first``, ``dark_last``  share of dark pixels early and late in the movie
    ``domain``              "dark" or "bright": the level whose area grows (if
                            neither changes by 1 % of the view, the rarer one)
    ``evidence``, ``domain_why``   one sentence each, for the user
    """
    T = len(frames)
    idx = _sample_index(T, n_sample)
    sample = np.stack([np.asarray(frames[i], np.float32) for i in idx])
    finite = np.isfinite(sample)
    if not finite.all():
        # missing pixels (NaN / inf, e.g. lost scan lines) are left out: every
        # statistic below is taken over the pixels with a value
        idx = idx[finite.reshape(len(idx), -1).any(1)]
        sample = sample[finite.reshape(len(sample), -1).any(1)]
        finite = np.isfinite(sample)
    if sample.size == 0 or not finite.any():
        lo = hi = 0.0
    else:
        lo, hi = float(sample[finite].min()), float(sample[finite].max())
    out = dict(low=lo, high=hi, threshold=lo, mid_fraction=0.0, is_two_level=False, separation=0.0, rim_fraction=0.0,
               islands=0, strict=False, relaxed=False,
               dark_first=0.0, dark_last=0.0, domain="dark",
               evidence="Every pixel has the same value: there is nothing to measure.",
               domain_why="")
    if not hi > lo:
        return out
    if not finite.all():
        # a missing pixel counts as neither level: fill it with the median so
        # that it falls on one side (the majority level) without moving the
        # Otsu split, and leave it out of the middle-level share
        sample = np.where(finite, sample, np.float32(np.median(sample[finite])))
    hist, edges = np.histogram(sample[finite], bins=256, range=(lo, hi))
    centres = 0.5 * (edges[:-1] + edges[1:])
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centres)
    mu0 = m0 / np.maximum(w0, 1)
    mu1 = (m0[-1] - m0) / np.maximum(w1, 1)
    otsu = centres[int(np.argmax(w0 * w1 * (mu0 - mu1) ** 2))]
    below = sample <= otsu
    low = float(np.median(sample[below]))
    high = float(np.median(sample[~below]))
    a, b = low + 0.25 * (high - low), high - 0.25 * (high - low)
    mid = float(((sample > a) & (sample < b))[finite].mean())
    thr = 0.5 * (low + high)
    dark = (sample < thr).reshape(len(idx), -1).mean(1)
    n = max(1, len(idx) // 10)
    first, last = float(np.median(dark[:n])), float(np.median(dark[-n:]))
    rare = min(float(dark.mean()), 1.0 - float(dark.mean()))
    # how narrow each level is: robust spread within each class, on a subsample
    sub = sample[:, ::2, ::2][finite[:, ::2, ::2]]
    spread = 0.0
    for part in (sub[sub <= otsu], sub[sub > otsu]):
        if len(part):
            spread = max(spread, 1.4826 * float(np.median(np.abs(part - np.median(part)))))
    separation = float(min((high - low) / spread, 1e6)) if spread > 0 else 1e6  # 1e6: levels without spread
    from scipy.ndimage import median_filter as _median

    clean = np.stack([_median(f, 3) for f in sample])
    m = clean > thr
    mid_clean = float(((clean > a) & (clean < b)).mean())  # grey left once single noisy pixels are gone
    rim = np.zeros(m.shape, bool)
    for ax in (1, 2):
        d = np.diff(m, axis=ax)
        a_, b_ = [slice(None)] * 3, [slice(None)] * 3
        a_[ax], b_[ax] = slice(1, None), slice(None, -1)
        rim[tuple(a_)] |= d
        rim[tuple(b_)] |= d
    rim_fraction = float(rim.mean())
    # islands: patches of one level (9 px or more) inside the other, away from the border
    from scipy.ndimage import label as _label

    islands = 0
    for f in m:
        here = 0
        for side in (f, ~f):
            lab, nlab = _label(side)
            if nlab:
                size = np.bincount(lab.ravel(), minlength=nlab + 1)
                edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
                big = size >= 9
                big[0] = False
                big[edge] = False
                here += int(big.sum())
        islands = max(islands, here)
    strict = bool(mid < 0.01 and rare > 1e-4 and high > low)
    relaxed = bool(separation >= 6.0 and mid_clean <= 0.5 * rim_fraction and islands > 0 and rare > 1e-4
                   and high > low)
    two = strict or relaxed
    if last - first > 0.01:
        domain = "dark"
        why = (f"The dark area grows from {_pct(first)} to {_pct(last)} of the view, "
               "so the dark level is taken as the domain.")
    elif first - last > 0.01:
        domain = "bright"
        why = (f"The bright area grows from {_pct(1 - first)} to {_pct(1 - last)} of the "
               "view, so the bright level is taken as the domain.")
    else:
        domain = "dark" if dark.mean() <= 0.5 else "bright"
        why = (f"Neither level gains area; the {domain} level covers less of the view "
               "and is taken as the domain.")
    if two:
        ev = (f"Almost every pixel sits at one of two grey levels ({_num(low)} and "
              f"{_num(high)}); {100 * mid:.1f} % lie in between.")
    else:
        ev = (f"{100 * mid:.0f} % of the pixels lie between the two main grey levels "
              f"({_num(low)} and {_num(high)}): this is not a two-level movie.")
    out.update(low=low, high=high, threshold=float(thr), mid_fraction=mid, is_two_level=two,
               separation=separation, rim_fraction=rim_fraction, islands=islands, strict=strict, relaxed=relaxed,
               dark_first=first, dark_last=last, domain=domain, evidence=ev, domain_why=why)
    return out


def to_masks(frames, threshold=None, domain=None, report=None):
    """Boolean masks ``(T, H, W)``, True = domain.

    threshold : grey level separating the two levels; None = half way between them.
    domain    : "dark", "bright" or None / "auto" (the level whose area grows).
    report    : a :func:`two_level_report` of the same movie, to save the work.
    Returns ``(masks, info)``; ``info`` is the report plus ``threshold_used``
    and ``domain_used``.
    """
    frames = np.asarray(frames)
    if frames.ndim != 3:
        raise ValueError("frames must have shape (T, H, W)")
    info = dict(report) if report is not None else two_level_report(frames)
    thr = info["threshold"] if threshold is None else float(threshold)
    dom = info["domain"] if domain in (None, "auto") else str(domain).lower()
    if dom not in ("dark", "bright"):
        raise ValueError('domain must be "dark" or "bright"')
    with np.errstate(invalid="ignore"):
        masks = np.less(frames, thr) if dom == "dark" else np.greater_equal(frames, thr)
    if frames.dtype.kind in "fc":
        bad = ~np.isfinite(frames)
        if bad.any():
            # a missing pixel (NaN / inf, e.g. a lost scan line) takes the level
            # of the nearest pixel with a value in the same frame, so a stripe
            # of missing lines neither cuts domains nor makes false fronts
            for k in np.nonzero(bad.reshape(len(bad), -1).any(1))[0]:
                b = bad[k]
                if b.all():
                    masks[k] = False
                    continue
                near = ndi.distance_transform_edt(b, return_distances=False,
                                                      return_indices=True)
                masks[k] = masks[k][near[0], near[1]]
            info["missing_pixels"] = int(bad.sum())
    info["threshold_used"] = float(thr)
    info["domain_used"] = dom
    return masks, info


def coverage(masks):
    """Share of domain pixels in every frame, ``(T,)``."""
    masks = np.asarray(masks)
    return masks.reshape(len(masks), -1).mean(1)


# ====================================================================== #
# 2. movement of the whole picture
# ====================================================================== #
def _hann2(shape):
    return np.outer(np.hanning(shape[0]), np.hanning(shape[1])).astype(np.float32)


def _spectra(masks, idx, window, blur, threads):
    """Fourier transforms of the lightly blurred, windowed masks ``idx``."""
    H, W = window.shape
    buf = np.empty((len(idx), H, W), np.float32)
    for k, i in enumerate(idx):
        s = np.asarray(masks[i], np.float32)
        if blur > 0:
            s = cv2.GaussianBlur(s, (0, 0), blur)
        s -= s.mean()
        s *= window
        buf[k] = s
    return sfft.rfft2(buf, axes=(1, 2), workers=threads)


_HALF = 7  # half-size of the patch of the correlation map that is interpolated
_FINE = np.arange(-0.75, 0.7501, 0.05)
_GY, _GX = np.meshgrid(_FINE + _HALF, _FINE + _HALF, indexing="ij")


def _peak(corr):
    """Position ``(dy, dx)`` of the maximum of a periodic correlation map.

    The map around the largest sample is interpolated with a quintic spline
    (the map is smooth because the masks were blurred) and its maximum located
    to about 0.005 px; this agrees with an exact Fourier interpolation to
    0.003 px (s.d.) on the real movie.
    """
    H, W = corr.shape
    iy, ix = np.unravel_index(int(np.argmax(corr)), corr.shape)
    top = float(corr[iy, ix])
    if not top > 0:
        return 0.0, 0.0
    yy = (iy + np.arange(-_HALF, _HALF + 1)) % H
    xx = (ix + np.arange(-_HALF, _HALF + 1)) % W
    patch = corr[np.ix_(yy, xx)].astype(np.float64) / top
    fine = ndi.map_coordinates(patch, [_GY, _GX], order=5, mode="nearest")
    jy, jx = np.unravel_index(int(np.argmax(fine)), fine.shape)
    dy, dx = float(_FINE[jy]), float(_FINE[jx])
    n = len(_FINE)
    if 0 < jy < n - 1:
        a, b, c = fine[jy - 1, jx], fine[jy, jx], fine[jy + 1, jx]
        den = a - 2 * b + c
        if den < 0:
            dy += 0.05 * 0.5 * (a - c) / den
    if 0 < jx < n - 1:
        a, b, c = fine[jy, jx - 1], fine[jy, jx], fine[jy, jx + 1]
        den = a - 2 * b + c
        if den < 0:
            dx += 0.05 * 0.5 * (a - c) / den
    sy, sx = iy + dy, ix + dx
    if sy > H / 2:
        sy -= H
    if sx > W / 2:
        sx -= W
    return sy, sx


def pair_shift(mask_a, mask_b, blur=1.0):
    """Displacement ``(x, y)`` of the content of ``mask_b`` relative to ``mask_a``.

    Cross-correlation (not phase correlation) of the lightly blurred masks under
    a Hann window, the peak located to a small fraction of a pixel.  The window
    matters: without it the estimate on ``31.avi`` comes out about 15 % too
    small because the picture is not periodic.  A known shift between 0.1 and
    5 px is recovered to within about 0.05 px; the limit is set by the masks
    being binary, not by the estimator.
    """
    a = np.asarray(mask_a)
    window = _hann2(a.shape)
    F = _spectra([a, np.asarray(mask_b)], [0, 1], window, blur, 1)
    c = sfft.irfft2(np.conj(F[0]) * F[1], s=a.shape)
    dy, dx = _peak(c)
    return np.array([dx, dy])


def drift_path(masks, frames=None, lags=_LAGS, blur=1.0, threads=8, progress=None):
    """Where the whole picture moves, from the masks themselves.

    Shifts are measured between pairs of frames 1, 2, 4 ... 32 frames apart and
    the path that fits all of them best is found by least squares.  A graph of
    pairs is far more reliable than adding up consecutive shifts: on
    ``31.avi`` the sum of 700 consecutive shifts ends 2.5 px away from the
    graph solution.  Pair measurements that disagree wildly with the path are
    left out and the path solved again.

    masks  : bool ``(T, H, W)``
    frames : ``(first, stop)`` range to use; frames outside keep the nearest value.
    Returns ``(shift, info)``: ``shift[t] = (x, y)`` position of the picture
    relative to frame ``first``; ``info["residual_rms_px"][lag]`` says how well
    the pair shifts agree with the path, ``info["step_px"][t]`` is the distance
    moved from frame ``t - 1`` to ``t`` (0 for the first frame).

    The path is the COMMON displacement of everything in view, growth that
    favours one side included; :func:`steady_path` corrects that.
    """
    T, H, W = masks.shape
    a, b = (0, T) if frames is None else (int(frames[0]), int(frames[1]))
    n = b - a
    shift = np.zeros((T, 2))
    info = dict(residual_rms_px={}, n_pairs=0, n_rejected=0, step_px=np.zeros(T), frames=(a, b))
    if n < 2:
        return shift, info
    window = _hann2((H, W))
    lags = tuple(L for L in lags if L < n)
    maxlag = max(lags)
    chunk = 24
    pairs, meas = [], []
    cache = {}
    for c0 in range(a, b, chunk):
        c1 = min(b, c0 + chunk)
        need = [i for i in range(c0, min(b, c1 + maxlag)) if i not in cache]
        if need:
            F = _spectra(masks, need, window, blur, threads)
            for k, i in enumerate(need):
                cache[i] = F[k]
        todo = []
        for i in range(c0, c1):
            for L in lags:
                step = 1 if L <= 2 else max(1, L // 4)  # long lags do not need every start
                if (i - a) % step or i + L >= b:
                    continue
                todo.append((i, i + L))
        if todo:
            X = np.empty((len(todo), H, W // 2 + 1), np.complex64)
            for k, (i, j) in enumerate(todo):
                np.multiply(np.conj(cache[i]), cache[j], out=X[k])
            C = sfft.irfft2(X, s=(H, W), axes=(1, 2), workers=threads)
            for k, (i, j) in enumerate(todo):
                pairs.append((i - a, j - a))
                meas.append(_peak(C[k]))
        for i in [i for i in cache if i < c1]:
            del cache[i]
        if progress:
            progress((c1 - a) / n)
    pairs = np.asarray(pairs)
    meas = np.asarray(meas)[:, ::-1]  # (dy, dx) -> (x, y)
    rows = np.repeat(np.arange(len(pairs)), 2)
    A = sparse.csr_matrix(
        (np.tile([-1.0, 1.0], len(pairs)), (rows, pairs.ravel())), shape=(len(pairs), n)
    )[:, 1:]
    p = np.zeros((n, 2))
    keep = np.ones(len(pairs), bool)
    for _ in range(2):
        Ak = A[np.nonzero(keep)[0]]
        for k in range(2):
            p[1:, k] = lsqr(Ak, meas[keep, k], atol=1e-10, btol=1e-10)[0]
        res = meas - (p[pairs[:, 1]] - p[pairs[:, 0]])
        r = np.hypot(res[:, 0], res[:, 1])
        s = 1.4826 * float(np.median(r)) + 1e-3
        new = r < 8.0 * s
        # never drop every measurement that ties a frame to the rest
        hits = np.bincount(pairs[new].ravel(), minlength=n)
        if (hits == 0).any() or new.all():
            break
        keep = new
    lag_of = pairs[:, 1] - pairs[:, 0]
    info["residual_rms_px"] = {
        int(L): float(np.sqrt((res[(lag_of == L) & keep] ** 2).sum(1).mean()))
        for L in lags if ((lag_of == L) & keep).any()
    }
    info["n_pairs"] = int(len(pairs))
    info["n_rejected"] = int((~keep).sum())
    shift[a:b] = p
    shift[:a] = p[0]
    shift[b:] = p[-1]
    info["step_px"] = np.concatenate([[0.0], np.hypot(*np.diff(shift, axis=0).T)])
    return shift, info


def usable_range(cov, step_px, max_step=1.0, rate_factor=4.0, window=10):
    """Frames worth analysing: after the picture has settled, before the layer
    closes abruptly, and only where there is a boundary at all.

    cov      : coverage of every frame
    step_px  : distance the picture moves from each frame to the next
               (``drift_path(...)[1]["step_px"]``), or None

    first : the frame after the last one, within the first quarter of the
            movie, in which the picture moves more than ``max_step`` px and
            more than 4 times its usual step (settling after a jump).
    last  : the frame before the coverage starts to run away in the second
            half (its rate over ``window`` frames stays above ``rate_factor``
            times the usual rate for ``window`` frames or more), or before it
            passes 98 %.
    Returns ``(first, last, reasons)``, ``last`` inclusive; ``reasons`` is a
    list of sentences.
    """
    cov = np.asarray(cov, float)
    T = len(cov)
    reasons = []
    first, stop = 0, T
    # frames with (almost) nothing or everything covered have no boundary
    live = np.nonzero((cov > 0.003) & (cov < 0.98))[0]
    if len(live) == 0:
        return 0, T - 1, ["No frame shows a boundary between the two levels."]
    if live[0] > 0:
        first = int(live[0])
        reasons.append(f"Frames 0 to {first - 1} show no domains yet.")
    if step_px is not None and T >= 8:
        step = np.asarray(step_px, float)
        q = max(2, T // 4)
        usual = float(np.median(step[q:])) if T > q + 2 else 0.0
        limit = max(max_step, 4.0 * usual)
        big = np.nonzero(step[:q] > limit)[0]
        if len(big) and int(big.max()) + 1 > first:
            first = int(big.max()) + 1
            reasons.append(
                f"The picture jumps in frames 0 to {first - 1} (up to "
                f"{_num(float(step[:q].max()))} px per frame; later about {_num(usual)})."
            )
    if T >= 4 * window:
        c = ndi.median_filter(cov, 5, mode="nearest")
        rate = (c[window:] - c[:-window]) / window
        mid = rate[first:max(first + 1, T // 2)]
        usual = float(np.median(mid)) if len(mid) else 0.0
        if usual > 0:
            hot = rate > rate_factor * usual
            run = 0
            for i in range(T // 2, len(hot)):
                run = run + 1 if hot[i] else 0
                if run >= window:
                    stop = i - run + 1
                    reasons.append(
                        f"From frame {stop} the coverage rises more than {rate_factor:g} "
                        "times faster than before: the layer closes within a few frames."
                    )
                    break
    full = np.nonzero(cov[first:] >= 0.98)[0]
    if len(full) and first + int(full[0]) < stop:
        stop = first + int(full[0])
        reasons.append(f"From frame {stop} more than 98 % of the view is covered.")
    if stop - first < 3:
        return 0, T - 1, ["The movie is too short to leave frames out."]
    if not reasons:
        reasons.append("All frames can be used.")
    return int(first), int(stop - 1), reasons


# ====================================================================== #
# 3. one common, still picture: registration, flicker vote, specks
# ====================================================================== #
@dataclass
class _Canvas:
    """Where every used frame sits in the still picture."""

    first: int
    last: int
    frame_shape: tuple  # (H, W)
    shape: tuple  # (Hc, Wc) of the canvas
    origin: tuple  # (x, y) canvas position of pixel (0, 0) of frame `first`
    off: np.ndarray  # (n, 2) canvas position (x, y) of pixel (0, 0) of every frame
    rects: np.ndarray  # (n, 4) y0, y1, x0, x1: canvas pixels wholly inside each frame
    view: tuple  # y0, y1, x0, x1: canvas pixels seen in EVERY used frame
    common: bool  # False if the frames share too little: each frame uses its own view

    @property
    def n(self):
        return self.last - self.first + 1

    def view_of(self, k):
        return self.view if self.common else tuple(int(v) for v in self.rects[k])


def _make_canvas(shift, first, last, frame_shape, margin=1):
    H, W = frame_shape
    s = np.asarray(shift[first:last + 1], float) - np.asarray(shift[first], float)
    ox = int(math.ceil(s[:, 0].max() - 1e-9))
    oy = int(math.ceil(s[:, 1].max() - 1e-9))
    off = np.column_stack([ox - s[:, 0], oy - s[:, 1]])
    off[np.abs(off - np.rint(off)) < 1e-6] = np.rint(off[np.abs(off - np.rint(off)) < 1e-6])
    Wc = W + int(math.ceil(off[:, 0].max())) + 1
    Hc = H + int(math.ceil(off[:, 1].max())) + 1
    x0 = np.ceil(off[:, 0]).astype(int)
    x1 = np.floor(off[:, 0]).astype(int) + W
    y0 = np.ceil(off[:, 1]).astype(int)
    y1 = np.floor(off[:, 1]).astype(int) + H
    rects = np.column_stack([y0, y1, x0, x1])
    moved = bool(np.abs(s).max() > 1e-9)
    m = margin if moved else 0
    view = (int(y0.max()) + m, int(y1.min()) - m, int(x0.max()) + m, int(x1.min()) - m)
    area = max(view[1] - view[0], 0) * max(view[3] - view[2], 0)
    common = area >= 0.15 * H * W
    return _Canvas(first, last, (H, W), (Hc, Wc), (ox, oy), off, rects, view, common)


def _register(masks, canvas, pool):
    """Every used frame drawn ONCE on the canvas as a soft (0..255) picture.

    Drawing once, before anything else, matters: masks that are re-sampled for
    every comparison change 0.12 px per px of boundary from re-sampling alone.
    """
    H, W = canvas.frame_shape
    Hc, Wc = canvas.shape
    soft = np.zeros((canvas.n, Hc, Wc), np.uint8)

    def draw(k):
        m = np.asarray(masks[canvas.first + k]).view(np.uint8) * np.uint8(255)
        tx, ty = canvas.off[k]
        if tx == int(tx) and ty == int(ty):
            soft[k, int(ty):int(ty) + H, int(tx):int(tx) + W] = m
        else:
            M = np.float32([[1, 0, tx], [0, 1, ty]])
            soft[k] = cv2.warpAffine(m, M, (Wc, Hc), flags=cv2.INTER_LINEAR, borderValue=0)

    list(pool.map(draw, range(canvas.n)))
    return soft


def despeckle(mask, min_area=12):
    """Remove domain specks and fill background pin-holes smaller than
    ``min_area`` px.  Domains are 8-connected, the background 4-connected (the
    usual complementary pair).  Pieces that touch the border of the picture are
    kept: they may belong to something larger outside."""
    m = np.ascontiguousarray(mask).astype(np.uint8)
    if min_area <= 1:
        return m.astype(bool)
    h, w = m.shape
    for value, conn in ((1, 8), (0, 4)):
        img = m if value else 1 - m
        n, lab, st, _ = cv2.connectedComponentsWithStats(img, connectivity=conn)
        if n <= 1:
            continue
        small = st[:, cv2.CC_STAT_AREA] < min_area
        small[0] = False
        if not small.any():
            continue
        inner = (
            (st[:, cv2.CC_STAT_LEFT] > 0) & (st[:, cv2.CC_STAT_TOP] > 0)
            & (st[:, cv2.CC_STAT_LEFT] + st[:, cv2.CC_STAT_WIDTH] < w)
            & (st[:, cv2.CC_STAT_TOP] + st[:, cv2.CC_STAT_HEIGHT] < h)
        )
        small &= inner
        if small.any():
            m[small[lab]] = 1 - value
    return m.astype(bool)


def _vote(soft, rects, k, half):
    """Majority over the frames ``k - half .. k + half`` that cover each pixel,
    inside the own view of frame ``k``.  Returns a bool array of the canvas
    cut to that view."""
    y0, y1, x0, x1 = rects[k]
    if half <= 0:
        return soft[k, y0:y1, x0:x1] > 127
    lo, hi = max(0, k - half), min(len(soft) - 1, k + half)
    num = np.zeros((y1 - y0, x1 - x0), np.uint16)
    den = np.zeros((y1 - y0, x1 - x0), np.uint16)
    for j in range(lo, hi + 1):
        num += soft[j, y0:y1, x0:x1]
        a0, a1 = max(rects[j][0], y0) - y0, min(rects[j][1], y1) - y0
        b0, b1 = max(rects[j][2], x0) - x0, min(rects[j][3], x1) - x0
        if a1 > a0 and b1 > b0:
            den[a0:a1, b0:b1] += 255
    return num > (den >> 1)


def _clean_frame(soft, canvas, k, half, min_area):
    """Cleaned mask of frame ``k`` on the whole canvas (False outside its view)."""
    y0, y1, x0, x1 = canvas.rects[k]
    m = _vote(soft, canvas.rects, k, half)
    if min_area > 1:
        m = despeckle(m, min_area)
    out = np.zeros(canvas.shape, bool)
    out[y0:y1, x0:x1] = m
    return out


def _edge_count_length(mask):
    """Boundary length (px) of a mask from the number of pixel edges between the
    two levels (times pi/4, exact on average for boundaries of all directions)."""
    m = np.asarray(mask)
    n = np.count_nonzero(m[:, 1:] != m[:, :-1]) + np.count_nonzero(m[1:, :] != m[:-1, :])
    return 0.25 * math.pi * n


# ====================================================================== #
# 4. outlines
# ====================================================================== #
def _level_lines(u, level=0.5):
    """Level lines of a smooth field ``u`` (marching squares), as ordered chains.

    Returns ``(x, y, count, closed)``: the points of all chains one after the
    other, the number of points of every chain and whether it is closed (open
    chains end at the border of the array).  Chains are ordered so that the
    region above ``level`` is on the left: with tangent ``t`` the normal
    ``(-t_y, t_x)`` points to the low side.
    """
    h, w = u.shape
    empty = (np.zeros(0), np.zeros(0), np.zeros(0, np.int64), np.zeros(0, bool))
    if h < 2 or w < 2:
        return empty
    b = u > level
    hy, hx = np.nonzero(b[:, :-1] != b[:, 1:])  # crossings between (y, x) and (y, x + 1)
    vy, vx = np.nonzero(b[:-1, :] != b[1:, :])  # crossings between (y, x) and (y + 1, x)
    nh, nv = len(hy), len(vy)
    N = nh + nv
    if N == 0:
        return empty
    u0, u1 = u[hy, hx].astype(np.float64), u[hy, hx + 1].astype(np.float64)
    X = np.concatenate([hx + (level - u0) / (u1 - u0), vx.astype(np.float64)])
    u0, u1 = u[vy, vx].astype(np.float64), u[vy + 1, vx].astype(np.float64)
    Y = np.concatenate([hy.astype(np.float64), vy + (level - u0) / (u1 - u0)])
    # a crossing of a horizontal grid edge with the high pixel on its left is
    # travelled upwards (it leaves the cell below and enters the cell above);
    # a crossing of a vertical grid edge with the high pixel above is travelled
    # to the right.  Cells are named by their top-left pixel.
    hb = b[hy, hx]
    vb = b[vy, vx]
    ecy = np.concatenate([np.where(hb, hy - 1, hy), vy])
    ecx = np.concatenate([hx, np.where(vb, vx, vx - 1)])
    lcy = np.concatenate([np.where(hb, hy, hy - 1), vy])
    lcx = np.concatenate([hx, np.where(vb, vx - 1, vx)])
    cw = w - 1

    def cell(cy, cx):
        ok = (cy >= 0) & (cy < h - 1) & (cx >= 0) & (cx < cw)
        return np.where(ok, cy * cw + cx, -1)

    ecell, lcell = cell(ecy, ecx), cell(lcy, lcx)
    leaver = np.full((h - 1) * cw, -1, np.int64)
    ok = lcell >= 0
    leaver[lcell[ok]] = np.nonzero(ok)[0]
    nxt = np.full(N, -1, np.int64)
    ok = ecell >= 0
    nxt[ok] = leaver[ecell[ok]]
    # saddle cells have two lines passing through: pair them by the value at
    # the centre of the cell
    tl, tr, bl, br = b[:-1, :-1], b[:-1, 1:], b[1:, :-1], b[1:, 1:]
    sy, sx = np.nonzero((tl == br) & (tr == bl) & (tl != tr))
    if len(sy):
        hid = np.full((h, w - 1), -1, np.int64)
        hid[hy, hx] = np.arange(nh)
        vid = np.full((h - 1, w), -1, np.int64)
        vid[vy, vx] = nh + np.arange(nv)
        for cy, cx in zip(sy.tolist(), sx.tolist()):
            top, bot = hid[cy, cx], hid[cy + 1, cx]
            lef, rig = vid[cy, cx], vid[cy, cx + 1]
            high = u[cy:cy + 2, cx:cx + 2].mean() > level
            if b[cy, cx]:  # lines enter through left and right, leave through top and bottom
                if high:
                    nxt[rig], nxt[lef] = top, bot
                else:
                    nxt[lef], nxt[rig] = top, bot
            else:  # enter through top and bottom, leave through left and right
                if high:
                    nxt[top], nxt[bot] = lef, rig
                else:
                    nxt[top], nxt[bot] = rig, lef
    has = nxt >= 0
    src = np.nonzero(has)[0]
    pred = np.full(N, -1, np.int64)
    pred[nxt[src]] = src
    graph = sparse.csr_matrix((np.ones(len(src), np.int8), (src, nxt[src])), shape=(N, N))
    ncomp, lab = csgraph.connected_components(graph, directed=True, connection="weak")
    _, start = np.unique(lab, return_index=True)  # any point of a closed chain
    closed = np.ones(ncomp, bool)
    heads = np.nonzero(pred < 0)[0]  # open chains begin where nothing leads in
    start[lab[heads]] = heads
    closed[lab[heads]] = False
    end = pred[start]
    tails = np.nonzero(~has)[0]
    end[lab[tails]] = tails
    # string all chains into one long path and read its order in one go
    nxt2 = nxt.copy()
    nxt2[end[:-1]] = start[1:]
    nxt2[end[-1]] = -1
    src = np.nonzero(nxt2 >= 0)[0]
    path = sparse.csr_matrix((np.ones(len(src), np.int8), (src, nxt2[src])), shape=(N, N))
    order = csgraph.depth_first_order(path, int(start[0]), directed=True,
                                      return_predecessors=False)
    count = np.bincount(lab, minlength=ncomp).astype(np.int64)
    if len(order) != N:  # should not happen; walk the chains one by one instead
        nx = nxt.tolist()
        order = []
        for c in range(ncomp):
            i, left = int(start[c]), int(count[c])
            while left > 0 and i >= 0:
                order.append(i)
                i = nx[i]
                left -= 1
            count[c] -= left
        order = np.asarray(order, np.int64)
    return X[order], Y[order], count, closed


def _resample(x, y, count, closed, spacing, min_length):
    """Points every ``spacing`` px along every chain (chains shorter than
    ``min_length`` are dropped).  Returns ``(xy, start, count, closed, step)``."""
    S = len(count)
    none = (np.zeros((0, 2)), np.zeros(0, np.int64), np.zeros(0, np.int64),
            np.zeros(0, bool), np.zeros(0))
    if S == 0:
        return none
    start = np.cumsum(count) - count
    n_ext = count + closed  # a closed chain gets its first point again at the end
    ext_start = np.cumsum(n_ext) - n_ext
    seg = np.repeat(np.arange(S), n_ext)
    pos = np.arange(int(n_ext.sum())) - ext_start[seg]
    src = start[seg] + pos % count[seg]
    ex, ey = x[src], y[src]
    d = np.hypot(np.diff(ex), np.diff(ey))
    d[ext_start[1:] - 1] = 1.0  # a gap between chains, never sampled
    s = np.concatenate([[0.0], np.cumsum(d)])
    s0 = s[ext_start]
    L = s[ext_start + n_ext - 1] - s0
    n = np.maximum(np.rint(L / spacing).astype(np.int64), np.where(closed, 3, 1))
    npts = np.where(closed, n, n + 1)
    npts[L < min_length] = 0
    keep = npts > 0
    if not keep.any():
        return none
    out_start = np.cumsum(npts) - npts
    oseg = np.repeat(np.arange(S), npts)
    k = np.arange(int(npts.sum())) - out_start[oseg]
    step = L / n
    target = np.minimum(s0[oseg] + k * step[oseg], s0[oseg] + L[oseg])
    xy = np.column_stack([np.interp(target, s, ex), np.interp(target, s, ey)])
    return xy, out_start[keep], npts[keep], closed[keep], step[keep]


def _normals(xy, start, count, closed, span=1):
    """Unit normals ``(-t_y, t_x)`` of ordered chains.

    The tangent at a point is the chord from ``span`` points before it to
    ``span`` points after it (``span=1``: central differences).  A chord of a
    few points spans the pixel stairs of the outline of a binary mask, so the
    normal is the direction of the front itself and not that of the stair the
    point happens to sit on (flat run or riser).  The span is shortened near
    the open ends of a chain and on short closed chains.
    """
    N = len(xy)
    if N == 0:
        return np.zeros((0, 2))
    seg = np.repeat(np.arange(len(count)), count)
    i = np.arange(N)
    first, last = start[seg], start[seg] + count[seg] - 1
    cl = closed[seg]
    m = np.full(N, max(1, int(span)), np.int64)
    m = np.where(cl, np.minimum(m, np.maximum((count[seg] - 1) // 2, 1)), m)
    # open chains: a symmetric chord, shorter near the ends (one-sided at the ends)
    room = np.minimum(i - first, last - i)
    m_open = np.maximum(np.minimum(m, room), 1)
    m = np.where(cl, m, m_open)
    pos = i - first
    cnt = count[seg]
    prev = np.where(cl, first + (pos - m) % cnt, np.maximum(i - m, first))
    nxt = np.where(cl, first + (pos + m) % cnt, np.minimum(i + m, last))
    t = xy[nxt] - xy[prev]
    t /= np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-12)[:, None]
    return np.column_stack([-t[:, 1], t[:, 0]])


def _frame_edges(xy, nrm, start, count, closed, shape, contrast=1.0, sigma=1.0):
    seg = np.repeat(np.arange(len(count)), count).astype(np.int32)
    n = len(xy)
    return FrameEdges(
        xy=np.asarray(xy, np.float32).reshape(-1, 2),
        normal=np.asarray(nrm, np.float32).reshape(-1, 2),
        strength=np.full(n, contrast / (math.sqrt(2 * math.pi) * sigma), np.float32),
        contrast=np.full(n, contrast, np.float32),
        width=np.full(n, np.nan, np.float32),
        seg=seg,
        start=np.asarray(start, np.int64),
        count=np.asarray(count, np.int64),
        closed=np.asarray(closed, bool),
        shape=tuple(shape),
    )


def _empty_edges(shape):
    z = np.zeros(0, np.int64)
    return _frame_edges(np.zeros((0, 2)), np.zeros((0, 2)), z, z, np.zeros(0, bool), shape)


# length of half the chord that gives the outline normal (px).  Long enough to span the pixel stairs
# of a mask outline, short against the radius of small domains: with 12 px the normals of domains
# of 5 to 20 px were turned towards the slow axis, and speeds by direction read up to 12 % low
# on diagonal and fast fronts (an ellipse grown at 0.024 and 0.010 px per frame: 0.0169 at
# 45 degrees for a true 0.0184; with 8 px 0.0187)
_NORMAL_CHORD_PX = 8.0
_TYPICAL_ALONG_PX = 16.0  # stretch of front over which the speed for medians is averaged


def _outline_arrays(mask, spacing, sigma):
    """Outline chains of a mask in its own pixel coordinates.

    The normal of a point is taken over a chord of about +-``_NORMAL_CHORD_PX``
    px along the outline (see :func:`_normals`): the normal of the pixel stair
    under one point would make fronts parallel to the pixel grid read too slow
    and their neighbours too fast (false notches at 0/90/180/270 degrees).
    """
    u = cv2.GaussianBlur(np.asarray(mask, np.float32), (0, 0), sigma,
                         borderType=cv2.BORDER_REPLICATE)
    x, y, count, closed = _level_lines(u, 0.5)
    xy, start, count, closed, step = _resample(
        x, y, count, closed, spacing, min_length=max(2.0 * spacing, 4.0)
    )
    nrm = _normals(xy, start, count, closed, span=max(1, int(round(_NORMAL_CHORD_PX / spacing))))
    return xy, nrm, start, count, closed, step


def outline(mask, spacing=2.0, smooth=1.0, contrast=1.0):
    """Outlines of the domains of one mask as a :class:`FrameEdges`.

    The mask is smoothed with a Gaussian of ``smooth`` px and its half-level
    line traced (marching squares), so the outline lies between the pixels of
    the two levels and is free of pixel stairs.  Outlines that close on
    themselves are marked closed (no repeated end point); those that run out of
    the picture are cut at its border.  Points are ``spacing`` px apart, the
    normal points outward from the domain, and walking along a line the domain
    is on the left.  ``strength`` and ``contrast`` are constants and ``width``
    is NaN (a two-level picture has no step profile).
    """
    mask = np.asarray(mask, bool)
    xy, nrm, start, count, closed, _ = _outline_arrays(mask, spacing, smooth)
    return _frame_edges(xy, nrm, start, count, closed, mask.shape, contrast, smooth)


# ====================================================================== #
# 5. front speed of every outline point
# ====================================================================== #
def _sample(img, x, y):
    """Bilinear samples of ``img`` at float positions (any shape)."""
    shape = x.shape
    n = x.size
    cols = 4096
    rows = -(-n // cols)
    mx = np.zeros(rows * cols, np.float32)
    my = np.zeros(rows * cols, np.float32)
    mx[:n] = x.ravel()
    my[:n] = y.ravel()
    out = cv2.remap(img, mx.reshape(rows, cols), my.reshape(rows, cols),
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out.ravel()[:n].reshape(shape)


def _crossing(g, s, level):
    """Where every row of ``g`` (samples along the outward normal at offsets
    ``s``) falls through ``level``, nearest to offset 0; NaN if it never does."""
    hi = g > level
    cr = hi[:, :-1] & (g[:, 1:] <= level)
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = (g[:, :-1] - level) / (g[:, :-1] - g[:, 1:])
    pos = s[:-1][None, :] + (s[1] - s[0]) * frac
    cost = np.where(cr, np.abs(pos), np.inf)
    j = np.argmin(cost, axis=1)
    rows = np.arange(len(g))
    out = pos[rows, j].astype(np.float64)
    out[~np.isfinite(cost[rows, j])] = np.nan
    return out


def _swept_through(g, s, start, stop, level):
    """True for rows of ``g`` that are domain anywhere between ``start`` and
    ``stop`` (one sample kept clear at both ends)."""
    d = s[1] - s[0]
    between = (s[None, :] > start[:, None] + d) & (s[None, :] < stop[:, None] - d)
    return (between & (g > level)).any(1)


def _half_mean(soft, lo, hi, box, sigma):
    """Mean of the soft frames ``lo .. hi - 1`` inside ``box``, lightly blurred;
    in units where 1 = domain in every frame."""
    y0, y1, x0, x1 = box
    acc = np.zeros((y1 - y0, x1 - x0), np.uint16)
    for j in range(lo, hi):
        acc += soft[j, y0:y1, x0:x1]
    f = acc.astype(np.float32)
    f *= 1.0 / (255.0 * (hi - lo))
    return cv2.GaussianBlur(f, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)


def _front_speed(soft, rects, k, xy, nrm, w, reach, sigma=1.0, step=0.5):
    """Front speed (px per frame) at the outline points ``xy`` (canvas
    coordinates) of frame ``k`` over ``+-w`` frames.

    The frames before and after are averaged separately (``k - w .. k - 1`` and
    ``k + 1 .. k + w``); each average is a soft picture whose half level is the
    middle position of the front during those frames, flicker averaged out.
    Along the outward normal of every point the half-level crossing of both
    averages is located; their distance divided by ``w + 1`` frames is the
    speed.  No point has to be matched to a point: only "where is the boundary
    along this line".

    The ground swept by the front must have been bare before (domain
    advancing) or be bare after (retreating); if it holds another domain, the
    fronts have met and the crossing found belongs to someone else.  Such points are
    NaN, as are points without a crossing within ``reach`` px (a domain that
    was not there yet) or outside the part seen in all ``2 w + 1`` frames.

    ``reach`` must be generous.  In ``31.avi`` 3 % of the boundary moves more
    than 3 px within 43 frames and makes half of all the growth; looking only
    3 px far would halve the mean speed.
    """
    n = len(soft)
    v = np.full(len(xy), np.nan)
    if len(xy) == 0 or w < 1 or k - w < 0 or k + w > n - 1:
        return v
    r = rects[k - w:k + w + 1]
    y0, y1 = int(r[:, 0].max()), int(r[:, 1].min())
    x0, x1 = int(r[:, 2].max()), int(r[:, 3].min())
    if y1 - y0 < 8 or x1 - x0 < 8:
        return v
    inside = ((xy[:, 0] >= x0 + 1) & (xy[:, 0] <= x1 - 2)
              & (xy[:, 1] >= y0 + 1) & (xy[:, 1] <= y1 - 2))
    if not inside.any():
        return v
    box = (y0, y1, x0, x1)
    before = _half_mean(soft, k - w, k, box, sigma)
    after = _half_mean(soft, k + 1, k + w + 1, box, sigma)
    K = int(math.ceil(reach / step))
    s = (np.arange(-K, K + 1) * step).astype(np.float32)
    p = (xy[inside] - (x0, y0)).astype(np.float32)
    q = nrm[inside].astype(np.float32)
    sx = p[:, 0:1] + s[None, :] * q[:, 0:1]
    sy = p[:, 1:2] + s[None, :] * q[:, 1:2]
    out = (sx < 0) | (sx > x1 - x0 - 1) | (sy < 0) | (sy > y1 - y0 - 1)
    ga, gb = _sample(before, sx, sy), _sample(after, sx, sy)
    ga[out] = np.nan  # comparisons with NaN are False: no crossing out there
    gb[out] = np.nan
    a = _crossing(ga, s, 0.5)
    b = _crossing(gb, s, 0.5)
    far = np.abs(b - a) > 2.0
    if far.any():
        f = np.nonzero(far)[0]
        met = np.where(b[f] > a[f], _swept_through(ga[f], s, a[f], b[f], 0.5),
                       _swept_through(gb[f], s, b[f], a[f], 0.5))
        b[f[met]] = np.nan
    v[inside] = (b - a) / (w + 1.0)
    return v


def _smooth_along(v, start, count, m):
    """Running mean of ``v`` over ``+-m`` points along each chain, twice
    (a triangular weight), ignoring NaN; a NaN point stays NaN."""
    if m < 1 or len(v) == 0:
        return v
    seg = np.repeat(np.arange(len(count)), count)
    i = np.arange(len(v))
    lo = np.maximum(i - m, start[seg])
    hi = np.minimum(i + m, start[seg] + count[seg] - 1)
    out = v
    for _ in range(2):
        ok = np.isfinite(out)
        c1 = np.concatenate([[0.0], np.cumsum(np.where(ok, out, 0.0))])
        c0 = np.concatenate([[0], np.cumsum(ok)])
        num = c1[hi + 1] - c1[lo]
        den = c0[hi + 1] - c0[lo]
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(ok & (den > 0), num / den, np.nan)
    return out


def _common_movement(nrm, v, w):
    """Movement ``(x, y)`` px per frame shared by most of the boundary.

    Fits ``v = g(direction) + u . n`` with ``g`` equal for opposite directions
    (growth) and ``u`` the movement, by least absolute deviations, so that a
    minority of fast fronts has no say.  None with fewer than 60 points."""
    ok = np.isfinite(v)
    n, v = nrm[ok], v[ok]
    if len(v) < 60:
        return None
    A = np.column_stack([np.ones(len(v)), n[:, 0] ** 2 - n[:, 1] ** 2,
                         2.0 * n[:, 0] * n[:, 1], n[:, 0], n[:, 1]])
    small = 0.15 / (w + 1.0)  # differences below this are treated as noise
    wt = np.ones(len(v))
    for _ in range(25):
        Aw = A * wt[:, None]
        G = A.T @ Aw
        G[np.arange(1, 5), np.arange(1, 5)] += 1e-3 * wt.sum()
        c = np.linalg.solve(G, Aw.T @ v)
        wt = 1.0 / np.maximum(np.abs(v - A @ c), small)
    return c[3:]


def steady_path(masks, shift, first, last, window=15, passes=2, threads=8, progress=None):
    """Correct a :func:`drift_path` so that the quiet majority of the boundary
    stands still or advances evenly in opposite directions.

    With the picture held still by ``shift``, the front speed of the outline
    points is measured over ``+-window`` frames in about 40 frames, the movement
    they have in common is found (:func:`_common_movement`) and added to the
    path; repeated ``passes`` times.  On synthetic movies of 10 to 20 domains
    growing at 0.1 px per frame the error of the path falls from 1-13 px to
    0.1-0.3 px (rms).

    masks, shift : as for and from :func:`drift_path`
    first, last  : frames to use (inclusive)
    Returns the corrected ``shift`` (same shape, unchanged if there is too
    little boundary to judge).
    """
    T, H, W = masks.shape
    path = np.array(shift, float)
    n = last - first + 1
    w = int(min(window, (n - 1) // 3))
    if w < 2:
        return path
    ks = np.unique(np.linspace(w, n - 1 - w, int(min(max(2 * n / w, 2), 40))).round().astype(int))
    frame = np.arange(n)
    with ThreadPoolExecutor(max(1, threads)) as pool:
        for i in range(passes):
            canvas = _make_canvas(path, first, last, (H, W))
            soft = _register(masks, canvas, pool)

            def one(k):
                m = _clean_frame(soft, canvas, k, min(2, k, n - 1 - k), 5)
                y0, y1, x0, x1 = canvas.rects[k]
                xy, nrm = _outline_arrays(m[y0:y1, x0:x1], 2.0, 1.0)[:2]
                v = _front_speed(soft, canvas.rects, k, xy + (x0, y0), nrm, w, 12.0)
                return _common_movement(nrm, v, w)

            got = [(k, u) for k, u in zip(ks, pool.map(one, ks)) if u is not None]
            if not got:
                return path
            kk = np.array([k for k, _ in got], float)
            uu = np.array([u for _, u in got])
            step = np.column_stack([np.interp(frame - 0.5, kk, uu[:, j]) for j in (0, 1)])
            step[0] = 0.0
            add = np.cumsum(step, axis=0)
            path[first:last + 1] += add
            path[last + 1:] += add[-1]
            if progress:
                progress((i + 1) / passes)
    return path


def _picture_numbers(shift, first, last):
    """How much the picture moves: ``(px per frame, px in all, length of path)``.

    The rate is the median step of the path smoothed over 9 frames, so that
    the uncertainty of single frames does not count as movement."""
    p = np.asarray(shift[first:last + 1], float)
    total = float(np.hypot(*(p[-1] - p[0])))
    path = float(np.hypot(*np.diff(p, axis=0).T).sum())
    w = min(9, len(p) if len(p) % 2 else len(p) - 1)
    if w >= 3 and len(p) > w:
        p = np.column_stack([np.convolve(p[:, j], np.ones(w) / w, mode="valid") for j in (0, 1)])
    return float(np.median(np.hypot(*np.diff(p, axis=0).T))), total, path


def _directions(normal):
    """Direction of outward normals, degrees counter-clockwise from right."""
    return np.degrees(np.arctan2(-normal[:, 1], normal[:, 0])) % 360.0


def speed_by_direction(edges, vn, bins=24, block=1, frames=None, vn_typical=None):
    """Mean front speed against the direction of the outward normal.

    edges, vn : per frame, a :class:`FrameEdges` and the front speed of its
                points (``result.edges``, ``result.vn``)
    bins      : number of direction bins; they are centred on 0, 360/bins, ...
    block     : frames per stretch used for the uncertainty.  Speeds of
                neighbouring points and frames are not independent, so the
                uncertainty of a mean is taken from the scatter between
                stretches of ``block`` frames (use ``2 * window + 1``).
    frames    : frame numbers to include (default all)
    vn_typical : optional per-frame speeds used for the median only (same
                shapes as ``vn``).  ``analyze_domains`` passes speeds smoothed
                along the front over a stretch longer than the pixel stairs:
                a binary front moves in whole-pixel jumps, so at short windows
                the speed of single points is mostly 0 or a jump, and their
                median would be far too low on fronts parallel to the grid.

    Points are binned by the direction of their normal; the outline normals of
    :func:`outline` and ``analyze_domains`` are taken over a chord of several
    pixels so that the binning does not follow the pixel stairs.

    Returns a DataFrame, one row per bin:

    ``direction_deg``        centre of the bin, degrees counter-clockwise from
                             right, 90 = up on screen
    ``speed_px_per_frame``   mean front speed of the boundary points facing that way
    ``sd_px_per_frame``      spread (s.d.) among those points
    ``se_px_per_frame``      uncertainty of the mean, from the scatter between
                             stretches (NaN with fewer than 3 stretches)
    ``median_px_per_frame``  median of the points
    ``n_points``             number of boundary points with a measured speed
    ``boundary_share``       their share of all measured points (which way the
                             boundary faces)
    ``area_share``           share of the area change made by these fronts
                             (speed x number of points; may be negative)
    """
    nb = int(bins)
    width = 360.0 / nb
    idx = range(len(edges)) if frames is None else list(frames)
    block = max(1, int(block))
    blocks = {}
    allv = [[] for _ in range(nb)]
    cnt = np.zeros(nb)
    s1 = np.zeros(nb)
    s2 = np.zeros(nb)
    for t in idx:
        v = np.asarray(vn[t], float)
        if len(v) == 0:
            continue
        ok = np.isfinite(v)
        if not ok.any():
            continue
        b = (np.floor((_directions(edges[t].normal[ok]) + 0.5 * width) / width).astype(int)) % nb
        vv = v[ok]
        c = np.bincount(b, minlength=nb).astype(float)
        a = np.bincount(b, weights=vv, minlength=nb)
        cnt += c
        s1 += a
        s2 += np.bincount(b, weights=vv * vv, minlength=nb)
        bc, ba = blocks.setdefault(t // block, [np.zeros(nb), np.zeros(nb)])
        bc += c
        ba += a
        order = np.argsort(b, kind="stable")
        cuts = np.searchsorted(b[order], np.arange(1, nb))
        vm = vv
        if vn_typical is not None:
            vt = np.asarray(vn_typical[t], float)
            if len(vt) == len(v):
                vm = vt[ok]
        for j, part in enumerate(np.split(vm[order], cuts)):
            if len(part):
                allv[j].append(part.astype(np.float32))
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = s1 / cnt
        sd = np.sqrt(np.maximum(s2 / cnt - mean ** 2, 0.0))
    se = np.full(nb, np.nan)
    if len(blocks) >= 3:
        bc = np.array([v[0] for v in blocks.values()])
        ba = np.array([v[1] for v in blocks.values()])
        for j in range(nb):
            use = bc[:, j] > 0
            if use.sum() >= 3:
                m = ba[use, j] / bc[use, j]
                wgt = bc[use, j] / bc[use, j].sum()
                mu = float((wgt * m).sum())
                var = float((wgt * (m - mu) ** 2).sum())
                n_eff = 1.0 / float((wgt ** 2).sum())
                if n_eff > 1.5:
                    se[j] = math.sqrt(var / (n_eff - 1.0))
    med = np.array([np.nanmedian(np.concatenate(a)) if a and np.isfinite(np.concatenate(a)).any()
                    else np.nan for a in allv])
    total = cnt.sum()
    flux = np.nansum(s1)
    return pd.DataFrame({
        "direction_deg": np.arange(nb) * width,
        "speed_px_per_frame": mean,
        "sd_px_per_frame": sd,
        "se_px_per_frame": se,
        "median_px_per_frame": med,
        "n_points": cnt.astype(np.int64),
        "boundary_share": cnt / total if total else np.full(nb, np.nan),
        "area_share": s1 / flux if flux else np.full(nb, np.nan),
    })


def direction_fit(table, min_points=30):
    """Summary of a :func:`speed_by_direction` table.

    Fits ``v(d) = v0 + a cos(d - d1) + b cos(2 (d - d2))`` to the bins holding
    at least ``min_points`` points (every bin counts the same).  Returns a dict:

    ``mean``            v0, the speed averaged over directions (px per frame)
    ``fast_axis_deg``   d2, the axis along which fronts are fastest (0..180;
                        fronts facing d2 and d2 + 180 both)
    ``elongation``      b: fronts along the fast axis are faster than the mean
                        by b, fronts across it slower by b
    ``speed_fast``, ``speed_slow``  v0 + b and v0 - b
    ``one_sided``, ``one_sided_deg``  a and d1: how much faster fronts facing d1
                        are than those facing the opposite way (half the
                        difference).  With the picture held still this shows
                        fast growth of a minority of the fronts; a steady
                        one-sided creep of all of them is taken for movement
                        of the picture and is not in it.
    ``fastest_deg``, ``slowest_deg``  directions of the largest and smallest
                        speed of the fitted curve (whole degrees).  Taken from the
                        curve, not from single bins, so that the scatter of one
                        bin cannot make a direction look special.
    ``n_bins``          bins used
    """
    out = dict(mean=np.nan, fast_axis_deg=np.nan, elongation=np.nan, speed_fast=np.nan,
               speed_slow=np.nan, one_sided=np.nan, one_sided_deg=np.nan,
               fastest_deg=np.nan, slowest_deg=np.nan, n_bins=0)
    if table is None or len(table) == 0:
        return out
    use = (table["n_points"].to_numpy() >= min_points) & np.isfinite(
        table["speed_px_per_frame"].to_numpy())
    out["n_bins"] = int(use.sum())
    if use.sum() < 5:
        return out
    d = np.radians(table["direction_deg"].to_numpy()[use])
    v = table["speed_px_per_frame"].to_numpy()[use]
    A = np.column_stack([np.ones_like(d), np.cos(d), np.sin(d), np.cos(2 * d), np.sin(2 * d)])
    c = np.linalg.lstsq(A, v, rcond=None)[0]
    b = float(np.hypot(c[3], c[4]))
    out.update(
        mean=float(c[0]),
        one_sided=float(np.hypot(c[1], c[2])),
        one_sided_deg=float(np.degrees(np.arctan2(c[2], c[1])) % 360.0),
        elongation=b,
        fast_axis_deg=float((0.5 * np.degrees(np.arctan2(c[4], c[3]))) % 180.0),
        speed_fast=float(c[0] + b), speed_slow=float(c[0] - b),
    )
    g = np.radians(np.arange(360.0))
    curve = (c[0] + c[1] * np.cos(g) + c[2] * np.sin(g) + c[3] * np.cos(2 * g)
             + c[4] * np.sin(2 * g))
    out.update(fastest_deg=float(np.argmax(curve)), slowest_deg=float(np.argmin(curve)))
    return out


# ====================================================================== #
# 6. coverage against time: fits
# ====================================================================== #
def fit_line(t, y):
    """Straight line ``y = a + b t``.

    Returns dict ``a``, ``b`` (the rate per frame), ``rms`` (of the residuals),
    ``b_se`` (standard error of the rate, widened for residuals that are
    correlated from frame to frame), ``half_time`` (the frame at which the line
    reaches 0.5; NaN if it never does) and ``n``.
    """
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    ok = np.isfinite(t) & np.isfinite(y)
    t, y = t[ok], y[ok]
    n = len(t)
    if n < 3 or np.ptp(t) == 0:
        return dict(a=np.nan, b=np.nan, rms=np.nan, b_se=np.nan, half_time=np.nan, n=int(n))
    b, a = np.polyfit(t, y, 1)
    r = y - (a + b * t)
    rms = float(np.sqrt(np.mean(r ** 2)))
    se = math.sqrt(float(np.sum(r ** 2)) / max(n - 2, 1) / float(np.sum((t - t.mean()) ** 2)))
    if n > 8 and rms > 0:
        rho = float(np.clip(np.sum(r[:-1] * r[1:]) / np.sum(r ** 2), 0.0, 0.98))
        se *= math.sqrt((1 + rho) / (1 - rho))
    half = float((0.5 - a) / b) if b != 0 else np.nan
    return dict(a=float(a), b=float(b), rms=rms, b_se=float(se), half_time=half, n=int(n))


def avrami(t, k, n, t0):
    """Avrami (JMAK) coverage ``1 - exp(-(k (t - t0))^n)``, 0 before ``t0``."""
    u = np.clip(k * (np.asarray(t, float) - t0), 0.0, None)
    return 1.0 - np.exp(-(u ** n))


def _avrami_once(t, y, n, t0, n_lim):
    span = float(t[-1] - t[0])
    tau = (t - t[0]) / span  # 0 .. 1

    def unpack(p):
        p = list(p)
        kk = p.pop(0)
        nn = n if n is not None else p.pop(0)
        tt = (t0 - t[0]) / span if t0 is not None else p.pop(0)
        return kk, nn, tt

    lo, hi, start = [1e-6], [1e4], [1.0]
    if n is None:
        lo.append(n_lim[0])
        hi.append(n_lim[1])
        start.append(1.5)
    if t0 is None:
        seen = np.nonzero(y > max(0.005, 0.02 * float(np.nanmax(y))))[0]
        top = float(tau[seen[0]]) if len(seen) else 0.0
        lo.append(-50.0)
        hi.append(top + 1e-6)
        start.append(min(-0.3, top - 0.3))
    best = None
    for n_start in ((1.0, 2.0, 3.0) if n is None else (None,)):
        s = list(start)
        if n_start is not None:
            s[1] = float(np.clip(n_start, n_lim[0], n_lim[1]))
        r = least_squares(lambda p: avrami(tau, *unpack(p)) - y, s, bounds=(lo, hi),
                          x_scale="jac")
        if best is None or r.cost < best.cost:
            best = r
    kk, nn, tt = unpack(best.x)
    k = kk / span
    t_zero = t[0] + tt * span
    rms = float(np.sqrt(np.mean(best.fun ** 2)))
    return dict(k=float(k), n=float(nn), t0=float(t_zero), rms=rms,
                half_time=float(t_zero + math.log(2.0) ** (1.0 / nn) / k))


def fit_avrami(t, y, n=None, t0=None, n_limits=(0.3, 4.0), scan=True):
    """Avrami fit ``y = 1 - exp(-(k (t - t0))^n)``.

    n, t0 : give a number to hold that parameter, None to fit it.

    When the movie starts with the surface partly covered, the moment growth
    began (``t0``, before the movie) is not seen and ``n`` and ``t0`` trade off
    against each other, so ``n`` is quoted with a range: ``n_low .. n_high``
    are the exponents whose best fit is no more than 10 % worse (in rms) than
    the best one, found by fitting again with ``n`` held on a grid.  If that
    range runs into a limit (``n_at_limit``), the movie does not pin ``n``
    down and only the half-time should be quoted.

    Returns dict ``k`` (per frame), ``n``, ``t0`` (frame), ``half_time`` (frame
    at which the fitted coverage is 50 %), ``rms``, ``n_low``, ``n_high``,
    ``n_at_limit``, ``n_fixed``, ``t0_fixed``, ``note`` (a sentence).
    """
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    ok = np.isfinite(t) & np.isfinite(y)
    t, y = t[ok], y[ok]
    nan = dict(k=np.nan, n=np.nan, t0=np.nan, half_time=np.nan, rms=np.nan, n_low=np.nan,
               n_high=np.nan, n_at_limit=False, n_fixed=n is not None,
               t0_fixed=t0 is not None, note="Too few frames for a fit.")
    if len(t) < 6 or np.ptp(t) == 0 or np.ptp(y) <= 0:
        return nan
    if len(t) > 400:  # plenty for three parameters, and much faster
        pick = np.unique(np.linspace(0, len(t) - 1, 400).round().astype(int))
        ts, ys = t[pick], y[pick]
    else:
        ts, ys = t, y
    out = _avrami_once(ts, ys, n, t0, n_limits)
    out["rms"] = float(np.sqrt(np.mean((avrami(t, out["k"], out["n"], out["t0"]) - y) ** 2)))
    out.update(n_low=out["n"], n_high=out["n"], n_at_limit=False,
               n_fixed=n is not None, t0_fixed=t0 is not None, note="")
    if n is None:
        edge = 0.01 * (n_limits[1] - n_limits[0])
        at = out["n"] <= n_limits[0] + edge or out["n"] >= n_limits[1] - edge
        if scan:
            grid = np.unique(np.concatenate([np.linspace(n_limits[0], n_limits[1], 16),
                                             [out["n"]]]))
            good = [g for g in grid
                    if _avrami_once(ts, ys, float(g), t0, n_limits)["rms"]
                    <= 1.10 * max(out["rms"], 1e-9) or g == out["n"]]
            out["n_low"], out["n_high"] = float(min(good)), float(max(good))
            at = at or out["n_low"] <= n_limits[0] + edge or out["n_high"] >= n_limits[1] - edge
        out["n_at_limit"] = bool(at)
        if at:
            out["note"] = (
                f"The exponent is not pinned down (anything from {_num(out['n_low'])} to "
                f"{_num(out['n_high'])} fits about as well): it trades off against the "
                "moment growth began, which lies outside the movie. Quote the half-time."
            )
        else:
            out["note"] = (f"Exponents from {_num(out['n_low'])} to {_num(out['n_high'])} "
                           "fit within 10 % of the best.")
    return out


def _rate_window(cov, lo=5, hi=None):
    """Shortest window (frames) over which the rate of change of ``cov`` is
    known to within a quarter of itself, judged by how much the slopes of
    neighbouring windows differ.  Returns ``(window, scatter, rate)``."""
    c = np.asarray(cov, float)
    c = c[np.isfinite(c)]
    n = len(c)
    hi = max(lo, n // 6) if hi is None else hi
    if n < 3 * lo:
        return max(3, (n // 2) | 1), np.nan, np.nan
    rate = abs(float(np.polyfit(np.arange(n), c, 1)[0]))
    chosen, scatter = None, np.nan
    for w in (5, 7, 9, 11, 15, 21, 31, 41, 61, 81, 121, 161, 241):
        if w > hi or 3 * w > n:
            break
        slope = savgol_filter(c, w, 1, deriv=1)[w // 2:n - w // 2]
        scatter = float(np.sqrt(np.mean((slope[w:] - slope[:-w]) ** 2))) / _SQRT2
        if scatter <= 0.25 * rate:
            chosen = w
            break
    if chosen is None:
        chosen = int(min(max(lo, hi), 241)) | 1
    return int(chosen), scatter, rate


def _steady_coverage(masks, shift, first, last):
    """Coverage of the part of the sample seen in all frames ``first .. last``
    (whole-pixel shifts; for choosing settings only)."""
    _, H, W = masks.shape
    s = np.rint(shift[first:last + 1]).astype(int)
    at = s - s.min(0)  # where the top-left corner of that part sits in every frame
    w, h = W - int(at[:, 0].max()), H - int(at[:, 1].max())
    if w <= 0 or h <= 0 or w * h < 0.15 * H * W:
        return coverage(masks[first:last + 1])
    return np.array([masks[first + k, y:y + h, x:x + w].mean() for k, (x, y) in enumerate(at)])


def _local_rate(y, window):
    """Slope of ``y`` against its index by a straight-line fit over ``window``
    points around every point (shorter fits at the two ends)."""
    y = np.asarray(y, float)
    n = len(y)
    w = int(min(window, n if n % 2 else n - 1)) | 1
    if w < 3:
        return np.full(n, np.nan)
    return savgol_filter(y, w, 1, deriv=1, mode="interp")


def _running_mean(y, window):
    y = np.asarray(y, float)
    n = len(y)
    w = int(min(window, n if n % 2 else n - 1)) | 1
    if w < 3:
        return y.copy()
    return savgol_filter(y, w, 0, mode="interp") if w < n else np.full(n, y.mean())


# ====================================================================== #
# 7. the first look: facts and recommended settings
# ====================================================================== #
@dataclass
class DomainsLook:
    """What a quick look at a two-level movie found (:func:`look_domains`).

    ``report``       :func:`two_level_report`, plus ``threshold_used``, ``domain_used``
    ``shift``        (T, 2) picture position (x, y) in every frame, px, relative
                     to the first frame that could be registered
    ``step_px``      (T,) distance moved from the previous frame
    ``coverage_raw`` (T,) share of domain pixels as recorded (threshold only)
    ``first``, ``last``, ``range_why``   usable frames (inclusive) and the reasons
    ``facts``        dict of the numbers behind the recommendations
    ``recommended``  ``{setting: {"value", "why", "numbers"}}``
    ``sentences``    three to five sentences for "What EdgeTrack found"
    ``seconds``      time the look took
    """

    report: dict
    shift: np.ndarray
    step_px: np.ndarray
    coverage_raw: np.ndarray
    first: int
    last: int
    range_why: list
    facts: dict
    recommended: dict
    sentences: list
    seconds: float = 0.0
    drift_info: dict = field(default_factory=dict)
    masks: object = None  # kept only on request


def _flicker_stretch(masks, shift, centre, first, last, hold, halves, pool):
    """Changed pixels per px of boundary between consecutive frames around
    ``centre``, for the raw masks and after votes of several lengths."""
    reach = max(halves) + 2
    j0, j1 = max(first, centre - reach), min(last, centre + reach)
    if j1 - j0 < 2:
        return {}, np.nan
    T, H, W = masks.shape
    sh = shift if hold else np.zeros((T, 2))
    canvas = _make_canvas(sh, j0, j1, (H, W))
    soft = _register(masks, canvas, pool)
    y0, y1, x0, x1 = canvas.view
    if y1 - y0 < 16 or x1 - x0 < 16:
        return {}, np.nan
    out = {}
    length = np.nan
    n = canvas.n
    for half in halves:
        ks = [k for k in range(half, n - half)]
        if len(ks) < 2:
            continue
        votes = []
        for k in ks:
            full = np.zeros(canvas.shape, bool)
            r = canvas.rects[k]
            full[r[0]:r[1], r[2]:r[3]] = _vote(soft, canvas.rects, k, half)
            votes.append(full[y0 + 2:y1 - 2, x0 + 2:x1 - 2])
        vals = []
        for a, b in zip(votes[:-1], votes[1:]):
            L = _edge_count_length(a)
            if L > 0:
                vals.append(np.count_nonzero(a ^ b) / L)
        if vals:
            out[half] = float(np.median(vals))
        if half == halves[min(1, len(halves) - 1)]:
            length = float(np.mean([_edge_count_length(v) for v in votes])) / max(votes[0].size, 1)
    return out, length


def _speck_sizes(masks, shift, frames, gap=2):
    """Areas of pieces that are gone ``gap`` frames later (specks) and of pieces
    that are still there, for domain specks and background pin-holes."""
    T, H, W = masks.shape
    gone, stay = [], []
    for t in frames:
        if t + gap >= T:
            continue
        a = np.asarray(masks[t])
        d = np.rint(shift[t + gap] - shift[t]).astype(int)
        if abs(d[0]) >= W // 2 or abs(d[1]) >= H // 2:
            continue
        b = np.roll(np.asarray(masks[t + gap]), (-d[1], -d[0]), axis=(0, 1))
        pad = int(max(abs(d[0]), abs(d[1]))) + 1
        for img, other, conn in ((a, b, 8), (~a, ~b, 4)):
            n, lab, st, _ = cv2.connectedComponentsWithStats(img.view(np.uint8), connectivity=conn)
            if n <= 1:
                continue
            inner = ((st[:, cv2.CC_STAT_LEFT] >= pad) & (st[:, cv2.CC_STAT_TOP] >= pad)
                     & (st[:, cv2.CC_STAT_LEFT] + st[:, cv2.CC_STAT_WIDTH] <= W - pad)
                     & (st[:, cv2.CC_STAT_TOP] + st[:, cv2.CC_STAT_HEIGHT] <= H - pad))
            inner[0] = False
            over = np.bincount(lab[other], minlength=n)
            area = st[:, cv2.CC_STAT_AREA]
            gone.extend(area[inner & (over == 0)].tolist())
            stay.extend(area[inner & (over > 0)].tolist())
    return np.asarray(gone, float), np.asarray(stay, float)


def look_domains(frames, threshold=None, domain=None, threads=8, progress=None,
                 keep_masks=False):
    """The first look at a two-level movie: facts and a recommended value for
    every setting (a few seconds for 700 frames of 500 x 500).

    frames     array (T, H, W)
    threshold, domain   set them to look with the user's choice instead of the
               automatic one
    progress   optional ``progress(stage, fraction)``
    keep_masks keep the thresholded movie in the result (saves
               :func:`analyze_domains` half a second, costs T x H x W bytes)
    Returns a :class:`DomainsLook`.
    """
    t_start = time.time()
    frames = np.asarray(frames)
    if frames.ndim != 3 or frames.shape[0] < 3:
        raise ValueError("frames must have shape (T, H, W) with at least 3 frames")
    threads = max(1, min(int(threads), os.cpu_count() or 1))

    def say(stage, frac):
        if progress:
            progress(stage, float(frac))

    say("Reading the two levels", 0.0)
    masks, rep = to_masks(frames, threshold, domain)
    T, H, W = masks.shape
    area = float(H * W)
    cov = coverage(masks)
    live = np.nonzero((cov > 0.003) & (cov < 0.98))[0]
    if len(live) < 3:
        raise ValueError(
            "No boundary between two levels was found in this movie (one level fills "
            "the view in every frame). Check the threshold or the image type."
        )
    a, b = int(live[0]), int(live[-1]) + 1
    say("Measuring how the picture moves", 0.05)
    with _one_cv_thread():
        shift, dinfo = drift_path(masks, frames=(a, b), threads=threads,
                                  progress=lambda f: say("Measuring how the picture moves",
                                                         0.05 + 0.50 * f))
        step = dinfo["step_px"]
        first, last, why = usable_range(cov, step)
        n_used = last - first + 1
        sample = np.unique(np.linspace(first, last, min(n_used, 9)).round().astype(int))
        L_raw = float(np.mean([_edge_count_length(masks[i]) for i in sample]))
        line = fit_line(np.arange(first, last + 1), cov[first:last + 1])
        v_typ = abs(line["b"]) * area / L_raw if L_raw > 0 else 0.0
        w_path = int(np.clip((1.3 / max(v_typ, 1e-3)) ** (2.0 / 3.0), 5, 30))
        before = shift
        shift = steady_path(masks, shift, first, last, w_path, threads=threads,
                            progress=lambda f: say("Measuring how the picture moves",
                                                   0.55 + 0.25 * f))
        growth_share = (shift - before)[last] - (shift - before)[first]
        shift = shift - shift[first]
        step = np.concatenate([[0.0], np.hypot(*np.diff(shift, axis=0).T)])
        say("Choosing the settings", 0.8)
        facts = dict(n_frames=int(T), height=int(H), width=int(W))
        rec = {}

        def put(name, value, why_, **numbers):
            rec[name] = dict(value=value, why=why_, numbers=numbers)

        put("threshold", float(rep["threshold"]),
            f"Half way between the two grey levels ({_num(rep['low'])} and {_num(rep['high'])}).",
            low=rep["low"], high=rep["high"], mid_fraction=rep["mid_fraction"])
        put("domain", rep["domain"], rep["domain_why"],
            dark_first=rep["dark_first"], dark_last=rep["dark_last"])
        put("first", int(first), " ".join(w for w in why if "jump" in w or "no domains" in w)
            or "The first frame is fine.", frames=int(T))
        put("last", int(last), " ".join(w for w in why if "From frame" in w)
            or "The last frame is fine.", frames=int(T))

        # --- how much the picture moves, how fast the fronts are
        move, total, path_len = _picture_numbers(shift, first, last)
        hold = bool(move > max(v_typ, 0.02))
        facts.update(
            picture_px_per_frame=move, picture_px_total=total, picture_path_px=path_len,
            picture_text=_picture_text(move, total),
            drift_residual_rms_px=dinfo["residual_rms_px"],
            path_correction_px=float(np.hypot(*growth_share)),
            coverage_first=float(cov[first]), coverage_last=float(cov[last]),
            coverage_rate_per_frame=float(line["b"]),
            boundary_px=L_raw, front_speed_px_per_frame=float(v_typ),
        )
        if hold:
            txt = (f"The picture moves {_num(move)} px per frame ({_num(total)} px in all), "
                   f"faster than the fronts ({_num(v_typ)} px per frame): without holding it "
                   "still the movement would be taken for growth.")
        elif move <= 0.02:
            txt = (f"The picture is steady ({_num(move)} px per frame, at the limit of what "
                   "can be measured).")
        else:
            txt = (f"The picture moves {_num(move)} px per frame, slower than the fronts "
                   f"({_num(v_typ)} px per frame).")
        put("hold_still", "automatic" if hold else "off", txt, picture_px_per_frame=move,
            picture_px_total=total, front_speed_px_per_frame=float(v_typ))

        # --- flicker and the vote
        halves = (0, 1, 2, 3)
        centres = np.unique((first + (last - first) * np.array([0.2, 0.5, 0.8])).round().astype(int))
        fl = {h: [] for h in halves}
        lengths = []
        with ThreadPoolExecutor(threads) as pool:
            for c in centres:
                got, length = _flicker_stretch(masks, shift, int(c), first, last, hold, halves, pool)
                for h, val in got.items():
                    fl[h].append(val)
                if np.isfinite(length):
                    lengths.append(length)
        fl = {h: float(np.median(v)) for h, v in fl.items() if v}
        raw = fl.get(0, np.nan)
        half = 0
        if np.isfinite(raw) and raw > 0.02:
            for h in halves[1:]:
                if h in fl and fl[half] - fl[h] >= 0.10 * raw:
                    half = h
                else:
                    break
        vote = 2 * half + 1
        nums = {f"flicker_{2 * h + 1}": v for h, v in fl.items()}
        if not np.isfinite(raw):
            txt = "Too few frames to judge the flicker; no frames are combined."
        elif half == 0:
            txt = (f"From one frame to the next {_num(raw)} px change per px of boundary; "
                   "combining frames does not reduce that, so none are combined.")
        else:
            nxt = fl.get(half + 1)
            more = (f"; {2 * half + 3} frames would gain little more ({_num(nxt)})"
                    if nxt is not None else "")
            txt = (f"From one frame to the next {_num(raw)} px change per px of boundary. "
                   f"A majority over {vote} frames brings that down to {_num(fl[half])}{more}.")
        put("vote", int(vote), txt, **nums)
        sigma_pos = float(raw / 1.13) if np.isfinite(raw) else 0.3
        facts.update(flicker=fl, boundary_noise_px=sigma_pos)

        # --- specks
        gone, stay = _speck_sizes(masks, shift if hold else np.zeros_like(shift), sample.tolist())
        if len(gone) >= 3:
            big = float(np.percentile(gone, 95))
            value = int(math.ceil(big)) + 1
            limit = int(max(2, 0.5 * np.percentile(stay, 5))) if len(stay) else value
            value = int(max(2, min(value, limit)))
            txt = (f"Specks that are gone two frames later are up to {big:.0f} px in area "
                   f"(95 % of {len(gone)} seen); the smallest pieces that stay cover about "
                   f"{np.percentile(stay, 5):.0f} px." if len(stay) else
                   f"Specks that are gone two frames later are up to {big:.0f} px in area.")
        else:
            value = 4
            txt = "Hardly any specks were seen; pieces below 4 px are removed as a precaution."
        put("min_area", value, txt, n_specks=int(len(gone)),
            speck_area_p95=float(np.percentile(gone, 95)) if len(gone) else None,
            lasting_area_p05=float(np.percentile(stay, 5)) if len(stay) else None)

        # --- window for the front speed of a point
        cap = max(1, (n_used - 1) // 6)
        if v_typ > 0:
            w = int(math.ceil((3.0 * _SQRT2 * sigma_pos / v_typ) ** (2.0 / 3.0)))
        else:
            w = cap
        w = int(min(max(w, 1), cap, 120))
        gain = v_typ * (w + 1)
        noise = sigma_pos * math.sqrt(2.0 / w)
        put("window", w,
            f"One reading of a boundary scatters by {_num(sigma_pos)} px and the fronts move "
            f"{_num(v_typ)} px per frame: over ±{w} frames a front moves {_num(gain)} px, "
            f"{_num(gain / noise if noise > 0 else float('inf'), 2)} times the scatter left "
            "after averaging.",
            boundary_noise_px=sigma_pos, front_speed_px_per_frame=float(v_typ),
            movement_px=float(gain), noise_px=float(noise))

        # --- window for the rate of area change
        rw, scatter, rate = _rate_window(
            _steady_coverage(masks, shift if hold else np.zeros_like(shift), first, last))
        put("rate_window", int(rw),
            (f"Over {rw} frames the rate of area change is known to within a quarter "
             f"(it scatters by {100 * scatter:.3f} % around {100 * rate:.3f} % of the view per frame)."
             if np.isfinite(scatter) and scatter <= 0.25 * rate else
             f"The coverage is too unsteady for a short window; {rw} frames are used."),
            scatter_per_frame=None if not np.isfinite(scatter) else float(scatter),
            rate_per_frame=None if not np.isfinite(rate) else float(rate))

        # --- direction bins
        indep = (L_raw / 5.0) * max(1.0, n_used / (2.0 * w + 1.0))
        bins = 24 if indep >= 24 * 100 else 12 if indep >= 12 * 60 else 8
        put("direction_bins", bins,
            f"About {_num(indep, 2)} independent readings of the boundary: enough for "
            f"{bins} directions ({360 // bins} degrees each).", independent=float(indep))
        put("min_life", int(max(3, vote)),
            f"A domain seen in fewer than {max(3, vote)} frames is taken for flicker.")

        sentences = [rep["evidence"] + " " + rep["domain_why"]]
        if first > 0 or last < T - 1:
            sentences.append(f"Frames {first} to {last} are usable. " + " ".join(why))
        else:
            sentences.append(f"All {T} frames are usable.")
        sentences.append(rec["hold_still"]["why"])
        sentences.append(
            f"The coverage goes from {_pct(cov[first])} to {_pct(cov[last])} "
            f"({_pct_rate(line['b'])}); the fronts advance about {_num(v_typ)} px "
            "per frame on average."
        )
        sentences.append("Pixel size and time per frame are not stored in a video file.")
    look = DomainsLook(
        report=rep, shift=shift, step_px=step, coverage_raw=cov, first=int(first),
        last=int(last), range_why=list(why), facts=facts, recommended=rec,
        sentences=sentences, seconds=round(time.time() - t_start, 2), drift_info=dinfo,
        masks=masks if keep_masks else None,
    )
    say("Choosing the settings", 1.0)
    return look


def _picture_text(move, total):
    return f"The picture moves {move:.2f} px per frame, {total:.0f} px in all."


def recommend(frames, threads=8):
    """Recommended value for every setting of a two-level movie.

    Returns ``{setting: {"value": ..., "why": one sentence, "numbers": {...}}}``
    for ``threshold``, ``domain``, ``first``, ``last``, ``vote``, ``min_area``,
    ``hold_still``, ``window``, ``rate_window``, ``direction_bins`` and
    ``min_life``.  (:func:`look_domains` returns the same together with the
    facts it measured, and its result can be handed to
    :func:`analyze_domains` so that the work is not done twice.)
    """
    return look_domains(frames, threads=threads).recommended


# ====================================================================== #
# 8. following domains
# ====================================================================== #
def _label(mask_view):
    """8-connected pieces of a mask: ``(n, labels, area, cx, cy, touches)``;
    index 0 of the per-piece arrays is the background."""
    h, w = mask_view.shape
    n, lab, st, cen = cv2.connectedComponentsWithStats(
        np.ascontiguousarray(mask_view).view(np.uint8), connectivity=8, ltype=cv2.CV_32S)
    touch = ((st[:, cv2.CC_STAT_LEFT] <= 0) | (st[:, cv2.CC_STAT_TOP] <= 0)
             | (st[:, cv2.CC_STAT_LEFT] + st[:, cv2.CC_STAT_WIDTH] >= w)
             | (st[:, cv2.CC_STAT_TOP] + st[:, cv2.CC_STAT_HEIGHT] >= h))
    return n - 1, lab, st[:, cv2.CC_STAT_AREA].astype(np.int64), cen[:, 0], cen[:, 1], touch


def _overlap(lab_a, na, lab_b, nb):
    """Pairs ``(a, b)`` of pieces of two label pictures that share pixels."""
    if na == 0 or nb == 0:
        return np.zeros((0, 2), np.int64)
    idx = lab_a.astype(np.int64) * (nb + 1) + lab_b
    cnt = np.bincount(idx.ravel(), minlength=(na + 1) * (nb + 1)).reshape(na + 1, nb + 1)
    a, b = np.nonzero(cnt[1:, 1:])
    return np.column_stack([a + 1, b + 1])


def _follow(per_frame, first, min_life):
    """Link the pieces of consecutive frames into domains.

    per_frame : list of dicts with ``n``, ``area``, ``x``, ``y``, ``touch``
                (index 0 = background) and ``pairs`` (overlaps with the next
                frame, None for the last).

    A piece that overlaps one earlier domain continues it.  Pieces that overlap
    nothing start a new domain ("appeared", or "entered view" if it touches the
    border of the view).  When a piece overlaps several domains they have
    merged: the largest keeps its number, the others end ("merged into").  A
    domain that splits keeps its number for all its pieces, so a neck that
    flickers is counted once.  A domain none of whose pieces is found again has
    "vanished" (or "left view").  Domains seen in fewer than ``min_life``
    frames are dropped as flicker, with their events.

    Returns ``(ids, domains, events)``: per frame the domain number of every
    piece (0 = dropped), a dict per domain, and a list of events.
    """
    n_frames = len(per_frame)
    ids = []
    doms = {}
    events = []
    nxt_id = 1

    def new(k, piece, began):
        nonlocal nxt_id
        d = nxt_id
        nxt_id += 1
        doms[d] = dict(domain=d, first=k, last=k, began=began, ended="present at end", into=0)
        if began != "present at start":
            f = per_frame[k]
            events.append(dict(frame=k, event="appear" if began == "appeared" else "enter",
                               domain=d, into=0, x=float(f["x"][piece]), y=float(f["y"][piece]),
                               area=int(f["area"][piece])))
        return d

    f0 = per_frame[0]
    cur = np.zeros(f0["n"] + 1, np.int64)
    for a in range(1, f0["n"] + 1):
        cur[a] = new(0, a, "present at start")
    ids.append(cur)
    for k in range(n_frames - 1):
        fa, fb = per_frame[k], per_frame[k + 1]
        nb = fb["n"]
        nxt = np.zeros(nb + 1, np.int64)
        # area of every domain in frame k
        area_of = {}
        for a in range(1, fa["n"] + 1):
            area_of[cur[a]] = area_of.get(cur[a], 0) + int(fa["area"][a])
        preds = [set() for _ in range(nb + 1)]
        for a, b in fa["pairs"]:
            if cur[a]:
                preds[b].add(int(cur[a]))
        parent = {}

        def find(i):
            while parent.get(i, i) != i:
                parent[i] = parent.get(parent[i], parent[i])
                i = parent[i]
            return i

        for b in range(1, nb + 1):
            p = sorted(preds[b])
            for other in p[1:]:
                ra, rb = find(p[0]), find(other)
                if ra != rb:
                    # the larger domain (then the older) keeps its number
                    keep, lose = (ra, rb) if (area_of.get(ra, 0), -ra) >= (area_of.get(rb, 0), -rb) \
                        else (rb, ra)
                    parent[lose] = keep
                    area_of[keep] = area_of.get(keep, 0) + area_of.get(lose, 0)
        merged = {}
        for b in range(1, nb + 1):
            p = sorted(preds[b])
            if not p:
                nxt[b] = new(k + 1, b, "entered view" if fb["touch"][b] else "appeared")
                continue
            root = find(p[0])
            nxt[b] = root
            for d in p:
                if d != root and d not in merged:
                    merged[d] = (root, b)
        for d, (root, b) in merged.items():
            doms[d].update(last=k, ended="merged", into=root)
            events.append(dict(frame=k + 1, event="merge", domain=d, into=root,
                               x=float(fb["x"][b]), y=float(fb["y"][b]),
                               area=int(area_of.get(d, 0))))
        alive = set(int(v) for v in nxt[1:])
        for a in range(1, fa["n"] + 1):
            d = int(cur[a])
            if d and d not in alive and d not in merged and doms[d]["ended"] == "present at end":
                touch = any(fa["touch"][i] for i in range(1, fa["n"] + 1) if cur[i] == d)
                doms[d].update(last=k, ended="left view" if touch else "vanished")
                events.append(dict(frame=k + 1, event="leave" if touch else "vanish", domain=d,
                                   into=0, x=float(fa["x"][a]), y=float(fa["y"][a]),
                                   area=int(area_of.get(d, 0))))
        for d in alive:
            doms[d]["last"] = k + 1
        ids.append(nxt)
        cur = nxt
    # drop domains that lived too briefly to be more than flicker
    drop = set()
    for d, info in doms.items():
        life = info["last"] - info["first"] + 1
        if life < min_life and info["began"] != "present at start" \
                and info["ended"] != "present at end":
            drop.add(d)
    if drop:
        for d in drop:
            del doms[d]
        events = [e for e in events if e["domain"] not in drop]
        ids = [np.where(np.isin(v, list(drop)), 0, v) for v in ids]
        for info in doms.values():
            if info["into"] in drop:  # cannot happen for the larger partner, but be safe
                info["into"] = 0
    return ids, doms, events


# ====================================================================== #
# 9. the result
# ====================================================================== #
class DomainsResult:
    """Everything measured on a two-level movie (:func:`analyze_domains`).

    All frame numbers are indices into the movie that was passed in.  Lengths
    are in px, times in frames.

    Plain attributes
    ----------------
    ``settings``      dict of the values used (recommendations filled in)
    ``recommended``   ``{setting: {"value", "why", "numbers"}}`` for this movie
    ``changed``       names of the settings that differ from the recommendation
    ``report``        :func:`two_level_report` (levels, threshold, which level is the domain)
    ``n_frames``, ``shape``   T and (H, W) of the movie
    ``first``, ``last``       frames used (inclusive); ``range_why`` the reasons
    ``held_still``    True if the picture was held still
    ``shift``         (T, 2) picture position (x, y) relative to frame ``first``
                      (measured even when not held still)
    ``picture``       dict: ``px_per_frame`` (typical step), ``px_total`` (from
                      the first to the last used frame), ``path_px`` (length of
                      the path), ``text`` (the one-line read-out)
    ``common_view``   (x0, y0, x1, y1) in the coordinates of frame ``first``:
                      the part of the sample seen in EVERY used frame
                      (x0 <= x < x1).  Coverage, boundary length, counts and
                      followed domains refer to it.  None if the frames share
                      too little; then every frame uses its own view.
    ``line``          :func:`fit_line` of coverage against frame
    ``avrami``        :func:`fit_avrami` of coverage against frame
    ``direction``     :func:`direction_fit` of ``by_direction``
    ``by_direction_reliable``   False when the picture moves more than the
                      fronts and is not held still
    ``summary``       dict of headline numbers (see :func:`analyze_domains`)
    ``notes``         list of sentences a user should read
    ``timing``        seconds per stage

    Tables (pandas DataFrames)
    --------------------------
    ``frames`` - one row per frame of the movie:
        ``frame``; ``used`` (bool); ``coverage_raw`` (share of domain pixels as
        recorded, whole frame); ``coverage`` (cleaned, inside the common view;
        NaN for unused frames, as all that follow); ``boundary_px`` (boundary
        length inside the common view); ``n_domains`` (separate domains in the
        common view); ``area_rate_px2_per_frame`` (rate of change of domain
        area, straight-line fit over ``rate_window`` frames);
        ``front_speed_px_per_frame`` (= area rate / boundary length);
        ``fit_line``, ``fit_avrami`` (fitted coverage); ``shift_x_px``,
        ``shift_y_px`` (picture position), ``step_px`` (moved since the
        previous frame); ``n_appeared``, ``n_merged``, ``n_vanished`` (events in
        that frame); ``n_points`` (outline points), ``n_measured`` (those with a
        front speed); ``point_speed_px_per_frame`` (mean front speed of the
        measured points).
    ``fits`` - one row per fitted law ("line", "avrami", "avrami n=1", "n=2", "n=3"):
        ``law``; ``rate_per_frame`` and ``intercept`` (line only); ``k_per_frame``,
        ``n``, ``t0_frame`` (Avrami); ``half_time_frame`` (frame at which the
        fit reaches 50 %); ``rms`` (of coverage minus fit); ``note``.
    ``domains`` - one row per domain followed:
        ``domain`` (number, from 1); ``first_frame``, ``last_frame``,
        ``frames_seen``; ``began`` ("present at start", "appeared", "entered
        view"); ``ended`` ("present at end", "merged", "vanished", "left
        view"); ``merged_into`` (domain number, 0 if none); ``area_first_px2``,
        ``area_last_px2``, ``area_max_px2``; ``area_rate_px2_per_frame`` (slope
        of area against frame); ``x_px``, ``y_px`` (centre in its first frame,
        coordinates of that frame); ``touches_border`` (ever cut by the border
        of the view, so its area is a lower bound).
    ``domain_areas`` - one row per domain per frame:
        ``frame``; ``domain``; ``area_px2``; ``x_px``, ``y_px`` (centre, in the
        coordinates of that frame); ``n_pieces``; ``touches_border``.
    ``events`` - one row per event:
        ``frame``; ``event`` ("appear", "enter", "merge", "vanish", "leave");
        ``domain``; ``into`` (the domain it merged into, else 0); ``x_px``,
        ``y_px`` (where, in the coordinates of that frame); ``area_px2``.
    ``by_direction`` - one row per direction bin, see :func:`speed_by_direction`.

    Outlines
    --------
    ``edges``       list (one per frame of the movie) of
                    :class:`edgetrack.detect.FrameEdges` in the coordinates of
                    that frame; empty for unused frames.  Normals point outward
                    from the domain.
    ``vn``          list of (N,) arrays: front speed of every outline point in
                    px per frame over ``+-window`` frames, positive = the domain
                    advances; NaN = not measured (near the ends of the range,
                    where fronts meet, where a neighbouring frame does not
                    cover the point).
    ``seg_domain``  list of (S,) arrays: domain number of every outline segment
                    (0 = outside the common view or not followed).

    Methods: :meth:`mask`, :meth:`view_rect`, :meth:`points_table`, :meth:`tables`.
    """

    def __init__(self):
        self.settings = {}
        self.recommended = {}
        self.changed = []
        self.report = {}
        self.n_frames = 0
        self.shape = (0, 0)
        self.first = 0
        self.last = 0
        self.range_why = []
        self.held_still = False
        self.shift = np.zeros((0, 2))
        self.picture = {}
        self.common_view = None
        self.line = {}
        self.avrami = {}
        self.direction = {}
        self.by_direction_reliable = True
        self.summary = {}
        self.notes = []
        self.timing = {}
        self.frames = None
        self.fits = None
        self.domains = None
        self.domain_areas = None
        self.events = None
        self.by_direction = None
        self.edges = []
        self.vn = []
        self.seg_domain = []
        self._canvas = None
        self._packed = None

    def __repr__(self):
        return (f"<DomainsResult frames {self.first}-{self.last} of {self.n_frames}, "
                f"{self.shape[1]} x {self.shape[0]} px: {self.summary.get('text', '')}>")

    # ------------------------------------------------------------------ #
    def _clean(self, k):
        """Cleaned mask of used frame number ``k`` on the canvas."""
        Hc, Wc = self._canvas.shape
        return np.unpackbits(self._packed[k], count=Hc * Wc).reshape(Hc, Wc).view(bool)

    def mask(self, frame):
        """The cleaned mask of a frame (bool (H, W), True = domain), in the
        coordinates of that frame; None for a frame that was not used."""
        if not self.first <= frame <= self.last:
            return None
        c = self._canvas
        k = frame - c.first
        H, W = c.frame_shape
        ox, oy = int(round(c.off[k, 0])), int(round(c.off[k, 1]))
        m = self._clean(k)
        out = np.zeros((H, W), bool)
        h = min(H, c.shape[0] - oy)
        w = min(W, c.shape[1] - ox)
        out[:h, :w] = m[oy:oy + h, ox:ox + w]
        return out

    def view_rect(self, frame):
        """The common view in the coordinates of ``frame``: ``(x0, y0, x1, y1)``
        (floats; x0 <= x < x1).  This is the part of the frame the area-based
        results refer to."""
        c = self._canvas
        k = int(np.clip(frame, c.first, c.last)) - c.first
        y0, y1, x0, x1 = c.view_of(k)
        ox, oy = c.off[k]
        return (x0 - ox, y0 - oy, x1 - ox, y1 - oy)

    def points_table(self, frames=None, every=1):
        """One row per outline point: ``frame``, ``edge`` (segment in that
        frame), ``domain``, ``x_px``, ``y_px``, ``direction_deg`` (of the
        outward normal), ``speed_px_per_frame``.  ``frames`` limits the frames,
        ``every`` keeps every n-th point.  Large for a whole movie."""
        idx = range(self.first, self.last + 1) if frames is None else list(frames)
        parts = []
        for t in idx:
            e = self.edges[t]
            if e.n_points == 0:
                continue
            sl = slice(None, None, max(1, int(every)))
            parts.append(pd.DataFrame({
                "frame": t,
                "edge": e.seg[sl],
                "domain": self.seg_domain[t][e.seg[sl]],
                "x_px": e.xy[sl, 0],
                "y_px": e.xy[sl, 1],
                "direction_deg": _directions(e.normal[sl]).astype(np.float32),
                "speed_px_per_frame": self.vn[t][sl],
            }))
        if not parts:
            return pd.DataFrame(columns=["frame", "edge", "domain", "x_px", "y_px",
                                         "direction_deg", "speed_px_per_frame"])
        return pd.concat(parts, ignore_index=True)

    def tables(self):
        """The result tables by name (for saving as CSV)."""
        return {
            "domain_frames": self.frames,
            "domain_fits": self.fits,
            "domains": self.domains,
            "domain_areas": self.domain_areas,
            "domain_events": self.events,
            "front_speed_by_direction": self.by_direction,
        }


# ====================================================================== #
# 10. the whole analysis
# ====================================================================== #
def _chunk_job(k0, k1, soft, canvas, clean_of, opts):
    """Outlines, front speeds and labelled pieces of the used frames
    ``k0 .. k1 - 1`` (plus the pieces of frame ``k1`` for the link across)."""
    n = canvas.n
    H, W = canvas.frame_shape
    out = []
    prev = None
    spent = dict(outline=0.0, speed=0.0, pieces=0.0)
    for k in range(k0, min(k1 + 1, n)):
        t0 = time.perf_counter()
        m = clean_of(k)
        vy0, vy1, vx0, vx1 = canvas.view_of(k)
        if canvas.common:
            cy0, cy1, cx0, cx1 = vy0, vy1, vx0, vx1
        else:
            cy0, cy1, cx0, cx1 = 0, canvas.shape[0], 0, canvas.shape[1]
        nlab, lab, area, cx, cy, touch = _label(m[cy0:cy1, cx0:cx1])
        if not canvas.common:  # the border that counts is that of the frame's own view
            st_touch = np.zeros(nlab + 1, bool)
            if nlab:
                ys, xs = np.nonzero(lab)
                edge = (ys <= vy0) | (ys >= vy1 - 1) | (xs <= vx0) | (xs >= vx1 - 1)
                st_touch[np.unique(lab[ys[edge], xs[edge]])] = True
            touch = st_touch
        if prev is not None:
            out[-1]["pairs"] = _overlap(prev[1], prev[0], lab, nlab)
        spent["pieces"] += time.perf_counter() - t0
        if k == k1:
            break
        t0 = time.perf_counter()
        y0, y1, x0, x1 = canvas.rects[k]
        xy, nrm, start, count, closed, step = _outline_arrays(
            m[y0:y1, x0:x1], opts["spacing"], opts["smooth"])
        xy = xy + (x0, y0)  # canvas coordinates
        spent["outline"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        w = opts["window"]
        w_eff = min(w, k, n - 1 - k)
        if w_eff >= max(1, (w + 1) // 2):
            v_raw = _front_speed(soft, canvas.rects, k, xy, nrm, w_eff, opts["reach"])
            v = _smooth_along(v_raw, start, count, opts["m_along"])
            # for the typical (median) speed: over a stretch of front longer than
            # the pixel stairs, whose rows jump at different times
            v_typ = _smooth_along(v_raw, start, count, max(opts["m_along"], opts["m_typical"]))
        else:
            v = np.full(len(xy), np.nan)
            v_typ = v_raw = v
        spent["speed"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        seg = np.repeat(np.arange(len(count)), count)
        inview = ((xy[:, 0] >= vx0 - 0.5) & (xy[:, 0] <= vx1 - 0.5)
                  & (xy[:, 1] >= vy0 - 0.5) & (xy[:, 1] <= vy1 - 0.5)) if len(xy) else np.zeros(0, bool)
        length = float(step[seg][inview].sum()) if len(xy) else 0.0
        # which piece does every segment bound: look just inside its middle point
        seg_piece = np.zeros(len(count), np.int64)
        if len(count) and nlab:
            mid = start + count // 2
            for back in (1.5, 0.75, 2.5):
                px = np.rint(xy[mid, 0] - back * nrm[mid, 0]).astype(int) - cx0
                py = np.rint(xy[mid, 1] - back * nrm[mid, 1]).astype(int) - cy0
                ok = (px >= 0) & (px < cx1 - cx0) & (py >= 0) & (py < cy1 - cy0) & (seg_piece == 0)
                seg_piece[ok] = lab[py[ok], px[ok]]
        ox, oy = canvas.off[k]
        fe = _frame_edges(xy - (ox, oy), nrm, start, count, closed, (H, W),
                          opts["contrast"], opts["smooth"])
        vv = v[inview] if len(v) else v
        out.append(dict(
            k=k, edges=fe, vn=v.astype(np.float32), vn_typical=v_typ.astype(np.float32),
            vn_raw=v_raw.astype(np.float32),
            seg_piece=seg_piece,
            coverage=float(m[vy0:vy1, vx0:vx1].mean()), boundary=length,
            n=nlab, area=area, x=cx + cx0 - ox, y=cy + cy0 - oy, touch=touch, pairs=None,
            n_points=int(len(xy)), n_measured=int(np.isfinite(v).sum()),
            point_speed=float(np.nanmean(vv)) if np.isfinite(vv).any() else np.nan,
        ))
        prev = (nlab, lab)
        spent["pieces"] += time.perf_counter() - t0
    return out, spent


def _fastest_share(v, top_share=0.05, min_points=200):
    """Share of the advance made by the fastest ``top_share`` of the points.

    Only advancing points count (``sum of the positive speeds of the fastest
    points / sum of all positive speeds``), so the share stays between 0 and
    1 when some points retreat; a denominator with negative speeds in it shrinks
    towards 0 and the "share" grows without bound.  NaN with fewer than
    ``min_points`` measured points, nothing advancing, or when the retreat
    (sum of the negative speeds) is more than half the advance: then the
    boundary does not grow as a whole and the question has no answer.
    """
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < min_points:
        return np.nan
    pos = v[v > 0]
    adv = float(pos.sum())
    if not adv > 0 or float(-v[v < 0].sum()) > 0.5 * adv:
        return np.nan
    n_top = max(1, int(round(top_share * len(v))))
    top = np.partition(v, len(v) - n_top)[len(v) - n_top:]
    return float(np.clip(top[top > 0].sum() / adv, 0.0, 1.0))


def analyze_domains(frames, settings=None, progress=None, look=None):
    """Measure a two-level movie of growing domains.

    frames    array (T, H, W), any numeric type (two grey levels)
    settings  None, a dict or a :class:`DomainSettings`; whatever is left out
              (or None / "auto") follows the recommendation for this movie
    progress  optional ``progress(stage, fraction)``: a stage in plain words
              and the overall fraction done (0..1).  An exception raised by it
              stops the run.
    look      a :class:`DomainsLook` of the same movie (:func:`look_domains`),
              to save measuring the picture movement again

    Returns a :class:`DomainsResult`; its docstring lists every attribute and
    every table with its columns.  ``result.summary`` holds:

    ``text``                       one sentence
    ``frames_used``, ``first``, ``last``
    ``coverage_first``, ``coverage_last``
    ``rate_per_frame``, ``rate_se``        straight-line rate of coverage
    ``line_rms``, ``avrami_rms``           residuals of the two fits
    ``avrami_n``, ``avrami_k``, ``avrami_t0``, ``avrami_half_time``
    ``front_speed``                mean front speed, px per frame (all the area
                                   gained / all the boundary-frames)
    ``front_speed_median``, ``front_speed_spread``   median and half the 16-84 %
                                   range of the per-frame values
    ``front_speed_points``         mean of the per-point front speeds (a check
                                   on the same number by another route)
    ``boundary_first_px``, ``boundary_last_px``, ``boundary_max_px``
    ``domains_first``, ``domains_last``, ``domains_max``
    ``n_appeared``, ``n_entered``, ``n_merged``, ``n_vanished``, ``n_left``
    ``picture_px_per_frame``, ``picture_px_total``, ``held_still``
    ``by_direction_reliable``, and from :func:`direction_fit` ``fast_axis_deg``,
    ``speed_fast``, ``speed_slow``, ``one_sided``, ``one_sided_deg``,
    ``fastest_deg``, ``slowest_deg``
    ``growth_by_fastest_5pct``     share of the growth made by the fastest 5 % of the
                                   outline points: about 0.1 for even growth, 0.5 or
                                   more when the fronts advance in bursts.  Between 0
                                   and 1 (only advancing points count, see
                                   :func:`_fastest_share`); NaN when the speeds of
                                   single points are not reliable (picture not held
                                   still) or most of the boundary retreats
    ``seconds``
    """
    t_begin = time.time()
    timing = {}
    st = DomainSettings.of(settings).validate()
    frames = np.asarray(frames)
    if frames.ndim != 3 or frames.shape[0] < 3:
        raise ValueError("frames must have shape (T, H, W) with at least 3 frames")
    T, H, W = frames.shape

    def say(stage, frac):
        if progress:
            progress(stage, float(frac))

    # ---------------------------------------------------------- first look
    t0 = time.time()
    reuse = look is not None and look.coverage_raw.shape[0] == T and (
        st.threshold is None or abs(st.threshold - look.report["threshold_used"]) < 1e-9
    ) and (st.domain is None or st.domain == look.report["domain_used"])
    if not reuse:
        look = look_domains(
            frames, st.threshold, st.domain, st.threads, keep_masks=True,
            progress=lambda s, f: say(s, 0.25 * f))
    rec = look.recommended
    use = asdict(st)
    use.pop("_AUTO", None)
    changed = []
    for name in DomainSettings._AUTO:
        if use[name] is None:
            use[name] = rec[name]["value"]
        elif use[name] != rec[name]["value"]:
            changed.append(name)
    masks = look.masks
    rep = look.report
    if masks is None:
        masks, rep = to_masks(frames, use["threshold"], use["domain"], report=look.report)
    if not reuse:
        look.masks = None  # the look may be kept by the caller; do not pin the masks
    timing["first look"] = time.time() - t0
    first, last = int(use["first"]), int(use["last"])
    first = max(0, min(first, T - 1))
    last = max(0, min(last, T - 1))
    if last - first < 2:
        raise ValueError(f"Need at least 3 frames to use; got frames {first} to {last}.")
    n = last - first + 1
    hold = use["hold_still"] == "automatic"
    half = (int(use["vote"]) - 1) // 2
    # a vote over much of the movie mixes early and late frames and distorts the
    # coverage (vote 121 on 60 frames halves the rate): at most about a quarter
    max_half = max(0, (n // 4 - 1) // 2)
    vote_asked = 2 * half + 1
    half = min(half, max_half)
    vote_capped = 2 * half + 1 < vote_asked
    window = int(min(use["window"], max(1, (n - 1) // 2)))
    rate_window = int(min(use["rate_window"], n if n % 2 else n - 1)) | 1
    use.update(first=first, last=last, vote=2 * half + 1, window=window, rate_window=rate_window)
    v_typ = float(look.facts.get("front_speed_px_per_frame", 0.0))
    reach = float(min(24.0, max(12.0, 5.0 * v_typ * (window + 1))))
    opts = dict(
        spacing=st.spacing, smooth=st.smooth, window=window, reach=reach,
        m_along=int(round(st.smooth_along / st.spacing / 2.0)),
        m_typical=max(1, int(round(_TYPICAL_ALONG_PX / st.spacing / 2.0))),
        contrast=abs(float(rep["high"] - rep["low"])) or 1.0,
    )

    shift = np.asarray(look.shift, float) - np.asarray(look.shift[first], float)
    canvas = _make_canvas(shift if hold else np.zeros((T, 2)), first, last, (H, W))
    Hc, Wc = canvas.shape
    with _one_cv_thread(), ThreadPoolExecutor(st.threads) as pool:
        # ------------------------------------------------ still picture
        t0 = time.time()
        say("Holding the picture still" if hold else "Preparing the frames", 0.25)
        soft = _register(masks, canvas, pool)
        del masks
        timing["hold still"] = time.time() - t0
        # ------------------------------------------------ flicker, specks
        t0 = time.time()
        say("Removing flicker and specks", 0.30)
        min_area = int(use["min_area"])
        packed = np.zeros((n, (Hc * Wc + 7) // 8), np.uint8)

        def clean_one(k):
            packed[k] = np.packbits(_clean_frame(soft, canvas, k, half, min_area))

        done = 0
        for _ in pool.map(clean_one, range(n)):
            done += 1
            if done % 32 == 0:
                say("Removing flicker and specks", 0.30 + 0.10 * done / n)
        timing["flicker and specks"] = time.time() - t0

        def clean_of(k):
            return np.unpackbits(packed[k], count=Hc * Wc).reshape(Hc, Wc).view(bool)

        # ------------------------------------------------ outlines, speeds, pieces
        t0 = time.time()
        say("Outlining the domains and timing the fronts", 0.40)
        size = max(4, min(16, -(-n // (4 * st.threads))))
        jobs = [pool.submit(_chunk_job, k0, min(n, k0 + size), soft, canvas, clean_of, opts)
                for k0 in range(0, n, size)]
        per = [None] * n
        spent = dict(outline=0.0, speed=0.0, pieces=0.0)
        try:
            for i, job in enumerate(jobs):
                recs, sp = job.result()
                for r in recs:
                    per[r["k"]] = r
                for key in spent:
                    spent[key] += sp[key]
                say("Outlining the domains and timing the fronts",
                    0.40 + 0.45 * (i + 1) / len(jobs))
        except BaseException:  # stopped by the user: do not finish the queue first
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        timing["outlines, front speeds, pieces"] = time.time() - t0
        timing["  of which (summed over threads): outlines"] = spent["outline"]
        timing["  front speeds"] = spent["speed"]
        timing["  pieces and bookkeeping"] = spent["pieces"]
    del soft

    # ---------------------------------------------------------- follow domains
    t0 = time.time()
    say("Following the domains", 0.86)
    min_life = int(max(1, min(use["min_life"], n)))
    ids, doms, events = _follow(per, first, min_life)
    timing["following domains"] = time.time() - t0

    # ---------------------------------------------------------- tables
    t0 = time.time()
    say("Fitting and making the tables", 0.92)
    res = DomainsResult()
    res.settings = use
    res.recommended = rec
    res.changed = changed
    res.report = rep
    res.n_frames, res.shape = int(T), (int(H), int(W))
    res.first, res.last = first, last
    res.range_why = list(look.range_why)
    res.held_still = hold
    res.shift = shift
    res._canvas = canvas
    res._packed = packed
    ox, oy = canvas.origin
    if canvas.common:
        y0, y1, x0, x1 = canvas.view
        res.common_view = (x0 - ox, y0 - oy, x1 - ox, y1 - oy)
        view_area = float((y1 - y0) * (x1 - x0))
    else:
        res.common_view = None
        view_area = float(np.mean([(r[1] - r[0]) * (r[3] - r[2]) for r in canvas.rects]))
    empty = _empty_edges((H, W))
    res.edges = [empty] * T
    res.vn = [np.zeros(0, np.float32)] * T
    res.seg_domain = [np.zeros(0, np.int64)] * T
    for k, r in enumerate(per):
        res.edges[first + k] = r["edges"]
        res.vn[first + k] = r["vn"]
        res.seg_domain[first + k] = ids[k][r["seg_piece"]]

    tt = np.arange(first, last + 1)
    cov = np.array([r["coverage"] for r in per])
    blen = np.array([r["boundary"] for r in per])
    ndom = np.array([r["n"] for r in per])
    rate = _local_rate(cov, rate_window) * view_area  # px^2 per frame
    bl_s = _running_mean(blen, rate_window)
    with np.errstate(divide="ignore", invalid="ignore"):
        vfront = np.where(bl_s > 0, rate / bl_s, np.nan)
    line = fit_line(tt, cov)
    av = fit_avrami(tt, cov, n=st.avrami_n, t0=st.avrami_t0)
    res.line, res.avrami = line, av

    def full(values, fill=np.nan, dtype=float):
        out = np.full(T, fill, dtype)
        out[first:last + 1] = values
        return out

    ev_frames = pd.DataFrame(events) if events else pd.DataFrame(
        columns=["frame", "event", "domain", "into", "x", "y", "area"])

    def per_frame_count(kind):
        c = np.zeros(T, np.int64)
        if len(ev_frames):
            f = ev_frames.loc[ev_frames["event"] == kind, "frame"].to_numpy() + first
            np.add.at(c, f, 1)
        return c

    step = np.concatenate([[0.0], np.hypot(*np.diff(shift, axis=0).T)])
    res.frames = pd.DataFrame({
        "frame": np.arange(T),
        "used": (np.arange(T) >= first) & (np.arange(T) <= last),
        "coverage_raw": look.coverage_raw,
        "coverage": full(cov),
        "boundary_px": full(blen),
        "n_domains": full(ndom, -1, np.int64),
        "area_rate_px2_per_frame": full(rate),
        "front_speed_px_per_frame": full(vfront),
        "fit_line": full(line["a"] + line["b"] * tt),
        "fit_avrami": full(avrami(tt, av["k"], av["n"], av["t0"])),
        "shift_x_px": shift[:, 0],
        "shift_y_px": shift[:, 1],
        "step_px": step,
        "n_appeared": per_frame_count("appear"),
        "n_merged": per_frame_count("merge"),
        "n_vanished": per_frame_count("vanish"),
        "n_points": full([r["n_points"] for r in per], 0, np.int64),
        "n_measured": full([r["n_measured"] for r in per], 0, np.int64),
        "point_speed_px_per_frame": full([r["point_speed"] for r in per]),
    })

    rows = [dict(law="line", rate_per_frame=line["b"], intercept=line["a"], k_per_frame=np.nan,
                 n=np.nan, t0_frame=np.nan, half_time_frame=line["half_time"], rms=line["rms"],
                 note="coverage = intercept + rate x frame")]
    rows.append(dict(law="avrami", rate_per_frame=np.nan, intercept=np.nan, k_per_frame=av["k"],
                     n=av["n"], t0_frame=av["t0"], half_time_frame=av["half_time"],
                     rms=av["rms"], note=av["note"]))
    for nn in (1.0, 2.0, 3.0):
        f = fit_avrami(tt, cov, n=nn, t0=st.avrami_t0, scan=False)
        rows.append(dict(law=f"avrami n={nn:g}", rate_per_frame=np.nan, intercept=np.nan,
                         k_per_frame=f["k"], n=f["n"], t0_frame=f["t0"],
                         half_time_frame=f["half_time"], rms=f["rms"], note="exponent held"))
    res.fits = pd.DataFrame(rows)

    # domains and their areas
    da = []
    for k, r in enumerate(per):
        idk = ids[k]
        if r["n"] == 0:
            continue
        d = idk[1:]
        okp = d > 0
        if not okp.any():
            continue
        a = r["area"][1:][okp].astype(float)
        frame_df = pd.DataFrame({"domain": d[okp], "area": a, "ax": a * r["x"][1:][okp],
                                 "ay": a * r["y"][1:][okp], "touch": r["touch"][1:][okp], "n": 1})
        g = frame_df.groupby("domain", sort=True).agg(
            area=("area", "sum"), ax=("ax", "sum"), ay=("ay", "sum"),
            touch=("touch", "any"), n=("n", "sum"))
        da.append(pd.DataFrame({
            "frame": first + k, "domain": g.index.to_numpy(),
            "area_px2": g["area"].to_numpy().astype(np.int64),
            "x_px": (g["ax"] / g["area"]).to_numpy(), "y_px": (g["ay"] / g["area"]).to_numpy(),
            "n_pieces": g["n"].to_numpy(), "touches_border": g["touch"].to_numpy(),
        }))
    res.domain_areas = pd.concat(da, ignore_index=True) if da else pd.DataFrame(
        columns=["frame", "domain", "area_px2", "x_px", "y_px", "n_pieces", "touches_border"])
    drows = []
    if len(res.domain_areas):
        for d, g in res.domain_areas.groupby("domain", sort=True):
            info = doms[int(d)]
            f = g["frame"].to_numpy()
            a = g["area_px2"].to_numpy().astype(float)
            slope = float(np.polyfit(f, a, 1)[0]) if len(f) >= 3 else np.nan
            drows.append(dict(
                domain=int(d), first_frame=int(f[0]), last_frame=int(f[-1]),
                frames_seen=int(len(f)), began=info["began"], ended=info["ended"],
                merged_into=int(info["into"]), area_first_px2=int(a[0]), area_last_px2=int(a[-1]),
                area_max_px2=int(a.max()), area_rate_px2_per_frame=slope,
                x_px=float(g["x_px"].iloc[0]), y_px=float(g["y_px"].iloc[0]),
                touches_border=bool(g["touches_border"].any()),
            ))
    res.domains = pd.DataFrame(drows, columns=[
        "domain", "first_frame", "last_frame", "frames_seen", "began", "ended", "merged_into",
        "area_first_px2", "area_last_px2", "area_max_px2", "area_rate_px2_per_frame",
        "x_px", "y_px", "touches_border"])
    if len(ev_frames):
        res.events = pd.DataFrame({
            "frame": ev_frames["frame"].to_numpy() + first, "event": ev_frames["event"],
            "domain": ev_frames["domain"], "into": ev_frames["into"],
            "x_px": ev_frames["x"], "y_px": ev_frames["y"], "area_px2": ev_frames["area"],
        }).sort_values(["frame", "domain"], ignore_index=True)
    else:
        res.events = pd.DataFrame(columns=["frame", "event", "domain", "into", "x_px", "y_px",
                                           "area_px2"])
    timing["tables and fits"] = time.time() - t0

    # ---------------------------------------------------------- by direction
    t0 = time.time()
    say("Front speed by direction", 0.96)
    vn_typ = [np.zeros(0, np.float32)] * T
    vn_raw = [np.zeros(0, np.float32)] * T  # means by direction: speeds not smoothed along the front, whose
    for k, r in enumerate(per):              # smoothing mixes directions on small curved domains and flattens
        vn_typ[first + k] = r["vn_typical"]  # the polar plot (fast fronts read 13 % low on 10 px domains)
        vn_raw[first + k] = r["vn_raw"]
    res.by_direction = speed_by_direction(res.edges, vn_raw, bins=int(use["direction_bins"]),
                                          vn_typical=vn_typ,
                                          block=2 * window + 1)
    res.direction = direction_fit(res.by_direction)
    timing["speed by direction"] = time.time() - t0

    # ---------------------------------------------------------- summary
    move, total, path_len = _picture_numbers(shift, first, last)
    res.picture = dict(px_per_frame=move, px_total=total, path_px=path_len,
                       text=_picture_text(move, total))
    gained = float((cov[-1] - cov[0]) * view_area)
    v_mean = gained / float(blen[:-1].sum() + 0.5 * (blen[-1] - blen[0])) if blen.sum() > 0 else np.nan
    vf = vfront[np.isfinite(vfront)]
    v_med = float(np.median(vf)) if len(vf) else np.nan
    v_spread = float(0.5 * (np.percentile(vf, 84) - np.percentile(vf, 16))) if len(vf) else np.nan
    ps = np.array([r["point_speed"] for r in per])
    pw = np.array([r["n_measured"] for r in per], float)
    okp = np.isfinite(ps) & (pw > 0)
    v_pts = float((ps[okp] * pw[okp]).sum() / pw[okp].sum()) if okp.any() else np.nan
    allv = np.concatenate([r["vn"][np.isfinite(r["vn"])] for r in per])
    reliable = bool(hold or move <= max(abs(v_med) if np.isfinite(v_med) else 0.0, 0.02))
    res.by_direction_reliable = reliable
    burst = _fastest_share(allv) if reliable else np.nan
    notes = []
    if not rep.get("is_two_level", True):
        sep = rep.get("separation")
        why = (f"the gap between its two main grey levels is only {sep:.1f} times the spread within them"
               if sep is not None and sep < 6.0 else
               f"{100 * rep.get('mid_fraction', 0.0):.0f} % of its pixels lie between its two main grey levels")
        notes.append(
            f"This is not a two-level movie: {why}. The outlines follow a threshold laid through a grey "
            "picture. Check the image type.")
    # does the coverage change at all?  (beyond its scatter about the line, and by at least 1 % of the view)
    grows = bool(np.isfinite(line["b"]) and abs(line["b"]) * max(last - first, 1)
                 > max(3.0 * (line["rms"] if np.isfinite(line["rms"]) else 0.0), 0.01))
    if not grows:
        notes.append(
            f"The coverage hardly changes ({_pct(float(cov[0]))} to {_pct(float(cov[-1]))}): there is no growth "
            "to describe, and front speeds are those of the boundaries' noise.")
    if not reliable:
        notes.append(
            f"The picture moves {_num(move)} px per frame, more than the fronts "
            f"({_num(v_med)} px per frame), and it is not held still: front speeds of "
            "single points and by direction mostly show the movement of the picture. "
            "Set 'Hold the picture still' to Automatic.")
    if hold:
        notes.append(
            "The picture is held still using the domains themselves, assuming that most of the "
            "boundary facing one way advances as fast as most of the boundary facing the "
            "other way. Fast growth of part of the fronts to one side is measured; a slow "
            "creep of all fronts to one side cannot be told from movement of the picture.")
    if grows and np.isfinite(burst) and burst > 0.4:
        notes.append(
            f"The fronts advance in bursts: the fastest 5 % of the boundary makes "
            f"{100 * burst:.0f} % of the growth while most of it hardly moves. The mean "
            "speed is therefore much larger than the speed of a typical point (see the "
            "median in the table by direction).")
    dr = res.direction
    if grows and reliable and np.isfinite(dr["one_sided"]) and dr["one_sided"] > max(
            2.0 * dr["elongation"], 0.25 * abs(dr["mean"])):
        notes.append(
            f"Growth is one-sided: fronts facing about {dr['one_sided_deg']:.0f} degrees "
            "(counter-clockwise from right) advance faster than those facing the opposite way.")
    if not canvas.common:
        notes.append(
            "The picture moves so far that the frames share less than 15 % of their area: "
            "every frame is measured in its own view, and coverage changes also because "
            "domains move in and out of view.")
    if grows and av.get("n_at_limit"):
        notes.append("Avrami fit: " + av["note"])
    if vote_capped:
        notes.append(
            f"Flicker removal: a vote over {vote_asked} frames was asked for, but only "
            f"{n} frames are used; it was reduced to {2 * half + 1} frames (at most about a "
            "quarter of the frames), because a longer vote mixes early and late frames and "
            "distorts the coverage.")
    if changed:
        notes.append("Settings changed from the recommendation: " + ", ".join(changed) + ".")
    res.notes = notes
    counts = ev_frames["event"].value_counts().to_dict() if len(ev_frames) else {}
    seconds = time.time() - t_begin
    res.summary = dict(
        frames_used=int(n), first=first, last=last,
        coverage_first=float(cov[0]), coverage_last=float(cov[-1]),
        rate_per_frame=line["b"], rate_se=line["b_se"], line_rms=line["rms"],
        avrami_n=av["n"], avrami_k=av["k"], avrami_t0=av["t0"],
        avrami_half_time=av["half_time"], avrami_rms=av["rms"],
        front_speed=float(v_mean), front_speed_median=v_med, front_speed_spread=v_spread,
        front_speed_points=v_pts,
        boundary_first_px=float(blen[0]), boundary_last_px=float(blen[-1]),
        boundary_max_px=float(blen.max()),
        domains_first=int(ndom[0]), domains_last=int(ndom[-1]), domains_max=int(ndom.max()),
        n_appeared=int(counts.get("appear", 0)), n_entered=int(counts.get("enter", 0)),
        n_merged=int(counts.get("merge", 0)), n_vanished=int(counts.get("vanish", 0)),
        n_left=int(counts.get("leave", 0)),
        picture_px_per_frame=move, picture_px_total=total, held_still=bool(hold),
        by_direction_reliable=reliable,
        fast_axis_deg=res.direction["fast_axis_deg"], speed_fast=res.direction["speed_fast"],
        speed_slow=res.direction["speed_slow"], one_sided=res.direction["one_sided"],
        one_sided_deg=res.direction["one_sided_deg"],
        fastest_deg=res.direction["fastest_deg"], slowest_deg=res.direction["slowest_deg"],
        growth_by_fastest_5pct=burst,
        seconds=round(seconds, 2),
    )
    res.summary["text"] = (
        f"Coverage goes from {_pct(cov[0])} to {_pct(cov[-1])} in frames {first} to {last} "
        f"({_pct_rate(line['b'])}); the fronts advance {_num(v_med)} "
        f"± {_num(v_spread)} px per frame; {int(ndom[0])} domains become {int(ndom[-1])} "
        f"({int(counts.get('appear', 0))} appear, {int(counts.get('merge', 0))} merge)."
    )
    timing["total"] = seconds
    res.timing = {k: round(float(v), 2) for k, v in timing.items()}
    say("Done", 1.0)
    return res


def outline_frame(frames, frame, settings=None, look=None):
    """Outlines of ONE frame with the given settings, quickly (for a live
    preview while a setting is being changed).

    frames, settings   as for :func:`analyze_domains`
    frame              frame number
    look               a :class:`DomainsLook` of the movie; without it the
                       threshold comes from a small sample of frames and the
                       picture movement from the neighbouring frames alone
    Returns ``(edges, mask)``: a :class:`FrameEdges` and the cleaned mask, both
    in the coordinates of that frame.
    """
    st = DomainSettings.of(settings).validate()
    T = len(frames)
    H, W = np.asarray(frames[0]).shape
    rec = look.recommended if look is not None else {}

    def val(name, default):
        v = getattr(st, name)
        if v is not None:
            return v
        return rec[name]["value"] if name in rec else default

    rep = look.report if look is not None else two_level_report(frames, n_sample=8)
    thr = val("threshold", rep["threshold"])
    dom = val("domain", rep["domain"])
    half = (int(val("vote", 5)) - 1) // 2
    j0, j1 = max(0, frame - half), min(T - 1, frame + half)
    stack = np.stack([np.asarray(frames[j]) for j in range(j0, j1 + 1)])
    masks = np.less(stack, thr) if dom == "dark" else np.greater_equal(stack, thr)
    shift = np.zeros((j1 - j0 + 1, 2))
    if val("hold_still", "automatic") == "automatic" and j1 > j0:
        if look is not None:
            shift = np.asarray(look.shift[j0:j1 + 1], float)
        else:
            steps = [pair_shift(masks[i], masks[i + 1]) for i in range(len(masks) - 1)]
            shift = np.concatenate([[[0.0, 0.0]], np.cumsum(steps, axis=0)])
    canvas = _make_canvas(shift, 0, j1 - j0, (H, W))
    with ThreadPoolExecutor(1) as pool:
        soft = _register(masks, canvas, pool)
    k = frame - j0
    m = _clean_frame(soft, canvas, k, half, int(val("min_area", 4)))
    y0, y1, x0, x1 = canvas.rects[k]
    xy, nrm, start, count, closed, _ = _outline_arrays(m[y0:y1, x0:x1], st.spacing, st.smooth)
    ox, oy = canvas.off[k]
    fe = _frame_edges(xy + (x0 - ox, y0 - oy), nrm, start, count, closed, (H, W),
                      abs(float(rep["high"] - rep["low"])) or 1.0, st.smooth)
    out = np.zeros((H, W), bool)
    rx, ry = int(round(ox)), int(round(oy))
    h, w = min(H, canvas.shape[0] - ry), min(W, canvas.shape[1] - rx)
    out[:h, :w] = m[ry:ry + h, rx:rx + w]
    return fe, out
