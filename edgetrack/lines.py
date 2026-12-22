"""Step edges that appear as LINES (deflection, amplitude or error-signal images).

In such a movie a step is not a jump in brightness but a thin bright or dark
line on the grey of the terraces, and a step bunch is a wide bright or dark
band.  This module finds them in one frame and returns the same
:class:`edgetrack.detect.FrameEdges` the height detector returns, so that
``edgetrack.track.track_edges`` and everything after it work unchanged.

What is in here
---------------
Detector
    :func:`movie_thresholds`, :func:`movie_settings` (once per movie),
    :func:`detect_lines` (one frame), :func:`detect_movie` (all frames, in a
    thread pool).
What the settings and the first look are computed from
    :func:`estimate_scan_sign`, :func:`find_particles`, :func:`calm_frames`,
    :func:`usable_frames`,
    :func:`frame_parity_offset`, :func:`parity_vector`, :func:`particle_drift`,
    :func:`picture_speed`, :func:`line_width`.
Building blocks
    :func:`background`, :func:`line_field`, :func:`curvature_noise`.

Conventions (the same as the rest of EdgeTrack)
-----------------------------------------------
* Image coordinates, x to the right, y down.  Points are (x, y) in pixels.
* Every point of a line has a unit normal that points DOWNHILL.  For a line
  the downhill side follows from its polarity and one switch:

      scan_sign = +1   a BRIGHT line is a step that goes UP towards +x
                       (its downhill normal has n_x < 0); a DARK line goes
                       DOWN towards +x (n_x > 0).
      scan_sign = -1   the opposite (retrace image, or inverted signal).

* A normal velocity is positive when the line moves along its downhill
  normal: the step ADVANCES over the lower terrace.
* Per segment, attached to the FrameEdges as plain attributes:
  ``polarity`` (+1 bright, -1 dark) and ``kind`` (0 line, 1 lower edge of a
  band, 2 upper edge of a band).
* Per point: ``strength`` = curvature across the line (lines) or gradient
  (band edges), in grey levels per px^2 or per px; ``contrast`` = signed peak
  height above the background (grey levels); ``width`` = full width at half
  maximum of the line, or the width of the band (px); ``area`` (extra) = area
  under the line profile, grey levels x px.

Method: Steger's curvilinear-structure detector (C. Steger, IEEE PAMI 20, 113,
1998) with hysteresis; bands by morphological opening.  The curve tracing, gap
bridging and resampling are those of ``edgetrack.detect``.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

from . import detect as D
from .detect import FrameEdges
from .track import match

__all__ = [
    "KIND_LINE", "KIND_BAND_LOWER", "KIND_BAND_UPPER",
    "background", "line_field", "curvature_noise", "movie_thresholds", "movie_settings",
    "detect_lines", "detect_movie", "find_particles", "estimate_scan_sign", "calm_frames",
    "usable_frames",
    "frame_parity_offset", "parity_vector", "particle_drift", "picture_speed", "line_width",
]

KIND_LINE, KIND_BAND_LOWER, KIND_BAND_UPPER = 0, 1, 2

_K_LOW, _K_HIGH = 3.0, 6.0  # hysteresis thresholds in units of the curvature noise
# sensitivities tried by :func:`movie_settings` when no line is found; pure
# Gaussian noise gives no line (after ``min_length`` and the blob test) up to 2.5
_SENSITIVITY_LADDER = (1.25, 1.5, 2.0, 2.5)
_MAX_SENSITIVITY = 2.5


def _cv2():
    import cv2

    return cv2


# ====================================================================== #
# building blocks
# ====================================================================== #
def _kernels(sigma, truncate=4.0):
    """Sampled Gaussian and its first two derivatives, as correlation kernels."""
    r = max(int(truncate * float(sigma) + 0.5), 1)
    x = np.arange(-r, r + 1, dtype=np.float64)
    g = np.exp(-0.5 * (x / sigma) ** 2)
    g /= g.sum()
    g1 = x / sigma**2 * g
    g2 = (x**2 / sigma**4 - 1.0 / sigma**2) * g
    g2 -= g2.mean()  # a constant image has no curvature, whatever the truncation
    return g, g1, g2


def _sep(img, kx, ky):
    cv2 = _cv2()
    return cv2.sepFilter2D(img, cv2.CV_32F, kx, ky, borderType=cv2.BORDER_REPLICATE)


def _clean(img):
    """float32 copy of a frame with missing values replaced by the median."""
    img = np.asarray(img, np.float32)
    if img.ndim != 2:
        raise ValueError("a frame must be a 2-D array")
    bad = ~np.isfinite(img)
    if bad.any():
        img = img.copy()
        img[bad] = np.median(img[~bad]) if (~bad).any() else 0.0
    return img


def background(img, block=4, size=15):
    """Slowly varying background of a line image (the grey of the terraces).

    Median over ``block`` x ``block`` px cells, then a median filter over
    ``size`` x ``size`` cells (60 px for the defaults), interpolated back to
    the frame.  Lines cover a small share of any such window, so they do not
    enter.  Input: 2-D array.  Output: float32 array of the same shape, in
    the units of the image (accurate to 1/500 of the image's range).
    """
    cv2 = _cv2()
    img = np.asarray(img, np.float32)
    H, W = img.shape
    hb, wb = H // block, W // block
    if hb < 3 or wb < 3:
        return np.full((H, W), np.median(img), np.float32)
    k = block * block
    cells = img[: hb * block, : wb * block].reshape(hb, block, wb, block)
    cells = cells.transpose(0, 2, 1, 3).reshape(hb, wb, k)
    if k > 1:
        small = np.partition(cells, (k // 2 - 1, k // 2), axis=2)[:, :, k // 2 - 1: k // 2 + 1].mean(2)
    else:
        small = cells[:, :, 0]
    lo, hi = float(small.min()), float(small.max())
    if not hi > lo:
        return np.full((H, W), lo, np.float32)
    size = int(size) | 1
    if size >= 3:
        q = np.round((small - lo) * (255.0 / (hi - lo))).astype(np.uint8)
        q = cv2.medianBlur(q, size)
        small = cv2.blur(q.astype(np.float32), (3, 3), borderType=cv2.BORDER_REPLICATE)
        small = small * ((hi - lo) / 255.0) + lo
    return cv2.resize(np.ascontiguousarray(small, np.float32), (W, H), interpolation=cv2.INTER_LINEAR)


def line_field(img, sigma=1.5, bg=None):
    """Gaussian derivatives of a frame and the curvature across its lines.

    Returns a dict of float32 images of the frame's shape:
      L        image minus background, smoothed with ``sigma`` (grey levels)
      f1       image minus background, smoothed with 0.7 px (for widths)
      lam      principal curvature: the Hessian eigenvalue of largest magnitude,
               negative on a bright line, positive on a dark one (grey levels / px^2)
      lam2     the other eigenvalue (curvature along the line)
      Lx, Ly, Lxx, Lxy, Lyy   the derivatives themselves
      bg       the background that was subtracted
    and ``sigma``.  The direction across a line and the sub-pixel position of
    its centre are computed by :func:`detect_lines` where they are needed.
    """
    img = _clean(img)
    if bg is None:
        bg = background(img)
    g, g1, g2 = _kernels(sigma)
    L = _sep(img, g, g) - bg
    Lx, Ly = _sep(img, g1, g), _sep(img, g, g1)
    Lxx, Lxy, Lyy = _sep(img, g2, g), _sep(img, g1, g1), _sep(img, g, g2)
    half_tr = 0.5 * (Lxx + Lyy)
    root = np.sqrt(0.25 * (Lxx - Lyy) ** 2 + Lxy**2)
    pos = half_tr >= 0
    lam = np.where(pos, half_tr + root, half_tr - root)
    lam2 = np.where(pos, half_tr - root, half_tr + root)
    h = _kernels(0.7)[0]
    f1 = _sep(img, h, h) - bg
    return dict(L=L, f1=f1, lam=lam, lam2=lam2, Lx=Lx, Ly=Ly, Lxx=Lxx, Lxy=Lxy, Lyy=Lyy,
                bg=bg, sigma=float(sigma))


def curvature_noise(lam):
    """Noise level of the principal curvature, from the pixels with no line.

    The lower quartile of ``|lam|`` is hardly touched by lines; for Gaussian
    noise it is 0.3186 standard deviations.  Returns a float in the units of
    ``lam`` (grey levels / px^2).
    """
    a = np.abs(lam).ravel()
    if a.size == 0:
        return 0.0
    return float(np.partition(a, a.size // 4)[a.size // 4] / 0.3186)


def _sample_frames(frames, n_sample):
    n = len(frames)
    return [int(i) for i in np.unique(np.linspace(0, n - 1, min(int(n_sample), n)).astype(int))]


def movie_settings(frames, sigma=1.5, sensitivity=1.0, k_low=_K_LOW, k_high=_K_HIGH, n_sample=16):
    """Everything :func:`detect_lines` should hold fixed over a movie.

    ``frames``: sequence of 2-D images (the frames that will be analysed).
    ``sensitivity`` > 1 finds fainter lines, < 1 only strong ones (thresholds
    are divided by it).  Measured in ``n_sample`` evenly spaced frames, medians
    taken, so that lines and band edges do not flicker between frames.

    Returns a dict:
      low, high     hysteresis thresholds on the curvature (grey levels / px^2)
      noise         curvature noise the thresholds are multiples of
      band_level    level above the background at which a wide band begins
                    (half the typical line height, grey levels); None if no
                    line was found in the sample
      line_height   typical peak height of a line (grey levels)
      clarity       typical line curvature / noise (above ~6 lines are clear)
      sigma, sensitivity
      recommended_sensitivity   the sensitivity that finds the lines of this
                    movie with a margin (1.0 for clear lines; up to
                    ``_MAX_SENSITIVITY``); None if no line is found even there
      found_at_sensitivity      the lowest sensitivity of the ladder 1, 1.25,
                    1.5, 2, 2.5 at which lines were found in the sample (the
                    requested one if lines are found there); None if none
      sensitivity_why           one sentence for the user

    When no strong line is found at the requested sensitivity, higher ones are
    tried on a few of the sample frames (a full detection, so that noise, which
    breaks into pieces shorter than ``min_length``, does not count); then
    ``line_height``, ``band_level`` and ``clarity`` are measured at the
    sensitivity that finds lines, while ``low`` and ``high`` stay those of the
    requested one.  Lines of contrast 8 x the per-pixel noise need about 1.5;
    pure noise gives no line up to 2.5.
    """
    noise, top, height, strong_resp = [], [], [], []
    fields = []
    for i in _sample_frames(frames, n_sample):
        fld = line_field(frames[i], sigma)
        fields.append(fld)
        a = np.abs(fld["lam"])
        noise.append(curvature_noise(a))
        top.append(float(np.percentile(a[::2, ::2], 99.9)))
    nz, tp = float(np.median(noise)), float(np.median(top))
    s = max(float(sensitivity), 1e-3)
    # the second term only matters for noise-free pictures, where the noise is 0
    high = max(k_high * nz, 0.05 * tp) / s
    low = max(k_low * nz, 0.025 * tp) / s
    high = max(high, low * 1.0001)

    def strong_stats(hi):
        h, r = [], []
        for fld in fields:
            a = np.abs(fld["lam"])
            strong = (a > hi) & (np.abs(fld["lam2"]) <= 0.75 * a) & (fld["lam"] * fld["L"] < 0)
            if strong.any():
                h.append(float(np.median(np.abs(fld["f1"][strong]))))
                r.append(float(np.median(a[strong])))
        return h, r

    height, strong_resp = strong_stats(high)
    found = s if height else None
    if not height and fields and nz > 0:
        # nothing clears ``high``: try higher sensitivities with a full detection
        # of a few sample frames (noise alone gives no line up to 2.5)
        check = [fields[j] for j in np.unique(np.linspace(0, len(fields) - 1,
                                                         min(4, len(fields))).astype(int))]
        for s2 in _SENSITIVITY_LADDER:
            if s2 <= s:
                continue
            lo2 = max(k_low * nz, 0.025 * tp) / s2
            hi2 = max(max(k_high * nz, 0.05 * tp) / s2, lo2 * 1.0001)
            hits = sum(detect_lines(None, low=lo2, high=hi2, bands=False, field=fld).n_points > 0
                       for fld in check)
            if 2 * hits >= len(check):
                found = s2
                height, strong_resp = strong_stats(hi2)
                break
    line_height = float(np.median(height)) if height else None
    clarity = float(np.median(strong_resp) / nz) if strong_resp and nz > 0 else None
    if found is None:
        rec = None
        why = ("No line was found, even at sensitivity "
               f"{_MAX_SENSITIVITY:g}: the movie may hold no thin lines, or they are hidden in the noise.")
    else:
        # keep the strong threshold below the typical line with a 1.25 x margin
        need = 1.25 * k_high / clarity if clarity else 1.0
        rec = float(min(_MAX_SENSITIVITY, max(1.0, found, round(4.0 * need) / 4.0)))
        if found > s:
            why = (f"At sensitivity {s:g} no line stands out of the noise; at {found:g} lines are found, "
                   f"so {rec:g} is recommended.")
        elif rec > 1.0:
            why = (f"Typical lines stand only {clarity:.3g} times above the noise, close to the threshold; "
                   f"sensitivity {rec:g} keeps the fainter parts of them.")
        else:
            why = (f"Typical lines stand {clarity:.3g} times above the noise; the thresholds are "
                   f"{k_low:g} and {k_high:g} times.")
    return dict(low=float(low), high=float(high), noise=nz,
                band_level=0.5 * line_height if line_height else None,
                line_height=line_height,
                clarity=clarity,
                sigma=float(sigma), sensitivity=float(sensitivity),
                recommended_sensitivity=rec, found_at_sensitivity=found,
                sensitivity_why=why)


def movie_thresholds(frames, sigma=1.5, sensitivity=1.0, k_low=_K_LOW, k_high=_K_HIGH, n_sample=16):
    """One pair of hysteresis thresholds for a whole movie.

    ``frames``: sequence of 2-D images.  ``sensitivity`` as in
    ``edgetrack.detect.auto_thresholds``: thresholds are divided by it.
    Returns ``(low, high, noise)`` in curvature units (grey levels / px^2);
    ``low`` = ``k_low`` x noise / sensitivity, ``high`` likewise.  See
    :func:`movie_settings` for the same with the band level.
    """
    m = movie_settings(frames, sigma, sensitivity, k_low, k_high, n_sample)
    return m["low"], m["high"], m["noise"]


# ====================================================================== #
# detector
# ====================================================================== #
def _disc(radius):
    r = int(np.ceil(radius))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (xx * xx + yy * yy <= radius * radius + 1e-9).astype(np.uint8)


_BOX3 = np.ones((3, 3), np.uint8)


def _remap(img, x, y):
    """Bilinear samples of ``img`` at float coordinates (any shape)."""
    cv2 = _cv2()
    x = np.ascontiguousarray(x, np.float32)
    y = np.ascontiguousarray(y, np.float32)
    if x.size == 0:
        return np.zeros(x.shape, np.float32)
    shp = x.shape
    if x.ndim == 1:
        x, y = x[None, :], y[None, :]
    out = np.empty(x.shape, np.float32)
    for a in range(0, x.shape[1], 30000):  # remap is limited to 32767 columns
        out[:, a:a + 30000] = cv2.remap(img, x[:, a:a + 30000], y[:, a:a + 30000], cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_REPLICATE)
    return out.reshape(shp)


def _fill_holes(mask):
    """Holes of a uint8 0/1 mask filled (regions not connected to the border)."""
    cv2 = _cv2()
    H, W = mask.shape
    pad = np.zeros((H + 2, W + 2), np.uint8)
    pad[1:-1, 1:-1] = mask
    flood = np.zeros((H + 4, W + 4), np.uint8)
    cv2.floodFill(pad, flood, (0, 0), 2)
    return (pad[1:-1, 1:-1] != 2).astype(np.uint8)


def _fwhm(f1, xy, nrm, pol, reach=7.0, step=0.25):
    """Peak height, full width at half maximum and area of the profile across lines.

    ``pol`` is +1 / -1 per point.  All three are NaN-safe: where a half-maximum
    point is not found within ``reach`` px the width and the area are NaN.
    """
    n = len(xy)
    if n == 0:
        z = np.zeros(0, np.float32)
        return z, z, z
    offs = np.arange(-reach, reach + step / 2, step, dtype=np.float32)
    P = pol[:, None] * _remap(f1, xy[:, 0, None] + offs * nrm[:, 0, None],
                              xy[:, 1, None] + offs * nrm[:, 1, None])
    mid = len(offs) // 2
    w1 = int(round(1 / step))
    peak = P[:, mid - w1: mid + w1 + 1].max(1)
    half = 0.5 * peak
    below = P < half[:, None]
    rows = np.arange(n)

    def side(cols):
        b = below[:, cols]
        first = b.argmax(1)
        found = b[rows, first]
        j = cols[first]  # first sample below half
        k = j - np.sign(j - mid).astype(int)  # its neighbour towards the centre
        pj, pk = P[rows, j], P[rows, k]
        with np.errstate(divide="ignore", invalid="ignore"):
            frac = np.where(pk != pj, (pk - half) / (pk - pj), 0.0)
        pos = offs[k] + frac * (offs[j] - offs[k])
        return np.where(found & (peak > 0), pos, np.nan), np.where(found, j, -1)

    right, jr = side(np.arange(mid + 1, len(offs)))
    left, jl = side(np.arange(mid - 1, -1, -1))
    width = right - left
    col = np.arange(len(offs))[None, :]
    inside = (col > jl[:, None]) & (col < jr[:, None]) & (jl[:, None] >= 0) & (jr[:, None] >= 0)
    # 76.1 % of a Gaussian lies between its half-maximum points
    area = np.where(inside, np.maximum(P, 0), 0).sum(1) * step / 0.761
    area = np.where(np.isfinite(width), area, np.nan)
    return peak, width, area


def _band_width(f1, xy, nrm, pol, kind, level, reach=40.0, step=0.5):
    """Distance from a band edge to the opposite edge along the normal, and the plateau height."""
    n = len(xy)
    if n == 0:
        z = np.zeros(0, np.float32)
        return z, z
    inward = np.where(kind == KIND_BAND_LOWER, -1.0, 1.0)[:, None]  # the band lies uphill of its lower edge
    offs = np.arange(1.0, reach + step / 2, step, dtype=np.float32)
    P = pol[:, None] * _remap(f1, xy[:, 0, None] + inward * offs * nrm[:, 0, None],
                              xy[:, 1, None] + inward * offs * nrm[:, 1, None])
    out = P < level
    first = out.argmax(1)
    found = out[np.arange(n), first]
    plateau = np.where(out.cumsum(1) == 0, P, -np.inf).max(1)
    return np.where(found, offs[first], np.nan), np.where(np.isfinite(plateau), plateau, np.nan)


def _smooth_path(xy, sigma, closed):
    """Gaussian smoothing along a path ('nearest' ends, or wrapped for a ring)."""
    n = len(xy)
    if sigma <= 0 or n <= 4:
        return xy
    r = int(4.0 * sigma + 0.5)
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    idx = np.arange(-r, n + r)
    idx = idx % n if closed else np.clip(idx, 0, n - 1)
    out = np.empty((n, 2), np.float64)
    out[:, 0] = np.convolve(xy[idx, 0], k, "valid")
    out[:, 1] = np.convolve(xy[idx, 1], k, "valid")
    return out


def _resample(xy, closed, spacing, smooth, min_length):
    """Smooth a pixel path and sample it every ``spacing`` px.  None if too short."""
    if len(xy) < 3:
        return None
    d = np.diff(xy, axis=0)
    if np.hypot(d[:, 0], d[:, 1]).sum() + (2.0 if closed else 0.0) < min_length:
        return None  # smoothing only shortens a path
    xy = _smooth_path(xy, smooth, closed)
    pts = np.vstack([xy, xy[:1]]) if closed else xy
    d = np.diff(pts, axis=0)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(d[:, 0], d[:, 1]))])
    length = s[-1]
    if length < min_length or length <= 0:
        return None
    n = max(int(round(length / spacing)), 2)
    u = np.arange(n) * (length / n) if closed else np.linspace(0.0, length, n + 1)
    out = np.stack([np.interp(u, s, pts[:, 0]), np.interp(u, s, pts[:, 1])], 1)
    return out if len(out) >= 3 else None


def _empty(shape):
    z = np.zeros(0, np.float32)
    fe = FrameEdges(xy=np.zeros((0, 2), np.float32), normal=np.zeros((0, 2), np.float32),
                    strength=z, contrast=z.copy(), width=z.copy(), seg=np.zeros(0, np.int32),
                    start=np.zeros(0, np.int64), count=np.zeros(0, np.int64),
                    closed=np.zeros(0, bool), shape=tuple(shape))
    fe.area = z.copy()
    fe.polarity = np.zeros(0, np.int8)
    fe.kind = np.zeros(0, np.int8)
    return fe


def _pack(paths, fld, band_level, spacing, smooth, min_length):
    """Resample the traced paths, measure every point, build the FrameEdges."""
    shape = fld["L"].shape
    XY, NRM, COUNT, CLOSED, POL, KIND = [], [], [], [], [], []
    for xy, closed, pol, kind in paths:
        xy = _resample(xy, closed, spacing, smooth, min_length)
        if xy is None:
            continue
        t = D._tangent(xy, closed)
        XY.append(xy)
        NRM.append(np.stack([-t[:, 1], t[:, 0]], axis=1))
        COUNT.append(len(xy))
        CLOSED.append(closed)
        POL.append(pol)
        KIND.append(kind)
    if not XY:
        return _empty(shape)
    xy = np.concatenate(XY).astype(np.float32)
    nrm = np.concatenate(NRM).astype(np.float32)
    count = np.array(COUNT, np.int64)
    start = np.concatenate([[0], np.cumsum(count)[:-1]]).astype(np.int64)
    seg = np.repeat(np.arange(len(count), dtype=np.int32), count)
    pol_s, kind_s = np.array(POL, np.int8), np.array(KIND, np.int8)
    pol_p, kind_p = pol_s[seg].astype(np.float32), kind_s[seg]

    strength = np.empty(len(xy), np.float32)
    contrast = np.empty(len(xy), np.float32)
    width = np.empty(len(xy), np.float32)
    area = np.full(len(xy), np.nan, np.float32)
    ln = kind_p == KIND_LINE
    if ln.any():
        peak, w, a = _fwhm(fld["f1"], xy[ln], nrm[ln], pol_p[ln])
        strength[ln] = -pol_p[ln] * _remap(fld["lam"], xy[ln, 0], xy[ln, 1])
        contrast[ln], width[ln], area[ln] = pol_p[ln] * peak, w, a
    bd = ~ln
    if bd.any():
        w, plateau = _band_width(fld["f1"], xy[bd], nrm[bd], pol_p[bd], kind_p[bd], band_level)
        strength[bd] = np.hypot(_remap(fld["Lx"], xy[bd, 0], xy[bd, 1]), _remap(fld["Ly"], xy[bd, 0], xy[bd, 1]))
        contrast[bd], width[bd] = pol_p[bd] * plateau, w
    fe = FrameEdges(xy=xy, normal=nrm, strength=strength, contrast=contrast, width=width, seg=seg,
                    start=start, count=count, closed=np.array(CLOSED, bool), shape=tuple(shape))
    fe.area = area
    fe.polarity = pol_s
    fe.kind = kind_s
    return fe


def detect_lines(img, sigma=1.5, low=None, high=None, sensitivity=1.0, k_low=_K_LOW, k_high=_K_HIGH,
                 min_length=12.0, gap=4.0, spur=6, spacing=1.0, smooth=1.5, scan_sign=+1,
                 polarity="both", bands=True, band_width=7.0, band_level=None, band_min_area=None,
                 max_blob=0.75, shadow=3.0, shadow_reach=4, field=None, return_field=False):
    """Bright and dark lines of one frame, as a FrameEdges with downhill normals.

    Inputs
        ``img``         2-D array (any numeric type; missing values allowed).
        ``sigma``       smoothing scale (px); about half the line width.
        ``low, high``   hysteresis thresholds on the curvature (grey levels /
                        px^2).  For a movie pass the values of
                        :func:`movie_thresholds` so that all frames share them;
                        left at None they are ``k_low`` and ``k_high`` times
                        this frame's curvature noise, divided by ``sensitivity``.
        ``min_length``  shortest line kept (px); ``gap`` breaks bridged (px);
                        ``spur`` side branches pruned (px); ``spacing`` between
                        the points of a line (px); ``smooth`` along the line
                        (points).
        ``scan_sign``   +1: a bright line is a step up towards +x; -1: the
                        opposite.  It only decides which way the normals point.
        ``polarity``    "both", "bright" or "dark": which lines to look for.
        ``bands``       treat wide bands as two edges (see below).
    Output
        ``edgetrack.detect.FrameEdges``: points (x, y) in px every ``spacing``
        px along each line, unit normals pointing downhill, and per segment
        ``polarity`` (+1 bright, -1 dark) and ``kind`` (0 line, 1 lower edge of
        a band, 2 upper edge).  Also ``low``, ``high``, ``band_level``,
        ``sigma`` as attributes.  With ``return_field`` the
        :func:`line_field` dict is returned as well: ``(edges, field)``.

    Lines (Steger 1998)
        A pixel is on a line where the principal curvature exceeds ``low`` and
        the first derivative across the line vanishes within the pixel; the
        zero gives the sub-pixel centre.  Connected candidates are kept if
        their strongest pixel exceeds ``high``.
    Not a line
        * dots (particles): the curvature along the candidate must be below
          ``max_blob`` times the curvature across it;
        * overshoot beside a strong line of the other sign: the candidate must
          reach 1 / ``shadow`` of the strongest opposite-sign signal within
          ``shadow_reach`` px (0 switches the test off);
        * anything shorter than ``min_length`` px after bridging gaps.
    Bands (step bunches)
        Where the signal stays above ``band_level`` over more than
        ``band_width`` px a line has no centre.  Such regions are found by a
        morphological opening and reported as two curves, their lower and upper
        edge, at the level crossing; lines inside a band are dropped.
        ``band_level`` defaults to half the median peak height of the lines of
        this frame (for a movie pass :func:`movie_settings`' value).  Patches
        smaller than ``band_min_area`` px^2 (default 6 x ``band_width``^2) are
        not bands: there the lines are kept.
    """
    cv2 = _cv2()
    fld = field if field is not None else line_field(img, sigma)
    lam, lam2, L, f1 = fld["lam"], fld["lam2"], fld["L"], fld["f1"]
    H, W = L.shape
    if low is None or high is None:
        noise = curvature_noise(lam)
        s = max(float(sensitivity), 1e-3)
        low, high = k_low * noise / s, k_high * noise / s
    low, high = float(low), float(max(high, low))
    want = {"both": (+1, -1), "bright": (+1,), "dark": (-1,)}.get(polarity)
    if want is None:
        raise ValueError('polarity must be "both", "bright" or "dark"')
    scan_sign = 1 if scan_sign >= 0 else -1

    def done(fe, level):
        fe.low, fe.high, fe.sigma = low, high, fld["sigma"]
        fe.band_level = float(level) if level is not None and np.isfinite(level) else None
        return (fe, fld) if return_field else fe

    if not (high > 0 and np.isfinite(high)) or min(H, W) < 5:
        return done(_empty((H, W)), band_level)

    # ---- candidates: curvature above ``low`` and the centre of the line inside the pixel
    alam = np.abs(lam)
    idx = np.flatnonzero(alam.ravel() > low)
    lam_c = lam.ravel()[idx]
    Lxx_c, Lxy_c, Lyy_c = fld["Lxx"].ravel()[idx], fld["Lxy"].ravel()[idx], fld["Lyy"].ravel()[idx]
    # eigenvector of ``lam``: two equivalent forms, take the better conditioned one
    ax, ay = Lxy_c, lam_c - Lxx_c
    bx, by = lam_c - Lyy_c, Lxy_c
    use_b = (np.abs(bx) + np.abs(by)) > (np.abs(ax) + np.abs(ay))
    vx, vy = np.where(use_b, bx, ax), np.where(use_b, by, ay)
    nrm = np.hypot(vx, vy)
    flat = nrm < 1e-20
    nx = np.where(flat, 1.0, vx / np.where(flat, 1.0, nrm))
    ny = np.where(flat, 0.0, vy / np.where(flat, 1.0, nrm))
    t = -(fld["Lx"].ravel()[idx] * nx + fld["Ly"].ravel()[idx] * ny) / lam_c
    ok = (np.abs(t * nx) <= 0.55) & (np.abs(t * ny) <= 0.55)
    ok &= np.abs(lam2.ravel()[idx]) <= max_blob * np.abs(lam_c)
    pol_c = np.where(lam_c < 0, 1, -1)  # bright line: negative curvature
    L_c = L.ravel()[idx]
    ok &= pol_c * L_c > 0
    idx, nx, ny, t, pol_c, lam_c, L_c = idx[ok], nx[ok], ny[ok], t[ok], pol_c[ok], lam_c[ok], L_c[ok]
    # dense look-up tables for the traced pixels: sub-pixel offset and uphill direction
    t = np.clip(t, -1.0, 1.0)
    offx = np.zeros(H * W, np.float32)
    offy = np.zeros(H * W, np.float32)
    upx = np.zeros(H * W, np.float32)
    upy = np.zeros(H * W, np.float32)
    offx[idx], offy[idx] = t * nx, t * ny
    s = np.sign(nx) * pol_c * scan_sign  # uphill is the +x side of a bright line
    upx[idx], upy[idx] = nx * s, ny * s
    offx, offy, upx, upy = (a.reshape(H, W) for a in (offx, offy, upx, upy))

    # ---- bands
    band = {+1: None, -1: None}
    if bands and band_width and band_width > 0:
        if band_level is None:
            strong = np.abs(lam_c) > high
            band_level = 0.5 * float(np.median(np.abs(f1.ravel()[idx[strong]]))) if strong.any() else None
        if band_level is not None and band_level > 0:
            disc = _disc(0.5 * band_width)
            if band_min_area is None:
                band_min_area = 6.0 * band_width**2
            for pol in want:
                wide = cv2.morphologyEx((pol * f1 > band_level).astype(np.uint8), cv2.MORPH_OPEN, disc)
                if not wide.any():
                    continue
                n, lab, stats, _ = cv2.connectedComponentsWithStats(wide, connectivity=8)
                keep = stats[:, cv2.CC_STAT_AREA] >= band_min_area
                keep[0] = False
                if not keep.any():
                    continue
                wide = keep[lab].astype(np.uint8)
                # one solid region per band: close channels narrower than the band and fill
                # holes, so that dips between half-resolved steps of a bunch are not edges
                solid = cv2.morphologyEx(wide, cv2.MORPH_CLOSE, disc)
                band[pol] = _fill_holes(solid | wide)

    paths = []
    yc, xc = np.divmod(idx, W)
    for pol in want:
        sel = pol_c == pol
        keep_c = sel.copy()
        if shadow and shadow > 0 and sel.any():
            k = 2 * int(shadow_reach) + 1
            other = cv2.dilate(np.maximum(-pol * L, 0), np.ones((k, k), np.uint8))
            keep_c &= shadow * (pol * L_c) >= other.ravel()[idx]
        if band[pol] is not None:
            keep_c &= cv2.dilate(band[pol], _BOX3).ravel()[idx] == 0
        if keep_c.any():
            cand = np.zeros((H, W), np.uint8)
            cand[yc[keep_c], xc[keep_c]] = 1
            n, lab = cv2.connectedComponents(cand, connectivity=8)
            strong = keep_c & (np.abs(lam_c) > high)
            good = np.zeros(n, bool)
            good[lab[yc[strong], xc[strong]]] = True
            good[0] = False
            mask = good[lab]
            if mask.any():
                mask = D._prune_spurs(skeletonize(mask), spur)
                sub = []
                for pix, closed in D._trace(mask):
                    xi, yi = pix[:, 0].astype(int), pix[:, 1].astype(int)
                    xy = pix + np.stack([offx[yi, xi], offy[yi, xi]], axis=1)
                    uphill = np.stack([upx[yi, xi], upy[yi, xi]], axis=1)
                    if closed:
                        tt = np.roll(xy, -1, axis=0) - np.roll(xy, 1, axis=0)
                        if (np.stack([-tt[:, 1], tt[:, 0]], axis=1) * uphill).sum() > 0:
                            xy = xy[::-1].copy()
                    else:
                        xy = D._orient(xy, uphill)
                    sub.append((xy, closed))
                paths += [(xy, closed, pol, KIND_LINE) for xy, closed in D._bridge(sub, gap)]

        # ---- the two edges of every band of this polarity
        if band[pol] is not None:
            paths += _band_edges(fld, band[pol], pol, scan_sign, band_level, gap)

    fe = _pack(paths, fld, band_level, spacing, smooth, min_length)
    return done(fe, band_level)


def _band_edges(fld, solid, pol, scan_sign, level, gap):
    """Lower and upper edge of the bands of one polarity, at the level crossing."""
    from skimage.measure import find_contours

    cv2 = _cv2()
    f1, Lx, Ly = fld["f1"], fld["Lx"], fld["Ly"]
    H, W = f1.shape
    # the ribbon round the outline of the bands: only there are level crossings band edges
    k5 = np.ones((5, 5), np.uint8)
    near = (cv2.dilate(solid, k5) > 0) & (cv2.erode(solid, k5) == 0)
    ys, xs = np.nonzero(near)
    if len(ys) == 0:
        return []
    y0, y1 = max(int(ys.min()) - 3, 0), min(int(ys.max()) + 4, H)
    x0, x1 = max(int(xs.min()) - 3, 0), min(int(xs.max()) + 4, W)
    k9 = np.ones((9, 9), np.uint8)
    ribbon = (cv2.dilate(near[y0:y1, x0:x1].astype(np.uint8), k9) > 0)
    sub = {KIND_BAND_LOWER: [], KIND_BAND_UPPER: []}
    for c in find_contours(pol * f1[y0:y1, x0:x1], level, mask=ribbon):
        xy = c[:, ::-1] + (x0, y0)
        xi = np.clip(np.round(xy[:, 0]).astype(int), 0, W - 1)
        yi = np.clip(np.round(xy[:, 1]).astype(int), 0, H - 1)
        gx = pol * _remap(Lx, xy[:, 0], xy[:, 1])
        gy = pol * _remap(Ly, xy[:, 0], xy[:, 1])
        gn = np.hypot(gx, gy) + 1e-9
        out_x, out_y = -gx / gn, -gy / gn  # out of the band
        lower = (-pol * scan_sign * out_x) > 0  # out of the band = downhill
        border = (xy[:, 0] < 1.5) | (xy[:, 1] < 1.5) | (xy[:, 0] > W - 2.5) | (xy[:, 1] > H - 2.5)
        cls = np.where(near[yi, xi] & ~border, np.where(lower, KIND_BAND_LOWER, KIND_BAND_UPPER), -1)
        cut = np.flatnonzero(np.diff(cls) != 0) + 1
        for a, b in zip(np.concatenate([[0], cut]), np.concatenate([cut, [len(cls)]])):
            kd = int(cls[a])
            if kd < 0 or b - a < 4:
                continue
            sgn = 1.0 if kd == KIND_BAND_LOWER else -1.0  # downhill normal = +-outward
            uphill = -sgn * np.stack([out_x[a:b], out_y[a:b]], axis=1)
            sub[kd].append((D._orient(xy[a:b], uphill), False))
    out = []
    for kd, lst in sub.items():
        out += [(xy, closed, pol, kd) for xy, closed in D._bridge(lst, gap)]
    return out


def detect_movie(frames, settings=None, workers=2, progress=None, **kw):
    """Lines of every frame of a movie, with thresholds shared by all frames.

    ``frames``: sequence of 2-D images.  ``settings``: the dict of
    :func:`movie_settings` (computed here if None; ``sigma`` and
    ``sensitivity`` in ``kw`` are passed on to it).  ``kw``: any argument of
    :func:`detect_lines` (``min_length``, ``gap``, ``scan_sign``, ``polarity``,
    ``bands`` ...); ``low``, ``high`` and ``band_level`` given there override
    the settings.  ``workers``: threads (two is the fastest; the parts in Python share one
    interpreter).  ``progress(done, total)`` is called after every frame
    from the calling thread; if it raises, detection stops and the exception
    is passed on (that is how a caller cancels).

    Returns a list with one ``FrameEdges`` per frame.
    """
    n = len(frames)
    sigma = float(kw.pop("sigma", 1.5))
    if settings is None:
        settings = movie_settings(frames, sigma, kw.get("sensitivity", 1.0)) if n else {}
        found = settings.get("found_at_sensitivity")
        if ("sensitivity" not in kw and found is not None and found > settings["sensitivity"]
                and settings.get("recommended_sensitivity")):
            # nothing at the default sensitivity, lines at a higher one: use it
            # rather than return a movie without lines
            settings = movie_settings(frames, sigma, settings["recommended_sensitivity"])
    kw.pop("sensitivity", None)
    args = dict(sigma=settings.get("sigma", sigma), low=settings.get("low"), high=settings.get("high"),
                band_level=settings.get("band_level"))
    args.update(kw)

    def one(i):
        return detect_lines(frames[i], **args)

    out = [None] * n
    if workers and workers > 1 and n > 1:
        with ThreadPoolExecutor(max_workers=int(workers)) as pool:
            futures = [pool.submit(one, i) for i in range(n)]
            try:
                for i, f in enumerate(futures):
                    out[i] = f.result()
                    if progress:
                        progress(i + 1, n)
            except BaseException:
                for f in futures:
                    f.cancel()
                raise
    else:
        for i in range(n):
            out[i] = one(i)
            if progress:
                progress(i + 1, n)
    return out


# ====================================================================== #
# what the settings and the first look are computed from
# ====================================================================== #
def line_width(edges):
    """Typical full width at half maximum of the lines (px), median over frames.

    ``edges``: a FrameEdges or a list of them.  Returns ``(bright, dark)``;
    NaN where there is no line of that polarity.
    """
    if isinstance(edges, FrameEdges):
        edges = [edges]
    out = {+1: [], -1: []}
    for fe in edges:
        if not fe.n_points:
            continue
        pol = fe.polarity[fe.seg]
        ln = fe.kind[fe.seg] == KIND_LINE
        for p in (+1, -1):
            w = fe.width[ln & (pol == p)]
            w = w[np.isfinite(w)]
            if len(w):
                out[p].append(float(np.median(w)))
    return tuple(float(np.median(out[p])) if out[p] else float("nan") for p in (+1, -1))


def find_particles(img, sigma=1.2, k=6.0, min_height=None):
    """Small dots (particles) of a deflection image.

    A particle is a bright blob with a dark blob beside it along the fast-scan
    axis (the tip climbs it, then comes down).  ``k``: blob strength in units
    of the curvature noise; ``min_height``: smallest height above the
    background (grey levels; default 2.5 x the noise of the smoothed image).
    Returns ``(xy, side)``: positions (x, y) of the bright halves and, for
    each, where the dark half lies: +1 to the right, -1 to the left, 0 none
    within 7 px.
    """
    fld = line_field(img, sigma)
    lam, lam2, L = fld["lam"], fld["lam2"], fld["L"]
    if min_height is None:
        min_height = 2.5 * 1.4826 * float(np.median(np.abs(L - np.median(L))))
    blob = (lam < 0) & (lam2 < 0) & (np.abs(lam2) > 0.5 * np.abs(lam))
    score = np.where(blob, np.sqrt(np.abs(lam * lam2)), 0)
    thr = k * curvature_noise(lam)
    if not thr > 0:
        return np.zeros((0, 2)), np.zeros(0, int)
    pk = (score == ndi.maximum_filter(score, size=7)) & (score > thr)
    ys, xs = np.nonzero(pk)
    H, W = L.shape
    xy, side = [], []
    for x, y in zip(xs, ys):
        if x < 10 or y < 10 or x > W - 11 or y > H - 11 or L[y, x] < min_height:
            continue
        r = L[y - 1:y + 2, x + 2:x + 8].min()
        le = L[y - 1:y + 2, x - 7:x - 1].min()
        cut = -0.25 * L[y, x]
        xy.append((x, y))
        side.append(0 if min(r, le) > cut else (1 if r < le else -1))
    return np.array(xy, float).reshape(-1, 2), np.array(side, int)


def estimate_scan_sign(frames, max_frames=5):
    """Which way the signal is signed, from the particles.

    Particles stick out of the surface.  If their bright half is on the left
    (dark half to the right) the signal is positive where the surface rises
    towards +x: ``scan_sign = +1``.  ``frames``: sequence of 2-D images; up to
    ``max_frames`` evenly spaced ones are looked at.
    Returns ``(scan_sign, n_right, n_left)``: the counts of particles with the
    dark half to the right and to the left; ``scan_sign`` is 0 (undecided)
    when the vote is weaker than 2 to 1 or there are fewer than 10 particles.
    """
    right = left = 0
    for i in _sample_frames(frames, max_frames):
        _, side = find_particles(frames[i])
        right += int((side > 0).sum())
        left += int((side < 0).sum())
    if right + left < 10 or max(right, left) < 2 * min(right, left):
        return 0, right, left
    return (1 if right > left else -1), right, left


def _runs(flag):
    """(start, stop) index pairs of the runs of True in a boolean array (stop exclusive)."""
    f = np.concatenate([[False], np.asarray(flag, bool), [False]])
    edge = np.flatnonzero(f[1:] != f[:-1])
    return list(zip(edge[::2].tolist(), edge[1::2].tolist()))


def usable_frames(movie, settle=1.25, burst=1.6, look=0.10, plateau=60, max_burst=15):
    """Which frames of a movie are fit for following steps, and why not the others.

    Three things are looked for (``movie``: sequence of 2-D images):

    * a start that is still settling: the change from frame to frame (mean
      absolute difference, grey levels) is more than ``settle`` times its
      median over the following ``plateau`` frames;
    * short disturbances inside the movie: runs of up to ``max_burst`` frames
      in which the change is more than ``burst`` times its running median
      (a slow rise, as when the steps speed up, is not a disturbance);
    * frames at either end that look different: contrast (standard deviation
      of the grey levels) more than ``look`` (a fraction) away from that of
      their neighbours (a fade-in or fade-out).

    Returns a dict:
      first, last   the range to use (frame indices, inclusive)
      skip          frames inside the range to leave out (sorted list)
      reasons       list of dicts ``{frames: (a, b), what: "settling" |
                    "disturbed" | "different", why: sentence}``
      diff          change between frames t and t+1, smoothed over 5 frames
                    (grey levels; length ``len(movie) - 1``)
      contrast      standard deviation of every frame (grey levels)
    """
    n = len(movie)
    if n < 4:
        return dict(first=0, last=max(n - 1, 0), skip=[], reasons=[],
                    diff=np.zeros(max(n - 1, 0)), contrast=np.zeros(n))
    d = np.empty(n - 1)
    con = np.empty(n)
    prev = np.asarray(movie[0][::2, ::2], np.float32)
    con[0] = float(prev.std())
    for t in range(1, n):
        cur = np.asarray(movie[t][::2, ::2], np.float32)
        d[t - 1] = float(np.abs(cur - prev).mean())
        con[t] = float(cur.std())
        prev = cur
    ds = ndi.median_filter(d, size=5, mode="nearest")
    reasons = []
    first, last = 0, n - 1

    # frames at the ends that look different (fade-in, fade-out)
    ref = ndi.median_filter(con, size=min(2 * (n // 4) + 1, 31), mode="reflect")
    odd = np.abs(con / np.maximum(ref, 1e-12) - 1.0) > look
    k = 0
    while k < n // 4 and odd[n - 1 - k]:
        k += 1
    if k:
        last = n - 1 - k
        ch = 100.0 * (con[last + 1:].mean() / max(ref[last], 1e-12) - 1.0)
        reasons.append(dict(frames=(last + 1, n - 1), what="different",
                            why="the last %d frame%s look different (contrast %s by %.0f %%)"
                                % (k, "" if k == 1 else "s", "lower" if ch < 0 else "higher", abs(ch))))
    k = 0
    while k < n // 4 and odd[k]:
        k += 1
    if k:
        first = k
        ch = 100.0 * (con[:k].mean() / max(ref[k], 1e-12) - 1.0)
        reasons.append(dict(frames=(0, k - 1), what="different",
                            why="the first %d frame%s look different (contrast %s by %.0f %%)"
                                % (k, "" if k == 1 else "s", "lower" if ch < 0 else "higher", abs(ch))))

    # a start that is still settling
    span = min(plateau, max((last - first) // 3, 5))
    t = first
    while t < last - span:
        level = float(np.median(ds[t:t + span]))
        if (ds[t:t + 10] <= settle * level).all():
            break
        t += 1
    if t >= last - span:
        t = first
    if t > first:
        level = float(np.median(ds[t:t + span]))
        reasons.append(dict(frames=(0, t - 1), what="settling",
                            why="frames 0 to %d change fast (up to %.1f times the change between later frames)"
                                % (t - 1, float(ds[first:t].max()) / max(level, 1e-12))))
        first = t

    # short disturbances inside the range
    skip = []
    base = ndi.median_filter(ds, size=min(2 * (n // 6) + 1, 81), mode="nearest")
    hot = ds > burst * base
    hot[:first] = False
    hot[last:] = False
    for a, b in _runs(hot):  # transitions a .. b-1 are large: frames a+1 .. b-1 lie between calm ones
        lo, hi = a + 1, max(b - 1, a + 1)
        if b - a > max_burst or lo <= first or hi >= last:
            continue
        skip += list(range(lo, hi + 1))
        reasons.append(dict(frames=(lo, hi), what="disturbed",
                            why="frame%s %s disturbed (the picture changes %.1f times more than usual)"
                                % ("s" if hi > lo else "", "%d to %d are" % (lo, hi) if hi > lo else "%d is" % lo,
                                   float(ds[a:b].max() / max(base[a], 1e-12)))))
    return dict(first=int(first), last=int(last), skip=sorted(set(skip)), reasons=reasons, diff=ds, contrast=con)


def calm_frames(movie, factor=1.25, min_run=30):
    """The part of a movie in which the scene changes slowly.

    ``movie``: sequence of 2-D images.  Returns ``(first, last, diff)``: frame
    indices (inclusive) of the range to use, and ``diff[t]``, the mean absolute
    difference between frames t and t+1 smoothed over 5 frames (grey levels,
    length ``len(movie) - 1``).  ``factor``: how far above the level of the
    following frames the change may be before the start counts as settling.
    The whole movie is returned when fewer than ``min_run`` frames would be
    left.  :func:`usable_frames` gives the same with the single frames to
    leave out and the reasons in words.
    """
    u = usable_frames(movie, settle=factor)
    if u["last"] - u["first"] + 1 < min_run:
        return 0, max(len(movie) - 1, 0), u["diff"]
    return u["first"], u["last"], u["diff"]


def _pair_shifts(lines, pairs, radius):
    """Normal displacements between consecutive frames, by parity of the first frame."""
    out = {0: [], 1: []}
    if len(lines) < 2:
        return out
    idx = np.unique(np.linspace(0, len(lines) - 2, 2 * pairs).astype(int))
    for i in idx:
        a = lines[int(i)]
        d = match(a, lines[int(i) + 1], radius)[0]
        ok = np.isfinite(d)
        if ok.sum() >= 20:
            out[int(i) % 2].append((d[ok], a.normal[ok]))
    return out


def frame_parity_offset(lines, pairs=12, radius=2.0):
    """Mean normal displacement from even to odd frames and from odd to even.

    If the frames alternate between two registrations (up and down scans) the
    two numbers have opposite signs and similar size.  ``lines``: list of
    FrameEdges of consecutive frames (index 0 counts as even).
    Returns ``(even_to_odd, odd_to_even)`` in px: medians over all points of
    ``pairs`` frame pairs of each kind (NaN if there are none).  The numbers
    are along the line normals, so they depend on which way the lines run;
    :func:`parity_vector` gives the offset as (dx, dy).
    """
    sh = _pair_shifts(lines, pairs, radius)
    med = [float(np.median([np.median(d) for d, _ in sh[p]])) if sh[p] else float("nan") for p in (0, 1)]
    return med[0], med[1]


def parity_vector(lines, pairs=12, radius=2.0):
    """Offset of the odd frames against the even ones as a vector.

    Solves ``d = n . (dx, dy)`` by least squares over the points of ``pairs``
    even-to-odd and odd-to-even frame pairs (the latter with the sign turned),
    so a steady motion of the steps cancels.  Returns a dict: ``dx``, ``dy``
    (px; odd frame minus even frame), ``size`` (px), ``n`` points used, and
    ``resolved`` (False when the lines all run one way, so that only the
    component across them is known: then ``dx, dy`` is that component).
    """
    sh = _pair_shifts(lines, pairs, radius)
    D_, N_ = [], []
    for p, sgn in ((0, 1.0), (1, -1.0)):
        for d, n in sh[p]:
            D_.append(sgn * d)
            N_.append(n)
    if not D_ or not sh[0] or not sh[1]:
        return dict(dx=float("nan"), dy=float("nan"), size=float("nan"), n=0, resolved=False)
    d = np.concatenate(D_).astype(np.float64)
    n = np.concatenate(N_).astype(np.float64)
    keep = np.abs(d - np.median(d)) < 1.0
    d, n = d[keep], n[keep]
    A = n.T @ n
    w, v = np.linalg.eigh(A)
    resolved = bool(w[0] > 0.05 * w[1])
    if resolved:
        o = np.linalg.solve(A, n.T @ d)
    else:
        u = v[:, 1]
        o = u * float((n @ u) @ d / max((n @ u) @ (n @ u), 1e-12))
    return dict(dx=float(o[0]), dy=float(o[1]), size=float(np.hypot(o[0], o[1])), n=int(len(d)),
                resolved=resolved)


def particle_drift(movie, frames, ref, lines_ref=None, clear=9, half=(6, 4), search=4, min_corr=0.6):
    """How far the picture has moved, from the static particles.

    A small template round every particle of frame ``ref`` (clear of lines by
    ``clear`` px if ``lines_ref``, the FrameEdges of that frame, is given) is
    located in every frame of ``frames`` (indices into ``movie``) by normalised
    cross-correlation with a parabolic sub-pixel peak; the movement is the
    median displacement over the particles seen.
    Returns ``(dx, dy, n_seen)`` per frame, in px relative to frame ``ref``;
    NaN where fewer than 5 particles were seen.
    """
    cv2 = _cv2()
    hx, hy = half
    H, W = movie[ref].shape
    P, _ = find_particles(np.asarray(movie[ref], np.float32))
    P = P.astype(int)
    m = ((P[:, 0] > hx + search + 2) & (P[:, 1] > hy + search + 2)
         & (P[:, 0] < W - hx - search - 3) & (P[:, 1] < H - hy - search - 3))
    P = P[m]
    if lines_ref is not None and lines_ref.n_points and len(P):
        occ = np.zeros((H, W), bool)
        q = np.clip(np.round(lines_ref.xy).astype(int), 0, [W - 1, H - 1])
        occ[q[:, 1], q[:, 0]] = True
        P = P[~ndi.binary_dilation(occ, iterations=clear)[P[:, 1], P[:, 0]]]
    lo, hi = max(ref - 2, 0), min(ref + 3, len(movie))
    refimg = np.mean([np.asarray(movie[i], np.float32) for i in range(lo, hi)], axis=0)
    tmpl = [refimg[y - hy:y + hy + 1, x - hx:x + hx + 1].copy() for x, y in P]
    frames = [int(f) for f in frames]
    disp = np.full((len(frames), len(P), 2), np.nan, np.float32)
    order = np.argsort(np.abs(np.array(frames) - ref), kind="stable")  # outwards from the reference
    guess = {}
    for r in order:
        f = frames[r]
        near = [guess[g] for g in (f - 1, f + 1, f - 2, f + 2) if g in guess]
        gx, gy = (int(round(near[0][0])), int(round(near[0][1]))) if near else (0, 0)
        img = np.asarray(movie[f], np.float32)
        for i, (x, y) in enumerate(P):
            x0, y0 = x + gx - hx - search, y + gy - hy - search
            x1, y1 = x + gx + hx + search + 1, y + gy + hy + search + 1
            if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
                continue
            c = cv2.matchTemplate(img[y0:y1, x0:x1], tmpl[i], cv2.TM_CCOEFF_NORMED)
            j = np.unravel_index(c.argmax(), c.shape)
            if c[j] < min_corr or j[0] in (0, 2 * search) or j[1] in (0, 2 * search):
                continue
            cy = c[j[0] - 1:j[0] + 2, j[1]]
            cx = c[j[0], j[1] - 1:j[1] + 2]
            oy = 0.5 * (cy[0] - cy[2]) / (cy[0] - 2 * cy[1] + cy[2] - 1e-9)
            ox = 0.5 * (cx[0] - cx[2]) / (cx[0] - 2 * cx[1] + cx[2] - 1e-9)
            disp[r, i] = (j[1] - search + gx + ox, j[0] - search + gy + oy)
        seen = int(np.isfinite(disp[r, :, 0]).sum())
        guess[f] = (float(np.nanmedian(disp[r, :, 0])), float(np.nanmedian(disp[r, :, 1]))) if seen >= 5 else (gx, gy)
    n_seen = np.isfinite(disp[..., 0]).sum(1)
    dx = np.full(len(frames), np.nan)
    dy = np.full(len(frames), np.nan)
    for r in range(len(frames)):
        if n_seen[r] >= 5:
            dx[r] = np.nanmedian(disp[r, :, 0])
            dy[r] = np.nanmedian(disp[r, :, 1])
    return dx, dy, n_seen


def picture_speed(movie, first=0, last=None, n_frames=24, lines_ref=None):
    """How fast the whole picture moves, from the static particles (px per frame).

    ``movie``: sequence of 2-D images; ``first``, ``last``: the frames to use
    (inclusive).  ``n_frames`` evenly spaced frames of the same parity as the
    middle one are compared with it (so an even/odd offset does not enter) and
    a straight line is fitted to the movement against the frame number.
    Returns a dict: ``vx``, ``vy`` (px/frame, image coordinates), ``speed``
    (their length), ``total`` (px moved between ``first`` and ``last``),
    ``n_particles`` (median number seen), or ``speed`` None when fewer than 5
    particles could be followed.
    """
    last = len(movie) - 1 if last is None else int(last)
    first = int(first)
    ref = (first + last) // 2
    span = last - first
    step = max(2 * int(round(span / max(n_frames, 2) / 2)), 2)
    fr = [f for f in range(ref - step * (n_frames // 2), last + 1, step) if first <= f <= last]
    none = dict(vx=None, vy=None, speed=None, total=None, n_particles=0)
    if len(fr) < 4:
        return none
    dx, dy, seen = particle_drift(movie, fr, ref, lines_ref)
    ok = np.isfinite(dx) & np.isfinite(dy)
    if ok.sum() < 4:
        return none
    t = np.array(fr, float)[ok]
    vx = float(np.polyfit(t, dx[ok], 1)[0])
    vy = float(np.polyfit(t, dy[ok], 1)[0])
    sp = float(np.hypot(vx, vy))
    return dict(vx=vx, vy=vy, speed=sp, total=sp * span, n_particles=int(np.median(seen[ok])))
