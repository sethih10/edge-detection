"""Cleaning of AFM frames before edges are looked for.

:class:`PreparedMovie` is the one place where a frame is turned into the picture
the edge finder sees (area, levelling, averaging over time).  It works frame by
frame and on demand, so the live preview of one frame and the run over the
whole movie use exactly the same numbers.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

__all__ = ["clean_frames", "line_noise_ratio", "level_frames", "to_display", "image_noise",
           "picture_path", "PreparedMovie"]

#: words of the interface -> words of :func:`level_frames`
LEVELS = {"off": "none", "tilt": "plane", "lines": "rows", "auto": "auto"}
FWHM = 2.3548  # full width at half height of a Gaussian, in standard deviations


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


# ---------------------------------------------------------------------- #
def image_noise(img):
    """Grey-level noise of one image (s.d.), from its finest detail.

    A 3 x 3 filter that is blind to slopes and straight edges is applied; the
    median of its absolute value is hardly touched by lines (after Immerkaer,
    1996).  Video compression removes fine detail, so for compressed movies
    this is the noise that is left, not the noise of the instrument.
    """
    f = np.asarray(img, np.float32)
    if min(f.shape) < 5:
        return 0.0
    d = f[:, 2:] - 2 * f[:, 1:-1] + f[:, :-2]
    d = d[2:] - 2 * d[1:-1] + d[:-2]
    return float(1.4826 * np.median(np.abs(d)) / 6.0)


def picture_path(frames, first, last, lines_ref=None, n_frames=48):
    """Where the whole picture is in every frame, from small static particles.

    ``frames``: the movie; ``first``, ``last``: frames used (inclusive);
    ``lines_ref``: FrameEdges of the middle frame, so that particles next to a
    step are left out.  About ``n_frames`` frames of the same parity as the
    middle one are compared with it (an even/odd offset does not enter), the
    path is smoothed lightly and interpolated.
    Returns ``(T, 2)``: (x, y) in px relative to ``first``, or None when fewer
    than 5 particles could be followed in at least 4 frames.
    """
    from .lines import particle_drift

    T = len(frames)
    ref = (first + last) // 2
    step = max(2 * int(round((last - first) / max(n_frames, 2) / 2)), 2)
    at = sorted(set(range(ref, first - 1, -step)) | set(range(ref, last + 1, step)))
    if len(at) < 4:
        return None
    dx, dy, _ = particle_drift(frames, at, ref, lines_ref)
    ok = np.isfinite(dx) & np.isfinite(dy)
    if ok.sum() < 4:
        return None
    t = np.asarray(at, float)[ok]
    out = np.empty((T, 2))
    for k, d in enumerate((dx[ok], dy[ok])):
        # a straight line carries the movement on to the ends, the rest is smoothed
        line = np.polyfit(t, d, 1)
        rest = ndi.gaussian_filter1d(d - np.polyval(line, t), 1.5, mode="nearest")
        out[:, k] = np.polyval(line, np.arange(T)) + np.interp(np.arange(T), t, rest)
    return out - out[first]


class PreparedMovie:
    """The frames as the edge finder sees them, made one at a time.

    frames       array (T, H, W)
    kind         "height" or "lines"
    first, last  frames used (inclusive); averaging over time never reaches beyond them
    step, skip   every n-th frame, frames left out
    crop         None or (x, y, w, h): the area analysed
    level        "off" | "tilt" | "lines" | "auto" (height)
    background   even out the background (lines)
    average      full width of the average over time, in frames (1 = off)

    ``movie[k]`` is the k-th used frame; :meth:`frame` takes a frame number of
    the movie, used or not.  :meth:`picture` gives the full frame for viewing.
    """

    def __init__(self, frames, kind="height", first=0, last=None, step=1, skip=(), crop=None,
                 level="off", background=True, average=1.0):
        self.frames = frames
        self.kind = kind
        T, H, W = frames.shape
        self.first = int(first)
        self.last = T - 1 if last is None else int(last)
        self.skip = frozenset(int(f) for f in skip)
        self.numbers = [f for f in range(self.first, self.last + 1, int(step)) if f not in self.skip]
        self.rect = (0, 0, W, H) if crop is None else tuple(int(v) for v in crop)
        self.level = LEVELS.get(level, level)
        self.background = bool(background)
        self.sigma_t = float(average) / FWHM if average and average > 1 else 0.0
        self._plane = None
        self._window = None
        if self.level == "auto":
            x, y, w, h = self.rect
            idx = np.unique(np.linspace(0, len(self.numbers) - 1, min(len(self.numbers), 12)).astype(int))
            sample = np.stack([frames[self.numbers[i]][y:y + h, x:x + w] for i in idx])
            self.level = "rows" if line_noise_ratio(sample) > 3.0 else "plane"

    def __len__(self):
        return len(self.numbers)

    def __getitem__(self, k):
        return self.frame(self.numbers[k])

    @property
    def shape(self):
        return (self.rect[3], self.rect[2])

    def _levelled(self, i):
        x, y, w, h = self.rect
        f = np.asarray(self.frames[i][y:y + h, x:x + w], np.float32)
        if self.kind != "height" or self.level == "none":
            return f
        if self._plane is None:
            yy, xx = np.mgrid[0:h, 0:w]
            basis = np.stack([xx.ravel() / w - 0.5, yy.ravel() / h - 0.5, np.ones(h * w)], axis=1)
            basis = basis.astype(np.float32)
            self._plane = basis, np.linalg.pinv(basis)
        if self.level == "rows":
            f = _align_rows(f)
        return _subtract_plane(f, *self._plane)

    def frame(self, i):
        """Frame number ``i`` prepared: float32, the area analysed only."""
        i = int(i)
        if not self.sigma_t:
            return self._levelled(i)
        lo, hi = 0, len(self.frames) - 1
        if self.first <= i <= self.last:
            lo, hi = self.first, self.last
        r = int(4.0 * self.sigma_t + 0.5)
        acc, total = 0.0, 0.0
        for j in range(i - r, i + r + 1):
            q = min(max(j, lo), hi)
            if q in self.skip and q != i:
                continue
            w = float(np.exp(-0.5 * ((j - i) / self.sigma_t) ** 2))
            acc = acc + w * self._levelled(q)
            total += w
        return (acc / total).astype(np.float32)

    def _flat(self, f):
        """A line image with the background taken out, around the grey of the terraces."""
        from .lines import background

        if self.kind != "lines" or not self.background:
            return f
        bg = background(f)
        return f - bg + float(np.median(bg))

    def window(self):
        """Values shown as black and white (floats), the same for the whole movie."""
        if self._window is None:
            idx = np.unique(np.linspace(0, len(self) - 1, min(len(self), 20)).astype(int))
            lo, hi = np.percentile(np.stack([self._flat(self[k])[::2, ::2] for k in idx]), [0.3, 99.7])
            self._window = (float(lo), float(hi) if hi > lo else float(lo) + 1.0)
        return self._window

    def picture(self, i):
        """Frame ``i`` for viewing: uint8, full size; outside the area the frame is left as recorded."""
        f = self._flat(self.frame(i))
        lo, hi = self.window()
        img = (np.clip((f - lo) / (hi - lo), 0, 1) * 255.0 + 0.5).astype(np.uint8)
        x, y, w, h = self.rect
        H, W = self.frames.shape[1:]
        if (x, y, w, h) == (0, 0, W, H):
            return img
        raw = np.asarray(self.frames[int(i)], np.float32)
        shift = float(np.median(f) - np.median(raw[y:y + h, x:x + w]))
        out = (np.clip((raw + shift - lo) / (hi - lo), 0, 1) * 255.0 + 0.5).astype(np.uint8)
        out[y:y + h, x:x + w] = img
        return out
