"""Synthetic AFM-like movies of moving step edges, with exact ground truth.

The scene is an analytic height field ``h(x, y, t)`` built from terraces:

* a train of three wavy steps advancing at different speeds; the fastest one
  catches the middle one and they bunch into a double step (a merge),
* a growing, slightly hexagonal island,
* a pit that fills in and vanishes,
* two islands that grow until they coalesce (a merge of closed edges),
* a rigid triangle that translates and rotates (normal speed differs per facet),
* an island that nucleates part-way through the movie (a birth).

Because the field is analytic in space *and* time, the true normal velocity of
every edge is known everywhere:  ``v_n = (dh/dt) / |grad h|``  (positive when
the bright / upper side advances).  That is what the tracker is scored against.

By default the movie carries white noise only.  AFM-specific artefacts can be
switched on: per-scan-line offsets, slow line drift, horizontal scars, a tilted
drifting background plane and raster (line-by-line) acquisition timing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import erfc

__all__ = ["Scene", "make_demo"]


def _soft_step(phi, sigma):
    """Indicator of ``phi < 0`` blurred by a Gaussian of width ``sigma`` (the tip)."""
    return 0.5 * erfc(phi / (np.sqrt(2.0) * sigma))


@dataclass
class Scene:
    """Analytic terrace scene. Lengths in pixels, time in frames, height in steps."""

    width: int = 320
    height: int = 256
    n_frames: int = 150
    tip_sigma: float = 1.0
    speed_scale: float = 1.0  # multiply every velocity (handy for tests)
    objects: tuple = field(
        default=("steps", "island", "pit", "pair", "triangle", "nucleus")
    )

    # ------------------------------------------------------------------ #
    # individual objects: each returns (amplitude, signed distance phi)
    # with phi < 0 inside the raised (or, for the pit, lowered) region
    # ------------------------------------------------------------------ #
    def _steps(self, X, Y, t):
        k = self.speed_scale
        g_front = 4.0 * np.sin(2 * np.pi * Y / 90.0 + 0.03 * k * t)
        g_mid = 3.0 * np.sin(2 * np.pi * Y / 70.0 + 1.3)
        g_fast = 2.5 * np.sin(2 * np.pi * Y / 55.0 + 2.1)
        x_front = 78.0 + 0.15 * k * t + g_front
        # a step cannot overtake the one ahead of it: they bunch together
        x_mid = np.minimum(42.0 + 0.30 * k * t + g_mid, x_front)
        x_fast = np.minimum(8.0 + 0.62 * k * t + g_fast, x_mid)
        return [(1.0, X - x_front), (1.0, X - x_mid), (1.0, X - x_fast)]

    @staticmethod
    def _blob(X, Y, cx, cy, R, eps=0.0, m=6, rot=0.0):
        dx, dy = X - cx, Y - cy
        r = np.hypot(dx, dy)
        if eps:
            th = np.arctan2(dy, dx)
            R = R * (1.0 + eps * np.cos(m * (th - rot)))
        return r - R

    @staticmethod
    def _fade(R):
        """Amplitude factor that switches tiny objects on smoothly."""
        return np.clip(R / 3.0, 0.0, 1.0) ** 2

    def _island(self, X, Y, t):
        R = 6.0 + 0.18 * self.speed_scale * t
        return [(1.0, self._blob(X, Y, 160.0, 56.0, R, eps=0.06, m=6, rot=0.3))]

    def _pit(self, X, Y, t):
        R = np.maximum(30.0 - 0.30 * self.speed_scale * t, 0.0)
        return [(-1.0 * self._fade(R), self._blob(X, Y, 250.0, 52.0, R))]

    def _pair(self, X, Y, t):
        k = self.speed_scale
        p1 = self._blob(X, Y, 150.0, 195.0, 8.0 + 0.16 * k * t)
        p2 = self._blob(X, Y, 195.0, 205.0, 6.0 + 0.18 * k * t)
        return [(1.0, np.minimum(p1, p2))]

    def _triangle(self, X, Y, t):
        k = self.speed_scale
        cx = 240.0 + 0.27 * k * t
        cy = 118.0 + 0.62 * k * t
        ang = 0.4 + 0.008 * k * t
        inradius = 11.0
        soft = 2.0  # px; rounds the corners (smooth maximum of the three facets)
        acc = 0.0
        for i in range(3):
            a = ang + i * 2 * np.pi / 3
            d = (X - cx) * np.cos(a) + (Y - cy) * np.sin(a) - inradius
            acc = acc + np.exp(np.clip(d / soft, -60.0, 60.0))
        return [(1.0, soft * np.log(acc))]

    def _nucleus(self, X, Y, t):
        R = np.maximum(0.20 * self.speed_scale * (t - 50.0), 0.0)
        return [(1.0 * self._fade(R), self._blob(X, Y, 296.0, 30.0, R))]

    # ------------------------------------------------------------------ #
    def clean(self, t, X=None, Y=None):
        """Noise-free, tip-blurred height at time ``t`` (frames).

        ``t`` may be a scalar or an array broadcastable against the grid
        (e.g. one time per scan line, to imitate raster acquisition).
        """
        if X is None or Y is None:
            Y, X = np.mgrid[0 : self.height, 0 : self.width].astype(np.float64)
        t = np.asarray(t, dtype=np.float64)
        h = np.zeros(np.broadcast(X, Y, t).shape)
        for name in self.objects:
            for amp, phi in getattr(self, "_" + name)(X, Y, t):
                h = h + amp * _soft_step(phi, self.tip_sigma)
        return h

    def row_times(self, t, raster):
        """Acquisition time of every scan line of frame ``t``."""
        if not raster:
            return np.float64(t)
        rows = np.arange(self.height, dtype=np.float64)[:, None]
        return t + rows / self.height

    def truth(self, t, raster=False, min_grad=0.08):
        """True normal velocity (px/frame) on the pixel grid at frame ``t``.

        Positive = the bright (upper) side advances.  NaN away from edges.
        """
        Y, X = np.mgrid[0 : self.height, 0 : self.width].astype(np.float64)
        tt = self.row_times(t, raster)
        dt, dx = 0.02, 0.02
        ht = (self.clean(tt + dt, X, Y) - self.clean(tt - dt, X, Y)) / (2 * dt)
        gx = (self.clean(tt, X + dx, Y) - self.clean(tt, X - dx, Y)) / (2 * dx)
        gy = (self.clean(tt, X, Y + dx) - self.clean(tt, X, Y - dx)) / (2 * dx)
        g = np.hypot(gx, gy)
        with np.errstate(invalid="ignore", divide="ignore"):
            vn = np.where(g > min_grad, ht / g, np.nan)
        return vn.astype(np.float32)

    # ------------------------------------------------------------------ #
    def render(
        self,
        noise=0.20,
        line_noise=0.0,
        line_drift=0.0,
        scars=0.0,
        tilt=(0.0, 0.0),
        plane_drift=0.0,
        raster=False,
        seed=0,
        with_truth=True,
    ):
        """Return ``(frames, truth)`` as float32 arrays of shape (T, H, W).

        ``truth`` is ``None`` when ``with_truth`` is false (much faster).

        All noise amplitudes are in units of one step height.
        ``scars`` is the mean number of horizontal streaks per frame.
        """
        rng = np.random.default_rng(seed)
        T, H, W = self.n_frames, self.height, self.width
        Y, X = np.mgrid[0:H, 0:W].astype(np.float64)
        frames = np.empty((T, H, W), np.float32)
        truth = np.empty((T, H, W), np.float32) if with_truth else None
        for i in range(T):
            img = self.clean(self.row_times(i, raster), X, Y)
            if with_truth:
                truth[i] = self.truth(i, raster)
            # tilted background that drifts slowly (thermal drift of the plane)
            wob = plane_drift * np.sin(2 * np.pi * i / max(T, 1))
            img = img + tilt[0] * (1 + wob) * X + tilt[1] * (1 - wob) * Y
            if noise:
                img = img + rng.normal(0.0, noise, (H, W))
            if line_noise:
                img = img + rng.normal(0.0, line_noise, (H, 1))
            if line_drift:
                img = img + np.cumsum(rng.normal(0.0, line_drift, (H, 1)), axis=0)
            for _ in range(rng.poisson(scars) if scars else 0):
                r = rng.integers(0, H)
                c0 = rng.integers(0, W - 12)
                ln = rng.integers(10, 45)
                img[r, c0 : c0 + ln] += rng.choice([-1.0, 1.0]) * rng.uniform(0.6, 1.4)
            frames[i] = img
        return frames, truth


def to_uint(frames, bits=16, margin=0.02):
    """Quantise a float movie to unsigned integers using its full range."""
    lo, hi = float(frames.min()), float(frames.max())
    pad = (hi - lo) * margin
    lo, hi = lo - pad, hi + pad
    top = (1 << bits) - 1
    out = np.clip((frames - lo) / (hi - lo) * top + 0.5, 0, top)
    return out.astype(np.uint16 if bits > 8 else np.uint8), (lo, hi)


def make_demo(seed=0, n_frames=150, **render_kwargs):
    """Convenience: the default demo scene, rendered with AFM-like noise."""
    scene = Scene(n_frames=n_frames)
    frames, truth = scene.render(seed=seed, **render_kwargs)
    return scene, frames, truth
