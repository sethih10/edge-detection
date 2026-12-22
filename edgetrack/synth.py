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

__all__ = ["Scene", "make_demo", "SlowScene", "render_lines", "make_slow_lines"]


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


# ====================================================================== #
# deflection-type movies (steps are thin lines) and slow steps
# ====================================================================== #
@dataclass
class SlowScene:
    """Two trains of nearly straight steps that creep, with known speeds.

    The surface climbs from the left over one train to a ridge and goes down
    over the other, so in a deflection image the first train is bright and
    the second dark.  Every step moves at its own constant normal speed
    (px/frame; positive = advancing downhill, negative = retreating).  Has the
    ``clean`` and ``truth`` methods of :class:`Scene`, so it renders either as
    a height image or through :func:`render_lines`.
    """

    width: int = 260
    height: int = 200
    n_frames: int = 120
    tip_sigma: float = 1.0
    speeds_up: tuple = (0.005, -0.012, 0.020, -0.035, 0.050)  # bright train, left to right
    speeds_down: tuple = (-0.008, 0.015, -0.025, 0.040)  # dark train, left to right
    heading_up: float = 150.0  # direction of the downhill normal, degrees counter-clockwise from right
    heading_down: float = 350.0
    spacing: float = 16.0  # px between neighbouring steps
    wave: float = 1.0  # px, amplitude of the waviness along a step
    wavelength: float = 130.0  # px

    def steps(self):
        """List of dicts: ``speed`` (px/frame), ``heading`` (deg), ``polarity``
        (+1 bright, -1 dark when scanned with scan_sign +1), ``offset`` (px
        along the normal from the image centre at frame 0), ``normal`` (x, y)."""
        out = []
        for speeds, head, pol, first in (
            (self.speeds_up, self.heading_up, +1, 28.0 + self.spacing * (len(self.speeds_up) - 1)),
            (self.speeds_down, self.heading_down, -1, 38.0),
        ):
            a = np.deg2rad(head)
            n = (float(np.cos(a)), float(-np.sin(a)))
            for i, v in enumerate(speeds):
                off = first - i * self.spacing if pol > 0 else first + i * self.spacing
                out.append(dict(speed=float(v), heading=float(head) % 360.0, polarity=pol, offset=off, normal=n))
        return out

    def distance(self, step, x, y, t):
        """Distance (px) of points from step number ``step`` (index in
        :meth:`steps`) at frame ``t``, along its normal, positive downhill."""
        s = self.steps()[step] if isinstance(step, (int, np.integer)) else step
        nx, ny = s["normal"]
        dx, dy = x - 0.5 * self.width, y - 0.5 * self.height
        along = -ny * dx + nx * dy
        wav = self.wave * np.sin(2 * np.pi * along / self.wavelength + 0.07 * s["offset"])
        return nx * dx + ny * dy - s["offset"] - wav - s["speed"] * t

    def clean(self, t, X=None, Y=None):
        """Noise-free, tip-blurred height (in steps) at time ``t`` (frames)."""
        if X is None or Y is None:
            Y, X = np.mgrid[0 : self.height, 0 : self.width].astype(np.float64)
        h = np.zeros(np.broadcast(X, Y, np.asarray(t)).shape)
        for s in self.steps():
            h = h + _soft_step(self.distance(s, X, Y, t), self.tip_sigma)
        return h

    row_times = Scene.row_times
    truth = Scene.truth
    render = Scene.render


def render_lines(scene, grey=110.0, peak=70.0, noise=3.0, scan_sign=+1, band=None, particles=0,
                 parity=(0.0, 0.0), quality=None, seed=0, with_truth=False):
    """Render a scene as a deflection-type movie: every step a thin line.

    ``scene``: a :class:`Scene` or :class:`SlowScene`.  The picture is the
    slope of the surface along x (what a deflection signal shows), so a step
    up towards +x is a bright line and a step down a dark one; a step that
    runs along x is hardly visible, as in a real image.

    ``grey``: level of the terraces; ``peak``: height of the line of a step
    running along y (grey levels); ``noise``: white noise (grey levels, s.d.);
    ``scan_sign``: -1 inverts the signal.
    ``band``: ``(x, width, heading)`` adds a static step bunch: a bright (or,
    if its downhill side faces right, dark) band of that width (px) through
    the point (x, middle row), ``heading`` = its downhill direction in degrees
    counter-clockwise from right.
    ``particles``: number of small static dots (bright half and dark half side
    by side).  ``parity``: (dx, dy) in px by which odd frames are shifted
    against even ones.  ``quality``: 1-100 passes every frame through JPEG
    compression of that quality (None = no compression).

    Returns ``(frames, info)``: float32 (T, H, W) clipped to 0-255, and a dict
    with ``truth`` (T, H, W; true normal velocity in px/frame on the lines, NaN
    elsewhere, None unless ``with_truth``; given in the registration of the
    even frames), ``particles`` (n, 2) positions and ``band`` (the argument).
    """
    rng = np.random.default_rng(seed)
    T, H, W = scene.n_frames, scene.height, scene.width
    Y, X = np.mgrid[0:H, 0:W].astype(np.float64)
    gain = peak * np.sqrt(2.0 * np.pi) * scene.tip_sigma  # slope of a unit step along its normal -> peak
    spots = np.column_stack([rng.uniform(12, W - 12, particles), rng.uniform(12, H - 12, particles)])
    size = rng.uniform(0.6, 1.3, particles)
    frames = np.empty((T, H, W), np.float32)
    truth = np.empty((T, H, W), np.float32) if with_truth else None
    e = 0.05
    for i in range(T):
        ox, oy = parity if i % 2 else (0.0, 0.0)
        x, y = X - ox, Y - oy
        sig = gain * (scene.clean(i, x + e, y) - scene.clean(i, x - e, y)) / (2 * e)
        if band is not None:
            bx, bw, head = band
            a = np.deg2rad(head)
            d = (x - bx) * np.cos(a) - (y - 0.5 * (H - 1)) * np.sin(a)
            inside = _soft_step(np.abs(d) - 0.5 * bw, scene.tip_sigma)
            sig = np.where(inside > 0.02, 0.0, sig) - np.sign(np.cos(a)) * 1.3 * peak * inside
        for (px, py), q in zip(spots, size):
            x0, x1, y0, y1 = int(px) - 10, int(px) + 11, int(py) - 8, int(py) + 9
            sl = (slice(max(y0, 0), y1), slice(max(x0, 0), x1))
            gx, gy = x[sl] - px, y[sl] - py
            sig[sl] += 1.2 * q * peak * (np.exp(-((gx + 1.8) ** 2 + gy**2) / 2.4)
                                         - np.exp(-((gx - 1.8) ** 2 + gy**2) / 2.4))
        img = grey + (1.0 if scan_sign >= 0 else -1.0) * sig
        if noise:
            img = img + rng.normal(0.0, noise, (H, W))
        img = np.clip(img, 0, 255)
        if quality is not None:
            import cv2

            ok, buf = cv2.imencode(".jpg", (img + 0.5).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
            img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        frames[i] = img
        if with_truth:
            truth[i] = scene.truth(i)
    return frames, dict(truth=truth, particles=spots, band=band)


def make_slow_lines(seed=0, n_frames=120, scene=None, **render_kwargs):
    """A deflection-type movie of slow steps (0.005 to 0.05 px/frame).

    Rendered with compression, particles and an even/odd offset unless told
    otherwise.  Returns ``(scene, frames, info)``; the true speeds are in
    ``scene.steps()``.
    """
    scene = scene or SlowScene(n_frames=n_frames)
    kw = dict(noise=4.0, quality=70, particles=12, parity=(0.12, -0.16))
    kw.update(render_kwargs)
    frames, info = render_lines(scene, seed=seed, **kw)
    return scene, frames, info
