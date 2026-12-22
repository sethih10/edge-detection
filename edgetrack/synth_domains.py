"""Synthetic two-level movies of growing domains, with known answers.

The scene is a sheet of sample on which elongated domains nucleate and grow:

* every domain is an ellipse that starts as a point and keeps its shape while
  it grows: its front moves at ``speed_long`` px per frame along ``direction``
  and at ``speed_short`` across it.  A front whose outward normal makes the
  angle ``a`` with ``direction`` therefore advances at
  ``sqrt(speed_long**2 cos(a)**2 + speed_short**2 sin(a)**2)``, whatever the
  size of the domain (:meth:`DomainScene.speed`);
* ``n_start`` domains (per area of one frame) nucleate together at the frame
  ``t_start``; further ones appear at ``nucleation`` per frame from frame 0 on.
  Where domains meet they merge.  For nuclei scattered at random the expected
  coverage is the Avrami law ``1 - exp(-X)`` with
  ``X = pi v_long v_short [n_start/A (t - t_start)^2 + nucleation/(3 A) t^3]``
  (:meth:`DomainScene.coverage_law`); with ``nucleation = 0`` that is
  ``1 - exp(-(k (t - t_start))^2)``, exponent 2 exactly;
* optionally (``burst_share``) part of the domains also spread to ONE side in
  sudden bursts, as in the real movie: from then on such a domain covers
  everything its ellipse sweeps when pushed ``burst_px`` further along
  ``burst_direction``;
* the camera wanders: the whole picture is displaced by a known path
  (``drift`` px per frame plus a slow ``wander``, and optionally a jump that
  settles during the first frames);
* the boundary flickers: in every frame it is displaced by a new random
  amount with standard deviation ``flicker`` px (smooth over about 2 px along
  the boundary), and a few specks of the wrong level are thrown in.

Everything is known exactly: the picture shift, the coverage of any rectangle
of the sample, the boundary length, the front speed for every direction and the
nuclei with their birth frames.

Coordinates: x to the right, y down, in pixels of frame 0 ("sample"
coordinates).  A point of the sample at ``(x, y)`` is seen in frame ``t`` at
``(x + shift[t, 0], y + shift[t, 1])``.  Directions are in degrees
counter-clockwise from "right" as seen on screen (90 = up).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["DomainScene", "make_domains"]

_FAR = 6.0  # the distance map is only needed this close to a boundary (px)


@dataclass
class DomainScene:
    """A sheet of growing elliptical domains seen through a wandering camera."""

    width: int = 240
    height: int = 220
    n_frames: int = 160
    n_start: float = 14.0  # domains per frame area nucleated at t_start
    t_start: float = -25.0  # frame at which those nucleated
    nucleation: float = 0.06  # new nuclei per frame per frame area, from frame 0
    speed_long: float = 0.20  # front speed along `direction` (px per frame)
    speed_short: float = 0.08  # front speed across it
    direction: float = 60.0  # long direction, degrees counter-clockwise from right
    drift: tuple = (0.22, -0.13)  # steady movement of the picture (x, y) px per frame
    wander: float = 2.5  # amplitude of a slow extra wander (px)
    wander_period: float = 90.0  # frames
    jump: float = 0.0  # a displacement that settles at the start (px); 0 = none
    jump_frames: float = 4.0  # ... with this time constant (frames)
    flicker: float = 0.35  # s.d. of the boundary position noise (px)
    specks: int = 3  # specks of the wrong level per frame
    grey_noise: float = 3.0  # s.d. of the grey-level noise on the two levels
    dark_domains: bool = True  # domains are black on white (as in the real movie)
    seed: int = 0
    burst_share: float = 0.0  # share of the domains that also grow in one-sided bursts
    burst_direction: float = 0.0  # the side they burst to (degrees)
    burst_px: float = 6.0  # distance per burst (px)
    burst_every: float = 40.0  # mean time between bursts of one domain (frames)

    def __post_init__(self):
        rng = np.random.default_rng(self.seed)
        W, H, T = self.width, self.height, self.n_frames
        s = self.shift_path()
        grow = max(self.speed_long, self.speed_short) * (T - min(self.t_start, 0.0))
        # the sheet reaches far enough beyond the view that domains growing in
        # from outside are as frequent as they should be
        m = float(np.abs(s).max() + grow + 8.0)
        self._ext = (-m, W + m, -m, H + m)
        area = (W + 2 * m) * (H + 2 * m)
        frame_area = float(W * H)
        n0 = rng.poisson(self.n_start * area / frame_area)
        n1 = rng.poisson(self.nucleation * T * area / frame_area)
        x = rng.uniform(-m, W + m, n0 + n1)
        y = rng.uniform(-m, H + m, n0 + n1)
        birth = np.concatenate([np.full(n0, float(self.t_start)), np.sort(rng.uniform(0.0, T, n1))])
        self.nuclei = np.column_stack([x, y, birth])
        psi = np.radians(self.direction)
        # unit vector of the long direction in image coordinates (y down)
        self._e_long = np.array([np.cos(psi), -np.sin(psi)])
        self._e_short = np.array([np.sin(psi), np.cos(psi)])
        self._real = None
        # bursts: for every nucleus the frames at which it jumps (own generator,
        # so that movies without bursts are unchanged)
        rb = np.random.default_rng(self.seed + 1000)
        self.bursts = []
        for birth in self.nuclei[:, 2]:
            times = np.zeros(0)
            if rb.random() < self.burst_share:
                t0 = max(birth, 0.0)
                times = np.sort(rb.uniform(t0, T, rb.poisson(max(T - t0, 0) / self.burst_every)))
            self.bursts.append(times)
        beta = np.radians(self.burst_direction)
        self._e_burst = np.array([np.cos(beta), -np.sin(beta)])

    # ------------------------------------------------------------------ #
    # the camera
    # ------------------------------------------------------------------ #
    def shift_path(self):
        """Displacement (x, y) of the picture in every frame, relative to frame 0."""
        t = np.arange(self.n_frames, dtype=float)
        w = 2.0 * np.pi / self.wander_period
        x = self.drift[0] * t + self.wander * np.sin(w * t)
        y = self.drift[1] * t + self.wander * (1.0 - np.cos(0.7 * w * t))
        if self.jump:
            settle = self.jump * (1.0 - np.exp(-t / self.jump_frames))
            y = y + settle
        s = np.column_stack([x, y])
        return s - s[0]

    # ------------------------------------------------------------------ #
    # the sheet
    # ------------------------------------------------------------------ #
    def sdf(self, t, xs, ys):
        """Signed distance (px) to the nearest domain boundary at time ``t``.

        ``xs`` and ``ys`` are evenly spaced sample coordinates (1-D); the result
        has shape ``(len(ys), len(xs))``, negative inside a domain.  Accurate
        within a few px of a boundary and cut off at +-6 px elsewhere.
        """
        xs = np.asarray(xs, float)
        ys = np.asarray(ys, float)
        out = np.full((len(ys), len(xs)), _FAR, np.float32)
        if len(xs) == 0 or len(ys) == 0:
            return out
        dx = xs[1] - xs[0] if len(xs) > 1 else 1.0
        dy = ys[1] - ys[0] if len(ys) > 1 else 1.0
        el, es = self._e_long, self._e_short
        bodies = []
        for (cx, cy, birth), times in zip(self.nuclei, self.bursts):
            if t <= birth:
                continue
            bodies.append((cx, cy, birth))
            far = self.burst_px * np.count_nonzero(times <= t)
            for d in np.arange(1.0, far + 0.5, 1.0):  # the swept area
                bodies.append((cx + d * self._e_burst[0], cy + d * self._e_burst[1], birth))
        for cx, cy, birth in bodies:
            age = t - birth
            a = self.speed_long * age
            b = self.speed_short * age
            ext = a + _FAR  # a is the largest half-axis
            i0 = int(np.ceil((cx - ext - xs[0]) / dx))
            i1 = int(np.floor((cx + ext - xs[0]) / dx)) + 1
            j0 = int(np.ceil((cy - ext - ys[0]) / dy))
            j1 = int(np.floor((cy + ext - ys[0]) / dy)) + 1
            i0, j0 = max(i0, 0), max(j0, 0)
            i1, j1 = min(i1, len(xs)), min(j1, len(ys))
            if i0 >= i1 or j0 >= j1:
                continue
            X = (xs[i0:i1] - cx)[None, :]
            Y = (ys[j0:j1] - cy)[:, None]
            u = (X * el[0] + Y * el[1]) / a
            v = (X * es[0] + Y * es[1]) / b
            F = np.sqrt(u * u + v * v)
            g = np.sqrt((u / a) ** 2 + (v / b) ** 2)
            with np.errstate(divide="ignore", invalid="ignore"):
                phi = np.where(g > 1e-9, (F - 1.0) * F / g, -min(a, b))
            np.minimum(out[j0:j1, i0:i1], phi.astype(np.float32), out=out[j0:j1, i0:i1])
        np.clip(out, -_FAR, _FAR, out=out)
        return out

    def coverage_in(self, t, x0, y0, x1, y1):
        """Exact share of the sample rectangle ``x0 <= x < x1, y0 <= y < y1``
        (pixels of frame 0) that is domain at time ``t``."""
        phi = self.sdf(t, np.arange(x0, x1, dtype=float), np.arange(y0, y1, dtype=float))
        return float(np.clip(0.5 - phi, 0.0, 1.0).mean())

    def boundary_in(self, t, x0, y0, x1, y1):
        """Length (px) of domain boundary inside that rectangle at time ``t``."""
        phi = self.sdf(t, np.arange(x0, x1, dtype=float), np.arange(y0, y1, dtype=float))
        w = 1.5
        return float((np.abs(phi) < w).sum() / (2.0 * w))

    def speed(self, direction_deg):
        """True front speed (px per frame) of a boundary whose outward normal
        points along ``direction_deg`` (degrees counter-clockwise from right);
        bursts not included."""
        a = np.radians(np.asarray(direction_deg, float) - self.direction)
        return np.sqrt((self.speed_long * np.cos(a)) ** 2 + (self.speed_short * np.sin(a)) ** 2)

    def coverage_law(self, t):
        """Expected coverage at time ``t`` for nuclei scattered at random (no bursts)."""
        t = np.asarray(t, float)
        area = float(self.width * self.height)
        c = np.pi * self.speed_long * self.speed_short
        x = c * self.n_start / area * np.clip(t - self.t_start, 0, None) ** 2
        x = x + c * self.nucleation / (3.0 * area) * np.clip(t, 0, None) ** 3
        return 1.0 - np.exp(-x)

    def avrami(self):
        """Parameters of the coverage law when ``nucleation`` is 0:
        ``1 - exp(-(k (t - t0))^n)``."""
        area = float(self.width * self.height)
        k = np.sqrt(np.pi * self.speed_long * self.speed_short * self.n_start / area)
        return dict(n=2.0, k=float(k), t0=float(self.t_start),
                    half_time=float(self.t_start + np.sqrt(np.log(2.0)) / k))

    def real_nuclei(self):
        """Nuclei that fell on bare ground (the others never show): a boolean
        array aligned with ``self.nuclei``."""
        if self._real is None:
            real = np.ones(len(self.nuclei), bool)
            for i, (cx, cy, birth) in enumerate(self.nuclei):
                if birth <= self.t_start:
                    continue
                phi = self.sdf(birth, np.array([cx]), np.array([cy]))[0, 0]
                real[i] = phi > 0
            self._real = real
        return self._real

    def appeared_in(self, t0, t1, x0, y0, x1, y1):
        """Number of domains nucleating on bare ground inside the sample
        rectangle between frames ``t0`` and ``t1``."""
        x, y, birth = self.nuclei.T
        ok = self.real_nuclei() & (birth > t0) & (birth <= t1)
        ok &= (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
        return int(ok.sum())

    # ------------------------------------------------------------------ #
    # the movie
    # ------------------------------------------------------------------ #
    def render(self, seed=None):
        """The movie as uint8 ``(T, H, W)`` and the ground truth (a dict).

        truth keys: ``shift`` (T, 2) picture displacement (x, y) relative to
        frame 0; ``coverage`` (T,) exact coverage of the area seen in each
        frame; ``boundary`` (T,) boundary length in that area (px);
        ``law`` (T,) the expected coverage; ``speed_long``, ``speed_short``,
        ``direction``; ``flicker``.
        """
        rng = np.random.default_rng(self.seed + 1 if seed is None else seed)
        W, H, T = self.width, self.height, self.n_frames
        shift = self.shift_path()
        frames = np.empty((T, H, W), np.uint8)
        cov = np.empty(T)
        length = np.empty(T)
        lo, hi = (0.0, 255.0) if self.dark_domains else (255.0, 0.0)
        for t in range(T):
            xs = np.arange(W, dtype=float) - shift[t, 0]
            ys = np.arange(H, dtype=float) - shift[t, 1]
            phi = self.sdf(float(t), xs, ys)
            cov[t] = np.clip(0.5 - phi, 0.0, 1.0).mean()
            length[t] = (np.abs(phi) < 1.5).sum() / 3.0
            if self.flicker > 0:
                phi = phi + self.flicker * _smooth_noise(rng, (H, W))
            mask = phi < 0
            for _ in range(self.specks):
                r = rng.integers(1, 3)
                y, x = rng.integers(0, H - r), rng.integers(0, W - r)
                mask[y:y + r, x:x + r] = ~mask[y, x]
            img = np.where(mask, lo, hi)
            if self.grey_noise > 0:
                img = img + rng.normal(0.0, self.grey_noise, (H, W))
            frames[t] = np.clip(np.rint(img), 0, 255).astype(np.uint8)
        truth = dict(
            shift=shift, coverage=cov, boundary=length,
            law=self.coverage_law(np.arange(T, dtype=float)),
            speed_long=self.speed_long, speed_short=self.speed_short,
            direction=self.direction, flicker=self.flicker,
        )
        return frames, truth


def _smooth_noise(rng, shape, sigma=1.0):
    """Unit-variance Gaussian noise, smooth over about ``2 sigma`` px."""
    from scipy.ndimage import gaussian_filter

    f = gaussian_filter(rng.normal(0.0, 1.0, shape).astype(np.float32), sigma, mode="wrap")
    return f * (2.0 * np.sqrt(np.pi) * sigma)  # undo the variance lost by smoothing


def make_domains(seed=0, **kwargs):
    """A ready-made synthetic movie: ``(frames, truth, scene)``."""
    scene = DomainScene(seed=seed, **kwargs)
    frames, truth = scene.render()
    return frames, truth, scene
