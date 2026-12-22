"""Sub-pixel detection of step edges and linking into ordered curves.

One frame in, a :class:`FrameEdges` out: every edge is an ordered polyline
sampled every ``spacing`` pixels, and every sample carries a unit normal that
points *downhill* (from the bright side to the dark side).

Orientation convention: walking along a polyline, the bright side is on the
left and the normal ``n = (-t_y, t_x)`` (image coordinates, y down) is on the
right.  A closed loop therefore has negative signed area when it encloses a
bright region (an island) and positive when it encloses a dark one (a pit).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

__all__ = ["DetectParams", "FrameEdges", "gradient", "noise_scale", "detect_edges"]

_OFFS = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
_EIGHT = np.ones((3, 3), bool)


@dataclass
class DetectParams:
    sigma: float = 1.5  # Gaussian scale of the gradient filter (px)
    low: float = 0.0  # hysteresis thresholds on gradient magnitude
    high: float = 0.0
    min_length: float = 12.0  # discard shorter edges (px)
    spur: int = 6  # prune side branches up to this many px
    gap: float = 4.0  # bridge gaps up to this many px
    spacing: float = 1.0  # sample spacing along an edge (px)
    smooth: float = 1.5  # smoothing along the edge (samples)


@dataclass
class FrameEdges:
    """All edges of one frame, stored as concatenated point arrays."""

    xy: np.ndarray  # (N, 2) x, y
    normal: np.ndarray  # (N, 2) unit, downhill
    strength: np.ndarray  # (N,) gradient magnitude
    contrast: np.ndarray  # (N,) step height, bright minus dark
    width: np.ndarray  # (N,) intrinsic edge blur (sigma, px); NaN if unresolved
    seg: np.ndarray  # (N,) segment index of every point
    start: np.ndarray  # (S,) first point of each segment
    count: np.ndarray  # (S,) number of points
    closed: np.ndarray  # (S,) bool
    shape: tuple  # (H, W)

    @property
    def n_points(self):
        return len(self.xy)

    @property
    def n_segments(self):
        return len(self.start)

    def segment(self, s):
        return slice(int(self.start[s]), int(self.start[s] + self.count[s]))

    def tangent(self):
        """Unit travel direction at every point (bright side on the left)."""
        n = self.normal
        return np.stack([n[:, 1], -n[:, 0]], axis=1)

    def lengths(self, spacing=1.0):
        """Arc length of every segment."""
        out = np.zeros(self.n_segments)
        for s in range(self.n_segments):
            p = self.xy[self.segment(s)]
            if len(p) < 2:
                continue
            d = np.hypot(*np.diff(p, axis=0).T).sum()
            if self.closed[s]:
                d += np.hypot(*(p[0] - p[-1]))
            out[s] = d
        return out


# ---------------------------------------------------------------------- #
# gradient and thresholds
# ---------------------------------------------------------------------- #
def gradient(img, sigma):
    """Gaussian-derivative gradient ``(gx, gy, magnitude)``.

    The median of each component is removed.  A gradient shared by most of the
    image is a tilt of the sample (or the slope left on the terraces of a step
    train after plane levelling), never an edge; left in, it would be counted
    as noise and lift the thresholds above the real edges.
    """
    img = np.asarray(img, np.float32)
    gx = ndi.gaussian_filter(img, sigma, order=(0, 1), mode="nearest")
    gy = ndi.gaussian_filter(img, sigma, order=(1, 0), mode="nearest")
    gx -= np.median(gx)
    gy -= np.median(gy)
    return gx, gy, np.hypot(gx, gy)


def noise_scale(mag):
    """Rayleigh scale of the gradient magnitude where there is only noise.

    Uses the lower quartile, which edges hardly touch: for pure noise the
    magnitude is Rayleigh distributed and its 25 % quantile is 0.7585 sigma.
    """
    return float(np.percentile(mag, 25) / 0.7585)


def auto_thresholds(mags, sensitivity=1.0, k_low=3.0, k_high=6.0):
    """One pair of hysteresis thresholds for a whole movie.

    ``mags`` is an iterable of gradient-magnitude images.  Thresholds sit a
    fixed number of noise sigmas above the noise floor, with a floor relative
    to the strongest edges so that noise-free data still works.
    """
    sig, top = [], []
    for m in mags:
        sig.append(noise_scale(m))
        top.append(np.percentile(m, 99.9))
    sig, top = float(np.median(sig)), float(np.median(top))
    s = max(float(sensitivity), 1e-3)
    high = max(k_high * sig, 0.08 * top) / s
    low = max(k_low * sig, 0.04 * top) / s
    return low, max(high, low * 1.0001), sig


# ---------------------------------------------------------------------- #
# pixel-level: non-maximum suppression, hysteresis, thinning, tracing
# ---------------------------------------------------------------------- #
def _bilinear(img, x, y):
    return ndi.map_coordinates(img, [y, x], order=1, mode="nearest")


def _ridge_mask(gx, gy, mag, low, high):
    H, W = mag.shape
    cand = mag > low
    ys, xs = np.nonzero(cand)
    if len(ys) == 0:
        return np.zeros_like(cand)
    m = mag[ys, xs]
    ux, uy = gx[ys, xs] / m, gy[ys, xs] / m
    m1 = _bilinear(mag, xs + ux, ys + uy)
    m2 = _bilinear(mag, xs - ux, ys - uy)
    keep = (m >= m1) & (m > m2)
    nms = np.zeros_like(cand)
    nms[ys[keep], xs[keep]] = True
    lab, n = ndi.label(nms, structure=_EIGHT)
    if n == 0:
        return nms
    peak = ndi.maximum(mag, lab, index=np.arange(1, n + 1))
    ok = np.concatenate([[False], peak > high])
    return skeletonize(ok[lab])


def _adjacency(mask):
    """Neighbour table of a thin mask, without redundant diagonal links."""
    H, W = mask.shape
    pad = np.zeros((H + 2, W + 2), bool)
    pad[1:-1, 1:-1] = mask
    ys, xs = np.nonzero(mask)
    n = len(ys)
    idx = np.full((H + 2, W + 2), -1, np.int64)
    idx[ys + 1, xs + 1] = np.arange(n)
    nb = np.full((n, 8), -1, np.int64)
    for k, (dy, dx) in enumerate(_OFFS):
        j = idx[ys + 1 + dy, xs + 1 + dx]
        if dy and dx:
            blocked = pad[ys + 1 + dy, xs + 1] | pad[ys + 1, xs + 1 + dx]
            j = np.where(blocked, -1, j)
        nb[:, k] = j
    return ys, xs, nb


def _prune_spurs(mask, spur, rounds=2):
    """Remove short side branches that hang off a junction."""
    if spur <= 0:
        return mask
    mask = mask.copy()
    for _ in range(rounds):
        ys, xs, nb = _adjacency(mask)
        deg = (nb >= 0).sum(1)
        nbl = nb.tolist()
        kill = []
        for e in np.nonzero(deg == 1)[0].tolist():
            path, prev, cur = [e], -1, e
            while True:
                if deg[cur] >= 3:
                    kill.extend(path[:-1])
                    break
                nxt = [j for j in nbl[cur] if j >= 0 and j != prev]
                if not nxt or len(path) > spur:
                    break
                prev, cur = cur, nxt[0]
                path.append(cur)
        if not kill:
            break
        mask[ys[kill], xs[kill]] = False
    return mask


def _trace(mask):
    """Split a thin mask at junctions and walk it into ordered pixel paths."""
    ys, xs, nb = _adjacency(mask)
    deg = (nb >= 0).sum(1)
    if (deg >= 3).any():
        mask = mask.copy()
        j = deg >= 3
        mask[ys[j], xs[j]] = False
        ys, xs, nb = _adjacency(mask)
        deg = (nb >= 0).sum(1)
    nbl = nb.tolist()
    n = len(ys)
    seen = np.zeros(n, bool)
    paths = []

    def walk(start):
        path, cur = [start], start
        seen[start] = True
        while True:
            for j in nbl[cur]:
                if j >= 0 and not seen[j]:
                    seen[j] = True
                    path.append(j)
                    cur = j
                    break
            else:
                return path

    for s in np.nonzero(deg == 1)[0].tolist():
        if not seen[s]:
            paths.append((walk(s), False))
    for s in np.nonzero((deg >= 2) & ~seen)[0].tolist():
        if not seen[s]:
            p = walk(s)
            closed = len(p) >= 8 and s in nbl[p[-1]]
            paths.append((p, closed))
    return [
        (np.stack([xs[p], ys[p]], axis=1).astype(np.float64), c)
        for p, c in paths
        if len(p) >= 3
    ]


# ---------------------------------------------------------------------- #
# curve-level: sub-pixel refinement, orientation, bridging, resampling
# ---------------------------------------------------------------------- #
def _subpixel(xy, gx, gy, mag):
    """Move each pixel onto the crest of the gradient ridge (parabola fit)."""
    x, y = xy[:, 0], xy[:, 1]
    g = np.stack([_bilinear(gx, x, y), _bilinear(gy, x, y)], axis=1)
    # tolerances relative to the data, so that heights stored in metres
    # (values near 1e-9) are treated like any other
    tiny = 1e-9 * float(mag.max()) if mag.size else 0.0
    gn = np.maximum(np.hypot(g[:, 0], g[:, 1]), max(tiny, np.finfo(np.float64).tiny))
    u = g / gn[:, None]
    m0 = _bilinear(mag, x, y)
    mp = _bilinear(mag, x + u[:, 0], y + u[:, 1])
    mm = _bilinear(mag, x - u[:, 0], y - u[:, 1])
    den = mm - 2 * m0 + mp
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(den < -tiny, 0.5 * (mm - mp) / den, 0.0)
    d = np.clip(d, -1.0, 1.0)
    return xy + d[:, None] * u, u


def _orient(xy, uphill):
    """Reverse the path if needed so that the bright side is on its left."""
    t = np.gradient(xy, axis=0)
    n = np.stack([-t[:, 1], t[:, 0]], axis=1)
    if (n * uphill).sum() > 0:  # normal points uphill -> flip direction
        return xy[::-1].copy()
    return xy


def _end_tangent(xy, at_end, m=4):
    m = min(m, len(xy) - 1)
    v = xy[-1] - xy[-1 - m] if at_end else xy[m] - xy[0]
    return v / (np.hypot(v[0], v[1]) + 1e-12)


def _bridge(paths, gap):
    """Join the end of one path to the start of another across small gaps.

    All paths share the bright-on-the-left orientation, so a physical edge
    that was broken by noise always continues end -> start.
    """
    open_ids = [i for i, (p, c) in enumerate(paths) if not c]
    if gap <= 0 or not open_ids:
        return paths
    starts = np.array([paths[i][0][0] for i in open_ids])
    ends = np.array([paths[i][0][-1] for i in open_ids])
    t_start = np.array([_end_tangent(paths[i][0], False) for i in open_ids])
    t_end = np.array([_end_tangent(paths[i][0], True) for i in open_ids])
    tree = cKDTree(starts)
    cands = []
    for a, near in enumerate(tree.query_ball_point(ends, gap)):
        for b in near:
            d = starts[b] - ends[a]
            dist = float(np.hypot(d[0], d[1]))
            if a == b and len(paths[open_ids[a]][0]) < max(12, 3 * gap):
                continue
            align = float(t_end[a] @ t_start[b])
            if a != b and align < 0.0:
                continue
            if dist > 1.5:
                u = d / dist
                if u @ t_end[a] < 0.3 or u @ t_start[b] < 0.3:
                    continue
            cands.append((dist * (2.0 - align), a, b))
    cands.sort()
    nxt, prv = {}, {}
    for _, a, b in cands:
        if a in nxt or b in prv:
            continue
        nxt[a], prv[b] = b, a
    out = [pc for pc in paths if pc[1]]
    done = set()
    for a in range(len(open_ids)):
        if a in prv or a in done:
            continue
        chain, cur = [], a
        while cur is not None and cur not in done:
            done.add(cur)
            chain.append(paths[open_ids[cur]][0])
            cur = nxt.get(cur)
        out.append((np.concatenate(chain), False))
    for a in range(len(open_ids)):  # whatever is left forms closed rings
        if a in done:
            continue
        chain, cur = [], a
        while cur not in done:
            done.add(cur)
            chain.append(paths[open_ids[cur]][0])
            cur = nxt[cur]
        out.append((np.concatenate(chain), True))
    return out


def _resample(xy, closed, spacing, smooth):
    if smooth > 0 and len(xy) > 4:
        xy = ndi.gaussian_filter1d(
            xy, smooth, axis=0, mode="wrap" if closed else "nearest"
        )
    pts = np.vstack([xy, xy[:1]]) if closed else xy
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    L = s[-1]
    if L <= 0:
        return xy[:1], 0.0
    n = max(int(round(L / spacing)), 2)
    u = np.arange(n) * (L / n) if closed else np.linspace(0.0, L, n + 1)
    return np.stack([np.interp(u, s, pts[:, 0]), np.interp(u, s, pts[:, 1])], 1), L


def _tangent(xy, closed):
    if closed:
        t = np.roll(xy, -1, axis=0) - np.roll(xy, 1, axis=0)
    else:
        t = np.gradient(xy, axis=0)
    return t / (np.hypot(t[:, 0], t[:, 1])[:, None] + 1e-12)


def detect_edges(img, params, grad=None):
    """Detect and link the step edges of one frame."""
    p = params
    gx, gy, mag = grad if grad is not None else gradient(img, p.sigma)
    H, W = mag.shape
    mask = _ridge_mask(gx, gy, mag, p.low, p.high)
    mask = _prune_spurs(mask, p.spur)
    paths = []
    for xy, closed in _trace(mask):
        xy, uphill = _subpixel(xy, gx, gy, mag)
        if closed:
            # orientation of a ring: use its signed area against the gradient
            t = np.roll(xy, -1, axis=0) - np.roll(xy, 1, axis=0)
            n = np.stack([-t[:, 1], t[:, 0]], axis=1)
            if (n * uphill).sum() > 0:
                xy = xy[::-1].copy()
        else:
            xy = _orient(xy, uphill)
        paths.append((xy, closed))
    paths = _bridge(paths, p.gap)

    smooth_img = ndi.gaussian_filter(np.asarray(img, np.float32), p.sigma, mode="nearest")
    reach = 3.0 * p.sigma + 1.0
    XY, NRM, STR, CON, WID, SEG, START, COUNT, CLOSED = ([] for _ in range(9))
    n_pts = 0
    for xy, closed in paths:
        xy, L = _resample(xy, closed, p.spacing, p.smooth)
        if L < p.min_length or len(xy) < 3:
            continue
        t = _tangent(xy, closed)
        nrm = np.stack([-t[:, 1], t[:, 0]], axis=1)
        x, y = xy[:, 0], xy[:, 1]
        strength = _bilinear(mag, x, y)
        hi = _bilinear(smooth_img, x - reach * nrm[:, 0], y - reach * nrm[:, 1])
        lo = _bilinear(smooth_img, x + reach * nrm[:, 0], y + reach * nrm[:, 1])
        contrast = hi - lo
        with np.errstate(divide="ignore", invalid="ignore"):
            total = contrast / (np.sqrt(2 * np.pi) * strength)
            width = np.sqrt(total**2 - p.sigma**2)  # NaN where unresolved
        XY.append(xy)
        NRM.append(nrm)
        STR.append(strength)
        CON.append(contrast)
        WID.append(width)
        SEG.append(np.full(len(xy), len(START)))
        START.append(n_pts)
        COUNT.append(len(xy))
        CLOSED.append(closed)
        n_pts += len(xy)

    def cat(parts, shape, dtype=np.float32):
        return np.concatenate(parts).astype(dtype) if parts else np.zeros(shape, dtype)

    return FrameEdges(
        xy=cat(XY, (0, 2)),
        normal=cat(NRM, (0, 2)),
        strength=cat(STR, (0,)),
        contrast=cat(CON, (0,)),
        width=cat(WID, (0,)),
        seg=cat(SEG, (0,), np.int32),
        start=np.array(START, np.int64),
        count=np.array(COUNT, np.int64),
        closed=np.array(CLOSED, bool),
        shape=(H, W),
    )
