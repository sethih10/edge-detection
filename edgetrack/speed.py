"""How fast slow steps move: one number per step, with an honest error.

Real steps move 0.001 to 0.15 px per frame while one position reading
scatters by 0.1 px or more, so the difference between two neighbouring frames
is noise.  Two measurements are made instead:

Per point (for colouring)
    the normal velocity over a window of +-W frames: ``track_edges`` with
    ``lag = W`` and ``same_edge = True``.  :func:`recommend_window` chooses W
    from the movie, :func:`slow_params` builds the settings.

Per step (the number that is reported)
    :func:`fit_tracks`.  For every followed step the displacement along its
    normal is measured in every frame against the step's own outline in a
    reference frame (never against a neighbouring step: only the same followed
    edge is looked at, as far away as ``reach``), and a straight line is
    fitted to displacement against frame number.  Its slope is the speed.  The
    standard error is taken from the scatter about the line, widened for the
    correlation between neighbouring frames, or from the disagreement between
    stretches of the step if that is larger; even and odd frames get their
    own offset, because movies made from alternating up and down scans show
    them shifted against each other.

Conventions: positions (x, y) in px, x right, y down; time in frames; a speed
is positive when the step moves along its downhill normal (it advances over
the lower terrace) and negative when it retreats.  A heading is the direction
of the downhill normal in degrees counter-clockwise from "right" as seen on
screen (90 = up).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d, median_filter

from .track import TrackParams, match

__all__ = [
    "recommend_window", "recommend_search", "slow_params", "fit_line", "fit_tracks", "floor",
    "displacement_series", "families", "family_ratio", "step_train", "surface_rate", "crossings",
]

_KIND_NAMES = {0: "line", 1: "band, lower edge", 2: "band, upper edge"}


# ====================================================================== #
# recommendations
# ====================================================================== #
def _sample_index(n, k, margin):
    lo, hi = margin, n - 1 - margin
    if hi < lo:
        return []
    return [int(i) for i in np.unique(np.linspace(lo, hi, k).astype(int))]


def recommend_window(edges, k_snr=3.0, max_window=16, probe=None, max_speed=1.0):
    """The window (+-W frames) over which a per-point speed should be measured.

    ``edges``: list of FrameEdges of consecutive analysed frames.
    The scatter of one position reading, ``sigma_pos`` (px), is taken from the
    normal displacement between frames two apart (same parity, so an even/odd
    offset does not enter); the typical speed ``v_typical`` (px/frame) is the
    upper quartile of the absolute displacement over +-``probe`` frames
    (default 20, or a quarter of the movie).  The window is the smallest W at
    which a point moving at ``v_typical`` stands ``k_snr`` noise sigmas out:

        W = k_snr * sigma_pos / (sqrt(2) * v_typical),

    limited to 1 .. ``max_window`` and to a quarter of the movie, and made
    even above 1 (both ends of the window then have the same parity).

    Returns a dict: ``window`` (int, frames), ``why`` (one sentence with the
    numbers), ``sigma_pos`` (px), ``v_typical`` and ``v_fast`` (px/frame;
    upper quartile and 99th percentile), ``noise_of_speed`` (px/frame: the
    scatter of a per-point speed measured with this window), ``limited`` (True
    when the window is the largest allowed, not the one the formula asks for).
    """
    n = len(edges)
    cap = max(1, min(int(max_window), (n - 1) // 4))
    if n < 5:
        return dict(window=1, why="The movie is too short to measure over more than one frame.",
                    sigma_pos=float("nan"), v_typical=float("nan"), v_fast=float("nan"),
                    noise_of_speed=float("nan"), limited=True)
    probe = int(probe) if probe else int(np.clip((n - 1) // 4, 2, 20))
    d2, dp = [], []
    for i in _sample_index(n, 8, probe):
        a = edges[i]
        if not a.n_points:
            continue
        if i + 2 < n:
            d2.append(match(a, edges[i + 2], 3.0)[0])
        r = min(max_speed * probe + 1.0, 6.0)
        f = match(a, edges[i + probe], r)[0]
        b = match(a, edges[i - probe], r)[0]
        dp.append((f - b) / (2.0 * probe))
    d2 = np.concatenate(d2) if d2 else np.zeros(0)
    dp = np.concatenate(dp) if dp else np.zeros(0)
    d2 = d2[np.isfinite(d2)]
    dp = np.abs(dp[np.isfinite(dp)])
    if len(d2) < 20 or len(dp) < 20:
        return dict(window=1, why="Too few edges were found again in later frames to choose a window.",
                    sigma_pos=float("nan"), v_typical=float("nan"), v_fast=float("nan"),
                    noise_of_speed=float("nan"), limited=True)
    sigma_pos = float(1.4826 * np.median(np.abs(d2 - np.median(d2))) / np.sqrt(2.0))
    v = float(np.percentile(dp, 75))
    v_fast = float(np.percentile(dp, 99))
    want = k_snr * sigma_pos / (np.sqrt(2.0) * max(v, 1e-9))
    w = int(np.clip(np.ceil(want), 1, cap))
    if w > 1 and w % 2:
        w = w + 1 if w + 1 <= cap else w - 1
    limited = want > cap
    noise = sigma_pos / (np.sqrt(2.0) * w)
    if w == 1:
        why = ("Edges typically move %.2g px per frame and one position reading scatters by %.2g px, "
               "so neighbouring frames are far enough apart." % (v, sigma_pos))
    elif limited:
        why = ("One position reading scatters by %.2f px and edges typically move only %.3f px per frame; "
               "%d frames either side is the longest window used, and a speed read over it scatters by "
               "%.3f px per frame." % (sigma_pos, v, w, noise))
    else:
        why = ("One position reading scatters by %.2f px and edges typically move %.3f px per frame, so a "
               "speed needs %d frames either side to stand %.0f times above the noise (%.3f px per frame)."
               % (sigma_pos, v, w, k_snr, noise))
    return dict(window=w, why=why, sigma_pos=sigma_pos, v_typical=v, v_fast=v_fast,
                noise_of_speed=float(noise), limited=bool(limited))


def recommend_search(edges, pairs=8, wide=4.0):
    """The farthest move per frame the follower should look for (px).

    ``edges``: list of FrameEdges of consecutive analysed frames.  The normal
    displacement between neighbouring frames is measured with a wide search
    (``wide`` px) in ``pairs`` frame pairs; the recommendation is twice its
    99th percentile, at least 1 px, and never more than a third of the typical
    distance between neighbouring edges (so a neighbour cannot be taken for
    the edge itself).

    Returns a dict: ``value`` (px per frame), ``why`` (sentence), ``p99`` (px),
    ``spacing`` (px; typical distance to the next edge of the same sense, NaN
    if unknown).
    """
    n = len(edges)
    d, gap = [], []
    for i in _sample_index(n, pairs, 0)[:-1] if n > 1 else []:
        a, b = edges[i], edges[i + 1]
        if not a.n_points or not b.n_points:
            continue
        x, j = match(a, b, wide)
        back = match(b, a, wide)[0]
        # a point whose edge is missing in b lands on a neighbour, which itself comes back elsewhere
        ok = j >= 0
        ok[ok] = np.abs(back[j[ok]] + x[ok]) < 0.5
        d.append(np.abs(x[ok]))
        gap.append(_neighbour_distance(a))
    d = np.concatenate(d) if d else np.zeros(0)
    gap = np.concatenate(gap) if gap else np.zeros(0)
    gap = gap[np.isfinite(gap)]
    if len(d) < 20:
        return dict(value=1.0, why="Too few edges were found again in the next frame; 1 px per frame is assumed.",
                    p99=float("nan"), spacing=float("nan"))
    p99 = float(np.percentile(d, 99))
    spacing = float(np.percentile(gap, 10)) if len(gap) >= 20 else float("nan")
    value = max(1.0, 2.0 * p99)
    why = "Between neighbouring frames 99 %% of edge points move less than %.2f px." % p99
    if np.isfinite(spacing) and value > spacing / 3.0:
        value = max(spacing / 3.0, 0.5)
        why += " Neighbouring edges are as close as %.0f px, so the search is kept to a third of that." % spacing
    value = float(np.round(value * 4) / 4) if value >= 1 else float(np.round(value, 2))
    return dict(value=value, why=why, p99=p99, spacing=spacing)


def _neighbour_distance(fe, far=40.0, n_sample=400):
    """Distance along the normal from sampled points to the next parallel edge (px)."""
    if fe.n_points < 10:
        return np.zeros(0)
    idx = np.unique(np.linspace(0, fe.n_points - 1, n_sample).astype(int))

    class _Probe:
        pass

    out = []
    for sgn in (4.0, -4.0):  # start 4 px to either side, so the edge itself is not the answer
        pr = _Probe()
        pr.xy = fe.xy[idx] + sgn * fe.normal[idx]
        pr.normal = fe.normal[idx] * np.sign(sgn)
        pr.n_points = len(idx)
        pr.tangent = lambda pr=pr: np.stack([pr.normal[:, 1], -pr.normal[:, 0]], axis=1)
        d = match(pr, fe, far, tube=1.0, cos_min=-2.0)[0]
        out.append(np.where(d > 0, d + 4.0, np.nan))
    return np.fmin(out[0], out[1])


def slow_params(window, max_speed=1.0, min_lifetime=5, beside=40.0, memory=15, **kw):
    """Settings with which ``edgetrack.track.track_edges`` follows slow steps.

    ``window``: W of :func:`recommend_window` (frames); ``max_speed``: farthest
    move per frame looked for (px, see :func:`recommend_search`);
    ``min_lifetime``: edges seen in fewer frames are dropped; ``beside``:
    steps running side by side within this many px stay separate steps even
    in frames in which they touch, and so do the sides of a corner;
    ``memory``: a faint stretch that drops out is recognised when it comes
    back within this many frames.  Other fields of
    ``TrackParams`` may be given by name.  Returns a ``TrackParams`` with
    ``lag = window`` and ``same_edge = True``: the per-point speed is then the
    displacement along the normal over +-W frames, measured on the same
    followed edge.
    """
    return TrackParams(max_speed=float(max_speed), lag=int(max(window, 1)), min_lifetime=int(min_lifetime),
                       same_edge=True, beside=float(beside),
                       memory=int(memory), **kw)


# ====================================================================== #
# straight-line fit
# ====================================================================== #
def fit_line(t, y, parity=True):
    """Slope of ``y`` against ``t`` by least squares, with an honest error.

    ``t``: frame numbers; ``y``: positions (px); NaN entries are ignored.
    ``parity=True`` gives even and odd frames their own offset (used only when
    ``t`` holds whole numbers of both parities and at least 8 points).
    The standard error comes from the residuals and is widened by
    sqrt((1 + r1) / (1 - r1)), where r1 is the correlation between the
    residuals of neighbouring frames: compression, slow wander and a speed
    that changes all make neighbouring frames alike, and each then counts for
    less than one independent reading.

    Returns a dict: ``v`` (px/frame), ``se`` (px/frame), ``rms`` (px, scatter
    about the line), ``n`` (points used), ``intercept`` (px, value at
    ``t0``), ``t0`` (the mean frame), ``parity_offset`` (px, even minus odd;
    0 if not fitted), ``r1``.  ``v`` and ``se`` are NaN with fewer than 5
    points.
    """
    t = np.asarray(t, np.float64)
    y = np.asarray(y, np.float64)
    ok = np.isfinite(t) & np.isfinite(y)
    t, y = t[ok], y[ok]
    n = len(t)
    out = dict(v=float("nan"), se=float("nan"), rms=float("nan"), n=int(n), intercept=float("nan"),
               t0=float(t.mean()) if n else float("nan"), parity_offset=0.0, r1=0.0)
    whole = n > 0 and np.all(t == np.round(t))
    even = (np.round(t) % 2 == 0) if whole else np.zeros(n, bool)
    use_par = bool(parity and whole and n >= 8 and even.any() and (~even).any())
    n_par = 3 if use_par else 2
    if n < n_par + 3 or np.ptp(t) <= 0:
        return out
    t0 = t.mean()
    cols = [t - t0, np.ones(n)]
    if use_par:
        cols.append(even.astype(np.float64) - even.mean())
    A = np.stack(cols, axis=1)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ coef
    s2 = float((res**2).sum() / (n - n_par))
    # correlation of residuals one frame apart (pairs across a gap are left out)
    order = np.argsort(t, kind="stable")
    ts, rs = t[order], res[order]
    step = np.diff(ts)
    near = step <= (np.min(step) if len(step) else 1.0) * 1.5
    r1 = 0.0
    if near.sum() >= 4 and rs.std() > 0:
        a, b = rs[:-1][near], rs[1:][near]
        den = float(np.sqrt((a * a).sum() * (b * b).sum()))
        r1 = float((a * b).sum() / den) if den > 0 else 0.0
    r1 = float(np.clip(r1, -0.5, 0.995))
    widen = np.sqrt(max((1.0 + r1) / (1.0 - r1), 1.0))
    se = np.sqrt(s2 / ((t - t0) ** 2).sum()) * widen
    out.update(v=float(coef[0]), se=float(se), rms=float(np.sqrt(s2)), intercept=float(coef[1]),
               parity_offset=float(coef[2]) if use_par else 0.0, r1=r1)
    return out


# ====================================================================== #
# displacement of one followed step
# ====================================================================== #
def _frame_numbers(tracking, frames=None):
    T = len(tracking.edges)
    if frames is None:
        frames = getattr(tracking, "frames", None)
    if frames is None:
        return np.arange(T, dtype=np.float64)
    frames = np.asarray(frames, np.float64)
    if len(frames) != T:
        raise ValueError("frames must give one number per analysed frame")
    return frames


def _presence(tracking, only=None):
    """track id -> list of (frame index, segment indices); ``only`` one track if given."""
    seen = {}
    if only is not None:
        rows = [(t, np.flatnonzero(st == only)) for t, st in enumerate(tracking.seg_track)]
        return {only: [(t, s) for t, s in rows if len(s)]}
    for t, st in enumerate(tracking.seg_track):
        if len(st) == 0:
            continue
        order = np.argsort(st, kind="stable")
        ids, first = np.unique(st[order], return_index=True)
        bounds = np.concatenate([first, [len(order)]])
        for k, tid in enumerate(ids):
            if tid > 0:
                seen.setdefault(int(tid), []).append((t, order[bounds[k]:bounds[k + 1]]))
    return seen


def _links(fe, segs):
    """Vertices of the given segments as links: start points, end points (float64)."""
    A, B = [], []
    for s in segs:
        sl = fe.segment(int(s))
        p = fe.xy[sl].astype(np.float64)
        if len(p) < 2:
            continue
        if fe.closed[int(s)]:
            A.append(p)
            B.append(np.roll(p, -1, axis=0))
        else:
            A.append(p[:-1])
            B.append(p[1:])
    if not A:
        return np.zeros((0, 2)), np.zeros((0, 2))
    return np.concatenate(A), np.concatenate(B)


def _reference(fe, segs, smooth=6.0, max_points=160):
    """Reference points of a step in one frame: positions, ray directions, weights.

    The ray of a point is the normal smoothed along the step over ``smooth``
    px, so that a short jog in the step does not send its ray along the step;
    the weight is the length the point stands for when seen along its ray.
    """
    P, N, W = [], [], []
    for s in segs:
        s = int(s)
        sl = fe.segment(s)
        p = fe.xy[sl].astype(np.float64)
        n = fe.normal[sl].astype(np.float64)
        if len(p) < 3:
            continue
        sg = min(smooth, len(p) / 8.0)
        ns = gaussian_filter1d(n, sg, axis=0, mode="wrap" if fe.closed[s] else "nearest") if sg > 0.3 else n
        ns = ns / (np.hypot(ns[:, 0], ns[:, 1])[:, None] + 1e-12)
        P.append(p)
        N.append(ns)
        W.append(np.clip((n * ns).sum(1), 0.0, 1.0))
    if not P:
        return None
    P, N, W = np.concatenate(P), np.concatenate(N), np.concatenate(W)
    stride = int(np.ceil(len(P) / float(max_points)))
    if stride > 1:
        P, N, W = P[::stride], N[::stride], W[::stride]
    if W.sum() <= 0:
        return None
    return P, N, W


def _ray_hits(P, N, A, B, expect, reach, cos_min):
    """Where the rays ``P + d N`` meet the links ``A -> B`` of the same step.

    Of all crossings with a link whose normal agrees with the ray (within
    ``cos_min``) and with ``|d| <= reach``, the one nearest to ``expect`` (the
    last known displacement of that point) is taken.  Returns ``d`` per ray,
    NaN where there is none.
    """
    n = len(P)
    d_out = np.full(n, np.nan)
    if n == 0 or len(A) == 0:
        return d_out
    # links that can be reached at all
    lo, hi = P.min(0) - (reach + 2.0), P.max(0) + (reach + 2.0)
    keep = (A[:, 0] >= lo[0]) & (A[:, 0] <= hi[0]) & (A[:, 1] >= lo[1]) & (A[:, 1] <= hi[1])
    A, B = A[keep], B[keep]
    if len(A) == 0:
        return d_out
    Tx, Ty = N[:, 1], -N[:, 0]  # lateral axis of every ray (the step's travel direction)
    ax, ay = A[None, :, 0] - P[:, None, 0], A[None, :, 1] - P[:, None, 1]
    bx, by = B[None, :, 0] - P[:, None, 0], B[None, :, 1] - P[:, None, 1]
    la = ax * Tx[:, None] + ay * Ty[:, None]
    lb = bx * Tx[:, None] + by * Ty[:, None]
    ln = np.hypot(B[:, 0] - A[:, 0], B[:, 1] - A[:, 1])[None, :] + 1e-12
    cross = (la <= 0) & (lb > 0) & ((lb - la) > cos_min * ln)
    i, j = np.nonzero(cross)
    if len(i) == 0:
        return d_out
    f = -la[i, j] / (lb[i, j] - la[i, j])
    da = ax[i, j] * N[i, 0] + ay[i, j] * N[i, 1]
    db = bx[i, j] * N[i, 0] + by[i, j] * N[i, 1]
    d = da + f * (db - da)
    ok = np.abs(d) <= reach
    i, d = i[ok], d[ok]
    if len(i) == 0:
        return d_out
    cost = np.abs(d - expect[i])
    order = np.lexsort((cost, i))
    i, d = i[order], d[order]
    first = np.concatenate([[True], i[1:] != i[:-1]])
    d_out[i[first]] = d[first]
    return d_out


def _wmedian(x, w):
    """Weighted median of ``x`` (weights ``w`` >= 0, not all 0)."""
    order = np.argsort(x, kind="stable")
    cw = np.cumsum(w[order])
    return float(x[order][min(int(np.searchsorted(cw, 0.5 * cw[-1])), len(x) - 1)])


def _level(d, W, keep=1.5):
    """Where the step stands in one frame, from the displacements ``d`` of its rays.

    The weighted median, then the weighted mean of the rays within ``keep`` px
    (or three robust spreads, at most ``3 * keep``) of it: a few rays that
    landed on something else cannot pull the reading, and the rays that agree
    are averaged as before.  Returns NaN when no ray has a value.
    """
    ok = np.isfinite(d) & (W > 0)
    if not ok.any():
        return float("nan")
    x, w = d[ok], W[ok]
    med = _wmedian(x, w)
    spread = 1.4826 * _wmedian(np.abs(x - med), w)
    near = np.abs(x - med) <= min(max(keep, 3.0 * spread), 3.0 * keep)
    return float((w[near] * x[near]).sum() / w[near].sum())


def _follow_one(tracking, present, reach=30.0, max_angle=50.0, hold=5, min_cover=0.5, jump=1.5, max_move=None):
    """Displacement of one step along its normal in every frame it is seen.

    ``present``: list of (frame index, segment indices).  ``jump``: how far
    (px) a ray's reading may differ from where it is expected (its last reading,
    moved on with the whole step), beyond ``max_move`` px per analysed frame
    since the last reading, counted for at most 2 frames (default: the tracker's
    ``max_speed``).  A crossing farther away is another line that the follower took for this step in that
    frame, and is not used; a frame whose whole reading jumps that far is not
    used either.  When the step cannot be tied for more than ``3 * hold``
    frames, it is taken up again as a new *piece*, with its own zero: the
    pieces are then joined end to end (:func:`_join_pieces`), never averaged
    across the break.

    Returns ``(index, disp, cover, n_ref, detail, piece)``: frame indices,
    displacement (px, 0 in the reference frame of its piece, NaN where the step
    could not be tied), the share of the reference outline found in each
    frame, how many reference outlines were needed (1 = the whole life is
    measured against one frame), ``detail`` for :func:`_along_error`
    (``(rows, D)``: the displacement of every reference point in the frames
    measured against the first outline; ``rows[0]`` is the reference frame) and
    the piece number of every frame (0 = the piece of the reference frame).
    """
    cos_min = float(np.cos(np.deg2rad(max_angle)))
    if max_move is None:
        max_move = float(getattr(tracking.params, "max_speed", 6.0) or 6.0)
    edges = tracking.edges
    m = len(present)
    idx = np.array([t for t, _ in present], int)
    disp = np.full(m, np.nan)
    cover = np.zeros(m)
    piece = np.zeros(m, int)
    # reference: the frame of the middle third in which the step is longest
    size = np.array([int(edges[t].count[s].sum()) for t, s in present])
    a, b = m // 3, max(m - m // 3, m // 3 + 1)
    k0 = a + int(np.argmax(size[a:b]))
    n_ref = 1
    disp[k0], cover[k0] = 0.0, 1.0
    rows, detail = [k0], []
    for direction in (+1, -1):
        ref = _reference(edges[present[k0][0]], present[k0][1])
        if ref is None:
            break
        P, N, W = ref
        if not detail:
            detail.append(np.zeros(len(P)))
        last = np.zeros(len(P))  # last reading of every ray (against the current reference)
        base = np.zeros(len(P))  # where the whole step stood at that reading
        age = np.zeros(len(P), int)
        level, t_level = 0.0, idx[k0]  # where the step stood in the last frame used
        offset, good, ref_k, misses, pid = 0.0, k0, k0, 0, 0
        k = k0 + direction
        while 0 <= k < m:
            t, segs = present[k]
            A, B = _links(edges[t], segs)
            tol = jump + max_move * min(abs(t - t_level), 2)
            expect = last + (level - base)
            d = _ray_hits(P, N, A, B, expect, reach, cos_min)
            d[np.abs(d - expect) > tol] = np.nan
            ok = np.isfinite(d)
            c = float(W[ok].sum() / W.sum())
            if c < min_cover and good != ref_k:
                # the outline has moved or changed too much: take a new reference from the
                # last frame that was well connected, and try this frame again
                new = _reference(edges[present[good][0]], present[good][1])
                if new is not None:
                    P2, N2, W2 = new
                    d2 = _ray_hits(P2, N2, A, B, np.zeros(len(P2)), reach, cos_min)
                    d2[np.abs(d2) > jump + max_move * min(abs(t - idx[good]), 2)] = np.nan
                    ok2 = np.isfinite(d2)
                    c2 = float(W2[ok2].sum() / W2.sum())
                    if c2 > c:
                        P, N, W, d, ok, c = P2, N2, W2, d2, ok2, c2
                        last, base, age = np.zeros(len(P)), np.zeros(len(P)), np.zeros(len(P), int)
                        expect = np.zeros(len(P))
                        offset, level, t_level = float(disp[good]), 0.0, idx[good]
                        ref_k = good
                        n_ref += 1
            new_level = float("nan")
            if c >= 0.5 * min_cover and ok.any():
                use = ok | (age < hold)
                new_level = _level(np.where(ok, d, expect)[use], W[use])
                fresh = _level(d, W)  # the rays read in this frame alone must agree too
                if not (abs(new_level - level) <= tol and abs(fresh - level) <= tol):
                    new_level = float("nan")  # the whole reading jumps: something else was read
            if np.isfinite(new_level):
                last[ok], base[ok], age[ok] = d[ok], new_level, 0
                age[~ok] += 1
                level, t_level = new_level, t
                if ref_k == k0 and pid == 0:
                    rows.append(k)
                    detail.append(np.where(ok, d, np.nan))
                disp[k], cover[k], piece[k] = offset + new_level, c, pid
                if c >= min_cover:
                    good = k
                misses = 0
            else:
                age += 1
                misses += 1
                if misses > 3 * hold:
                    # lost: what lies beyond cannot be tied to this piece; take the step up
                    # again, from the first frame that was lost, as a new piece with its own zero
                    back = k - direction * (misses - 1)
                    new = _reference(edges[present[back][0]], present[back][1])
                    if new is not None:
                        k = back
                        t = present[k][0]
                        P, N, W = new
                        last, base, age = np.zeros(len(P)), np.zeros(len(P)), np.zeros(len(P), int)
                        offset, level, t_level, misses = 0.0, 0.0, t, 0
                        pid += direction
                        good = ref_k = k
                        n_ref += 1
                        disp[k], cover[k], piece[k] = 0.0, 1.0, pid
            k += direction
    return idx, disp, cover, n_ref, (np.array(rows), np.array(detail) if detail else np.zeros((1, 0))), piece


def _along_error(t, detail, span, pieces=8, shortest=10):
    """Standard error of a step's speed from the disagreement along the step.

    The outline is divided into up to ``pieces`` stretches of at least
    ``shortest`` reference points, the slope of each is fitted on its own, and
    the error of their mean is returned (px/frame; NaN when the step is too
    short for 3 stretches).  It catches what the scatter in time cannot show: a
    particle, a neighbouring line or the pixel grid that pulls on one stretch
    all the time.  ``t``: frame numbers of the rows of ``detail``; ``span``:
    frames between the ends of the whole fit (a shorter ``detail`` is scaled).
    """
    rows, D = detail
    n, m = D.shape
    k = min(pieces, m // shortest)
    if n < 8 or k < 3:
        return float("nan")
    order = np.argsort(rows)
    t, D = np.asarray(t, np.float64)[order], D[order]
    own = np.isfinite(D)
    slopes = []
    for part in np.array_split(np.arange(m), k):
        ok = own[:, part].sum(1) >= 0.5 * len(part)
        if ok.sum() < 8 or np.ptp(t[ok]) < 0.5 * np.ptp(t):
            continue
        x, has = np.where(own[:, part], D[:, part], 0.0)[ok], own[:, part][ok]
        mean = x.sum(0) / np.maximum(has.sum(0), 1)
        y = np.where(has, x - mean, 0.0).sum(1) / has.sum(1)
        slopes.append(np.polyfit(t[ok] - t[ok].mean(), y, 1)[0])
    if len(slopes) < 3:
        return float("nan")
    share = np.ptp(t) / span if span > 0 else 1.0
    return float(np.std(slopes, ddof=1) / np.sqrt(len(slopes)) * min(share, 1.0))


def _clean_series(t, disp, piece, smallest=1.0, k=6.0, width=9):
    """Single wrong readings out, jumps made into breaks.

    A reading farther than ``max(smallest, k * noise)`` px from the running
    median of ``width`` frames is another line read for this step in that
    frame: it is dropped.  Where the running median itself jumps by that much
    between two neighbouring readings (beyond the step's own typical move), the
    step was taken for another line from there on: a new piece begins.
    ``noise`` is the robust scatter of the readings about the running median.
    Returns ``(disp, piece, v)`` with pieces numbered 0, 1 ... in time order
    and ``v`` the typical move per frame (px, median over neighbouring readings).
    """
    disp, piece = disp.copy(), piece.copy()
    ok = np.flatnonzero(np.isfinite(disp))
    if len(ok) < 2 * width:
        return disp, piece, 0.0
    ok = ok[np.argsort(t[ok], kind="stable")]
    tt, x, pc = t[ok], disp[ok], piece[ok]
    res = x - median_filter(x, size=width, mode="nearest")
    noise = 1.4826 * float(np.median(np.abs(res - np.median(res))))
    thr = max(smallest, k * noise)
    bad = np.abs(res) > thr
    disp[ok[bad]] = np.nan
    ok, tt, x, pc = ok[~bad], tt[~bad], x[~bad], pc[~bad]
    if len(ok) < 2:
        return disp, piece, 0.0
    med = median_filter(x, size=width, mode="nearest")
    dt, dm = np.diff(tt), np.diff(med)
    same = pc[1:] == pc[:-1]
    v = float(np.median((dm / np.maximum(dt, 1e-9))[same])) if same.any() else 0.0
    cut = ~same | (np.abs(dm - v * dt) > thr)
    piece[ok] = np.concatenate([[0], np.cumsum(cut)])
    return disp, piece, v


def _join_pieces(t, disp, piece, v, m=5):
    """Move every piece so that it continues the one before it (levelling the jumps).

    The jump at a break is the median of the first ``m`` readings of the new
    piece minus that of the last ``m`` readings of the old one, less the
    typical move ``v`` (px per frame) over the frames between them.  Returns the
    levelled displacement and the jumps (px).
    """
    ok = np.flatnonzero(np.isfinite(disp))
    ok = ok[np.argsort(t[ok], kind="stable")]
    out, jumps = disp.copy(), []
    names = list(dict.fromkeys(piece[ok].tolist()))  # pieces in time order
    total = 0.0
    for a, b in zip(names[:-1], names[1:]):
        ia, ib = ok[piece[ok] == a][-m:], ok[piece[ok] == b][:m]
        j = float(np.median(disp[ib]) - np.median(disp[ia]) - v * (np.median(t[ib]) - np.median(t[ia])))
        jumps.append(j)
        total += j
        out[piece == b] = disp[piece == b] - total
    return out, jumps


def _fit_step(tracking, present, fr, reach, max_angle, between=None, shortest_piece=5):
    """Follow one step and fit its line.  Returns ``(idx, disp, cover, n_ref, fit)``.

    ``fit`` is the dict of :func:`fit_line` with more entries: ``se_time``
    and ``se_along`` (``se`` is the larger of the two), ``n_pieces`` and
    ``breaks`` (frame numbers at which a piece begins that could not be tied
    to the one before), ``jump`` (largest offset between pieces, px) and
    ``reference_frame``.  ``disp`` is levelled: every piece is moved by its
    fitted offset, so that the pieces join and the fitted line runs through
    them; pieces of fewer than ``shortest_piece`` frames are left out (NaN).
    """
    idx, disp, cover, n_ref, detail, piece = _follow_one(tracking, present, reach, max_angle)
    t = fr[idx]
    disp, piece, v = _clean_series(t, disp, piece)
    ok = np.isfinite(disp)
    names, counts = np.unique(piece[ok], return_counts=True)
    for q, c in zip(names, counts):
        if c < shortest_piece and c < counts.max():
            disp[piece == q] = np.nan
    disp, jumps = _join_pieces(t, disp, piece, v)
    use = _within(t, between)
    ok = np.isfinite(disp)
    fit = fit_line(t[use], disp[use])
    order = np.argsort(t[ok], kind="stable")
    pt, pp = t[ok][order], piece[ok][order]
    fit["breaks"] = [float(x) for x in pt[1:][pp[1:] != pp[:-1]]]
    fit["n_pieces"] = len(fit["breaks"]) + 1 if ok.any() else 0
    fit["jump"] = float(np.max(np.abs(jumps))) if jumps else 0.0
    fit["reference_frame"] = float(t[detail[0][0]])
    fit["se_time"], fit["se_along"] = fit["se"], float("nan")
    if np.isfinite(fit["v"]):
        keep = use[detail[0]]
        good = use & np.isfinite(disp)
        fit["se_along"] = _along_error(t[detail[0]][keep], (detail[0][keep], detail[1][keep]), np.ptp(t[good]))
        fit["se"] = float(np.nanmax([fit["se_time"], fit["se_along"]]))
    return idx, disp, cover, n_ref, fit


def _heading(nx, ny):
    """Direction of a normal in degrees counter-clockwise from right (y is down on screen)."""
    return float(np.degrees(np.arctan2(-ny, nx)) % 360.0)


def _segment_lengths(fe):
    """Arc length of every segment of a frame (px), vectorised."""
    if fe.n_segments == 0:
        return np.zeros(0)
    d = np.diff(fe.xy.astype(np.float64), axis=0)
    step = np.hypot(d[:, 0], d[:, 1])
    same = fe.seg[1:] == fe.seg[:-1]
    out = np.bincount(fe.seg[:-1][same], weights=step[same], minlength=fe.n_segments)
    for s in np.flatnonzero(fe.closed):
        sl = fe.segment(int(s))
        out[s] += float(np.hypot(*(fe.xy[sl][0] - fe.xy[sl][-1])))
    return out


def _within(t, between):
    """True for the frames of ``t`` between two frame numbers (inclusive; None = all)."""
    if between is None:
        return np.ones(len(t), bool)
    return (t >= between[0]) & (t <= between[1])


def displacement_series(tracking, track_id, frames=None, reach=30.0, max_angle=50.0, between=None):
    """Position of one followed step against time, with the fitted line.

    ``tracking``: the result of ``track_edges``; ``track_id``: the step;
    ``frames``: frame number of every analysed frame (default: those stored in
    the tracking, else 0, 1, 2 ...); ``reach``: how far from its reference
    outline the step is looked for (px; only the same followed step is looked
    at, so this may be generous); ``between``: ``(first, last)`` frame numbers
    the line is fitted to (default: the whole life).

    Returns a dict for the plot "position against time":
      frame         frame numbers in which the step is seen
      displacement  px along the step's downhill normal, relative to the
                    reference frame (positive = advanced); NaN where the step
                    could not be tied to the reference.  A step followed in
                    pieces (see ``breaks``) has every later piece moved by its
                    fitted offset, so that the pieces join
      fitted        the fitted straight line at those frames (with the
                    even/odd offset left out, so it is a line)
      residual      displacement minus the full fit (px)
      cover         share of the reference outline found in each frame
      fit           the dict of :func:`fit_line` (``v`` = speed in px/frame,
                    ``se``, ``rms``, ``n``, ``parity_offset`` ...; ``se_time``
                    and ``se_along`` are the two errors ``se`` is the larger of)
      reference_frame   frame number the displacement is measured from
      n_references  1 if the whole life is measured against one frame
      breaks        frame numbers at which the step could not be tied to
                    the frames before and was taken up again as a new piece
                    (empty for a step followed in one piece)
    """
    fr = _frame_numbers(tracking, frames)
    present = _presence(tracking, int(track_id)).get(int(track_id), [])
    if not present:
        e = np.zeros(0)
        return dict(frame=e, displacement=e, fitted=e, residual=e, cover=e, fit=fit_line(e, e),
                    reference_frame=None, n_references=0, breaks=[])
    idx, disp, cover, n_ref, fit = _fit_step(tracking, present, fr, reach, max_angle, between)
    t = fr[idx]
    use = _within(t, between)
    fitted = fit["intercept"] + fit["v"] * (t - fit["t0"])
    whole = np.all(t == np.round(t))
    even = (np.round(t) % 2 == 0) if whole else np.zeros(len(t), bool)
    ok = np.isfinite(disp) & use
    par = fit["parity_offset"] * (even.astype(float) - (even[ok].mean() if ok.any() else 0.0))
    return dict(frame=t, displacement=disp, fitted=fitted, residual=disp - fitted - par, cover=cover, fit=fit,
                reference_frame=fit["reference_frame"], n_references=int(n_ref), breaks=list(fit["breaks"]))


# ====================================================================== #
# the table of steps
# ====================================================================== #
_COLUMNS = [
    "step", "kind", "polarity", "heading_deg", "speed", "se", "n_frames", "first_frame", "last_frame",
    "scatter", "length_px", "quality", "reason", "below_limit", "x_px", "y_px", "straightness",
    "speed_early", "speed_late", "parity_offset", "seen_share", "closed", "steady", "se_reading",
]


def _wander(t, disp, fit):
    """How far a step leaves its fitted line, apart from the noise (px).

    Returns ``(wander, noise)``: the rms of the residual averaged over about a
    twelfth of the life (5 frames or more), and the robust scatter of single
    readings about that average.
    """
    ok = np.isfinite(disp)
    n = int(ok.sum())
    if n < 12 or not np.isfinite(fit["v"]):
        return float("nan"), float("nan")
    t = t[ok]
    par = fit["parity_offset"] * (np.round(t) % 2 == 0)
    res = disp[ok] - fit["v"] * (t - fit["t0"]) - par
    res = res - res.mean()
    smooth = gaussian_filter1d(res, max(n / 30.0, 2.0), mode="nearest")
    rest = res - smooth
    return float(np.sqrt((smooth**2).mean())), float(1.4826 * np.median(np.abs(rest - np.median(rest))))


def fit_tracks(tracking, frames=None, min_frames=12, reach=30.0, max_angle=50.0, picture_speed=None,
               between=None, progress=None):
    """One row per followed step: how fast it moves, with error and quality.

    Inputs
        ``tracking``    result of ``edgetrack.track.track_edges`` (any kind of
                        movie: lines, height, outlines of domains).
        ``frames``      frame number of every analysed frame, when frames were
                        left out (default: stored in the tracking, else 0, 1 ...).
        ``min_frames``  steps seen in fewer frames get no speed (quality Poor).
        ``reach``       how far from its reference outline a step is looked
                        for (px).  Only the same followed step is looked at.
        ``picture_speed``  how fast the whole picture moves (px/frame), if
                        known; it enters the floor (see :func:`floor`).
        ``between``     ``(first, last)`` frame numbers: only this part of the
                        movie enters the fits (default: all).
        ``progress(done, total)``  called once per step.

    Output: a pandas DataFrame sorted by step number, with columns
        step          number of the followed step (the tracker's id)
        kind          "line", "band, lower edge", "band, upper edge" or "edge"
        polarity      +1 bright line, -1 dark line, 0 not a line
        heading_deg   direction of the downhill normal, degrees counter-
                      clockwise from right (NaN for closed outlines)
        speed         px per frame, slope of displacement along the normal
                      against frame; positive = advancing, negative = retreating
        se            its standard error (px per frame): the larger of the error
                      from the scatter in time (:func:`fit_line`) and the error
                      from the disagreement between stretches of the step
        n_frames      frames that entered the fit
        first_frame, last_frame   frame numbers between which it is seen
        scatter       rms of the points about the fitted line (px)
        length_px     mean length of the step (px)
        quality       "Good", "Check" or "Poor"; ``reason`` says why
        below_limit   True when the speed cannot be told from zero: |speed| is
                      under the floor of the movie or under twice its own
                      error (``se``; ``se_reading`` for a step that does not
                      move evenly).  Show "below limit", not a number
        steady        False when the step leaves the fitted line by more than
                      0.5 px rms and three times the scatter of its readings:
                      the speed is then an average of different speeds, and its
                      error says how badly one number describes the motion
        se_reading    the part of the error that comes from reading the
                      positions alone, unevenness left out (px per frame)
        x_px, y_px    mean position (for a label)
        straightness  1 for a straight step, near 0 for a closed outline
        speed_early, speed_late   speed in the first and second half of its life
        parity_offset even-minus-odd frame offset found in the fit (px)
        seen_share    share of the frames between first and last in which it is seen
        closed        True for a closed outline (island, pit, domain)
    ``table.attrs["floor"]`` holds the dict of :func:`floor`.
    """
    fr = _frame_numbers(tracking, frames)
    seen = _presence(tracking)
    edges = tracking.edges
    seg_len = {}
    rows = []
    ids = sorted(tracking.tracks)
    for done, tid in enumerate(ids):
        if progress:
            progress(done + 1, len(ids))
        present = seen.get(tid, [])
        if between is not None:
            present = [(t, s) for t, s in present if between[0] <= fr[t] <= between[1]]
        if not present:
            continue
        idx = np.array([t for t, _ in present], int)
        # geometry: length, position, direction (every frame for the length, a sample for the rest)
        length = 0.0
        for t, segs in present:
            if t not in seg_len:
                seg_len[t] = _segment_lengths(edges[t])
            length += float(seg_len[t][segs].sum())
        length /= len(present)
        nsum, psum, npts = np.zeros(2), np.zeros(2), 0
        kinds, pols, closed = [], [], False
        for t, segs in present[:: max(len(present) // 12, 1)]:
            fe = edges[t]
            for s in segs:
                sl = fe.segment(int(s))
                nsum += fe.normal[sl].sum(0)
                psum += fe.xy[sl].sum(0)
                npts += sl.stop - sl.start
                closed = closed or bool(fe.closed[int(s)])
            if hasattr(fe, "kind"):
                kinds += [int(k) for k in fe.kind[segs]]
                pols += [int(k) for k in fe.polarity[segs]]
        straight = float(np.hypot(*nsum) / max(npts, 1))
        heading = _heading(nsum[0], nsum[1]) if straight > 0.3 else float("nan")
        kind = _KIND_NAMES.get(int(np.bincount(kinds).argmax()), "edge") if kinds else "edge"
        pol = int(np.sign(np.sum(pols))) if pols else 0
        life = fr[idx[-1]] - fr[idx[0]] + 1
        row = dict(step=int(tid), kind=kind, polarity=pol, heading_deg=heading, speed=np.nan, se=np.nan,
                   n_frames=0, first_frame=fr[idx[0]], last_frame=fr[idx[-1]], scatter=np.nan,
                   length_px=length, quality="Poor", reason="", below_limit=False,
                   x_px=float(psum[0] / max(npts, 1)), y_px=float(psum[1] / max(npts, 1)),
                   straightness=straight, speed_early=np.nan, speed_late=np.nan, parity_offset=0.0, se_reading=np.nan,
                   seen_share=float(len(present) / max(life, 1)), closed=closed)
        if len(present) < min_frames:
            row["reason"] = "seen in only %d frame%s" % (len(present), "" if len(present) == 1 else "s")
            rows.append(row)
            continue
        _, disp, cover, n_ref, fit = _fit_step(tracking, present, fr, reach, max_angle)
        t = fr[idx]
        ok = np.isfinite(disp)
        row.update(speed=fit["v"], se=fit["se"], n_frames=int(fit["n"]), scatter=fit["rms"],
                   parity_offset=fit["parity_offset"])
        if ok.sum() >= 16:
            mid = np.median(t[ok])
            e, l = fit_line(t[ok & (t <= mid)], disp[ok & (t <= mid)]), fit_line(t[ok & (t > mid)], disp[ok & (t > mid)])
            row.update(speed_early=e["v"], speed_late=l["v"], _se_early=e["se"], _se_late=l["se"], _mid=float(mid))
        row["_tied"] = float(ok.sum() / len(disp))
        row["_pieces"], row["_breaks"], row["_jump"] = fit["n_pieces"], fit["breaks"], fit["jump"]
        row["_wander"], row["_noise"] = _wander(t, disp, fit)
        if np.isfinite(row["_noise"]):
            white = row["_noise"] / np.sqrt(((t[ok] - t[ok].mean()) ** 2).sum())
            row["se_reading"] = float(np.nanmax([white, fit["se_along"]]))
        rows.append(row)
    table = pd.DataFrame(rows)
    if len(table):
        for c in ("_wander", "_noise"):
            if c not in table:
                table[c] = np.nan
        with np.errstate(invalid="ignore"):
            table["steady"] = ~((table["_wander"] > 0.5) & (table["_wander"] > 3.0 * table["_noise"]))
        table.loc[~np.isfinite(table["speed"]), "steady"] = False
    if not len(table):
        table = pd.DataFrame(columns=_COLUMNS)
        table.attrs["floor"] = floor(table, picture_speed)
        return table
    fl = floor(table, picture_speed)
    lim = fl["value"]
    quality, reason = [], []
    for r in table.to_dict("records"):
        q, why = r["quality"], r["reason"]
        if not why:
            if not np.isfinite(r["speed"]) or not np.isfinite(r["se"]):
                q, why = "Poor", "could not be followed against its own outline"
            else:
                q, why = "Good", "followed in %d frames, straight-line fit" % r["n_frames"]
                notes = []
                early, late = r.get("speed_early", np.nan), r.get("speed_late", np.nan)
                if r.get("_pieces", 1) > 1:
                    b = r["_breaks"]
                    notes.append("followed in %d pieces that do not join (from frame %s; %.1f px apart): parts of "
                                 "another line may have been taken for it" % (r["_pieces"], ", ".join(
                                     "%d" % x for x in b[:3]) + (" ..." if len(b) > 3 else ""), r["_jump"]))
                if not r["steady"]:
                    if np.isfinite(early) and np.isfinite(late):
                        notes.append("does not move evenly: %+.3f px per frame up to frame %d, %+.3f after"
                                     % (early, int(round(r["_mid"])), late))
                    else:
                        notes.append("does not move evenly (leaves the line by %.1f px)" % r["_wander"])
                if np.isfinite(r["straightness"]) and r["straightness"] < 0.75 and not r["closed"]:
                    notes.append("bends: its parts face different directions")
                if r.get("_tied", 1.0) < 0.8:
                    notes.append("tied to its outline in only %.0f %% of its frames" % (100 * r["_tied"]))
                if r["seen_share"] < 0.7:
                    notes.append("seen in only %.0f %% of frames %d to %d"
                                 % (100 * r["seen_share"], int(r["first_frame"]), int(r["last_frame"])))
                if r["length_px"] < 20:
                    notes.append("short (%.0f px)" % r["length_px"])
                if notes:
                    q, why = "Check", "; ".join(notes)
        quality.append(q)
        reason.append(why)
    table["quality"], table["reason"] = quality, reason
    # for a step that does not move evenly ``se`` describes the unevenness, not the reading error
    own = 2.0 * np.where(table["steady"], table["se"], table["se_reading"])
    table["below_limit"] = table["speed"].abs() < (np.maximum(own, lim) if np.isfinite(lim) else own)
    table.loc[~np.isfinite(table["speed"]), "below_limit"] = False
    for c in ("first_frame", "last_frame"):
        if np.all(table[c] == np.round(table[c])):
            table[c] = table[c].astype(int)
    table = table[_COLUMNS].sort_values("step").reset_index(drop=True)
    table.attrs["floor"] = fl
    return table


def floor(table, picture_speed=None, k=2.0):
    """The smallest speed that can be told from zero in this movie (px/frame).

    ``table``: the result of :func:`fit_tracks`.  The floor is ``k`` (2) times
    the typical standard error: the median over the steps seen in at least
    half as many frames as the longest-lived one.  Steps that do not move
    evenly (``steady`` False) are left out, since their error tells how the
    motion changes, not how well it was measured; with fewer than 3 others the
    reading errors (``se_reading``) are used instead.  If ``picture_speed`` (how
    fast the whole picture moves, px/frame) is given and larger, it is the
    floor: a step cannot be said to move slower than the picture drifts.

    Returns a dict: ``value`` (px/frame; NaN when no step has an error),
    ``why`` (sentence), ``typical_se`` (px/frame), ``n`` (steps it rests on),
    ``from`` ("error" or "picture").
    """
    se = np.asarray(table["se"], float) if len(table) else np.zeros(0)
    nf = np.asarray(table["n_frames"], float) if len(table) else np.zeros(0)
    ok = np.isfinite(se) & (se > 0)
    if not ok.any():
        return dict(value=float("nan"), why="No step was followed long enough to give an error.",
                    typical_se=float("nan"), n=0, **{"from": "error"})
    long_ = ok & (nf >= 0.5 * nf[ok].max())
    if "steady" in table:
        even = ok & np.asarray(table["steady"], bool)
        if even.sum() >= 3:
            longest = even & (nf >= 0.5 * nf[ok].max())
            long_ = longest if longest.sum() >= 3 else even & (nf >= np.sort(nf[even])[-3])
        elif "se_reading" in table:
            rd = np.asarray(table["se_reading"], float)
            if (long_ & np.isfinite(rd)).any():
                se, long_ = rd, long_ & np.isfinite(rd)
    typ = float(np.median(se[long_]))
    value, src = k * typ, "error"
    why = ("A step followed through the movie has a speed error of about %.2g px per frame; "
           "less than %.0f times that (%.2g) cannot be told from standing still."
           % (typ, k, value))
    if picture_speed is not None and np.isfinite(picture_speed) and abs(picture_speed) > value:
        value, src = float(abs(picture_speed)), "picture"
        why = ("The whole picture moves %.2g px per frame; a step slower than that cannot be told from "
               "standing still (the fits alone would resolve %.2g)." % (value, k * typ))
    return dict(value=float(value), why=why, typical_se=typ, n=int(long_.sum()), **{"from": src})


# ====================================================================== #
# directions
# ====================================================================== #
def families(table, use=("Good", "Check"), width=12.0, min_share=0.01, max_families=6, spread=30.0,
             min_life=0.2):
    """Group steps by the direction they face, and give each group its speed.

    ``table``: the result of :func:`fit_tracks`.  ``use``: quality marks that
    take part.  The headings are smoothed on the circle with a bell of
    ``width`` degrees (each step weighted by its length times its frames);
    every peak holding at least ``min_share`` of the weight is a family, and a
    step belongs to the family whose peak it is nearest to along the density
    (the valleys are the borders) unless it faces more than ``spread`` degrees
    away from it.  Steps seen in fewer than ``min_life`` of the frames of the
    longest-lived one are left out: their speeds are mostly error.

    Returns ``(fam, labels)``:
      fam     DataFrame, one row per family, sorted by heading: ``family``
              (1, 2 ...), ``heading_deg`` (weighted circular mean),
              ``heading_sd`` (degrees), ``n`` (steps), ``speed_mean`` and
              ``speed_sd`` (px/frame, over steps, unweighted), ``speed_median``,
              ``speed_weighted`` (mean weighted by length x frames),
              ``length_px`` (summed mean lengths)
      labels  integer array aligned with ``table``: the family of every step,
              0 for steps that take no part (no heading, no speed, quality
              not in ``use``, too short-lived, or facing no family's way)
    The program does not name a family; that is for the user.
    """
    cols = ["family", "heading_deg", "heading_sd", "n", "speed_mean", "speed_sd", "speed_median",
            "speed_weighted", "length_px"]
    labels = np.zeros(len(table), int)
    if not len(table):
        return pd.DataFrame(columns=cols), labels
    h = np.asarray(table["heading_deg"], float)
    v = np.asarray(table["speed"], float)
    w = np.asarray(table["length_px"], float) * np.maximum(np.asarray(table["n_frames"], float), 1.0)
    take = np.isfinite(h) & np.isfinite(v) & np.isin(np.asarray(table["quality"]), list(use)) & (w > 0)
    if take.any():
        nf = np.asarray(table["n_frames"], float)
        take &= nf >= min_life * nf[take].max()
    if not take.any():
        return pd.DataFrame(columns=cols), labels
    grid = np.arange(360)
    hist = np.bincount(np.round(h[take]).astype(int) % 360, weights=w[take], minlength=360)
    dens = gaussian_filter1d(hist, width / 2.355 if width > 0 else 1.0, mode="wrap")
    peak = (dens >= np.roll(dens, 1)) & (dens > np.roll(dens, -1)) & (dens > 0)
    peaks = grid[peak]
    # weight of the basin of every peak: walk uphill from every degree
    up = np.where(np.roll(dens, -1) > np.roll(dens, 1), 1, -1)
    basin = np.full(360, -1)
    for g in grid:
        pos, steps = g, 0
        while not peak[pos] and steps < 360:
            pos = (pos + up[pos]) % 360
            steps += 1
        basin[g] = pos if peak[pos] else -1
    share = np.array([hist[basin == p].sum() for p in peaks]) / hist.sum()
    keep = peaks[np.argsort(-share)][: max_families]
    keep = np.array(sorted(p for p in keep if share[list(peaks).index(p)] >= min_share))
    if len(keep) == 0:
        keep = np.array([peaks[int(np.argmax(share))]]) if len(peaks) else np.array([int(np.argmax(dens))])

    def nearest_kept(deg):
        b = basin[int(round(deg)) % 360]
        if b in keep:
            return int(b)
        dist = np.abs((keep - deg + 180.0) % 360.0 - 180.0)
        return int(keep[int(np.argmin(dist))])

    def off(deg, peak_):
        return abs((deg - peak_ + 180.0) % 360.0 - 180.0)

    owner = np.array([nearest_kept(x) if tk else -1 for x, tk in zip(h, take)])
    owner = np.where([o >= 0 and off(x, o) <= spread for x, o in zip(np.nan_to_num(h), owner)], owner, -1)
    rows = []
    for p in keep:
        m = owner == p
        if not m.any():
            continue
        ang = np.deg2rad(h[m])
        c, s = (w[m] * np.cos(ang)).sum(), (w[m] * np.sin(ang)).sum()
        mean = float(np.degrees(np.arctan2(s, c)) % 360.0)
        dev = (h[m] - mean + 180.0) % 360.0 - 180.0
        rows.append(dict(heading_deg=mean, heading_sd=float(np.sqrt((w[m] * dev**2).sum() / w[m].sum())),
                         n=int(m.sum()), speed_mean=float(v[m].mean()),
                         speed_sd=float(v[m].std(ddof=1)) if m.sum() > 1 else float("nan"),
                         speed_median=float(np.median(v[m])),
                         speed_weighted=float((w[m] * v[m]).sum() / w[m].sum()),
                         length_px=float(np.asarray(table["length_px"], float)[m].sum()), _peak=int(p)))
    rows.sort(key=lambda r: r["heading_deg"])
    for k, r in enumerate(rows):
        r["family"] = k + 1
        labels[owner == r.pop("_peak")] = k + 1
    return pd.DataFrame(rows, columns=cols), labels


def family_ratio(fam, a, b):
    """Speed of family ``a`` divided by that of family ``b`` (family numbers).

    ``fam``: the first result of :func:`families`.  Uses the mean speeds and
    their standard errors (s.d. / sqrt(n)).  Returns a dict: ``ratio``, ``se``
    (NaN when either family has fewer than 2 steps or family ``b`` stands
    still), ``a``, ``b``.
    """
    A = fam[fam["family"] == a]
    B = fam[fam["family"] == b]
    if not len(A) or not len(B):
        raise ValueError("no such family")
    va, vb = float(A["speed_mean"].iloc[0]), float(B["speed_mean"].iloc[0])
    ea = float(A["speed_sd"].iloc[0]) / np.sqrt(max(int(A["n"].iloc[0]), 1))
    eb = float(B["speed_sd"].iloc[0]) / np.sqrt(max(int(B["n"].iloc[0]), 1))
    if vb == 0 or not np.isfinite(vb):
        return dict(ratio=float("nan"), se=float("nan"), a=int(a), b=int(b))
    ratio = va / vb
    se = abs(ratio) * float(np.hypot(ea / va if va else np.inf, eb / vb)) if va else float("nan")
    return dict(ratio=float(ratio), se=float(se), a=int(a), b=int(b))


# ====================================================================== #
# along a drawn line
# ====================================================================== #
def _line(line):
    x0, y0, x1, y1 = (float(v) for v in line)
    length = float(np.hypot(x1 - x0, y1 - y0))
    if not length > 0:
        raise ValueError("the line needs two different end points")
    return x0, y0, (x1 - x0) / length, (y1 - y0) / length, length


def crossings(fe, line, values=None, reach=8):
    """Where the edges of one frame cross a straight line.

    ``fe``: a FrameEdges; ``line``: ``(x0, y0, x1, y1)`` in px; ``values``:
    optional per-point array (for example the frame's ``vn``), averaged over
    ``reach`` points either side of each crossing.

    Returns a float array with one row per crossing, sorted along the line:
    ``s`` (px from the start of the line), ``cos`` (line direction dotted
    with the edge's downhill normal: +1 = the edge faces the end of the line,
    so going along the line one steps DOWN there), ``polarity`` (0 if the
    frame has none), ``kind`` (0 if none), ``segment`` (index in the frame),
    ``value`` (NaN without ``values``).
    """
    x0, y0, ux, uy, length = _line(line)
    if fe.n_points < 2:
        return np.zeros((0, 6))
    p = fe.xy.astype(np.float64)
    d = (p[:, 0] - x0) * (-uy) + (p[:, 1] - y0) * ux
    s = (p[:, 0] - x0) * ux + (p[:, 1] - y0) * uy
    nxt = np.arange(fe.n_points) + 1
    link = np.zeros(fe.n_points, bool)
    link[:-1] = fe.seg[1:] == fe.seg[:-1]
    for k in np.flatnonzero(fe.closed):  # a ring closes on its first point
        sl = fe.segment(int(k))
        nxt[sl.stop - 1] = sl.start
        link[sl.stop - 1] = True
    nxt[~link] = 0
    i = np.flatnonzero(link & ((d <= 0) != (d[nxt] <= 0)))
    if len(i) == 0:
        return np.zeros((0, 6))
    j = nxt[i]
    f = d[i] / (d[i] - d[j])
    sc = s[i] + f * (s[j] - s[i])
    ok = (sc >= 0) & (sc <= length)
    i, sc = i[ok], sc[ok]
    seg = fe.seg[i]
    cos = fe.normal[i, 0] * ux + fe.normal[i, 1] * uy
    pol = fe.polarity[seg] if hasattr(fe, "polarity") else np.zeros(len(i))
    kind = fe.kind[seg] if hasattr(fe, "kind") else np.zeros(len(i))
    val = np.full(len(i), np.nan)
    if values is not None:
        values = np.asarray(values, float)
        for m, (pt, sg) in enumerate(zip(i, seg)):
            sl = fe.segment(int(sg))
            w = values[max(pt - reach, sl.start): min(pt + reach + 1, sl.stop)]
            w = w[np.isfinite(w)]
            if len(w):
                val[m] = float(w.mean())
    out = np.column_stack([sc, cos, pol, kind, seg, val]).astype(np.float64)
    return out[np.argsort(out[:, 0], kind="stable")]


def step_train(fe, line, min_cos=0.2):
    """Count and spacing of the steps a drawn line crosses in one frame.

    ``fe``: the FrameEdges of the frame; ``line``: ``(x0, y0, x1, y1)`` in px.
    Crossings where the line runs nearly along the edge (|cos| below
    ``min_cos``) are left out.  A wide band is a bunch of steps whose number
    is not known: its two edges are crossings, but the stretch between them is
    not a terrace and gives no spacing.

    Returns a dict:
      n            crossings counted (lines and band edges)
      n_lines, n_bands   thin lines, and wide bands crossed
      n_down, n_up     crossings where one steps down / up going along the line
      s            their positions along the line (px), sorted
      cos, kind    per crossing: direction cosine (see :func:`crossings`), kind
      spacing      distances between neighbouring crossings measured ACROSS
                   the steps (px): the distance along the line times the mean
                   |cos| of the two (the terrace width); band interiors left out
      spacing_mean, spacing_sd   their mean and standard deviation (px; NaN
                   with fewer than 2 or 3 crossings)
      spacing_along_mean   the same along the drawn line, uncorrected (px)
      per_px       steps per px across the steps = 1 / spacing_mean
      length       length of the drawn line (px)
    With a pixel size, steps per micrometre = per_px / (pixel size in um);
    :func:`surface_rate` turns speed, spacing and step height into a rate.
    """
    c = crossings(fe, line)
    c = c[np.abs(c[:, 1]) >= min_cos] if len(c) else c
    length = _line(line)[4]
    s, cos, kind = c[:, 0], c[:, 1], c[:, 3].astype(int)
    n = len(s)
    # the band lies uphill of its lower edge (kind 1) and downhill of its upper edge (kind 2):
    # going along the line one is inside a band after a lower edge met from below (cos < 0)
    # or an upper edge met from above (cos > 0)
    enters = ((kind == 1) & (cos < 0)) | ((kind == 2) & (cos > 0))
    leaves = ((kind == 1) & (cos > 0)) | ((kind == 2) & (cos < 0))
    inside = enters[:-1] & leaves[1:] if n > 1 else np.zeros(0, bool)
    gap_along = np.diff(s)
    gap = gap_along * 0.5 * (np.abs(cos[:-1]) + np.abs(cos[1:])) if n > 1 else np.zeros(0)
    gap, gap_along = gap[~inside], gap_along[~inside]
    mean = float(gap.mean()) if len(gap) else float("nan")
    return dict(n=int(n), n_lines=int((kind == 0).sum()),
                n_bands=int(inside.sum() + ((kind > 0).sum() - 2 * inside.sum() > 0)),
                n_down=int((cos > 0).sum()), n_up=int((cos < 0).sum()),
                s=s, cos=cos, kind=kind, spacing=gap, spacing_mean=mean,
                spacing_sd=float(gap.std(ddof=1)) if len(gap) > 1 else float("nan"),
                spacing_along_mean=float(gap_along.mean()) if len(gap_along) else float("nan"),
                per_px=float(1.0 / mean) if len(gap) and mean > 0 else float("nan"), length=length)


def surface_rate(speed, spacing, step_height=0.304):
    """Rate at which the surface grows or retreats along its normal.

    rate = speed x step height / spacing: every step that passes adds (or
    removes) one layer.  Give ``speed`` and ``spacing`` in the same length unit
    (nm/s and nm, or px/frame and px) and ``step_height`` in nm (0.304 nm is
    one calcite layer); the result is in nm per time unit of ``speed``,
    positive for growth when ``speed`` is positive for advancing steps.
    """
    if not spacing or not np.isfinite(spacing):
        return float("nan")
    return float(speed) * float(step_height) / float(spacing)
