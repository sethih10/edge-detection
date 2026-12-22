"""Frame-to-frame tracking of edges: normal velocity and identity.

Velocity
    From every edge point we look along its normal for the same-polarity edge
    in a neighbouring frame.  The signed distance to that crossing is the
    normal displacement; the velocity at frame ``t`` is the central difference
    between frames ``t - lag`` and ``t + lag``.  Only the normal component is
    measurable for an edge (the aperture problem), and that is exactly the
    quantity reported.  Positive = the bright side advances.

Identity
    Points vote for the curve they landed on.  Two curves in consecutive
    frames that are each other's best match are the same edge.  What is left
    over becomes an event: born / entered, vanished / left, merged, split.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

__all__ = ["TrackParams", "Track", "Tracking", "match", "track_edges"]


@dataclass
class TrackParams:
    max_speed: float = 6.0  # largest displacement searched, px per frame
    tube: float = 0.75  # lateral tolerance of the search along the normal (px)
    max_angle: float = 50.0  # normals of matched points must agree within this
    lag: int = 1  # frames between the two positions used for a velocity
    min_frac: float = 0.3  # share of points that must agree for a link
    gap_frames: int = 2  # re-link edges that drop out for up to this many frames
    fragment_frames: int = 5  # fold short-lived split-and-rejoin pieces back in
    min_lifetime: int = 3  # discard edges seen in fewer frames than this
    smooth_along: float = 2.0  # smooth speeds along the edge (px); 0 = off
    scan: str = "none"  # raster-scan correction: "none", "down" or "up"


@dataclass
class Track:
    id: int
    first: int
    last: int
    start: str  # "start" | "born" | "entered" | "split"
    start_ref: int = 0  # other track involved (split from)
    end: str = "end"  # "end" | "vanished" | "left" | "merged"
    end_ref: int = 0  # other track involved (merged into)
    first_segs: list = field(default_factory=list)  # pieces in the first frame
    last_segs: list = field(default_factory=list)  # pieces in the last frame
    n_frames: int = 0


@dataclass
class Tracking:
    edges: list  # FrameEdges per frame
    vn: list  # per frame, (N,) normal velocity in px/frame (NaN = unknown)
    nxt: list  # per frame, (N,) index of the matched point in the next frame
    seg_track: list  # per frame, (S,) track id of every segment (0 = discarded)
    tracks: dict = field(default_factory=dict)  # id -> Track


# ---------------------------------------------------------------------- #
def match(a, b, radius, tube=0.75, cos_min=0.64):
    """Normal displacement from every point of ``a`` to the edges of ``b``.

    Returns ``(disp, idx)``: signed displacement along the normal of ``a``
    (NaN where nothing was found) and the index of the nearest point of ``b``
    to the crossing (-1 where nothing was found).
    """
    na_pts = a.n_points
    disp = np.full(na_pts, np.nan, np.float32)
    idx = np.full(na_pts, -1, np.int64)
    if na_pts == 0 or b.n_points == 0:
        return disp, idx
    k = min(b.n_points, 48)
    tree = cKDTree(b.xy)
    _, nb = tree.query(a.xy, k=k, distance_upper_bound=radius + 1.0)
    if k == 1:
        nb = nb[:, None]
    valid = nb < b.n_points
    nbc = np.where(valid, nb, 0)
    d = b.xy[nbc] - a.xy[:, None, :]
    n_a, t_a = a.normal, a.tangent()
    along = d[..., 0] * n_a[:, None, 0] + d[..., 1] * n_a[:, None, 1]
    perp = d[..., 0] * t_a[:, None, 0] + d[..., 1] * t_a[:, None, 1]
    n_b = b.normal[nbc]
    ndot = n_b[..., 0] * n_a[:, None, 0] + n_b[..., 1] * n_a[:, None, 1]
    ok = valid & (ndot > cos_min) & (np.abs(perp) <= tube) & (np.abs(along) <= radius)
    cost = np.where(ok, np.abs(along) + 0.05 * np.abs(perp), np.inf)
    best = cost.argmin(1)
    rows = np.arange(na_pts)
    hit = np.isfinite(cost[rows, best])
    j = nbc[rows, best]
    # exact crossing of the normal line with the local tangent of b
    t_b = b.tangent()[j]
    c = t_b[:, 0] * t_a[:, 0] + t_b[:, 1] * t_a[:, 1]
    s = -perp[rows, best] / np.where(np.abs(c) > 0.3, c, 1.0)
    exact = along[rows, best] + s * (t_b[:, 0] * n_a[:, 0] + t_b[:, 1] * n_a[:, 1])
    disp[hit] = exact[hit]
    idx[hit] = j[hit]
    return disp, idx


def _points_of(fe, segs):
    """Indices of all points belonging to the given segments."""
    if len(segs) == 0:
        return np.zeros(0, np.int64)
    return np.concatenate([np.arange(fe.start[k], fe.start[k] + fe.count[k]) for k in segs])


class _Sub:
    """A subset of a frame's segments, with just what :func:`match` needs."""

    def __init__(self, fe, segs):
        sel = _points_of(fe, segs)
        self.xy, self.normal, self.n_points = fe.xy[sel], fe.normal[sel], len(sel)

    def tangent(self):
        return np.stack([self.normal[:, 1], -self.normal[:, 0]], axis=1)


def _near_border(fe, segs, margin):
    """True if most of these segments lie within ``margin`` px of the border."""
    p = fe.xy[_points_of(fe, segs)]
    if len(p) == 0:
        return False
    H, W = fe.shape
    d = np.minimum.reduce([p[:, 0], p[:, 1], W - 1 - p[:, 0], H - 1 - p[:, 1]])
    return bool((d < margin).mean() >= 0.5)


def _runs_alongside(fe, seg, others, radius, cos_min):
    """Share of a segment that faces ``others`` across its normal.

    High for an edge running parallel to the others (a separate edge), low for
    a piece that continues them end to end (the same edge, broken in two).
    """
    disp, _ = match(_Sub(fe, [seg]), _Sub(fe, others), radius, 1.0, cos_min)
    return float(np.isfinite(disp).mean()) if len(disp) else 0.0


def _smooth_along(v, fe, sigma):
    """NaN-aware Gaussian smoothing of a per-point value along every segment."""
    if sigma <= 0 or len(v) == 0:
        return v
    out = v.copy()
    for k in range(fe.n_segments):
        sl = fe.segment(k)
        x = v[sl]
        ok = np.isfinite(x)
        if ok.sum() < 3:
            continue
        mode = "wrap" if fe.closed[k] else "nearest"
        num = gaussian_filter1d(np.where(ok, x, 0.0).astype(np.float64), sigma, mode=mode)
        den = gaussian_filter1d(ok.astype(np.float64), sigma, mode=mode)
        out[sl] = np.where(ok & (den > 1e-6), num / np.maximum(den, 1e-6), np.nan)
    return out


def _votes(a, b, f_idx, b_idx):
    """votes[i, j]: points agreeing that segment i (frame t) is j (frame t+1)."""
    v = np.zeros((a.n_segments, b.n_segments))
    m = f_idx >= 0
    np.add.at(v, (a.seg[m], b.seg[f_idx[m]]), 1)
    m = b_idx >= 0
    np.add.at(v, (a.seg[b_idx[m]], b.seg[m]), 1)
    return v


def _scan_correct(vn, normal, height, scan):
    """Undo the shear that line-by-line acquisition gives a moving edge."""
    if scan not in ("down", "up"):
        return vn
    sgn = 1.0 if scan == "down" else -1.0
    a = sgn * vn / float(height)
    return (vn / np.sqrt(1.0 + 2.0 * normal[:, 1] * a + a * a)).astype(np.float32)


# ---------------------------------------------------------------------- #
def track_edges(edges, params=None, progress=None):
    """Track a list of per-frame :class:`FrameEdges`. Returns a :class:`Tracking`."""
    p = params or TrackParams()
    T = len(edges)
    cos_min = float(np.cos(np.deg2rad(p.max_angle)))
    margin = p.max_speed + 3.0
    fwd = [None] * T  # (disp, idx) from t to t+1
    bwd = [None] * T  # (disp, idx) from t to t-1
    seg_track = [np.zeros(e.n_segments, np.int64) for e in edges]
    tracks = {}
    next_id = 1

    def new_track(t, seg, start, ref=0):
        nonlocal next_id
        tracks[next_id] = Track(
            next_id, t, t, start, ref, first_segs=[seg], last_segs=[seg])
        seg_track[t][seg] = next_id
        next_id += 1
        return next_id - 1

    for k in range(edges[0].n_segments):
        new_track(0, k, "start")

    for t in range(T - 1):
        a, b = edges[t], edges[t + 1]
        fwd[t] = match(a, b, p.max_speed, p.tube, cos_min)
        bwd[t + 1] = match(b, a, p.max_speed, p.tube, cos_min)
        # votes per (edge alive at t, segment at t+1)
        ids, inv = np.unique(seg_track[t], return_inverse=True)
        v = _votes(a, b, fwd[t][1], bwd[t + 1][1])
        vt = np.zeros((len(ids), b.n_segments))
        if v.size:
            np.add.at(vt, inv, v)
        size = np.bincount(inv, weights=a.count, minlength=len(ids))
        if vt.size:
            need = 2.0 * p.min_frac * np.minimum(size[:, None], b.count[None, :])
            vt = np.where(vt >= np.maximum(need, 4.0), vt, 0.0)
            owner = np.where(vt.max(0) > 0, vt.argmax(0), -1)
        else:
            owner = np.full(b.n_segments, -1)
        continued = set()
        for k in range(len(ids)):
            pieces = np.nonzero(owner == k)[0]
            if len(pieces) == 0:
                continue
            pieces = pieces[np.argsort(-vt[k, pieces], kind="stable")].tolist()
            kept = [pieces[0]]
            for j in pieces[1:]:
                separate = (
                    b.closed[j]
                    or b.closed[kept[0]]
                    or _runs_alongside(b, j, kept, 4.0 * p.max_speed, cos_min) > 0.5
                )
                if separate:
                    new_track(t + 1, j, "split", int(ids[k]))
                else:
                    kept.append(j)
            tr = tracks[int(ids[k])]
            seg_track[t + 1][kept] = tr.id
            tr.last, tr.last_segs = t + 1, kept
            continued.add(k)
        for j in np.nonzero(owner < 0)[0].tolist():
            new_track(t + 1, j, "entered" if _near_border(b, [j], margin) else "born")
        for k in range(len(ids)):
            if k in continued:
                continue
            tr = tracks[int(ids[k])]
            segs = np.nonzero(inv == k)[0]
            sel = _points_of(a, segs)
            hit = fwd[t][1][sel]
            hit = hit[hit >= 0]
            dest = seg_track[t + 1][b.seg[hit]] if len(hit) else np.zeros(0, np.int64)
            if len(dest) >= max(4.0, p.min_frac * len(sel)):
                vals, cnt = np.unique(dest, return_counts=True)
                tr.end, tr.end_ref = "merged", int(vals[cnt.argmax()])
            else:
                tr.end = "left" if _near_border(a, segs, margin) else "vanished"
        if progress:
            progress(t + 1, T - 1)

    # ---- velocities --------------------------------------------------- #
    # a lag longer than half the movie would leave the middle frames without
    # a partner on either side
    lag = max(1, min(int(p.lag), (T - 1) // 2))
    vn, nxt = [], []
    for t in range(T):
        e = edges[t]
        parts = []
        if t + lag < T:
            d = fwd[t][0] if lag == 1 else match(
                e, edges[t + lag], p.max_speed * lag, p.tube, cos_min)[0]
            parts.append(d / lag)
        if t - lag >= 0:
            d = bwd[t][0] if lag == 1 else match(
                e, edges[t - lag], p.max_speed * lag, p.tube, cos_min)[0]
            parts.append(-d / lag)
        if not parts:  # movie shorter than the lag: fall back to neighbours
            if fwd[t] is not None:
                parts.append(fwd[t][0])
            if bwd[t] is not None:
                parts.append(-bwd[t][0])
        if parts and e.n_points:
            stack = np.stack(parts)
            cnt = np.isfinite(stack).sum(0)
            v = np.where(cnt > 0, np.nansum(stack, 0) / np.maximum(cnt, 1), np.nan)
            v = _smooth_along(v.astype(np.float32), e, p.smooth_along)
            v = _scan_correct(v.astype(np.float32), e.normal, e.shape[0], p.scan)
        else:
            v = np.full(e.n_points, np.nan, np.float32)
        vn.append(v.astype(np.float32))
        nxt.append(fwd[t][1] if fwd[t] is not None else np.full(e.n_points, -1, np.int64))

    # ---- tidy up identities ------------------------------------------- #
    rep = {k: k for k in tracks}

    def find(k):
        while rep[k] != k:
            rep[k] = rep[rep[k]]
            k = rep[k]
        return k

    def absorb(src, dst):
        """Relabel track ``src`` as part of ``dst``."""
        a_, b_ = tracks[dst], tracks[src]
        rep[src] = dst
        if b_.last > a_.last:
            a_.last, a_.last_segs, a_.end, a_.end_ref = b_.last, b_.last_segs, b_.end, b_.end_ref
        if b_.first < a_.first:
            a_.first, a_.first_segs, a_.start, a_.start_ref = (
                b_.first, b_.first_segs, b_.start, b_.start_ref)

    # 1. edges that dropped out for a few frames and came back
    if p.gap_frames > 0:
        cache = {}

        def cross(tb, ta):
            if (tb, ta) not in cache:
                r = p.max_speed * abs(tb - ta)
                cache[(tb, ta)] = (
                    match(edges[tb], edges[ta], r, p.tube, cos_min)[1],
                    match(edges[ta], edges[tb], r, p.tube, cos_min)[1],
                )
            return cache[(tb, ta)]

        # where every lost edge was last seen, fixed before anything is
        # re-linked: an edge that comes back in several pieces must have each
        # piece compared with that same last sighting
        lost = {
            tr.id: (tr.last, list(tr.last_segs))
            for tr in tracks.values() if tr.end in ("vanished", "left")
        }
        resumed = set()

        def size(tr):
            return int(edges[tr.first].count[tr.first_segs].sum())

        newborn = sorted(
            (tr for tr in tracks.values() if tr.start in ("born", "entered")),
            key=lambda tr: (tr.first, -size(tr)),
        )
        for tb_ in newborn:
            best = None
            for aid, (alast, asegs) in lost.items():
                if find(aid) == find(tb_.id):
                    continue
                dt = tb_.first - alast
                if not (2 <= dt <= p.gap_frames + 1):
                    continue
                eb, ea = edges[tb_.first], edges[alast]
                b2a, a2b = cross(tb_.first, alast)
                hit_b = b2a[_points_of(eb, tb_.first_segs)]
                good = hit_b >= 0
                fb = float(np.isin(ea.seg[hit_b[good]], asegs).sum()) / max(len(hit_b), 1)
                hit_a = a2b[_points_of(ea, asegs)]
                good = hit_a >= 0
                fa = float(np.isin(eb.seg[hit_a[good]], tb_.first_segs).sum()) / max(len(hit_a), 1)
                whole = max(fa, fb) >= 0.5 and min(fa, fb) >= 0.25
                # a further piece of an edge that has already come back
                piece = aid in resumed and fb >= 0.5
                if whole or piece:
                    score = fa + fb
                    if best is None or score > best[0]:
                        best = (score, aid)
            if best is not None:
                resumed.add(best[1])
                absorb(tb_.id, find(best[1]))

    # 2. short-lived pieces that split off an edge and rejoin it
    #    (repeated, because absorbing one fragment can close the loop for another)
    changed = True
    while changed:
        changed = False
        for tr in list(tracks.values()):
            if find(tr.id) != tr.id:
                continue
            if tr.start == "split" and tr.end == "merged":
                life = tr.last - tr.first + 1
                src, dst = find(tr.start_ref), find(tr.end_ref)
                if src == dst and src != tr.id and life <= p.fragment_frames:
                    absorb(tr.id, src)
                    changed = True

    for t in range(T):
        st = seg_track[t]
        for s in range(len(st)):
            st[s] = find(int(st[s]))

    # 3. drop edges seen too briefly, then renumber
    present = {}
    for t in range(T):
        for k in np.unique(seg_track[t]):
            present[int(k)] = present.get(int(k), 0) + 1
    keep = [k for k in tracks if find(k) == k and present.get(k, 0) >= p.min_lifetime]
    length = {k: 0.0 for k in keep}
    for t in range(T):
        for s, k in enumerate(seg_track[t]):
            if int(k) in length:
                length[int(k)] += edges[t].count[s]
    keep.sort(key=lambda k: (tracks[k].first, -length[k] / max(present[k], 1)))
    new_id = {k: i + 1 for i, k in enumerate(keep)}

    def ref(k):
        return new_id.get(find(k), 0) if k else 0

    out = {}
    for k in keep:
        tr = tracks[k]
        start, sref = tr.start, ref(tr.start_ref)
        end, eref = tr.end, ref(tr.end_ref)
        if start == "split" and (sref == 0 or sref == new_id[k]):
            start, sref = "born", 0
        if end == "merged" and (eref == 0 or eref == new_id[k]):
            end, eref = "vanished", 0
        if tr.last == T - 1:
            end, eref = "end", 0
        out[new_id[k]] = Track(
            new_id[k], tr.first, tr.last, start, sref, end, eref,
            n_frames=present[k],
        )
    for t in range(T):
        seg_track[t] = np.array([new_id.get(int(k), 0) for k in seg_track[t]], np.int64)
    return Tracking(edges=edges, vn=vn, nxt=nxt, seg_track=seg_track, tracks=out)
