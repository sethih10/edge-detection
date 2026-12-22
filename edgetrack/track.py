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

Slow steps
    When an edge moves far less than a pixel per frame, the two positions must
    be many frames apart (``lag`` = the window W).  With ``same_edge`` the
    position W frames away is looked for only on the same followed edge, so a
    neighbouring step 8 px away can never be taken for it, however far the
    search reaches.  The speed of a whole step, with its error, is the job of
    ``edgetrack.speed.fit_tracks``.

Parallel neighbours
    Two steps that touch in one frame are traced as one curve there, and one of
    them would lose its identity.  With ``beside`` > 0 a curve is cut where it
    passes from one followed edge to another that runs beside it (within
    ``beside`` px) or in clearly another direction (``turn``), and pieces that
    lie beside each other are never counted as one edge.  With ``memory`` > 0
    a stretch of an edge that drops out (a faint line flickers) is recognised
    when it comes back at the same place within that many frames.  ``Tracking.edges``
    then holds the cut curves: the same points, more segments.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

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
    same_edge: bool = False  # a speed needs both positions on the same followed edge
    beside: float = 0.0  # edges running side by side within this many px stay separate edges; 0 = off
    memory: int = 0  # with ``beside``: frames for which the place of a lost stretch is remembered
    turn: float = 50.0  # with ``beside``: so do edges whose directions differ by more than this (degrees)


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
    params: object = None  # the TrackParams used
    frames: object = None  # frame number of every entry of ``edges`` (None = 0, 1, 2 ...)
    lag: int = 1  # the lag actually used for ``vn`` (entries of ``edges``)


# ---------------------------------------------------------------------- #
_QUERY_WORKERS = 4  # threads of the nearest-neighbour search


def match(a, b, radius, tube=0.75, cos_min=0.64, labels=None, tree=None):
    """Normal displacement from every point of ``a`` to the edges of ``b``.

    ``a``, ``b``: FrameEdges (or anything with ``xy``, ``normal``,
    ``n_points`` and ``tangent()``).  ``radius``: farthest displacement
    searched (px); ``tube``: lateral tolerance (px); ``cos_min``: the normals
    of matched points must agree at least this well.  ``labels``: optional pair
    of integer arrays ``(label_a, label_b)``, one label per point; a point of
    ``a`` is then matched only to points of ``b`` that carry the same label
    (points labelled 0 are matched to nothing).  ``tree``: a ``cKDTree`` of
    ``b.xy`` if the caller has one already.

    Returns ``(disp, idx)``: signed displacement along the normal of ``a``
    in px (NaN where nothing was found) and the index of the nearest point of
    ``b`` to the crossing (-1 where nothing was found).
    """
    na_pts = a.n_points
    disp = np.full(na_pts, np.nan, np.float32)
    idx = np.full(na_pts, -1, np.int64)
    if na_pts == 0 or b.n_points == 0:
        return disp, idx
    # neighbours looked at per point: all that can lie within a small radius,
    # the nearest 48 otherwise
    k = min(b.n_points, 48 if radius > 2.5 else (24 if radius > 1.5 else 16))
    if tree is None:
        tree = cKDTree(b.xy)
    _, nb = tree.query(a.xy, k=k, distance_upper_bound=radius + 1.0, workers=_QUERY_WORKERS)
    if k == 1:
        nb = nb[:, None]
    # only the pairs that exist are worked on (they come sorted by distance in every row)
    ia, col = np.nonzero(nb < b.n_points)
    if len(ia) == 0:
        return disp, idx
    jb = nb[ia, col]
    if labels is not None:
        la, lb = labels
        same = (lb[jb] == la[ia]) & (la[ia] != 0)
        ia, jb = ia[same], jb[same]
        if len(ia) == 0:
            return disp, idx
    n_a, t_a = a.normal, a.tangent()
    # the lateral test first: it removes most pairs, the rest is then cheap
    d = b.xy[jb] - a.xy[ia]
    perp = d[:, 0] * t_a[ia, 0] + d[:, 1] * t_a[ia, 1]
    ok = np.abs(perp) <= tube
    ia, jb, d, perp = ia[ok], jb[ok], d[ok], perp[ok]
    along = d[:, 0] * n_a[ia, 0] + d[:, 1] * n_a[ia, 1]
    n_b = b.normal[jb]
    ndot = n_b[:, 0] * n_a[ia, 0] + n_b[:, 1] * n_a[ia, 1]
    ok = (ndot > cos_min) & (np.abs(along) <= radius)
    ia, jb, along, perp = ia[ok], jb[ok], along[ok], perp[ok]
    if len(ia) == 0:
        return disp, idx
    cost = np.abs(along) + 0.05 * np.abs(perp)
    first = np.flatnonzero(np.concatenate([[True], ia[1:] != ia[:-1]]))  # start of every row
    best = np.minimum.reduceat(cost, first)
    rows = ia[first]
    is_best = cost == np.repeat(best, np.diff(np.concatenate([first, [len(ia)]])))
    pick = np.flatnonzero(is_best)
    pick = pick[np.concatenate([[True], ia[pick][1:] != ia[pick][:-1]])]  # the first minimum of a row
    j = jb[pick]
    # exact crossing of the normal line with the local tangent of b
    t_b = b.tangent()[j]
    c = t_b[:, 0] * t_a[rows, 0] + t_b[:, 1] * t_a[rows, 1]
    s = -perp[pick] / np.where(np.abs(c) > 0.3, c, 1.0)
    exact = along[pick] + s * (t_b[:, 0] * n_a[rows, 0] + t_b[:, 1] * n_a[rows, 1])
    disp[rows] = exact
    idx[rows] = j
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


_ATTRS = ("polarity", "kind")  # per-segment extras of a line detector


def _cut(fe, cuts):
    """Copy of ``fe`` with its open curves cut in front of the given points."""
    start = np.sort(np.concatenate([fe.start, np.asarray(cuts, np.int64)]))
    origin = fe.seg[start]
    count = np.diff(np.concatenate([start, [fe.n_points]])).astype(np.int64)
    out = replace(fe, seg=np.repeat(np.arange(len(start), dtype=np.int32), count), start=start,
                  count=count, closed=fe.closed[origin])
    for k, v in vars(fe).items():
        if k not in out.__dict__:
            setattr(out, k, v)
    for k in _ATTRS:
        if hasattr(fe, k):
            setattr(out, k, getattr(fe, k)[origin])
    return out


def _label_runs(lab, shortest):
    """Runs of equal label along a curve: list of (start, stop, label).

    Points without a label (0) take that of their nearest labelled neighbour;
    runs shorter than ``shortest`` points are given to the longer neighbour.
    """
    known = np.flatnonzero(lab > 0)
    if len(known) == 0:
        return []
    pos = np.searchsorted(known, np.arange(len(lab)))
    left, right = known[np.maximum(pos - 1, 0)], known[np.minimum(pos, len(known) - 1)]
    i = np.arange(len(lab))
    lab = lab[np.where(np.abs(i - left) <= np.abs(right - i), left, right)]
    edge = np.concatenate([[0], np.flatnonzero(np.diff(lab)) + 1, [len(lab)]])
    runs = [[int(a), int(b), int(lab[a])] for a, b in zip(edge[:-1], edge[1:])]
    while len(runs) > 1:
        k = min(range(len(runs)), key=lambda q: runs[q][1] - runs[q][0])
        if runs[k][1] - runs[k][0] >= shortest:
            break
        near = [q for q in (k - 1, k + 1) if 0 <= q < len(runs)]
        q = max(near, key=lambda q: runs[q][1] - runs[q][0])
        runs[q][0], runs[q][1] = min(runs[q][0], runs[k][0]), max(runs[q][1], runs[k][1])
        del runs[k]
        merged = [runs[0]]
        for r in runs[1:]:
            if r[2] == merged[-1][2]:
                merged[-1][1] = r[1]
            else:
                merged.append(r)
        runs = merged
    return [tuple(r) for r in runs]


class _Points:
    """Bare points with normals and an integer label each, as :func:`match` needs them."""

    def __init__(self, xy, normal, label):
        self.xy, self.normal, self.label, self.n_points = xy, normal, label, len(xy)

    def tangent(self):
        return np.stack([self.normal[:, 1], -self.normal[:, 0]], axis=1)

    def take(self, sel):
        return _Points(self.xy[sel], self.normal[sel], self.label[sel])

    @staticmethod
    def join(a, b):
        return _Points(np.concatenate([a.xy, b.xy]), np.concatenate([a.normal, b.normal]),
                       np.concatenate([a.label, b.label]))


class _Apart:
    """Are the points with label i and those with label j different edges?  Answers are kept."""

    def __init__(self, pts, p, cos_min):
        self.pts, self.p, self.cos_min, self.known = pts, p, cos_min, {}

    def __call__(self, i, j):
        key = (min(i, j), max(i, j))
        if key not in self.known:
            lab = self.pts.label
            self.known[key] = self._test(self.pts.take(lab == i), self.pts.take(lab == j))
        return self.known[key]

    def _test(self, a, b):
        if min(a.n_points, b.n_points) >= 25:
            ma, mb = a.normal.mean(0), b.normal.mean(0)
            c = float(ma @ mb) / (float(np.hypot(*ma) * np.hypot(*mb)) + 1e-12)
            if c < np.cos(np.deg2rad(self.p.turn)):
                return True
        if a.n_points > b.n_points:
            a, b = b, a
        # seen from the shorter one, does the other lie across its normal?
        x = a.xy[::2]
        reach2 = self.p.beside ** 2 + 1.0
        near = np.flatnonzero(((b.xy > x.min(0) - self.p.beside) & (b.xy < x.max(0) + self.p.beside)).all(1))
        if len(near) == 0 or len(x) == 0:
            return False
        near = near[::2]
        n, t = a.normal[::2], a.tangent()[::2]
        d = b.xy[near][None] - x[:, None]
        across = np.abs(d[..., 0] * t[:, None, 0] + d[..., 1] * t[:, None, 1]) <= 1.5
        across &= (d ** 2).sum(-1) <= reach2
        across &= (n @ b.normal[near].T) > self.cos_min
        return bool(across.any(1).mean() > 0.3)


class _Settled:
    """Two followed edges are kept apart if they lie beside each other, or if both have been
    followed on their own for ``settled`` frames up to frame ``t``.

    Where a line forks, the stem joins one branch in some frames and the other
    in others (a branch that fades for a frame lets the stem take up the
    other).  Two edges that were followed separately for a while are not made
    one because a curve joins them end to end in one frame: one step number
    then keeps one physical line.
    """

    def __init__(self, apart, tracks, t, alive, settled):
        self.apart, self.tracks, self.t, self.settled = apart, tracks, t, settled
        self.alive = set(int(k) for k in np.asarray(alive).tolist())

    def _old(self, i):
        tr = self.tracks.get(int(i))
        return tr is not None and int(i) in self.alive and self.t - tr.first + 1 >= self.settled

    def __call__(self, i, j):
        if self.settled > 0 and self._old(i) and self._old(j):
            return True
        return self.apart(i, j)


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


def _cut_where_edges_meet(b, lab, apart, shortest=8):
    """Cut the curves of ``b`` where they pass from one followed edge to another.

    ``lab``: the edge number every point of ``b`` comes from (0 = unknown);
    ``apart``: tells whether two edge numbers are different edges.  Curves that
    join two pieces lying end to end are left whole: there the two were one
    edge all along.
    """
    if b.n_points < 2:
        return b
    top = np.iinfo(np.int64).max
    hi = np.maximum.reduceat(lab, b.start)
    lo = np.minimum.reduceat(np.where(lab > 0, lab, top), b.start)
    cuts = []
    for s in np.flatnonzero((hi > 0) & (lo < hi) & ~b.closed):
        runs = _label_runs(lab[b.segment(s)], shortest)
        for (_, _, i), (c, _, j) in zip(runs[:-1], runs[1:]):
            if i != j and apart(i, j):
                cuts.append(int(b.start[s]) + c)
    return _cut(b, cuts) if cuts else b


def _cos(degrees):
    return float(np.cos(np.deg2rad(degrees)))


# ---------------------------------------------------------------------- #
def track_edges(edges, params=None, progress=None, frames=None):
    """Track a list of per-frame :class:`FrameEdges`. Returns a :class:`Tracking`.

    ``edges``: one FrameEdges per analysed frame, in time order.  ``params``:
    a :class:`TrackParams`.  ``progress(done, total)`` is called once per
    frame.  ``frames``: the frame number (or time) of every entry of
    ``edges``, increasing; give it when frames were left out, so that speeds
    stay in px per frame of the movie (default 0, 1, 2 ...; ``max_speed`` and
    ``lag`` always count entries of ``edges``).

    In the result, ``vn[t]`` is the normal velocity of every point of frame
    ``t`` in px per frame, positive along the point's normal (downhill normal
    = the step advances), NaN where it could not be measured.
    """
    p = params or TrackParams()
    edges = list(edges)
    T = len(edges)
    keep_apart = p.beside > 0
    lost_pts, lost_age = None, None  # stretches of edges not found again lately (``memory``)
    if frames is not None:
        frames = np.asarray(frames, np.float64)
        if len(frames) != T or (T > 1 and not (np.diff(frames) > 0).all()):
            raise ValueError("frames must give one increasing number per entry of edges")
    cos_min = _cos(p.max_angle)
    margin = p.max_speed + 3.0
    fwd = [None] * T  # (disp, idx) from t to t+1
    bwd = [None] * T  # (disp, idx) from t to t-1
    trees = {}  # nearest-neighbour search structure of every frame, built once

    def tree(t):
        if t not in trees:
            trees[t] = cKDTree(edges[t].xy) if edges[t].n_points else None
        return trees[t]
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
        fwd[t] = match(a, b, p.max_speed, p.tube, cos_min, tree=tree(t + 1))
        bwd[t + 1] = match(b, a, p.max_speed, p.tube, cos_min, tree=tree(t))
        mem_ids = np.zeros(0, np.int64)
        if keep_apart:
            here = _Points(a.xy, a.normal, seg_track[t][a.seg] if a.n_points else np.zeros(0, np.int64))
            hit = bwd[t + 1][1] >= 0
            lab = np.zeros(b.n_points, np.int64)
            lab[hit] = here.label[bwd[t + 1][1][hit]]
            from_mem = np.zeros(b.n_points, bool)
            if lost_pts is not None and lost_pts.n_points and not hit.all():
                rest = np.flatnonzero(~hit)
                j = match(_Points(b.xy[rest], b.normal[rest], rest), lost_pts, 1.5 * p.max_speed, p.tube, cos_min)[1]
                lab[rest[j >= 0]] = lost_pts.label[j[j >= 0]]
                from_mem[rest[j >= 0]] = True
                here = _Points.join(here, lost_pts)
            b = edges[t + 1] = _cut_where_edges_meet(b, lab, _Settled(_Apart(here, p, cos_min), tracks, t,
                                                                         seg_track[t], p.memory))
            seg_track[t + 1] = np.zeros(b.n_segments, np.int64)
            apart = _Apart(_Points(b.xy, b.normal, b.seg), p, cos_min)
        # votes per (edge alive at t, segment at t+1)
        ids, inv = np.unique(seg_track[t], return_inverse=True)
        n_alive = len(ids)
        v = _votes(a, b, fwd[t][1], bwd[t + 1][1])
        if keep_apart and from_mem.any():
            mem_ids = np.setdiff1d(lab[from_mem], ids)
            ids = np.concatenate([ids, mem_ids])
        vt = np.zeros((len(ids), b.n_segments))
        if v.size:
            np.add.at(vt, inv, v)
        size = np.bincount(inv, weights=a.count, minlength=len(ids)).astype(np.float64)
        if keep_apart and from_mem.any():
            where = np.searchsorted(ids[:n_alive], lab[from_mem])
            where = np.where(np.isin(lab[from_mem], ids[:n_alive]), where,
                             n_alive + np.searchsorted(mem_ids, lab[from_mem]))
            np.add.at(vt, (where, b.seg[from_mem]), 2.0)
            size += np.array([(lost_pts.label == i).sum() for i in ids], np.float64)
        if vt.size:
            need = 2.0 * p.min_frac * np.minimum(size[:, None], b.count[None, :])
            vt = np.where(vt >= np.maximum(need, 4.0), vt, 0.0)
            rank = vt
            if keep_apart:  # where two pieces of one edge join, the one known for longer keeps its number
                age = np.array([tracks[int(i)].last - tracks[int(i)].first + 1 for i in ids], np.float64)
                rank = vt * np.sqrt(np.minimum(age, 100.0))[:, None]
            owner = np.where(vt.max(0) > 0, rank.argmax(0), -1)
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
                if b.closed[j] or b.closed[kept[0]]:
                    separate = True
                elif keep_apart:
                    separate = any(apart(j, i) for i in kept)
                else:
                    separate = _runs_alongside(b, j, kept, 4.0 * p.max_speed, cos_min) > 0.5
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
        if keep_apart and p.memory > 0:  # remember the stretches that were not found again
            gone = (fwd[t][1] < 0) & (seg_track[t][a.seg] > 0) if a.n_points else np.zeros(0, bool)
            new = _Points(a.xy[gone], a.normal[gone], seg_track[t][a.seg[gone]])
            if lost_pts is not None and lost_pts.n_points:
                back = match(lost_pts, b, 1.5 * p.max_speed, p.tube, cos_min)[1] >= 0
                stay = ~back & (lost_age < p.memory)
                lost_age = np.concatenate([lost_age[stay] + 1, np.ones(new.n_points, int)])
                lost_pts = _Points.join(lost_pts.take(stay), new)
            else:
                lost_pts, lost_age = new, np.ones(new.n_points, int)
        for k in range(n_alive):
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
                    match(edges[tb], edges[ta], r, p.tube, cos_min, tree=tree(ta))[1],
                    match(edges[ta], edges[tb], r, p.tube, cos_min, tree=tree(tb))[1],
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
    changed = not keep_apart  # edges kept apart on purpose are not folded back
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

    # ---- velocities --------------------------------------------------- #
    # a lag longer than half the movie would leave the middle frames without
    # a partner on either side
    lag = max(1, min(int(p.lag), (T - 1) // 2))
    # with ``same_edge`` a point is compared only with the same followed edge
    label = [seg_track[t][edges[t].seg] if edges[t].n_points else np.zeros(0, np.int64)
             for t in range(T)] if p.same_edge else None

    def shift(t, u):
        """Normal displacement of the points of frame t to frame u (|u - t| = lag)."""
        e = edges[t]
        if lag == 1:
            d, j = fwd[t] if u > t else bwd[t]
            if label is None:
                return d
            ok = j >= 0
            ok[ok] = (label[u][j[ok]] == label[t][ok]) & (label[t][ok] != 0)
            return np.where(ok, d, np.nan).astype(np.float32)
        return match(e, edges[u], p.max_speed * lag, p.tube, cos_min,
                     None if label is None else (label[t], label[u]), tree(u))[0]

    vn, nxt = [], []
    for t in range(T):
        e = edges[t]
        parts, spans = [], []
        if t + lag < T:
            parts.append(shift(t, t + lag))
            spans.append(lag if frames is None else frames[t + lag] - frames[t])
        if t - lag >= 0:
            parts.append(-shift(t, t - lag))
            spans.append(lag if frames is None else frames[t] - frames[t - lag])
        if not parts:  # movie shorter than the lag: fall back to neighbours
            if fwd[t] is not None:
                parts.append(fwd[t][0])
                spans.append(1 if frames is None else frames[t + 1] - frames[t])
            if bwd[t] is not None:
                parts.append(-bwd[t][0])
                spans.append(1 if frames is None else frames[t] - frames[t - 1])
        if parts and e.n_points:
            if frames is None:
                stack = np.stack([d / sp for d, sp in zip(parts, spans)])
                cnt = np.isfinite(stack).sum(0)
                v = np.where(cnt > 0, np.nansum(stack, 0) / np.maximum(cnt, 1), np.nan)
            else:  # total displacement over total time, whatever frames were left out
                stack = np.stack(parts)
                ok = np.isfinite(stack)
                span = (ok * np.asarray(spans, np.float64)[:, None]).sum(0)
                v = np.where(span > 0, np.where(ok, stack, 0.0).sum(0) / np.maximum(span, 1e-12), np.nan)
            v = _smooth_along(v.astype(np.float32), e, p.smooth_along)
            v = _scan_correct(v.astype(np.float32), e.normal, e.shape[0], p.scan)
        else:
            v = np.full(e.n_points, np.nan, np.float32)
        vn.append(v.astype(np.float32))
        nxt.append(fwd[t][1] if fwd[t] is not None else np.full(e.n_points, -1, np.int64))
    return Tracking(edges=edges, vn=vn, nxt=nxt, seg_track=seg_track, tracks=out,
                    params=p, frames=None if frames is None else frames.copy(), lag=lag)
