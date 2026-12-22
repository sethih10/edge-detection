"""Space-time pictures (kymographs) along a drawn line, and what they prove.

A kymograph shows the grey values along one straight line (horizontal) in
every frame (downwards).  A step that crosses the line leaves a trace; the
slant of the trace is its speed along the line.  This is the check an AFM
user knows and trusts, so the followed steps are drawn on it:

* :func:`kymograph`       the picture itself,
* :func:`tracks_on_line`  where the followed steps cross the line, per frame,
* :func:`follow_trace`    the same positions read from the picture alone,
* :func:`slope`           speed along the line and along the step's normal,
* :func:`check_line`      all of it as one table beside the fitted speeds.

Geometry.  ``cos`` is the cosine of the angle between the drawn line (from
its start to its end) and the step's downhill normal.  A step moving at v
along its normal crosses the line at v / cos, so

    speed along the normal = speed along the line x cos,

which also turns the sign: positive = the step advances downhill, whichever
way the line was drawn.  Units: px and frames.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .speed import _frame_numbers, _line, _within, crossings, fit_line

__all__ = ["kymograph", "tracks_on_line", "follow_trace", "slope", "check_line"]


def kymograph(frames, line, width=5, step=1.0, numbers=None, progress=None):
    """Grey values along a drawn line in every frame.

    ``frames``: sequence of 2-D images; ``line``: ``(x0, y0, x1, y1)`` in px;
    ``width``: how many px across the line are averaged (less noise; keep it
    small where steps cross at a slant); ``step``: distance between samples
    along the line (px); ``numbers``: frame number of every image (default
    0, 1, 2 ...); ``progress(done, total)``: called once per frame.

    Returns a dict: ``image`` (float32, one row per frame, one column per
    sample), ``s`` (px from the start of the line, per column), ``frame``
    (frame number, per row), ``line``, ``width``.  Samples outside the picture
    repeat its border.
    """
    import cv2

    x0, y0, ux, uy, length = _line(line)
    n = max(int(round(length / float(step))), 1) + 1
    s = np.linspace(0.0, length, n)
    w = max(int(round(width)), 1)
    off = np.arange(w) - 0.5 * (w - 1)
    mx = np.ascontiguousarray(x0 + s[None, :] * ux - off[:, None] * uy, np.float32)
    my = np.ascontiguousarray(y0 + s[None, :] * uy + off[:, None] * ux, np.float32)
    T = len(frames)
    out = np.empty((T, n), np.float32)
    # cv2.remap takes at most 32767 columns; only the neighbourhood of the line is touched
    for i in range(T):
        img = np.asarray(frames[i], np.float32)
        out[i] = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).mean(0)
        if progress:
            progress(i + 1, T)
    numbers = np.arange(T, dtype=np.float64) if numbers is None else np.asarray(numbers, np.float64)
    if len(numbers) != T:
        raise ValueError("numbers must give one frame number per image")
    return dict(image=out, s=s, frame=numbers, line=tuple(float(v) for v in line), width=w)


def tracks_on_line(tracking, line, frames=None, min_frames=5, min_cos=0.2, jump=3.0, gap=15):
    """Where the followed steps cross a drawn line, frame by frame.

    ``tracking``: result of ``track_edges``; ``line``: ``(x0, y0, x1, y1)`` in
    px; ``frames``: frame number of every analysed frame (default: those of
    the tracking).  Crossings at a grazing angle (``|cos|`` < ``min_cos``) are
    left out.  A step that crosses the line at two places gives two entries:
    crossings belong together when they are less than ``jump`` px apart in
    neighbouring frames (or after a gap of up to ``gap`` frames).  Entries with
    fewer than ``min_frames`` frames are dropped.

    Returns a list of dicts sorted by position along the line: ``step`` (its
    number), ``frame`` (frame numbers), ``s`` (px from the start of the line),
    ``cos`` (per frame), ``polarity``, ``kind`` (0 line, 1 / 2 band edges).
    """
    fr = _frame_numbers(tracking, frames)
    traces = []
    live = {}  # step -> its traces that may still continue
    for t, fe in enumerate(tracking.edges):
        c = crossings(fe, line)
        if not len(c):
            continue
        c = c[np.abs(c[:, 1]) >= min_cos]
        ids = tracking.seg_track[t][c[:, 4].astype(int)]
        for tid in np.unique(ids[ids > 0]):
            rows = c[ids == tid]
            mine = [tr for tr in live.get(tid, []) if t - tr["_t"] <= gap]
            pairs = sorted((abs(r[0] - tr["s"][-1]), i, j) for i, r in enumerate(rows) for j, tr in enumerate(mine)
                           if r[1] * tr["cos"][-1] > 0)
            used_r, used_t = set(), set()
            for d, i, j in pairs:
                if d > jump or i in used_r or j in used_t:
                    continue
                used_r.add(i)
                used_t.add(j)
                tr = mine[j]
                tr["frame"].append(fr[t])
                tr["s"].append(rows[i][0])
                tr["cos"].append(rows[i][1])
                tr["_t"] = t
            for i, r in enumerate(rows):
                if i not in used_r:
                    tr = dict(step=int(tid), frame=[fr[t]], s=[r[0]], cos=[r[1]], polarity=int(r[2]),
                              kind=int(r[3]), _t=t)
                    traces.append(tr)
                    mine.append(tr)
            live[tid] = mine
    out = []
    for tr in traces:
        if len(tr["s"]) < min_frames:
            continue
        tr.pop("_t")
        for k in ("frame", "s", "cos"):
            tr[k] = np.asarray(tr[k], np.float64)
        out.append(tr)
    out.sort(key=lambda tr: float(np.median(tr["s"])))
    return out


def follow_trace(kymo, trace, reach=2.0, smooth=1.0):
    """The trace of a step read from the kymograph itself.

    ``kymo``: result of :func:`kymograph`; ``trace``: one entry of
    :func:`tracks_on_line` (kind 0: a line; polarity 0, a height image, is
    not supported because there a step is not a peak).  In every row the
    strongest peak of the right sign within ``reach`` px of the previous
    position is taken (sub-pixel, parabola through three samples); the search
    starts at the middle of the trace and runs both ways, so only the starting
    point comes from the follower.  Returns a dict like ``trace`` with the
    positions from the picture, over the same span of frames; None for band
    edges, height images, or a trace outside the picture.
    """
    from scipy.ndimage import gaussian_filter1d

    if trace["polarity"] == 0 or trace["kind"] != 0:
        return None
    s_ax, fr = kymo["s"], kymo["frame"]
    dx = s_ax[1] - s_ax[0]
    rows = np.flatnonzero((fr >= trace["frame"][0]) & (fr <= trace["frame"][-1]))
    if len(rows) < 2:
        return None
    img = trace["polarity"] * gaussian_filter1d(kymo["image"], smooth / dx, axis=1)
    mid = len(trace["frame"]) // 2
    r0 = int(np.argmin(np.abs(fr - trace["frame"][mid])))
    pos = np.full(len(fr), np.nan)
    r = max(int(round(reach / dx)), 1)
    for path in (range(r0, rows[-1] + 1), range(r0, rows[0] - 1, -1)):
        s = trace["s"][mid] / dx
        for i in path:
            lo, hi = int(round(s)) - r, int(round(s)) + r + 1
            if lo < 1 or hi > img.shape[1] - 1:
                break
            j = lo + int(np.argmax(img[i, lo:hi]))
            a, b, c = img[i, j - 1], img[i, j], img[i, j + 1]
            den = a - 2 * b + c
            s = j + (float(np.clip(0.5 * (a - c) / den, -0.5, 0.5)) if den < 0 else 0.0)
            pos[i] = s * dx
    ok = np.isfinite(pos)
    cos = np.interp(fr[ok], trace["frame"], trace["cos"])
    return dict(step=trace["step"], frame=fr[ok], s=pos[ok], cos=cos, polarity=trace["polarity"], kind=0)


def slope(trace, between=None):
    """Speed of one trace on the kymograph.

    ``trace``: an entry of :func:`tracks_on_line` or the result of
    :func:`follow_trace`; ``between``: ``(first, last)`` frame numbers to use
    (default all).  The line is fitted as in ``edgetrack.speed.fit_line``:
    even and odd frames have their own offset, the error allows for
    neighbouring frames being alike.

    Returns a dict: ``along`` and ``along_se`` (px/frame along the drawn
    line, positive towards its end), ``normal`` and ``normal_se`` (px/frame
    along the step's downhill normal = ``along`` x ``cos``, positive =
    advancing), ``cos`` (mean), ``angle_deg`` (between the drawn line and the
    normal, 0 = at right angles to the step), ``n`` (frames), ``rms`` (px),
    ``fit`` (the dict of ``fit_line``, to draw the straight line).
    """
    use = _within(trace["frame"], between)
    f = fit_line(trace["frame"][use], trace["s"][use])
    cos = float(np.mean(trace["cos"][use])) if use.any() else float("nan")
    ang = float(np.degrees(np.arccos(min(abs(cos), 1.0)))) if np.isfinite(cos) else float("nan")
    return dict(along=f["v"], along_se=f["se"], normal=f["v"] * cos, normal_se=f["se"] * abs(cos),
                cos=cos, angle_deg=ang, n=f["n"], rms=f["rms"], fit=f)


def check_line(tracking, line, kymo=None, table=None, frames=None, between=None, min_frames=12, **kw):
    """The kymograph check as a table: every trace beside the fitted speed.

    ``tracking``, ``line``, ``frames`` and ``kw`` as for
    :func:`tracks_on_line`; ``kymo``: result of :func:`kymograph` along the
    same line (adds the slope read from the picture alone); ``table``: result
    of ``edgetrack.speed.fit_tracks`` (adds the fitted speed of the whole
    step); ``between``: ``(first, last)`` frame numbers (use the same for the
    table).

    Returns ``(rows, traces)``: a DataFrame with one row per trace and the
    list of traces in the same order.  Columns: ``step``, ``s`` (median
    position, px), ``frames`` (number), ``angle_deg``, ``along`` (px/frame
    along the line), ``automatic``, ``automatic_se`` (px/frame along the
    normal, from the followed step where it crosses the line), ``picture``,
    ``picture_se`` (the same from the kymograph alone; NaN where it cannot be
    read), ``fitted``, ``fitted_se`` (whole step; NaN without ``table``).
    The first two speak of one place on the step, the last of its whole
    length: they differ where a step does not move as one.
    """
    fitted = {} if table is None else {int(r["step"]): r for r in table.to_dict("records")}
    rows, keep = [], []
    for tr in tracks_on_line(tracking, line, frames, **kw):
        a = slope(tr, between)
        if a["n"] < min_frames:
            continue
        pic = follow_trace(kymo, tr) if kymo is not None else None
        p = slope(pic, between) if pic is not None else {}
        f = fitted.get(tr["step"], {})
        rows.append(dict(step=tr["step"], s=float(np.median(tr["s"])), frames=a["n"], angle_deg=a["angle_deg"],
                         along=a["along"], automatic=a["normal"], automatic_se=a["normal_se"],
                         picture=p.get("normal", np.nan), picture_se=p.get("normal_se", np.nan),
                         fitted=f.get("speed", np.nan), fitted_se=f.get("se", np.nan)))
        keep.append(tr)
    cols = ["step", "s", "frames", "angle_deg", "along", "automatic", "automatic_se", "picture", "picture_se",
            "fitted", "fitted_se"]
    return pd.DataFrame(rows, columns=cols), keep
