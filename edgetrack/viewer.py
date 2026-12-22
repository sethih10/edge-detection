"""Build the page: the live one for the server, and the self-contained saved file.

The page is ``ui/index.html`` with its style sheets and script put inside;
results and pictures are embedded as JSON (format 2, :func:`page_payload`,
described in ``_work/spec/api.md``), so a saved file opens anywhere with no
server and no installation.  As long as ``ui/app.js`` does not exist, the page
of version 1 (``viewer/``) is used with its own payload (format 1,
:func:`build_payload`).
"""

from __future__ import annotations

import base64
import json
import math
import os
from dataclasses import asdict

import numpy as np

from .pipeline import plain

__all__ = ["page_payload", "overlay_frame", "saved_page", "has_new_page", "build_payload", "render_page",
           "write_viewer"]

_UI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui")
_HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "viewer")
_V_SCALE = 256.0  # speeds are stored as int16 in units of 1/256 px per frame
_V_NAN = -32768
FORMAT_VERSION = 1


def _b64(arr):
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii")


def _clean(values, digits=3):
    """Round a float array to a JSON list, with None for missing values."""
    out = []
    for v in np.asarray(values, dtype=np.float64).tolist():
        out.append(None if (v is None or not math.isfinite(v)) else round(v, digits))
    return out


def _nice_ceiling(x):
    """Smallest of 1, 1.5, 2, 3, 4, 5, 6, 8 x 10^n that is >= x."""
    if not (x > 0) or not math.isfinite(x):
        return 1.0
    e = math.floor(math.log10(x))
    for m in (1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0):
        if m * 10**e >= x * 0.999:
            return float(f"{m * 10**e:.6g}")
    return 10.0 ** (e + 1)


def _encode_images(display, quality=88, budget=24_000_000):
    """JPEG frames as base64, shrunk if the movie would make the page too heavy.

    Returns ``(images, scale)``.  Only the pictures are shrunk; the edges drawn
    on top keep their full resolution.
    """
    import cv2

    def encode(frames):
        out = []
        for f in frames:
            ok, buf = cv2.imencode(".jpg", f, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
            if not ok:
                raise RuntimeError("Could not encode a frame as JPEG")
            out.append(base64.b64encode(buf.tobytes()).decode("ascii"))
        return out

    images, scale = encode(display), 1.0
    total = sum(len(s) for s in images)
    if budget and total > budget:
        # JPEG size grows a little slower than the pixel count
        scale = max(0.25, min(1.0, (budget / total) ** 0.6))
        H, W = display.shape[1:]
        size = (max(16, int(round(W * scale))), max(16, int(round(H * scale))))
        images = encode([cv2.resize(f, size, interpolation=cv2.INTER_AREA) for f in display])
    return images, scale


def _pack_frame(fe, vn, seg_track, stride, cscale):
    """Pack the kept points of one frame.

    Returns ``(segs, pts_b64, source, index_map)``: ``source`` holds the full
    index of every exported point and ``index_map`` sends a full point index
    of this frame to its index among the exported points (-1 if not exported).
    """
    segs = []
    xs, ys, vs, src = [], [], [], []
    index_map = np.full(fe.n_points, -1, np.int64)
    n_out = 0
    for s in range(fe.n_segments):
        tid = int(seg_track[s])
        if tid <= 0:
            continue
        s0, cnt = int(fe.start[s]), int(fe.count[s])
        local = np.arange(0, cnt, stride)
        if not fe.closed[s] and local[-1] != cnt - 1:
            local = np.append(local, cnt - 1)  # keep the far end of open edges
        sel = s0 + local
        # nearest exported point for every full-resolution point of the segment
        near = np.clip(np.round(np.arange(cnt) / stride).astype(np.int64), 0, len(local) - 1)
        index_map[s0 : s0 + cnt] = n_out + near
        segs.append([tid, n_out, len(sel), 1 if fe.closed[s] else 0])
        xs.append(fe.xy[sel, 0])
        ys.append(fe.xy[sel, 1])
        vs.append(vn[sel])
        src.append(sel)
        n_out += len(sel)
    if n_out == 0:
        return segs, "", np.zeros(0, np.int64), index_map
    x = np.round(np.concatenate(xs) * cscale).clip(-32767, 32767).astype("<i2")
    y = np.round(np.concatenate(ys) * cscale).clip(-32767, 32767).astype("<i2")
    v = np.concatenate(vs)
    vq = np.where(np.isfinite(v), np.clip(np.round(v * _V_SCALE), -32767, 32767), _V_NAN)
    src = np.concatenate(src)
    return segs, _b64(np.concatenate([x, y, vq.astype("<i2")])), src, index_map


def build_payload(result, name=None, stride=None, max_points=1_500_000, quality=88,
                  image_budget=24_000_000):
    """Everything the viewer needs, as a JSON-serialisable dict."""
    tk, pf = _legacy_tracking(result)
    p = result.params
    T = len(tk.edges)
    H, W = result.display.shape[1:]
    kept_points = sum(
        int(tk.edges[t].count[tk.seg_track[t] > 0].sum()) for t in range(T)
    )
    if stride is None:
        stride = max(1, int(math.ceil(kept_points / max_points)))
    cscale = float(min(16, max(1, 32767 // max(W, H))))

    packed = [
        _pack_frame(tk.edges[t], tk.vn[t], tk.seg_track[t], stride, cscale)
        for t in range(T)
    ]
    frames = []
    for t in range(T):
        segs, pts, src, _ = packed[t]
        nxt_b64 = ""
        if len(segs):
            nx = tk.nxt[t][src]
            if t + 1 < T and len(packed[t + 1][3]):
                nmap = packed[t + 1][3]
                nx = np.where(nx >= 0, nmap[np.clip(nx, 0, len(nmap) - 1)], -1)
            else:
                nx = np.full(len(src), -1, np.int64)
            nxt_b64 = _b64(nx.astype("<i4"))
        frames.append({"segs": segs, "pts": pts, "nxt": nxt_b64})

    index = {int(f): k for k, f in enumerate(result.frames_used)}
    tracks = []
    groups = dict(tuple(pf.groupby("edge"))) if len(pf) else {}
    for tid, tr in sorted(tk.tracks.items()):
        g = groups.get(tid)
        if g is None:
            continue
        tracks.append(
            dict(
                id=int(tid),
                kind=str(g["kind"].mode().iloc[0]),
                first=int(tr.first),
                last=int(tr.last),
                began=[tr.start, int(tr.start_ref)],
                ended=[tr.end, int(tr.end_ref)],
                f=[index[int(v)] for v in g["frame"]],  # this page counts the frames used
                kinds="".join(k[0] for k in g["kind"]),  # s / i / p per frame
                v=_clean(g["speed_px_per_frame"], 4),
                sd=_clean(g["speed_sd"], 4),
                vabs=_clean(g["abs_speed"], 4),
                len=_clean(g["length_px"], 2),
                cx=_clean(g["x_px"], 2),
                cy=_clean(g["y_px"], 2),
                head=_clean(g["heading_deg"], 1),
                con=_clean(g["contrast"], 4),
                wid=_clean(g["width_px"], 3),
                area=_clean(g["area_px2"], 1),
                grow=_clean(g["uniform_speed"], 4),
                drift=_clean(g["drift_speed"], 4),
                dhead=_clean(g["drift_heading_deg"], 1),
                pieces=[int(v) for v in g["n_pieces"]],
            )
        )

    # colour range for speeds: a round number that most points stay within,
    # tight enough that typical edges are clearly red or blue (faster points
    # simply take the full colour)
    allv = [
        tk.vn[t][np.isfinite(tk.vn[t]) & (tk.seg_track[t][tk.edges[t].seg] > 0)]
        for t in range(T) if tk.edges[t].n_points
    ]
    allv = np.abs(np.concatenate(allv)) if allv else np.zeros(0)
    vmax = _nice_ceiling(float(np.percentile(allv, 90))) if len(allv) > 1 else 1.0
    images, image_scale = _encode_images(result.display, quality, image_budget)

    meta = dict(
        format=FORMAT_VERSION,
        name=name or result.info.get("source") or "movie",
        width=int(W),
        height=int(H),
        n_frames=int(T),
        coord_scale=cscale,
        v_scale=_V_SCALE,
        v_nan=_V_NAN,
        stride=int(stride),
        vmax=float(vmax),
        image_scale=round(float(image_scale), 4),
        pixel_size=p.pixel_size,
        unit=p.unit,
        frame_interval=p.frame_interval,
        time_unit=p.time_unit,
        settings=plain({**_legacy_settings(result), **{k: v for k, v in asdict(p).items() if v is not None}}),
        info=plain(result.info),
    )
    return dict(meta=meta, images=images, frames=frames, tracks=tracks)


def _legacy_tracking(result):
    """Tracking and per-frame table for the page of version 1, also for two-level movies."""
    if result.tracking is not None:
        return result.tracking, result.per_frame
    from .measure import measure
    from .track import Track, Tracking

    d, used = result.domains, result.frames_used
    edges = [d.edges[i] for i in used]
    owner = [d.seg_domain[i] for i in used]
    tracks = {}
    for t, ids in enumerate(owner):
        for k in np.unique(ids[ids > 0]).tolist():
            tracks.setdefault(k, Track(k, t, t, "start")).last = t
    tk = Tracking(edges=edges, vn=[d.vn[i] for i in used], seg_track=owner, tracks=tracks,
                  nxt=[np.full(e.n_points, -1, np.int64) for e in edges], frames=np.asarray(used, float))
    return tk, measure(tk)


def _legacy_settings(result):
    u = result.used
    return dict(sensitivity=u.get("sensitivity", 1.0), sigma=None, min_length=u.get("min_length", 12.0),
                max_speed=u.get("max_speed", 6.0), lag=u["lag"], min_lifetime=u["min_lifetime"],
                level="none", scan=result.params.scan)


def _read(name, folder=_HERE):
    with open(os.path.join(folder, name), encoding="utf-8") as fh:
        return fh.read()


def _script_json(obj):
    """JSON that can stand inside a script element.

    "<" only ever occurs inside JSON strings; written as an escape it cannot end
    the script block or open a comment, whatever a movie is called.
    """
    return json.dumps(obj, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")


def has_new_page():
    """True when the interface of version 2 is complete (``ui/app.js`` exists)."""
    return all(os.path.exists(os.path.join(_UI, f)) for f in ("index.html", "app.js"))


def _new_page(payload=None, app=None):
    """``ui/index.html`` with every style sheet and script inside and the two data blocks."""
    html = _read("index.html", _UI)

    def put(tag, text):
        nonlocal html
        if tag not in html:
            raise RuntimeError(f"ui/index.html has no {tag}")
        html = html.replace(tag, text, 1)

    for css in ("tokens.css", "fonts.css", "app.css"):
        put(f'<link rel="stylesheet" href="{css}">', "<style>\n" + _read(css, _UI) + "\n</style>")
    data = ('<script id="edgetrack-app" type="application/json">'
            + (json.dumps(app).replace("<", "\\u003c") if app else "null") + "</script>\n"
            '<script id="edgetrack-data" type="application/json">'
            + ("null" if payload is None else _script_json(payload)) + "</script>\n")
    put('<script src="app.js"></script>',
        data + "<script>\n" + _read("app.js", _UI).replace("</script", "<\\/script") + "\n</script>")
    return html


def render_page(payload=None, app=None, new=None):
    """Assemble the page. ``payload`` embeds a result; ``app`` enables live mode.

    ``new``: True for the interface of version 2, False for the page of version 1
    (default: version 2 as soon as it is there).  The payload must be of the same
    version: :func:`page_payload` or :func:`build_payload`.
    """
    if has_new_page() if new is None else new:
        return _new_page(payload, app)
    html = _read("index.html")
    html = html.replace("/*__STYLE__*/", _read("style.css"))
    html = html.replace("/*__SCRIPT__*/", _read("app.js").replace("</script", "<\\/script"))
    html = html.replace("__EDGETRACK_DATA__", "null" if payload is None else _script_json(payload))
    html = html.replace("__EDGETRACK_APP__", json.dumps(app or None).replace("<", "\\u003c"))
    return html


def write_viewer(result, path, name=None, new=None, **kwargs):
    """Write the self-contained page for ``result`` to ``path`` (``new`` as in :func:`render_page`)."""
    new = has_new_page() if new is None else new
    html = saved_page(result, name=name) if new else render_page(build_payload(result, name=name, **kwargs), new=False)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(html)
    return path


# ====================================================================== #
# payload of version 2 (documented in _work/spec/api.md)
# ====================================================================== #
def _f4(a):
    return _b64(np.asarray(a, "<f4"))


def _r(x, digits=6):
    """A number for JSON with ``digits`` significant figures; None when missing."""
    if x is None:
        return None
    x = float(x)
    return None if not math.isfinite(x) else float(f"{x:.{digits}g}")


def _ceil125(x):
    """Smallest of 1, 2, 5 x 10^n that is >= x."""
    if not (x and x > 0 and math.isfinite(x)):
        return 0.01
    e = math.floor(math.log10(x))
    return next(float(f"{m * 10.0**e:.6g}") for m in (1, 2, 5, 10) if m * 10.0**e >= x * 0.9999)


def coord_scale(shape):
    """Units per px of the int16 coordinates: a power of two, at most 32."""
    room = 32000.0 / (max(shape) + 64)
    return int(min(32, 2 ** max(int(math.floor(math.log2(max(room, 1.0)))), 0)))


def overlay_frame(fe, i, scale, owner=None, vn=None, v_scale=None, stride=1, shift=None):
    """The edges of one frame, packed for the page (section 4.2 of api.md).

    ``owner``: number of the step or domain of every segment; ``vn``: speed of
    every point; ``stride``: keep every n-th point and both ends of open lines;
    ``shift``: added to the positions (to go back to the frame as recorded).
    """
    cnt, start = fe.count.astype(np.int64), fe.start.astype(np.int64)
    pol = getattr(fe, "polarity", None)
    kind = getattr(fe, "kind", None)
    if fe.n_points == 0:
        return dict(i=int(i), n=0, segs=[], xy="", **({} if vn is None else {"v": ""}))
    if stride > 1:
        local = np.arange(fe.n_points) - start[fe.seg]
        keep = local % stride == 0
        keep |= (local == cnt[fe.seg] - 1) & ~fe.closed[fe.seg]
        sel = np.flatnonzero(keep)
        cnt = np.bincount(fe.seg[sel], minlength=fe.n_segments)
        start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    else:
        sel = slice(None)
    xy = fe.xy[sel] if shift is None else fe.xy[sel] + np.asarray(shift, np.float32)
    q = np.clip(np.round(xy * scale), -32767, 32767).astype("<i2")
    segs = [[int(owner[s]) if owner is not None else 0, int(start[s]), int(cnt[s]), int(bool(fe.closed[s])),
             int(pol[s]) if pol is not None else 0, int(kind[s]) if kind is not None else 0]
            for s in range(fe.n_segments)]
    out = dict(i=int(i), n=int(len(q)), segs=segs, xy=_b64(q.T))
    if vn is not None:
        v = np.asarray(vn)[sel]
        with np.errstate(invalid="ignore"):
            out["v"] = _b64(np.where(np.isfinite(v), np.clip(np.round(np.nan_to_num(v) * v_scale), -32767, 32767),
                                     _V_NAN).astype("<i2"))
    return out


def shift_json(shift):
    if shift is None:
        return None
    return dict(dx=[round(float(v), 2) for v in shift[:, 0]], dy=[round(float(v), 2) for v in shift[:, 1]])


def movie_json(result, name=None):
    ws = result.workspace
    T, H, W = ws.frames.shape
    return dict(name=name or result.info.get("source") or "movie", width=W, height=H, n_frames=T,
                fps=ws.fps, display=display_range(ws))


def display_range(ws):
    """The values shown as grey 0 and 255 in the original view (``{"lo", "hi"}``).

    An 8-bit movie is shown as it is, so that the grey value under the pointer is
    the value in the file.
    """
    def make():
        f = ws.frames
        part = np.stack([f[i] for i in np.unique(np.linspace(0, len(f) - 1, min(len(f), 12)).astype(int))])
        if part.min() >= 0 and part.max() <= 255 and part.max() > 1.5 and np.array_equal(part, np.round(part)):
            return dict(lo=0.0, hi=255.0)
        lo, hi = np.percentile(part, [0.3, 99.7])
        return dict(lo=float(lo), hi=float(hi) if hi > lo else float(lo) + 1.0)

    return ws.cached("display", "range", make)


def page_payload(result, name=None, run_id=1, max_points=1_500_000, images=False, progress=None,
                 image_budget=24_000_000):
    """Everything the page shows, as plain values ready for JSON.

    ``images``: also the pictures and the smaller tables (for the saved page).
    ``max_points``: edge points in all; above it every second, third ... point
    along the edges is sent.  ``progress(done, total)``: called once per frame;
    an exception raised in it stops the work.
    """
    from . import __version__

    r, used = result, result.frames_used
    ws = r.workspace
    domains = r.domains is not None
    if domains:
        edges = [r.domains.edges[i] for i in used]
        vn = [r.domains.vn[i] for i in used]
        owner = [r.domains.seg_domain[i] for i in used]
        back = None  # outlines are in the coordinates of the frame as recorded
    else:
        edges, vn, owner = r.tracking.edges, r.tracking.vn, r.tracking.seg_track
        back = r.shift
    keep = [e.n_points if domains else int(e.count[o > 0].sum()) if e.n_segments else 0 for e, o in zip(edges, owner)]
    stride = max(1, int(math.ceil(sum(keep) / max_points)))
    finite = [v[np.isfinite(v)] for v in vn]
    finite = np.abs(np.concatenate(finite)) if finite else np.zeros(0)
    top = float(finite.max()) if len(finite) else 1.0
    v_scale = float(2.0 ** math.floor(math.log2(32000.0 / max(top, 1e-6))))
    # the speed at a point has long tails (noise, short pieces): the colour scale ends where four in
    # five points stay within it, so that typical edges are clearly coloured
    vmax = _ceil125(float(np.percentile(finite, 80))) if len(finite) else 0.01
    scale = coord_scale(ws.frames.shape[1:])
    frames = []
    for k, i in enumerate(used):
        if progress:
            progress(k + 1, len(used))
        fe, own, v = edges[k], owner[k], vn[k]
        if not domains and fe.n_segments and (own <= 0).any():
            fe, own, v = _only(fe, own, v)  # pieces that were not followed are noise
        frames.append(overlay_frame(fe, i, scale, own, v, v_scale, stride, None if back is None else back[i]))
    files = [dict(what=w, name=f) for w, f in r.file_names(name)]
    out = dict(
        format=2, kind=r.kind, id=int(run_id), movie=movie_json(r, name),
        made=dict(version=__version__, finished=r.finished.isoformat(), seconds=r.info.get("seconds")),
        look=r.look.to_json(), settings=r.params.to_json(),
        used={k: v for k, v in r.used.items() if k != "frames"}, changed=r.changed,
        used_frames=[int(i) for i in used], shift=shift_json(r.shift), summary=r.overview(), notes=r.notes,
        vmax=vmax, overlay=dict(coord_scale=scale, v_scale=v_scale, v_nan=_V_NAN, stride=stride, frames=frames),
        steps=[] if domains else _steps_json(r), families=[] if domains else _families_json(r),
        floor=dict(r.floor) if r.floor else None, domains=_domains_json(r) if domains else None,
        files=files, methods=r.methods(), images=None, csv=None)
    out = plain(out)
    if images:
        out["images"] = _pictures(r, image_budget)
        csv = {}
        for key, df in r.tables(points=False).items():
            if df.size < 60_000:
                csv[key + ".csv"] = df.to_csv(index=False, float_format="%.6g")
        csv["settings.json"] = r.file_text("settings.json")
        csv["methods.txt"] = r.file_text("methods.txt")
        out["csv"] = csv
    return out


def _only(fe, owner, v):
    """The followed segments of a frame alone."""
    from .detect import FrameEdges

    good = owner > 0
    pts = good[fe.seg]
    new = np.cumsum(good) - 1
    cnt = fe.count[good]
    g = FrameEdges(xy=fe.xy[pts], normal=fe.normal[pts], strength=fe.strength[pts], contrast=fe.contrast[pts],
                   width=fe.width[pts], seg=new[fe.seg[pts]].astype(np.int32),
                   start=np.concatenate([[0], np.cumsum(cnt)[:-1]]).astype(np.int64) if len(cnt) else cnt,
                   count=cnt, closed=fe.closed[good], shape=fe.shape)
    for a in ("polarity", "kind"):
        if hasattr(fe, a):
            setattr(g, a, getattr(fe, a)[good])
    return g, owner[good], v[pts]


def _steps_json(r):
    from .speed import displacement_series

    t = r.steps_table()
    at = {int(f): k for k, f in enumerate(r.frames_used)}
    between = None if r.used["between"] == [r.used["first"], r.used["last"]] else r.used["between"]
    rows = []
    for s in t.to_dict("records"):
        kind = s["shape"] if s["shape"] in ("island", "pit") else s["line_type"]
        row = dict(
            id=int(s["step"]), kind=kind, polarity=int(s["polarity"]), heading=_r(s["direction_deg"], 5),
            speed=_r(s["speed_px_per_frame"]), se=_r(s["se_px_per_frame"], 4), se_reading=_r(s["se_reading_px_per_frame"], 4),
            sense=s["sense"], limit=_r(s["limit_px_per_frame"], 4), steady=bool(s["steady"]),
            speed_early=_r(s["speed_early_px_per_frame"], 4), speed_late=_r(s["speed_late_px_per_frame"], 4),
            n=int(s["frames_seen"]), first=int(s["first_frame"]), last=int(s["last_frame"]),
            length=_r(s["length_px"], 5), scatter=_r(s["scatter_px"], 4), quality=s["quality"], reason=s["reason"],
            family=int(s["family"]), x=_r(s["x_px"], 5), y=_r(s["y_px"], 5), began=s["began"].replace("edge", "step"),
            ended=s["ended"].replace("edge", "step"), series=None)
        if row["speed"] is not None:
            d = r.series.get(row["id"]) if r.series else None
            if d is None:
                d = displacement_series(r.tracking, row["id"], between=between)
            row["series"] = _series_json(d, at, between)
        rows.append(row)
    return rows


def _series_json(d, at, between=None):
    k = np.array([at[int(f)] for f in d["frame"]])
    pos = np.full(k[-1] - k[0] + 1, np.nan, np.float32)
    pos[k - k[0]] = d["displacement"]
    f = d["fit"]
    a, b = between or (int(d["frame"][0]), int(d["frame"][-1]))
    return dict(k=int(k[0]), pos=_f4(pos), v=_r(f["v"]), t0=_r(f["t0"]), y0=_r(f["intercept"]), a=int(a), b=int(b),
                breaks=[int(x) for x in d.get("breaks", [])])


def _families_json(r):
    return [dict(family=int(f["family"]), heading=_r(f["heading_deg"], 5), heading_sd=_r(f["heading_sd"], 4),
                 n=int(f["n"]), speed=_r(f["speed_mean"]), speed_sd=_r(f["speed_sd"], 4),
                 speed_median=_r(f["speed_median"])) for f in r.families.to_dict("records")]


def _domains_json(r):
    d = r.domains
    s, av, li = d.summary, d.avrami, d.line
    t = d.frames.set_index("frame").loc[r.frames_used]
    at = {int(f): k for k, f in enumerate(r.frames_used)}

    def col(name, digits=5):
        return [_r(v, digits) for v in t[name]]

    areas = dict(tuple(d.domain_areas.groupby("domain"))) if len(d.domain_areas) else {}
    rows = []
    for q in d.domains.to_dict("records"):
        g = areas[q["domain"]]
        g = g[g["frame"].isin(at)]
        series = None
        if len(g):
            k = g["frame"].map(at).to_numpy()
            a = np.full(k[-1] - k[0] + 1, np.nan)
            a[k - k[0]] = g["area_px2"]
            series = dict(k=int(k[0]), area=_f4(a))
        rows.append(dict(id=int(q["domain"]), first=int(q["first_frame"]), last=int(q["last_frame"]),
                         n=int(q["frames_seen"]), began=q["began"], ended=q["ended"], merged_into=int(q["merged_into"]),
                         area_first=int(q["area_first_px2"]), area_last=int(q["area_last_px2"]),
                         area_max=int(q["area_max_px2"]), area_rate=_r(q["area_rate_px2_per_frame"], 4),
                         x=_r(q["x_px"], 5), y=_r(q["y_px"], 5), touches_border=bool(q["touches_border"]), series=series))
    return dict(
        series=dict(coverage=col("coverage"), fit_line=col("fit_line"), fit_avrami=col("fit_avrami"),
                    boundary_px=col("boundary_px"), n_domains=[int(v) for v in t["n_domains"]],
                    front_speed=col("front_speed_px_per_frame"), n_appeared=[int(v) for v in t["n_appeared"]],
                    n_merged=[int(v) for v in t["n_merged"]]),
        line=dict(rate=_r(li["b"]), se=_r(li["b_se"], 3), rms=_r(li["rms"], 3), half_time=_r(li["half_time"])),
        avrami=dict(half_time=_r(av["half_time"]), n=_r(av["n"], 4), n_low=_r(av["n_low"], 4), n_high=_r(av["n_high"], 4),
                    pinned=not av["n_at_limit"], k=_r(av["k"], 4), t0=_r(av["t0"], 5), rms=_r(av["rms"], 3), note=av["note"]),
        summary=dict(coverage_first=_r(s["coverage_first"]), coverage_last=_r(s["coverage_last"]),
                     front_speed=_r(s["front_speed"]), front_speed_median=_r(s["front_speed_median"]),
                     front_speed_spread=_r(s["front_speed_spread"], 4), boundary_first=_r(s["boundary_first_px"]),
                     boundary_last=_r(s["boundary_last_px"]), domains_first=s["domains_first"],
                     domains_last=s["domains_last"], n_appeared=s["n_appeared"], n_merged=s["n_merged"],
                     n_vanished=s["n_vanished"], growth_by_fastest_5pct=_r(s["growth_by_fastest_5pct"], 3)),
        by_direction=[dict(direction=q["direction_deg"], mean=_r(q["speed_px_per_frame"], 4), se=_r(q["se_px_per_frame"], 3),
                           sd=_r(q["sd_px_per_frame"], 3), median=_r(q["median_px_per_frame"], 4), n=int(q["n_points"]),
                           boundary_share=_r(q["boundary_share"], 3), area_share=_r(q["area_share"], 3))
                      for q in d.by_direction.to_dict("records")],
        by_direction_reliable=bool(d.by_direction_reliable), one_sided_deg=_r(d.direction["one_sided_deg"], 4),
        fast_axis_deg=_r(d.direction["fast_axis_deg"], 4), list=rows,
        events=[[int(e["frame"]), e["event"], int(e["domain"]), int(e["into"]), _r(e["x_px"], 5), _r(e["y_px"], 5)]
                for e in d.events.to_dict("records")],
        view=None if d.common_view is None else [_r(v, 6) for v in d.common_view])


def _pictures(r, budget):
    """The pictures of the used frames for the saved page."""
    import cv2

    used = r.frames_used
    if r.domains is not None:
        data = []
        for i in used:
            ok, buf = cv2.imencode(".png", r.picture(i), [cv2.IMWRITE_PNG_BILEVEL, 1])
            data.append(base64.b64encode(buf.tobytes()).decode("ascii"))
        return dict(view="prepared", type="image/png", scale=1.0, frames=list(used), data=data)
    # judge the size from a few frames, then encode every frame once
    few = [r.picture(used[k]) for k in np.unique(np.linspace(0, len(used) - 1, 6).astype(int))]
    total = np.mean([len(s) for s in _encode_images(np.stack(few), 85, None)[0]]) * len(used)
    H, W = few[0].shape
    scale = 1.0 if total <= budget else max(0.35, min(1.0, (budget / total) ** 0.6))
    size = (max(16, int(round(W * scale))), max(16, int(round(H * scale))))
    data = []
    for i in used:
        img = r.picture(i)
        img = img if scale == 1.0 else cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        data += _encode_images(img[None], 85, None)[0]
    return dict(view="prepared", type="image/jpeg", scale=round(size[0] / W, 4), frames=list(used), data=data)


def saved_page(result, name=None):
    """The text of the one-file page for a result."""
    if has_new_page():
        return _new_page(page_payload(result, name=name, images=True))
    return render_page(build_payload(result, name=name), new=False)
