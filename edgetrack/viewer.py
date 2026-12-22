"""Build the interactive viewer: one self-contained HTML file.

The page is assembled from ``viewer/index.html``, ``viewer/style.css`` and
``viewer/app.js``; the tracked edges and the movie frames are embedded as JSON
so the file opens anywhere, with no server and no installation.
"""

from __future__ import annotations

import base64
import json
import math
import os
from dataclasses import asdict

import numpy as np

from .pipeline import plain

__all__ = ["build_payload", "render_page", "write_viewer"]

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
    tk = result.tracking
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

    pf = result.per_frame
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
                f=[int(v) for v in g["frame"]],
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
        settings=plain(asdict(p)),
        info=plain(result.info),
    )
    return dict(meta=meta, images=images, frames=frames, tracks=tracks)


def _read(name):
    with open(os.path.join(_HERE, name), encoding="utf-8") as fh:
        return fh.read()


def render_page(payload=None, app=None):
    """Assemble the page. ``payload`` embeds a result; ``app`` enables live mode."""
    html = _read("index.html")
    html = html.replace("/*__STYLE__*/", _read("style.css"))
    html = html.replace("/*__SCRIPT__*/", _read("app.js").replace("</script", "<\\/script"))
    # "<" only ever occurs inside JSON strings; written as an escape it cannot
    # end the script block or open a comment, whatever a movie is called
    data = "null" if payload is None else json.dumps(payload, separators=(",", ":"), allow_nan=False)
    html = html.replace("__EDGETRACK_DATA__", data.replace("<", "\\u003c"))
    html = html.replace("__EDGETRACK_APP__", json.dumps(app or None).replace("<", "\\u003c"))
    return html


def write_viewer(result, path, name=None, **kwargs):
    """Write the self-contained viewer for ``result`` to ``path``."""
    payload = build_payload(result, name=name, **kwargs)
    html = render_page(payload)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(html)
    return path
