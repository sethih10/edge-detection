"""Per-edge measurements from a :class:`~edgetrack.track.Tracking`."""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["measure", "summarise", "points_table", "add_units"]

_SPEED_COLUMNS = (
    "speed_px_per_frame", "speed_sd", "speed_median", "speed_min", "speed_max",
    "abs_speed", "mean_speed_px_per_frame", "mean_abs_speed", "max_abs_speed",
    "uniform_speed", "drift_speed", "mean_uniform_speed", "mean_drift_speed",
)

_START = {
    "start": "present at start",
    "born": "appeared",
    "entered": "entered view",
    "split": "split from",
}
_END = {
    "end": "present at end",
    "vanished": "vanished",
    "left": "left view",
    "merged": "merged into",
}


def _signed_area(p):
    x, y = p[:, 0].astype(np.float64), p[:, 1].astype(np.float64)
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _length(p, closed):
    if len(p) < 2:
        return 0.0
    d = float(np.hypot(*np.diff(p, axis=0).T).sum())
    if closed:
        d += float(np.hypot(*(p[0] - p[-1])))
    return d


def _numbers(tracking):
    """Frame number of every entry of ``tracking.edges``."""
    fr = getattr(tracking, "frames", None)
    return np.arange(len(tracking.edges)) if fr is None else np.asarray(np.round(fr), np.int64)


def measure(tracking, progress=None):
    """One row per (edge, frame). Lengths in px, speeds in px/frame.

    ``frame`` is the frame number of the movie (``tracking.frames``).
    ``progress(done, total)`` is called once per frame.
    """
    rows = []
    fr = _numbers(tracking)
    for t, fe in enumerate(tracking.edges):
        if progress:
            progress(t + 1, len(tracking.edges))
        st = tracking.seg_track[t]
        vn = tracking.vn[t]
        for tid in np.unique(st[st > 0]):
            segs = np.nonzero(st == tid)[0]
            sel = np.concatenate([np.arange(fe.start[s], fe.start[s] + fe.count[s]) for s in segs])
            xy, nrm, v = fe.xy[sel], fe.normal[sel], vn[sel]
            ok = np.isfinite(v)
            length = sum(_length(fe.xy[fe.segment(s)], fe.closed[s]) for s in segs)
            closed = bool(len(segs) == 1 and fe.closed[segs[0]])
            area = np.nan
            kind = "step"
            if closed:
                a = _signed_area(fe.xy[fe.segment(segs[0])])
                area = abs(a)
                kind = "island" if a < 0 else "pit"
            mean_n = nrm.mean(0)
            straightness = float(np.hypot(*mean_n))
            vmean = float(v[ok].mean()) if ok.any() else np.nan
            # heading: where the edge is moving, degrees anticlockwise from +x
            # as seen on screen (y axis points down in image coordinates)
            heading = np.nan
            if straightness > 0.3 and np.isfinite(vmean) and vmean != 0:
                sgn = 1.0 if vmean > 0 else -1.0
                heading = float(np.degrees(np.arctan2(-sgn * mean_n[1], sgn * mean_n[0])) % 360)
            # closed shapes: split the motion into a part that is the same all
            # the way round and a rigid drift,  v_n = uniform + drift . n
            # (least squares over the outline).  The uniform part keeps the sign
            # convention of every other speed: positive = bright side advancing,
            # which is an island growing or a pit filling in.
            uniform = drift_speed = drift_heading = np.nan
            if closed and ok.sum() >= 12:
                A = np.column_stack([nrm[ok, 0], nrm[ok, 1], np.ones(int(ok.sum()))])
                (dx, dy, uniform), *_ = np.linalg.lstsq(A, v[ok].astype(np.float64), rcond=None)
                uniform, drift_speed = float(uniform), float(np.hypot(dx, dy))
                drift_heading = float(np.degrees(np.arctan2(-dy, dx)) % 360)
            wid = fe.width[sel]
            rows.append(
                dict(
                    edge=int(tid),
                    frame=int(fr[t]),
                    kind=kind,
                    n_points=len(sel),
                    n_pieces=len(segs),
                    length_px=length,
                    x_px=float(xy[:, 0].mean()),
                    y_px=float(xy[:, 1].mean()),
                    speed_px_per_frame=vmean,
                    speed_sd=float(v[ok].std()) if ok.sum() > 1 else np.nan,
                    speed_median=float(np.median(v[ok])) if ok.any() else np.nan,
                    speed_min=float(v[ok].min()) if ok.any() else np.nan,
                    speed_max=float(v[ok].max()) if ok.any() else np.nan,
                    abs_speed=float(np.abs(v[ok]).mean()) if ok.any() else np.nan,
                    measured_fraction=float(ok.mean()),
                    heading_deg=heading,
                    contrast=float(np.median(fe.contrast[sel])),
                    width_px=float(np.nanmedian(wid)) if np.isfinite(wid).any() else np.nan,
                    area_px2=area,
                    uniform_speed=uniform,
                    drift_speed=drift_speed,
                    drift_heading_deg=drift_heading,
                )
            )
    cols = [
        "edge", "frame", "kind", "n_points", "n_pieces", "length_px", "x_px", "y_px",
        "speed_px_per_frame", "speed_sd", "speed_median", "speed_min", "speed_max",
        "abs_speed", "measured_fraction", "heading_deg", "contrast", "width_px", "area_px2",
        "uniform_speed", "drift_speed", "drift_heading_deg",
    ]
    df = pd.DataFrame(rows, columns=cols)
    if len(df):
        df = df.sort_values(["edge", "frame"]).reset_index(drop=True)
        df["displacement_px"] = _displacement(df)
    else:
        df["displacement_px"] = []
    return df


def _displacement(df):
    """Distance each edge has advanced since it was first seen.

    The speed is integrated over the whole life (trapezoid rule over frame
    numbers), so the first frame is 0 and a gap of several frames counts for
    its full duration.  Frames without a speed are filled: inside the life
    linearly between the speeds on either side, before the first and after the
    last measured speed with that speed.  (A speed over a window of +-W frames
    is not measured in the first and last W frames, but the edge moves then
    too: integrating only the measured frames would leave out 2W frames of
    motion.)
    """
    out = np.zeros(len(df))
    frame = df["frame"].to_numpy(np.float64)
    speed = df["speed_px_per_frame"].to_numpy(np.float64)
    for idx in df.groupby("edge").indices.values():
        f, v = frame[idx], speed[idx]
        ok = np.isfinite(v)
        if not ok.any() or len(f) < 2:
            continue
        v = np.interp(f, f[ok], v[ok])  # constant beyond the ends
        out[idx] = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(f))])
    return out


def summarise(tracking, per_frame):
    """One row per edge."""
    rows = []
    fr = _numbers(tracking)
    groups = dict(tuple(per_frame.groupby("edge"))) if len(per_frame) else {}
    for tid, tr in sorted(tracking.tracks.items()):
        g = groups.get(tid)
        if g is None:
            continue
        kind = g["kind"].mode().iloc[0]
        rows.append(
            dict(
                edge=tid,
                kind=kind,
                first_frame=int(fr[tr.first]),
                last_frame=int(fr[tr.last]),
                frames_seen=len(g),
                began=_START[tr.start] + (f" edge {tr.start_ref}" if tr.start_ref else ""),
                ended=_END[tr.end] + (f" edge {tr.end_ref}" if tr.end_ref else ""),
                mean_speed_px_per_frame=float(g["speed_px_per_frame"].mean()),
                mean_abs_speed=float(g["abs_speed"].mean()),
                max_abs_speed=float(
                    np.nanmax(np.abs(g["speed_px_per_frame"])) if g["speed_px_per_frame"].notna().any() else np.nan
                ),
                net_displacement_px=float(g["displacement_px"].iloc[-1]),
                mean_uniform_speed=float(g["uniform_speed"].mean()),
                mean_drift_speed=float(g["drift_speed"].mean()),
                mean_length_px=float(g["length_px"].mean()),
                mean_contrast=float(g["contrast"].mean()),
                mean_width_px=float(g["width_px"].mean()),
            )
        )
    return pd.DataFrame(rows, columns=[
        "edge", "kind", "first_frame", "last_frame", "frames_seen", "began", "ended", "mean_speed_px_per_frame",
        "mean_abs_speed", "max_abs_speed", "net_displacement_px", "mean_uniform_speed", "mean_drift_speed",
        "mean_length_px", "mean_contrast", "mean_width_px"])


def points_table(tracking):
    """One row per edge point per frame (can be large)."""
    parts = []
    fr = _numbers(tracking)
    for t, fe in enumerate(tracking.edges):
        tid = tracking.seg_track[t][fe.seg] if fe.n_points else np.zeros(0, np.int64)
        keep = tid > 0
        if not keep.any():
            continue
        along = np.arange(fe.n_points) - fe.start[fe.seg]
        parts.append(
            pd.DataFrame(
                dict(
                    frame=int(fr[t]),
                    edge=tid[keep],
                    point=along[keep],
                    x_px=np.round(fe.xy[keep, 0], 3),
                    y_px=np.round(fe.xy[keep, 1], 3),
                    normal_x=np.round(fe.normal[keep, 0], 4),
                    normal_y=np.round(fe.normal[keep, 1], 4),
                    speed_px_per_frame=np.round(tracking.vn[t][keep], 5),
                    contrast=np.round(fe.contrast[keep], 4),
                )
            )
        )
    if not parts:
        return pd.DataFrame(
            columns=["frame", "edge", "point", "x_px", "y_px", "normal_x", "normal_y",
                     "speed_px_per_frame", "contrast"]
        )
    return pd.concat(parts, ignore_index=True)


def add_units(df, pixel_size=None, unit="nm", frame_interval=None, time_unit="s"):
    """Add physical-unit columns; the pixel and frame columns are never changed.

    A time column goes right after ``frame``; converted lengths, areas and
    speeds are appended at the end of the table.
    """
    df = df.copy()

    def add(name, values, after=None):
        if name in df:  # never overwrite a pixel/frame column
            return
        if after is None:
            df[name] = values
        else:
            df.insert(df.columns.get_loc(after) + 1, name, values)

    if frame_interval:
        if "frame" in df:
            add(f"time_{time_unit}", df["frame"] * frame_interval, after="frame")
    for c in [c for c in df.columns if c.endswith("_frame") and c not in ("first_frame", "last_frame")]:
        base = c[: -len("_per_frame")] if c.endswith("_per_frame") else None
        if base is None:  # a moment, for example half_time_frame
            if frame_interval:
                add(c[: -len("_frame")] + f"_{time_unit}", df[c] * frame_interval)
        elif base.endswith("_px"):
            if pixel_size and frame_interval:
                add(f"{base[:-3]}_{unit}_per_{time_unit}", df[c] * (pixel_size / frame_interval))
        elif base.endswith("_px2"):
            if pixel_size and frame_interval:
                add(f"{base[:-4]}_{unit}2_per_{time_unit}", df[c] * (pixel_size**2 / frame_interval))
        elif frame_interval:
            add(f"{base}_per_{time_unit}", df[c] / frame_interval)
    if pixel_size:
        for c in [c for c in df.columns if c.endswith("_px")]:
            add(c[:-3] + f"_{unit}", df[c] * pixel_size)
        for c in [c for c in df.columns if c.endswith("_px2")]:
            add(c[:-4] + f"_{unit}2", df[c] * pixel_size**2)
    if pixel_size and frame_interval:
        k = pixel_size / frame_interval
        for c in [c for c in df.columns if c in _SPEED_COLUMNS]:
            base = c.replace("_px_per_frame", "")
            add(f"{base}_{unit}_per_{time_unit}", df[c] * k)
    return df
