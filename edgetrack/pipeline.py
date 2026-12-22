"""The whole analysis in one call: movie in, tracked edges and tables out."""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from . import detect as _detect
from . import measure as _measure
from . import preprocess as _pre
from . import track as _track

__all__ = ["Params", "Result", "analyze", "plain"]


def plain(obj):
    """Plain Python values for JSON: NumPy scalars unwrapped, NaN/inf as None."""
    if isinstance(obj, dict):
        return {str(k): plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return plain(obj.tolist())
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


@dataclass
class Params:
    """Everything a user may want to change. The defaults suit most movies."""

    # --- finding edges ---
    sensitivity: float = 1.0  # >1 picks up fainter edges, <1 only strong ones
    sigma: float | None = None  # smoothing scale in px; None = choose from the noise
    min_length: float = 12.0  # ignore edges shorter than this (px)
    gap: float = 4.0  # bridge breaks in an edge up to this size (px)
    # --- following edges ---
    max_speed: float = 6.0  # fastest motion to look for (px per frame)
    lag: int = 1  # measure speed over +/- this many frames (raise for slow edges)
    min_lifetime: int = 3  # ignore edges seen in fewer frames than this
    # --- optional AFM clean-up ---
    level: str = "none"  # "none" | "plane" | "rows" | "auto"
    temporal_sigma: float = 0.0  # average over neighbouring frames (frames)
    scan: str = "none"  # raster-scan correction: "none" | "down" | "up"
    # --- units (only used for labelling and conversion) ---
    pixel_size: float | None = None  # length of one pixel
    unit: str = "nm"
    frame_interval: float | None = None  # time between frames
    time_unit: str = "s"

    def validate(self):
        # plain Python numbers, whatever was passed in (NumPy scalars from a
        # parameter sweep would otherwise fail when the settings are saved)
        for name in ("sensitivity", "min_length", "gap", "max_speed", "temporal_sigma"):
            setattr(self, name, float(getattr(self, name)))
        for name in ("lag", "min_lifetime"):
            setattr(self, name, int(getattr(self, name)))
        for name in ("sigma", "pixel_size", "frame_interval"):
            value = getattr(self, name)
            setattr(self, name, None if value is None else float(value))
        self.unit, self.time_unit = str(self.unit), str(self.time_unit)
        for name in ("sigma", "pixel_size", "frame_interval"):
            value = getattr(self, name)
            if value is not None and not (value > 0 and math.isfinite(value)):
                raise ValueError(f"{name} must be a positive number")
        if not (self.sensitivity > 0 and math.isfinite(self.sensitivity)):
            raise ValueError("sensitivity must be positive")
        if not (self.max_speed > 0 and math.isfinite(self.max_speed)):
            raise ValueError("max_speed must be positive")
        if self.lag < 1:
            raise ValueError("lag must be at least 1")
        if self.unit.strip().lower() in ("px", "pixel", "pixels", ""):
            raise ValueError("unit is the physical length unit of pixel_size, e.g. nm (not px)")
        if self.time_unit.strip().lower() in ("frame", "frames", ""):
            raise ValueError("time_unit is the physical unit of frame_interval, e.g. s (not frame)")
        if self.level not in ("none", "plane", "rows", "auto"):
            raise ValueError("level must be one of none, plane, rows, auto")
        if self.scan not in ("none", "down", "up"):
            raise ValueError("scan must be one of none, down, up")
        return self


@dataclass
class Result:
    params: Params
    tracking: object
    display: np.ndarray  # (T, H, W) uint8 frames for viewing
    per_frame: object  # DataFrame: one row per edge per frame
    summary: object  # DataFrame: one row per edge
    info: dict = field(default_factory=dict)

    @property
    def n_edges(self):
        return len(self.tracking.tracks)

    def tables(self, points=True):
        """The three result tables, with physical-unit columns if units are set."""
        u = dict(
            pixel_size=self.params.pixel_size, unit=self.params.unit,
            frame_interval=self.params.frame_interval, time_unit=self.params.time_unit,
        )
        out = {
            "edges_summary": _measure.add_units(self.summary, **u),
            "edges_per_frame": _measure.add_units(self.per_frame, **u),
        }
        if points:
            out["edge_points"] = _measure.add_units(_measure.points_table(self.tracking), **u)
        return out

    def save(self, outdir, points=True, viewer=True, name=None):
        """Write CSV tables, the settings used and the interactive viewer."""
        from .viewer import write_viewer

        os.makedirs(outdir, exist_ok=True)
        written = []
        for key, df in self.tables(points=points).items():
            path = os.path.join(outdir, key + ".csv")
            df.to_csv(path, index=False, float_format="%.5g")
            written.append(path)
        path = os.path.join(outdir, "settings.json")
        with open(path, "w") as fh:
            json.dump(plain({"settings": asdict(self.params), "info": self.info}), fh, indent=2, allow_nan=False)
        written.append(path)
        if viewer:
            path = os.path.join(outdir, "viewer.html")
            write_viewer(self, path, name=name)
            written.append(path)
        return written


_SIGMAS = (1.5, 2.0, 2.5, 3.0, 4.0)


def choose_sigma(frames, target=8.0):
    """Smallest smoothing scale at which edges stand clearly above the noise.

    Clarity is the gradient of the strongest edges over the noise level.  The
    smallest scale reaching ``target`` is used, because extra smoothing blurs
    close edges together; if none reaches it, the scale with the best clarity
    is used.  "Strongest" is the 60th largest pixel (or the top 0.1 % in a
    small image): a fixed count, so that one small island in a large image
    still counts as an edge.
    """
    best = (-1.0, _SIGMAS[0])
    for sigma in _SIGMAS:
        noise, top = [], []
        for f in frames:
            mag = _detect.gradient(f, sigma)[2]
            noise.append(_detect.noise_scale(mag))
            k = max(1, min(mag.size // 1000, 60))
            top.append(np.partition(mag.ravel(), mag.size - k)[mag.size - k])
        noise, top = float(np.median(noise)), float(np.median(top))
        if noise <= 0:
            return sigma
        clarity = top / noise
        if clarity >= target:
            return sigma
        if clarity > best[0]:
            best = (clarity, sigma)
    return best[1]


def analyze(frames, params=None, progress=None):
    """Detect and track every edge in a movie.

    frames    array (T, H, W), any numeric type
    params    :class:`Params` (defaults if omitted)
    progress  optional callback ``progress(stage, fraction)``
    """
    p = (params or Params()).validate()
    t0 = time.time()
    frames = np.asarray(frames)
    if frames.ndim != 3 or frames.shape[0] < 2:
        raise ValueError("frames must have shape (T, H, W) with at least 2 frames")
    frames = _pre.clean_frames(frames)

    def say(stage, frac):
        if progress:
            progress(stage, float(frac))

    say("Preparing frames", 0.0)
    work, level_used = _pre.level_frames(frames, p.level)
    work = _pre.temporal_smooth(work, p.temporal_sigma)
    display, window = _pre.to_display(work)
    T = work.shape[0]

    # one pair of thresholds for the whole movie, from a sample of frames
    sample = np.unique(np.linspace(0, T - 1, min(T, 16)).astype(int))
    sigma = p.sigma
    if sigma is None:
        few = np.unique(np.linspace(0, T - 1, min(T, 5)).astype(int))
        sigma = choose_sigma([work[i] for i in few])
    mags = [_detect.gradient(work[i], sigma)[2] for i in sample]
    low, high, noise = _detect.auto_thresholds(mags, p.sensitivity)
    dp = _detect.DetectParams(
        sigma=sigma, low=low, high=high, min_length=p.min_length, gap=p.gap
    )
    edges = []
    for i in range(T):
        edges.append(_detect.detect_edges(work[i], dp))
        say("Finding edges", (i + 1) / T)

    # a movie shorter than the requested lifetime or lag still gets a result
    lag_used = max(1, min(p.lag, (T - 1) // 2))
    tp = _track.TrackParams(
        max_speed=p.max_speed, lag=lag_used, min_lifetime=min(p.min_lifetime, T), scan=p.scan
    )
    tracking = _track.track_edges(
        edges, tp, progress=lambda i, n: say("Following edges", i / max(n, 1))
    )
    say("Measuring", 0.0)
    per_frame = _measure.measure(tracking)
    summary = _measure.summarise(tracking, per_frame)
    strengths = [
        e.strength[tracking.seg_track[t][e.seg] > 0]
        for t, e in enumerate(edges) if e.n_points
    ]
    strengths = np.concatenate(strengths) if strengths else np.zeros(0)
    clarity = None  # how far the tracked edges stand above the noise
    if len(strengths) and noise > 1e-6 * float(np.median(strengths)):
        clarity = float(np.median(strengths) / noise)
    info = dict(
        n_frames=int(T),
        height=int(work.shape[1]),
        width=int(work.shape[2]),
        n_edges=len(tracking.tracks),
        level_used=level_used,
        sigma_used=float(sigma),
        lag_used=int(lag_used),
        threshold_low=float(low),
        threshold_high=float(high),
        noise_level=float(noise),
        edge_clarity=clarity,
        display_window=[float(window[0]), float(window[1])],
        seconds=round(time.time() - t0, 2),
    )
    say("Done", 1.0)
    return Result(p, tracking, display, per_frame, summary, info)
