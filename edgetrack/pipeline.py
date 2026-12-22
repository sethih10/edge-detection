"""The whole analysis in one call: movie in, followed edges, speeds and tables out.

* :class:`Params`     every setting; ``None`` = follow the recommendation of the first look
* :func:`resolve`     settings + first look -> the values in force
* :func:`prepare`     frames + settings -> the frames as the edge finder sees them
* :func:`preview`     the edges of one frame, fast enough to follow a slider
* :func:`analyze`     the whole movie
* :class:`Result`     tables, sentences, files

Units: px and frames.  Frame numbers are those of the movie passed in, also when
frames are left out.  Physical units enter only in the tables and sentences.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, fields

import numpy as np
import pandas as pd

from . import detect as _detect
from . import domains as _domains
from . import lines as _lines
from . import measure as _measure
from . import preprocess as _pre
from . import speed as _speed
from . import track as _track

__all__ = ["Params", "Result", "SettingError", "Stopped", "EdgeFinder", "Workspace", "resolve",
           "prepare", "preview", "analyze", "plain"]


class SettingError(ValueError):
    """A setting that cannot be used; ``setting`` is its name."""

    def __init__(self, message, setting=None):
        super().__init__(message)
        self.setting = setting


class Stopped(Exception):
    """Raised inside a progress callback to stop the work."""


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


# ====================================================================== #
# settings
# ====================================================================== #
KINDS = ("height", "lines", "domains")
UNIT_SETTINGS = ("pixel_size", "unit", "frame_interval", "time_unit")
#: settings that change only how results are shown, never the results themselves
DISPLAY_SETTINGS = UNIT_SETTINGS + ("line_width", "step_height")
_EDGES = ("kind", "first", "last", "step", "skip", "crop", "temporal_sigma", "hold_still", "sensitivity",
          "sigma", "min_length", "gap", "max_speed", "lag", "min_lifetime", "between", "line_width", "step_height")
SETTINGS = {
    "height": _EDGES + ("level",),
    "lines": _EDGES + ("background", "polarity", "bands", "scan_sign"),
    "domains": ("kind", "first", "last", "skip", "crop", "threshold", "domain", "vote", "min_area", "hold_still",
                "lag", "min_lifetime", "rate_window", "direction_bins"),
}
_LEVEL_WORDS = {"none": "off", "plane": "tilt", "rows": "lines", "off": "off", "tilt": "tilt", "lines": "lines",
                "auto": "auto"}
_AUTO = (None, "auto", "recommended", "")


#: the names the page gives the settings, for messages
LABELS = {
    "kind": "Image type", "first": "First frame", "last": "Last frame", "step": "Use every n-th frame",
    "skip": "Frames left out", "crop": "Area to use", "crop_box": "The box", "level": "Level",
    "background": "Even out the background", "temporal_sigma": "Average over", "threshold": "Threshold",
    "vote": "Remove flicker over", "min_area": "Remove specks smaller than", "hold_still": "Hold the picture still",
    "polarity": "Look for", "domain": "Domains are", "sensitivity": "Sensitivity", "min_length": "Shortest edge to keep",
    "sigma": "Smoothing", "gap": "Join gaps up to", "bands": "Treat wide bands as two edges",
    "scan_sign": "Which side is higher", "max_speed": "Farthest move per frame", "lag": "Measure speed over ±",
    "min_lifetime": "Ignore edges seen in fewer than", "between": "Fit speed between frames",
    "rate_window": "Rate of area change over", "direction_bins": "Directions", "line_width": "Average across",
    "step_height": "Height of one step", "pixel_size": "Size of one pixel", "frame_interval": "Time per frame",
}


def parse_frames(value):
    """Frame numbers from a list or from text such as "212, 388-390" (sorted, no doubles)."""
    if value is None:
        return None
    if isinstance(value, str):
        out = []
        for part in re.split(r"[,;\s]+", re.sub(r"\s*[-–—]\s*", "-", value.strip())):
            if not part or part.lower() == "none":
                continue
            m = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
            if not m:
                raise SettingError(f"Frames left out: '{part}' is not a frame number. Write for example 212, 388-390.", "skip")
            a, b = int(m[1]), int(m[2] or m[1])
            if b < a or b - a > 10**6:
                raise SettingError(f"Frames left out: '{part}' runs backwards.", "skip")
            out += range(a, b + 1)
        return sorted(set(out))
    return sorted({int(v) for v in np.atleast_1d(value).tolist()})


def _number(name, value):
    if isinstance(value, str):
        text = value.strip().replace(",", ".")
        m = re.fullmatch(r"([\d.]+)\s*/\s*([\d.]+)", text)
        try:
            value = float(m[1]) / float(m[2]) if m else float(text)
        except (ValueError, ZeroDivisionError):
            raise SettingError(f"{LABELS.get(name, name)}: '{value}' is not a number.", name)
    if isinstance(value, bool):
        raise SettingError(f"{LABELS.get(name, name)} needs a number.", name)
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise SettingError(f"{LABELS.get(name, name)} needs a number.", name)
    if not math.isfinite(value):
        raise SettingError(f"{LABELS.get(name, name)} needs a number.", name)
    return value


@dataclass
class Params:
    """Everything a user may want to change.

    ``None`` means "follow the recommendation" that the first look computes from
    the movie (:func:`edgetrack.look.first_look`).  Not every setting applies to
    every image type; see ``SETTINGS``.
    """

    kind: str | None = None  # "height" | "lines" | "domains"; None or "auto" = recognise it
    # --- frames and area ---
    first: int | None = None  # first frame to use
    last: int | None = None  # last frame to use (inclusive)
    step: int | None = None  # use every n-th frame
    skip: list | None = None  # frames left out: [212, 388] or "212, 388-390"
    crop: str | None = None  # "whole" | "box"
    crop_box: list | None = None  # [x, y, w, h] in px
    # --- cleaning ---
    level: str | None = None  # height: "off" | "tilt" | "lines" | "auto"
    background: bool | None = None  # lines: even out the background
    temporal_sigma: float | None = None  # average over this many frames (full width, 1 = off)
    threshold: float | None = None  # domains: grey level between the two levels
    vote: int | None = None  # domains: majority over this many frames (odd, 1 = off)
    min_area: int | None = None  # domains: remove specks smaller than this (px^2)
    hold_still: str | None = None  # "off" | "automatic"
    # --- finding edges ---
    polarity: str | None = None  # lines: "bright" | "dark" | "both"
    domain: str | None = None  # domains: "dark" | "bright"
    sensitivity: float | None = None  # >1 picks up fainter edges, <1 only strong ones
    min_length: float | None = None  # ignore edges shorter than this (px)
    sigma: float | None = None  # smoothing scale (px)
    gap: float | None = None  # bridge breaks in an edge up to this size (px)
    bands: bool | None = None  # lines: follow the two rims of a wide band
    scan_sign: int | None = None  # lines: +1 higher on the right of a bright line, -1 on the left
    # --- following and measuring ---
    max_speed: float | None = None  # farthest move to look for (px per frame)
    lag: int | None = None  # speed at a point over +/- this many frames
    min_lifetime: int | None = None  # ignore edges seen in fewer frames than this
    between: list | None = None  # [a, b]: fit the speed of a step to these frames only
    rate_window: int | None = None  # domains: frames over which the rate of area change is taken
    direction_bins: int | None = None  # domains: number of directions of the polar plot
    line_width: int | None = None  # width of the strip averaged along a check line (px)
    step_height: float | None = None  # height of one step (nm)
    scan: str = "none"  # height: raster-scan correction, "none" | "down" | "up"
    # --- units (only used for labelling and conversion) ---
    pixel_size: float | None = None  # length of one pixel
    unit: str = "nm"
    frame_interval: float | None = None  # time between two recorded frames
    time_unit: str = "s"

    def validate(self):
        """Check and tidy every value (plain Python numbers); raises :class:`SettingError`."""
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name not in ("level", "scan", "unit", "time_unit") and isinstance(v, str) and v.strip().lower() in _AUTO:
                setattr(self, f.name, None)

        def number(name, lo=None, hi=None, whole=False, above=None):
            v = getattr(self, name)
            if v is None:
                return
            v = _number(name, v)
            label = LABELS.get(name, name)
            if whole:
                if abs(v - round(v)) > 1e-9:
                    raise SettingError(f"{label}: this needs a whole number.", name)
                v = int(round(v))
            if above is not None and not v > above:
                raise SettingError(f"{label} must be more than {above:g}.", name)
            if (lo is not None and v < lo) or (hi is not None and v > hi):
                raise SettingError(f"{label} must be at least {lo:g}." if hi is None
                                   else f"{label} must be between {lo:g} and {hi:g}.", name)
            setattr(self, name, v)

        def word(name, allowed):
            v = getattr(self, name)
            if v is None:
                return
            v = str(v).strip().lower()
            if v not in allowed:
                raise SettingError(f"{LABELS.get(name, name)} must be one of {', '.join(allowed)}.", name)
            setattr(self, name, v)

        def flag(name):
            v = getattr(self, name)
            if v is None:
                return
            if isinstance(v, str):
                v = {"true": True, "on": True, "yes": True, "false": False, "off": False, "no": False}.get(v.strip().lower())
            if v is None or v not in (True, False):
                raise SettingError(f"{LABELS.get(name, name)} is either on or off.", name)
            setattr(self, name, bool(v))

        word("kind", KINDS)
        number("first", 0, whole=True)
        number("last", 0, whole=True)
        if self.first is not None and self.last is not None and self.last <= self.first:
            raise SettingError(f"Last frame must come after first frame ({self.first}).", "last")
        number("step", 1, whole=True)
        self.skip = parse_frames(self.skip)
        word("crop", ("whole", "box"))
        if self.crop_box is not None:
            try:
                box = [int(round(float(v))) for v in self.crop_box]
            except (TypeError, ValueError):
                raise SettingError("The box needs four numbers: x, y, width, height.", "crop_box")
            if len(box) != 4:
                raise SettingError("The box needs four numbers: x, y, width, height.", "crop_box")
            self.crop_box = box
            if self.crop is None:
                self.crop = "box"
        if self.level is not None:
            lv = _LEVEL_WORDS.get(str(self.level).strip().lower())
            if lv is None:
                raise SettingError("Level must be one of off, tilt, lines, auto.", "level")
            self.level = lv
        flag("background")
        flag("bands")
        number("temporal_sigma", 0, 1000)
        number("threshold")
        number("vote", 1, 121, whole=True)
        if self.vote is not None:
            self.vote |= 1
        number("min_area", 0, whole=True)
        word("hold_still", ("off", "automatic"))
        word("polarity", ("bright", "dark", "both"))
        word("domain", ("dark", "bright"))
        number("sensitivity", above=0)
        number("min_length", 0, 1e5)
        number("sigma", 0.5, 10)
        number("gap", 0, 100)
        if self.scan_sign is not None:
            self.scan_sign = 1 if _number("scan_sign", self.scan_sign) >= 0 else -1
        number("max_speed", above=0)
        number("lag", 1, whole=True)
        number("min_lifetime", 1, whole=True)
        if self.between is not None:
            try:
                a, b = (int(round(float(v))) for v in self.between)
            except (TypeError, ValueError):
                raise SettingError("Give the first and the last frame of the fit.", "between")
            if b - a < 2:
                raise SettingError("The fit needs a last frame after the first one.", "between")
            self.between = [a, b]
        number("rate_window", 3, whole=True)
        number("direction_bins", 4, 360, whole=True)
        number("line_width", 1, 200, whole=True)
        number("step_height", above=0)
        number("pixel_size")
        number("frame_interval")
        for name in ("pixel_size", "frame_interval"):
            v = getattr(self, name)
            if v is not None and not v > 0:
                raise SettingError(f"{LABELS.get(name, name)} must be a positive number.", name)
        self.unit, self.time_unit = str(self.unit).strip(), str(self.time_unit).strip()
        if self.unit in ("µm", "μm"):
            self.unit = "um"
        if self.unit.lower() in ("px", "pixel", "pixels", ""):
            raise SettingError("unit is the physical length unit of pixel_size, e.g. nm (not px)", "unit")
        if self.time_unit.lower() in ("frame", "frames", ""):
            raise SettingError("time_unit is the physical unit of frame_interval, e.g. s (not frame)", "time_unit")
        if self.scan not in ("none", "down", "up"):
            raise SettingError("scan must be one of none, down, up", "scan")
        return self

    # ------------------------------------------------------------------ #
    def copy(self, **changes):
        d = asdict(self)
        d.update(changes)
        return Params(**d)

    def changed_by(self, settings):
        """A checked copy with the values of a dict put in; unknown names are refused."""
        known = {f.name for f in fields(self)}
        unknown = sorted(set(settings) - known)
        if unknown:
            raise SettingError("Unknown setting: " + ", ".join(unknown), unknown[0])
        settings = dict(settings)
        for name in ("unit", "time_unit", "scan"):  # these have no "recommended" state
            if name in settings and settings[name] is None:
                settings[name] = {"unit": "nm", "time_unit": "s", "scan": "none"}[name]
        new = self.copy(**settings)
        if "crop" in settings and settings["crop"] != "box" and "crop_box" not in settings:
            pass  # the box is kept, so that switching back finds it again
        return new.validate()

    def to_json(self):
        return plain(asdict(self))

    def save(self, path):
        """Write the settings as JSON (``null`` = follow the recommendation)."""
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"settings": self.to_json()}, fh, indent=2, allow_nan=False)

    @classmethod
    def load(cls, path):
        """Read settings written by :meth:`save` or the ``settings.json`` of a result."""
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        return cls().changed_by(d.get("settings", d))


def resolve(params, look, n_frames, shape):
    """The values in force: what the user set, else what the first look recommends.

    ``params``: :class:`Params`; ``look``: :class:`edgetrack.look.Look` made for
    the kind in force; ``n_frames``, ``shape``: of the movie (frames, (H, W)).
    Returns ``(used, changed)``: a dict with a value for every setting of the kind
    (plus ``crop_box``, and ``frames``: the numbers of the frames to use), and the
    names of the settings that differ from the recommendation.
    """
    p = params
    kind = look.for_kind
    used, changed = {}, []
    for name in SETTINGS[kind]:
        rec = look.recommended[name]["value"] if name in look.recommended else None
        v = getattr(p, name)
        used[name] = rec if v is None else v
        if v is not None and v != rec and not (
                isinstance(v, (int, float)) and isinstance(rec, (int, float)) and abs(v - rec) < 1e-9):
            changed.append(name)
    used["kind"] = kind
    T = int(n_frames)
    for name in ("first", "last"):
        if used[name] > T - 1:
            raise SettingError(f"{LABELS[name]} must be a whole number from 0 to {T - 1}.", name)
    if used["last"] <= used["first"]:
        name = "last" if p.last is not None or p.first is None else "first"
        raise SettingError(f"Last frame ({used['last']}) must come after first frame ({used['first']}).", name)
    if "step" not in used:
        if p.step not in (None, 1):
            raise SettingError("Black and white movies are measured in every frame; every n-th frame is for the "
                               "other image types.", "step")
        used["step"] = 1
    skip = set(used.get("skip") or ())
    used["skip"] = sorted(skip)
    used["frames"] = [f for f in range(used["first"], used["last"] + 1, used["step"]) if f not in skip]
    if len(used["frames"]) < (3 if kind == "domains" else 2):
        raise SettingError("Too few frames are left to follow anything.", "last")
    H, W = shape
    used["crop_box"] = None
    if used["crop"] == "box":
        if p.crop_box is None:
            used["crop"] = "whole"  # no box drawn yet
        else:
            x, y, w, h = p.crop_box
            x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
            if x1 - x0 < 16 or y1 - y0 < 16:
                raise SettingError("The box must cover at least 16 x 16 px of the image.", "crop_box")
            used["crop_box"] = [x0, y0, x1 - x0, y1 - y0]
    if "between" in used:
        a, b = used["between"]
        if p.between is None:
            a, b = used["first"], used["last"]
        used["between"] = [a, b]
        inside = [f for f in used["frames"] if a <= f <= b]
        if p.between is not None and len(inside) < 6:
            raise SettingError("Fewer than 6 of the frames used lie in this range.", "between")
    return used, changed


# ====================================================================== #
# finding edges in one frame
# ====================================================================== #
_SIGMAS = (1.5, 2.0, 2.5, 3.0, 4.0)


def choose_sigma(frames, target=8.0, with_clarity=False):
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
            return (sigma, None) if with_clarity else sigma
        clarity = top / noise
        if clarity >= target:
            return (sigma, clarity) if with_clarity else sigma
        if clarity > best[0]:
            best = (clarity, sigma)
    return best[::-1] if with_clarity else best[1]


class EdgeFinder:
    """Finds the edges of single frames with thresholds shared by the whole movie.

    ``prep``: a :class:`edgetrack.preprocess.PreparedMovie`; ``used``: dict with
    ``sigma, sensitivity, min_length, gap`` and, for line images, ``polarity,
    bands, scan_sign``.  ``thresholds``: those measured before at the same
    ``sigma`` on the same prepared movie (attribute ``thresholds``), to save
    measuring them again.  ``finder(k)`` gives the edges of the k-th used frame,
    ``finder.number(i)`` those of frame number i; positions are px of the full frame.
    """

    def __init__(self, prep, used, thresholds=None):
        self.prep, self.used = prep, used
        self.sigma = float(used["sigma"])
        s = max(float(used.get("sensitivity") or 1.0), 1e-3)
        if prep.kind == "lines":
            # measured at sensitivity 1: the level at which a band begins does not depend on it
            self.thresholds = thresholds or _lines.movie_settings(prep, self.sigma)
            self.low, self.high = self.thresholds["low"] / s, self.thresholds["high"] / s
        else:
            if thresholds is None:
                idx = np.unique(np.linspace(0, len(prep) - 1, min(len(prep), 16)).astype(int))
                low, high, noise = _detect.auto_thresholds(_detect.gradient(prep[i], self.sigma)[2] for i in idx)
                thresholds = dict(low=low, high=high, noise=noise)
            self.thresholds = thresholds
            self.low, self.high = thresholds["low"] / s, thresholds["high"] / s
            self._dp = _detect.DetectParams(sigma=self.sigma, low=self.low, high=self.high,
                                            min_length=float(used["min_length"]), gap=float(used["gap"]))
        self.noise = float(self.thresholds["noise"])

    def in_area(self, img):
        """Edges of a prepared frame, in px of the area analysed."""
        if self.prep.kind != "lines":
            return _detect.detect_edges(img, self._dp)
        u = self.used
        field_ = None
        if not self.prep.background:
            field_ = _lines.line_field(img, self.sigma, bg=np.full(img.shape, np.median(img), np.float32))
        return _lines.detect_lines(
            img, sigma=self.sigma, low=self.low, high=self.high, min_length=float(u["min_length"]),
            gap=float(u["gap"]), scan_sign=u.get("scan_sign", 1), polarity=u.get("polarity") or "both",
            bands=u.get("bands", True), band_level=self.thresholds["band_level"], field=field_)

    def number(self, i):
        return move_edges(self.in_area(self.prep.frame(i)), self.prep.rect[0], self.prep.rect[1],
                          self.prep.frames.shape[1:])

    def __call__(self, k):
        return self.number(self.prep.numbers[k])


def move_edges(fe, dx, dy, shape=None):
    """The same edges moved by (dx, dy) px (changed in place; returns ``fe``)."""
    if fe.n_points and (dx or dy):
        fe.xy = (fe.xy + np.array([dx, dy], np.float32)).astype(np.float32)
    if shape is not None:
        fe.shape = tuple(shape)
    return fe


# ====================================================================== #
# a movie with everything already computed about it
# ====================================================================== #
class Workspace:
    """One movie and what has been worked out about it, kept between calls.

    Holds the first look per image type, the prepared movie, the thresholds and
    the path of the picture, each under the settings it depends on, so that
    moving one slider recomputes only what that slider changes.
    """

    def __init__(self, frames, fps=None, look=None):
        self.frames = _pre.clean_frames(frames)
        if self.frames.ndim != 3 or self.frames.shape[0] < 2:
            raise ValueError("frames must have shape (T, H, W) with at least 2 frames")
        self.fps = fps
        self.looks = {}
        self.kind = None  # recognised
        self._cache = {}
        self._lock = threading.RLock()
        if look is not None:
            self._keep(look)

    def _keep(self, look):
        self.kind = look.kind
        self.looks[look.for_kind] = look

    def look(self, kind=None, progress=None):
        """The first look for an image type (None: the recognised one)."""
        from .look import first_look

        kind = kind or self.kind
        if kind is None or kind not in self.looks:
            self._keep(first_look(self.frames, self.fps, progress, kind))
            kind = kind or self.kind
        return self.looks[kind]

    def has_look(self, kind=None):
        return (kind or self.kind) in self.looks

    def resolve(self, params):
        return resolve(params, self.look(params.kind), len(self.frames), self.frames.shape[1:])

    def cached(self, group, key, make, keep=4):
        """``make()``, remembered under ``key``; the ``keep`` latest keys of a group are held."""
        with self._lock:
            store = self._cache.setdefault(group, {})
            if key in store:
                store[key] = store.pop(key)
                return store[key]
        value = make()
        with self._lock:
            store[key] = value
            while len(store) > keep:
                store.pop(next(iter(store)))
        return value

    # ------------------------------------------------------------------ #
    @staticmethod
    def prep_key(used):
        """What the prepared pictures depend on."""
        names = {"height": ("first", "last", "skip", "step", "crop_box", "temporal_sigma", "level"),
                 "lines": ("first", "last", "skip", "step", "crop_box", "temporal_sigma", "background"),
                 "domains": ("skip", "crop_box", "threshold", "domain", "vote", "min_area", "hold_still")}
        kind = used["kind"]
        return json.dumps([kind] + [plain(used[n]) for n in names[kind]])

    def prepared(self, used):
        return self.cached("prep", self.prep_key(used), lambda: _pre.PreparedMovie(
            self.frames, used["kind"], used["first"], used["last"], used["step"], used["skip"], used["crop_box"],
            used.get("level") or "off", used.get("background", True), used.get("temporal_sigma") or 1.0))

    def finder(self, used):
        prep = self.prepared(used)
        key = (self.prep_key(used), float(used["sigma"]))
        th = self.cached("thresholds", key, lambda: EdgeFinder(prep, used).thresholds, keep=16)
        return EdgeFinder(prep, used, th)

    def path(self, used):
        """(T, 2) picture position relative to the first used frame, or None (off, or not measurable)."""
        if used["hold_still"] != "automatic":
            return None
        a, b = used["first"], used["last"]
        if used["kind"] == "domains":
            d = self.look("domains").domains
            return np.asarray(d.shift, float) - np.asarray(d.shift[a], float)

        def make():
            whole = dict(used, crop_box=None)
            return _pre.picture_path(self.frames, a, b, self.finder(whole).number((a + b) // 2)
                                     if used["kind"] == "lines" else None)

        return self.cached("path", (used["kind"], a, b), make)

    # ------------------------------------------------------------------ #
    def domain_frames(self, used):
        """The frames handed to the domain analysis: the area used, single left-out
        frames replaced by the nearest one before (after, at the start)."""
        f = self.frames
        if used["crop_box"]:
            x, y, w, h = used["crop_box"]
            f = f[:, y:y + h, x:x + w]
        skip = set(used["skip"])
        if skip:
            def make():
                g = f.copy()
                good = [t for t in range(len(f)) if t not in skip]
                for t in skip:
                    if 0 <= t < len(f):
                        before = [q for q in good if q < t]
                        g[t] = f[before[-1] if before else good[0]]
                return g

            f = self.cached("domain_frames", json.dumps([used["crop_box"], sorted(skip)]), make, keep=1)
        return f

    @staticmethod
    def domain_settings(used):
        return dict(threshold=used["threshold"], domain=used["domain"], first=used["first"], last=used["last"],
                    vote=used["vote"], min_area=used["min_area"], hold_still=used["hold_still"],
                    window=used["lag"], rate_window=used["rate_window"], direction_bins=used["direction_bins"],
                    min_life=used["min_lifetime"])

    def _domain_frame(self, used, i):
        def make():
            s = self.domain_settings(used)
            fe, mask = _domains.outline_frame(self.domain_frames(used), int(i), s, self.look("domains").domains)
            x, y = (used["crop_box"] or (0, 0))[:2]
            return move_edges(fe, x, y, self.frames.shape[1:]), mask

        return self.cached("domain_frame", (self.prep_key(used), int(i)), make, keep=32)

    def edges(self, used, i):
        """The edges (outlines) of frame number ``i`` with the settings in force."""
        if used["kind"] == "domains":
            return self._domain_frame(used, i)[0]
        return self.finder(used).number(i)

    def picture(self, used, i):
        """Frame ``i`` as prepared, uint8, full size, as recorded (never shifted)."""
        if used["kind"] != "domains":
            return self.prepared(used).picture(i)
        mask = self._domain_frame(used, i)[1]
        dark = used["domain"] == "dark"
        img = np.where(mask, 0 if dark else 255, 255 if dark else 0).astype(np.uint8)
        if used["crop_box"]:
            x, y, w, h = used["crop_box"]
            raw = np.asarray(self.frames[i])
            out = np.where(raw < used["threshold"], 0, 255).astype(np.uint8)
            out[y:y + h, x:x + w] = img
            return out
        return img

    def preview(self, used, i, picture=False):
        """Edges of one frame and what to say about them.

        Returns a dict: ``edges`` (FrameEdges, px of the full frame), ``count``,
        ``noun``, ``n_bright``, ``n_dark``, ``noise`` (grey levels; None for
        two-level movies), ``seconds`` (time taken), and with ``picture`` also
        ``picture``: the frame as prepared (uint8, full size, see :meth:`picture`).
        Everything that does not depend on a changed setting (prepared frame,
        thresholds, the two-level masks) is kept between calls.
        """
        t0 = time.time()
        fe = self.edges(used, i)
        lines = used["kind"] == "lines"
        out = dict(edges=fe, count=int(fe.n_segments), noun="outlines" if used["kind"] == "domains" else "edges",
                   n_bright=int((fe.polarity > 0).sum()) if lines else None,
                   n_dark=int((fe.polarity < 0).sum()) if lines else None, noise=None)
        if used["kind"] != "domains":
            out["noise"] = self.cached("noise", (self.prep_key(used), int(i)),
                                       lambda: _pre.image_noise(self.prepared(used).frame(i)), keep=64)
        if picture:
            out["picture"] = self.picture(used, i)
        out["seconds"] = time.time() - t0
        return out


def prepare(frames, params=None, look=None):
    """The movie as the edge finder sees it: frames chosen, area cut, cleaned.

    Returns ``(movie, used, picture)``.  For height and line images ``movie`` is a
    :class:`edgetrack.preprocess.PreparedMovie`: ``movie[k]`` is the k-th used
    frame (the area used, cleaned, float32), ``movie.numbers[k]`` its number.
    For two-level movies it is the array of frames handed to
    ``analyze_domains`` (which thresholds and cleans them).  ``used`` holds the
    settings in force; ``used["shift"]`` the (T, 2) path of the picture in px
    when it is held still, else None (edges are moved by it, pictures are not).
    ``picture(i)``: frame number ``i`` as prepared, uint8, full size, as the
    page shows it in the "Prepared" view (the two-level picture after the
    flicker vote and speck removal for domains).
    """
    ws = frames if isinstance(frames, Workspace) else Workspace(frames, look=look)
    used, _ = ws.resolve((params or Params()).copy().validate())
    movie = ws.domain_frames(used) if used["kind"] == "domains" else ws.prepared(used)
    return movie, dict(used, shift=ws.path(used)), (lambda i: ws.picture(used, int(i)))


def preview(frames, i, params=None, look=None):
    """Frame ``i`` prepared and its edges with the given settings.

    Returns the dict of :meth:`Workspace.preview` with ``picture`` (the
    prepared frame, uint8), plus ``used`` and ``changed`` (as in :func:`resolve`).
    Pass a :class:`Workspace` instead of ``frames`` when calling repeatedly:
    what does not depend on the changed setting is then not computed again.
    """
    ws = frames if isinstance(frames, Workspace) else Workspace(frames, look=look)
    used, changed = ws.resolve((params or Params()).copy().validate())
    if not 0 <= int(i) < len(ws.frames):
        raise ValueError(f"Frame {i} does not exist; the movie has frames 0 to {len(ws.frames) - 1}.")
    return dict(ws.preview(used, int(i), picture=True), used=used, changed=changed)


# ====================================================================== #
# result
# ====================================================================== #
_EIGHT = ("to the right", "to the upper right", "up", "to the upper left", "to the left", "to the lower left",
          "down", "to the lower right")


def direction_words(deg):
    """312 -> "to the lower right"."""
    return _EIGHT[int(round((deg % 360.0) / 45.0)) % 8]


def _fig(x, digits=2):
    from .look import _g

    return _g(x, digits).replace("-", "−")


class Result:
    """Everything measured on one movie.

    ``kind``, ``params`` (what the user set), ``used`` (the values in force),
    ``recommended`` (``{name: {value, why}}``), ``changed`` (names that differ
    from the recommendation), ``look``, ``info`` (numbers of the run), ``notes``
    (list of dicts ``level, text, setting, value, frame``), ``shift`` ((T, 2) or
    None when the picture was not held still).

    Height and line movies
        ``tracking``   :class:`edgetrack.track.Tracking`; positions are px of the
                       full frame, with the movement of the picture taken out
                       when it was held still; ``tracking.frames`` numbers the entries
        ``per_frame``  one row per edge per frame
        ``summary``    one row per edge: its life and the averages over it
        ``steps``      one row per edge: fitted speed, error, quality
                       (:func:`edgetrack.speed.fit_tracks`) with its family
        ``families``, ``floor``   direction families; smallest speed that can be told from zero
    Two-level movies
        ``domains``    :class:`edgetrack.domains.DomainsResult`
    """

    def __init__(self, params, kind, used, changed, look, workspace):
        self.params, self.kind, self.used, self.changed, self.look = params, kind, used, changed, look
        self.recommended = look.recommended
        self.workspace = workspace
        self.info, self.notes = {}, []
        self.shift = None
        self.tracking = self.per_frame = self.summary = self.steps = self.families = None
        self.floor = {}
        self.domains = None
        self.series = {}  # step -> position against time, once worked out (displacement_series)
        self._display = None
        self.finished = _dt.datetime.now().replace(microsecond=0)

    @property
    def n_edges(self):
        return len(self.tracking.tracks) if self.tracking is not None else len(self.domains.domains)

    @property
    def frames_used(self):
        return self.used["frames"]

    @property
    def display(self):
        """(T, H, W) uint8 pictures of the used frames (made on first use)."""
        if self._display is None:
            self._display = np.stack([self.picture(i) for i in self.frames_used])
        return self._display

    def picture(self, i):
        """Frame number ``i`` as prepared, uint8."""
        if self.domains is not None:
            m = self.domains.mask(i)
            if m is not None and not self.used["crop_box"]:
                return np.where(m, 0, 255).astype(np.uint8) if self.used["domain"] == "dark" else \
                    np.where(m, 255, 0).astype(np.uint8)
        return self.workspace.picture(self.used, i)

    # ------------------------------------------------------------------ #
    def units(self):
        p = self.params
        return dict(pixel_size=p.pixel_size, unit=p.unit, frame_interval=p.frame_interval, time_unit=p.time_unit)

    def speed_text(self, *values, digits=2):
        """Speeds (px/frame) as text in the unit in force: ("0.003", "0.008", "px per frame")."""
        p = self.params
        k, unit = 1.0, "px per frame"
        if p.pixel_size and p.frame_interval:
            k, unit = p.pixel_size / p.frame_interval, f"{p.unit}/{p.time_unit}".replace("um", "µm")
        return tuple(_fig(v * k, digits) if v is not None else "?" for v in values) + (unit,)

    def tables(self, points=True):
        """The result tables by file name (without ``.csv``), with unit columns if units are set."""
        if self.domains is not None:
            raw = {k: v for k, v in self.domains.tables().items()}
            return {k: _measure.add_units(v, **self.units()) for k, v in raw.items()}
        out = {
            "steps": self.steps_table(),
            "steps_per_frame": self.per_frame.rename(columns={"edge": "step"}),
            "families": self.families.rename(columns={
                "heading_deg": "direction_deg", "heading_sd": "direction_sd_deg", "n": "n_steps",
                "speed_mean": "speed_px_per_frame", "speed_sd": "speed_sd_px_per_frame",
                "speed_median": "speed_median_px_per_frame", "speed_weighted": "speed_weighted_px_per_frame"}),
        }
        if points:
            out["points"] = _measure.points_table(self.tracking).rename(columns={"edge": "step"})
        return {k: _measure.add_units(v, **self.units()) for k, v in out.items()}

    def steps_table(self):
        """``steps`` and ``summary`` side by side, with the column names of ``steps.csv``."""
        s = self.steps.rename(columns={
            "kind": "line_type", "heading_deg": "direction_deg", "speed": "speed_px_per_frame",
            "se": "se_px_per_frame", "se_reading": "se_reading_px_per_frame", "limit": "limit_px_per_frame",
            "speed_early": "speed_early_px_per_frame", "speed_late": "speed_late_px_per_frame",
            "scatter": "scatter_px", "parity_offset": "parity_offset_px"})
        m = self.summary.rename(columns={"edge": "step", "kind": "shape"})
        m = m.drop(columns=["first_frame", "last_frame", "mean_length_px"], errors="ignore")
        t = s.merge(m, on="step", how="left")
        head = ["step", "shape", "line_type", "polarity", "direction_deg", "speed_px_per_frame", "se_px_per_frame",
                "sense", "limit_px_per_frame", "quality", "reason", "n_frames", "first_frame", "last_frame",
                "length_px", "scatter_px", "family", "x_px", "y_px"]
        return t[head + [c for c in t.columns if c not in head]]

    def settings_json(self):
        """What ``settings.json`` holds."""
        return plain(dict(
            edgetrack=_version(), movie=self.info.get("source"), finished=self.finished.isoformat(),
            kind=self.kind, settings=asdict(self.params),
            used={k: v for k, v in self.used.items() if k != "frames"}, changed=self.changed,
            recommended=self.recommended, info=self.info))

    def file_names(self, name=None):
        """``[(what, file name)]`` of everything :meth:`save` writes."""
        if self.domains is not None:
            out = [("Coverage, frame by frame", "domain_frames.csv"), ("Fits of the coverage", "domain_fits.csv"),
                   ("Domains", "domains.csv"), ("Area of every domain", "domain_areas.csv"),
                   ("Appearing and merging", "domain_events.csv"),
                   ("Front speed by direction", "front_speed_by_direction.csv")]
        else:
            out = [("Steps", "steps.csv"), ("Steps, frame by frame", "steps_per_frame.csv"),
                   ("Speed of every point", "points.csv"), ("Direction families", "families.csv")]
        return out + [("Settings", "settings.json"), ("One-file page", self.page_name(name)),
                      ("Methods text", "methods.txt")]

    def page_name(self, name=None):
        stem = os.path.splitext(os.path.basename(name or self.info.get("source") or "movie"))[0]
        return (re.sub(r"[^\w.\-]+", "_", stem) or "movie") + "_edgetrack.html"

    def file_text(self, filename, name=None):
        """The content of one of the files as text (used by downloads)."""
        stem, ext = os.path.splitext(filename)
        if filename == "settings.json":
            return json.dumps(self.settings_json(), indent=2, allow_nan=False, ensure_ascii=False)
        if filename == "methods.txt":
            return self.methods() + "\n"
        if filename == self.page_name(name):
            from .viewer import saved_page

            return saved_page(self, name=name)
        if ext == ".csv" and filename in [f for _, f in self.file_names(name)]:
            return self.tables(points=stem == "points")[stem].to_csv(index=False, float_format="%.6g")
        raise FileNotFoundError(f"There is no file {filename} in this result.")

    def save(self, outdir, points=True, viewer=True, name=None, tables=True, settings=True, methods=True):
        """Write the tables (CSV), ``settings.json``, ``methods.txt`` and the one-file page.

        ``points``: also the large table with one row per edge point per frame;
        ``viewer``: the page.  Returns the list of paths written.
        """
        from .viewer import write_viewer

        os.makedirs(outdir, exist_ok=True)
        written = []

        def put(filename, text):
            path = os.path.join(outdir, filename)
            with open(path, "w", encoding="utf-8", newline="") as fh:
                fh.write(text)
            written.append(path)

        if tables:
            for key, df in self.tables(points=points).items():
                path = os.path.join(outdir, key + ".csv")
                df.to_csv(path, index=False, float_format="%.6g")
                written.append(path)
        if settings:
            put("settings.json", self.file_text("settings.json"))
        if methods:
            put("methods.txt", self.file_text("methods.txt"))
        if viewer:
            path = os.path.join(outdir, self.page_name(name))
            write_viewer(self, path, name=name)
            written.append(path)
        return written

    # ------------------------------------------------------------------ #
    def overview(self):
        """Numbers and one sentence about the whole movie."""
        if self.domains is not None:
            s = self.domains.summary
            v, sp, unit = self.speed_text(s["front_speed_median"], s["front_speed_spread"])
            text = (f"Coverage goes from {100 * s['coverage_first']:.0f} to {100 * s['coverage_last']:.0f} % in frames "
                    f"{s['first']} to {s['last']}. The fronts advance at {v} ± {sp} {unit}; "
                    f"{s['domains_first']} domains become {s['domains_last']}.")
            return dict(sentence=text, n_frames=int(s["frames_used"]))
        t = self.steps
        n_fr = len(self.frames_used)
        sense = t["sense"] if len(t) else pd.Series([], dtype=object)
        out = dict(n_steps=len(t), n_frames=n_fr, n_advancing=int((sense == "advancing").sum()),
                   n_retreating=int((sense == "retreating").sum()), n_below=int((sense == "below limit").sum()),
                   n_without=int((sense == "no speed").sum()),
                   speed_median=float(t["speed"].median()) if len(t) and t["speed"].notna().any() else None)
        if not len(t):
            return dict(out, sentence=f"No edge was followed in the {n_fr} frames used.")
        head = f"{len(t)} step{'s' if len(t) != 1 else ''} followed in {n_fr} frames."
        # long steps seen for long count more than short pieces seen briefly
        weight = (t["length_px"].fillna(0.0) * t["n_frames"].fillna(0.0)).to_numpy(float)
        share = {w: float(weight[(sense == w).to_numpy()].sum()) for w in ("advancing", "retreating", "below limit")}
        known = sum(share.values())
        most = max(share, key=share.get)
        many = ("Most" if 2 * share[most] > known else "Much") + " of the step length"
        verb = {"advancing": "advances", "retreating": "retreats"}
        # The tail is written with {0}, {1} for speeds (px per frame in ``values``, with
        # ``digits`` significant figures) and {unit}, so that the page can say it again
        # in the units in force without computing anything itself.
        vals, digs = [], []

        def sp(v, d):
            vals.append(float(v)); digs.append(d)
            return "{%d}" % (len(vals) - 1)

        if not known:
            tail = " None was seen long enough to give a speed."
        elif len(t) == 1:
            row = t.iloc[0]
            if row["sense"] in verb:
                tail = f" It {verb[row['sense']][:-1]}s at {sp(abs(float(row['speed'])), 2)} {{unit}}"
            else:
                tail = f" It cannot be told from standing still (below {sp(self.floor.get('value'), 2)} {{unit}})."
            sel = t
            most = row["sense"]
        elif most == "below limit":
            tail = (f" {many} cannot be told from standing still (speeds below {sp(self.floor.get('value'), 2)} {{unit}}); "
                    f"{out['n_advancing']} steps advance and {out['n_retreating']} retreat.")
        else:
            m = (sense == most).to_numpy()
            sel = t[m]
            v, w = sel["speed"].abs().to_numpy(float), weight[m]
            order = np.argsort(v)
            cum = np.cumsum(w[order]) / max(w.sum(), 1e-300)
            lo, hi = (float(np.interp(q, cum, v[order])) for q in (0.25, 0.75))
            a, b, _ = self.speed_text(lo, hi, digits=1)
            tail = f" {many} {verb[most]}, at " + (f"{sp(lo, 1)} to {sp(hi, 1)} {{unit}}" if a != b
                                                    else f"about {sp(lo, 1)} {{unit}}")
        if known and most in verb:
            h = np.radians(sel["heading_deg"].to_numpy(float) + (180.0 if most == "retreating" else 0.0))
            w = sel["length_px"].to_numpy(float) * np.isfinite(h)
            if w.sum() > 0:
                c = (w * np.exp(1j * np.nan_to_num(h))).sum() / w.sum()
                if abs(c) > 0.6:
                    way = direction_words(float(np.degrees(np.angle(c))))
                    tail += ", " + (way if way in ("up", "down") else way.replace("to the", "towards the"))
            tail += "."
        template = head + tail
        texts = [self.speed_text(v, digits=d)[0] for v, d in zip(vals, digs)]
        unit = self.speed_text(0.0)[-1]
        sentence = template.replace("{unit}", unit)
        for k, x in enumerate(texts):
            sentence = sentence.replace("{%d}" % k, x)
        return dict(out, sentence=sentence, template=template, values=vals, digits=digs)

    def methods(self):
        """What was done, in sentences for the methods section of a paper."""
        return _methods(self)


def _version():
    from . import __version__

    return __version__


def _methods(r):
    from .look import span_text

    u, p, T = r.used, r.params, r.look.n_frames
    name = r.info.get("source") or "the movie"
    n = len(u["frames"])
    H, W = r.workspace.frames.shape[1:]
    where = f"{n} of {T} frames ({u['first']} to {u['last']}"
    if u["step"] > 1:
        where += f", every {u['step']}th" if u["step"] > 3 else f", every {('second', 'third')[u['step'] - 2]}"
    inside = [f for f in u["skip"] if u["first"] <= f <= u["last"]]
    if inside:
        where += f", without {span_text(inside)}"
    where += ")"
    area = f" of an area of {u['crop_box'][2]} x {u['crop_box'][3]} px" if u["crop_box"] else ""
    S = []
    if r.kind == "domains":
        d, s = r.domains, r.domains.settings
        S.append(f"Domains were measured in {where}{area} of {name} ({W} x {H} px) with EdgeTrack {_version()}. "
                 f"Pixels {'below' if s['domain'] == 'dark' else 'at or above'} grey level {s['threshold']:.4g} were "
                 "taken as domain.")
        if s["hold_still"] == "automatic":
            S.append("The movement of the whole picture was measured from the shifts between frames 1 to 32 apart by phase "
                     "correlation and taken out, assuming that most of the boundary facing one way advances as fast as "
                     "most of the boundary facing the other way; only the part of the sample seen in every frame was used.")
        clean = []
        if s["vote"] > 1:
            clean.append(f"flicker by a majority over {s['vote']} frames")
        if s["min_area"] > 1:
            clean.append(f"specks smaller than {s['min_area']} px")
        if clean:
            S.append("Removed were " + " and ".join(clean) + ".")
        S.append("Coverage is the share of the view covered by domains. It was fitted by least squares with a straight "
                 "line and with the Avrami law 1 − exp(−(k(t − t0))^n)"
                 + ("; the exponent is not pinned down by this movie, so only the half-time should be quoted. "
                    if d.avrami.get("n_at_limit") else ". ")
                 + f"The mean front speed is the rate of change of the domain area (over {s['rate_window']} frames) divided "
                 f"by the length of the boundary. The front speed at a point was measured along the outward normal over "
                 f"±{s['window']} frames and averaged in {s['direction_bins']} directions.")
        S.append("Positive speeds are growth.")
    else:
        if r.kind == "lines":
            S.append(f"Step edges were found in {where}{area} of {name} ({W} x {H} px) with EdgeTrack {_version()}, as thin "
                     f"{ {'both': 'bright and dark', 'bright': 'bright', 'dark': 'dark'}[u['polarity']] } lines "
                     f"(second derivatives of a Gaussian of {u['sigma']:g} px, thresholds {3 / u['sensitivity']:.3g} and "
                     f"{6 / u['sensitivity']:.3g} times the noise, shortest edge {u['min_length']:g} px)"
                     + (" after a median background had been subtracted." if u["background"] else "."))
            if u["bands"]:
                S.append("Wide bands were followed by their two rims.")
            S.append(f"The upper terrace was taken to lie on the {'right' if u['scan_sign'] > 0 else 'left'} of a bright line.")
        else:
            S.append(f"Step edges were found in {where}{area} of {name} ({W} x {H} px) with EdgeTrack {_version()}, as ridges of "
                     f"the brightness gradient (Gaussian of {u['sigma']:g} px, thresholds {3 / u['sensitivity']:.3g} and "
                     f"{6 / u['sensitivity']:.3g} times the noise, shortest edge {u['min_length']:g} px).")
            lv = r.info.get("level_used")
            if lv in ("plane", "rows"):
                S.append({"plane": "A plane had been subtracted from every frame.",
                          "rows": "The scan lines had been aligned by their medians and a plane subtracted."}[lv])
        if (u["temporal_sigma"] or 1) > 1:
            S.append(f"Frames were averaged over time with a Gaussian weight {u['temporal_sigma']:g} frames wide at half height.")
        if r.shift is not None:
            S.append("The movement of the whole picture, measured on small static particles, was taken out.")
        S.append(f"Edges were followed by looking up to {u['max_speed']:g} px per frame along their normals; edges seen in "
                 f"fewer than {u['min_lifetime']} frames were left out. The speed of a step is the slope of its displacement "
                 "along its normal against time, fitted by least squares with a term for the offset between even and odd "
                 "frames" + (f", in frames {u['between'][0]} to {u['between'][1]}" if u["between"] != [u["first"], u["last"]] else "")
                 + "; its standard error is the larger of the error from the scatter in time, corrected for correlation "
                 f"between frames, and the disagreement between stretches of the step. Local speeds were measured over "
                 f"±{r.info['lag_used']} frames.")
        if r.floor.get("value") is not None and np.isfinite(r.floor["value"]):
            v, unit = r.speed_text(r.floor["value"])
            if unit.startswith("µm/") and abs(float(v)) < 1e-3:  # 0.00000034 µm/s reads better as 0.00034 nm/s
                v, unit = _fig(r.floor["value"] * p.pixel_size * 1000.0 / p.frame_interval), "nm/" + unit[3:]
            S.append(f"Speeds below {v} {unit} cannot be told from zero in this movie.")
        S.append("Positive speeds are advances over the lower terrace.")
    if p.pixel_size and p.frame_interval:
        S.append(f"One pixel is {p.pixel_size:g} {p.unit.replace('um', 'µm')} and one frame {p.frame_interval:g} {p.time_unit}.")
    return " ".join(S)


# ====================================================================== #
# the whole movie
# ====================================================================== #
def analyze(frames, params=None, progress=None, look=None):
    """Find, follow and measure everything in a movie.

    frames    array (T, H, W) of any numeric type, or a :class:`Workspace`
    params    :class:`Params` or dict; what is left at None follows the recommendation
    progress  optional ``progress(stage, fraction)``: plain words and the share
              of the whole job done.  If it has an attribute ``count``, that is
              called with ``(done, total)`` just before, for "209 of 449 frames".
              An exception raised by it (for example :class:`Stopped`) ends the run.
    look      a :class:`edgetrack.look.Look` of this movie made before
    Returns a :class:`Result`.
    """
    if isinstance(params, dict):
        params = Params().changed_by(params)
    p = (params or Params()).copy().validate()
    t0 = time.time()
    if isinstance(frames, Workspace):
        ws = frames
    else:
        frames = np.asarray(frames)
        if frames.ndim != 3 or frames.shape[0] < 2:
            raise ValueError("frames must have shape (T, H, W) with at least 2 frames")
        ws = Workspace(frames, look=look)
    count = getattr(progress, "count", None)

    def say(stage, frac, done=None, total=None):
        if count:
            count(done, total)
        if progress:
            progress(stage, float(min(max(frac, 0.0), 1.0)))

    say("Preparing frames", 0.0)
    start = 0.0
    if not ws.has_look(p.kind):
        start = 0.15
        ws.look(p.kind, progress=lambda s, f: say(s, start * f))
    lk = ws.look(p.kind)
    used, changed = ws.resolve(p)
    r = Result(p, used["kind"], used, changed, lk, ws)
    scale = lambda f: start + (1 - start) * f
    if r.kind == "domains":
        _run_domains(r, ws, lambda s, f, *a: say(s, scale(f), *a))
    else:
        _run_edges(r, ws, lambda s, f, *a: say(s, scale(f), *a))
    T, H, W = ws.frames.shape
    r.info.update(n_frames=len(used["frames"]), n_frames_movie=int(T), height=int(H), width=int(W), n_edges=r.n_edges,
                  kind=r.kind, seconds=round(time.time() - t0, 2))
    r.finished = _dt.datetime.now().replace(microsecond=0)
    say("Done", 1.0)
    return r


def _run_edges(r, ws, say):
    u = r.used
    prep = ws.prepared(u)
    finder = ws.finder(u)
    numbers = np.asarray(prep.numbers)
    n = len(numbers)
    edges = [None] * n
    # two threads are fastest: half the work is in Python, which runs one thread at a time
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(lambda i: finder.in_area(prep.frame(i)), int(i)) for i in numbers]
        try:
            for k, job in enumerate(jobs):
                edges[k] = job.result()
                say("Finding edges", 0.40 * (k + 1) / n, k + 1, n)
        except BaseException:
            for job in jobs:
                job.cancel()
            raise
    empty = [int(numbers[k]) for k, e in enumerate(edges) if not e.n_points]

    r.shift = ws.path(u)
    if u["hold_still"] == "automatic" and r.shift is None:
        r.notes.append(dict(level="warning", text="The picture could not be held still: it has too few small fixed marks "
                                                  "to measure its movement. The speeds include that movement.",
                            setting="hold_still", value="off", frame=None))
    if r.shift is not None:
        for k, fe in enumerate(edges):
            move_edges(fe, *(-r.shift[numbers[k]]))

    step = u["step"]
    # lag, lifetime and search are given in frames of the movie; the follower counts used frames
    lag = max(1, min(int(round(u["lag"] / step)), (n - 1) // 2))
    life = min(max(1, int(math.ceil(u["min_lifetime"] / step))), n)
    if r.kind == "lines":
        tp = _speed.slow_params(lag, u["max_speed"] * step, life)
    else:
        tp = _track.TrackParams(max_speed=u["max_speed"] * step, lag=lag, min_lifetime=life, scan=r.params.scan)
    whole = np.array_equal(numbers, np.arange(n))
    tk = _track.track_edges(edges, tp, progress=lambda i, m: say("Following edges", 0.40 + 0.35 * i / max(m, 1), i, m),
                            frames=None if whole else numbers)
    tk.frames = numbers.astype(float)
    if r.kind == "lines":  # slow steps, long window: a half window at the ends is not the same measurement
        _cut_window_ends(tk)
    strengths = [e.strength[tk.seg_track[t][e.seg] > 0] for t, e in enumerate(tk.edges) if e.n_points]
    strengths = np.concatenate(strengths) if strengths else np.zeros(0)
    clarity = None  # how far the followed edges stand above the noise
    if len(strengths) and finder.noise > 1e-6 * float(np.median(strengths)):
        clarity = float(np.median(strengths) / finder.noise)

    ids = len(tk.tracks)
    between = u["between"] if u["between"] != [u["first"], u["last"]] else None
    in_fit = n if between is None else int(((numbers >= between[0]) & (numbers <= between[1])).sum())
    still = r.look.numbers.get("picture_speed") if r.shift is None else None
    r.steps = _speed.fit_tracks(tk, min_frames=max(6, min(12, in_fit)), between=between, picture_speed=still,
                                progress=lambda i, m: say("Measuring speeds", 0.75 + 0.12 * i / max(m, 1), i, m))
    r.floor = dict(r.steps.attrs["floor"])
    r.families, labels = _speed.families(r.steps)
    _finish_steps(r, labels)
    x, y = prep.rect[:2]
    for fe in tk.edges:  # from px of the area to px of the full frame
        move_edges(fe, x, y, ws.frames.shape[1:])
    for c, d in (("x_px", x), ("y_px", y)):
        r.steps[c] = r.steps[c] + d
    r.tracking = tk
    r.per_frame = _measure.measure(tk, progress=lambda i, m: say("Measuring", 0.87 + 0.12 * i / max(m, 1), i, m))
    r.summary = _measure.summarise(tk, r.per_frame)
    r.info.update(level_used=prep.level if r.kind == "height" else None, sigma_used=finder.sigma, lag_used=int(lag * step),
                  threshold_low=float(finder.low), threshold_high=float(finder.high), noise_level=finder.noise,
                  edge_clarity=clarity, n_followed=ids, frames_without_edges=len(empty))

    if empty and len(empty) < n:
        r.notes.append(dict(level="warning", frame=empty[0], setting=None, value=None,
                            text=f"No edges were found in {len(empty)} of {n} frames. Raise Sensitivity, or leave out "
                                 "the frames where the tip lost contact."))
    elif empty:
        r.notes.append(dict(level="warning", frame=empty[0], setting=None, value=None,
                            text=f"No edges were found in any of the {n} frames. Raise Sensitivity, or check the image type."))
    p99 = r.look.numbers.get("move_p99")
    if "max_speed" in r.changed and p99 and np.isfinite(p99) and u["max_speed"] < p99:
        rec = r.recommended["max_speed"]["value"]
        r.notes.append(dict(level="warning", setting="max_speed", value=rec, frame=None,
                            text=f"Edges move up to {_fig(p99)} px per frame; the farthest move looked for is "
                                 f"{_fig(u['max_speed'])} px. Some edges are cut into pieces."))
    if r.kind == "lines" and r.params.scan_sign is None and len(r.steps):
        right, left = r.look.numbers.get("scan_votes", [0, 0])
        if max(right, left) < 2 * min(right, left) or right + left < 10:
            r.notes.append(dict(level="warning", setting=None, value=None, frame=None,
                                text="The picture does not tell which side of a line is higher. Set 'Which side is "
                                     "higher' yourself: the sign of every speed depends on it."))
    uneven = int((~r.steps["steady"].astype(bool) & r.steps["speed"].notna()).sum()) if len(r.steps) else 0
    if uneven:
        r.notes.append(dict(level="info", setting=None, value=None, frame=None,
                            text=f"{uneven} steps speed up or slow down within the frames used; their one speed is an "
                                 "average. Fit the speed between two frames to measure a part of the movie."))
    if between is None and still and r.floor.get("from") != "picture" and len(r.steps) and still > 0.5 * (r.floor.get("value") or np.inf):
        r.notes.append(dict(level="info", setting=None, value=None, frame=None,
                            text=f"The picture itself moves {_fig(still, 1)} px per frame, which is not taken out; speeds of "
                                 "that size may be movement of the picture."))


def _cut_window_ends(tk):
    """Point speeds whose window of +-lag frames is cut short by the ends of the range: not measured.

    There the follower compares a frame with one partner on one side only, and
    on ``37_cropped.mp4`` that half window gives a false common retreat in the
    first frames and advance in the last ones.  They become NaN (drawn as "no
    speed"); the fitted speed of each step does not use them.  Done for kind
    ``lines`` only: height movies have fast edges and a window of 1 or 2 frames,
    where the one-sided difference at the ends is the same measurement.
    """
    T, lag = len(tk.vn), int(getattr(tk, "lag", 1) or 1)
    if T < 2 * lag + 1:
        return
    for t in list(range(lag)) + list(range(T - lag, T)):
        tk.vn[t] = np.full(np.shape(tk.vn[t]), np.nan, np.float32)


def _finish_steps(r, labels):
    """Family, limit and the word for the sense of motion of every step."""
    t = r.steps
    t.attrs = {}
    t["family"] = labels
    fl = r.floor.get("value")
    fl = fl if fl is not None and np.isfinite(fl) else 0.0
    # a speed is told from zero only if it stands 2 errors above it: the larger of the error of the fit (which for
    # an uneven step describes how its speed changes) and that of the readings, and never below the floor
    own = 2.0 * np.fmax(t["se"].to_numpy(float), t["se_reading"].to_numpy(float)) if len(t) else np.zeros(0)
    t["limit"] = np.fmax(own.astype(float), fl)
    v = t["speed"].to_numpy(float)
    below = t["below_limit"].astype(bool).to_numpy() | (np.abs(v) < t["limit"].to_numpy(float))
    t["below_limit"] = below & np.isfinite(v)
    # faster than the farthest move looked for: the follower must have jumped between neighbouring edges
    reach = r.used.get("max_speed")
    wild = np.isfinite(v) & (np.abs(v) > reach) if reach else np.zeros(len(t), bool)
    if wild.any():
        t.loc[wild, "quality"] = "Poor"
        t.loc[wild, "reason"] = [f"faster than the farthest move looked for ({_fig(reach)} px per frame): "
                                 "followed across other edges" for _ in range(int(wild.sum()))]
    t["sense"] = np.where(~np.isfinite(v) | wild, "no speed",
                          np.where(below, "below limit", np.where(v > 0, "advancing", "retreating")))


def _run_domains(r, ws, say):
    u = r.used
    lk = r.look.domains
    frames = ws.domain_frames(u)
    n = len(u["frames"])
    if u["crop_box"]:
        # the path of the picture is that of the whole image; only the coverage differs
        from dataclasses import replace

        dark = np.stack([(f < u["threshold"]).mean() for f in frames])
        lk = replace(lk, coverage_raw=dark if u["domain"] == "dark" else 1.0 - dark)
    d = _domains.analyze_domains(frames, ws.domain_settings(u), look=lk, progress=say)
    x, y = (u["crop_box"] or (0, 0))[:2]
    if x or y:
        for fe in d.edges[u["first"]:u["last"] + 1]:
            move_edges(fe, x, y, ws.frames.shape[1:])
        for t in (d.domains, d.domain_areas, d.events):
            t["x_px"], t["y_px"] = t["x_px"] + x, t["y_px"] + y
        if d.common_view:
            a = d.common_view
            d.common_view = (a[0] + x, a[1] + y, a[2] + x, a[3] + y)
    if u["skip"]:
        d.frames.loc[d.frames["frame"].isin(u["skip"]), "used"] = False
    r.domains = d
    r.shift = np.asarray(d.shift, float) if d.held_still else None
    r.info.update(threshold=float(d.settings["threshold"]), lag_used=int(d.settings["window"]), timing=d.timing)
    changed = "Settings changed from the recommendation"
    r.notes += [dict(level="warning" if "not held still" in s else "info", text=s, setting="hold_still" if
                     "not held still" in s else None, value="automatic" if "not held still" in s else None, frame=None)
                for s in d.notes if not s.startswith(changed)]
    say("Done", 1.0, n, n)
