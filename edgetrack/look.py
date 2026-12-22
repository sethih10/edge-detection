"""The first look at a movie: what it shows, and a recommended value for every setting.

``first_look(frames)`` works on a sample of frames and takes a few seconds.  It finds

* the image type ("height", "lines" or "domains"), with the evidence in one sentence;
* the frames to use, with the reason;
* the noise, the width of edges, the movement of the whole picture, the offset
  between even and odd frames;
* for every setting of that image type the recommended value and one sentence
  saying which numbers it came from.

Units: px, frames, grey levels of the movie.  Directions and signs as in the rest
of EdgeTrack.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi

from . import detect as _detect
from . import lines as _lines
from . import speed as _speed
from .domains import look_domains, two_level_report
from .preprocess import PreparedMovie, image_noise

__all__ = ["Look", "first_look", "recognise_kind", "LazyEdges"]

KINDS = ("height", "lines", "domains")
_FALLBACK = {
    "height": "Terraces differ in brightness: a height image.",
    "lines": "Steps appear as thin bright and dark lines: a deflection or amplitude image.",
    "domains": "Almost every pixel is black or white: domains on a background.",
}


@dataclass
class Look:
    """Result of :func:`first_look`.

    ``kind``         image type recognised; ``for_kind`` the type the
                     recommendations are for (the same unless one was asked for)
    ``evidence``     one sentence saying why
    ``first``, ``last``, ``skip``   frames to use (inclusive) and those to leave out
    ``frames_why``   the reasons in one line; ``reasons`` the longer sentences
    ``change``       (T,) change of every frame from the one before (mean absolute
                     difference, grey levels; the first entry is 0)
    ``facts``        list of dicts ``key, label, value, unit, text``: what was measured
    ``recommended``  ``{setting: {"value", "why"}}`` for every setting of the kind
    ``sentences``    up to four sentences for the user, ``more`` the rest
    ``numbers``      the measured numbers by name, for use in programs
    ``domains``      the :class:`edgetrack.domains.DomainsLook` (two-level movies)
    ``seconds``      time taken
    """

    kind: str
    for_kind: str
    evidence: str
    n_frames: int
    first: int
    last: int
    skip: list
    frames_why: str
    reasons: list
    change: np.ndarray
    still_text: str = ""
    size_note: str | None = None
    facts: list = field(default_factory=list)
    recommended: dict = field(default_factory=dict)
    sentences: list = field(default_factory=list)
    more: list = field(default_factory=list)
    numbers: dict = field(default_factory=dict)
    domains: object = None
    seconds: float = 0.0

    def to_json(self):
        """The part the page needs, as plain Python values."""
        from .pipeline import plain

        return plain(dict(
            kind=self.kind, for_kind=self.for_kind, evidence=self.evidence, sentences=self.sentences,
            more=self.more, first=self.first, last=self.last, skip=self.skip, frames_why=self.frames_why,
            change=np.round(np.asarray(self.change, float), 3), change_unit="grey levels",
            still_text=self.still_text, size_note=self.size_note, facts=self.facts,
            recommended={k: dict(value=v["value"], why=v["why"]) for k, v in self.recommended.items()},
            seconds=self.seconds,
        ))


class LazyEdges:
    """A list of FrameEdges that is filled only where somebody looks."""

    def __init__(self, n, find):
        self._n, self._find, self._have = n, find, {}

    def __len__(self):
        return self._n

    def __getitem__(self, k):
        k = int(k)
        if not 0 <= k < self._n:
            raise IndexError(k)
        if k not in self._have:
            self._have[k] = self._find(k)
        return self._have[k]


# ---------------------------------------------------------------------- #
# image type
# ---------------------------------------------------------------------- #
def _sample(T, n, lo=0.0, hi=1.0):
    return [int(i) for i in np.unique(np.linspace(lo * (T - 1), hi * (T - 1), min(n, T)).round())]


def _two_sides(img, sigma, reach):
    """How much the two sides of the ridges and valleys of an image differ.

    Returns ``(ratio, points)``: the median over strong ridge points of
    |grey on one side - grey on the other| / height of the ridge above the mean of
    the two, read ``reach`` px away; None with fewer than 20 points or fewer than
    one in 500 pixels (a lone small bump, such as a young island, is not a line).
    """
    fld = _lines.line_field(img, sigma, bg=np.full(img.shape, np.median(img), np.float32))
    lam = np.abs(fld["lam"])
    thr = max(6.0 * _lines.curvature_noise(lam), 0.05 * float(np.percentile(lam, 99.9)))
    inner = np.zeros(lam.shape, bool)
    inner[6:-6, 6:-6] = True
    ok = (lam > thr) & (np.abs(fld["lam2"]) < 0.5 * lam) & inner
    ok &= lam >= 0.75 * ndi.maximum_filter(lam, int(2 * round(2.7 * sigma) + 1))  # the centre, not the rebound beside it
    y, x = np.nonzero(ok)
    least = max(20, int(0.002 * img.size))
    if len(x) < least:
        return None
    # direction across the ridge: the eigenvector of the large curvature
    xx, xy, yy = fld["Lxx"][y, x], fld["Lxy"][y, x], fld["Lyy"][y, x]
    ang = 0.5 * np.arctan2(2 * xy, xx - yy)
    nx, ny = np.cos(ang), np.sin(ang)
    turn = np.abs(xx * nx**2 + 2 * xy * nx * ny + yy * ny**2) < 0.5 * lam[y, x]
    nx, ny = np.where(turn, -ny, nx), np.where(turn, nx, ny)
    slanted = np.abs(nx) > 0.2  # offsets between scan lines look like lines along x
    if slanted.sum() < least:
        return None
    x, y, nx, ny = x[slanted], y[slanted], nx[slanted], ny[slanted]
    L = fld["L"]
    a = ndi.map_coordinates(L, [y + reach * ny, x + reach * nx], order=1, mode="nearest")
    b = ndi.map_coordinates(L, [y - reach * ny, x - reach * nx], order=1, mode="nearest")
    peak = np.abs(L[y, x] - 0.5 * (a + b))
    return float(np.median(np.abs(a - b) / np.maximum(peak, 1e-3 * float(peak.max()) + 1e-300))), len(x)


def _off_level(frames, rep, near=0.12):
    """Share of pixels further than ``near`` x the difference of the two levels from both of them."""
    f = np.stack([np.asarray(frames[i][::2, ::2], np.float32) for i in _sample(len(frames), 8)])
    tol = near * (rep["high"] - rep["low"])
    return float(((np.abs(f - rep["low"]) > tol) & (np.abs(f - rep["high"]) > tol)).mean())


def recognise_kind(frames, n_sample=5):
    """Which of the three image types a movie is.

    Two levels first (``edgetrack.domains.two_level_report``): the histogram
    has two narrow peaks far apart against their width, and the pixels in
    between are no more than a rim along the boundaries (a height image with
    few, sharp steps also has few pixels in between, but its terraces are wide
    peaks, or more than two).  Otherwise the strongest ridges and valleys of a few frames
    are looked at from both sides: beside a thin line the grey is the same on
    both sides; beside a step of a height image the two sides differ by more
    than the ridge stands out.

    Returns ``(kind, evidence, numbers)``.
    """
    T, H, W = frames.shape
    rep = two_level_report(frames, n_sample=min(16, T))
    num = dict(mid_fraction=rep["mid_fraction"], side_ratio=None, n_ridge_points=0)
    if not rep["high"] > rep["low"]:
        return "height", "Every pixel has the same value: there is nothing to measure in this movie.", num
    num["off_level"] = _off_level(frames, rep)
    num["separation"] = rep.get("separation")
    if rep["is_two_level"] and (rep.get("relaxed") or num["off_level"] < 0.02):
        return "domains", "Almost every pixel is black or white.", num
    # a noisy movie shows its edges only after more smoothing, in space and then also in time
    # (the mean of 9 neighbouring frames: slow lines stay sharp, the noise drops 3 times)
    def picture(i, span):
        if span <= 1:
            return np.asarray(frames[i], np.float32)
        a = min(max(i - span // 2, 0), max(T - span, 0))
        return np.nanmean(np.asarray(frames[a:a + span], np.float32), axis=0)

    ratio = []
    for sigma, reach, span in ((1.5, 5.0, 1), (2.5, 8.0, 1), (1.5, 5.0, 9), (2.5, 8.0, 9)):
        if span > 1 and T < 3:
            break
        ratio = [] if min(H, W) < 4 * reach else [
            r for r in (_two_sides(picture(i, span), sigma, reach) for i in _sample(T, n_sample, 0.1, 0.9))
            if r is not None]
        if ratio:
            num["n_ridge_points"] = int(sum(n for _, n in ratio))
            num["frames_averaged"] = span
            ratio = [r for r, _ in ratio]
            break
    if ratio:
        num["side_ratio"] = float(np.median(ratio))
        if num["side_ratio"] < 0.7:
            return "lines", _FALLBACK["lines"], num
        return "height", _FALLBACK["height"], num
    # no line seen: a height image if its brightness steps stand out of the noise
    clar = []
    for i in _sample(T, 3, 0.1, 0.9):
        mag = _detect.gradient(np.asarray(frames[i], np.float32), 1.5)[2]
        k = max(1, min(mag.size // 1000, 60))
        noise = _detect.noise_scale(mag)
        clar.append(float(np.partition(mag.ravel(), mag.size - k)[mag.size - k]) / noise if noise > 0 else np.inf)
    num["edge_clarity"] = float(np.median(clar))
    if num["edge_clarity"] >= 6.0:
        return "height", _FALLBACK["height"], num
    return "height", ("No clear edge or line stands out of the noise; the movie is treated as a height image "
                      "(terraces differ in brightness)."), num


# ---------------------------------------------------------------------- #
# small words
# ---------------------------------------------------------------------- #
def _g(x, digits=2):
    """A number with ``digits`` significant figures, never in powers of ten."""
    if x is None or not math.isfinite(x):
        return "?"
    if x == 0:
        return "0"
    x = float(f"{x:.{digits}g}")  # round first: 0.000096 to 1 figure is 0.0001, not 0.00010
    d = max(digits - 1 - int(math.floor(math.log10(abs(x)))), 0)
    return f"{x:.{min(d, 15)}f}"  # never 0.000000 for a small number that is not 0


def span_text(numbers):
    """[3, 4, 5, 9] -> "3–5, 9"."""
    out, run = [], []
    for f in sorted(set(int(v) for v in numbers)):
        if run and f == run[-1] + 1:
            run.append(f)
        else:
            if run:
                out.append(run)
            run = [f]
    if run:
        out.append(run)
    return ", ".join(str(r[0]) if len(r) == 1 else f"{r[0]}–{r[-1]}" for r in out)


def _frames_line(reasons):
    """"0–44 change fast, 320–325 are disturbed, 500–502 differ." """
    words = {"settling": ("changes fast", "change fast"), "disturbed": ("is disturbed", "are disturbed"),
             "different": ("differs", "differ")}
    parts = []
    for r in sorted(reasons, key=lambda r: r["frames"]):
        a, b = r["frames"]
        parts.append(span_text(range(a, b + 1)) + " " + words[r["what"]][b > a])
    return ", ".join(parts) + "." if parts else "All frames are usable."


def _usable_text(T, first, last, skip):
    if first == 0 and last == T - 1 and not skip:
        return f"All {T} frames are usable."
    return f"Frames {first} to {last} are usable" + (f", without {span_text(skip)}." if skip else ".")


def _change(frames):
    """Mean absolute difference from the frame before, on every second pixel."""
    T = len(frames)
    out = np.zeros(T)
    prev = np.asarray(frames[0][::2, ::2], np.float32)
    for t in range(1, T):
        cur = np.asarray(frames[t][::2, ::2], np.float32)
        out[t] = float(np.abs(cur - prev).mean())
        prev = cur
    return out


# ---------------------------------------------------------------------- #
def first_look(frames, fps=None, progress=None, kind=None):
    """What a movie shows and which settings suit it.

    frames    array (T, H, W), at least 2 frames
    fps       playback speed stored in the file, if any (only mentioned)
    progress  optional ``progress(stage, fraction)``; an exception raised in
              it stops the look
    kind      "height", "lines" or "domains" to get the recommendations for
              that image type instead of the recognised one
    Returns a :class:`Look`.
    """
    t0 = time.time()
    frames = np.asarray(frames)
    if frames.ndim != 3 or frames.shape[0] < 2:
        raise ValueError("The movie has 1 frame. Following edges needs at least 2." if len(frames) == 1
                         else "frames must have shape (T, H, W) with at least 2 frames")

    def say(stage, frac):
        if progress:
            progress(stage, float(frac))

    say("First look: image type", 0.0)
    found, evidence, num = recognise_kind(frames)
    if found == "domains" and len(frames) < 3:
        found, evidence = "height", ("Almost every pixel is black or white, but following domains needs at least "
                                     "3 frames; the edges are followed as in a height image.")
    use = kind or found
    if use not in KINDS:
        raise ValueError("kind must be height, lines or domains")
    look = Look(kind=found, for_kind=use, evidence=evidence, n_frames=len(frames), first=0,
                last=len(frames) - 1, skip=[], frames_why="All frames are usable.", reasons=[],
                change=np.zeros(len(frames)), numbers=num)
    if fps:
        look.size_note = (f"The {fps:g} frames per second stored in the file is the playback speed, "
                          "not the recording time.")
    why = evidence if use == found else (
        f"You chose this type; the picture itself looks different: {evidence[0].lower()}{evidence[1:]}")
    look.recommended["kind"] = dict(value=found, why=evidence)
    say("First look: usable frames", 0.08)
    if use == "domains":
        _look_domains(look, frames, say)
    else:
        _look_edges(look, frames, use, say)
    look.recommended["crop"] = dict(value="whole", why="The whole image is used.")
    if use != found:
        look.sentences.insert(0, why)
    look.sentences.append("Pixel size and time per frame are not stored in a video file."
                          if fps else "Pixel size and time per frame are not known yet.")
    look.more += look.sentences[4:]
    look.sentences = look.sentences[:4]
    look.seconds = round(time.time() - t0, 2)
    say("First look", 1.0)
    return look


def _look_domains(look, frames, say):
    if len(frames) < 3:
        raise ValueError(f"The movie has {len(frames)} frames. Following domains needs at least 3.")
    look.change = _change(frames)
    d = look_domains(frames, progress=lambda s, f: say("First look: " + s[0].lower() + s[1:], 0.15 + 0.85 * f))
    look.domains = d
    T = len(frames)
    look.first, look.last = d.first, d.last
    look.reasons = list(d.range_why)
    parts = []
    step = d.step_px
    if d.first > 0:
        most = float(np.nanmax(step[1:d.first + 1])) if d.first >= 1 else 0.0
        parts.append(f"{span_text(range(d.first))} jump by up to {_g(most)} px" if most > 1
                     else f"{span_text(range(d.first))} are not usable")
    if d.last < T - 1:
        parts.append(f"from {d.last + 1} the coverage changes much faster")
    look.frames_why = "; ".join(parts) + "." if parts else "All frames are usable."
    rec = {k: dict(value=v["value"], why=v["why"]) for k, v in d.recommended.items()}
    rec["lag"], rec["min_lifetime"] = rec.pop("window"), rec.pop("min_life")
    rec["skip"] = dict(value=[], why="No single frame stands out.")
    look.recommended.update(rec)
    f = d.facts
    hold = rec["hold_still"]["value"] == "automatic"
    move, total = f["picture_px_per_frame"], f["picture_px_total"]
    look.still_text = f"The picture moves {_g(move)} px per frame, {total:.0f} px in all."
    if not hold:
        look.still_text += " The fronts move faster than that."
    rep = d.report
    fl = f.get("flicker") or {}
    facts = [
        ("threshold", "Grey levels of the two areas", [rep["low"], rep["high"]], "",
         f"{_g(rep['low'], 3)}, {_g(rep['high'], 3)}"),
        ("between", "Pixels in between", 100 * rep["mid_fraction"], "%", f"{100 * rep['mid_fraction']:.1f}"),
        ("coverage", "Coverage, first and last frame", [f["coverage_first"], f["coverage_last"]], "%",
         f"{100 * f['coverage_first']:.0f}, {100 * f['coverage_last']:.0f}"),
        ("picture_speed", "Movement of the picture", move, "px per frame", _g(move)),
        ("front_speed", "Mean speed of the fronts", f["front_speed_px_per_frame"], "px per frame",
         _g(f["front_speed_px_per_frame"])),
        ("position_noise", "Scatter of one position reading", f["boundary_noise_px"], "px", _g(f["boundary_noise_px"])),
        ("boundary", "Length of the outlines", f["boundary_px"], "px", f"{f['boundary_px']:.0f}"),
    ]
    if 0 in fl:
        facts.append(("flicker", "Flipping pixels per px of outline", fl[0], "", _g(fl[0])))
    look.facts = [dict(key=k, label=la, value=v, unit=u, text=t) for k, la, v, u, t in facts]
    look.numbers.update(f)
    look.sentences = ["Almost every pixel is black or white. " + rep["domain_why"],
                      _usable_text(T, d.first, d.last, []),
                      look.still_text]
    look.more = list(d.range_why) + [d.sentences[-2]]


# ---------------------------------------------------------------------- #
def _look_edges(look, frames, kind, say):
    """Height and line movies: the same questions, another edge finder."""
    from .pipeline import EdgeFinder, choose_sigma

    T = len(frames)
    u = _lines.usable_frames(frames)
    # the strip shows every frame, so it is not smoothed
    look.change = _change(frames)
    first, last, skip, reasons = u["first"], u["last"], u["skip"], u["reasons"]
    flat = not float(np.ptp(np.asarray(frames[:: max(1, T // 8)], np.float32))) > 0
    if flat or last - first < min(4, T - 1) or not np.isfinite(u["contrast"]).all():
        first, last, skip, reasons = 0, T - 1, [], []
    look.first, look.last, look.skip = int(first), int(last), [int(s) for s in skip]
    look.reasons = [r["why"] for r in reasons]
    look.frames_why = _frames_line(reasons)
    rec, num = look.recommended, look.numbers

    def put(name, value, why):
        rec[name] = dict(value=value, why=why)

    def because(what, default):
        hit = [r["why"] for r in reasons if what(r)]
        return (hit[0][0].upper() + hit[0][1:] + ".") if hit else default

    put("first", look.first, because(lambda r: r["frames"][0] == 0, "The first frame is fine."))
    put("last", look.last, because(lambda r: r["frames"][1] == T - 1, "The last frame is fine."))
    put("step", 1, "Every frame adds to the precision of a speed.")
    put("skip", look.skip, because(lambda r: r["what"] == "disturbed", "No single frame stands out."))
    put("temporal_sigma", 1, "Off: edges are found frame by frame, and the averaging is done over many frames "
                             "when the speed is fitted.")
    say("First look: noise and edges", 0.25)

    few = [i for i in _sample(last - first + 1, 5)]
    if kind == "lines":
        put("background", True, "Slow changes of brightness across the image are taken out, so that one threshold "
                                "serves the whole picture.")
        prep = PreparedMovie(frames, "lines", look.first, look.last, 1, look.skip)
        sigma = 1.5
        few = [k for k in _sample(len(prep), 5)]
        ms = _lines.movie_settings(prep, sigma)
        find = EdgeFinder(prep, dict(sigma=sigma, scan_sign=1, min_length=12.0, gap=4.0), thresholds=ms)
        bright, dark = _lines.line_width([find(k) for k in few])
        width = np.nanmean([bright, dark]) if np.isfinite([bright, dark]).any() else float("nan")
        if np.isfinite(width):
            good = float(np.clip(round(0.44 * width, 1), 1.0, 4.0))
            if abs(good - sigma) >= 0.3:  # otherwise 1.5 px, the value tuned on real movies, stays
                sigma = good
                ms = _lines.movie_settings(prep, sigma)
            put("sigma", sigma, f"The lines are {_g(width)} px wide at half height; smoothing over about half of that "
                                "finds them best.")
        else:
            put("sigma", sigma, "No line was found to measure; 1.5 px suits lines 3 to 4 px wide.")
        sign, right, left = _lines.estimate_scan_sign(prep, 5)
        num.update(scan_votes=[right, left], line_width=width)
        if sign:
            put("scan_sign", int(sign),
                f"{max(right, left)} of {right + left} small particles have their dark side on the "
                f"{'right' if sign > 0 else 'left'}: a bright line is a step up towards the "
                f"{'right' if sign > 0 else 'left'}.")
        else:
            put("scan_sign", 1, "The picture does not tell which side is higher (too few particles); check it, "
                                "because the sign of every speed depends on it.")
        find = EdgeFinder(prep, dict(sigma=sigma, scan_sign=rec["scan_sign"]["value"], min_length=12.0, gap=4.0),
                          thresholds=ms)
        put("polarity", "both", "Steps that face left and steps that face right appear with opposite brightness; "
                                "both are steps.")
        put("bands", True, "A wide bright band is a bunch of steps without a centre line; its two rims are followed.")
        clar = ms["clarity"]
        num.update(noise=float(np.median([image_noise(prep[k]) for k in few])), clarity=clar,
                   line_height=ms["line_height"])
        put("sensitivity", 1.0, (f"Typical lines stand {_g(clar)} times above the noise; the thresholds are 3 and 6 times."
                                 if clar else "Thresholds at 3 and 6 times the noise."))
    else:
        rough = PreparedMovie(frames, "height", look.first, look.last, 1, look.skip)
        raw = np.stack([rough[k] for k in _sample(len(rough), 12)])
        from .preprocess import line_noise_ratio

        ratio = float(line_noise_ratio(raw)) if min(raw.shape[1:]) >= 8 else 1.0
        num["scan_line_ratio"] = ratio if math.isfinite(ratio) else None
        put("level", "off", "A uniform tilt does not disturb the edges, and levelling could flatten a step that runs "
                            "along the scan lines." if not ratio > 3.0 or not math.isfinite(ratio) else
            f"Neighbouring scan lines differ {_g(ratio)} times more than the noise explains.")
        if math.isfinite(ratio) and ratio > 3.0 and _rows_carry_offsets(raw):
            rec["level"]["value"] = "lines"
        prep = PreparedMovie(frames, "height", look.first, look.last, 1, look.skip, level=rec["level"]["value"])
        sigma, clar = choose_sigma([prep[k] for k in _sample(len(prep), 5)], with_clarity=True)
        put("sigma", float(sigma), f"The smallest smoothing at which the edges stand clearly above the noise "
                                   f"({_g(clar)} times)." if clar else "The image has no noise; little smoothing is needed.")
        find = EdgeFinder(prep, dict(sigma=sigma, min_length=12.0, gap=4.0))
        ms = find.thresholds
        num.update(noise=float(np.median([image_noise(prep[k]) for k in _sample(len(prep), 5)])), clarity=clar)
        wid = [np.nanmedian(find(k).width) for k in _sample(len(prep), 3) if np.isfinite(find(k).width).any()]
        num["edge_width"] = float(np.median(wid)) if wid else None
        put("sensitivity", 1.0, "Thresholds at 3 and 6 times the noise.")
    put("min_length", 12.0, "Shorter pieces are mostly noise and give no reliable direction.")
    put("gap", 4.0, "Breaks of a few px in a faint edge are noise, not ends of the step.")
    say("First look: how far edges move", 0.5)

    n = len(prep)
    edges = LazyEdges(n, lambda k: (say("First look: how far edges move", 0.5 + 0.3 * min(len(edges._have) / 60.0, 1.0)),
                                    find(k))[1])
    win = _speed.recommend_window(edges)
    se = _speed.recommend_search(edges, pairs=5, wide=4.0 if kind == "lines" else 8.0)
    p99 = se["p99"]
    if kind == "lines":
        put("max_speed", float(se["value"]), se["why"])
    else:
        # fast edges are normal in height movies and the search along the normal is safe for them
        v = 6.0 if not np.isfinite(p99) or p99 < 3.0 else float(math.ceil(2 * p99))
        put("max_speed", v, (f"Between neighbouring frames 99 % of edge points move less than {_g(p99)} px; "
                             f"{_g(v)} px leaves room for faster ones.") if np.isfinite(p99)
            else "Too few edges were found again in the next frame to measure it.")
    put("lag", int(win["window"]), win["why"])
    if win["window"] == 1 or kind == "height":
        life = 3
        put("min_lifetime", min(life, n), "Edges seen in one or two frames are noise.")
    else:
        life = max(3, min(12, n // 3))
        put("min_lifetime", life, f"A speed needs at least {life} frames; shorter-lived edges get none.")
    put("between", [look.first, look.last], "The whole range of frames used.")
    put("line_width", 5, "Averaging over 5 px across the line takes out most of the noise and does not smear steps "
                         "that cross it at an angle.")
    put("step_height", 0.304, "One layer of calcite is 0.304 nm high.")
    num.update(position_noise=win["sigma_pos"], typical_speed=win["v_typical"], fast_speed=win["v_fast"],
               move_p99=p99, neighbour_distance=se["spacing"])

    say("First look: movement of the picture", 0.82)
    par = dict(size=float("nan"), dx=float("nan"), dy=float("nan"))
    if kind == "lines" and n >= 12:
        stretch = [edges[k] for k in range(n // 2 - 4, n // 2 + 5)]
        base = n // 2 - 4
        par = _lines.parity_vector(stretch, pairs=4)
        if prep.numbers[base] % 2:
            par["dx"], par["dy"] = -par["dx"], -par["dy"]
    num.update(parity=[-par["dx"], -par["dy"]])  # even frame minus odd frame
    pic = dict(speed=None, total=None, n_particles=0)
    if n >= 12 and last - first >= 12:
        mid = (first + last) // 2
        ref = find.number(mid)
        pic = _lines.picture_speed(frames, first, last, lines_ref=ref)
    num.update(picture_speed=pic["speed"], picture_total=pic["total"], particles=pic["n_particles"])
    typical = win["v_typical"]
    if pic["speed"] is None:
        look.still_text = "The picture has too few small fixed marks to tell whether it moves as a whole."
        put("hold_still", "off", look.still_text)
    else:
        txt = f"The picture moves {_g(pic['speed'], 1)} px per frame, {pic['total']:.1f} px in all."
        hold = bool(np.isfinite(typical) and pic["speed"] > typical and pic["speed"] > 0.01)
        look.still_text = txt + ("" if hold else " The steps move faster than that." if np.isfinite(typical)
                                 and typical > 1.5 * pic["speed"] else " That is slow, but not slower than the steps.")
        put("hold_still", "automatic" if hold else "off", look.still_text)

    rows = [("noise", "Noise of the image", num.get("noise"), "grey levels")]
    if kind == "lines":
        rows += [("line_width", "Typical line width", num["line_width"], "px"),
                 ("clarity", "Lines above the noise", num["clarity"], "×")]
    else:
        rows += [("edge_width", "Typical edge width", num["edge_width"], "px"),
                 ("clarity", "Edges above the noise", num["clarity"], "×")]
    rows += [("position_noise", "Scatter of one position reading", num["position_noise"], "px"),
             ("typical_speed", "Typical speed of an edge", num["typical_speed"], "px per frame"),
             ("picture_speed", "Movement of the picture", num["picture_speed"], "px per frame"),
             ("particles", "Particles it was measured on", num["particles"] or None, ""),
             ("parity", "Even frames against odd ones", num["parity"], "px"),
             ("neighbour_distance", "Closest neighbouring edges", num["neighbour_distance"], "px")]
    for key, label, v, unit in rows:
        vals = v if isinstance(v, (list, tuple)) else [v]
        if any(x is None or not math.isfinite(x) for x in vals):
            continue
        text = ", ".join(f"{x:.2f}" for x in vals) if len(vals) > 1 else (
            str(int(v)) if key == "particles" else _g(v, 1 if key == "picture_speed" else 2))
        look.facts.append(dict(key=key, label=label, value=v, unit=unit, text=text))
    steady = ("The picture is steady" if pic["speed"] is not None and rec["hold_still"]["value"] == "off"
              else None)
    look.sentences = [look.evidence if look.kind == kind else _FALLBACK[kind],
                      _usable_text(T, look.first, look.last, look.skip),
                      f"{steady} ({_g(pic['speed'], 1)} px per frame)." if steady else look.still_text]
    look.more = [r[0].upper() + r[1:] + "." for r in look.reasons]
    if kind == "lines" and not num["scan_votes"] == [0, 0]:
        look.more.append(rec["scan_sign"]["why"])


def _rows_carry_offsets(sample):
    """True if aligning the scan lines makes neighbouring lines agree much better."""
    from .preprocess import level_frames, line_noise_ratio

    return line_noise_ratio(level_frames(sample, "rows")[0]) < 2.0
