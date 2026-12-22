"""The local app: a small web server around the analysis.

Start it with ``python -m edgetrack app`` and open the printed link.  The page
lets you open a movie, change the settings, measure and save, all from the
browser.  The server only listens on this computer (127.0.0.1) and every
request must carry the secret token from the link, so other users of a shared
machine cannot use it.

Every call, its request and its answer are described in ``_work/spec/api.md``.
"""

from __future__ import annotations

import base64
import gzip
import hmac
import itertools
import json
import os
import re
import secrets
import shutil
import signal
import tempfile
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, urlparse

import numpy as np

from . import __version__
from .pipeline import DISPLAY_SETTINGS, SETTINGS, Params, SettingError, Stopped, Workspace, analyze, plain
from .viewer import (build_payload, coord_scale, display_range, has_new_page, overlay_frame, page_payload, render_page,
                     shift_json)

MOVIE_EXT = {".tif", ".tiff", ".npy", ".npz", ".mp4", ".avi", ".mov", ".mkv", ".gif", ".webm"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
MAX_UPLOAD = 4 * 1024**3
_SECONDS = {"lines": 0.9e-6, "height": 0.8e-6, "domains": 0.13e-6}  # per pixel per frame, before anything was timed


def _human(n):
    for unit in ("B", "kB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit in ("B", "kB") else f"{n:.1f} {unit}"
        n /= 1024.0


class Busy(ValueError):
    """The worker is taken."""

    def __init__(self, text="Still busy with the previous step. Try again in a moment."):
        super().__init__(text)


class _Progress:
    """What a job reports while it works; raises :class:`Stopped` once ``cancel`` was asked for."""

    def __init__(self, session):
        self.s = session

    def count(self, done, total):
        self.s.done, self.s.total = done, total

    def __call__(self, stage, fraction):
        if self.s.cancelled.is_set():
            raise Stopped()
        self.s.stage, self.s.fraction = stage, max(self.s.fraction, float(fraction))


class Session:
    """Everything the single-user app keeps in memory.

    ``legacy``: serve the page of version 1, which expects a movie to be
    analysed as soon as it is opened and knows only payload format 1 (default:
    only while the new interface is not there).
    """

    def __init__(self, params=None, start_dir=None, legacy=None):
        self.lock = threading.RLock()  # guards the fields below
        self.params = params or Params()
        self.first_params = self.params.copy()  # what a newly opened movie starts with
        self.start_dir = os.path.abspath(start_dir or os.getcwd())
        self.legacy = not has_new_page() if legacy is None else legacy
        self.ws = None  # Workspace of the open movie
        self.movie = None  # facts about it
        self.name = None
        self.save_dir = None
        self.movie_dir = None  # where a bare folder name is saved
        self.recent = []
        self.result = None
        self.payload = None  # dict sent to the page
        self._bytes = None  # (key, JSON bytes) of it
        self.run_id = 0
        self.movie_id = 0
        self.version = 0
        self.rates = {}  # kind -> seconds per pixel per frame of the last run
        # --- the job
        self.busy = False
        self.job = None
        self.stage, self.fraction = "", 0.0
        self.done = self.total = None
        self.started = self.ended = 0.0
        self.error = None
        self.stopped = False
        self.cancelled = threading.Event()
        # --- previews
        self.preview_lock = threading.Lock()
        self.tickets = itertools.count(1)
        self.newest = 0
        self.tmp = None
        self.upload_lock = threading.Lock()

    # -- progress ------------------------------------------------------- #
    def status(self):
        now = time.time() if self.busy else self.ended
        spent = max(now - self.started, 0.0) if self.started else 0.0
        left = None
        if self.busy and spent > 2.0 and self.fraction > 0.04:
            left = int(round(spent * (1.0 - self.fraction) / self.fraction))
        return dict(
            busy=self.busy, job=self.job, stage=self.stage, done=self.done, total=self.total,
            fraction=round(self.fraction, 4), seconds=round(spent, 1), seconds_left=left, error=self.error,
            stopped=self.stopped, version=self.version, has_result=self.result is not None, name=self.name,
            save_dir=self.save_dir,
        )

    # -- jobs ----------------------------------------------------------- #
    def launch(self, job, kind="run"):
        """Run ``job(say)`` in the background; False if something is running."""
        with self.lock:
            if self.busy:
                return False
            self.busy, self.error, self.stopped, self.job = True, None, False, kind
            self.stage, self.fraction, self.done, self.total = "Starting", 0.0, None, None
            self.started = time.time()
            self.cancelled.clear()

        def work():
            try:
                job(_Progress(self))
            except Stopped:
                self.stopped = True
            except Exception as exc:  # shown to the user in the page
                if not isinstance(exc, (ValueError, OSError)):
                    traceback.print_exc()
                self.error = str(exc) or exc.__class__.__name__
            finally:
                self.ended = time.time()
                self.version += 1
                self.busy = False

        threading.Thread(target=work, daemon=True).start()
        return True

    def cancel(self):
        running = self.busy
        if running:
            self.cancelled.set()
        return dict(ok=True, was_running=running)

    def _install(self, frames, name, path, source, fps, dtype, save_dir):
        """Make a movie that has been read the open one."""
        size = None
        if source != "demo" and os.path.isfile(path):
            size = os.path.getsize(path)
        ws = Workspace(frames, fps)
        with self.lock:
            self.movie_id += 1
            T, H, W = ws.frames.shape
            self.ws, self.name = ws, name
            self.movie = dict(id=self.movie_id, name=name, path=None if source == "demo" else path, source=source,
                              width=W, height=H, n_frames=T, fps=fps, bytes=size, dtype=dtype, display=display_range(ws))
            self.save_dir = save_dir
            self.movie_dir = os.path.dirname(save_dir)
            self.params = self.first_params.copy()
            self.result = self.payload = self._bytes = None
            self.version += 1
            if source == "path":
                self.recent = [path] + [r for r in self.recent if r != path][:9]

    def _first_look(self, say):
        say("First look", self.fraction)
        a = self.fraction
        share = (0.5 if self.legacy else 1.0) - a
        self.ws.look(self.params.kind, progress=lambda s, f: say(s, a + share * f))
        self.version += 1

    def open_movie(self, path, name=None, save_dir=None, source="path"):
        from .io import load_video

        path = os.path.abspath(os.path.expanduser(path))

        def job(say):
            say("Reading the movie", 0.0)

            def reading(done, total):
                say.count(done, total)
                say("Reading the movie", 0.2 * done / max(total or 1, done, 1))

            try:
                frames, info = load_video(path, progress=reading)
            except (Stopped, ValueError, FileNotFoundError):
                raise
            except Exception as exc:
                raise ValueError(f"This file could not be read as a movie ({os.path.basename(path)}): "
                                 f"{exc or exc.__class__.__name__}. Use TIFF, AVI, MP4, MOV, MKV, GIF or NumPy files.")
            say.count(None, None)
            say("Reading the movie", 0.2)
            title = name or info["source"]
            base = save_dir or os.path.dirname(path.rstrip(os.sep))
            self._install(frames, title, path, source, info.get("fps"), info.get("dtype"),
                          os.path.join(base, os.path.splitext(title)[0] + "_edgetrack"))
            self._first_look(say)
            if self.legacy:
                self._analyze(say)

        return self.launch(job, "open")

    def open_demo(self):
        from .synth import Scene, to_uint

        def job(say):
            say("Rendering the demo movie", 0.0)
            frames, _ = Scene(n_frames=120).render(with_truth=False)
            say("Rendering the demo movie", 0.6)
            self._install(to_uint(frames, 16)[0], "afm_demo", None, "demo", None, "uint16",
                          os.path.join(self.start_dir, "afm_demo_edgetrack"))
            self._first_look(say)
            if self.legacy:
                self._analyze(say)

        return self.launch(job, "open")

    def _analyze(self, say):
        p = self.params
        ws = self.ws
        a = self.fraction

        def inner(stage, frac):
            say("Preparing the view" if stage == "Done" else stage, a + (1 - a) * 0.93 * frac)

        inner.count = say.count
        t0 = time.time()
        result = analyze(ws, p, progress=inner)
        result.info["source"] = self.name
        rid = self.run_id + 1
        if self.legacy:
            say("Preparing the view", 0.97)
            payload = build_payload(result, name=self.name)
        else:
            def packing(done, total):
                say.count(done, total)
                say("Preparing the view", a + (1 - a) * (0.93 + 0.07 * done / total))

            payload = page_payload(result, name=self.name, run_id=rid, progress=packing)
        seconds = time.time() - t0
        result.info["seconds"] = round(seconds, 1)
        if not self.legacy:
            payload["made"]["seconds"] = round(seconds, 1)
        with self.lock:
            self.run_id, self.result, self.payload, self._bytes = rid, result, payload, None
            self.rates[result.kind] = seconds / (len(result.frames_used) * ws.frames[0].size)
            self.version += 1

    # -- settings ------------------------------------------------------- #
    def _need_movie(self):
        if self.ws is None:
            raise ValueError("Open a movie first.")

    def _ready(self):
        """True when the first look for the type in force is there; else it is started."""
        self._need_movie()
        if self.ws.has_look(self.params.kind) and self.ws.kind is not None:
            return True
        if self.busy:
            if self.job in ("open", "look"):
                return False
            raise Busy("A run is going on. Stop it, or wait, before choosing another image type.")
        self.launch(self._first_look, "look")
        return False

    def _merged(self, settings):
        settings = dict(settings or {})
        if "image_width" in settings:
            v = settings.pop("image_width")
            if v is not None:
                from .pipeline import _number

                settings["pixel_size"] = _number("pixel_size", v) / self.movie["width"]
        return self.params.changed_by(settings)

    def set_settings(self, settings):
        """Store settings; returns the parts of the state that depend on them."""
        self._need_movie()
        with self.lock:
            new = self._merged(settings)
            if self.ws.kind is not None and self.ws.has_look(new.kind):
                self.ws.resolve(new)  # refuses what cannot be used, before anything is stored
            elif self.busy and self.job == "run":
                raise Busy("A run is going on. Stop it, or wait, before choosing another image type.")
            self.params = new
            ready = self._ready()
        return dict(self.settings_state(), look_started=not ready)

    def settings_state(self):
        p = self.params
        out = dict(settings=p.to_json(), used=None, changed=[], used_frames=None, prepared_id=None, shift=None,
                   estimate_seconds=None, result=None)
        out["settings"].pop("time_unit")
        out["settings"].pop("scan")
        used = None
        if self.ws is not None and self.ws.kind is not None and self.ws.has_look(p.kind):
            used, changed = self.ws.resolve(p)
            size = self.movie["width"] * self.movie["height"]
            rate = self.rates.get(used["kind"], _SECONDS[used["kind"]])
            out.update(used={k: v for k, v in used.items() if k != "frames"}, changed=changed,
                       used_frames=len(used["frames"]),
                       prepared_id=format(abs(hash(self.ws.prep_key(used))) % 16**10, "x"),
                       shift=shift_json(self.ws.path(used)),
                       estimate_seconds=max(1, int(round(rate * size * len(used["frames"])))))
        r = self.result
        if r is not None:
            since = []
            if used is None or used["kind"] != r.kind:
                since = ["kind"]
            else:
                since = [k for k in SETTINGS[r.kind] if k not in DISPLAY_SETTINGS and used.get(k) != r.used.get(k)]
                if used["crop_box"] != r.used["crop_box"] and "crop" not in since:
                    since.append("crop_box")
            out["result"] = dict(id=self.run_id, kind=r.kind, up_to_date=not since, changed_since=since,
                                 frames=len(r.frames_used), seconds=r.info["seconds"], finished=r.finished.isoformat(),
                                 first=r.used["first"], last=r.used["last"])
        return plain(out)

    def state(self):
        with self.lock:
            look = None
            if self.ws is not None and self.ws.kind is not None and self.ws.has_look(self.params.kind):
                look = self.ws.look(self.params.kind).to_json()
            return dict(version=__version__, start_dir=self.start_dir, movie=self.movie, look=look,
                        **self.settings_state(), job=self.status(), save_dir=self.save_dir, recent=self.recent)

    def run(self, settings=None):
        self._need_movie()
        if self.busy:
            return False
        with self.lock:
            new = self._merged(settings)
            if self.ws.kind is not None and self.ws.has_look(new.kind):
                self.ws.resolve(new)
            before = self.params
            self.params = new

        def job(say):
            if not self.ws.has_look(self.params.kind):
                self._first_look(lambda s, f: say(s, 0.1 * f))
            self._analyze(say)

        if self.launch(job, "run"):
            return True
        self.params = before
        return False

    # -- pictures and previews ------------------------------------------ #
    def _used(self, params=None):
        if not self._ready():
            raise Busy("The first look is still running. Try again in a moment.")
        return self.ws.resolve(params or self.params)

    def _frame_number(self, i):
        self._need_movie()
        n = len(self.ws.frames)
        i = int(i)
        if not 0 <= i < n:
            raise ValueError(f"Frame {i} does not exist: the movie has frames 0 to {n - 1}.")
        return i

    def frame(self, i, view="original", width=None):
        """``(bytes, content type)`` of one frame."""
        import cv2

        i = self._frame_number(i)
        two = self.ws.kind == "domains"
        if view == "prepared":
            used, _ = self._used()
            two = used["kind"] == "domains"
            img = self.ws.picture(used, i)
        elif view == "original":
            d = self.movie["display"]
            f = np.asarray(self.ws.frames[i], np.float32)
            img = (np.clip((f - d["lo"]) * (255.0 / (d["hi"] - d["lo"])), 0, 255) + 0.5).astype(np.uint8)
        else:
            raise ValueError("view must be original or prepared")
        H, W = img.shape
        if width and 16 <= int(width) < W:
            img = cv2.resize(img, (int(width), max(1, round(H * int(width) / W))), interpolation=cv2.INTER_AREA)
        if two:
            ok, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        else:
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            raise RuntimeError("Could not encode the frame")
        return buf.tobytes(), "image/png" if two else "image/jpeg"

    def preview(self, i, settings=None, seq=None, store=True):
        i = self._frame_number(i)
        ticket = next(self.tickets)
        self.newest = ticket
        about = None
        if store:
            about = self.set_settings(settings or {})
            params = self.params
        else:
            params = self._merged(settings)
            if not self.ws.has_look(params.kind):
                raise ValueError("Choose the image type first.")
        with self.preview_lock:
            if ticket < self.newest:  # a newer one is waiting: this one is out of date
                return dict(i=i, seq=seq, stale=True, frame=None, settings=about)
            used, changed = self._used(params)
            t0 = time.time()
            ws = self.ws
            got = ws.preview(used, i)
            ms = 1000 * (time.time() - t0)
            count, noise = got["count"], got["noise"]
            if changed:
                plain_used, _ = ws.resolve(Params(kind=params.kind))
                count, noise = ws.cached("recommended", (used["kind"], i), lambda: [
                    ws.preview(plain_used, i)[k] for k in ("count", "noise")], keep=64)
            scale = coord_scale(ws.frames.shape[1:])
            return plain(dict(
                i=i, seq=seq, kind=used["kind"], count=got["count"], count_recommended=count, noun=got["noun"],
                n_bright=got["n_bright"], n_dark=got["n_dark"], noise=got["noise"], noise_recommended=noise,
                milliseconds=round(ms), coord_scale=scale, frame=overlay_frame(got["edges"], i, scale), settings=about,
                stale=False))

    # -- results -------------------------------------------------------- #
    def _result(self, tracking=False):
        if self.result is None:
            raise ValueError("No result yet. Measure the movie first.")
        if tracking and self.result.tracking is None:
            raise ValueError("This needs followed steps; a black and white movie has none.")
        return self.result

    def _with_units(self):
        """The result, speaking in the units and display settings in force now."""
        r = self._result()
        now = {k: getattr(self.params, k) for k in DISPLAY_SETTINGS}
        if any(getattr(r.params, k) != v for k, v in now.items()):
            r.params = r.params.copy(**now)
        for k in ("line_width", "step_height"):
            if k in r.used:
                r.used[k] = now[k] if now[k] is not None else r.recommended[k]["value"]
        return r

    def result_bytes(self):
        with self.lock:
            r = self._with_units()
            key = json.dumps([self.run_id] + [getattr(r.params, k) for k in DISPLAY_SETTINGS])
            if self._bytes is None or self._bytes[0] != key:
                if not self.legacy:
                    self.payload.update(plain(dict(
                        settings=r.params.to_json(), used={k: v for k, v in r.used.items() if k != "frames"},
                        summary=r.overview(), methods=r.methods())))
                self._bytes = key, json.dumps(self.payload, separators=(",", ":"), allow_nan=False).encode()
            return self._bytes[1]

    def series(self, step, between=None, i=None):
        from .speed import displacement_series

        r = self._result(tracking=True)
        step = int(step)
        if step not in r.tracking.tracks:
            raise ValueError(f"There is no step {step} in this result.")
        if between is not None:
            between = Params(between=between).validate().between
        elif r.used["between"] != [r.used["first"], r.used["last"]]:
            between = r.used["between"]
        d = displacement_series(r.tracking, step, between=between)
        fit = d["fit"]
        out = dict(step=step, frame=d["frame"].astype(int), position=np.round(d["displacement"], 4),
                   fitted=np.round(d["fitted"], 4), cover=np.round(d["cover"], 3), speed=fit["v"], se=fit["se"],
                   rms=fit["rms"], n=fit["n"], between=between or [r.used["first"], r.used["last"]],
                   reference_frame=d["reference_frame"], breaks=[int(b) for b in d["breaks"]], along=None)
        if i is not None and int(i) in r.frames_used:
            k = r.frames_used.index(int(i))
            fe, vn = r.tracking.edges[k], r.tracking.vn[k]
            s, v, at = [], [], 0.0
            for q in np.flatnonzero(r.tracking.seg_track[k] == step):
                sl = fe.segment(int(q))
                arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(fe.xy[sl], axis=0).T))])
                s += [at + arc, [at + arc[-1]]]
                v += [vn[sl], [np.nan]]  # a gap between two pieces
                at += arc[-1]
            if s:
                out["along"] = dict(i=int(i), s=np.round(np.concatenate(s)[:-1], 2),
                                    speed=np.round(np.concatenate(v)[:-1].astype(float), 6))
        return plain(out)

    def kymograph(self, line, i=None, view="prepared", width=None):
        import cv2

        from . import kymo, speed

        r = self._result(tracking=True)
        with self.lock:
            self._with_units()
        ws, used = r.workspace, r.used
        try:
            line = [float(v) for v in line]
        except (TypeError, ValueError):
            line = []
        if len(line) != 4 or not np.isfinite(line).all() or np.hypot(line[2] - line[0], line[3] - line[1]) < 3:
            raise ValueError("The line needs two ends at least 3 px apart.")
        numbers = used["frames"]
        i = numbers[len(numbers) // 2] if i is None else self._frame_number(i)
        k = int(np.argmin(np.abs(np.asarray(numbers) - i)))
        width = int(width or used["line_width"])
        shift = r.shift
        if shift is not None and view == "original":  # to the place in the picture held still
            line = (np.asarray(line) - np.tile(shift[i], 2)).tolist()
        if shift is None:
            ky = kymo.kymograph(_Picked(ws.frames, numbers), line, width=width, numbers=numbers)
        else:
            rows = [kymo.kymograph([ws.frames[f]], np.asarray(line) + np.tile(shift[f], 2), width=width) for f in numbers]
            ky = dict(rows[0], image=np.concatenate([q["image"] for q in rows]), frame=np.asarray(numbers, float),
                      line=tuple(line))
        between = None if used["between"] == [used["first"], used["last"]] else used["between"]
        table, traces = kymo.check_line(r.tracking, line, ky, r.steps, between=between)
        limit = dict(zip(r.steps["step"], r.steps["limit"]))
        checks = []
        for q, tr in zip(table.to_dict("records"), traces):
            a, f = q["automatic"], q["fitted"]
            big = max(abs(a), abs(f)) if np.isfinite([a, f]).all() else np.nan
            cos = float(np.mean(tr["cos"]))
            seen = np.isfinite(big) and big > 0 and not (big < limit.get(q["step"], 0.0))
            checks.append(dict(q, cos=cos, along_se=abs(q["automatic_se"] / cos) if cos else None,
                               apart_percent=int(round(100 * abs(a - f) / big)) if seen else None))
        fe = r.tracking.edges[k]
        tr = speed.step_train(fe, line)
        cr = speed.crossings(fe, line)
        ids = r.tracking.seg_track[k][cr[:, 4].astype(int)] if len(cr) else np.zeros(0, int)
        speeds = r.steps.set_index("step")["speed"]
        vs = np.array([speeds.get(t, np.nan) for t in ids[ids > 0]], float)
        vs = vs[np.isfinite(vs)]
        v = float(vs.mean()) if len(vs) else None
        gap = tr["spacing_mean"] if np.isfinite(tr["spacing_mean"]) else None
        rate = speed.surface_rate(v, gap, used["step_height"]) if v is not None and gap else None
        dt = self.params.frame_interval
        lo, hi = np.percentile(ky["image"], [1, 99.6])
        img = np.clip((ky["image"].T[::-1] - lo) * (255.0 / max(hi - lo, 1e-9)), 0, 255).astype(np.uint8)
        ok, buf = cv2.imencode(".png", np.ascontiguousarray(img))

        def f4(x):
            return base64.b64encode(np.asarray(x, "<f4").tobytes()).decode("ascii")

        return plain(dict(
            line=line, length=float(ky["s"][-1]), width=width,
            image=dict(type="image/png", data=base64.b64encode(buf.tobytes()).decode("ascii"), columns=img.shape[1],
                       rows=img.shape[0]),
            frames=[int(f) for f in numbers],
            tracks=[dict(step=t["step"], frame=f4(t["frame"]), s=f4(t["s"]), n=len(t["s"]), kind=t["kind"],
                         polarity=t["polarity"]) for t in traces],
            rows=checks,
            train=dict(i=int(numbers[k]), n=tr["n"], n_lines=tr["n_lines"], n_bands=tr["n_bands"], s=np.round(tr["s"], 2),
                       spacing_mean=gap, spacing_sd=tr["spacing_sd"], per_px=tr["per_px"]),
            rate=dict(speed=v, n_steps=len(vs), step_height=used["step_height"], spacing=gap, nm_per_frame=rate,
                      nm_per_s=rate / dt if rate is not None and dt else None)))

    def file(self, name):
        """``(bytes, content type)`` of one result file."""
        with self.lock:
            r = self._with_units()
        kind = {".csv": "text/csv", ".json": "application/json", ".txt": "text/plain", ".html": "text/html"}
        return (r.file_text(name, name=self.name).encode(),
                kind.get(os.path.splitext(name)[1], "application/octet-stream") + "; charset=utf-8")

    def save(self, folder=None, units=None, **what):
        self._result()
        folder = os.path.expanduser(folder or self.save_dir)
        if not os.path.isabs(folder):  # a bare name goes next to the movie
            folder = os.path.join(self.movie_dir or self.start_dir, folder)
        folder = os.path.abspath(folder)
        if units:  # the page of version 1 sends its units along
            names = dict(px="pixel_size", dt="frame_interval", lu="unit", tu="time_unit")
            new = {names[k]: (v if v not in ("", 0) else None) for k, v in units.items() if k in names}
            with self.lock:
                self.params = self.params.changed_by({k: v for k, v in new.items() if not (k in ("unit", "time_unit") and not v)})
        with self.lock:
            r = self._with_units()
        try:
            files = r.save(folder, name=self.name, tables=what.get("tables", True), points=what.get("points", False),
                           settings=what.get("settings", True),
                           viewer=what.get("page", True), methods=what.get("methods", True))
        except PermissionError:
            raise ValueError(f"Not saved: the folder {folder} is read only. Choose another folder.")
        except OSError as exc:
            raise ValueError(f"Not saved in {folder}: {exc.strerror or exc}. Choose another folder.")
        self.save_dir = folder
        return dict(dir=folder, files=[os.path.basename(f) for f in files])

    def listing(self, folder):
        folder = os.path.abspath(os.path.expanduser(folder or self.start_dir))
        if os.path.isfile(folder):
            folder = os.path.dirname(folder)
        if not os.path.isdir(folder):
            raise ValueError(f"No such folder: {folder}")
        entries, images = [], 0
        try:
            names = sorted(os.listdir(folder), key=str.lower)
        except PermissionError:
            raise ValueError(f"You do not have permission to read {folder}")
        for name in names:
            if name.startswith("."):
                continue
            full = os.path.join(folder, name)
            ext = os.path.splitext(name)[1].lower()
            if os.path.isdir(full):
                entries.append(dict(name=name, path=full, type="dir", size=""))
            elif ext in MOVIE_EXT:
                try:
                    size = _human(os.path.getsize(full))
                except OSError:
                    size = ""
                entries.append(dict(name=name, path=full, type="movie", size=size))
            if ext in IMAGE_EXT and os.path.isfile(full):
                images += 1
        entries.sort(key=lambda e: (e["type"] != "dir", e["name"].lower()))
        if images >= 5:
            entries.insert(0, dict(name=f"Use the {images} images in this folder as one movie",
                                   path=folder, type="movie", size=""))
        parent = os.path.dirname(folder)
        return dict(dir=folder, parent=parent if parent != folder else None, entries=entries)


class _Picked:
    """Some frames of a movie, by number."""

    def __init__(self, frames, numbers):
        self.frames, self.numbers = frames, numbers

    def __len__(self):
        return len(self.numbers)

    def __getitem__(self, k):
        return self.frames[self.numbers[k]]


def _handler(session, token):
    class Handler(BaseHTTPRequestHandler):
        server_version = "edgetrack"

        def log_message(self, *args):  # keep the terminal quiet
            pass

        # -- plumbing --------------------------------------------------- #
        def _send(self, code, body, ctype="application/json", headers=()):
            if isinstance(body, (dict, list)):
                body = json.dumps(body, separators=(",", ":"), allow_nan=False).encode()
            elif isinstance(body, str):
                body = body.encode()
            headers = dict(headers)
            if len(body) > 100_000 and not ctype.startswith("image/") and "gzip" in (
                    self.headers.get("Accept-Encoding") or ""):
                body = gzip.compress(body, 1)
                headers["Content-Encoding"] = "gzip"
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", headers.pop("Cache-Control", "no-store"))
            for name, value in headers.items():
                self.send_header(name, value)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _allowed(self, query):
            given = self.headers.get("X-EdgeTrack-Token") or (query.get("token") or [""])[0]
            # compared as bytes: a token with accented characters is simply wrong
            return hmac.compare_digest(str(given).encode("utf-8", "replace"), token.encode())

        def _length(self):
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                n = -1
            if n < 0:
                self.close_connection = True
                raise ValueError("Bad Content-Length")
            return n

        def _json(self):
            n = self._length()
            if n > 1_000_000:
                self.close_connection = True
                raise ValueError("Request too large")
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                raise ValueError("The request is not valid JSON.")
            if not isinstance(body, dict):
                raise ValueError("The request must be a JSON object.")
            return body

        def _discard(self, n):
            """Read and drop a request body without holding it in memory."""
            while n > 0:
                chunk = self.rfile.read(min(n, 1 << 20))
                if not chunk:
                    break
                n -= len(chunk)

        def _guard(self, fn):
            try:
                fn()
            except (ValueError, FileNotFoundError, PermissionError, KeyError, TypeError) as exc:
                body = dict(error=str(exc.args[0]) if isinstance(exc, KeyError) and exc.args else str(exc))
                if isinstance(exc, Busy):
                    body["busy"] = True
                if getattr(exc, "setting", None):
                    body["setting"] = exc.setting
                self._send(404 if isinstance(exc, FileNotFoundError) and self.path.startswith("/api/file") else 400, body)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:
                traceback.print_exc()
                self._send(500, dict(error=f"Unexpected error: {exc}"))

        # -- routes ----------------------------------------------------- #
        def do_GET(self):
            url = urlparse(self.path)
            q = parse_qs(url.query)
            if url.path in ("/", "/index.html"):
                if not self._allowed(q):
                    self._send(403, "<h1>EdgeTrack</h1><p>Open the full link printed in the "
                                    "terminal (it ends in <code>?token=...</code>).</p>", "text/html")
                    return
                page = render_page(None, app=dict(token=token, start_dir=session.start_dir, version=__version__),
                                   new=not session.legacy)
                self._send(200, page, "text/html; charset=utf-8")
                return
            if not self._allowed(q):
                self._send(403, dict(error="Missing or wrong token"))
                return

            def go():
                if url.path == "/api/progress":
                    self._send(200, session.status())
                elif url.path == "/api/state":
                    self._send(200, session.state())
                elif url.path == "/api/result":
                    self._send(200, session.result_bytes())
                elif url.path == "/api/frame":
                    body, ctype = session.frame(q["i"][0] if "i" in q else 0, (q.get("view") or ["original"])[0],
                                                (q.get("w") or [None])[0])
                    self._send(200, body, ctype, {"Cache-Control": "private, max-age=86400, immutable"} if "v" in q else ())
                elif url.path == "/api/file":
                    name = os.path.basename((q.get("name") or [""])[0])
                    body, ctype = session.file(name)
                    self._send(200, body, ctype, {"Content-Disposition": f"attachment; filename*=UTF-8''{quote(name)}"})
                elif url.path == "/api/ls":
                    self._send(200, session.listing((q.get("dir") or [""])[0]))
                else:
                    self._send(404, dict(error="Not found"))

            self._guard(go)

        def do_POST(self):
            url = urlparse(self.path)
            q = parse_qs(url.query)
            if not self._allowed(q):
                self._send(403, dict(error="Missing or wrong token"))
                return

            def started(ok):
                if not ok:
                    raise Busy()
                self._send(200, dict(ok=True, job=session.job))

            def go():
                if url.path == "/api/open":
                    path = self._json().get("path") or ""
                    if not os.path.exists(os.path.expanduser(path)):
                        raise ValueError(f"There is no file at {path}. Check the spelling, or choose the file instead."
                                         if path else "Type the path of a movie.")
                    started(session.open_movie(path))
                elif url.path == "/api/demo":
                    started(session.open_demo())
                elif url.path in ("/api/run", "/api/analyze"):  # "analyze" is the name of version 1
                    started(session.run(self._json().get("settings") or {}))
                elif url.path == "/api/cancel":
                    self._json()
                    self._send(200, session.cancel())
                elif url.path == "/api/settings":
                    self._send(200, session.set_settings(self._json().get("settings") or {}))
                elif url.path == "/api/preview":
                    b = self._json()
                    self._send(200, session.preview(b.get("i", 0), b.get("settings"), b.get("seq"), b.get("store", True)))
                elif url.path == "/api/series":
                    b = self._json()
                    self._send(200, session.series(b["step"], b.get("between"), b.get("i")))
                elif url.path == "/api/kymograph":
                    b = self._json()
                    self._send(200, session.kymograph(b.get("line"), b.get("i"), b.get("view") or "prepared", b.get("width")))
                elif url.path == "/api/save":
                    b = self._json()
                    self._send(200, session.save(b.get("dir"), b.get("units"), **{
                        k: bool(b[k]) for k in ("tables", "points", "settings", "page", "methods") if k in b}))
                elif url.path == "/api/upload":
                    self._upload((q.get("name") or ["movie"])[0])
                    started(True)
                else:
                    self._send(404, dict(error="Not found"))

            self._guard(go)

        def _upload(self, name):
            n = self._length()
            if n == 0:
                raise ValueError("The upload was empty.")
            if n > MAX_UPLOAD:
                self.close_connection = True
                raise ValueError("That file is too large to upload. Open it by its path instead.")
            name = re.sub(r"[^\w.\-]+", "_", os.path.basename(name))[-120:] or "movie"
            if os.path.splitext(name)[1].lower() not in MOVIE_EXT:
                self._discard(n)
                raise ValueError(f"This file could not be read as a movie ({name}). "
                                 "Use TIFF, AVI, MP4, MOV, MKV, GIF or NumPy files.")
            # one upload at a time, and none while an analysis is running
            if session.busy or not session.upload_lock.acquire(blocking=False):
                self._discard(n)
                raise Busy()
            folder = tempfile.mkdtemp(prefix="edgetrack_")
            try:
                dest = os.path.join(folder, name)
                left = n
                with open(dest, "wb") as fh:
                    while left > 0:
                        chunk = self.rfile.read(min(left, 1 << 20))
                        if not chunk:
                            raise ValueError("The upload was interrupted.")
                        fh.write(chunk)
                        left -= len(chunk)
                if not session.open_movie(dest, name=name, save_dir=session.start_dir, source="upload"):
                    raise Busy()
            except BaseException:
                shutil.rmtree(folder, ignore_errors=True)
                raise
            else:
                previous, session.tmp = session.tmp, folder
                if previous:
                    shutil.rmtree(previous, ignore_errors=True)
            finally:
                session.upload_lock.release()

    return Handler


def serve(movie=None, port=8765, open_browser=True, params=None):
    """Run the app until interrupted."""
    start_dir = os.path.dirname(os.path.abspath(movie)) if movie else os.getcwd()
    session = Session(params=params, start_dir=start_dir)
    token = secrets.token_urlsafe(18)
    server = None
    for candidate in range(port, port + 30):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", candidate), _handler(session, token))
            break
        except OSError:
            continue
    if server is None:
        raise SystemExit(f"No free port between {port} and {port + 29}.")
    url = f"http://127.0.0.1:{server.server_address[1]}/?token={token}"
    if movie:
        if not os.path.exists(movie):
            raise SystemExit(f"No such file or folder: {movie}")
        session.open_movie(movie)
    print("EdgeTrack is running. Open this link in your browser:\n")
    print("  " + url + "\n")
    print("On a remote machine, forward the port first (VS Code does this for you),")
    print("then open the same link on your own computer. Press Ctrl+C here to stop.", flush=True)
    if open_browser and (os.environ.get("DISPLAY") or os.name == "nt" or os.uname().sysname == "Darwin"):
        try:
            import webbrowser

            webbrowser.open(url)
        except Exception:
            pass
    def stop(*_):  # "kill" should tidy up exactly like Ctrl+C
        raise KeyboardInterrupt

    try:
        signal.signal(signal.SIGTERM, stop)
    except ValueError:  # not in the main thread (e.g. started from a notebook)
        pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
        if session.tmp:
            shutil.rmtree(session.tmp, ignore_errors=True)
    return 0
