"""The local app: a small web server around the analysis.

Start it with ``python -m edgetrack app`` and open the printed link.  The page
lets you open a movie, change the settings, re-run and save, all from the
browser.  The server only listens on this computer (127.0.0.1) and every
request must carry the secret token from the link, so other users of a shared
machine cannot use it.
"""

from __future__ import annotations

import hmac
import json
import math
import os
import re
import secrets
import shutil
import signal
import tempfile
import threading
import traceback
from dataclasses import fields
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .pipeline import Params, analyze
from .viewer import build_payload, render_page

MOVIE_EXT = {".tif", ".tiff", ".npy", ".npz", ".mp4", ".avi", ".mov", ".mkv", ".gif", ".webm"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
MAX_UPLOAD = 4 * 1024**3
_TUNABLE = ("sensitivity", "sigma", "min_length", "max_speed", "lag", "min_lifetime", "level", "scan")
_LIMITS = {
    "sensitivity": (0.05, 20.0), "sigma": (0.5, 10.0), "min_length": (2.0, 2000.0),
    "max_speed": (0.5, 200.0), "lag": (1, 50), "min_lifetime": (1, 1000),
}


def _human(n):
    for unit in ("B", "kB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit in ("B", "kB") else f"{n:.1f} {unit}"
        n /= 1024.0


class Session:
    """Everything the single-user app keeps in memory."""

    def __init__(self, params=None, start_dir=None):
        self.lock = threading.Lock()
        self.params = params or Params()
        self.start_dir = os.path.abspath(start_dir or os.getcwd())
        self.frames = None
        self.name = None
        self.save_dir = None
        self.result = None
        self.payload = None  # JSON bytes for the viewer
        self.busy = False
        self.stage = ""
        self.fraction = 0.0
        self.error = None
        self.tmp = None
        self.upload_lock = threading.Lock()

    # -- progress ------------------------------------------------------- #
    def _say(self, stage, frac):
        self.stage, self.fraction = stage, float(frac)

    def status(self):
        return dict(
            busy=self.busy, stage=self.stage, fraction=self.fraction, error=self.error,
            has_result=self.payload is not None, save_dir=self.save_dir, name=self.name,
        )

    # -- jobs ----------------------------------------------------------- #
    def launch(self, job):
        """Run ``job()`` in the background; False if something is running."""
        with self.lock:
            if self.busy:
                return False
            self.busy, self.error = True, None
            self.stage, self.fraction = "Starting", 0.0

        def work():
            try:
                job()
            except Exception as exc:  # shown to the user in the page
                traceback.print_exc()
                self.error = str(exc) or exc.__class__.__name__
            finally:
                self.busy = False

        threading.Thread(target=work, daemon=True).start()
        return True

    def _analyze(self):
        result = analyze(self.frames, self.params, progress=self._say)
        result.info["source"] = self.name
        self._say("Preparing the view", 1.0)
        payload = build_payload(result, name=self.name)
        self.result = result
        self.payload = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()

    def open_movie(self, path, name=None, save_dir=None):
        from .io import load_video

        path = os.path.abspath(os.path.expanduser(path))

        def job():
            self._say("Reading the movie", 0.0)
            frames, info = load_video(path)
            self.frames, self.name = frames, name or info["source"]
            stem = os.path.splitext(self.name)[0]
            if save_dir:
                base = save_dir
            else:
                base = os.path.dirname(path.rstrip(os.sep))
            self.save_dir = os.path.join(base, stem + "_edgetrack")
            self.result = self.payload = None
            self._analyze()

        return self.launch(job)

    def open_demo(self):
        from .synth import Scene, to_uint

        def job():
            self._say("Rendering the demo movie", 0.0)
            frames, _ = Scene(n_frames=120).render(with_truth=False)
            self.frames, self.name = to_uint(frames, 16)[0], "afm_demo"
            self.save_dir = os.path.join(self.start_dir, "afm_demo_edgetrack")
            self.result = self.payload = None
            self._analyze()

        return self.launch(job)

    def rerun(self, settings):
        if self.frames is None:
            raise ValueError("Open a movie first.")
        p = Params(**{f.name: getattr(self.params, f.name) for f in fields(Params)})
        for key in _TUNABLE:
            if key not in settings:
                continue
            val = settings[key]
            if key == "sigma" and val is None:
                p.sigma = None  # choose automatically
                continue
            if key in _LIMITS:
                lo, hi = _LIMITS[key]
                val = type(lo)(val)
                if not (lo <= val <= hi):
                    raise ValueError(f"{key} must be between {lo} and {hi}")
            setattr(p, key, val)
        p.validate()

        def job():  # the new settings only take effect if the run really starts
            self.params = p
            self._analyze()

        return self.launch(job)

    def save(self, folder, units):
        if self.result is None:
            raise ValueError("There is no result to save yet.")
        folder = os.path.expanduser(folder or self.save_dir)
        if not os.path.isabs(folder):  # a bare name goes next to the movie
            folder = os.path.join(os.path.dirname(self.save_dir or self.start_dir), folder)
        folder = os.path.abspath(folder)
        p = self.result.params
        units = units or {}

        def positive(value):
            if value in (None, "", 0):
                return None
            value = float(value)
            if not (value > 0 and math.isfinite(value)):
                raise ValueError("The pixel size and the frame interval must be positive numbers.")
            return value

        px, dt = positive(units.get("px")), positive(units.get("dt"))
        lu = units.get("lu") if isinstance(units.get("lu"), str) else p.unit
        tu = units.get("tu") if isinstance(units.get("tu"), str) else p.time_unit
        p.pixel_size, p.frame_interval, p.unit, p.time_unit = px, dt, lu[:8], tu[:8]
        p.validate()
        files = self.result.save(folder, name=self.name)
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


def _handler(session, token):
    class Handler(BaseHTTPRequestHandler):
        server_version = "edgetrack"

        def log_message(self, *args):  # keep the terminal quiet
            pass

        # -- plumbing --------------------------------------------------- #
        def _send(self, code, body, ctype="application/json"):
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode()
            elif isinstance(body, str):
                body = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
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
            return json.loads(self.rfile.read(n) or b"{}")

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
                self._send(400, dict(error=str(exc)))
            except BrokenPipeError:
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
                page = render_page(None, app=dict(token=token, start_dir=session.start_dir))
                self._send(200, page, "text/html; charset=utf-8")
                return
            if not self._allowed(q):
                self._send(403, dict(error="Missing or wrong token"))
                return

            def go():
                if url.path == "/api/progress":
                    self._send(200, session.status())
                elif url.path == "/api/result":
                    if session.payload is None:
                        raise ValueError("No result yet")
                    self._send(200, session.payload)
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
                    raise ValueError("Still busy with the previous step. Try again in a moment.")
                self._send(200, dict(ok=True))

            def go():
                if url.path == "/api/open":
                    path = self._json().get("path") or ""
                    if not os.path.exists(os.path.expanduser(path)):
                        raise FileNotFoundError(f"No such file or folder: {path}")
                    started(session.open_movie(path))
                elif url.path == "/api/demo":
                    started(session.open_demo())
                elif url.path == "/api/analyze":
                    started(session.rerun(self._json().get("settings") or {}))
                elif url.path == "/api/save":
                    body = self._json()
                    self._send(200, session.save(body.get("dir"), body.get("units")))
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
                raise ValueError("Unsupported file type. Use a TIFF stack, a video file or .npy/.npz.")
            # one upload at a time, and none while an analysis is running
            if session.busy or not session.upload_lock.acquire(blocking=False):
                self._discard(n)
                raise ValueError("Still busy with the previous step. Try again in a moment.")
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
                if not session.open_movie(dest, name=name, save_dir=session.start_dir):
                    raise ValueError("Still busy with the previous step. Try again in a moment.")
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
    print("then open the same link on your own computer. Press Ctrl+C here to stop.")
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
