"""Command line: ``python -m edgetrack <command>``.

run    analyse a movie and write tables + the interactive viewer
app    start the local app (open, tune and save from the browser)
demo   make the synthetic AFM demo movie and analyse it
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

from .pipeline import Params, analyze


def _add_settings(ap):
    g = ap.add_argument_group("finding edges")
    g.add_argument("--sensitivity", type=float, default=1.0,
                   help="above 1 finds fainter edges, below 1 only strong ones (default 1)")
    g.add_argument("--sigma", type=float, default=None,
                   help="smoothing in pixels (default: chosen automatically from the noise)")
    g.add_argument("--min-length", type=float, default=12.0,
                   help="ignore edges shorter than this many pixels (default 12)")
    g = ap.add_argument_group("following edges")
    g.add_argument("--max-speed", type=float, default=6.0,
                   help="fastest motion to look for, pixels per frame (default 6)")
    g.add_argument("--lag", type=int, default=1,
                   help="measure speed across +/- this many frames; raise for slow edges (default 1)")
    g.add_argument("--min-lifetime", type=int, default=3,
                   help="ignore edges seen in fewer frames than this (default 3)")
    g = ap.add_argument_group("units (optional; speeds stay in px/frame without them)")
    g.add_argument("--pixel-size", type=float, help="size of one pixel, e.g. 0.5")
    g.add_argument("--unit", default="nm", help="length unit of --pixel-size (default nm)")
    g.add_argument("--frame-interval", type=float, help="time between frames, e.g. 0.1")
    g.add_argument("--time-unit", default="s", help="unit of --frame-interval (default s)")
    g = ap.add_argument_group("AFM extras (off by default)")
    g.add_argument("--level", choices=["none", "plane", "rows", "auto"], default="none",
                   help="levelling before detection")
    g.add_argument("--scan", choices=["none", "down", "up"], default="none",
                   help="slow-scan direction, to correct raster skew of moving edges")
    g.add_argument("--temporal-sigma", type=float, default=0.0,
                   help="average over neighbouring frames (frames)")


def _params(a):
    return Params(
        sensitivity=a.sensitivity, sigma=a.sigma, min_length=a.min_length,
        max_speed=a.max_speed, lag=a.lag, min_lifetime=a.min_lifetime,
        level=a.level, scan=a.scan, temporal_sigma=a.temporal_sigma,
        pixel_size=a.pixel_size, unit=a.unit,
        frame_interval=a.frame_interval, time_unit=a.time_unit,
    )


class _Progress:
    """One-line progress on a terminal; quiet when output is piped."""

    def __init__(self):
        self.tty = sys.stderr.isatty()
        self.last = ("", -1)

    def __call__(self, stage, frac):
        if not self.tty:
            return
        key = (stage, int(frac * 20))
        if key == self.last:
            return
        self.last = key
        bar = "#" * key[1] + "." * (20 - key[1])
        sys.stderr.write(f"\r{stage:<18} [{bar}]")
        sys.stderr.flush()

    def done(self):
        if self.tty:
            sys.stderr.write("\r" + " " * 44 + "\r")


def _parse_frames(text, n):
    """'10:200' or '10:200:2' -> slice."""
    if not text:
        return slice(None)
    parts = [int(p) if p else None for p in text.split(":")]
    if len(parts) == 1:
        return slice(parts[0], None)
    return slice(*parts[:3])


def _report(result, written):
    info, s = result.info, result.summary
    print(f"Tracked {info['n_edges']} edges in {info['n_frames']} frames "
          f"({info['width']} x {info['height']} px) in {info['seconds']} s.")
    if len(s):
        v = s["mean_abs_speed"].dropna()
        if len(v):
            unit = "px/frame"
            scale = 1.0
            p = result.params
            if p.pixel_size and p.frame_interval:
                unit, scale = f"{p.unit}/{p.time_unit}", p.pixel_size / p.frame_interval
            print(f"Typical edge speed: {v.median() * scale:.3g} {unit} "
                  f"(range {v.min() * scale:.3g} to {v.max() * scale:.3g}).")
    else:
        print("No edges were found. Try a higher --sensitivity (e.g. 2), a smaller "
              "--min-length, or --min-lifetime 1 for a very short movie.")
    p = result.params
    if info.get("lag_used", p.lag) != p.lag:
        print(f"Note: the movie is too short for --lag {p.lag}; used {info['lag_used']}.")
    print("Wrote:")
    for path in written:
        print("  " + path)
    viewer = [w for w in written if w.endswith("viewer.html")]
    if viewer:
        print(f"Open {viewer[0]} in a web browser to explore the edges.")


def cmd_run(a):
    from .io import load_video

    try:
        frames, info = load_video(a.movie)
    except (FileNotFoundError, ValueError):
        raise
    except Exception as exc:  # a damaged or unexpected file: say so plainly
        raise ValueError(f"Could not read {a.movie}: {exc or exc.__class__.__name__}")
    chosen = _parse_frames(a.frames, len(frames))
    step = chosen.step or 1
    if step < 1:
        raise ValueError("--frames: the step must be 1 or more.")
    frames = frames[chosen]
    if len(frames) < 2:
        raise ValueError("Need at least two frames after applying --frames.")
    p = _params(a)
    if p.frame_interval is None and info.get("fps") and a.use_fps:
        p.frame_interval, p.time_unit = 1.0 / info["fps"], "s"
    if p.frame_interval and step > 1:
        # the interval describes the recording; every step-th frame is used
        p.frame_interval *= step
        print(f"Using every {step}th frame: {p.frame_interval:g} {p.time_unit} between analysed frames.")
    if a.frames:
        print("Frame numbers in the results count the frames used, starting at 0.")
    prog = _Progress()
    result = analyze(frames, p, progress=prog)
    prog.done()
    result.info["source"] = info["source"]
    stem = os.path.splitext(info["source"])[0]
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.movie)), stem + "_edgetrack")
    written = result.save(out, points=not a.no_points, viewer=not a.no_viewer, name=info["source"])
    _report(result, written)
    return 0


def cmd_demo(a):
    from .io import save_mp4, save_tiff
    from .preprocess import to_display
    from .synth import Scene, to_uint

    os.makedirs(a.out, exist_ok=True)
    print("Rendering the synthetic AFM movie (about 15 s) ...")
    scene = Scene(n_frames=a.frames)
    frames, truth = scene.render(noise=a.noise, seed=a.seed, raster=a.raster,
                                 line_noise=0.15 if a.afm_artefacts else 0.0,
                                 line_drift=0.02 if a.afm_artefacts else 0.0,
                                 scars=2.0 if a.afm_artefacts else 0.0,
                                 tilt=(0.004, 0.006) if a.afm_artefacts else (0.0, 0.0))
    u16, _ = to_uint(frames, 16)
    movie = os.path.join(a.out, "afm_demo.tif")
    save_tiff(movie, u16)
    np.savez_compressed(os.path.join(a.out, "afm_demo_truth.npz"), speed=truth.astype(np.float16))
    try:
        save_mp4(os.path.join(a.out, "afm_demo_preview.mp4"), to_display(frames)[0])
    except Exception as exc:  # a preview only; never fail the demo for it
        print(f"(skipped the mp4 preview: {exc})")
    p = Params(level="rows" if a.afm_artefacts else "none", scan="down" if a.raster else "none")
    prog = _Progress()
    result = analyze(u16, p, progress=prog)
    prog.done()
    result.info["source"] = "afm_demo.tif"
    written = result.save(os.path.join(a.out, "afm_demo_edgetrack"), name="afm_demo.tif")
    print(f"Demo movie: {movie}")
    _report(result, written)
    return 0


def cmd_app(a):
    from .app import serve

    return serve(movie=a.movie, port=a.port, open_browser=not a.no_browser, params=_params(a))


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="python -m edgetrack",
        description="Find, follow and measure moving step edges in greyscale movies.",
    )
    sub = ap.add_subparsers(dest="cmd", metavar="command")

    r = sub.add_parser("run", help="analyse a movie; writes CSV tables and viewer.html")
    r.add_argument("movie", help="TIFF stack, video file, .npy/.npz, or a folder of images")
    r.add_argument("-o", "--out", help="output folder (default: <movie>_edgetrack next to the movie)")
    r.add_argument("--frames", help="use only frames start:stop[:step], e.g. 0:200 "
                                    "(with a step, --frame-interval still means the recording's own interval)")
    r.add_argument("--use-fps", action="store_true",
                   help="take the frame interval from the video file's frame rate")
    r.add_argument("--no-points", action="store_true", help="skip the large per-point table")
    r.add_argument("--no-viewer", action="store_true", help="skip viewer.html")
    _add_settings(r)
    r.set_defaults(fn=cmd_run)

    s = sub.add_parser("app", help="start the local app and explore in the browser")
    s.add_argument("movie", nargs="?", help="movie to open straight away (optional)")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--no-browser", action="store_true", help="do not try to open a browser window")
    _add_settings(s)
    s.set_defaults(fn=cmd_app)

    d = sub.add_parser("demo", help="make the synthetic AFM demo movie and analyse it")
    d.add_argument("-o", "--out", default="demo", help="output folder (default: demo)")
    d.add_argument("--frames", type=int, default=150)
    d.add_argument("--noise", type=float, default=0.20,
                   help="white noise, in units of one step height (default 0.2)")
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--afm-artefacts", action="store_true",
                   help="add scan-line offsets, scars and tilt (analysed with --level rows)")
    d.add_argument("--raster", action="store_true",
                   help="imitate line-by-line acquisition (analysed with --scan down)")
    d.set_defaults(fn=cmd_demo)

    a = ap.parse_args(argv)
    if not getattr(a, "fn", None):
        ap.print_help()
        return 2
    t0 = time.time()
    try:
        return a.fn(a)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        if os.environ.get("EDGETRACK_TIMING"):
            print(f"[{time.time() - t0:.1f} s]", file=sys.stderr)
