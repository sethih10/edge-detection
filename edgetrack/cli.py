"""Command line: ``python -m edgetrack <command>``.

look   the first look at a movie: image type, frames to use, recommended settings
run    measure a movie and write the tables, settings, methods text and the one-file page
app    start the local app (open, tune and save from the browser)
demo   make the synthetic AFM demo movie and measure it

Every setting left out follows the recommendation of the first look.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

from .pipeline import Params, SettingError, analyze

_LEVEL = {"none": "off", "plane": "tilt", "rows": "lines"}


def _pair(text):
    parts = [p for p in text.replace(",", " ").replace("-", " ").split() if p]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("give two frame numbers, e.g. 60,360")
    return [int(p) for p in parts]


def _box(text):
    parts = [p for p in text.replace(",", " ").split() if p]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("give x,y,width,height in px, e.g. 0,0,256,256")
    return [int(float(p)) for p in parts]


def _add_settings(ap):
    """Settings of section 4 of the plan; all default to None = recommended."""
    g = ap.add_argument_group("image type and frames (default: as recommended by the first look)")
    g.add_argument("--kind", choices=["auto", "height", "lines", "domains"], default=None,
                   help="height: terraces differ in brightness; lines: steps are thin bright or dark lines "
                        "(deflection, amplitude); domains: black and white")
    g.add_argument("--first", type=int, help="first frame to use (numbered from 0)")
    g.add_argument("--last", type=int, help="last frame to use (included)")
    g.add_argument("--step", type=int, help="use every n-th frame")
    g.add_argument("--skip", help="frames to leave out, e.g. '212, 388-390'")
    g.add_argument("--crop", type=_box, metavar="X,Y,W,H", help="analyse only this box (px)")
    g.add_argument("--settings", metavar="FILE", help="start from a settings.json written before")
    g = ap.add_argument_group("cleaning")
    g.add_argument("--level", choices=["off", "tilt", "lines", "auto", "none", "plane", "rows"],
                   help="height images: take out tilt or scan-line offsets")
    g.add_argument("--background", choices=["on", "off"], help="line images: even out the background")
    g.add_argument("--temporal-sigma", type=float, help="average over this many frames (1 = off)")
    g.add_argument("--hold-still", choices=["off", "automatic"], help="take out the movement of the whole picture")
    g.add_argument("--threshold", type=float, help="black and white: grey level between the two levels")
    g.add_argument("--vote", type=int, help="black and white: remove flicker by a majority over n frames")
    g.add_argument("--min-area", type=int, help="black and white: remove specks smaller than this (px)")
    g = ap.add_argument_group("finding edges")
    g.add_argument("--polarity", choices=["bright", "dark", "both"], help="line images: which lines are steps")
    g.add_argument("--domain", choices=["dark", "bright"], help="black and white: which level is the domain")
    g.add_argument("--sensitivity", type=float, help="above 1 finds fainter edges, below 1 only strong ones")
    g.add_argument("--sigma", type=float, help="smoothing in px")
    g.add_argument("--min-length", type=float, help="ignore edges shorter than this (px)")
    g.add_argument("--gap", type=float, help="join breaks in an edge up to this size (px)")
    g.add_argument("--bands", choices=["on", "off"], help="line images: follow the two rims of a wide band")
    g.add_argument("--scan-sign", type=int, choices=[1, -1],
                   help="line images: 1 = higher on the right of a bright line, -1 = on the left")
    g = ap.add_argument_group("following and measuring")
    g.add_argument("--max-speed", type=float, help="farthest move per frame to look for (px)")
    g.add_argument("--lag", "--window", dest="lag", type=int, help="measure the speed at a point over +/- n frames")
    g.add_argument("--min-lifetime", type=int, help="ignore edges seen in fewer frames than this")
    g.add_argument("--between", type=_pair, metavar="A,B", help="fit the speed of steps between frames A and B")
    g.add_argument("--step-height", type=float, help="height of one step in nm (default 0.304, calcite)")
    g.add_argument("--scan", choices=["none", "down", "up"], default="none",
                   help="height images: slow-scan direction, to correct raster skew of fast edges")
    g = ap.add_argument_group("units (optional; results stay in px and frames without them)")
    g.add_argument("--pixel-size", type=float, help="size of one pixel, e.g. 0.5")
    g.add_argument("--unit", default="nm", help="length unit of --pixel-size (default nm)")
    g.add_argument("--frame-interval", type=float, help="time between two recorded frames, e.g. 0.1")
    g.add_argument("--time-unit", default="s", help="unit of --frame-interval (default s)")


def _params(a):
    base = Params.load(a.settings) if getattr(a, "settings", None) else Params()
    onoff = {"on": True, "off": False, None: None}
    given = dict(
        kind=None if a.kind == "auto" else a.kind, first=a.first, last=a.last, step=a.step, skip=a.skip,
        level=_LEVEL.get(a.level, a.level), background=onoff[a.background], temporal_sigma=a.temporal_sigma,
        hold_still=a.hold_still, threshold=a.threshold, vote=a.vote, min_area=a.min_area, polarity=a.polarity,
        domain=a.domain, sensitivity=a.sensitivity, sigma=a.sigma, min_length=a.min_length, gap=a.gap,
        bands=onoff[a.bands], scan_sign=a.scan_sign, max_speed=a.max_speed, lag=a.lag, min_lifetime=a.min_lifetime,
        between=a.between, step_height=a.step_height)
    if a.crop:
        given.update(crop="box", crop_box=a.crop)
    p = base.changed_by({k: v for k, v in given.items() if v is not None})
    return p.changed_by(dict(scan=a.scan, pixel_size=a.pixel_size if a.pixel_size is not None else p.pixel_size,
                             unit=a.unit, frame_interval=a.frame_interval if a.frame_interval is not None
                             else p.frame_interval, time_unit=a.time_unit))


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
        sys.stderr.write(f"\r{stage[:30]:<30} [{bar}]")
        sys.stderr.flush()

    def done(self):
        if self.tty:
            sys.stderr.write("\r" + " " * 56 + "\r")


def _parse_frames(text):
    """'10:200' or '10:200:2' -> slice."""
    if not text:
        return slice(None)
    parts = [int(p) if p else None for p in text.split(":")]
    if len(parts) == 1:
        return slice(parts[0], None)
    return slice(*parts[:3])


def _load(path):
    from .io import load_video

    try:
        return load_video(path)
    except (FileNotFoundError, ValueError):
        raise
    except Exception as exc:  # a damaged or unexpected file: say so plainly
        raise ValueError(f"Could not read {path}: {exc or exc.__class__.__name__}")


def _report(result, written):
    info = result.info
    print(f"{result.kind}: {info['n_frames']} frames ({info['width']} x {info['height']} px) "
          f"measured in {info['seconds']} s.")
    print(result.overview()["sentence"])
    if result.kind != "domains" and result.floor.get("value") is not None:
        v, unit = result.speed_text(result.floor["value"])
        print(f"Speeds below {v} {unit} cannot be told from zero in this movie.")
    if result.changed:
        print("Changed from the recommendation: " + ", ".join(result.changed))
    for n in result.notes:
        print(("Note: " if n["level"] == "info" else "Warning: ") + n["text"])
    print("Wrote:")
    for path in written:
        print("  " + path)
    page = [w for w in written if w.endswith(".html")]
    if page:
        print(f"Open {page[0]} in a web browser to explore the result.")


def cmd_look(a):
    from .look import first_look

    frames, info = _load(a.movie)
    prog = _Progress()
    lk = first_look(frames, info.get("fps"), progress=prog, kind=None if a.kind in (None, "auto") else a.kind)
    prog.done()
    T, H, W = frames.shape
    print(f"{info['source']}: {W} x {H} px, {T} frames" + (f", {info['fps']:g} frames per second stored" if info.get("fps") else ""))
    print(f"Image type: {lk.kind}" + (f" (recommendations for {lk.for_kind})" if lk.for_kind != lk.kind else ""))
    print()
    for s in lk.sentences + lk.more:
        print("  " + s)
    print(f"\nFrames to use: {lk.first} to {lk.last}" + (f", without {lk.skip}" if lk.skip else "") + f". {lk.frames_why}")
    if lk.facts:
        print("\nWhat was measured:")
        for f in lk.facts:
            print(f"  {f['label']:<36} {f['text']} {f['unit']}".rstrip())
    print("\nRecommended settings:")
    for name, r in lk.recommended.items():
        v = r["value"]
        print(f"  {name:<15} {str(v):<12} {r['why']}")
    print(f"\n({lk.seconds:.1f} s)")
    return 0


def cmd_run(a):
    frames, info = _load(a.movie)
    chosen = _parse_frames(a.frames)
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
        print("Frame numbers in the results count the frames kept by --frames, starting at 0.")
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

    import numpy as np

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
    p = Params(kind="height", level="lines" if a.afm_artefacts else None, scan="down" if a.raster else "none")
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
        description="Find, follow and measure moving step edges in AFM movies. Every setting that is not "
                    "given follows the recommendation of the first look (see: python -m edgetrack look MOVIE).",
    )
    sub = ap.add_subparsers(dest="cmd", metavar="command")

    lk = sub.add_parser("look", help="the first look: image type, frames to use, recommended settings")
    lk.add_argument("movie", help="TIFF stack, video file, .npy/.npz, or a folder of images")
    lk.add_argument("--kind", choices=["auto", "height", "lines", "domains"], default=None,
                    help="give the recommendations for this image type instead of the recognised one")
    lk.set_defaults(fn=cmd_look)

    r = sub.add_parser("run", help="measure a movie; writes CSV tables, settings, methods text and a page")
    r.add_argument("movie", help="TIFF stack, video file, .npy/.npz, or a folder of images")
    r.add_argument("-o", "--out", help="output folder (default: <movie>_edgetrack next to the movie)")
    r.add_argument("--frames", help="keep only frames start:stop[:step] of the file before anything else, e.g. 0:200 "
                                    "(prefer --first/--last/--step, which keep the frame numbers of the file)")
    r.add_argument("--use-fps", action="store_true",
                   help="take the frame interval from the video file's frame rate (usually the playback speed!)")
    r.add_argument("--no-points", action="store_true", help="skip the large table with one row per edge point")
    r.add_argument("--no-viewer", action="store_true", help="skip the one-file page")
    _add_settings(r)
    r.set_defaults(fn=cmd_run)

    s = sub.add_parser("app", help="start the local app and explore in the browser")
    s.add_argument("movie", nargs="?", help="movie to open straight away (optional)")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--no-browser", action="store_true", help="do not try to open a browser window")
    _add_settings(s)
    s.set_defaults(fn=cmd_app)

    d = sub.add_parser("demo", help="make the synthetic AFM demo movie and measure it")
    d.add_argument("-o", "--out", default="demo", help="output folder (default: demo)")
    d.add_argument("--frames", type=int, default=150)
    d.add_argument("--noise", type=float, default=0.20,
                   help="white noise, in units of one step height (default 0.2)")
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--afm-artefacts", action="store_true",
                   help="add scan-line offsets, scars and tilt (analysed with --level lines)")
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
    except SettingError as exc:
        print(f"Error in setting {exc.setting}: {exc}" if exc.setting else f"Error: {exc}", file=sys.stderr)
        return 1
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        if os.environ.get("EDGETRACK_TIMING"):
            print(f"[{time.time() - t0:.1f} s]", file=sys.stderr)
