"""Tests for edgetrack. Run with:  python -m pytest tests -q"""

import glob
import json
import os
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from edgetrack import Params, analyze, load_video
from edgetrack.detect import DetectParams, auto_thresholds, detect_edges, gradient
from edgetrack.evaluate import score
from edgetrack.preprocess import level_frames, line_noise_ratio
from edgetrack.synth import Scene, to_uint
from edgetrack.track import match


# ------------------------------------------------------------------ helpers
def _detect(img, sigma=1.5, **kw):
    p = DetectParams(sigma=sigma, **kw)
    p.low, p.high, _ = auto_thresholds([gradient(img, sigma)[2]])
    return detect_edges(img, p)


def _step_image(x0, h=64, w=96, blur=1.0, noise=0.0, seed=0):
    from scipy.special import erfc

    x = np.arange(w)[None, :].repeat(h, 0).astype(float)
    img = 0.5 * erfc((x - x0) / (np.sqrt(2) * blur))  # bright on the left
    if noise:
        img = img + np.random.default_rng(seed).normal(0, noise, img.shape)
    return img.astype(np.float32)


def _disc(cx, cy, r, h=96, w=96, sign=1.0, blur=1.0):
    from scipy.special import erfc

    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    return (sign * 0.5 * erfc((np.hypot(xx - cx, yy - cy) - r) / (np.sqrt(2) * blur))).astype(np.float32)


@pytest.fixture(scope="module")
def demo():
    """A short version of the demo scene with its ground truth."""
    scene = Scene(n_frames=50)
    frames, truth = scene.render(noise=0.2, seed=5)
    return scene, frames, truth, analyze(frames, Params())


# ------------------------------------------------------------------ detection
@pytest.mark.parametrize("x0", [40.0, 40.25, 40.5, 40.8])
def test_straight_step_is_located_to_subpixel(x0):
    fe = _detect(_step_image(x0))
    assert fe.n_segments == 1 and not fe.closed[0]
    inner = fe.xy[5:-5]
    assert abs(inner[:, 0].mean() - x0) < 0.05
    assert inner[:, 0].std() < 0.02


def test_noisy_step_stays_one_edge():
    fe = _detect(_step_image(40.3, noise=0.15, seed=1))
    assert fe.n_segments == 1
    assert abs(fe.xy[5:-5, 0].mean() - 40.3) < 0.15
    assert fe.lengths()[0] > 55


def test_normal_points_from_bright_to_dark():
    fe = _detect(_step_image(40.0))  # bright on the left, so downhill is +x
    assert fe.normal[:, 0].mean() > 0.99
    fe = _detect(_step_image(40.0)[:, ::-1].copy())
    assert fe.normal[:, 0].mean() < -0.99


def test_contrast_and_width_of_a_step():
    fe = _detect(_step_image(40.0, blur=2.0))
    assert abs(np.median(fe.contrast) - 1.0) < 0.05
    assert abs(np.nanmedian(fe.width) - 2.0) < 0.25


def test_island_and_pit_are_closed_with_opposite_orientation():
    from edgetrack.measure import _signed_area

    isl = _detect(_disc(48, 48, 20))
    pit = _detect(_disc(48, 48, 20, sign=-1.0))
    for fe in (isl, pit):
        assert fe.n_segments == 1 and fe.closed[0]
        r = np.hypot(fe.xy[:, 0] - 48, fe.xy[:, 1] - 48)
        assert abs(r.mean() - 20) < 0.2
    assert _signed_area(isl.xy) < 0 < _signed_area(pit.xy)
    # downhill normal: outward for an island, inward for a pit
    out = (isl.xy - 48) / np.hypot(*(isl.xy - 48).T)[:, None]
    assert (isl.normal * out).sum(1).mean() > 0.98
    out = (pit.xy - 48) / np.hypot(*(pit.xy - 48).T)[:, None]
    assert (pit.normal * out).sum(1).mean() < -0.98


def test_points_are_evenly_spaced():
    fe = _detect(_disc(48, 48, 25))
    d = np.hypot(*np.diff(fe.xy, axis=0).T)
    assert abs(d.mean() - 1.0) < 0.05 and d.std() < 0.05


def test_blank_and_noise_only_frames_give_no_edges():
    flat = np.zeros((64, 64), np.float32)
    assert _detect(flat).n_points == 0
    noise = np.random.default_rng(0).normal(0, 1, (128, 128)).astype(np.float32)
    fe = _detect(noise)
    assert fe.n_points < 80  # a few stray ridges at most


# ------------------------------------------------------------------ matching
@pytest.mark.parametrize("shift", [0.3, 1.0, 2.6, -1.7])
def test_match_measures_a_known_shift(shift):
    a = _detect(_step_image(40.0))
    b = _detect(_step_image(40.0 + shift))
    disp, idx = match(a, b, radius=6.0)
    ok = np.isfinite(disp)
    assert ok.mean() > 0.9
    assert abs(np.median(disp[ok]) - shift) < 0.05
    assert (idx[ok] >= 0).all()


def test_match_ignores_edges_of_opposite_polarity():
    a = _detect(_step_image(40.0))
    b = _detect(_step_image(43.0)[:, ::-1].copy())  # dark on the left, edge near x = 52
    disp, _ = match(a, b, radius=30.0)
    assert not np.isfinite(disp).any()


def test_growing_disc_speed():
    frames = np.stack([_disc(48, 48, 15 + 0.4 * t) for t in range(12)])
    r = analyze(frames, Params(min_lifetime=2))
    assert r.n_edges == 1
    row = r.summary.iloc[0]
    assert row["kind"] == "island"
    assert abs(row["mean_speed_px_per_frame"] - 0.4) < 0.02
    assert abs(row["mean_uniform_speed"] - 0.4) < 0.02
    assert row["mean_drift_speed"] < 0.03
    filling = np.stack([_disc(48, 48, 25 - 0.5 * t, sign=-1.0) for t in range(12)])
    r = analyze(filling, Params(min_lifetime=2))
    assert r.summary.iloc[0]["kind"] == "pit"
    assert abs(r.summary.iloc[0]["mean_speed_px_per_frame"] - 0.5) < 0.02  # bright side advances


def test_rigid_drift_is_recovered_for_a_closed_shape():
    frames = np.stack([_disc(30 + 0.6 * t, 40 + 0.3 * t, 14) for t in range(20)])
    r = analyze(frames, Params())
    row = r.summary.iloc[0]
    assert abs(row["mean_speed_px_per_frame"]) < 0.03  # no net growth
    assert abs(row["mean_drift_speed"] - np.hypot(0.6, 0.3)) < 0.03
    heading = r.per_frame["drift_heading_deg"].median()
    assert abs(heading - (np.degrees(np.arctan2(-0.3, 0.6)) % 360)) < 4


def test_sign_convention_for_a_retreating_step():
    frames = np.stack([_step_image(50.0 - 0.7 * t) for t in range(12)])
    r = analyze(frames, Params())
    assert r.n_edges == 1
    assert abs(r.summary.iloc[0]["mean_speed_px_per_frame"] + 0.7) < 0.02
    assert abs(r.per_frame["heading_deg"].median() - 180) < 2  # moving left


# ------------------------------------------------------------------ whole pipeline
def test_demo_scene_matches_ground_truth(demo):
    scene, frames, truth, r = demo
    s = score(r, truth)
    assert s["n"] > 40000
    assert abs(s["bias"]) < 0.01
    assert s["rmse"] < 0.2
    assert s["corr"] > 0.75


def test_demo_scene_edge_inventory(demo):
    _, _, _, r = demo
    kinds = r.summary["kind"].value_counts().to_dict()
    # 3 steps, growing island, pair of islands, triangle (closed outlines) and a pit
    assert kinds.get("step", 0) == 3
    assert kinds.get("island", 0) == 4
    assert kinds.get("pit", 0) == 1
    assert (r.summary["frames_seen"] >= 3).all()
    steps = r.summary[r.summary["kind"] == "step"].sort_values("mean_speed_px_per_frame")
    assert np.allclose(steps["mean_speed_px_per_frame"], [0.15, 0.30, 0.62], atol=0.03)
    assert np.allclose(steps["mean_contrast"], 1.0, atol=0.08)


def test_events_merge_birth_and_vanish():
    scene = Scene(n_frames=150, objects=("pair", "pit", "nucleus"))
    frames, _ = scene.render(noise=0.15, seed=2, with_truth=False)
    r = analyze(frames, Params())
    s = r.summary
    assert s["ended"].str.startswith("merged into").sum() == 1  # the two islands coalesce
    assert (s["ended"] == "vanished").sum() == 1  # the pit fills in
    assert (s["began"] == "appeared").sum() >= 1  # the island that nucleates late
    born = s[s["began"] == "appeared"].iloc[0]
    assert 52 < born["first_frame"] < 75
    assert len(s) == 4


def test_step_bunching_keeps_identities_tidy():
    scene = Scene(n_frames=150, objects=("steps",))
    frames, _ = scene.render(noise=0.2, seed=1, with_truth=False)
    r = analyze(frames, Params())
    assert 3 <= r.n_edges <= 5  # three steps, plus at most a couple of pieces of the bunch
    assert r.summary["ended"].str.startswith("merged into").sum() >= 1
    assert r.summary["mean_contrast"].max() > 1.6  # the bunch is a double step


def test_identity_is_stable_for_a_lone_step_in_noise():
    frames = np.stack([_step_image(20 + 0.5 * t, noise=0.25, seed=t) for t in range(40)])
    r = analyze(frames, Params())
    assert r.n_edges == 1
    assert r.summary.iloc[0]["frames_seen"] == 40
    assert abs(r.summary.iloc[0]["mean_speed_px_per_frame"] - 0.5) < 0.02


def test_dropout_frames_are_bridged():
    frames = np.stack([_step_image(20 + 0.5 * t) for t in range(30)])
    frames[14] = 0.5  # the edge is missing from one frame
    r = analyze(frames, Params())
    assert r.n_edges == 1
    assert r.summary.iloc[0]["frames_seen"] == 29


def test_lag_reduces_noise_for_slow_edges():
    frames = np.stack([_step_image(30 + 0.05 * t, noise=0.25, seed=100 + t) for t in range(60)])
    sd = []
    for lag in (1, 5):
        r = analyze(frames, Params(lag=lag))
        g = r.per_frame
        assert abs(g["speed_px_per_frame"].mean() - 0.05) < 0.01
        sd.append(g["speed_px_per_frame"].std())
    assert sd[1] < 0.6 * sd[0]


def test_faster_motion_needs_a_larger_search(demo):
    scene = Scene(n_frames=20, speed_scale=6, objects=("island", "pit", "triangle"))
    frames, truth = scene.render(noise=0.1, seed=4)
    good = score(analyze(frames, Params(max_speed=12)), truth)
    assert good["rmse"] < 0.5 and abs(good["bias"]) < 0.05


def test_raster_scan_correction():
    """A step moving along the slow-scan axis looks faster when imaged line by line."""
    from scipy.special import erfc

    H, W, v = 64, 80, 3.0
    yy = np.mgrid[0:H, 0:W][0].astype(float)

    def frame(t):
        edge = 12.0 + v * (t + yy / H)  # true position when each line is acquired
        return (0.5 * erfc((yy - edge) / np.sqrt(2))).astype(np.float32)  # bright above

    frames = np.stack([frame(t) for t in range(8)])
    apparent = v / (1 - v / H)
    speeds = {}
    for scan in ("none", "down", "up"):
        r = analyze(frames, Params(scan=scan, sigma=1.5))
        assert r.n_edges == 1
        speeds[scan] = r.per_frame["speed_px_per_frame"].median()
    assert abs(speeds["none"] - apparent) < 0.02
    assert abs(speeds["down"] - v) < 0.02
    assert speeds["up"] > apparent


def test_smoothing_adapts_to_noise():
    from edgetrack.pipeline import choose_sigma

    scene = Scene(n_frames=20, objects=("island", "pit", "pair", "triangle", "nucleus"))
    quiet, _ = scene.render(noise=0.1, seed=1, with_truth=False)
    loud, truth = scene.render(noise=0.6, seed=1)
    assert choose_sigma(quiet[::5]) == 1.5
    assert choose_sigma(loud[::5]) >= 2.5
    auto = analyze(loud, Params())
    fixed = analyze(loud, Params(sigma=1.5))
    assert auto.info["sigma_used"] >= 2.5
    assert auto.n_edges <= 6 < fixed.n_edges  # too little smoothing shatters the edges
    assert score(auto, truth)["rmse"] < 0.5


def test_row_levelling_rescues_line_noise():
    scene = Scene(n_frames=30, objects=("island", "pit", "pair", "triangle"))
    kw = dict(noise=0.2, seed=3, line_noise=0.15, line_drift=0.02, tilt=(0.004, 0.006))
    frames, truth = scene.render(**kw)
    assert line_noise_ratio(frames) > 3
    clean, _ = scene.render(noise=0.2, seed=3, with_truth=False)
    assert line_noise_ratio(clean) < 2
    lev, used = level_frames(frames, "auto")
    assert used == "rows"
    assert level_frames(clean, "auto")[1] == "plane"
    s = score(analyze(frames, Params(level="rows")), truth)
    assert s["rmse"] < 0.25 and abs(s["bias"]) < 0.02


def test_integer_input_and_tiny_movies():
    scene = Scene(n_frames=4, objects=("island",))
    frames, _ = scene.render(noise=0.1, with_truth=False)
    u8, _ = to_uint(frames, 8)
    r = analyze(u8, Params(min_lifetime=2))
    assert r.n_edges == 1
    with pytest.raises(ValueError):
        analyze(u8[:1], Params())
    with pytest.raises(ValueError):
        analyze(u8, Params(sigma=-1))


def test_empty_movie_gives_empty_tables(tmp_path):
    frames = np.random.default_rng(0).normal(0, 1, (6, 48, 48)).astype(np.float32) * 0
    r = analyze(frames, Params())
    assert r.n_edges == 0 and len(r.summary) == 0 and len(r.per_frame) == 0
    files = r.save(tmp_path / "out")
    assert all(os.path.exists(f) for f in files)


# ------------------------------------------------------------------ files
def test_save_writes_tables_units_and_viewer(tmp_path, demo):
    _, frames, _, _ = demo
    r = analyze(frames[:12], Params(pixel_size=0.5, unit="nm", frame_interval=0.1, time_unit="s"))
    files = r.save(tmp_path / "out", name="demo.tif")
    names = sorted(os.path.basename(f) for f in files)
    # version 2 file names (plan, section 4.5)
    assert names == ["demo_edgetrack.html", "families.csv", "methods.txt", "points.csv", "settings.json",
                     "steps.csv", "steps_per_frame.csv"]
    import pandas as pd

    pf = pd.read_csv(tmp_path / "out" / "steps_per_frame.csv")
    assert {"step", "frame", "time_s", "speed_px_per_frame", "speed_nm_per_s", "length_nm", "area_nm2"} <= set(pf.columns)
    ok = pf["speed_px_per_frame"].notna()
    assert np.allclose(pf.loc[ok, "speed_nm_per_s"], pf.loc[ok, "speed_px_per_frame"] * 5.0, rtol=1e-3)
    assert np.allclose(pf["time_s"], pf["frame"] * 0.1)
    pts = pd.read_csv(tmp_path / "out" / "points.csv")
    assert {"frame", "step", "x_px", "y_px", "x_nm", "speed_nm_per_s"} <= set(pts.columns)
    html = (tmp_path / "out" / "demo_edgetrack.html").read_text()
    assert html.startswith("<!DOCTYPE html>")
    assert "__EDGETRACK_DATA__" not in html and "/*__SCRIPT__*/" not in html and "/*__STYLE__*/" not in html
    data = html.split('<script id="edgetrack-data" type="application/json">')[1].split("</script>")[0]
    payload = json.loads(data)  # format 2 (api.md, section 4)
    assert len(payload["used_frames"]) == 12 and len(payload["images"]["data"]) == 12
    assert payload["settings"]["pixel_size"] == 0.5 and len(payload["steps"]) == r.n_edges
    settings = json.loads((tmp_path / "out" / "settings.json").read_text())
    assert settings["settings"]["pixel_size"] == 0.5


def test_viewer_point_packing_roundtrip(demo):
    import base64

    from edgetrack.viewer import build_payload

    _, _, _, r = demo
    for stride in (1, 3):
        pl = build_payload(r, stride=stride)
        m = pl["meta"]
        t = 10
        fr = pl["frames"][t]
        n = sum(s[2] for s in fr["segs"])
        raw = np.frombuffer(base64.b64decode(fr["pts"]), "<i2")
        assert len(raw) == 3 * n
        x, y = raw[:n] / m["coord_scale"], raw[n : 2 * n] / m["coord_scale"]
        fe = r.tracking.edges[t]
        seg0 = fr["segs"][0]
        full = fe.xy[fe.segment(np.nonzero(r.tracking.seg_track[t] == seg0[0])[0][0])]
        assert np.allclose(x[: seg0[2]], full[::stride][: seg0[2], 0], atol=0.6 / m["coord_scale"] + 1e-3) or stride > 1
        assert x.min() >= 0 and x.max() <= m["width"] and y.max() <= m["height"]
        nxt = np.frombuffer(base64.b64decode(fr["nxt"]), "<i4")
        n_next = sum(s[2] for s in pl["frames"][t + 1]["segs"])
        assert len(nxt) == n and nxt.max() < n_next and (nxt >= 0).mean() > 0.8


def test_load_video_formats(tmp_path):
    import cv2
    import tifffile

    scene = Scene(n_frames=6, objects=("island",))
    frames, _ = scene.render(noise=0.1, with_truth=False)
    u16, _ = to_uint(frames, 16)
    u8, _ = to_uint(frames, 8)
    tifffile.imwrite(tmp_path / "m.tif", u16)
    np.save(tmp_path / "m.npy", u16)
    np.savez(tmp_path / "m.npz", frames=u16)
    os.makedirs(tmp_path / "seq")
    for i, f in enumerate(u8):
        cv2.imwrite(str(tmp_path / "seq" / f"frame_{i:03d}.png"), f)
    for name in ("m.tif", "m.npy", "m.npz", "seq"):
        got, info = load_video(tmp_path / name)
        assert got.shape == u16.shape and got.dtype == np.float32
        assert info["source"] == name
    assert np.array_equal(load_video(tmp_path / "m.tif")[0], u16.astype(np.float32))
    rgb = np.repeat(u8[..., None], 3, axis=-1)
    tifffile.imwrite(tmp_path / "rgb.tif", rgb)
    assert load_video(tmp_path / "rgb.tif")[0].shape == u8.shape
    with pytest.raises(FileNotFoundError):
        load_video(tmp_path / "missing.tif")
    with pytest.raises(ValueError):
        load_video(tmp_path / "seq" / "frame_000.png")  # a single image is not a movie


def test_load_mp4(tmp_path):
    from edgetrack.io import save_mp4

    scene = Scene(n_frames=8, objects=("island", "pit"))
    frames, _ = scene.render(noise=0.1, with_truth=False)
    u8, _ = to_uint(frames, 8)
    path = str(tmp_path / "m.mp4")
    try:
        save_mp4(path, u8)
    except RuntimeError:
        pytest.skip("no mp4 writer in this OpenCV build")
    got, info = load_video(path)
    assert got.shape == u8.shape
    assert analyze(got, Params()).n_edges == 2


def test_cli_run(tmp_path):
    import tifffile

    from edgetrack.cli import main

    scene = Scene(n_frames=8, objects=("island", "pit"))
    frames, _ = scene.render(noise=0.1, with_truth=False)
    tifffile.imwrite(tmp_path / "movie.tif", to_uint(frames, 16)[0])
    assert main(["run", str(tmp_path / "movie.tif"), "--pixel-size", "2", "--frame-interval", "0.5"]) == 0
    out = tmp_path / "movie_edgetrack"
    assert (out / "movie_edgetrack.html").exists() and (out / "steps.csv").exists()
    assert main(["run", str(tmp_path / "nope.tif")]) == 1


# ------------------------------------------------------------------ robustness
def _staircase(T=6, h=96, w=192, pitch=30, speed=0.3, tilt=0.0, noise=0.1, seed=0):
    """A train of parallel steps (bright on the left of each) moving to the right."""
    from scipy.special import erfc

    rng = np.random.default_rng(seed)
    x = np.arange(w, dtype=float)[None, :].repeat(h, 0)
    out = []
    for t in range(T):
        img = tilt * x
        for x0 in np.arange(pitch / 2, w + pitch, pitch):
            img = img + 0.5 * erfc((x - (x0 + speed * t)) / np.sqrt(2))
        out.append(img + rng.normal(0, noise, img.shape))
    return np.array(out, np.float32)


@pytest.mark.parametrize("tilt,level", [(0.0, "none"), (0.05, "none"), (-0.05, "none"),
                                        (0.0, "plane"), (0.05, "rows"), (0.0, "auto")])
def test_step_train_survives_tilt_and_levelling(tilt, level):
    # a slope shared by the whole image is a tilt, not noise and not an edge
    r = analyze(_staircase(tilt=tilt), Params(level=level))
    assert r.n_edges == 6
    assert np.allclose(r.summary["mean_speed_px_per_frame"], 0.3, atol=0.05)


@pytest.mark.parametrize("scale", [1e-10, 1e6])
def test_result_does_not_depend_on_the_height_unit(scale):
    frames = np.stack([_step_image(30 + 0.2 * t, noise=0.05, seed=t) for t in range(12)])
    a = analyze(frames, Params(sigma=2.0)).summary.iloc[0]
    b = analyze(frames * np.float32(scale), Params(sigma=2.0)).summary.iloc[0]
    assert abs(a["mean_speed_px_per_frame"] - 0.2) < 0.01
    assert abs(a["mean_speed_px_per_frame"] - b["mean_speed_px_per_frame"]) < 1e-3
    assert abs(b["mean_contrast"] / a["mean_contrast"] / scale - 1) < 1e-3


def test_edge_returning_in_two_pieces_keeps_its_identity():
    rng = np.random.default_rng(3)
    h, w = 160, 128
    y = np.arange(h, dtype=float)
    # contrast of the step along its length: fades to nothing around the middle
    fade = np.clip(np.minimum((70 - y) / 30, 1), 0, 1) + np.clip(np.minimum((y - 90) / 30, 1), 0, 1)
    frames = []
    for t in range(34):
        img = _step_image(40 + 0.3 * t, h=h, w=w)
        if 15 <= t <= 22:
            img = 0.5 + (img - 0.5) * fade[:, None].astype(np.float32)
        frames.append(img + rng.normal(0, 0.1, img.shape).astype(np.float32))
    frames = np.array(frames)
    with_gap = frames.copy()
    with_gap[14] = 0.5 + rng.normal(0, 0.1, frames[14].shape)  # and one frame is lost
    for movie, seen in ((frames, 34), (with_gap, 33)):
        r = analyze(movie, Params())
        assert r.n_edges == 1
        row = r.summary.iloc[0]
        assert (row["first_frame"], row["last_frame"], row["frames_seen"]) == (0, 33, seen)
    assert r.per_frame["n_pieces"].max() == 2


def test_displacement_is_speed_integrated_over_time():
    frames = np.stack([_step_image(20 + 1.0 * t) for t in range(6)])
    r = analyze(frames, Params())
    d = r.per_frame["displacement_px"].to_numpy()
    assert d[0] == 0
    assert abs(d[-1] - 5.0) < 0.05
    assert abs(r.summary.iloc[0]["net_displacement_px"] - 5.0) < 0.05


def test_missing_values_do_not_hide_the_edges(tmp_path):
    frames = np.stack([_step_image(30 + 0.3 * t, noise=0.05, seed=t) for t in range(8)])
    for bad in (np.nan, np.inf, -np.inf):
        f = frames.copy()
        f[:, 10, 60] = bad
        r = analyze(f, Params())
        assert r.n_edges == 1
        r.save(tmp_path / "out", points=False)  # and the result can be saved
    np.save(tmp_path / "inf.npy", f)
    assert np.isfinite(load_video(tmp_path / "inf.npy")[0]).all()
    with pytest.raises(ValueError):
        analyze(np.full((4, 32, 32), np.nan), Params())


def test_numpy_numbers_as_settings_can_be_saved(tmp_path):
    frames = np.stack([_step_image(30 + 0.3 * t) for t in range(6)])
    r = analyze(frames, Params(lag=np.int64(1), sigma=np.float32(1.5), max_speed=np.float64(4)))
    written = r.save(tmp_path / "out", points=False)
    settings = json.loads((tmp_path / "out" / "settings.json").read_text())["settings"]
    assert settings["lag"] == 1 and settings["sigma"] == 1.5
    assert any(w.endswith("_edgetrack.html") for w in written)


def test_short_movies_fall_back_to_what_they_allow():
    frames = np.stack([_step_image(30 + 0.5 * t) for t in range(2)])
    r = analyze(frames, Params(lag=5))  # default min_lifetime is 3 frames
    assert r.n_edges == 1 and r.info["lag_used"] == 1
    assert abs(r.summary.iloc[0]["mean_speed_px_per_frame"] - 0.5) < 0.02
    # a lag longer than half the movie is shortened, not silently mixed with lag 1
    frames = np.stack([_step_image(30 + 0.05 * t, noise=0.25, seed=t) for t in range(40)])
    r = analyze(frames, Params(lag=30))
    assert r.info["lag_used"] == 19
    assert r.per_frame["speed_px_per_frame"].std() < 0.01


def test_pit_filling_in_is_a_positive_outline_speed():
    frames = np.stack([_disc(48, 48, 30 - 0.4 * t, sign=-1.0) for t in range(12)])
    row = analyze(frames, Params()).summary.iloc[0]
    assert row["kind"] == "pit"
    assert abs(row["mean_speed_px_per_frame"] - 0.4) < 0.03  # the bright side advances
    assert abs(row["mean_uniform_speed"] - 0.4) < 0.03


def test_units_never_overwrite_pixel_columns():
    from edgetrack.measure import add_units

    with pytest.raises(ValueError):
        Params(pixel_size=2.0, unit="px").validate()
    with pytest.raises(ValueError):
        Params(pixel_size=-1.0).validate()
    frames = np.stack([_step_image(30 + 0.3 * t) for t in range(6)])
    r = analyze(frames, Params())
    before = r.per_frame["length_px"].to_numpy()
    out = add_units(r.per_frame, pixel_size=2.0, unit="px", frame_interval=0.5, time_unit="frame")
    assert np.array_equal(out["length_px"].to_numpy(), before)


def test_automatic_smoothing_with_one_small_island_in_a_large_image():
    from edgetrack.pipeline import choose_sigma

    rng = np.random.default_rng(0)
    img = _disc(500, 500, 10, h=1024, w=1024) + rng.normal(0, 0.05, (1024, 1024)).astype(np.float32)
    assert choose_sigma([img]) == 1.5


def test_movie_name_cannot_break_out_of_the_page(tmp_path):
    from edgetrack.viewer import write_viewer

    frames = np.stack([_step_image(30 + 0.3 * t) for t in range(6)])
    r = analyze(frames, Params())
    name = "x</script><!--<script>alert(1)"
    html = open(write_viewer(r, str(tmp_path / "v.html"), name=name)).read()
    block = html.split('<script id="edgetrack-data" type="application/json">')[1].split("</script>")[0]
    assert "<" not in block and json.loads(block)["movie"]["name"] == name


def test_cli_reports_unreadable_files_and_scales_the_interval(tmp_path, capsys):
    import tifffile

    from edgetrack.cli import main

    np.savez(tmp_path / "empty.npz")
    (tmp_path / "zero.npy").write_bytes(b"")
    assert main(["run", str(tmp_path / "empty.npz")]) == 1
    assert main(["run", str(tmp_path / "zero.npy")]) == 1
    frames = np.stack([_step_image(20 + 0.5 * t) for t in range(12)])
    tifffile.imwrite(tmp_path / "m.tif", frames)
    assert main(["run", str(tmp_path / "m.tif"), "--frames", "::2", "--pixel-size", "1",
                 "--frame-interval", "0.5", "--no-points", "--no-viewer"]) == 0
    import pandas as pd

    s = pd.read_csv(tmp_path / "m_edgetrack" / "steps.csv")
    # 0.5 px per recorded frame, one frame every 0.5 s: 1 nm/s whichever frames are used
    assert abs(s["mean_speed_nm_per_s"].iloc[0] - 1.0) < 0.05
    capsys.readouterr()


# ------------------------------------------------------------------ app server
def _call(url, token=None, data=None):
    req = urllib.request.Request(url, data=data, method="POST" if data is not None else "GET")
    if token:
        req.add_header("X-EdgeTrack-Token", token)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_app_server_flow(tmp_path):
    import tifffile
    from http.server import ThreadingHTTPServer

    from edgetrack.app import Session, _handler

    scene = Scene(n_frames=8, objects=("island", "pit"))
    frames, _ = scene.render(noise=0.1, with_truth=False)
    tifffile.imwrite(tmp_path / "movie.tif", to_uint(frames, 16)[0])
    session = Session(start_dir=str(tmp_path), legacy=True)  # the flow of the page of version 1
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(session, "tok"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert _call(base + "/")[0] == 403
        assert _call(base + "/api/progress")[0] == 403
        assert _call(base + "/api/progress", "wrong")[0] == 403
        code, page = _call(base + "/?token=tok")
        assert code == 200 and b'"token": "tok"' in page and b"__EDGETRACK" not in page
        code, body = _call(base + "/api/ls?dir=", "tok")
        names = [e["name"] for e in json.loads(body)["entries"]]
        assert code == 200 and "movie.tif" in names
        assert _call(base + "/api/result", "tok")[0] == 400
        assert _call(base + "/api/open", "tok", json.dumps({"path": str(tmp_path / "nope.tif")}).encode())[0] == 400
        assert _call(base + "/api/open", "tok", json.dumps({"path": str(tmp_path / "movie.tif")}).encode())[0] == 200

        def wait():
            for _ in range(200):
                st = json.loads(_call(base + "/api/progress", "tok")[1])
                if not st["busy"]:
                    return st
                time.sleep(0.05)
            raise AssertionError("analysis did not finish")

        st = wait()
        assert st["error"] is None and st["has_result"] and st["save_dir"].endswith("movie_edgetrack")
        payload = json.loads(_call(base + "/api/result", "tok")[1])
        assert len(payload["tracks"]) == 2 and payload["meta"]["name"] == "movie.tif"
        body = json.dumps({"settings": {"sensitivity": 1.4, "min_lifetime": 2, "level": "plane"}}).encode()
        assert _call(base + "/api/analyze", "tok", body)[0] == 200
        st = wait()
        assert st["error"] is None
        assert json.loads(_call(base + "/api/result", "tok")[1])["meta"]["settings"]["sensitivity"] == 1.4
        assert _call(base + "/api/analyze", "tok", json.dumps({"settings": {"sigma": 999}}).encode())[0] == 400
        body = json.dumps({"dir": str(tmp_path / "saved"), "units": {"px": 0.5, "lu": "nm", "dt": 2, "tu": "s"}}).encode()
        code, out = _call(base + "/api/save", "tok", body)
        assert code == 200 and "movie_edgetrack.html" in json.loads(out)["files"]
        assert (tmp_path / "saved" / "steps.csv").read_text().count("nm_per_s") >= 1
        # upload
        raw = (tmp_path / "movie.tif").read_bytes()
        assert _call(base + "/api/upload?name=up.tif", "tok", raw)[0] == 200
        st = wait()
        assert st["error"] is None and st["name"] == "up.tif"
        assert _call(base + "/api/upload?name=bad.exe", "tok", b"123")[0] == 400
        assert _call(base + "/api/nothing", "tok")[0] == 404
        # a token with non-ASCII characters is refused like any other wrong token
        assert _call(base + "/api/progress?token=%C3%A9")[0] == 403
        assert _call(base + "/api/progress", "\xe9")[0] == 403
        # a bare folder name is saved next to the movie, not wherever the server runs
        code, out = _call(base + "/api/save", "tok", json.dumps({"dir": "by_name"}).encode())
        assert code == 200 and json.loads(out)["dir"] == str(tmp_path / "by_name")
        assert _call(base + "/api/save", "tok", json.dumps({"dir": "x", "units": {"px": -2}}).encode())[0] == 400
        # settings refused while busy must not leak into the running analysis
        from edgetrack.pipeline import Params as _P
        session.busy = True
        assert _call(base + "/api/analyze", "tok", json.dumps({"settings": {"lag": 7}}).encode())[0] == 400
        session.busy = False
        assert session.params.lag == _P().lag
    finally:
        server.shutdown()
        server.server_close()
        if session.tmp:
            shutil.rmtree(session.tmp, ignore_errors=True)


# ------------------------------------------------------------------ viewer script
def _node():
    exe = shutil.which("node")
    if exe:
        return exe
    found = sorted(glob.glob(os.path.expanduser("~/.vscode-server/cli/servers/*/server/node")))
    return found[-1] if found else None


@pytest.mark.skipif(_node() is None, reason="Node.js is not available")
def test_viewer_script_smoke(tmp_path, demo):
    _, _, _, r = demo
    from edgetrack.viewer import write_viewer

    os.makedirs(tmp_path / "out")
    write_viewer(r, str(tmp_path / "out" / "viewer.html"), name="demo.tif", new=False)  # the page of version 1
    here = os.path.dirname(os.path.abspath(__file__))
    run = subprocess.run(
        [_node(), os.path.join(here, "viewer_smoke.js"), str(tmp_path / "out" / "viewer.html")],
        capture_output=True, text=True, timeout=300,
    )
    assert run.returncode == 0, run.stdout + run.stderr
