"""EdgeTrack 2: first look, settings, prepare, preview, the three kinds end to end, files.

Run with ``python -m pytest tests -q``.  The acceptance numbers of the plan on the
two real movies take about two minutes more; they run with ``EDGETRACK_SLOW=1``
(and are skipped when the movies are missing).
"""

import json
import os
import time

import numpy as np
import pandas as pd
import pytest

from edgetrack import Params, analyze, first_look, prepare, preview, synth
from edgetrack.look import recognise_kind, span_text
from edgetrack.pipeline import SETTINGS, SettingError, Workspace, parse_frames, resolve
from edgetrack.synth import Scene
from edgetrack.synth_domains import make_domains
from edgetrack.viewer import page_payload

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LINES_MOVIE = os.path.join(ROOT, "37_cropped.mp4")
DOMAINS_MOVIE = os.path.join(ROOT, "31.avi")
slow = pytest.mark.skipif(not os.environ.get("EDGETRACK_SLOW"), reason="slow: set EDGETRACK_SLOW=1")


# ------------------------------------------------------------------ movies
@pytest.fixture(scope="module")
def height_movie():
    frames, truth = Scene(n_frames=40).render(noise=0.2, seed=5)
    return frames, truth


@pytest.fixture(scope="module")
def lines_movie():
    scene, frames, info = synth.make_slow_lines(seed=0, n_frames=80)
    return scene, frames


@pytest.fixture(scope="module")
def domains_movie():
    frames, truth, scene = make_domains(n_frames=80)
    return frames, truth


@pytest.fixture(scope="module")
def lines_result(lines_movie):
    return analyze(lines_movie[1], Params())


@pytest.fixture(scope="module")
def domains_result(domains_movie):
    return analyze(domains_movie[0], Params())


# ------------------------------------------------------------------ the first look
def test_kind_of_the_synthetic_movies(height_movie, lines_movie, domains_movie):
    assert recognise_kind(height_movie[0])[0] == "height"
    assert recognise_kind(lines_movie[1])[0] == "lines"
    assert recognise_kind(domains_movie[0])[0] == "domains"
    # a height movie with a young island that is still a small bump stays a height movie
    frames, _ = Scene(n_frames=150, objects=("pair", "pit", "nucleus")).render(noise=0.15, seed=2, with_truth=False)
    assert recognise_kind(frames)[0] == "height"


@pytest.mark.parametrize("movie", ["height", "lines", "domains"])
def test_every_setting_has_a_recommendation_with_a_reason(movie, height_movie, lines_movie, domains_movie):
    frames = {"height": height_movie[0], "lines": lines_movie[1], "domains": domains_movie[0]}[movie]
    t0 = time.time()
    lk = first_look(frames, fps=8.0)
    assert time.time() - t0 < 20
    assert lk.kind == movie and lk.for_kind == movie
    missing = set(SETTINGS[movie]) - set(lk.recommended)
    assert not missing
    for name, r in lk.recommended.items():
        assert set(r) >= {"value", "why"} and isinstance(r["why"], str) and r["why"].endswith(".")
    assert len(lk.change) == len(frames) and lk.change[0] == 0
    assert 1 <= len(lk.sentences) <= 4 and "playback speed" in lk.size_note
    j = json.loads(json.dumps(lk.to_json(), allow_nan=False))
    assert j["kind"] == movie and j["first"] == lk.first and len(j["change"]) == len(frames)
    # facts come with numbers and units
    assert lk.facts and all(f["text"] for f in lk.facts)
    # some reasons carry the numbers they came from
    assert sum(any(c.isdigit() for c in r["why"]) for r in lk.recommended.values()) >= 4


def test_recommendations_for_another_image_type(lines_movie):
    lk = first_look(lines_movie[1][:30], kind="height")
    assert lk.kind == "lines" and lk.for_kind == "height"
    assert set(SETTINGS["height"]) <= set(lk.recommended)
    assert lk.recommended["kind"]["value"] == "lines"
    assert lk.sentences[0].startswith("You chose this type")


def test_awkward_movies():
    rng = np.random.default_rng(0)
    # a constant movie: nothing to measure, all frames, no crash
    lk = first_look(np.full((10, 64, 64), 7.0, np.float32))
    assert lk.kind == "height" and "same value" in lk.evidence and (lk.first, lk.last) == (0, 9)
    assert analyze(np.full((10, 64, 64), 7.0, np.float32), Params()).n_edges == 0
    # pure noise: said to be a guess
    lk = first_look(rng.normal(0, 1, (12, 64, 64)).astype(np.float32))
    assert lk.kind == "height" and "No clear edge" in lk.evidence
    # two frames
    two = Scene(n_frames=2, objects=("island",)).render(noise=0.1, with_truth=False)[0]
    lk = first_look(two)
    assert (lk.first, lk.last) == (0, 1) and lk.recommended["lag"]["value"] == 1
    assert analyze(two, Params()).n_edges == 1
    # tiny images
    for shape in ((10, 12, 12), (4, 5, 5)):
        lk = first_look(rng.normal(0, 1, shape).astype(np.float32))
        assert lk.kind == "height" and set(SETTINGS["height"]) <= set(lk.recommended)
        analyze(rng.normal(0, 1, shape).astype(np.float32), Params())
    # two levels in only two frames cannot be followed as domains
    lk = first_look((rng.random((2, 64, 64)) > 0.5).astype(np.float32) * 255)
    assert lk.kind == "height" and "at least 3 frames" in lk.evidence
    # one frame is refused with a sentence
    with pytest.raises(ValueError, match="at least 2"):
        first_look(np.zeros((1, 32, 32), np.float32))


def test_frames_to_use_leave_out_a_fast_start_and_a_disturbed_frame(lines_movie):
    frames = lines_movie[1].copy()
    rng = np.random.default_rng(1)
    frames[:6] = rng.normal(110, 40, frames[:6].shape)  # a scene that changes fast
    frames[50:53] += rng.normal(0, 20, frames[50:53].shape).astype(np.float32)  # three noisy frames
    lk = first_look(frames)
    assert 5 <= lk.first <= 8 and lk.skip == [50, 51, 52] and lk.last == len(frames) - 1
    assert "0–" in lk.frames_why and lk.recommended["first"]["value"] == lk.first
    assert span_text([3, 4, 5, 9]) == "3–5, 9"


# ------------------------------------------------------------------ settings
def test_settings_are_checked_saved_and_loaded(tmp_path):
    p = Params(kind="lines", first="45", last=499, skip="212, 388–390", sensitivity="1,4", lag="auto",
               between=[60, 360], hold_still="Automatic", bands="off", scan_sign="-1", frame_interval="1/8")
    p.validate()
    assert p.first == 45 and p.skip == [212, 388, 389, 390] and p.sensitivity == 1.4 and p.lag is None
    assert p.hold_still == "automatic" and p.bands is False and p.scan_sign == -1 and p.frame_interval == 0.125
    p.save(tmp_path / "settings.json")
    q = Params.load(tmp_path / "settings.json")
    assert q == p
    text = json.loads((tmp_path / "settings.json").read_text())
    assert text["settings"]["lag"] is None  # None = follow the recommendation
    for bad, name in ((dict(lag=0), "lag"), (dict(kind="movie"), "kind"), (dict(sensitivity=-1), "sensitivity"),
                      (dict(first=10, last=5), "last"), (dict(skip="12, x"), "skip"), (dict(between=[5, 5]), "between"),
                      (dict(crop_box=[1, 2, 3]), "crop_box"), (dict(vote="many"), "vote"), (dict(polarity="up"), "polarity")):
        with pytest.raises(SettingError) as e:
            Params(**bad).validate()
        assert e.value.setting == name
    with pytest.raises(SettingError) as e:
        Params().changed_by({"windw": 3})
    assert e.value.setting == "windw"
    assert parse_frames("3-5, 9 ,12") == [3, 4, 5, 9, 12] and parse_frames([4, 4, 2]) == [2, 4]
    assert Params(vote=4).validate().vote == 5  # a vote needs an odd number of frames


def test_resolve_follows_the_recommendation_and_records_changes(lines_movie):
    frames = lines_movie[1][:40]
    lk = first_look(frames)
    used, changed = resolve(Params(), lk, len(frames), frames.shape[1:])
    assert changed == [] and used["kind"] == "lines"
    assert all(used[k] == lk.recommended[k]["value"] for k in SETTINGS["lines"] if k not in ("between",))
    used, changed = resolve(Params(sensitivity=1.5, lag=lk.recommended["lag"]["value"], step=2, skip=[11]), lk,
                            len(frames), frames.shape[1:])
    assert changed == ["step", "skip", "sensitivity"] and used["sensitivity"] == 1.5
    assert used["frames"] == [f for f in range(lk.first, lk.last + 1, 2) if f != 11]
    with pytest.raises(SettingError) as e:
        resolve(Params(last=500), lk, len(frames), frames.shape[1:])
    assert e.value.setting == "last"
    with pytest.raises(SettingError) as e:
        resolve(Params(crop="box", crop_box=[0, 0, 8, 8]), lk, len(frames), frames.shape[1:])
    assert e.value.setting == "crop_box"


def test_prepare_selects_crops_and_cleans(lines_movie, domains_movie):
    frames = lines_movie[1][:30]
    movie, used, picture = prepare(frames, Params(first=4, last=20, step=2, skip=[8], crop="box",
                                                  crop_box=[10, 20, 120, 100]))
    assert list(movie.numbers) == [4, 6, 10, 12, 14, 16, 18, 20]
    assert movie[0].shape == (100, 120) and movie.frame(10).shape == (100, 120)
    pic = picture(10)
    assert pic.dtype == np.uint8 and pic.shape == frames.shape[1:]  # the full frame, for the view
    assert used["shift"] is None and used["crop_box"] == [10, 20, 120, 100]
    # two-level movies: the frames handed on, a left-out frame replaced by the one before
    d = domains_movie[0]
    movie, used, picture = prepare(d, Params(skip=[5]))
    assert used["kind"] == "domains" and np.array_equal(movie[5], d[4]) and used["shift"] is not None
    two = picture(30)
    assert two.dtype == np.uint8 and set(np.unique(two)) <= {0, 255}


# ------------------------------------------------------------------ preview
def test_preview_is_fast_and_reuses_what_did_not_change(lines_movie):
    ws = Workspace(lines_movie[1])
    ws.look()
    i = 40
    t0 = time.time()
    first = preview(ws, i)
    cold = time.time() - t0
    t0 = time.time()
    again = preview(ws, i, Params(sensitivity=1.6))
    warm = time.time() - t0
    assert first["count"] >= 9 and again["count"] >= first["count"]
    assert first["noun"] == "edges" and first["n_bright"] + first["n_dark"] == first["count"]
    assert again["changed"] == ["sensitivity"] and warm < max(cold, 0.3) and warm < 0.5
    assert first["edges"].shape == lines_movie[1].shape[1:] and first["picture"].shape == lines_movie[1].shape[1:]
    assert first["picture"].dtype == np.uint8 and first["seconds"] > 0
    with pytest.raises(ValueError):
        preview(ws, 10_000)


def test_preview_of_a_two_level_movie(domains_movie):
    ws = Workspace(domains_movie[0])
    got = preview(ws, 30)
    assert got["noun"] == "outlines" and got["count"] > 0 and got["noise"] is None
    assert got["edges"].closed.any()
    t0 = time.time()
    preview(ws, 30)
    assert time.time() - t0 < 0.05  # cached


# ------------------------------------------------------------------ the three kinds, end to end
def _match(scene, r):
    """(true speed, fitted row) for every true step of a SlowScene."""
    T = r.tracking
    out = []
    for k, st in enumerate(scene.steps()):
        best = None
        for row in r.steps.to_dict("records"):
            i = T.tracks[row["step"]].first
            fe = T.edges[i]
            p = fe.xy[T.seg_track[i][fe.seg] == row["step"]]
            if np.median(np.abs(scene.distance(k, p[:, 0], p[:, 1], int(T.frames[i])))) < 1.0:
                if best is None or row["n_frames"] > best["n_frames"]:
                    best = row
        out.append((st["speed"], best))
    return out


def test_lines_end_to_end(lines_movie, lines_result, tmp_path):
    scene, frames = lines_movie
    r = lines_result
    assert r.kind == "lines" and r.changed == [] and r.used["lag"] >= 2
    # one followed step per line, all through the movie, at the right speed
    pairs = _match(scene, r)
    assert all(row is not None for _, row in pairs)
    assert len(r.steps) == len(pairs)
    for v, row in pairs:
        assert row["n_frames"] == len(frames)
        assert abs(row["speed"] - v) < 3 * row["se"] + 0.002
        assert row["sense"] == ("advancing" if v > 0 else "retreating")
    assert r.floor["value"] is not None and r.floor["value"] < 0.005
    assert "Most of the step length" in r.overview()["sentence"]
    files = r.save(tmp_path / "out", name="slow.tif")
    names = sorted(os.path.basename(f) for f in files)
    assert names == ["families.csv", "methods.txt", "points.csv", "settings.json", "slow_edgetrack.html", "steps.csv",
                     "steps_per_frame.csv"]
    steps = pd.read_csv(tmp_path / "out" / "steps.csv")
    assert {"step", "direction_deg", "speed_px_per_frame", "se_px_per_frame", "sense", "quality", "reason",
            "n_frames", "first_frame", "last_frame", "length_px", "family"} <= set(steps.columns)
    methods = (tmp_path / "out" / "methods.txt").read_text()
    assert "thin" in methods and f"±{r.used['lag']} frames" in methods and "least squares" in methods
    saved = json.loads((tmp_path / "out" / "settings.json").read_text())
    assert saved["kind"] == "lines" and saved["used"]["lag"] == r.used["lag"] and saved["changed"] == []
    assert saved["recommended"]["lag"]["why"]
    # the settings file can be read back as settings
    assert Params.load(tmp_path / "out" / "settings.json") == r.params


def test_between_fits_part_of_the_movie(lines_movie):
    r = analyze(lines_movie[1], Params(between=[20, 60]))
    assert r.changed == ["between"] and "in frames 20 to 60" in r.methods()
    long = r.steps[r.steps["n_frames"] > 0]
    assert long["n_frames"].max() == 41


def test_height_end_to_end(height_movie):
    frames, truth = height_movie
    r = analyze(frames, Params())
    assert r.kind == "height"
    s = r.summary.set_index("edge")
    steps = r.steps.set_index("step")
    lines = s[s["kind"] == "step"].index
    fitted = np.sort(np.abs(steps.loc[lines, "speed"].to_numpy(float)))
    assert np.allclose(fitted, [0.15, 0.30, 0.62], atol=0.03)  # the known speeds of the demo
    assert "ridges of the brightness gradient" in r.methods()


def test_domains_end_to_end(domains_movie, domains_result, tmp_path):
    frames, truth = domains_movie
    r = domains_result
    assert r.kind == "domains" and r.used["hold_still"] == "automatic" and r.shift is not None
    d = r.domains
    cov = d.frames.set_index("frame")["coverage"]
    used = [f for f in r.frames_used if np.isfinite(cov.get(f, np.nan))]
    assert np.abs(cov.loc[used].to_numpy() - np.asarray(truth["coverage"])[used]).max() < 0.02
    files = r.save(tmp_path / "out", name="dom.tif", viewer=False)
    names = sorted(os.path.basename(f) for f in files)
    assert names == ["domain_areas.csv", "domain_events.csv", "domain_fits.csv", "domain_frames.csv", "domains.csv",
                     "front_speed_by_direction.csv", "methods.txt", "settings.json"]
    assert "Avrami" in (tmp_path / "out" / "methods.txt").read_text()
    by = pd.read_csv(tmp_path / "out" / "front_speed_by_direction.csv")
    assert {"direction_deg", "speed_px_per_frame", "median_px_per_frame"} <= set(by.columns)


def test_payload_of_every_kind_is_plain_json(lines_result, domains_result):
    import base64

    for r in (lines_result, domains_result):
        pl = page_payload(r, name="m.tif")
        text = json.dumps(pl, allow_nan=False)
        assert pl["format"] == 2 and pl["kind"] == r.kind and len(pl["overlay"]["frames"]) == len(r.frames_used)
        ov = pl["overlay"]
        fr = ov["frames"][len(ov["frames"]) // 2]
        xy = np.frombuffer(base64.b64decode(fr["xy"]), "<i2")
        v = np.frombuffer(base64.b64decode(fr["v"]), "<i2")
        assert len(xy) == 2 * fr["n"] and len(v) == fr["n"]
        assert sum(s[2] for s in fr["segs"]) == fr["n"]
        assert set(pl) >= {"movie", "look", "settings", "used", "changed", "summary", "notes", "vmax", "steps",
                           "families", "floor", "domains", "files", "methods"}
        assert len(text) < 5e6
    pl = page_payload(lines_result)
    s = pl["steps"][0]
    assert set(s) >= {"id", "kind", "heading", "speed", "se", "sense", "limit", "n", "first", "last", "length",
                      "quality", "reason", "series"}
    pos = np.frombuffer(base64.b64decode(s["series"]["pos"]), "<f4")
    assert len(pos) <= len(pl["used_frames"])
    d = page_payload(domains_result)["domains"]
    assert set(d) >= {"series", "line", "avrami", "summary", "by_direction", "list", "events", "view"}
    assert len(d["series"]["coverage"]) == len(domains_result.frames_used)
    assert {"mean", "median"} <= set(d["by_direction"][0])


def test_saved_page_holds_the_payload(lines_result, tmp_path):
    from edgetrack.viewer import has_new_page, write_viewer

    path = write_viewer(lines_result, str(tmp_path / "p.html"), name="slow.tif")
    html = open(path, encoding="utf-8").read()
    block = html.split('<script id="edgetrack-data" type="application/json">')[1].split("</script>")[0]
    pl = json.loads(block)
    if has_new_page():
        assert pl["format"] == 2 and pl["images"]["frames"] == lines_result.frames_used
        assert "steps.csv" in pl["csv"] and "methods.txt" in pl["csv"]
        assert '<link rel="stylesheet"' not in html and '<script src="app.js">' not in html
    else:
        assert pl["meta"]["n_frames"] == len(lines_result.frames_used)


# ------------------------------------------------------------------ the real movies
def _load(path, last=None):
    from edgetrack import load_video

    if not os.path.exists(path):
        pytest.skip(f"{os.path.basename(path)} is not there")
    frames, info = load_video(path)
    return frames[:last] if last else frames, info


def test_kind_of_the_real_movies():
    frames, _ = _load(LINES_MOVIE)
    assert recognise_kind(frames)[0] == "lines"
    frames, _ = _load(DOMAINS_MOVIE)
    assert recognise_kind(frames)[0] == "domains"


@slow
def test_acceptance_lines_movie():
    frames, info = _load(LINES_MOVIE)
    ws = Workspace(frames, info["fps"])
    t0 = time.time()
    lk = ws.look()
    assert time.time() - t0 < 20
    assert lk.kind == "lines" and 40 <= lk.first <= 50 and 495 <= lk.last <= 500
    assert lk.recommended["hold_still"]["value"] == "off" and "steady" in " ".join(lk.sentences)
    used, _ = ws.resolve(Params())
    t0 = time.time()
    got = ws.preview(used, 270)
    got = ws.preview(ws.resolve(Params(sensitivity=1.3))[0], 270)
    assert time.time() - t0 < 1.0 and got["count"] > 50
    r = analyze(ws, Params())
    st = r.steps
    long = st[st["n_frames"] >= 0.9 * len(r.frames_used)]
    assert len(long) >= 20  # the long steps are followed through the range
    assert r.floor["value"] < 0.006
    # one speed over the whole range is an average for most long steps: they speed up near frame 400
    calm = analyze(ws, Params(between=[60, 360]))
    long = calm.steps[calm.steps["n_frames"] >= 250]
    assert len(long) >= 20 and long["se"].median() < 0.004
    # the kymograph across the upper step train agrees with the fitted speeds
    from edgetrack import kymo

    line = (60, 60, 330, 330)
    numbers = calm.frames_used
    ky = kymo.kymograph([frames[i] for i in numbers], line, width=5, numbers=numbers)
    rows, traces = kymo.check_line(calm.tracking, line, ky, calm.steps, between=(60, 360))
    ok = rows[np.isfinite(rows["automatic"]) & np.isfinite(rows["picture"]) & np.isfinite(rows["fitted"])
              & (rows["frames"] >= 200)]  # the long-lived steps of the train
    print(ok.to_string())
    assert len(ok) >= 5
    # the followed step and the picture alone agree at the line ...
    assert np.sqrt(np.mean((ok["automatic"] - ok["picture"]) ** 2)) < 0.001
    # ... and with the fitted speed of the whole step, within their errors
    both = np.hypot(ok["picture_se"], ok["fitted_se"])
    assert (np.abs(ok["picture"] - ok["fitted"]) < 2 * both).mean() >= 0.8


@slow
def test_acceptance_domains_movie():
    frames, info = _load(DOMAINS_MOVIE)
    ws = Workspace(frames, info["fps"])
    lk = ws.look()
    assert lk.kind == "domains" and 12 <= lk.first <= 16 and lk.last >= 600
    assert lk.recommended["hold_still"]["value"] == "automatic"
    t0 = time.time()
    r = analyze(ws, Params())
    assert time.time() - t0 < 90
    s, li = r.domains.summary, r.domains.line
    assert abs(s["coverage_first"] - 0.16) < 0.03 and s["coverage_last"] > 0.6
    assert 6.5e-4 < li["b"] < 9.5e-4 and li["rms"] < 0.015  # nearly linear, about 8 x 10^-4 per frame
    assert 0.01 < s["front_speed"] < 0.03
    pl = page_payload(r)
    assert pl["domains"]["avrami"]["half_time"] and pl["domains"]["by_direction"]
