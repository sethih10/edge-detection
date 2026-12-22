"""Known-answer tests of the slow-step measurement and of the kymograph."""

import numpy as np
import pandas as pd
import pytest

from edgetrack import kymo, lines, speed, synth
from edgetrack.track import track_edges


def _measure(seed, **kw):
    scene, frames, info = synth.make_slow_lines(seed=seed, n_frames=100, **kw)
    E = lines.detect_movie(frames)
    w, r = speed.recommend_window(E), speed.recommend_search(E)
    T = track_edges(E, speed.slow_params(w["window"], r["value"]))
    return dict(scene=scene, frames=frames, E=E, window=w, search=r, T=T, table=speed.fit_tracks(T))


@pytest.fixture(scope="module")
def movies():
    return [_measure(s) for s in range(3)]


def _pairs(m):
    """(true step, row of the table) for every true step."""
    out = []
    sc, T, tb = m["scene"], m["T"], m["table"]
    for k, st in enumerate(sc.steps()):
        best = None
        for row in tb.to_dict("records"):
            i = T.tracks[row["step"]].first
            fe = T.edges[i]
            p = fe.xy[T.seg_track[i][fe.seg] == row["step"]]
            if np.median(np.abs(sc.distance(k, p[:, 0], p[:, 1], i))) < 1.0:
                if best is None or row["n_frames"] > best["n_frames"]:
                    best = row
        out.append((st, best))
    return out


def test_slow_speeds_come_back_within_their_errors(movies):
    z, err = [], []
    for m in movies:
        for st, row in _pairs(m):
            assert row is not None and row["n_frames"] == 100, "every step is followed all the way"
            err.append(row["speed"] - st["speed"])
            z.append(err[-1] / row["se"])
            assert row["polarity"] == st["polarity"]
            assert abs((row["heading_deg"] - st["heading"] + 180) % 360 - 180) < 3
            assert row["quality"] == "Good" and not row["below_limit"] and np.sign(row["speed"]) == np.sign(st["speed"])
    z, err = np.array(z), np.array(err)
    assert (np.abs(z) < 2).mean() >= 0.9
    assert np.sqrt((err**2).mean()) < 0.001
    assert 0.3 < np.std(z) < 2.0, "the errors are neither too small nor far too large"


def test_per_point_window_speed(movies):
    m = movies[0]
    sc, T = m["scene"], m["T"]
    d = []
    for t in range(20, 80, 10):
        fe, v = T.edges[t], T.vn[t]
        for k, st in enumerate(sc.steps()):
            near = np.abs(sc.distance(k, fe.xy[:, 0], fe.xy[:, 1], t)) < 1.0
            d.append(v[near] - st["speed"])
    d = np.concatenate(d)
    assert np.isfinite(d).mean() > 0.95
    assert abs(np.nanmedian(d)) < 0.002
    assert np.nanpercentile(np.abs(d), 90) < 3 * m["window"]["noise_of_speed"] + 0.005


def test_recommended_window(movies):
    w = movies[0]["window"]
    assert 2 <= w["window"] <= 16 and w["window"] % 2 == 0
    assert "%d frames either side" % w["window"] in w["why"]
    assert 0.02 < w["sigma_pos"] < 0.15 and 0.015 < w["v_typical"] < 0.05
    # slower steps need a longer window
    slow = synth.SlowScene(n_frames=80, speeds_up=(0.004, -0.004, 0.004), speeds_down=(0.004, -0.004))
    fr = synth.make_slow_lines(scene=slow, seed=1)[1]
    w2 = speed.recommend_window(lines.detect_movie(fr))
    assert w2["window"] > w["window"]
    assert speed.recommend_window(movies[0]["E"][:3])["window"] == 1


def test_floor_tells_still_from_moving(movies):
    fl = movies[0]["table"].attrs["floor"]
    assert 0 < fl["value"] < 0.002 and fl["n"] >= 5 and fl["from"] == "error"
    still = synth.SlowScene(n_frames=60, speeds_up=(0.0, 0.0, 0.03), speeds_down=(0.0, 0.0))
    E = lines.detect_movie(synth.make_slow_lines(scene=still, seed=5, particles=0)[1])
    tb = speed.fit_tracks(track_edges(E, speed.slow_params(8)))
    slow = tb.speed.abs() < 0.01
    assert slow.sum() == 4 and tb.below_limit[slow].sum() >= 3 and not tb.below_limit[~slow].any()
    big = speed.floor(tb, picture_speed=0.01)
    assert big["value"] == 0.01 and big["from"] == "picture"


def test_fit_line_error_is_honest_and_parity_does_not_fool_it():
    rng = np.random.default_rng(1)
    t = np.arange(120.0)
    z = []
    for _ in range(300):
        e = np.zeros(120)
        for i in range(1, 120):  # neighbouring frames alike
            e[i] = 0.6 * e[i - 1] + rng.normal(0, 0.1)
        f = speed.fit_line(t, 0.01 * t + e + 0.3 * (t % 2 == 0))
        assert f["parity_offset"] == pytest.approx(0.3, abs=0.15)
        z.append((f["v"] - 0.01) / f["se"])
    assert (np.abs(z) < 2).mean() > 0.9
    few = speed.fit_line([0, 1, 2], [0, 1, 2])
    assert np.isnan(few["v"]) and few["n"] == 3


def test_displacement_series(movies):
    m = movies[1]
    for st, row in _pairs(m)[:4]:
        d = speed.displacement_series(m["T"], row["step"])
        assert d["fit"]["v"] == pytest.approx(row["speed"]) and d["fit"]["se"] == pytest.approx(row["se"])
        assert len(d["frame"]) == len(d["displacement"]) == len(d["fitted"]) == 100
        assert d["displacement"][-1] - d["displacement"][0] == pytest.approx(99 * st["speed"], abs=0.3)
        assert np.nanstd(d["residual"]) < 0.1
        part = speed.displacement_series(m["T"], row["step"], between=(20, 79))
        assert part["fit"]["n"] == 60 and part["fit"]["v"] == pytest.approx(st["speed"], abs=0.004)
    assert len(speed.displacement_series(m["T"], 9999)["frame"]) == 0


def test_uneven_motion_is_marked():
    class Speeding(synth.SlowScene):
        def distance(self, step, x, y, t):
            return super().distance(step, x, y, np.where(np.asarray(t) < 60, 0.0, 4.0 * (np.asarray(t) - 60.0)))

    sc = Speeding(n_frames=100, speeds_up=(0.05, 0.05), speeds_down=(0.05,))
    E = lines.detect_movie(synth.render_lines(sc, seed=0)[0])
    tb = speed.fit_tracks(track_edges(E, speed.slow_params(4, 1.0)))
    long_ = tb[tb.n_frames > 90]
    assert len(long_) == 3 and (long_.quality == "Check").all() and not long_.steady.any()
    assert long_.reason.str.contains("does not move evenly").all() and not long_.below_limit.any()


def test_families():
    rng = np.random.default_rng(0)
    head = np.concatenate([rng.normal(135, 4, 12), rng.normal(358, 4, 8) % 360, [250.0]])
    v = np.concatenate([np.full(12, 0.02), np.full(8, -0.01), [0.5]]) + rng.normal(0, 1e-3, 21)
    tb = pd.DataFrame(dict(heading_deg=head, speed=v, se=0.001, length_px=100.0, n_frames=100, quality="Good"))
    tb.loc[20, "length_px"] = 5.0
    fam, lab = speed.families(tb)
    assert list(fam["n"]) == [12, 8] and lab[20] == 0
    assert fam.heading_deg[0] == pytest.approx(135, abs=4)
    assert abs((fam.heading_deg[1] - 358 + 180) % 360 - 180) < 4
    assert fam.speed_mean[0] == pytest.approx(0.02, abs=1e-3) and fam.speed_sd[0] < 2e-3
    assert speed.family_ratio(fam, 1, 2)["ratio"] == pytest.approx(-2.0, abs=0.2)
    assert len(speed.families(tb.iloc[:0])[0]) == 0


def test_step_train_and_surface_rate(movies):
    m = movies[0]
    a = np.deg2rad(150.0)
    n = np.array([np.cos(a), -np.sin(a)])
    c = np.array([130.0, 100.0])
    line = (*(c + 25 * n), *(c + 110 * n))  # straight down the bright train
    tr = speed.step_train(m["E"][0], line)
    assert tr["n"] == tr["n_lines"] == tr["n_down"] == 5 and tr["n_bands"] == 0
    assert tr["spacing_mean"] == pytest.approx(16.0, abs=0.8)
    slanted = (*(c + 25 * n + [0, 20]), *(c + 110 * n + [0, -25]))
    assert speed.step_train(m["E"][0], slanted)["spacing_mean"] == pytest.approx(16.0, abs=1.0)
    assert speed.surface_rate(0.5, 100.0) == pytest.approx(0.00152)
    assert np.isnan(speed.surface_rate(0.5, float("nan")))


def test_kymograph_agrees_with_the_fit(movies):
    m = movies[2]
    line = (5, 60, 255, 140)
    K = kymo.kymograph(m["frames"], line, width=5)
    assert K["image"].shape == (100, len(K["s"])) and K["s"][-1] == pytest.approx(np.hypot(250, 80))
    rows, traces = kymo.check_line(m["T"], line, K, m["table"])
    assert len(rows) == len(traces) == 9 and (rows.frames == 100).all()
    assert np.sqrt(((rows.automatic - rows.picture) ** 2).mean()) < 0.001
    assert np.sqrt(((rows.automatic - rows.fitted) ** 2).mean()) < 0.0015
    # drawn the other way round: the speed along the line turns its sign, the normal speed does not
    back = line[2:] + line[:2]
    r2, _ = kymo.check_line(m["T"], back)
    assert np.allclose(r2.automatic[::-1], rows.automatic, atol=1e-4)
    assert np.allclose(r2.along[::-1], -rows.along, atol=1e-4)


def test_kymograph_slant_geometry():
    """A straight step at 60 degrees to the drawn line crosses it at v / cos."""
    sc = synth.SlowScene(n_frames=60, wave=0.0, speeds_up=(0.05,), speeds_down=(), heading_up=180.0)
    E = lines.detect_movie(synth.render_lines(sc, seed=0)[0])
    T = track_edges(E, speed.slow_params(4))
    a = np.deg2rad(60.0)
    line = (100 - 70 * np.cos(a), 100 - 70 * np.sin(a), 100 + 70 * np.cos(a), 100 + 70 * np.sin(a))
    (tr,) = kymo.tracks_on_line(T, line)
    s = kymo.slope(tr)
    assert s["angle_deg"] == pytest.approx(60, abs=1)
    assert s["along"] == pytest.approx(-0.1, abs=0.005)
    assert s["normal"] == pytest.approx(0.05, abs=0.0025)
