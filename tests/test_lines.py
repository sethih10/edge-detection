"""Known-answer tests of the line detector and of following on line movies."""

import os

import numpy as np
import pytest

from edgetrack import lines, synth
from edgetrack.detect import FrameEdges
from edgetrack.speed import fit_tracks, recommend_search, recommend_window, slow_params
from edgetrack.track import TrackParams, track_edges

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MOVIE = os.path.join(ROOT, "37_cropped.mp4")


@pytest.fixture(scope="module")
def still():
    """One frame with nine known lines, noise, compression and particles."""
    scene, frames, info = synth.make_slow_lines(seed=1, n_frames=6, parity=(0.0, 0.0))
    return scene, frames, info, lines.movie_settings(frames)


def _owner(scene, fe, t=0):
    """Distance of every point to every true step: (nearest step, signed distance)."""
    d = np.array([scene.distance(k, fe.xy[:, 0], fe.xy[:, 1], t) for k in range(len(scene.steps()))])
    k = np.abs(d).argmin(0)
    return k, d[k, np.arange(len(k))]


def _detect(frame, s, **kw):
    return lines.detect_lines(frame, low=s["low"], high=s["high"], band_level=s["band_level"], **kw)


def test_positions_one_edge_per_line_polarity_and_downhill_side(still):
    scene, frames, info, s = still
    fe = _detect(frames[0], s)
    assert isinstance(fe, FrameEdges)
    assert np.allclose(np.hypot(*fe.normal.T), 1, atol=1e-3)
    k, d = _owner(scene, fe)
    assert np.abs(d).max() < 1.5, "nothing but the true lines is reported (no particles)"
    clear = np.hypot(*(fe.xy[:, None] - info["particles"][None]).transpose(2, 0, 1)).min(1) > 6
    assert abs(np.median(d[clear])) < 0.05
    assert np.sqrt((d[clear] ** 2).mean()) < 0.15
    for i, st in enumerate(scene.steps()):
        mine = k == i
        assert len(np.unique(fe.seg[mine])) == 1, "one edge per line, in one piece"
        assert (fe.polarity[fe.seg[mine]] == st["polarity"]).all()
        assert (fe.kind[fe.seg[mine]] == lines.KIND_LINE).all()
        assert (fe.normal[mine] @ np.array(st["normal"])).min() > 0.8, "normals point downhill"
    assert fe.n_segments == len(scene.steps())


def test_scan_sign_and_polarity_choice(still):
    scene, frames, info, s = still
    a, b = _detect(frames[0], s), _detect(frames[0], s, scan_sign=-1)
    assert a.n_segments == b.n_segments
    na = np.array([a.normal[a.segment(i)].mean(0) for i in range(a.n_segments)])
    nb = np.array([b.normal[b.segment(i)].mean(0) for i in range(b.n_segments)])
    assert np.allclose(na, -nb, atol=0.05)
    assert (_detect(frames[0], s, polarity="bright").polarity == 1).all()
    assert (_detect(frames[0], s, polarity="dark").polarity == -1).all()
    with pytest.raises(ValueError):
        _detect(frames[0], s, polarity="grey")


def test_scan_sign_from_particles():
    scene = synth.SlowScene(n_frames=2)
    for sign in (+1, -1):
        fr, _ = synth.render_lines(scene, particles=60, scan_sign=sign, seed=4)
        got, right, left = lines.estimate_scan_sign(fr)
        assert got == sign, (right, left)
    fr, _ = synth.render_lines(scene, particles=0, seed=4)
    assert lines.estimate_scan_sign(fr)[0] in (0, 1), "few particles: undecided at worst"


def test_band_is_two_edges():
    scene = synth.SlowScene(n_frames=1, speeds_up=(0.0, 0.0), speeds_down=(0.0, 0.0))
    fr, info = synth.render_lines(scene, band=(130.0, 16.0, 170.0), noise=3.0, seed=2)
    fe = lines.detect_lines(fr[0])
    n = np.array([np.cos(np.deg2rad(170)), -np.sin(np.deg2rad(170))])
    d = (fe.xy[:, 0] - 130.0) * n[0] + (fe.xy[:, 1] - 99.5) * n[1]
    kind = fe.kind[fe.seg]
    low, up = kind == lines.KIND_BAND_LOWER, kind == lines.KIND_BAND_UPPER
    assert (fe.kind == lines.KIND_BAND_LOWER).sum() == 1 and (fe.kind == lines.KIND_BAND_UPPER).sum() == 1
    assert np.median(d[low]) == pytest.approx(8.0, abs=1.0)
    assert np.median(d[up]) == pytest.approx(-8.0, abs=1.0)
    assert (fe.normal[low | up] @ n).min() > 0.8
    assert not (np.abs(d[kind == 0]) < 7).any(), "no line inside the band"
    assert np.nanmedian(fe.width[low]) == pytest.approx(16.0, abs=2.0)


def test_empty_frames_and_missing_values():
    flat = np.full((60, 80), 100.0)
    assert lines.detect_lines(flat).n_points == 0
    rng = np.random.default_rng(0)
    noise = 100 + rng.normal(0, 3, (200, 200))
    assert lines.detect_lines(noise).n_segments == 0
    assert lines.movie_settings([flat, flat])["band_level"] is None
    sc = synth.SlowScene(n_frames=1)
    f = synth.render_lines(sc)[0][0].copy()
    f[5:9, 5:9] = np.nan
    assert lines.detect_lines(f).n_segments == len(sc.steps())


def test_sensitivity_divides_thresholds(still):
    _, frames, _, _ = still
    lo, hi, noise = lines.movie_thresholds(frames)
    lo2, hi2, noise2 = lines.movie_thresholds(frames, sensitivity=2.0)
    assert noise == noise2 and lo2 == pytest.approx(lo / 2) and hi2 == pytest.approx(hi / 2)


def test_parity_offset_is_measured():
    _, fr, _ = synth.make_slow_lines(seed=0, n_frames=40, parity=(0.3, 0.0))
    E = lines.detect_movie(fr)
    v = lines.parity_vector(E)
    assert v["size"] == pytest.approx(0.3, abs=0.06)
    a, b = lines.frame_parity_offset(lines.detect_movie(fr, polarity="dark"))
    assert a == pytest.approx(0.3, abs=0.06) and b == pytest.approx(-0.3, abs=0.06)


def test_calm_frames_finds_a_restless_start():
    rng = np.random.default_rng(0)
    base = synth.render_lines(synth.SlowScene(n_frames=1), noise=0)[0][0]
    mov = np.stack([base + rng.normal(0, 12 if t < 20 else 3, base.shape) for t in range(120)])
    first, last, diff = lines.calm_frames(mov)
    assert 17 <= first <= 24 and last == 119 and len(diff) == 119


def test_existing_scene_as_lines_and_its_functions_unchanged():
    scene = synth.Scene(n_frames=3)
    before = scene.render(seed=3, with_truth=False)[0]
    fr, info = synth.render_lines(scene, with_truth=True, seed=3)
    assert fr.shape == before.shape and fr.min() >= 0 and fr.max() <= 255
    assert np.array_equal(before, scene.render(seed=3, with_truth=False)[0])
    assert np.array_equal(np.nan_to_num(info["truth"][1]), np.nan_to_num(scene.truth(1)))
    fe = lines.detect_lines(fr[0])
    assert set(np.unique(fe.polarity)) == {-1, 1}


# ---------------------------------------------------------------------- #
# following steps that touch
# ---------------------------------------------------------------------- #
def _frame(curves, shape=(120, 200)):
    """FrameEdges from (xy, normal) pairs (xy ordered as edgetrack.detect wants it)."""
    n = [len(c) for c, _ in curves]
    xy = np.concatenate([c for c, _ in curves]).astype(np.float32)
    nr = np.concatenate([np.broadcast_to(m, c.shape) for c, m in curves]).astype(np.float32)
    z = np.ones(len(xy), np.float32)
    start = np.concatenate([[0], np.cumsum(n)[:-1]]).astype(np.int64)
    fe = FrameEdges(xy=xy, normal=nr, strength=z, contrast=z, width=z, seg=np.repeat(np.arange(len(n)), n),
                    start=start, count=np.array(n, np.int64), closed=np.zeros(len(n), bool), shape=shape)
    fe.polarity, fe.kind = np.ones(len(n), np.int8), np.zeros(len(n), np.int8)
    return fe


def _row(y, x0=10, x1=190):
    x = np.arange(x1 - 1.0, x0 - 1.0, -1.0)
    return np.stack([x, np.full(len(x), float(y))], 1)


def test_neighbours_that_touch_keep_their_numbers():
    up = (0.0, -1.0)
    apart = [(_row(50), up), (_row(62), up)]
    # in some frames one curve runs along half of the first step and half of the second
    joined = [(np.concatenate([_row(62, 101, 190), _row(50, 10, 100)]), up), (_row(50, 101, 190), up),
              (_row(62, 10, 100), up)]
    E = [_frame(joined if t % 7 == 3 else apart) for t in range(40)]
    T = track_edges(E, slow_params(4, 1.0))
    assert len(T.tracks) == 2
    for t, fe in enumerate(T.edges):
        ids = T.seg_track[t][fe.seg]
        for y in (50, 62):
            assert len(np.unique(ids[fe.xy[:, 1] == y])) == 1
        assert len(fe.polarity) == fe.n_segments == len(fe.kind)
    assert all(np.nanmax(np.abs(v)) < 1e-3 for v in T.vn), "no speed is measured across to the neighbour"
    assert E[3].n_segments == 3, "the caller's edges are not changed"


def test_flickering_stretch_is_recognised():
    up = (0.0, -1.0)
    E = [_frame([(_row(50, 10, 190 if t % 12 < 5 else 90), up), (_row(90), up)]) for t in range(60)]
    assert len(track_edges(E, slow_params(4, 1.0)).tracks) == 2
    # the far half comes back on its own, 7 frames after it was lost
    E = [_frame([(_row(50, 10, 90), up)] + ([(_row(50, 99, 190), up)] if t % 12 < 5 else [])) for t in range(60)]
    T = track_edges(E, slow_params(4, 1.0))
    assert len(T.tracks) <= 2 and all(k.last >= 48 for k in T.tracks.values())


def test_left_out_frames_keep_the_time_scale():
    up = (0.0, -1.0)
    num = np.array([t for t in range(60) if t not in range(20, 26)])
    E = [_frame([(_row(80 - 0.1 * t), up)]) for t in num]
    T = track_edges(E, slow_params(4, 1.5), frames=num)
    assert np.allclose(np.concatenate(T.vn), 0.1, atol=2e-3)
    assert fit_tracks(T)["speed"].iloc[0] == pytest.approx(0.1, abs=1e-3)


def test_default_tracking_does_not_cut():
    p = TrackParams()
    assert p.beside == 0 and p.memory == 0 and not p.same_edge


# ---------------------------------------------------------------------- #
@pytest.mark.skipif(not os.path.exists(MOVIE), reason="the real movie is not here")
def test_real_movie_smoke():
    import cv2

    cap = cv2.VideoCapture(MOVIE)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 200)
    fr = np.stack([cv2.cvtColor(cap.read()[1], cv2.COLOR_BGR2GRAY) for _ in range(40)])
    cap.release()
    assert lines.estimate_scan_sign(fr)[0] == 1
    E = lines.detect_movie(fr)
    n = np.array([e.n_segments for e in E])
    assert 45 <= np.median(n) <= 110 and n.std() < 10
    w, r = recommend_window(E), recommend_search(E)
    T = track_edges(E, slow_params(w["window"], r["value"]), frames=np.arange(200, 240))
    tb = fit_tracks(T)
    long_ = tb[(tb.n_frames >= 36) & (tb.quality == "Good")]
    assert len(long_) >= 25
    assert long_.speed.abs().median() < 0.03 and long_.se.median() < 0.01
    # one edge per line: no two parallel edges closer than 2 px, bands apart
    fe = E[20]
    for s in np.flatnonzero(fe.kind == 0):
        sl = fe.segment(s)
        other = (fe.seg != s) & (fe.kind[fe.seg] == 0)
        d = np.hypot(*(fe.xy[sl][::3, None] - fe.xy[other][None]).transpose(2, 0, 1)).min(1)
        assert (d < 2.0).mean() < 0.2


def test_noisy_lines_lead_to_a_higher_sensitivity_not_to_nothing():
    # lines 8 x the per-pixel noise: none clears 6 x the curvature noise, so
    # sensitivity 1 found nothing in every frame and said nothing
    sc = synth.SlowScene(n_frames=6)
    frames, _ = synth.render_lines(sc, peak=48.0, noise=6.0)[:2]
    s = lines.movie_settings(frames)
    assert lines.detect_lines(frames[0], low=s["low"], high=s["high"]).n_points == 0  # the case
    assert s["found_at_sensitivity"] > 1.0
    assert s["recommended_sensitivity"] is not None and s["recommended_sensitivity"] > 1.0
    assert s["line_height"] is not None and s["clarity"] is not None
    got = lines.detect_movie(frames)  # default: takes the recommendation when nothing is found
    assert all(fe.n_segments >= len(sc.steps()) - 1 for fe in got)
    k, d = _owner(sc, got[0])
    assert np.sqrt(np.mean(d[np.abs(d) < 3] ** 2)) < 0.4
    assert len(set(k[np.abs(d) < 1.5])) == len(sc.steps())


def test_pure_noise_has_no_recommended_sensitivity():
    rng = np.random.default_rng(0)
    noise = np.clip(110 + rng.normal(0, 6, (8, 200, 200)), 0, 255)
    s = lines.movie_settings(noise)
    assert s["recommended_sensitivity"] is None and s["found_at_sensitivity"] is None
    assert sum(fe.n_points for fe in lines.detect_movie(noise)) == 0


def test_clear_lines_keep_sensitivity_one(still):
    s = still[3]
    assert s["found_at_sensitivity"] == 1.0 and s["recommended_sensitivity"] == 1.0
