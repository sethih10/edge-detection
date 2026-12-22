"""Regression tests for the measurement review of 22 Dec (_work/review/measure).

One test per fixed defect:

- a followed step that holds part of a neighbouring line in some frames (a fork
  whose branches swap) gave displacement jumps of several px and wrong speeds,
  some marked Good;
- net displacement left out the first and last W frames (speeds over +-W
  frames are not measured there);
- two-level movies with noise or a 1-px blur, and noisy line movies, were
  called height images;
- a forced 'Black and white' on a grey movie gave growth notes and no warning;
- small speeds printed as 0.000000 and ranges with unequal digits;
- an out-of-range last frame gave a sentence without the setting's name;
- speeds by direction on small curved domains read low (normal chord too long);
- two findings judged wrong are pinned down too: non-finite pixels do not hide
  the lines, and the kymograph's picture trace uses the automatic track only
  as its seed.
"""

import numpy as np
import pandas as pd
import pytest

from edgetrack import Params, analyze, domains, kymo, lines, speed, synth
from edgetrack.detect import FrameEdges
from edgetrack.look import _g, recognise_kind
from edgetrack.measure import _displacement
from edgetrack.pipeline import SettingError
from edgetrack.track import Track, TrackParams, Tracking


# ---------------------------------------------------------------------- helpers
def _edges(polylines, shape=(200, 200)):
    """A FrameEdges from straight polylines, each a (N, 2) array with normal +x."""
    xy = np.concatenate(polylines).astype(np.float32)
    count = np.array([len(p) for p in polylines], np.int64)
    start = np.concatenate([[0], np.cumsum(count)[:-1]]).astype(np.int64)
    n = len(xy)
    nrm = np.tile(np.array([[1.0, 0.0]], np.float32), (n, 1))
    return FrameEdges(xy=xy, normal=nrm, strength=np.ones(n, np.float32), contrast=np.ones(n, np.float32),
                      width=np.full(n, np.nan, np.float32), seg=np.repeat(np.arange(len(count)), count).astype(np.int32),
                      start=start, count=count, closed=np.zeros(len(count), bool), shape=shape)


def _vline(x, y0, y1, rng, noise=0.1):
    """Points of a vertical line, ordered upwards: travel direction (n_y, -n_x) for the normal +x."""
    y = np.arange(y1, y0, -1.0)
    return np.column_stack([x + rng.normal(0, noise, len(y)), y])


def _forked_tracking(T=200, v=0.003, gap=12.0, handover=range(60, 90)):
    """Step 1: a vertical line at x = 50 + v t.  A second line 12 px to the right runs beside
    its upper half.  In the frames of ``handover`` the tracker gave the upper half of step 1 to
    the other line (as at a fork of 37_cropped.mp4): step 1 then holds the lower half of its own
    line and the upper half of the neighbour."""
    rng = np.random.default_rng(1)
    edges, seg_track = [], []
    for t in range(T):
        x = 50.0 + v * t
        lower, upper = _vline(x, 100, 190, rng), _vline(x, 10, 100, rng)
        other = _vline(x + gap, 10, 100, rng)
        if t in handover:
            edges.append(_edges([lower, other, upper]))
            seg_track.append(np.array([1, 1, 2]))
        else:
            edges.append(_edges([lower, upper, other]))
            seg_track.append(np.array([1, 1, 2]))
    tracks = {1: Track(1, 0, T - 1, "start", n_frames=T), 2: Track(2, 0, T - 1, "start", n_frames=T)}
    vn = [np.full(e.n_points, np.nan, np.float32) for e in edges]
    nxt = [np.full(e.n_points, -1, np.int64) for e in edges]
    return Tracking(edges=edges, vn=vn, nxt=nxt, seg_track=seg_track, tracks=tracks,
                    params=TrackParams(max_speed=1.5), lag=1), v


# ---------------------------------------------------------------------- blocker
def test_a_step_holding_part_of_another_line_keeps_its_speed():
    tk, v = _forked_tracking()
    d = speed.displacement_series(tk, 1)
    x = d["displacement"][np.isfinite(d["displacement"])]
    assert np.abs(np.diff(x)).max() < 0.6  # never a jump of px from one frame to the next
    tb = speed.fit_tracks(tk)
    row = tb[tb.step == 1].iloc[0]
    assert abs(row["speed"] - v) < max(3 * row["se"], 5e-4)
    # the rays that met the neighbour are left out: the frames are still measured
    assert np.isfinite(d["displacement"]).mean() > 0.95


def test_a_step_that_jumps_for_good_is_followed_in_pieces_and_not_good():
    """From frame 100 on, the whole step is another line 6 px away: the jump is a break,
    the pieces are joined, and the step is never Good."""
    rng = np.random.default_rng(2)
    T, v = 200, 0.004
    edges, seg_track = [], []
    for t in range(T):
        x = 50.0 + v * t + (6.0 if t >= 100 else 0.0)
        edges.append(_edges([_vline(x, 10, 190, rng)]))
        seg_track.append(np.array([1]))
    tk = Tracking(edges=edges, vn=[np.full(e.n_points, np.nan, np.float32) for e in edges],
                  nxt=[np.full(e.n_points, -1, np.int64) for e in edges], seg_track=seg_track,
                  tracks={1: Track(1, 0, T - 1, "start", n_frames=T)}, params=TrackParams(max_speed=1.5), lag=1)
    d = speed.displacement_series(tk, 1)
    assert len(d["breaks"]) == 1 and abs(d["breaks"][0] - 100.0) <= 1.0
    x = d["displacement"]
    assert np.abs(np.diff(x[np.isfinite(x)])).max() < 0.6  # levelled
    tb = speed.fit_tracks(tk)
    row = tb.iloc[0]
    assert row["quality"] != "Good" and "pieces" in row["reason"]
    assert abs(row["speed"] - v) < max(3 * row["se"], 1e-3)


def test_one_wrong_reading_is_left_out():
    rng = np.random.default_rng(3)
    T, v = 120, 0.005
    edges = []
    for t in range(T):
        x = 50.0 + v * t + (1.4 if t == 57 else 0.0)  # one frame read on something else
        edges.append(_edges([_vline(x, 10, 190, rng)]))
    tk = Tracking(edges=edges, vn=[np.full(e.n_points, np.nan, np.float32) for e in edges],
                  nxt=[np.full(e.n_points, -1, np.int64) for e in edges], seg_track=[np.array([1])] * T,
                  tracks={1: Track(1, 0, T - 1, "start", n_frames=T)}, params=TrackParams(max_speed=1.5), lag=1)
    d = speed.displacement_series(tk, 1)
    assert np.isnan(d["displacement"][57]) and d["breaks"] == []
    assert speed.fit_tracks(tk).iloc[0]["quality"] == "Good"


def test_followed_synthetic_lines_have_no_jumps():
    scene, frames, info = synth.make_slow_lines(seed=0, n_frames=80)
    r = analyze(frames, Params())
    for row in r.steps.to_dict("records"):
        if row["n_frames"] < 40:
            continue
        d = speed.displacement_series(r.tracking, row["step"])
        x = d["displacement"][np.isfinite(d["displacement"])]
        assert np.abs(np.diff(x)).max() < 1.0, row["step"]


# ---------------------------------------------------------------------- major
def test_net_displacement_counts_the_unmeasured_end_frames():
    # speeds over +-1 frame: none in the first and last frame, 0.5 px per frame between
    df = pd.DataFrame(dict(edge=1, frame=np.arange(6), speed_px_per_frame=[np.nan, .5, .5, .5, .5, np.nan]))
    assert _displacement(df)[-1] == pytest.approx(2.5)
    df = pd.DataFrame(dict(edge=1, frame=np.arange(30), speed_px_per_frame=[np.nan] * 3 + [0.5] * 24 + [np.nan] * 3))
    assert _displacement(df)[-1] == pytest.approx(14.5)


def test_net_displacement_of_slow_lines_matches_their_motion():
    scene, frames, info = synth.make_slow_lines(seed=0, n_frames=80)
    r = analyze(frames, Params())
    assert r.tracking.lag > 1 and np.all(np.isnan(r.tracking.vn[0]))  # the end frames have no point speed
    s = r.summary.set_index("edge")
    t = r.steps.set_index("step")
    good = t[(t.n_frames >= 70) & (t.quality == "Good")]
    assert len(good)
    for k, row in good.iterrows():
        life = row["last_frame"] - row["first_frame"]
        assert s.loc[k, "net_displacement_px"] == pytest.approx(row["speed"] * life, abs=0.1 + 0.1 * abs(row["speed"]) * life)


def _two_level(noise, T=12, seed=0, blur=0.0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:160, 0:160]
    out = []
    for t in range(T):
        m = np.zeros((160, 160), bool)
        for cx, cy in ((40, 50), (110, 60), (70, 120)):
            m |= (xx - cx) ** 2 / (8 + t) ** 2 + (yy - cy) ** 2 / (5 + 0.5 * t) ** 2 < 1
        f = np.where(m, 40.0, 210.0)
        if blur:
            from scipy.ndimage import gaussian_filter
            f = gaussian_filter(f, blur)
        out.append(f + rng.normal(0, noise, f.shape))
    return np.clip(np.stack(out), 0, 255).astype(np.float32)


@pytest.mark.parametrize("noise,blur", [(0, 0), (10, 0), (20, 0), (6, 0.5)])
def test_noisy_or_blurred_two_level_movies_are_black_and_white(noise, blur):
    assert recognise_kind(_two_level(noise, blur=blur))[0] == "domains"


def test_noisy_line_movie_stays_lines_and_height_demo_stays_height():
    sc, frames, info = synth.make_slow_lines(seed=0, n_frames=30)
    f = frames.astype(np.float32)
    peak = float(np.percentile(np.abs(f - np.median(f)), 99.9))  # height of the lines above the grey
    noisy = f + np.random.default_rng(0).normal(0, peak / 4.0, f.shape)  # signal to noise 4
    assert recognise_kind(frames)[0] == "lines"
    assert recognise_kind(noisy.astype(np.float32))[0] == "lines"
    scene = synth.Scene(n_frames=20)
    for nz in (0.0, 0.2):
        assert recognise_kind(scene.render(noise=nz, seed=5)[0])[0] == "height"


# ---------------------------------------------------------------------- minor
def test_forced_black_and_white_on_a_grey_movie_says_so():
    sc, frames, info = synth.make_slow_lines(seed=0, n_frames=20)
    r = analyze(frames, Params(kind="domains"))
    text = " ".join(n["text"] for n in r.notes)
    assert "not a two-level movie" in text and "hardly changes" in text
    assert "one-sided" not in text and "bursts" not in text


def test_small_numbers_are_never_printed_as_zero_and_ranges_share_their_digits():
    assert _g(3.4e-7, 2) == "0.00000034"
    assert _g(9.6e-5, 1) == _g(1.04e-4, 1) == "0.0001"
    sc, frames, info = synth.make_slow_lines(seed=0, n_frames=40)
    r = analyze(frames, Params(pixel_size=0.0025, unit="um", frame_interval=2.0))
    m = r.methods()
    assert "0.000000" not in m and "cannot be told from zero" in m


def test_out_of_range_last_frame_names_the_setting():
    frames = synth.make_slow_lines(seed=0, n_frames=12)[1]
    with pytest.raises(SettingError) as e:
        analyze(frames, Params(first=0, last=999))
    assert str(e.value).startswith("Last frame must be a whole number from 0 to 11")


def test_speed_by_direction_of_small_curved_domains():
    """Ellipses of 6 to 25 px grown at 0.12 and 0.05 px per frame along x and y.  The mean speed
    of the fronts facing along the axes must be right: smoothing the speeds along the front mixed
    directions on such small domains and read the fast fronts 13 % low and the slow ones high."""
    T = 80
    yy, xx = np.mgrid[0:200, 0:200].astype(np.float32)
    frames = []
    for t in range(T):
        m = np.zeros((200, 200), bool)
        for cx, cy in ((50, 50), (150, 60), (60, 150), (150, 150)):
            a, b = 6 + 0.12 * t, 3 + 0.05 * t
            m |= ((xx - cx) / a) ** 2 + ((yy - cy) / b) ** 2 < 1
        frames.append(np.where(m, 30, 220).astype(np.uint8))
    R = domains.analyze_domains(np.stack(frames), dict(hold_still="off"))
    bd = R.by_direction.set_index("direction_deg")["speed_px_per_frame"]
    for deg, truth in ((0.0, 0.12), (180.0, 0.12), (90.0, 0.05), (270.0, 0.05)):
        assert bd.loc[deg] == pytest.approx(truth, rel=0.06), deg
    assert R.direction["speed_fast"] / R.direction["speed_slow"] == pytest.approx(0.12 / 0.05, rel=0.12)


def test_non_finite_pixels_do_not_hide_lines():
    """Report judged wrong: the zero came from a 64 x 64 crop without lines, not from inf."""
    frames = synth.make_slow_lines(seed=0, n_frames=6)[1].astype(np.float32)
    base = [e.n_points for e in lines.detect_movie(frames)]
    bad = frames.copy()
    bad[:, :, 3] = np.inf
    bad[:, 7, :] = -np.inf
    got = [e.n_points for e in lines.detect_movie(bad)]
    assert min(got) > 0.9 * min(base)


def test_picture_trace_uses_the_automatic_track_only_as_seed():
    """Report judged wrong: follow_trace follows its own previous row, not the automatic track."""
    scene, frames, info = synth.make_slow_lines(seed=0, n_frames=60)
    r = analyze(frames, Params())
    H, W = frames.shape[1:]
    line = (5.0, H / 2, W - 6.0, H / 2)
    kg = kymo.kymograph(frames, line)
    traces = [tr for tr in kymo.tracks_on_line(r.tracking, line) if tr["kind"] == 0 and tr["polarity"] != 0]
    assert traces
    tr = traces[0]
    mid = len(tr["frame"]) // 2
    moved = dict(tr, s=tr["s"] + np.where(np.arange(len(tr["s"])) == mid, 0.0, 30.0))  # all but the seed far off
    a, b = kymo.follow_trace(kg, tr), kymo.follow_trace(kg, moved)
    assert np.array_equal(a["s"], b["s"])
