"""Two-level movies: known answers from synthetic domains, and a short run on
the real movie.  Tolerances are stated where they are used."""

from pathlib import Path

import numpy as np
import pytest

from edgetrack import domains as D
from edgetrack.synth_domains import make_domains

REAL = Path(__file__).resolve().parents[1] / "31.avi"


def _truth_in_view(res, truth, scene):
    """Coverage and boundary length of exactly the piece of sample measured."""
    off = truth["shift"][res.first]
    x0, y0, x1, y1 = res.common_view
    rect = (x0 - off[0], y0 - off[1], x1 - off[0], y1 - off[1])
    t = np.arange(res.first, res.last + 1)
    cov = np.array([scene.coverage_in(k, *rect) for k in t])
    length = np.array([scene.boundary_in(k, *rect) for k in t])
    return t, cov, length, (x1 - x0) * (y1 - y0), rect


def _path_error(res, truth):
    s = truth["shift"] - truth["shift"][res.first]
    return np.hypot(*(res.shift - s)[res.first:res.last + 1].T)


@pytest.fixture(scope="module")
def drifting():
    frames, truth, scene = make_domains()  # moves 0.26 px per frame, grows along 60 degrees
    return frames, truth, scene, D.analyze_domains(frames)


# ---------------------------------------------------------------------- #
# small parts
# ---------------------------------------------------------------------- #
def test_two_level_report_says_yes_and_no():
    frames, _, _ = make_domains(n_frames=40)
    rep = D.two_level_report(frames)
    assert rep["is_two_level"] and rep["domain"] == "dark"
    assert 100 < rep["threshold"] < 155
    ramp = np.tile(np.linspace(0, 255, 64), (6, 64, 1))
    assert not D.two_level_report(ramp)["is_two_level"]
    assert not D.two_level_report(np.zeros((5, 20, 20)))["is_two_level"]


def test_masks_follow_the_choice_of_domain():
    frames = np.zeros((4, 10, 10), np.uint8)
    frames[:, :, 5:] = 200
    assert D.to_masks(frames, domain="dark")[0][0, 0, 0]
    assert not D.to_masks(frames, domain="bright")[0][0, 0, 0]
    with pytest.raises(ValueError):
        D.to_masks(frames, domain="grey")


def test_despeckle_removes_specks_and_holes_but_not_border_pieces():
    m = np.zeros((40, 40), bool)
    m[10:30, 10:30] = True
    m[20, 20] = False  # pin-hole
    m[3, 3:5] = True  # speck
    m[0, 30:32] = True  # cut by the border
    out = D.despeckle(m, 6)
    assert out[20, 20] and not out[3, 3] and out[0, 30]
    assert out.sum() == 402


def test_outline_of_a_disc():
    yy, xx = np.mgrid[:80, :90]
    for inside, sign in ((True, 1), (False, -1)):  # a domain, and a hole in a domain
        mask = (np.hypot(xx - 45.3, yy - 40.6) < 20) == inside
        e = D.outline(mask)
        assert e.n_segments == 1 and e.closed[0]
        r = e.xy - (45.3, 40.6)
        assert abs(np.hypot(*r.T).mean() - 20) < 0.2  # px
        radial = (e.normal * r).sum(1) / np.hypot(*r.T)
        assert (sign * radial > 0.9).all()  # out of the domain
        x, y = e.xy.T  # the domain is on the left when walking along the line
        area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
        assert np.sign(area) == -sign


def test_outline_is_cut_at_the_border():
    mask = np.zeros((50, 60), bool)
    mask[:, :30] = True
    e = D.outline(mask)
    assert e.n_segments == 1 and not e.closed[0]
    np.testing.assert_allclose(e.xy[:, 0], 29.5, atol=0.05)
    np.testing.assert_allclose(e.normal, [[1, 0]] * e.n_points, atol=1e-3)


def test_fast_front_is_measured_and_a_merging_one_is_not():
    """A front that jumps 9 px counts in full; where two fronts have met there is
    no speed (and certainly not the distance to some other boundary)."""
    n, w = 41, 8
    soft = np.zeros((n, 80, 120), np.uint8)
    for k in range(n):
        soft[k, :, :40 + (9 if k >= 20 else 0)] = 255
    rects = np.array([[0, 80, 0, 120]] * n)
    xy = np.column_stack([np.full(20, 44.0), np.arange(30.0, 50.0)])
    nrm = np.tile([1.0, 0.0], (20, 1))
    v = D._front_speed(soft, rects, 20, xy, nrm, w, 12.0)
    np.testing.assert_allclose(v, 9 / (w + 1), atol=0.02)
    back = D._front_speed(soft[::-1], rects, 20, xy, nrm, w, 12.0)
    np.testing.assert_allclose(back, -9 / (w + 1), atol=0.02)
    soft[:, :, 46:51] = 255  # another domain on the other side of the gap
    v = D._front_speed(soft, rects, 20, xy, nrm, w, 12.0)
    assert np.isnan(v).all()


def test_fits_return_the_law():
    t = np.arange(20, 320)
    line = D.fit_line(t, 0.1 + 0.002 * t)
    assert line["b"] == pytest.approx(0.002) and line["half_time"] == pytest.approx(200)
    y = D.avrami(t, 0.006, 2.5, 5.0) + np.random.default_rng(0).normal(0, 0.003, len(t))
    f = D.fit_avrami(t, y)
    assert f["n"] == pytest.approx(2.5, abs=0.3)
    assert f["half_time"] == pytest.approx(5 + np.log(2) ** (1 / 2.5) / 0.006, abs=2)
    assert f["n_low"] <= f["n"] <= f["n_high"]
    assert D.fit_avrami(t, y, n=2.5)["n"] == 2.5


def test_usable_range_leaves_out_the_jump_and_the_closing():
    cov = np.r_[0.1 + 0.001 * np.arange(300), 0.4 + 0.02 * np.arange(1, 29), np.full(12, 0.99)]
    step = np.full(len(cov), 0.2)
    step[1:9] = 4.0
    first, last, why = D.usable_range(cov, step)
    assert first == 9 and 290 <= last <= 302
    assert len(why) >= 2


def test_settings():
    with pytest.raises(ValueError):
        D.DomainSettings.of(dict(nonsense=1))
    with pytest.raises(ValueError):
        D.DomainSettings.of(dict(hold_still="maybe")).validate()
    s = D.DomainSettings.of(dict(vote=4, window="auto", hold_still=True)).validate()
    assert s.vote == 5 and s.window is None and s.hold_still == "automatic"


# ---------------------------------------------------------------------- #
# a drifting movie with known answers
# ---------------------------------------------------------------------- #
def test_picture_path(drifting):
    _, truth, _, res = drifting
    assert res.held_still
    err = _path_error(res, truth)
    assert np.sqrt((err ** 2).mean()) < 0.5 and err.max() < 1.0  # px, over 160 frames
    s = truth["shift"]
    assert res.picture["px_total"] == pytest.approx(np.hypot(*(s[-1] - s[0])), abs=1.0)
    assert res.picture["px_per_frame"] == pytest.approx(
        np.median(np.hypot(*np.diff(s, axis=0).T)), rel=0.15)


def test_coverage_rate_and_front_speed(drifting):
    _, truth, scene, res = drifting
    t, cov, length, area, _ = _truth_in_view(res, truth, scene)
    got = res.frames.iloc[t]
    assert np.abs(got["coverage"] - cov).max() < 0.006  # of the view
    assert res.line["b"] == pytest.approx(np.polyfit(t, cov, 1)[0], rel=0.03)
    assert np.mean(got["boundary_px"] / length) == pytest.approx(1.0, abs=0.04)
    v = (cov[-1] - cov[0]) * area / np.trapezoid(length)
    assert res.summary["front_speed"] == pytest.approx(v, rel=0.05)
    # the same number by the other route, point by point
    assert res.summary["front_speed_points"] == pytest.approx(v, rel=0.08)


def test_speed_by_direction(drifting):
    _, _, scene, res = drifting
    assert res.by_direction_reliable
    tab = res.by_direction[res.by_direction["n_points"] > 300]
    err = tab["speed_px_per_frame"] - scene.speed(tab["direction_deg"])
    assert np.abs(err).max() < 0.03  # px per frame; true speeds are 0.08 .. 0.20
    d = res.direction
    assert abs((d["fast_axis_deg"] - scene.direction + 90) % 180 - 90) < 6  # degrees
    assert d["speed_fast"] / d["speed_slow"] > 1.6
    assert d["one_sided"] < 0.01


def test_domains_and_events(drifting):
    _, truth, scene, res = drifting
    rect = _truth_in_view(res, truth, scene)[-1]
    born = scene.appeared_in(res.first, res.last, *rect)
    assert abs(res.summary["n_appeared"] - born) <= 2
    ev, dom = res.events, res.domains
    assert set(ev["event"]) <= {"appear", "enter", "merge", "vanish", "leave"}
    merges = ev[ev["event"] == "merge"]
    assert len(merges) == res.summary["n_merged"] == (dom["ended"] == "merged").sum() > 0
    assert merges["into"].isin(dom["domain"]).all()
    last = res.domain_areas[res.domain_areas["frame"] == res.last]
    assert (dom["last_frame"] == res.last).sum() == len(last)
    # areas of the followed domains add up to the coverage
    x0, y0, x1, y1 = res.common_view
    assert last["area_px2"].sum() / ((x1 - x0) * (y1 - y0)) == pytest.approx(
        res.summary["coverage_last"], abs=0.003)


def test_outlines_fit_the_frames(drifting):
    _, truth, scene, res = drifting
    t = 100
    e = res.edges[t]
    assert e.n_points == len(res.vn[t]) and e.n_segments == len(res.seg_domain[t])
    phi = scene.sdf(float(t), np.arange(-40.0, 290.0), np.arange(-40.0, 270.0))
    p = np.rint(e.xy - truth["shift"][t] + 40).astype(int)
    near = np.abs(phi[p[:, 1], p[:, 0]])
    assert np.median(near) < 0.8 and np.mean(near < 2) > 0.97  # px from the true front
    just_in = np.rint(e.xy - 2 * e.normal).astype(int).clip(0, [239, 219])
    assert res.mask(t)[just_in[:, 1], just_in[:, 0]].mean() > 0.97
    pts = res.points_table([t])
    assert len(pts) == e.n_points
    assert set(res.tables()) >= {"domain_frames", "domain_fits", "domains", "domain_events"}


def test_not_held_still_is_flagged(drifting):
    frames, _, _, res = drifting
    off = D.analyze_domains(frames, dict(hold_still="off"))
    assert not off.held_still and not off.by_direction_reliable
    assert "hold_still" in off.changed
    assert any("not held still" in n for n in off.notes)
    # area-based numbers hardly care
    assert off.summary["front_speed"] == pytest.approx(res.summary["front_speed"], rel=0.25)


def test_recommendations_are_complete(drifting):
    res = drifting[-1]
    rec = res.recommended
    assert set(rec) == set(D.DomainSettings._AUTO)
    assert all(r["why"].strip().endswith(".") for r in rec.values())
    assert res.changed == [] and res.settings["window"] == rec["window"]["value"]


def test_preview_agrees_with_the_full_run(drifting):
    frames, _, _, res = drifting
    look = D.look_domains(frames)
    e, mask = D.outline_frame(frames, 80, look=look)
    full = res.edges[80].xy
    d = np.sqrt(((e.xy[:, None] - full[None]) ** 2).sum(-1)).min(1)
    assert np.percentile(d, 95) < 1.3  # points are 2 px apart, so up to 1 px is nothing
    # masks are drawn on whole pixels, each up to half a pixel off: thin rims differ
    assert np.mean(mask != res.mask(80)) < 0.01
    assert abs(e.n_points - res.edges[80].n_points) <= 0.02 * e.n_points + 5
    e2, _ = D.outline_frame(frames, 80)  # nothing known about the movie
    assert abs(e2.n_points - e.n_points) <= 0.1 * e.n_points


def test_progress_and_stop(drifting):
    frames = drifting[0]
    seen = []

    class Stop(Exception):
        pass

    def progress(stage, fraction):
        seen.append((stage, fraction))
        if fraction > 0.5:
            raise Stop

    with pytest.raises(Stop):
        D.analyze_domains(frames[:80], progress=progress)
    f = [s[1] for s in seen]
    assert f == sorted(f) and len({s[0] for s in seen}) >= 4


# ---------------------------------------------------------------------- #
# other movies
# ---------------------------------------------------------------------- #
def test_bright_domains_after_a_jump():
    frames, truth, _ = make_domains(dark_domains=False, seed=3, jump=25.0)
    res = D.analyze_domains(frames)
    assert res.report["domain"] == "bright"
    assert 4 <= res.first <= 20
    assert _path_error(res, truth).max() < 1.0


def test_steady_picture_is_left_alone():
    frames, _, _ = make_domains(drift=(0.0, 0.0), wander=0.0, seed=2)
    look = D.look_domains(frames)
    assert look.recommended["hold_still"]["value"] == "off"
    assert np.abs(look.shift).max() < 0.6


def test_avrami_exponent_of_simultaneous_nuclei():
    """All domains born together: the law is 1 - exp(-(k (t - t0))^2)."""
    frames, _, scene = make_domains(
        nucleation=0.0, n_start=40, width=400, height=360, n_frames=200, drift=(0.1, 0.0))
    res = D.analyze_domains(frames)
    true = scene.avrami()
    assert res.avrami["n"] == pytest.approx(2.0, abs=0.35)
    assert res.avrami["half_time"] == pytest.approx(true["half_time"], rel=0.12)


def test_one_sided_bursts_are_not_taken_for_drift():
    frames, truth, scene = make_domains(
        burst_share=0.5, burst_direction=135.0, seed=6, speed_long=0.03, speed_short=0.015,
        t_start=-250.0, n_start=20, nucleation=0.0, width=300, height=300)
    res = D.analyze_domains(frames)
    assert np.sqrt((_path_error(res, truth) ** 2).mean()) < 0.7
    assert abs((res.direction["one_sided_deg"] - 135 + 180) % 360 - 180) < 15  # degrees
    assert res.direction["one_sided"] > 0.02
    assert res.summary["growth_by_fastest_5pct"] > 0.35
    assert any("one-sided" in n for n in res.notes)


@pytest.mark.skipif(not REAL.exists(), reason="31.avi is not here")
def test_real_movie_60_frames():
    cv2 = pytest.importorskip("cv2")
    cap = cv2.VideoCapture(str(REAL))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 280)
    frames = np.stack([cap.read()[1][..., 0] for _ in range(60)])
    cap.release()
    res = D.analyze_domains(frames)
    s = res.summary
    assert res.report["is_two_level"] and res.report["domain"] == "dark"
    assert res.held_still and 0.1 < s["picture_px_per_frame"] < 0.4
    assert 0.32 < s["coverage_first"] < s["coverage_last"] < 0.44
    assert 0.005 < s["front_speed"] < 0.04
    assert 40 < s["domains_first"] < 100
    assert np.isfinite(res.vn[30]).mean() > 0.9


# ---------------------------------------------------------------------- #
# regressions found by the independent check
# ---------------------------------------------------------------------- #
def _growing_discs(speed, T, size=160, seed=5, n=5, start=12.0, noise=6.0):
    """Separate discs growing at ``speed`` px per frame in every direction
    (isotropic), centres at random sub-pixel places on a coarse grid so that
    they never meet."""
    rng = np.random.default_rng(seed)
    g = int(np.ceil(np.sqrt(n)))
    cell = size / g
    k = rng.permutation(g * g)[:n]
    cx = (k % g + 0.5) * cell + rng.uniform(-2, 2, n)
    cy = (k // g + 0.5) * cell + rng.uniform(-2, 2, n)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    out = np.empty((T, size, size), np.uint8)
    for t in range(T):
        r = start + speed * t
        m = np.zeros((size, size), bool)
        for x, y in zip(cx, cy):
            m |= (xx - x) ** 2 + (yy - y) ** 2 <= r * r
        img = np.where(m, 40.0, 210.0) + rng.normal(0, noise, m.shape)
        out[t] = np.clip(img, 0, 255).astype(np.uint8)
    return out


def test_isotropic_growth_has_no_notches_on_the_pixel_grid():
    # before: bins at 0/90/180/270 read 20 % low (medians 50 %), their
    # neighbours 12-20 % high, slowest_deg on a grid axis
    frames = _growing_discs(0.05, 120, size=200, n=9)  # radius 12 -> 18 px
    res = D.analyze_domains(frames, dict(window=3, direction_bins=24))
    tab = res.by_direction
    deg = tab["direction_deg"].to_numpy()
    axis = np.isin(deg, [0, 90, 180, 270])
    v = tab["speed_px_per_frame"].to_numpy()
    assert np.abs(v / 0.05 - 1).max() < 0.12
    assert abs(v[axis].mean() / v[~axis].mean() - 1) < 0.06
    med = tab["median_px_per_frame"].to_numpy()
    assert med[axis].mean() / 0.05 > 0.8  # was 0.4-0.5
    d = res.direction
    assert d["elongation"] < 0.003 and d["one_sided"] < 0.003
    # from the fitted curve, not a single bin: not pinned to a bin centre
    assert d["fastest_deg"] == int(d["fastest_deg"]) and 0 <= d["fastest_deg"] < 360


def test_normals_over_a_chord_follow_the_front_not_the_stairs():
    yy, xx = np.mgrid[0:200, 0:200]
    disc = (xx - 100.3) ** 2 + (yy - 99.6) ** 2 <= 70.0 ** 2
    fe = D.outline(disc)
    true = np.degrees(np.arctan2(-(fe.xy[:, 1] - 99.6), fe.xy[:, 0] - 100.3)) % 360
    got = np.degrees(np.arctan2(-fe.normal[:, 1], fe.normal[:, 0])) % 360
    err = (got - true + 180) % 360 - 180
    assert np.abs(err).max() < 2.5  # degrees; the stair under one point is off by up to ~10


def test_missing_pixels_do_not_spoil_a_two_level_movie():
    frames = _growing_discs(0.1, 30, size=120, n=4)
    clean = D.analyze_domains(frames).summary
    for what in ("one", "stripe", "inf"):
        x = frames.astype(np.float32)
        if what == "one":
            x[:, 0, 0] = np.nan
        elif what == "stripe":
            x[:, 50:56, :] = np.nan
        else:
            x[:, :, 30] = np.inf
        rep = D.two_level_report(x)
        assert rep["is_two_level"] and rep["domain"] == "dark", what
        got = D.analyze_domains(x).summary
        assert got["coverage_last"] == pytest.approx(clean["coverage_last"], abs=0.01), what
        assert got["front_speed"] == pytest.approx(clean["front_speed"], rel=0.1), what


def test_vote_is_capped_to_the_movie():
    frames = _growing_discs(0.1, 40, size=100, n=4)
    res = D.analyze_domains(frames, dict(vote=121))
    assert res.settings["vote"] <= 40 // 4
    assert any("vote over 121 frames" in n for n in res.notes)
    plain = D.analyze_domains(frames, dict(vote=1))
    assert res.summary["rate_per_frame"] == pytest.approx(plain.summary["rate_per_frame"], rel=0.1)


def test_share_of_the_fastest_points_stays_a_share():
    rng = np.random.default_rng(0)
    even = rng.normal(0.05, 0.01, 2000)
    assert 0.05 < D._fastest_share(even) < 0.1
    mixed = np.concatenate([rng.normal(-0.02, 0.01, 1000), rng.normal(0.05, 0.01, 1000)])
    s = D._fastest_share(mixed)
    assert 0 < s <= 1  # was sum(top) / sum(all) > 1
    assert np.isnan(D._fastest_share(rng.normal(0.0, 0.05, 2000)))  # no net growth
    assert np.isnan(D._fastest_share(even[:50]))
