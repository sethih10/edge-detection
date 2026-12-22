"""Server faults found by the interface review of 22 Dec (_work/review/ui), fixed in pipeline.py.

- The Overview sentence comes with a template and its speeds in px per frame, so
  that the page can say the same sentence in nm/s instead of computing its own.
- Point speeds whose window of +-lag frames is cut by the ends of the range are
  not measured (NaN): their half window gave a false common motion.
- A step is called advancing or retreating only when its speed stands 2 errors
  (the larger of the fit and the reading error) above zero, and never when it is
  faster than the farthest move looked for.
"""

import re

import numpy as np
import pytest

from edgetrack import Params, analyze, synth


@pytest.fixture(scope="module")
def lines_result():
    scene, frames, info = synth.make_slow_lines(seed=0, n_frames=80)
    return analyze(frames, Params())


def test_overview_template_says_the_same_sentence(lines_result):
    o = lines_result.overview()
    assert "template" in o and "values" in o and "digits" in o
    assert len(o["values"]) == len(o["digits"]) == len(re.findall(r"\{\d+\}", o["template"]))
    again = o["template"].replace("{unit}", "px per frame")
    for k, v in enumerate(o["values"]):
        again = again.replace("{%d}" % k, lines_result.speed_text(v, digits=o["digits"][k])[0])
    assert again == o["sentence"]
    # in nm/s: the template's numbers times the calibration, nothing computed again
    lines_result.params = lines_result.params.changed_by(dict(pixel_size=4.0, frame_interval=0.5))
    try:
        o2 = lines_result.overview()
        assert o2["template"] == o["template"] and np.allclose(o2["values"], o["values"])
        assert "nm/s" in o2["sentence"]
    finally:
        lines_result.params = lines_result.params.changed_by(dict(pixel_size=None, frame_interval=None))


def test_point_speeds_at_the_ends_of_the_range_are_not_measured(lines_result):
    tk = lines_result.tracking
    lag, T = tk.lag, len(tk.vn)
    assert T >= 2 * lag + 1
    for t in list(range(lag)) + list(range(T - lag, T)):
        assert np.all(np.isnan(tk.vn[t])), t
    middle = np.concatenate([tk.vn[t] for t in range(lag, T - lag)])
    assert np.isfinite(middle).mean() > 0.5


def test_sense_needs_two_errors_and_a_possible_speed(lines_result):
    t = lines_result.steps
    moving = t["sense"].isin(["advancing", "retreating"])
    err = np.fmax(t["se"].to_numpy(float), t["se_reading"].to_numpy(float))
    assert np.all(np.abs(t.loc[moving, "speed"]) >= 2 * err[moving.to_numpy()] - 1e-12)
    reach = lines_result.used["max_speed"]
    assert not np.any(moving & (t["speed"].abs() > reach))
    assert np.all(t.loc[moving, "speed"].abs() >= t.loc[moving, "limit"] - 1e-12)
