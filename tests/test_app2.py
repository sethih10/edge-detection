"""EdgeTrack 2: every call of the server (``_work/spec/api.md``) on small synthetic movies.

The server runs in this process on a free port; every call goes through urllib.
"""

import base64
import json
import os
import shutil
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from edgetrack import synth
from edgetrack.app import Session, _handler
from edgetrack.synth_domains import make_domains

TOKEN = "t0k"


def _call(base, path, body=None, raw=None, token=TOKEN):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(base + path, data=data, method="POST" if data is not None else "GET")
    if token:
        req.add_header("X-EdgeTrack-Token", token)
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            got, code, ctype = r.read(), r.status, r.headers.get("Content-Type", "")
    except urllib.error.HTTPError as e:
        got, code, ctype = e.read(), e.code, e.headers.get("Content-Type", "")
    return code, (json.loads(got) if ctype.startswith("application/json") else got)


def _wait(base, limit=120):
    t0 = time.time()
    while time.time() - t0 < limit:
        st = _call(base, "/api/progress")[1]
        if not st["busy"]:
            return st
        time.sleep(0.05)
    raise AssertionError("the job did not end")


@pytest.fixture(scope="module")
def movies(tmp_path_factory):
    import tifffile

    d = tmp_path_factory.mktemp("movies")
    _, lines, _ = synth.make_slow_lines(seed=0, n_frames=60)
    tifffile.imwrite(d / "lines.tif", np.clip(lines, 0, 255).astype(np.uint8))
    _, long, _ = synth.make_slow_lines(seed=1, n_frames=240)
    tifffile.imwrite(d / "long.tif", np.clip(long, 0, 255).astype(np.uint8))
    dom, truth, _ = make_domains(n_frames=60)
    tifffile.imwrite(d / "domains.tif", np.clip(dom, 0, 255).astype(np.uint8))
    return d


@pytest.fixture()
def server(movies):
    session = Session(start_dir=str(movies), legacy=False)
    httpd = __import__("http.server", fromlist=["ThreadingHTTPServer"]).ThreadingHTTPServer(
        ("127.0.0.1", 0), _handler(session, TOKEN))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        yield base, session, movies
    finally:
        session.cancel()
        httpd.shutdown()
        httpd.server_close()
        if session.tmp:
            shutil.rmtree(session.tmp, ignore_errors=True)


def test_token_page_and_listing(server):
    base, session, d = server
    assert _call(base, "/", token=None)[0] == 403
    assert _call(base, "/api/state", token=None)[0] == 403
    assert _call(base, "/api/state", token="wrong")[0] == 403
    code, page = _call(base, f"/?token={TOKEN}", token=None)
    assert code == 200 and page.startswith(b"<!DOCTYPE html>")
    from edgetrack.viewer import has_new_page

    if has_new_page():
        assert b'<script id="edgetrack-app" type="application/json">' in page
        assert b'<link rel="stylesheet"' not in page and b'src="app.js"' not in page
        app = page.split(b'<script id="edgetrack-app" type="application/json">')[1].split(b"</script>")[0]
        assert json.loads(app)["token"] == TOKEN
    code, ls = _call(base, "/api/ls?dir=" + str(d))
    assert code == 200 and {"lines.tif", "domains.tif"} <= {e["name"] for e in ls["entries"]}
    code, st = _call(base, "/api/state")
    assert code == 200 and st["movie"] is None and st["look"] is None and st["result"] is None
    assert _call(base, "/api/result")[0] == 400
    assert _call(base, "/api/frame?i=0")[0] == 400
    assert _call(base, "/api/nothing")[0] == 404


def test_lines_movie_through_every_call(server, tmp_path):
    base, session, d = server
    code, ans = _call(base, "/api/open", {"path": str(d / "nope.tif")})
    assert code == 400 and "no file" in ans["error"]
    code, ans = _call(base, "/api/open", {"path": str(d / "lines.tif")})
    assert code == 200 and ans == {"ok": True, "job": "open"}
    st = _wait(base)
    assert st["error"] is None and st["job"] == "open"
    code, s = _call(base, "/api/state")
    assert s["movie"]["name"] == "lines.tif" and s["movie"]["n_frames"] == 60 and s["movie"]["width"] == 260
    look = s["look"]
    assert look["kind"] == "lines" and len(look["change"]) == 60 and look["recommended"]["lag"]["why"]
    assert set(s["settings"]) >= {"kind", "lag", "sensitivity", "between", "pixel_size", "unit", "frame_interval"}
    assert all(v is None for k, v in s["settings"].items() if k != "unit")
    assert s["used"]["kind"] == "lines" and s["changed"] == [] and s["used_frames"] == 60
    # frames
    code, img = _call(base, "/api/frame?i=30&view=original")
    assert code == 200 and img[:2] == b"\xff\xd8"
    code, img = _call(base, "/api/frame?i=30&view=prepared&w=130")
    assert code == 200 and img[:2] == b"\xff\xd8"
    assert _call(base, "/api/frame?i=999")[0] == 400
    # preview: stored, not stored, and the overlay frame
    code, pv = _call(base, "/api/preview", {"i": 30, "seq": 1})
    assert code == 200 and pv["count"] == pv["count_recommended"] and pv["noun"] == "edges" and pv["seq"] == 1
    fr = pv["frame"]
    xy = np.frombuffer(base64.b64decode(fr["xy"]), "<i2").reshape(2, -1) / pv["coord_scale"]
    assert xy.shape[1] == fr["n"] and xy[0].max() <= 260 and len(fr["segs"][0]) == 6
    assert pv["milliseconds"] < 1000
    code, pv2 = _call(base, "/api/preview", {"i": 30, "settings": {"min_length": 60}, "store": False})
    assert code == 200 and pv2["count"] < pv["count"] and pv2["settings"] is None
    assert _call(base, "/api/state")[1]["settings"]["min_length"] is None
    code, pv3 = _call(base, "/api/preview", {"i": 30, "settings": {"sensitivity": 0.6}})
    assert pv3["settings"]["changed"] == ["sensitivity"] and pv3["count_recommended"] == pv["count"]
    # settings: refused with the name of the setting, nothing changed
    code, ans = _call(base, "/api/settings", {"settings": {"lag": 0}})
    assert code == 400 and ans["setting"] == "lag"
    code, ans = _call(base, "/api/settings", {"settings": {"sensitivity": None, "image_width": 520, "frame_interval": "1/2"}})
    assert code == 200 and ans["changed"] == [] and ans["settings"]["pixel_size"] == 2.0
    assert ans["settings"]["frame_interval"] == 0.5 and ans["look_started"] is False
    # run
    code, ans = _call(base, "/api/run", {"settings": {}})
    assert code == 200 and ans["job"] == "run"
    st = _wait(base)
    assert st["error"] is None and st["has_result"]
    code, s = _call(base, "/api/state")
    assert s["result"]["up_to_date"] and s["result"]["frames"] == 60
    code, pl = _call(base, "/api/result")
    assert code == 200 and pl["format"] == 2 and pl["kind"] == "lines" and len(pl["steps"]) == 9
    assert pl["used_frames"] == list(range(60)) and len(pl["overlay"]["frames"]) == 60
    assert pl["images"] is None and pl["csv"] is None and "steps.csv" in [f["name"] for f in pl["files"]]
    assert pl["settings"]["pixel_size"] == 2.0 and "One pixel is 2 nm" in pl["methods"]
    step = max(pl["steps"], key=lambda q: q["n"])
    # series, also for another range
    code, se = _call(base, "/api/series", {"step": step["id"], "i": 30})
    assert code == 200 and len(se["frame"]) == len(se["position"]) == 60 and se["along"]["i"] == 30
    assert abs(se["speed"] - step["speed"]) < 1e-6
    code, se2 = _call(base, "/api/series", {"step": step["id"], "between": [10, 40]})
    assert se2["between"] == [10, 40] and se2["n"] == 31
    assert _call(base, "/api/series", {"step": 9999})[0] == 400
    # kymograph across both trains
    code, ky = _call(base, "/api/kymograph", {"line": [20, 100, 240, 100], "i": 30, "width": 5})
    assert code == 200 and ky["image"]["columns"] == 60 and ky["frames"] == list(range(60))
    assert base64.b64decode(ky["image"]["data"])[:4] == b"\x89PNG"
    assert ky["rows"] and len(ky["rows"]) == len(ky["tracks"]) and ky["train"]["n"] >= 5
    for row in ky["rows"]:
        if row["fitted"] is not None and row["automatic"] is not None and row["frames"] >= 50:
            assert abs(row["automatic"] - row["fitted"]) < 3 * (row["automatic_se"] + row["fitted_se"]) + 0.002
    assert ky["rate"]["nm_per_s"] is not None  # a frame interval is set
    assert _call(base, "/api/kymograph", {"line": [1, 1, 2, 1]})[0] == 400
    # a changed setting marks the result as made with earlier settings
    code, ans = _call(base, "/api/settings", {"settings": {"sensitivity": 1.3}})
    assert ans["result"]["up_to_date"] is False and ans["result"]["changed_since"] == ["sensitivity"]
    code, ans = _call(base, "/api/settings", {"settings": {"step_height": 0.5}})
    assert ans["result"]["changed_since"] == ["sensitivity"]  # display settings never make a result stale
    # save, files
    code, ans = _call(base, "/api/save", {"dir": str(tmp_path / "out")})
    assert code == 200 and set(ans["files"]) == {"steps.csv", "steps_per_frame.csv", "families.csv",
                                                 "settings.json", "methods.txt", "lines_edgetrack.html"}
    code, ans = _call(base, "/api/save", {"dir": str(tmp_path / "out"), "points": True, "page": False})
    assert code == 200 and "points.csv" in ans["files"] and (tmp_path / "out" / "points.csv").stat().st_size > 0
    page = (tmp_path / "out" / "lines_edgetrack.html").read_text()
    block = page.split('<script id="edgetrack-data" type="application/json">')[1].split("</script>")[0]
    saved = json.loads(block)
    assert saved["format"] == 2 and len(saved["images"]["data"]) == 60 and "steps.csv" in saved["csv"]
    code, text = _call(base, "/api/file?name=methods.txt")
    assert code == 200 and text.decode().startswith("Step edges were found")
    code, text = _call(base, "/api/file?name=steps.csv")
    assert code == 200 and text.decode().splitlines()[0].startswith("step,")
    assert _call(base, "/api/file?name=../../etc/passwd")[0] == 404
    code, ans = _call(base, "/api/save", {"dir": "by_name", "tables": False, "page": False})
    assert code == 200 and ans["dir"] == str(d / "by_name") and ans["files"] == ["settings.json", "methods.txt"]


def test_cancel_really_stops(server):
    base, session, d = server
    _call(base, "/api/open", {"path": str(d / "long.tif")})
    assert _wait(base)["error"] is None
    # a second job is refused while one runs
    code, ans = _call(base, "/api/run", {})
    assert code == 200
    time.sleep(1.5)
    code, busy = _call(base, "/api/run", {})
    assert code == 400 and busy["busy"] is True
    st = _call(base, "/api/progress")[1]
    assert st["busy"] and st["stage"] and 0 < st["fraction"] < 1
    t0 = time.time()
    code, ans = _call(base, "/api/cancel", {})
    assert ans == {"ok": True, "was_running": True}
    st = _wait(base, 5)
    assert time.time() - t0 < 1.5 and st["stopped"] and st["error"] is None and not st["has_result"]
    assert _call(base, "/api/cancel", {})[1]["was_running"] is False
    # the server still works afterwards
    assert _call(base, "/api/preview", {"i": 100})[0] == 200


def test_domains_movie_upload_and_demo(server, tmp_path):
    base, session, d = server
    raw = (d / "domains.tif").read_bytes()
    code, ans = _call(base, "/api/upload?name=dom.tif", raw=raw)
    assert code == 200 and ans["job"] == "open"
    assert _wait(base)["error"] is None
    code, s = _call(base, "/api/state")
    assert s["movie"]["source"] == "upload" and s["movie"]["name"] == "dom.tif" and s["look"]["kind"] == "domains"
    assert s["used"]["hold_still"] == "automatic" and len(s["shift"]["dx"]) == 60
    assert "step" not in s["look"]["recommended"] and "max_speed" not in s["look"]["recommended"]
    code, img = _call(base, "/api/frame?i=20&view=prepared")
    assert code == 200 and img[:4] == b"\x89PNG"
    code, pv = _call(base, "/api/preview", {"i": 20})
    assert pv["noun"] == "outlines" and pv["count"] > 0 and pv["noise"] is None
    _call(base, "/api/run", {})
    assert _wait(base)["error"] is None
    code, pl = _call(base, "/api/result")
    assert pl["kind"] == "domains" and pl["steps"] == [] and pl["shift"] is not None
    dm = pl["domains"]
    assert len(dm["series"]["coverage"]) == len(pl["used_frames"]) and dm["line"]["rate"] > 0
    assert dm["avrami"]["half_time"] is not None and dm["by_direction"] and dm["list"]
    assert _call(base, "/api/kymograph", {"line": [10, 10, 100, 100]})[0] == 400
    assert _call(base, "/api/series", {"step": 1})[0] == 400
    code, ans = _call(base, "/api/save", {"dir": str(tmp_path / "dom"), "page": False})
    assert "domain_frames.csv" in ans["files"] and "front_speed_by_direction.csv" in ans["files"]
    # refused uploads
    assert _call(base, "/api/upload?name=x.exe", raw=b"123")[0] == 400
    assert _call(base, "/api/upload?name=x.tif", raw=b"")[0] == 400
    # the bundled demo: a height movie
    code, ans = _call(base, "/api/demo", {})
    assert code == 200
    assert _wait(base)["error"] is None
    code, s = _call(base, "/api/state")
    assert s["movie"]["source"] == "demo" and s["look"]["kind"] == "height" and s["result"] is None
    # choosing another image type starts a new first look
    code, ans = _call(base, "/api/settings", {"settings": {"kind": "lines"}})
    assert code == 200 and ans["look_started"] is True
    assert _wait(base)["error"] is None
    code, s = _call(base, "/api/state")
    assert s["look"]["for_kind"] == "lines" and s["look"]["kind"] == "height" and s["used"]["kind"] == "lines"
