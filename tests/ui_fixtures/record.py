"""Record real answers of the EdgeTrack server for tests/ui_smoke.js.

Runs the server's Session in this process (no HTTP), on a trimmed movie, and
writes every answer the page needs into one gzipped JSON file:

    PY tests/ui_fixtures/record.py lines   tests/ui_fixtures/lines.json.gz
    PY tests/ui_fixtures/record.py domains tests/ui_fixtures/domains.json.gz
    PY tests/ui_fixtures/record.py height  tests/ui_fixtures/height.json.gz

Options: --frames a:b[:c] (frames of the file kept), --crop y0:y1,x0:x1,
--step n (setting "Use every n-th frame" for the run), --every n (frames for
which pictures are kept), --width px (pictures shrunk to this width).
The small fixtures in this folder are made with the defaults; the pictures of
the whole page use larger recordings made with other options.
"""
import argparse
import base64
import gzip
import json
import os
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from edgetrack import app as A  # noqa: E402

MOVIES = {
    "lines": dict(file="37_cropped.mp4", frames="30:80", crop="100:420,110:430"),
    "domains": dict(file="31.avi", frames="0:700:10", crop="120:380,120:380"),
    "height": dict(file=None, frames="0:40", crop=None),
}


def wait(s):
    while s.busy:
        time.sleep(0.1)
    st = s.status()
    if st["error"]:
        raise SystemExit("job failed: " + st["error"])
    return st


def sl(text):
    parts = [int(p) if p else None for p in text.split(":")]
    return slice(*parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=sorted(MOVIES))
    ap.add_argument("out")
    ap.add_argument("--frames")
    ap.add_argument("--crop")
    ap.add_argument("--step", type=int)
    ap.add_argument("--every", type=int, default=6)
    ap.add_argument("--width", type=int)
    a = ap.parse_args()
    m = MOVIES[a.kind]
    frames_sl = sl(a.frames or m["frames"])
    crop = a.crop if a.crop is not None else m["crop"]

    s = A.Session(legacy=False, start_dir="/data/afm")
    if m["file"]:
        from edgetrack.io import load_video

        fr, info = load_video(os.path.join(ROOT, m["file"]))
        fr = fr[frames_sl]
        if crop:
            (y0, y1), (x0, x1) = [[int(v) for v in p.split(":")] for p in crop.split(",")]
            fr = fr[:, y0:y1, x0:x1]
        s._install(fr, m["file"], "/data/afm/" + m["file"], "path", info.get("fps"), info.get("dtype"),
                   "/data/afm/" + os.path.splitext(m["file"])[0] + "_edgetrack")
        s.recent = ["/data/afm/" + m["file"], "/data/afm/31.avi" if a.kind != "domains" else "/data/afm/37_cropped.mp4"]
    else:
        from edgetrack.synth import Scene, to_uint

        n = frames_sl.stop or 40
        fr, _ = Scene(n_frames=n).render(with_truth=False)
        s._install(to_uint(fr, 16)[0], "afm_demo", None, "demo", None, "uint16", "/data/afm/afm_demo_edgetrack")
    s.launch(s._first_look, "open")
    t = time.time()
    wait(s)
    print("first look", round(time.time() - t, 1), "s", file=sys.stderr)
    rec = dict(kind=a.kind, app=dict(token="t0k3n", start_dir="/data/afm", version="2.0.0"))
    rec["progress_open"] = dict(s.status(), busy=True, job="open", stage="First look", fraction=0.55, seconds=1.8,
                                seconds_left=2, done=None, total=None)
    rec["state_open"] = s.state()
    look = rec["state_open"]["look"]
    n = rec["state_open"]["movie"]["n_frames"]
    used = rec["state_open"]["used"]
    mid = (used["first"] + used["last"]) // 2
    rec["preview"] = {str(i): s.preview(i) for i in sorted({used["first"], mid, used["last"]})}
    # one setting changed, and back
    if a.kind == "domains":
        name, value = "threshold", int(round(used["threshold"])) + 30
    else:
        name, value = "sensitivity", round(look["recommended"]["sensitivity"]["value"] * 1.4, 2)
    rec["changed"] = dict(name=name, value=value, preview=s.preview(mid, {name: value}),
                          settings=s.set_settings({name: value}))
    rec["settings_back"] = s.set_settings({name: None})
    if a.step:
        s.set_settings({"step": a.step})
    rec["state_ready"] = s.state()
    # a run
    s.run()
    time.sleep(0.6)
    rec["progress_run"] = s.status()
    t = time.time()
    wait(s)
    print("run", round(time.time() - t, 1), "s", file=sys.stderr)
    rec["progress_done"] = s.status()
    rec["state_run"] = s.state()
    rec["result"] = json.loads(s.result_bytes())
    P = rec["result"]
    rec["stale"] = s.set_settings({name: value})
    s.set_settings({name: None})
    if P["steps"]:
        best = max(P["steps"], key=lambda q: (q["speed"] is not None, q["n"], q["length"] or 0))
        rec["series"] = s.series(best["id"], i=mid)
        W, H = P["movie"]["width"], P["movie"]["height"]
        line = [round(0.2 * W), round(0.2 * H), round(0.62 * W), round(0.62 * H)]
        rec["kymograph"] = s.kymograph(line, i=mid)
    with tempfile.TemporaryDirectory() as tmp:
        rec["save"] = s.save(os.path.join(tmp, "out"))
        rec["save"]["dir"] = rec["state_run"]["save_dir"]
    rec["files"] = {}
    for f in P["files"]:
        if not f["name"].endswith(".html"):
            body, _ = s.file(f["name"])
            rec["files"][f["name"]] = body.decode()[:4000]
    # pictures
    width = a.width
    pics = dict(original={}, prepared={})
    pick = sorted(set(range(0, n, a.every)) | {used["first"], mid, used["last"], n - 1})
    for view in pics:
        for i in pick:
            data, ctype = s.frame(i, view, width)
            pics[view][str(i)] = dict(type=ctype, data=base64.b64encode(data).decode())
    rec["frames"] = pics
    rec["ls"] = dict(dir="/data/afm", parent="/data", entries=[
        dict(name="old", path="/data/afm/old", type="dir", size=""),
        dict(name="31.avi", path="/data/afm/31.avi", type="movie", size="6.1 MB"),
        dict(name="37_cropped.mp4", path="/data/afm/37_cropped.mp4", type="movie", size="18.7 MB")])
    with gzip.open(a.out, "wt", encoding="utf-8") as fh:
        json.dump(rec, fh, separators=(",", ":"), allow_nan=False)
    print(a.out, os.path.getsize(a.out), "bytes;", "used frames", len(P["used_frames"]), "steps", len(P["steps"]),
          file=sys.stderr)


if __name__ == "__main__":
    main()
