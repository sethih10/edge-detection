# EdgeTrack

Find every step edge in a greyscale movie, follow it from frame to frame, and
measure how it moves. Built for AFM movies of step edges, islands and pits, but
it works on any movie whose content is edges.

You get an interactive viewer (click an edge, read its speed, direction, length
and history) and CSV tables of every measurement.

## Quick start

On this cluster, load Python first:

```bash
module load python-data
cd /scratch/project_2001912/sethih1/extra-projects/edge-detection
```

Then pick one of these.

| I want to… | Command |
|---|---|
| see it work on a synthetic AFM movie | `python3 -m edgetrack demo` |
| analyse my movie and get a viewer + tables | `python3 -m edgetrack run my_movie.tif` |
| open, tune and save everything from the browser | `python3 -m edgetrack app my_movie.tif` |

`run` writes a folder `my_movie_edgetrack/` next to the movie. Open
`viewer.html` from it in any web browser. The movie, the edges and the program
are all inside that one file, so you can copy it to your laptop or send it to a
colleague. (It only fetches its typeface from the internet; offline it falls
back to a system font and works the same.)

`app` prints a link. Open it in your browser (VS Code forwards the port for you
when you work on a remote machine). There you can open a movie, change the
settings with sliders, re-run in a few seconds and save the results.

Accepted movies: TIFF stacks, `.npy` / `.npz` arrays, ordinary video files
(`.mp4`, `.avi`, …) and folders of numbered images. Compressed video is fine
for a first look; for measurements use the uncompressed data if you have it.

### Units

Speeds are in pixels per frame unless you say what a pixel and a frame are:

```bash
python3 -m edgetrack run my_movie.tif --pixel-size 0.5 --unit nm --frame-interval 0.1 --time-unit s
```

You can also type these into **Units** in the viewer at any time; nothing is
re-analysed, the numbers are only converted. With `--frames 0:200:2` (use every
second frame) the frame interval you give still means the interval of the
recording; it is doubled for you.

## Reading the viewer

- Every coloured line is one tracked edge. **Red** means the bright (higher)
  side is advancing, **blue** that it is retreating, white that it is still.
- **Click an edge** to select it. The panel shows its speed, heading, length,
  contrast and width in the current frame, its life story (appeared, merged,
  split, vanished) and charts of speed over time, speed along the edge and
  size over time.
- **Click a point on the selected edge** to pin a probe. It travels with that
  point of the edge, and its speed is charted next to the mean.
- For closed shapes (islands, pits) the motion is split into the **outline
  speed** (the whole outline advancing or retreating) and **drift** (the whole
  shape sliding).
- **All edges** lists every edge with when it is visible and its mean speed.
- Space plays and pauses, left/right step a frame, drag pans, scroll zooms,
  **Fit** shows the whole image again, Esc clears the probe and then the
  selection.
- **Table** next to a chart shows its numbers; **Download** and **Copy** give
  you the selected edge or the summary of all edges for a spreadsheet.

### What "speed" means

The speed of an edge is how fast it moves at right angles to itself. Motion
along the edge's own length leaves the image unchanged, so no method can
measure it from the movie; it is not reported. A full two-dimensional velocity
exists only for closed shapes, where it is reported as drift.

Sign: positive = the bright side advances (for a step, the upper terrace
grows); negative = it retreats. The same rule holds for closed shapes: an
island that grows and a pit that fills in are both positive.

## Settings in plain words

The defaults suit most movies. These are the ones worth knowing.

| Setting | What it does | When to change it |
|---|---|---|
| `--sensitivity` (1) | How faint an edge may be and still count | Raise it if real edges are missed, lower it if noise is picked up |
| `--sigma` (automatic) | Smoothing before edges are located, in pixels | Chosen from the noise in the movie. Set it by hand if close edges are being merged (lower) or edges break up (higher) |
| `--max-speed` (6) | Farthest an edge is looked for in the next frame, px/frame | Raise it for fast edges; keep it below half the spacing between neighbouring edges |
| `--lag` (1) | Speed is measured between frames `t - lag` and `t + lag` | Raise it for slow edges: the speed becomes steadier but responds more slowly |
| `--min-length` (12) | Shortest edge to keep, px | Raise it to drop small noise edges |
| `--min-lifetime` (3) | Ignore edges seen in fewer frames | Raise it to drop flickering noise edges |

AFM extras, all off by default:

- `--level rows` aligns scan lines (removes line-to-line offsets) and
  `--level plane` subtracts a tilt. `--level auto` picks between the two.
  Row alignment removes anything shared by a whole scan line, so do not use it
  if your steps run exactly along the scan lines.
- `--scan down|up` corrects the skew a moving edge gets from line-by-line
  imaging. It only matters for edges moving along the slow-scan axis at a
  noticeable fraction of the image height per frame.

## Output files

| File | One row per | Main columns |
|---|---|---|
| `edges_summary.csv` | edge | kind, first/last frame, how it began and ended, mean speed, net displacement, mean length, contrast, width |
| `edges_per_frame.csv` | edge and frame | speed (mean, spread, median, min, max), displacement so far, heading, length, position, contrast, width, area, uniform speed, drift |
| `edge_points.csv` | point on an edge, per frame | x, y, normal, speed, contrast |
| `settings.json` | — | the settings used and what the analysis measured (noise, thresholds, smoothing and lag actually used) |
| `viewer.html` | — | the interactive viewer |

Columns in pixels and frames are always present and never changed. With units
set, a time column follows `frame` and the converted columns are added at the
end of each table (for example `speed_nm_per_s`, `length_nm`).

A few columns that need a word:

- `heading_deg`: direction of travel on screen, 0° = right, 90° = up.
- `displacement_px`: the speed added up over time since the edge was first
  seen (0 in its first frame).
- `uniform_speed`, `drift_speed`, `drift_heading_deg` (closed shapes only):
  the part of the outline's motion that is the same all the way round, and the
  rigid slide of the shape. `uniform_speed` follows the usual sign: positive
  for a growing island and for a pit that fills in.
- `speed_sd`: how much the speed varies along the edge in that frame. It is a
  spread, not a measurement error.

## From Python

```python
from edgetrack import load_video, analyze, Params

frames, info = load_video("my_movie.tif")
result = analyze(frames, Params(pixel_size=0.5, unit="nm", frame_interval=0.1))

result.summary        # pandas DataFrame, one row per edge
result.per_frame      # one row per edge and frame
result.save("out")    # CSV tables + viewer.html
```

## How it works

**Finding edges (every frame)**

1. The frame is filtered with Gaussian derivatives. A step edge is a ridge of
   high gradient magnitude. A slope shared by the whole image (a tilted sample)
   is taken out here, so it is neither mistaken for noise nor for an edge.
2. Only the ridge crest is kept (non-maximum suppression) and thresholded with
   hysteresis, as in the Canny detector. The two thresholds are set once for
   the whole movie from its measured noise level, so edges do not flicker in
   and out between frames.
3. A parabola fitted across the crest locates the edge to a fraction of a
   pixel. This is what makes speeds well below one pixel per frame measurable.
4. Crest pixels are traced into ordered curves. Short noise spurs are pruned,
   small gaps are bridged, and each curve is resampled at 1 px spacing. Every
   point gets a normal that points from the bright side to the dark side.

**Following edges (between frames)**

5. From every edge point the software looks along the normal for the edge of
   the same polarity in the neighbouring frames. The distance to that crossing
   is the displacement; the speed is the central difference between the frame
   before and the frame after.
6. Points vote for the curve they land on. Each curve in the new frame joins
   the edge that most of its points came from, so an edge that noise breaks in
   two keeps one identity. A piece that runs *alongside* its parent instead of
   continuing it becomes a new edge ("split").
7. What is left over is recorded as an event: appeared, entered the view,
   vanished, left the view, merged into another edge. Edges that drop out for
   a frame or two are re-linked, also when they come back in pieces.

**Measuring**

8. Per edge and frame: mean speed and its spread along the edge, heading,
   length, contrast (step height in image units), width (blur of the step),
   and for closed outlines the enclosed area, outline speed and drift.

## How accurate is it

`python3 -m edgetrack demo` renders a synthetic AFM movie in which the true
speed of every edge is known exactly: three wavy steps at different speeds (two
of them bunch), a growing island, a pit filling in, two islands that coalesce,
a drifting and rotating triangle, and an island that nucleates half way. Noise
is given in units of one step height.

| Noise | Smoothing chosen | Error of a single point (RMS) | Bias | Edges found (true: 8) |
|---|---|---|---|---|
| 0.0 | 1.5 px | 0.024 | +0.0015 | 8 |
| 0.1 | 1.5 px | 0.061 | +0.0013 | 8 |
| 0.2 | 1.5 px | 0.117 | +0.0015 | 8 |
| 0.4 | 2.0 px | 0.213 | +0.0014 | 8 |
| 0.6 | 2.5 px | 0.312 | +0.0034 | 8 |

Errors are in px/frame for single points on an edge, in a 60-frame version of
the scene. The mean over a whole edge is much better: in the 150-frame demo
the mean speed of every edge that lasts is within about 0.01 px/frame of the
truth. The table comes from `python3 tests/validate.py`.

## Limits

- **Frame rate.** If an edge moves more than about half the distance to its
  same-polarity neighbour between two frames, it cannot be told which edge is
  which. Record faster, or lower `--max-speed`.
- **Close edges.** Edges closer than about two smoothing lengths blur into
  one. A bunch of two steps is then reported as one edge with twice the
  contrast.
- **Sample drift.** Drift of the whole image adds to every speed. It is not
  corrected; register the movie first if drift matters.
- **Corners and ends.** The speed at sharp corners and at the last few pixels
  of an open edge is less reliable than along its body.
- **Bunching steps.** While one step catches up with another, a piece of edge
  can briefly be counted as an edge of its own (the demo has one, seen in 4
  frames). `--min-lifetime` hides such short-lived pieces.
- **Background.** A uniform tilt is ignored automatically. A curved background
  (bow) is not; use `--level plane` or `--level rows`, or flatten the movie in
  your AFM software first.
- **Missing pixels** (NaN or infinite values) are filled with the median
  before the analysis.
- **Contrast and width** are measured across about 5 px on either side of the
  edge, so they are disturbed by a neighbouring edge closer than that.

## Tests

```bash
python3 -m pytest tests -q
```

56 tests cover sub-pixel location, sign conventions, speed against known
motion, merge / birth / vanish events, tilted and badly scaled data, missing
pixels, file formats, the app server and the viewer script (driven without a
browser by `tests/viewer_smoke.js`).

## Layout of the code

| File | Purpose |
|---|---|
| `edgetrack/detect.py` | sub-pixel edge detection and linking into curves |
| `edgetrack/track.py` | normal velocity and identity between frames |
| `edgetrack/measure.py` | per-edge tables |
| `edgetrack/pipeline.py` | `Params`, `analyze`, `Result.save` |
| `edgetrack/preprocess.py` | optional AFM levelling |
| `edgetrack/io.py` | reading movies |
| `edgetrack/viewer.py`, `edgetrack/viewer/` | the interactive viewer |
| `edgetrack/app.py` | the local app server |
| `edgetrack/synth.py`, `edgetrack/evaluate.py` | synthetic movie with ground truth, scoring |

Requirements: Python 3.10 or newer with numpy, scipy, scikit-image, pandas,
opencv-python-headless and tifffile (`pip install -e .` installs them elsewhere).
