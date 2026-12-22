# EdgeTrack 2

EdgeTrack finds the step edges in an AFM movie of a crystal surface, follows
every step from frame to frame and measures how fast it moves and in which
direction. It was built for calcite, but works on any movie whose content is
steps, islands, pits or growing domains.

You get a page you can open in any web browser (click a step, read its speed
with its error, check it on a space-time picture), CSV tables of every number,
and a methods paragraph you can paste into a paper.

## Quick start

On this cluster, load Python first:

```bash
module load python-data
cd edge-detection
```

| I want to… | Command |
|---|---|
| see what EdgeTrack makes of my movie, in a few seconds | `python3 -m edgetrack look my_movie.avi` |
| open, tune and measure from the browser | `python3 -m edgetrack app my_movie.avi` |
| measure a movie and get the tables and the page | `python3 -m edgetrack run my_movie.avi` |
| try it on a synthetic movie with known speeds | `python3 -m edgetrack demo` |

`app` prints a link. Open it in your browser (VS Code forwards the port for you
when you work on a remote machine). The page has two tabs: **Preprocessing**
(what the movie is and how it is cleaned) and **Analysis** (finding, following
and measuring). Opening a movie and pressing the main button twice gives a full
result; nothing has to be set by hand.

`run` writes a folder `my_movie_edgetrack/` next to the movie (see "Output
files" below). The page in it, `my_movie_edgetrack.html`, holds the movie, the
edges and the program in one file: copy it to your laptop or send it to a
colleague, it opens without a server and without internet.

Accepted movies: TIFF stacks, `.npy` / `.npz` arrays, video files (`.mp4`,
`.avi`, `.mov`, …) and folders of numbered images. Compressed video works, but
for measurements use the uncompressed data if you have it.

## Three kinds of movie

EdgeTrack recognises what kind of picture a movie is when it opens it, and says
why. You can change it (Preprocessing, "Image type"; `--kind` on the command
line).

| Kind | What a step looks like | Example | How edges are found |
|---|---|---|---|
| Height (`height`) | a jump in brightness between two terraces | topography; the synthetic demo | the brightness gradient |
| Deflection or amplitude (`lines`) | a thin bright or dark line on grey | `37_cropped.mp4` | ridges and valleys of the brightness |
| Black and white (`domains`) | two levels, black and white | `31.avi` | the outline between the two levels |

Everything downstream follows from the kind: which settings are shown, how
edges are found, and which results come first.

## The first look and the recommended values

Opening a movie runs a **first look** on a sample of frames (a few seconds:
6 to 9 s for the two real movies here). It finds

- the kind, with the evidence in one sentence;
- the frames to use and why the others are left out ("Frames 0 to 45 change
  fast", "the last 3 frames look different", "frames 320 to 325 are disturbed");
- the noise, the width of the lines, how far edges move between frames, how much
  the whole picture moves, and the offset between even and odd frames;
- **a recommended value for every setting**, each with one sentence saying
  which numbers it came from, for example:
  "One position reading scatters by 0.06 px and edges typically move 0.023 px
  per frame, so a speed needs 6 frames either side to stand 3 times above the
  noise."

A setting you have not touched follows the recommendation. In the page every
setting shows where the recommended value is and whether you have left it, with
a one-click way back. `python3 -m edgetrack look my_movie.avi` prints the same
on the terminal.

The frame rate stored in a video file is usually the **playback** speed, not the
recording time. EdgeTrack never takes it as the time per frame unless you say so
(`--use-fps`). Until you give the size of a pixel and the time per frame,
everything is in pixels (px) and frames.

## How the speed of slow steps is measured (height and line movies)

On calcite, steps move 0.001 to 0.15 px per frame, while one reading of a step's
position scatters by about 0.1 px. The difference between two neighbouring frames
is therefore mostly noise. EdgeTrack measures speed in three ways:

1. **At every point of a step**, for colouring the image: the movement along the
   step's normal over ± W frames ("Measure speed over ±"). W is recommended from
   the movie: the noise of a position reading against the typical speed.
2. **For every step, the number that is reported**: the step's position along its
   normal is followed through all frames in which it is seen, and a straight line
   is fitted to position against time by least squares. The slope is the speed.
   The fit includes a term for the offset between even and odd frames (the two
   scan directions of the microscope), so that offset does not pass for motion.
   A reading is checked against the step's own last position: where the follower
   met another line (at a fork, or a neighbour a few px away) that reading is
   left out, and where the step cannot be tied to the frames before, it is taken
   up again as a new piece; the pieces are joined end to end, never averaged
   across the break, and the step is marked "Check".
3. **Along a line you draw** ("Check line"): a space-time picture (kymograph) of
   the strip under the line, with the followed steps drawn on it. The slope of
   each track is shown beside the fitted speed of the whole step. The kymograph
   says "at this place", the fit "whole step": they differ where a step does not
   move as one.

**The error (± s.e.)** of a step's speed is the larger of two estimates: the
scatter of its positions about the fitted line, widened because neighbouring
frames are not independent; and the disagreement between different stretches of
the same step. On synthetic movies with known speeds, 93 % of the steps lie
within two of these errors of the truth.

**The floor** is the smallest speed that can be told from standing still in this
movie: about twice the typical error of the long, steady steps, or the movement
of the whole picture if that is larger and not taken out. A speed below the floor
is shown as "below limit", never as 0.000.

**Quality** is Good, Check or Poor, always with the reason. "Check" most often
means "does not move evenly": the step speeds up or slows down, and one speed is
an average (the reason gives the speed in the first and in the second half). Use
"Fit speed between frames" (`--between 60,360`) to measure one part of the movie.
"Followed in 2 pieces that do not join" means the step jumped to another line
for good at that frame; the position plot shows where.

**Sign and direction.** Every step has a downhill side. Positive speed: the step
advances over the lower terrace (growth). Negative: it retreats (dissolution).
The direction (heading) of a step is the way its downhill side faces, in degrees
counter-clockwise from "right" (90° = up on the screen). For a line image,
which side of a line is higher cannot be seen from the line itself: EdgeTrack
reads it from the shading of small particles ("Which side is higher",
`--scan-sign`), and the sign of every speed depends on it.

**Direction families**: steps are grouped by heading (on calcite typically two to
four groups), each with its mean speed ± s.d. and the number of steps. The page
gives the ratio of two families you pick. EdgeTrack never names a family "obtuse"
or "acute"; you may.

**Step train**: along a drawn line, the number of steps crossed, their spacing,
and, with a step height (default 0.304 nm, one calcite layer), the rate at which
the surface rises or falls: speed x step height / spacing.

## Two-level movies (black and white)

Area-based numbers lead, because they do not depend on following single points:

- **Coverage** (share of the view that is domain) against time, with a straight
  line (rate per frame) and the Avrami law 1 − exp(−(k(t − t0))^n). When the
  movie does not pin the exponent n down, EdgeTrack says so and gives the range;
  quote the half-time then.
- **Mean front speed** = rate of change of the domain area ÷ length of the
  boundary, against time and as one number with its spread.
- **Number of domains** and **boundary length** against time; domains that
  appear, merge, vanish, enter or leave the view are counted.
- **Front speed by direction**: how fast the boundary advances against the way
  it faces, as mean **and** median. They differ when growth comes in bursts (as
  in `31.avi`, where the fastest 5 % of the boundary makes two thirds of the
  growth).

Clean-up: a threshold between the two levels (automatic), a vote over
neighbouring frames that removes flicker, and removal of specks smaller than a
recommended area.

**Holding the picture still.** When the whole picture moves faster than the
fronts (`31.avi`: 0.19 px per frame against 0.015), EdgeTrack recommends
"Hold the picture still: Automatic": the movement is measured from the domains
themselves and taken out, and only the part of the sample seen in every frame is
used. The assumption is that the boundary facing one way and the boundary facing
the other way do not, on the whole, creep the same way; a slow creep of all
fronts to one side cannot be told from movement of the picture.

## Settings

Every setting can be left alone; these are the names used on the command line
(`--name`), in `settings.json` and in the page.

| Setting | What it does |
|---|---|
| `kind` | height, lines or domains |
| `first`, `last`, `step`, `skip` | frames to use (numbers as in the file, from 0), every n-th frame, single frames to leave out (`"212, 388-390"`) |
| `crop` | analyse only a box: `--crop x,y,width,height` |
| `level` (height) | take out tilt or scan-line offsets: off, tilt, lines, auto |
| `background` (lines) | even out slow changes of brightness |
| `temporal_sigma` | average each frame with its neighbours (frames, 1 = off) |
| `hold_still` | take out the movement of the whole picture: off, automatic |
| `threshold`, `domain`, `vote`, `min_area` (domains) | grey level between the two levels, which level is the domain, flicker vote, smallest speck kept |
| `polarity` (lines) | look for bright lines, dark lines or both |
| `sensitivity` | above 1 finds fainter edges, below 1 only strong ones |
| `sigma` | smoothing before edges are located (px) |
| `min_length`, `gap` | shortest edge kept, breaks joined (px) |
| `bands` (lines) | follow the two rims of a wide bright band (a bunch of steps) |
| `scan_sign` (lines) | 1: higher on the right of a bright line; -1: on the left |
| `max_speed` | farthest move per frame looked for (px) |
| `lag` | measure the speed at a point over ± this many frames (`--window`) |
| `min_lifetime` | edges seen in fewer frames get no speed |
| `between` | fit step speeds between these two frames |
| `rate_window`, `direction_bins` (domains) | frames over which the area rate is taken; number of directions |
| `line_width` | width of the strip averaged along a check line (px) |
| `step_height` | height of one step (nm), for the surface rate |
| `pixel_size`, `unit`, `frame_interval` | size of one pixel (nm or µm) and time between two recorded frames (s) |

Settings are saved as `settings.json` with every result; `--settings
settings.json` starts a new run from them. In that file `null` means "follow
the recommendation".

From Python:

```python
from edgetrack import load_video, first_look, analyze, Params
frames, info = load_video("37_cropped.mp4")
look = first_look(frames, fps=info["fps"])     # kind, frames, recommended values
result = analyze(frames, Params(between=[60, 360]))  # add pixel_size=, frame_interval= when you know them
result.steps                                     # one row per step: speed, error, quality
result.save("37_cropped_edgetrack")               # tables, settings, methods text, page
```

## Output files

Columns in px and frames are always there. With a pixel size and a time per
frame, a time column follows `frame` and converted columns are added at the end
(`speed_nm_per_s`, `length_nm`, …).

Height and line movies:

| File | One row per | Main columns |
|---|---|---|
| `steps.csv` | step | `direction_deg`, `speed_px_per_frame`, `se_px_per_frame` (the error), `sense` (advancing, retreating, below limit), `limit_px_per_frame`, `quality`, `reason`, `n_frames`, `first_frame`, `last_frame`, `length_px`, `scatter_px` (rms about the fitted line), `family`, `x_px`, `y_px`, `steady`, `speed_early_px_per_frame`, `speed_late_px_per_frame`, `began`, `ended` |
| `steps_per_frame.csv` | step and frame | length, position, mean speed of its points and their spread, heading, contrast, width, displacement so far |
| `points.csv` | point of a step, per frame | `x_px`, `y_px`, normal, `speed_px_per_frame`, contrast (large: 250 MB for `37_cropped.mp4`; `run` writes it unless `--no-points` is given, the app only when asked for, or as a download) |
| `families.csv` | direction family | `direction_deg`, `direction_sd_deg`, `n_steps`, `speed_px_per_frame` (mean over steps), `speed_sd_px_per_frame`, `speed_median_px_per_frame` |

Two-level movies:

| File | One row per | Main columns |
|---|---|---|
| `domain_frames.csv` | frame | `coverage`, `fit_line`, `fit_avrami`, `boundary_px`, `n_domains`, `front_speed_px_per_frame`, `shift_x_px`, `shift_y_px` (movement of the picture), `n_appeared`, `n_merged` |
| `domain_fits.csv` | fit | `law` (line, Avrami), `rate_per_frame`, `k_per_frame`, `n`, `t0_frame`, `half_time_frame`, `rms`, `note` |
| `domains.csv` | domain | first and last frame, how it began and ended, areas (px²), area rate, position, `touches_border` |
| `domain_areas.csv` | domain and frame | `area_px2`, position, `n_pieces` |
| `domain_events.csv` | event | `frame`, `event` (appear, merge, vanish, enter, leave), `domain`, `into`, position |
| `front_speed_by_direction.csv` | direction | `speed_px_per_frame` (mean), `median_px_per_frame`, `sd_px_per_frame`, `se_px_per_frame`, `n_points`, `boundary_share`, `area_share` |

Every result also has `settings.json` (what you set, the values used, the
recommendations with their reasons), `methods.txt` (what was done, with which
values, in sentences for a methods section) and the one-file page
`<movie>_edgetrack.html`.

## Results on the two example movies (settings untouched)

`37_cropped.mp4` (lines, 546 x 534 px, 503 frames): first look 6 to 7 s; frames
46 to 499 without 320 to 325; the picture is steady (0.004 px per frame);
window ± 6 frames. 239 steps followed in 448 frames in about 80 s; one edge per
line. Most long steps creep and then speed up near frame 400, so over the whole
range most are marked "Check" (51 steps seen in 90 % of the frames: median error
0.0065 px per frame, 14 Good); fitted between frames 60 and 360, 62 long steps
have a median error of 0.0025 px per frame (quartiles 0.0017 to 0.0038), 46 of
them Good, and a kymograph across the upper step train agrees with 9 of 10
fitted speeds within one error. The floor is 0.004 px per frame, set by the
movement of the picture, which is not taken out.

`31.avi` (black and white, 500 x 500 px, 709 frames): first look about 7 s;
frames 14 to 674; hold still recommended (0.19 px per frame). Whole run about
11 s. Coverage 0.16 → 0.69, nearly a straight line at 7.7 x 10⁻⁴ per frame;
Avrami half-time at frame 468 (exponent not pinned down); mean front speed
0.016 px per frame; growth is one-sided and comes in bursts.

## Limits

- Speed is only measured across a step. Motion along a step does not change the
  picture and cannot be measured.
- Where a line forks, a step may hold one branch in some frames and the other
  in others. The speed leaves out the readings on the other branch and the step
  is followed in pieces where it cannot be tied; such steps are marked "Check".
- A black and white movie that has been blurred by a pixel or more looks like a
  clean height image with islands and is recognised as a height image; choose
  "Black and white" by hand.
- The movement of the whole picture is taken out only for black and white movies
  ("Hold the picture still"). In line and height movies it is measured on small
  fixed particles and reported, and it sets the floor, but it is not removed.
- In line movies, which side is higher is read from particles. With few
  particles EdgeTrack says it cannot tell; set it yourself.
- Short-lived pieces of steps (inside wide bands, near pit corners) get speeds
  with large errors. The overview sentence weights steps by length and lifetime.
- A single lost frame inside a movie is not always found by the first look;
  runs of two or more disturbed frames are. Leave such frames out by hand
  ("Frames left out").
- Pixel size and time per frame are never guessed.
