# EdgeTrack

Finds, follows and measures moving step edges in AFM movies (made for calcite).
Works with height images, deflection / amplitude images and black-and-white movies.

## Start

```
git clone https://github.com/sethih10/edge-detection.git
cd edge-detection
pip install .
edgetrack app my_movie.mp4
```

Open the link it prints in your browser. On a remote machine, forward port 8765 first.
No movie at hand? Run `edgetrack demo`, which makes a test movie.

## 1. Preprocessing

![Preprocessing tab](docs/preprocessing.png)

- EdgeTrack recognises the image type and suggests which frames to use.
- `auto` means the recommended value is in use. Change any value; the arrow brings it back.
- Enter the image width and the time per frame to get speeds in nm/s.
- Click **Continue to analysis**.

## 2. Analysis

![Analysis tab](docs/analysis.png)

- Click **Measure the whole movie**.
- Click a step, on the image or in the table, to see its speed, error and position over time.
- **Good** speeds can be used. For **Check**, look at the position plot first.
- **Below limit** means the step is too slow to tell from standing still.
- **Check line**: draw a line across the steps to verify the speeds by eye.
- **Save** writes the tables (CSV), the settings and a page you can share.

Black-and-white movies show coverage, front speed and number of domains instead:

![Black-and-white movie](docs/coverage.png)

Details: [docs/guide.md](docs/guide.md)
