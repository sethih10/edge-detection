"""Score the tracker against the synthetic scene at several noise levels.

    python3 tests/validate.py

Prints the table used in the README. Noise is in units of one step height.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from edgetrack import Params, analyze  # noqa: E402
from edgetrack.evaluate import score  # noqa: E402
from edgetrack.synth import Scene  # noqa: E402


def main():
    print("| Noise | Smoothing chosen | Error of a single point (RMS) | Bias | Edges found (true: 8) |")
    print("|---|---|---|---|---|")
    for noise in (0.0, 0.1, 0.2, 0.4, 0.6):
        frames, truth = Scene(n_frames=60).render(noise=noise, seed=3)
        result = analyze(frames, Params())
        s = score(result, truth)
        print(f"| {noise:.1f} | {result.info['sigma_used']:.1f} px | {s['rmse']:.3f} | "
              f"{s['bias']:+.4f} | {result.n_edges} |")


if __name__ == "__main__":
    main()
