"""edgetrack: find, follow and measure moving step edges in greyscale movies.

Quick start::

    from edgetrack import load_video, analyze, Params
    frames, info = load_video("movie.tif")
    result = analyze(frames, Params(pixel_size=0.5, unit="nm", frame_interval=0.1))
    result.save("movie_edgetrack")      # CSV tables + viewer.html

or, from a terminal::

    python -m edgetrack run movie.tif
    python -m edgetrack app movie.tif
"""

from .io import load_video
from .pipeline import Params, Result, analyze

__version__ = "0.1.0"
__all__ = ["load_video", "analyze", "Params", "Result", "__version__"]
