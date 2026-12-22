"""edgetrack: find, follow and measure moving step edges in greyscale movies.

Quick start::

    from edgetrack import load_video, analyze, Params
    frames, info = load_video("movie.tif")
    result = analyze(frames, Params(pixel_size=0.5, unit="nm", frame_interval=0.1))
    result.steps                        # one row per step: speed, error, direction
    result.save("movie_edgetrack")      # CSV tables, methods text, one-file page

or, from a terminal::

    python -m edgetrack look movie.tif
    python -m edgetrack run movie.tif
    python -m edgetrack app movie.tif
"""

from .io import load_video
from .look import Look, first_look
from .pipeline import Params, Result, analyze, prepare, preview

__version__ = "2.0.0"
__all__ = ["load_video", "first_look", "analyze", "prepare", "preview", "Params", "Result", "Look", "__version__"]
