"""Reading and writing movies.

Supported inputs
* TIFF stacks (``.tif`` / ``.tiff``), any bit depth
* NumPy arrays (``.npy``, or ``.npz`` with a ``frames`` entry or a single array)
* ordinary video files (``.mp4``, ``.avi``, ``.mov``, ``.mkv``, ``.gif`` ...)
* a folder of numbered images

Everything is returned as a float32 array of shape (frames, height, width).
"""

from __future__ import annotations

import os
import re

import numpy as np

from .preprocess import clean_frames

__all__ = ["load_video", "save_tiff", "save_mp4"]

_IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _to_gray(a):
    """Collapse a trailing colour axis."""
    if a.ndim == 3 and a.shape[-1] in (3, 4) and min(a.shape[:2]) > 4:
        return _to_gray(a[None])  # one colour picture, not a movie 3 px wide
    if a.ndim == 4 and a.shape[-1] in (3, 4):
        rgb = a[..., :3].astype(np.float32)
        return rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    if a.ndim == 4 and a.shape[1] in (3, 4) and a.shape[-1] > 4:
        return _to_gray(np.moveaxis(a, 1, -1))
    return a


def _natural_key(s):
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", s)]


def _read_image(path):
    if os.path.splitext(path)[1].lower() in (".tif", ".tiff"):
        import tifffile

        img = _to_gray(np.asarray(tifffile.imread(path)))
        if img.ndim == 3 and img.shape[0] == 1:
            img = img[0]
        if img.ndim != 2:
            raise ValueError(
                f"{os.path.basename(path)} holds several frames. Open it on its own "
                "instead of as part of a folder of images."
            )
        return img
    import cv2

    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    if img.ndim == 3:
        img = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY)
    return img


def load_video(path, progress=None):
    """Load a movie as float32 (T, H, W). Returns ``(frames, info)``.

    ``info``: ``source`` (file name), ``dtype`` (as stored), ``fps`` (playback
    speed of a video file, if stored).  ``progress(done, total)`` is called while
    a video file or a folder of images is read; an exception raised in it stops the reading.
    """
    path = os.fspath(path)
    info = {"source": os.path.basename(path.rstrip("/"))}
    if os.path.isdir(path):
        names = sorted(
            (n for n in os.listdir(path) if os.path.splitext(n)[1].lower() in _IMAGE_EXT),
            key=_natural_key,
        )
        if not names:
            raise ValueError(f"No images found in folder: {path}")
        frames = []
        for k, n in enumerate(names):
            frames.append(_read_image(os.path.join(path, n)))
            if progress:
                progress(k + 1, len(names))
        if len({f.shape for f in frames}) > 1:
            raise ValueError(f"The images in {os.path.basename(path)} do not all have the same size.")
        frames = np.stack(frames)
    else:
        if not os.path.exists(path):
            raise FileNotFoundError(f"No such file: {path}")
        ext = os.path.splitext(path)[1].lower()
        if ext in (".tif", ".tiff"):
            import tifffile

            frames = tifffile.imread(path)
        elif ext == ".npy":
            frames = np.load(path)
        elif ext == ".npz":
            with np.load(path) as z:
                if not z.files:
                    raise ValueError(f"{os.path.basename(path)} contains no arrays.")
                key = "frames" if "frames" in z.files else z.files[0]
                frames = z[key]
        else:
            frames = _read_with_opencv(path, info, progress)
    frames = _to_gray(np.asarray(frames))
    if frames.ndim == 2:
        frames = frames[None]
    if frames.ndim != 3:
        raise ValueError(
            f"Expected a movie with shape (frames, height, width); got {frames.shape}"
        )
    info["dtype"] = str(frames.dtype)
    frames = clean_frames(frames)
    if frames.shape[0] < 2:
        raise ValueError("Need at least two frames to measure motion.")
    return frames, info


def _read_with_opencv(path, info, progress=None):
    import cv2

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(
            f"This file could not be read as a movie ({os.path.basename(path)}). "
            "Use TIFF, AVI, MP4, MOV, MKV, GIF or NumPy files, or a folder of images."
        )
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps and fps > 0:
        info["fps"] = float(fps)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    out = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if fr.ndim == 3:
            fr = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        out.append(fr)
        if progress:
            progress(len(out), max(total, len(out)))
    cap.release()
    if not out:
        raise ValueError(f"No frames could be decoded from {path}")
    return np.stack(out)


def save_tiff(path, frames):
    import tifffile

    tifffile.imwrite(path, frames, photometric="minisblack")


def save_mp4(path, frames_u8, fps=15):
    """Write an 8-bit greyscale movie (lossy; for looking at, not for analysis)."""
    import cv2

    T, H, W = frames_u8.shape
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H), False)
    if not vw.isOpened():
        raise RuntimeError(f"Could not open video writer for {path}")
    for f in frames_u8:
        vw.write(f)
    vw.release()
