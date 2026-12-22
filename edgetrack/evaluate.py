"""Score a tracking result against a known normal-velocity field."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

__all__ = ["score"]


def score(result, truth):
    """Compare measured point speeds with ``truth`` (T, H, W), NaN off-edge.

    Returns a dict with the number of compared points, bias, RMS error,
    median absolute error and the correlation, all in px/frame.
    """
    est, ref = [], []
    tk = result.tracking
    for t, fe in enumerate(tk.edges):
        if fe.n_points == 0:
            continue
        keep = tk.seg_track[t][fe.seg] > 0
        v = tk.vn[t]
        field = np.nan_to_num(np.asarray(truth[t], np.float32), nan=1e9)
        g = ndi.map_coordinates(field, [fe.xy[:, 1], fe.xy[:, 0]], order=0, mode="nearest")
        ok = keep & np.isfinite(v) & (g < 1e8)
        est.append(v[ok])
        ref.append(g[ok])
    est = np.concatenate(est) if est else np.zeros(0)
    ref = np.concatenate(ref) if ref else np.zeros(0)
    if len(est) < 2:
        return dict(n=int(len(est)), bias=np.nan, rmse=np.nan, mae=np.nan, corr=np.nan)
    err = est - ref
    corr = float(np.corrcoef(est, ref)[0, 1]) if est.std() > 0 and ref.std() > 0 else np.nan
    return dict(
        n=int(len(err)),
        bias=float(err.mean()),
        rmse=float(np.sqrt((err**2).mean())),
        mae=float(np.median(np.abs(err))),
        corr=corr,
    )
