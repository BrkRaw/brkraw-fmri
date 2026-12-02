"""Quality control for 4D series: FD, DVARS, tSNR, spikes, GCOR, carpet.

Arrays: 4D data are (x, y, z, t); masks are 3D bool. Motion parameter
columns are tx, ty, tz (mm), rx, ry, rz (rad), FSL order.
"""
from __future__ import annotations

import numpy as np


def _mask(data: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    if mask is None:
        return np.ones(data.shape[:3], dtype=bool)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != data.shape[:3]:
        raise ValueError("mask shape does not match the first three data axes")
    return mask


def framewise_displacement(params: np.ndarray, radius_mm: float = 5.0) -> np.ndarray:
    """Power framewise displacement, shape (t,); the first volume is 0.

    FD_t = sum |d translation| + radius_mm * sum |d rotation| (rotations in rad).
    """
    p = np.asarray(params, dtype=float)
    if p.ndim != 2 or p.shape[1] != 6:
        raise ValueError("params must have shape (t, 6)")
    d = np.abs(np.diff(p, axis=0))
    d[:, 3:] *= radius_mm
    return np.concatenate([[0.0], d.sum(axis=1)])


def dvars(data: np.ndarray, mask: np.ndarray | None, standardized: bool = True) -> np.ndarray:
    """DVARS, shape (t,); the first volume is 0.

    Raw: root mean square over the mask of the volume-to-volume difference.
    Standardized: raw DVARS divided by its median over volumes 1..t-1, so a
    typical volume is 1.0 and spikes stand out.
    """
    data = np.asarray(data, dtype=float)
    ts = data[_mask(data, mask)]  # (n, t)
    diff = np.diff(ts, axis=1)
    raw = np.sqrt(np.mean(diff ** 2, axis=0)) if diff.shape[1] else np.zeros(0)
    if standardized and raw.size:
        med = np.median(raw)
        raw = raw / med if med > 0 else np.zeros_like(raw)
    return np.concatenate([[0.0], raw])


def temporal_mean(data: np.ndarray) -> np.ndarray:
    """Temporal mean map (x, y, z)."""
    return np.asarray(data, dtype=float).mean(axis=3)


def temporal_std(data: np.ndarray) -> np.ndarray:
    """Temporal standard deviation map (ddof=1)."""
    return np.asarray(data, dtype=float).std(axis=3, ddof=1)


def tsnr(data: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """tSNR map: temporal mean / temporal SD; 0 where SD is 0 or outside the mask."""
    m = temporal_mean(data)
    s = temporal_std(data)
    out = np.zeros_like(m)
    ok = s > 0
    out[ok] = m[ok] / s[ok]
    if mask is not None:
        out = np.where(_mask(np.asarray(data), mask), out, 0.0)
    return out


def spikes(fd: np.ndarray, dvars: np.ndarray, fd_thr: float = 0.5,
           dvars_thr: float = 1.5) -> np.ndarray:
    """Boolean (t,) flag: FD > fd_thr or DVARS > dvars_thr (strict)."""
    fd = np.asarray(fd, dtype=float)
    dv = np.asarray(dvars, dtype=float)
    if fd.shape != dv.shape:
        raise ValueError("fd and dvars must have the same length")
    return (fd > fd_thr) | (dv > dvars_thr)


def gcor(data: np.ndarray, mask: np.ndarray | None) -> float:
    """Global correlation: mean pairwise correlation of voxel time series.

    Equals the squared norm of the mean of the unit-norm, demeaned voxel
    series. Constant voxels are excluded.
    """
    data = np.asarray(data, dtype=float)
    ts = data[_mask(data, mask)]
    ts = ts - ts.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(ts, axis=1)
    ok = norm > 0
    if not ok.any():
        return 0.0
    u = ts[ok] / norm[ok, None]
    g = u.mean(axis=0)
    return float(g @ g)


def carpet(data: np.ndarray, mask: np.ndarray | None,
           order: np.ndarray | None = None) -> np.ndarray:
    """Carpet plot data (voxels x t), voxels in C order of the mask.

    `order` is an optional index array (into the masked voxels) that reorders rows.
    """
    data = np.asarray(data, dtype=float)
    ts = data[_mask(data, mask)]
    if order is not None:
        ts = ts[np.asarray(order, dtype=int)]
    return ts


def qc_summary(data: np.ndarray, mask: np.ndarray | None = None,
               params: np.ndarray | None = None, *, radius_mm: float = 5.0,
               fd_thr: float = 0.5, dvars_thr: float = 1.5) -> dict:
    """JSON-ready summary of one run."""
    data = np.asarray(data, dtype=float)
    mask = _mask(data, mask)
    dv = dvars(data, mask)
    t = tsnr(data, mask)
    out: dict = {
        "n_volumes": int(data.shape[3]),
        "n_voxels": int(mask.sum()),
        "tsnr_mean": float(t[mask].mean()) if mask.any() else 0.0,
        "tsnr_median": float(np.median(t[mask])) if mask.any() else 0.0,
        "dvars_mean": float(dv[1:].mean()) if dv.size > 1 else 0.0,
        "dvars_max": float(dv.max()),
        "gcor": gcor(data, mask),
    }
    fd = None
    if params is not None:
        fd = framewise_displacement(params, radius_mm)
        out["fd_mean"] = float(fd.mean())
        out["fd_max"] = float(fd.max())
        out["radius_mm"] = float(radius_mm)
    flags = spikes(fd if fd is not None else np.zeros_like(dv), dv, fd_thr, dvars_thr)
    out["n_spikes"] = int(flags.sum())
    out["spike_indices"] = [int(i) for i in np.flatnonzero(flags)]
    return out


def _import_mpl():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError("install brkraw-fmri[report] (matplotlib) for QC reports") from None
    return plt


def _mosaic(ax, vol, mask, n=8):
    """Axial slice mosaic of a 3D map into one axes."""
    zs = np.flatnonzero(mask.any(axis=(0, 1))) if mask.any() else np.arange(vol.shape[2])
    pick = zs[np.linspace(0, len(zs) - 1, min(n, len(zs))).round().astype(int)]
    tiles = [np.where(mask[:, :, z], vol[:, :, z], np.nan).T[::-1] for z in pick]
    cols = min(4, len(tiles))
    rows = int(np.ceil(len(tiles) / cols))
    h, w = tiles[0].shape
    canvas = np.full((rows * h, cols * w), np.nan)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        canvas[r * h:(r + 1) * h, c * w:(c + 1) * w] = t
    ax.imshow(canvas, cmap="gray", interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])


def report(data4d, mask, tr, *, motion=None, fd=None, dvars=None, tsnr=None, title="QC report",
           info=None, out_path, fd_thr=0.5, dvars_thr=1.5):
    """Write a QC report: multi-page PDF (out_path ends .pdf) or one PNG summary page (.png).

    Contents: header (scan, date, version, TR, volumes, preprocessing), motion parameters,
    FD with threshold and spike marks, DVARS, tSNR / mean / SD mosaics, carpet plot, summary
    table (mean/max FD, spikes, mean tSNR, GCOR). ``motion`` is (t, 6) FSL order (mm, rad);
    ``fd``, ``dvars`` and ``tsnr`` are computed when not given. Returns the summary dict.
    """
    import os

    plt = _import_mpl()
    from . import __version__
    from .motion import plot_data

    data = np.asarray(data4d, dtype=float)
    if data.ndim != 4:
        raise ValueError("data4d must be 4D (x, y, z, t)")
    m = _mask(data, mask)
    ext = os.path.splitext(str(out_path))[1].lower()
    if ext not in (".pdf", ".png"):
        raise ValueError("out_path must end with .pdf or .png")
    info = dict(info or {})
    nt = data.shape[3]
    if fd is None and motion is not None:
        fd = framewise_displacement(motion)
    dv = np.asarray(dvars if dvars is not None else globals()["dvars"](data, m), dtype=float)
    ts_map = np.asarray(tsnr if tsnr is not None else globals()["tsnr"](data, m), dtype=float)
    fdv = None if fd is None else np.asarray(fd, dtype=float)
    flags = spikes(fdv if fdv is not None else np.zeros(nt), dv, fd_thr, dvars_thr)
    summary = {
        "fd_mean": None if fdv is None else float(fdv.mean()),
        "fd_max": None if fdv is None else float(fdv.max()),
        "n_spikes": int(flags.sum()),
        "tsnr_mean": float(ts_map[m].mean()),
        "gcor": gcor(data, m),
    }
    t = np.arange(nt) * tr

    def fmt(v):
        return "n/a" if v is None else "%.3f" % v

    f1 = plt.figure(figsize=(8.5, 11))
    f1.suptitle(title, fontsize=14)
    ax = f1.add_axes([0.08, 0.80, 0.84, 0.12])
    ax.axis("off")
    head = [("scan", info.get("scan", "")), ("date", info.get("date", "")),
            ("brkraw-fmri", __version__), ("TR (s)", "%g" % tr), ("volumes", str(nt)),
            ("preprocessing", str(info.get("preprocessing", "")))]
    ax.text(0, 1, "\n".join("%s: %s" % kv for kv in head), va="top", family="monospace", fontsize=9)
    rows = [["mean FD (mm)", fmt(summary["fd_mean"])], ["max FD (mm)", fmt(summary["fd_max"])],
            ["spikes", str(summary["n_spikes"])], ["mean tSNR", fmt(summary["tsnr_mean"])],
            ["GCOR", fmt(summary["gcor"])]]
    tab = f1.add_axes([0.08, 0.60, 0.84, 0.18])
    tab.axis("off")
    tab.table(cellText=rows, colLabels=["metric", "value"], loc="center", cellLoc="left")
    a_fd = f1.add_axes([0.08, 0.34, 0.84, 0.18])
    if fdv is not None:
        a_fd.plot(t, fdv, lw=1)
        a_fd.axhline(fd_thr, color="r", ls="--", lw=0.8)
        idx = np.flatnonzero(fdv > fd_thr)
        a_fd.plot(t[idx], fdv[idx], "rv", ms=4)
    else:
        a_fd.text(0.5, 0.5, "no motion data", ha="center", transform=a_fd.transAxes)
    a_fd.set_ylabel("FD (mm)")
    a_dv = f1.add_axes([0.08, 0.08, 0.84, 0.18])
    a_dv.plot(t, dv, lw=1)
    a_dv.axhline(dvars_thr, color="r", ls="--", lw=0.8)
    a_dv.plot(t[dv > dvars_thr], dv[dv > dvars_thr], "rv", ms=4)
    a_dv.set_ylabel("DVARS")
    a_dv.set_xlabel("time (s)")
    figs = [f1]

    f2 = plt.figure(figsize=(8.5, 11))
    f2.suptitle("Motion parameters", fontsize=12)
    if motion is not None:
        pd = plot_data(motion)
        for i, (key, labs) in enumerate((("translations", "translation_labels"),
                                          ("rotations", "rotation_labels"))):
            a = f2.add_subplot(2, 1, i + 1)
            for j, lab in enumerate(pd[labs]):
                a.plot(t, pd[key][:, j], lw=1, label=lab)
            a.legend(fontsize=8)
            a.set_ylabel("mm" if i == 0 else "deg")
        a.set_xlabel("time (s)")
    else:
        f2.text(0.5, 0.5, "no motion data", ha="center")
    figs.append(f2)

    f3 = plt.figure(figsize=(8.5, 11))
    maps = [("tSNR", ts_map), ("mean", temporal_mean(data)), ("SD", temporal_std(data))]
    for i, (name, vol) in enumerate(maps):
        a = f3.add_axes([0.05, 0.70 - i * 0.2, 0.9, 0.18])
        a.set_title(name, fontsize=9)
        _mosaic(a, vol, m)
    a = f3.add_axes([0.08, 0.04, 0.84, 0.18])
    cp = carpet(data, m)
    cp = cp[:: max(1, cp.shape[0] // 400)]
    cp = (cp - cp.mean(axis=1, keepdims=True)) / np.maximum(cp.std(axis=1, keepdims=True), 1e-12)
    a.imshow(cp, aspect="auto", cmap="gray", vmin=-2, vmax=2, interpolation="nearest")
    a.set_title("carpet", fontsize=9)
    a.set_xlabel("volume")
    figs.append(f3)

    if ext == ".pdf":
        from matplotlib.backends.backend_pdf import PdfPages
        with PdfPages(str(out_path)) as pdf:
            for f in figs:
                pdf.savefig(f)
    else:
        figs[0].savefig(str(out_path), dpi=100)
    for f in figs:
        plt.close(f)
    return summary
