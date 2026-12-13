"""Check any forest: Hansen loss history, a back-test and a next-year forecast for a box around any point.

Works anywhere in the northern and eastern hemispheres that Hansen covers (all of Nigeria).
The forecast model is the one trained on Cross River State (train_forecast.py); outside similar
rainforest it is less reliable, which the local back-test makes visible.
"""
import math
import pickle
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window

from . import data, validate
from .validate import CELL, FEATURES, FOREST_PCT

RES = 0.00025  # Hansen pixel, degrees
BOX = 0.2  # side of the checked area, degrees (~22 km)
PAD = 0.03  # extra context around it for neighbourhood features
MODEL = Path(__file__).resolve().parent.parent / "models" / "forecast_crossriver.pkl"
LAST = data.HANSEN_LAST_YEAR  # 2024
NIGERIA = (2.6, 4.2, 14.7, 13.9)  # rough bounding box, west south east north

EXAMPLES = {
    "Oban forest belt, Cross River (our study area)": (5.30, 8.55),
    "Afi River forest, Cross River": (6.30, 8.95),
    "Omo forest, Ogun": (6.85, 4.40),
    "Okomu forest, Edo": (6.35, 5.30),
    "Ise forest, Ekiti": (7.40, 5.40),
}


def _tile(lat_top, lon_left):
    ns = f"{abs(lat_top):02d}{'N' if lat_top >= 0 else 'S'}"
    ew = f"{abs(lon_left):03d}{'E' if lon_left >= 0 else 'W'}"
    return data.HANSEN.replace("10N_000E", f"{ns}_{ew}")


def hansen_box(west, south, east, north):
    """Hansen lossyear and treecover for a box, read across tile edges if needed. Cached in data/areas/."""
    w, n = math.floor(west / RES) * RES, math.ceil(north / RES) * RES
    width, height = int(round((east - w) / RES)), int(round((n - south) / RES))
    path = data.DATA / "areas" / f"hansen_{w:.4f}_{n:.4f}_{width}x{height}.npz"
    if not path.exists():
        out = {k: np.zeros((height, width), np.uint8) for k in ("lossyear", "treecover")}
        s, e = n - height * RES, w + width * RES
        tops = range(math.ceil((s + 1e-9) / 10) * 10, math.ceil((n - 1e-9) / 10) * 10 + 1, 10)
        lefts = range(math.floor(w / 10) * 10, math.floor((e - 1e-9) / 10) * 10 + 1, 10)
        with rasterio.Env(**data.GDAL_ENV):
            for top in tops:
                for left in lefts:
                    iw, ie = max(w, left), min(e, left + 10)
                    is_, in_ = max(s, top - 10), min(n, top)
                    if iw >= ie or is_ >= in_:
                        continue
                    col0, row0 = int(round((iw - left) / RES)), int(round((top - in_) / RES))
                    wd, ht = int(round((ie - iw) / RES)), int(round((in_ - is_) / RES))
                    c, r = int(round((iw - w) / RES)), int(round((n - in_) / RES))
                    for key, layer in (("lossyear", "lossyear"), ("treecover", "treecover2000")):
                        with rasterio.open("/vsicurl/" + _tile(top, left).format(layer=layer)) as ds:
                            out[key][r:r + ht, c:c + wd] = ds.read(1, window=Window(col0, row0, wd, ht))
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **out)
    z = np.load(path)
    return dict(lossyear=z["lossyear"], treecover=z["treecover"], transform=from_origin(w, n, RES, RES))


def load_model():
    return pickle.loads(MODEL.read_bytes())["model"]


def reason(x):
    f = dict(zip(FEATURES, x))
    if f["new_1y"] > 0.01:
        return f"Partly cleared in {LAST}"
    if f["nbr_new_1y"] > 0.01:
        return f"Next to clearing seen in {LAST}"
    if f["new_3y"] > 0.01:
        return "Cleared within the last three years"
    if f["nbr_new_3y"] > 0.02 or f["wide_new_3y"] > 0.02:
        return "Recent clearing nearby"
    if f["dist_edge"] < 5:
        return "On the edge of the forest"
    return "Matches past clearing patterns"


def box_around(lat, lon):
    half = BOX / 2
    return lon - half, lat - half, lon + half, lat + half


def analyse(lat, lon, model):
    """Everything the dashboard shows for one area. Downloads Hansen for the box the first time (~15-40 s)."""
    w, s, e, n = box_around(lat, lon)
    h = hansen_box(w - PAD, s - PAD, e + PAD, n + PAD)
    ny, nx = h["lossyear"].shape[0] // CELL, h["lossyear"].shape[1] // CELL
    # cells whose centre lies in the box
    t = h["transform"]
    ci, cj = np.mgrid[:ny, :nx]
    clon, clat = t.c + (cj + .5) * CELL * RES, t.f - (ci + .5) * CELL * RES
    inside = ((clon >= w) & (clon <= e) & (clat >= s) & (clat <= n)).ravel()

    # pixel-level area figures for the box itself
    r0, r1 = int(round((t.f - n) / RES)), int(round((t.f - s) / RES))
    c0, c1 = int(round((w - t.c) / RES)), int(round((e - t.c) / RES))
    ly, tc = h["lossyear"][r0:r1, c0:c1], h["treecover"][r0:r1, c0:c1]
    px_ha = (RES * 111_320) ** 2 * math.cos(math.radians(lat)) / 1e4
    forest = tc >= FOREST_PCT
    yearly = np.bincount(ly[forest].ravel(), minlength=LAST - 2000 + 1)[1:] * px_ha
    forest_2000 = float(forest.sum() * px_ha)
    lost = float(yearly.sum())

    # back-test: forecast LAST from data to LAST-1, checked against what happened
    Xb, vb, _ = validate.cell_features(h, LAST - 1)
    yb = validate.cell_labels(h, LAST)
    mb = vb & inside
    back = None
    if mb.sum() >= 30 and 0 < yb[mb].sum() < mb.sum():
        back = dict(model=validate.scores(model.predict_proba(Xb[mb])[:, 1], yb[mb]),
                    rule=validate.scores(validate.heuristic(Xb[mb]), yb[mb]))

    # forecast for next year from all data
    X, valid, shape = validate.cell_features(h, LAST)
    m = valid & inside
    risk = np.full(len(valid), np.nan)
    if m.any():
        risk[m] = model.predict_proba(X[m])[:, 1]
    # ten highest-risk cells that are not neighbours (centres at least ~600 m apart), so visits spread out
    order, taken = [], []
    for idx in np.argsort(-np.nan_to_num(risk, nan=-1)):
        if not m[idx]:
            continue
        i, j = divmod(int(idx), nx)
        if all(max(abs(i - a), abs(j - b)) >= 2 for a, b in taken):
            order.append(idx)
            taken.append((i, j))
        if len(order) == 10:
            break
    watch = []
    for rank, idx in enumerate(order, start=1):
        i, j = divmod(int(idx), nx)
        watch.append(dict(rank=rank, lat=float(clat[i, j]), lon=float(clon[i, j]), risk=float(risk[idx]),
                          reason=reason(X[idx]), i=i, j=j))
    return dict(lat=lat, lon=lon, bbox=(w, s, e, n), hansen=h, crop=(r0, r1, c0, c1), shape=(ny, nx),
                inside=inside.reshape(ny, nx), risk=risk.reshape(ny, nx), watch=watch, back=back,
                yearly=yearly, forest_2000=forest_2000, lost=lost, forest_share=float(forest.mean()),
                forest_cells=int(m.sum()))


def overlays(res):
    """Transparent layers for a web map: (clearing by period, forecast risk) as PIL RGBA images, plus bounds."""
    from PIL import Image

    r0, r1, c0, c1 = res["crop"]
    h = res["hansen"]
    ly, tc = h["lossyear"][r0:r1, c0:c1], h["treecover"][r0:r1, c0:c1]
    lost = (tc >= FOREST_PCT) & (ly > 0)
    y = ly.astype(int) + 2000
    loss = np.zeros(ly.shape + (4,), np.uint8)
    loss[lost & (y < LAST - 4)] = (176, 150, 120, 200)
    loss[lost & (y >= LAST - 4) & (y < LAST)] = (214, 128, 52, 235)
    loss[lost & (y == LAST)] = (242, 194, 48, 255)

    risk = np.zeros(ly.shape + (4,), np.uint8)
    rk = res["risk"]
    vals = rk[np.isfinite(rk)]
    if vals.size:
        cut, top = np.percentile(vals, 85), vals.max() or 1
        for i, j in zip(*np.nonzero(np.isfinite(rk) & (rk >= cut))):
            a = int(70 + 110 * min(rk[i, j] / top, 1))
            ys, xs = slice(max(i * CELL - r0, 0), max((i + 1) * CELL - r0, 0)), slice(max(j * CELL - c0, 0), max((j + 1) * CELL - c0, 0))
            risk[ys, xs] = (224, 71, 91, a)
    t = h["transform"]
    bounds = [[t.f - r1 * RES, t.c + c0 * RES], [t.f - r0 * RES, t.c + c1 * RES]]
    return Image.fromarray(loss, "RGBA"), Image.fromarray(risk, "RGBA"), bounds
