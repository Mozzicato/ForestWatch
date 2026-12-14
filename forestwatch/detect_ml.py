"""Learned loss detection: a classifier on before/after Sentinel-2 composites with shortwave-infrared bands.

Replaces the single NDVI-drop rule with ~20 per-pixel features (NDVI, NBR, NDMI before/after/change,
raw band changes, and neighbourhood averages), trained on Hansen loss labels from OTHER forests.

Honest test: train on some areas, pick the probability threshold on those same training areas,
then score an area the model never saw.
"""
import numpy as np
from scipy import ndimage as ndi
from sklearn.ensemble import HistGradientBoostingClassifier

from . import data, validate
from .detect import build_alerts, ndvi

BANDS = ("red", "nir", "swir16", "swir22")
SEASONS = (("2022-12-01", "2023-02-28"), ("2024-12-01", "2025-02-28"))
YEAR = 2024
MAX_SCENES = 8


def _nd(a, b):
    return (a - b) / (a + b + 1e-6)


def features(b, c):
    """Per-pixel features (H*W, F) and a no-data mask. Changes are also given relative to the scene's own
    median change over forest, so a hazier or greener season does not look like loss (no labels used)."""
    idx = {}
    for t, d in (("b", b), ("a", c)):
        idx[f"ndvi_{t}"] = _nd(d["nir"], d["red"])
        idx[f"nbr_{t}"] = _nd(d["nir"], d["swir22"])
        idx[f"ndmi_{t}"] = _nd(d["nir"], d["swir16"])
    nodata = np.zeros(b["red"].shape, bool)
    for d in (b, c):
        for k in BANDS:
            nodata |= ~np.isfinite(d[k])
    forest_like = (idx["ndvi_b"] > 0.6) & ~nodata
    cols, names = [], []

    def add(name, arr):
        cols.append(np.nan_to_num(arr.astype(np.float32)).ravel())
        names.append(name)

    for k in ("ndvi", "nbr", "ndmi"):
        before, after = idx[f"{k}_b"], idx[f"{k}_a"]
        drop = before - after
        rel = drop - np.median(drop[forest_like])
        add(f"{k}_before", before)
        add(f"{k}_after", after)
        add(f"{k}_drop", rel)
        add(f"{k}_drop_3", ndi.uniform_filter(np.nan_to_num(rel), 3))
        add(f"{k}_drop_9", ndi.uniform_filter(np.nan_to_num(rel), 9))
    for k in BANDS:
        ch = c[k] - b[k]
        add(f"{k}_after", c[k])
        add(f"{k}_change", ch - np.median(ch[forest_like]))
    return np.stack(cols, axis=1), nodata, names


def _area_data(area, hansen):
    b = data.composite(area, *SEASONS[0], max_scenes=MAX_SCENES, bands=BANDS)
    c = data.composite(area, *SEASONS[1], max_scenes=MAX_SCENES, bands=BANDS)
    X, nodata, names = features(b, c)
    truth, forest = validate.loss_truth(hansen, b, YEAR)
    valid = forest & ~nodata
    return dict(b=b, c=c, X=X, nodata=nodata, truth=truth, forest=forest, valid=valid, names=names)


def train(areas, seed=0, neg_ratio=4, cap=200_000):
    """areas: list of (Area, hansen dict). Returns model, threshold chosen on the training areas, and names."""
    rng = np.random.default_rng(seed)
    Xs, ys, cached = [], [], []
    for area, h in areas:
        d = _area_data(area, h)
        cached.append(d)
        v, t = d["valid"].ravel(), d["truth"].ravel()
        pos = np.nonzero(v & t)[0]
        neg = np.nonzero(v & ~t)[0]
        pos = rng.choice(pos, min(len(pos), cap), replace=False)
        neg = rng.choice(neg, min(len(neg), neg_ratio * len(pos)), replace=False)
        Xs.append(d["X"][np.concatenate([pos, neg])])
        ys.append(np.r_[np.ones(len(pos)), np.zeros(len(neg))])
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=63,
                                           l2_regularization=1.0, random_state=seed).fit(np.vstack(Xs), np.concatenate(ys))
    # threshold that maximises pixel F1 over the full training areas (test area untouched)
    best = (0, 0.5)
    probs = [predict_proba(model, d["X"]) for d in cached]
    for thr in np.arange(0.3, 0.96, 0.025):
        tp = fp = fn = 0
        for d, p in zip(cached, probs):
            pred = (p.reshape(d["valid"].shape) >= thr) & d["valid"]
            tp += (pred & d["truth"]).sum()
            fp += (pred & ~d["truth"]).sum()
            fn += (~pred & d["truth"] & d["valid"]).sum()
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best[0]:
            best = (f1, float(thr))
    return dict(model=model, threshold=best[1], train_f1=float(best[0]), names=cached[0]["names"])


def predict_proba(model, X, chunk=500_000):
    out = np.empty(len(X), np.float32)
    for i in range(0, len(X), chunk):
        out[i:i + chunk] = model.predict_proba(X[i:i + chunk])[:, 1]
    return out


def detect_area(trained, area, hansen):
    """Run the learned detector on an area and score it against Hansen. Returns masks, alerts and scores."""
    d = _area_data(area, hansen)
    prob = predict_proba(trained["model"], d["X"]).reshape(d["valid"].shape)
    cloud = ndi.binary_dilation(d["nodata"], iterations=3)
    mask = (prob >= trained["threshold"]) & d["forest"] & ~cloud
    vb, vc = ndvi(d["b"]["red"], d["b"]["nir"]), ndvi(d["c"]["red"], d["c"]["nir"])
    det = build_alerts(mask, cloud, vb, vc, validate._utm_to_latlon(d["b"]["transform"]), px_m=10, conf=prob)
    valid = d["valid"] & ~cloud
    pred = det["loss"] & valid
    px, cell, patch = validate.score_masks(pred, d["truth"], valid)
    return dict(det=det, prob=prob, base=d["b"], cur=d["c"], truth=d["truth"], valid=valid,
                pixel=px, cell=cell, patch=patch)


def ndvi_baseline(area, hansen):
    """The old NDVI-drop rule on the same 8-scene composites, for a like-for-like comparison."""
    d = _area_data(area, hansen)
    b, c = d["b"], d["c"]
    shift, min_drop = validate.adaptive_threshold(b, c)
    from .detect import detect
    det = detect((b["red"], b["nir"]), (c["red"], c["nir"]), nodata=d["nodata"], shift=shift, min_drop=min_drop,
                 to_latlon=validate._utm_to_latlon(b["transform"]), px_m=10)
    valid = d["valid"] & ~det["cloud"]
    px, cell, patch = validate.score_masks(det["loss"] & valid, d["truth"], valid)
    return dict(pixel=px, cell=cell, patch=patch)
