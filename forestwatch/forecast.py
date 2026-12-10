"""Early-warning forecast: score each 300 m forest cell on how likely clearing is next year."""
import numpy as np
from scipy import ndimage as ndi
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from .sim import PX_M, SIZE, YEARS, _dist, make_world, to_latlon

CELL = 30
N = SIZE // CELL
FEATURES = ["forest", "cleared", "new_last_year", "nbr_cleared", "nbr_new", "dist_clearing", "dist_road", "edge"]
MIN_NEW_PX = 20


def _cells(a):
    return a.reshape(N, CELL, N, CELL).mean(axis=(1, 3))


def cell_features(world, t):
    """Features from loss up to year t only. Returns X (N*N, 8) and a forest-cell mask."""
    cleared = (world.loss_year >= 0) & (world.loss_year <= t)
    new = world.loss_year == t
    road = (world.cause == 2) & cleared | world.main_road
    forest_now = world.forest0 & ~cleared
    f_forest, f_cleared, f_new = _cells(forest_now), _cells(cleared), _cells(new)

    def ring(a):
        return (ndi.uniform_filter(a, 3, mode="constant") * 9 - a) / 8

    ii, jj = np.mgrid[:N, :N]
    edge = np.minimum.reduce([ii, jj, N - 1 - ii, N - 1 - jj])
    cols = [
        f_forest, f_cleared, f_new, ring(f_cleared), ring(f_new),
        _cells(np.minimum(_dist(cleared), 300)) / 10, _cells(np.minimum(_dist(road), 300)) / 10, edge,
    ]
    X = np.stack([c.ravel() for c in cols], axis=1)
    return X, f_forest.ravel() > 0.3


def cell_labels(world, year):
    return (_cells(world.loss_year == year).ravel() * CELL * CELL >= MIN_NEW_PX).astype(int)


def fit(X, y, w=None):
    model = GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0)
    return model.fit(X, y, sample_weight=w)


def training_set(seeds):
    Xs, ys = [], []
    for s in seeds:
        w = make_world(s)
        for t in range(YEARS - 1):
            X, valid = cell_features(w, t)
            Xs.append(X[valid])
            ys.append(cell_labels(w, t + 1)[valid])
    return np.vstack(Xs), np.concatenate(ys)


def forecast_metrics(p, y, valid, top_frac=0.15):
    pv, yv = p[valid], y[valid]
    k = int(np.ceil(top_frac * len(pv)))
    caught = yv[np.argsort(-pv)[:k]].sum()
    return dict(
        top_frac=top_frac, capture=float(caught / max(yv.sum(), 1)),
        auc=float(roc_auc_score(yv, pv)) if 0 < yv.sum() < len(yv) else float("nan"),
        positives=int(yv.sum()), cells=int(len(pv)),
    )


def reason(x):
    f = dict(zip(FEATURES, x))
    if f["new_last_year"] > 0.01:
        return "partly cleared last year"
    if f["nbr_new"] > 0.01:
        return "next to clearing seen last year"
    if f["dist_road"] < 3:
        return "close to a logging road"
    if f["nbr_cleared"] > 0.05:
        return "surrounded by cleared land"
    return "matches past clearing patterns"


def watch_list(p, X, valid, y=None, k=10):
    p = np.where(valid, p, -1)
    out = []
    for idx in np.argsort(-p)[:k]:
        r, c = divmod(int(idx), N)
        lat, lon = to_latlon(r * CELL + CELL / 2, c * CELL + CELL / 2)
        out.append(dict(
            cell=f"R{r:02d}C{c:02d}", r=r, c=c, idx=int(idx), risk=float(p[idx]), reason=reason(X[idx]),
            lat=lat, lon=lon, hit=None if y is None else bool(y[idx]),
        ))
    return out
