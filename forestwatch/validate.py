"""Phase 2 validation on real data: forecast against Hansen loss, detection of Sentinel-2 change against Hansen.

Forecast: train on Cross River forest OUTSIDE the study area for label years up to TRAIN_LAST, test inside the
study area on later years. Held out in space and time, so the score is an honest estimate.

Detection: compare dry-season Sentinel-2 composites a year apart and check against Hansen loss for that year.
"""
import numpy as np
from rasterio.windows import from_bounds
from scipy import ndimage as ndi
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from . import data
from .detect import detect

FOREST_PCT = 30  # Hansen canopy % counted as forest (Global Forest Watch convention)
CELL = 11  # Hansen pixels per cell side: 11 x ~27.7 m, about 300 m
MIN_LOSS_PX = 3  # a cell counts as cleared with at least 3 Hansen pixels (~0.23 ha) of new loss
TRAIN_FIRST, TRAIN_LAST = 2010, 2021  # label years used for training
TEST_YEARS = (2022, 2023, 2024)
TOP_FRAC = 0.15
FEATURES = ["forest_left", "cleared", "new_1y", "new_3y", "nbr_cleared", "nbr_new_1y", "nbr_new_3y",
            "wide_new_3y", "dist_recent", "dist_edge", "trend"]


def _blocks(a, n=CELL):
    h, w = a.shape[0] // n * n, a.shape[1] // n * n
    return a[:h, :w].reshape(h // n, n, w // n, n).mean(axis=(1, 3))


def _ring(a, size):
    k = size * size
    return (ndi.uniform_filter(a, size, mode="constant") * k - a) / (k - 1)


def cell_features(h, t):
    """Features from Hansen loss up to year t (calendar year) only. Returns X (cells, F), valid mask, grid shape."""
    ly, forest = h["lossyear"], h["treecover"] >= FOREST_PCT
    y = t - 2000
    lost = forest & (ly > 0) & (ly <= y)
    new1 = forest & (ly == y)
    new3 = forest & (ly > y - 3) & (ly <= y)
    old = forest & (ly > 0) & (ly <= y - 3)
    left = forest & ~lost
    dist_recent = np.minimum(ndi.distance_transform_edt(~new3), 100) if new3.any() else np.full(ly.shape, 100.0)
    dist_edge = np.minimum(ndi.distance_transform_edt(left), 100)  # pixels to nearest non-forest/cleared
    f_left, f_lost, f_new1, f_new3 = _blocks(left), _blocks(lost), _blocks(new1), _blocks(new3)
    cols = [
        f_left, f_lost, f_new1, f_new3,
        _ring(f_lost, 3), _ring(f_new1, 3), _ring(f_new3, 3), _ring(f_new3, 7),
        _blocks(dist_recent), _blocks(dist_edge),
        f_new3 - _blocks(old) / 3,
    ]
    X = np.stack([c.ravel() for c in cols], axis=1).astype(np.float32)
    return X, f_left.ravel() > 0.3, f_left.shape


def cell_labels(h, year):
    new = (h["treecover"] >= FOREST_PCT) & (h["lossyear"] == year - 2000)
    return (_blocks(new) * CELL * CELL >= MIN_LOSS_PX - 1e-6).ravel().astype(int)


def study_mask(region_h, shape):
    """Cells of the region grid that fall inside the study area."""
    win = from_bounds(*data.STUDY.bbox, region_h["transform"])
    m = np.zeros(shape, bool)
    r0, c0 = int(win.row_off // CELL), int(win.col_off // CELL)
    m[r0:int(np.ceil((win.row_off + win.height) / CELL)), c0:int(np.ceil((win.col_off + win.width) / CELL))] = True
    return m.ravel()


def scores(p, y, k=10):
    k15 = int(np.ceil(TOP_FRAC * len(p)))
    order = np.argsort(-p)
    return dict(
        cells=int(len(p)), positives=int(y.sum()), base_rate=float(y.mean()),
        capture=float(y[order[:k15]].sum() / max(y.sum(), 1)),
        auc=float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan"),
        watch_hits=int(y[order[:k]].sum()),
    )


def heuristic(X):
    """Simple rule a ranger might use: 'near last few years' clearing'."""
    f = dict(zip(FEATURES, X.T))
    return f["new_3y"] + f["nbr_new_3y"] + 0.5 * f["wide_new_3y"] - 0.001 * f["dist_recent"]


def forecast_experiment(log=print):
    h = data.hansen(data.REGION)
    inside = None
    Xtr, ytr = [], []
    for year in range(TRAIN_FIRST, TRAIN_LAST + 1):
        X, valid, shape = cell_features(h, year - 1)
        if inside is None:
            inside = study_mask(h, shape)
        keep = valid & ~inside
        Xtr.append(X[keep])
        ytr.append(cell_labels(h, year)[keep])
    Xtr, ytr = np.vstack(Xtr), np.concatenate(ytr)
    log(f"training cells {len(ytr):,} ({ytr.mean():.1%} cleared next year), study area held out")
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                           l2_regularization=1.0, random_state=0).fit(Xtr, ytr)
    rows = []
    for year in TEST_YEARS:
        X, valid, _ = cell_features(h, year - 1)
        y = cell_labels(h, year)
        m = valid & inside
        p = model.predict_proba(X[m])[:, 1]
        row = dict(year=year, model=scores(p, y[m]), rule=scores(heuristic(X[m]), y[m]))
        rows.append(row)
        grid = np.full(len(y), np.nan)
        grid[m] = p
        last = dict(year=year, risk=grid.reshape(shape), cleared=y.reshape(shape), inside=inside.reshape(shape))
        log(f"{year}: model capture {row['model']['capture']:.0%} AUC {row['model']['auc']:.2f} "
            f"watch {row['model']['watch_hits']}/10 | rule capture {row['rule']['capture']:.0%} "
            f"AUC {row['rule']['auc']:.2f} watch {row['rule']['watch_hits']}/10 | "
            f"{row['model']['positives']}/{row['model']['cells']} cells cleared")
    return dict(model=model, rows=rows, n_train=int(len(ytr)), last=last)


# ---------------- detection ----------------

def _utm_to_latlon(transform):
    from rasterio.warp import transform as tr

    def f(row, col):
        x, y = transform * (col + 0.5, row + 0.5)
        lon, lat = tr(data.UTM, "EPSG:4326", [x], [y])
        return float(lat[0]), float(lon[0])
    return f


def patch_scores(pred, truth, valid, min_px=50, buffer_px=3):
    """Patch-level: share of detected patches that touch true loss, and of true patches (>= min_px) found."""
    tb = ndi.binary_dilation(truth, iterations=buffer_px)
    pb = ndi.binary_dilation(pred, iterations=buffer_px)
    lp, n_p = ndi.label(pred)
    lt, n_t = ndi.label(truth & valid)
    sizes_t = np.bincount(lt.ravel())
    p_hit = np.unique(lp[tb & (lp > 0)]).size
    big = np.nonzero(sizes_t >= min_px)[0]
    big = big[big > 0]
    t_hit = np.intersect1d(np.unique(lt[pb & (lt > 0)]), big).size
    return dict(detected=int(n_p), detected_on_loss=int(p_hit), precision=p_hit / max(n_p, 1),
                true_patches=int(big.size), true_found=int(t_hit), recall=t_hit / max(big.size, 1))


def adaptive_threshold(b, c, k=3.0):
    """Label-free threshold: the scene-wide NDVI shift between seasons (haze, phenology) and the noise of
    forest pixels around it. Loss = drop larger than shift + k robust standard deviations."""
    nd = lambda d: (d["nir"] - d["red"]) / (d["nir"] + d["red"] + 1e-6)
    vb, vc = nd(b), nd(c)
    drop = (vb - vc)[(vb > 0.6) & np.isfinite(vc)]
    shift = float(np.median(drop))
    sigma = float(1.4826 * np.median(np.abs(drop - shift)))
    return shift, max(k * sigma, 0.1)


def loss_truth(hansen, comp, year):
    """Hansen loss for `year` on a composite's 10 m grid, and the forest still standing at the baseline date.

    Loss in the year before `year` also falls between a two-years-apart image pair, so it is left out of
    both truth and forest (neither counted right nor wrong)."""
    g = data.hansen_on_grid(hansen, comp["transform"], comp["shape"])
    forest_then = (g["treecover"] >= FOREST_PCT) & ~((g["lossyear"] > 0) & (g["lossyear"] < year - 2000))
    return forest_then & (g["lossyear"] == year - 2000), forest_then


def score_masks(pred, truth, valid):
    """Pixel, 300 m cell and patch scores for a predicted loss mask (all masks on the same 10 m grid)."""
    tp, fp, fn = (pred & truth).sum(), (pred & ~truth).sum(), (~pred & truth & valid).sum()
    px = dict(precision=float(tp / max(tp + fp, 1)), recall=float(tp / max(tp + fn, 1)))
    px["f1"] = 2 * px["precision"] * px["recall"] / max(px["precision"] + px["recall"], 1e-9)
    patch = patch_scores(pred, truth, valid)
    n = 30  # 300 m cells: a cell counts with >= 0.25 ha detected / lost
    cell_p = _blocks(pred.astype(float), n) * n * n >= 25
    cell_t = _blocks(truth.astype(float), n) * n * n >= 25
    cell_v = _blocks(valid.astype(float), n) > 0.5
    ctp = (cell_p & cell_t & cell_v).sum()
    cell = dict(precision=float(ctp / max((cell_p & cell_v).sum(), 1)),
                recall=float(ctp / max((cell_t & cell_v).sum(), 1)), loss_cells=int((cell_t & cell_v).sum()))
    return px, cell, patch


# Baseline is the dry season BEFORE the loss year, current is the dry season after it, so the whole
# calendar year of Hansen loss falls between the two images.
def detection_experiment(base=("2022-12-01", "2023-02-28"), cur=("2024-12-01", "2025-02-28"), year=2024, log=print,
                         area=data.STUDY, hansen=None, max_scenes=14):
    """area: any data.Area; hansen: its Hansen dict (defaults to the study area cut from the Cross River region)."""
    b = data.composite(area, *base, max_scenes=max_scenes)
    c = data.composite(area, *cur, max_scenes=max_scenes)
    nodata = ~np.isfinite(b["red"]) | ~np.isfinite(c["red"])
    shift, min_drop = adaptive_threshold(b, c)
    log(f"adaptive threshold: scene shift {shift:.3f}, min drop {min_drop:.3f} (no labels used)")
    det = detect((b["red"], b["nir"]), (c["red"], c["nir"]), nodata=nodata,
                 to_latlon=_utm_to_latlon(b["transform"]), px_m=10, shift=shift, min_drop=min_drop)
    hs = hansen if hansen is not None else data.sub_area(data.hansen(data.REGION), data.REGION, data.STUDY)
    truth, forest_then = loss_truth(hs, b, year)
    valid = ~det["cloud"] & forest_then
    pred = det["loss"] & valid
    px, cell, patch = score_masks(pred, truth, valid)
    log(f"detection {year}: scenes {len(b['scenes'])}+{len(c['scenes'])}, clear {valid.mean() / forest_then.mean():.0%} of forest | "
        f"pixel P {px['precision']:.2f} R {px['recall']:.2f} F1 {px['f1']:.2f} | "
        f"300 m cell P {cell['precision']:.2f} R {cell['recall']:.2f} | "
        f"patches: {patch['detected_on_loss']}/{patch['detected']} alerts on real loss, "
        f"{patch['true_found']}/{patch['true_patches']} loss patches >= 0.5 ha found")
    return dict(det=det, base=b, cur=c, truth=truth, valid=valid, forest=forest_then,
                pixel=px, cell=cell, patch=patch, year=year, shift=shift, min_drop=min_drop)
