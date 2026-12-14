"""Loss detection and rule-based cause labelling."""
import numpy as np
from scipy import ndimage as ndi

from .sim import CAUSES, PX_M, to_latlon


def ndvi(red, nir):
    return (nir - red) / (nir + red + 1e-6)


def classify(n_sub, fill, elong, ndvi_after, area_px):
    if elong >= 4 and n_sub <= 2:
        return 2
    if (n_sub >= 3 and fill < 0.5) or area_px < 30:
        return 4
    if ndvi_after < 0.12:
        return 3
    return 1


def detect(base, cur, nodata=None, to_latlon=to_latlon, px_m=PX_M, min_ndvi=0.6, min_drop=0.3, shift=0.0):
    """base and cur are (red, nir) arrays. Returns loss mask, cloud mask, group labels and alerts.

    nodata: optional mask of pixels with no clear view (e.g. gaps in a cloud-free composite).
    to_latlon / px_m: map pixel row, col to lat, lon and give the pixel size (defaults: practice scene).
    min_ndvi / min_drop / shift: forest if baseline NDVI > min_ndvi; loss if NDVI fell by more than shift + min_drop.
    """
    (rb, nb), (rc, nc) = base, cur
    vb, vc = ndvi(rb, nb), ndvi(rc, nc)
    bad = (rb > 0.45) | (rc > 0.45)
    if nodata is not None:
        bad |= nodata
    cloud = ndi.binary_dilation(bad, iterations=3)
    loss = (vb > min_ndvi) & (vc < vb - shift - min_drop) & ~cloud
    return build_alerts(loss, cloud, vb, vc, to_latlon, px_m)


def build_alerts(loss, cloud, vb, vc, to_latlon=to_latlon, px_m=PX_M, conf=None):
    """Clean a loss mask (drop specks under 8 px), group nearby pixels into patches and describe each as an alert.

    vb / vc: NDVI before and after (used for the cause label). conf: optional per-pixel probability map;
    if given, an alert's confidence is the mean probability over its pixels.
    """
    loss = loss.copy()
    lab0 = ndi.label(loss)[0]
    small = np.bincount(lab0.ravel()) < 8
    small[0] = False
    loss &= ~small[lab0]

    sub = ndi.label(loss)[0]
    grp = ndi.label(ndi.binary_dilation(loss, iterations=4))[0] * loss
    alerts = []
    for i, slc in enumerate(ndi.find_objects(grp), start=1):
        if slc is None:
            continue
        m = grp[slc] == i
        coords = np.argwhere(m) + [slc[0].start, slc[1].start]
        area = len(coords)
        if area < 10:
            continue
        l2, l1 = np.linalg.eigvalsh(np.cov(coords.T) + np.eye(2) / 12)
        elong = float(np.sqrt(l1 / l2))
        fill = area / (4 * np.pi * np.sqrt(l1 * l2))
        n_sub = len(np.unique(sub[slc][m]))
        after = float(vc[slc][m].mean())
        drop = float((vb - vc)[slc][m].mean())
        cause = classify(n_sub, fill, elong, after, area)
        row, col = coords.mean(axis=0)
        lat, lon = to_latlon(row, col)
        if conf is None:
            c = float(np.clip(0.5 * min(drop / 0.5, 1) + 0.5 * min(area / 40, 1), 0.3, 0.99))
        else:
            c = float(np.clip(conf[slc][m].mean(), 0.01, 0.99))
        alerts.append(dict(
            gid=i, row=float(row), col=float(col), lat=lat, lon=lon, area_ha=area * px_m**2 / 1e4,
            confidence=c, cause_id=cause, cause=CAUSES[cause],
        ))
    alerts.sort(key=lambda a: -a["area_ha"])
    for k, a in enumerate(alerts, start=1):
        a["id"] = k
    return dict(loss=loss, cloud=cloud, groups=grp, alerts=alerts)


def score_detection(det, world, year):
    truth = world.loss_year == year
    valid = ~det["cloud"]
    pred = det["loss"]
    tp = (pred & truth & valid).sum()
    fp = (pred & ~truth & valid).sum()
    fn = (~pred & truth & valid).sum()
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return dict(precision=float(p), recall=float(r), f1=float(2 * p * r / max(p + r, 1e-9)))


def score_causes(det, world, year):
    """Compare each alert's cause with the majority true cause inside its footprint."""
    ok = total = 0
    for a in det["alerts"]:
        m = (det["groups"] == a["gid"]) & (world.loss_year == year)
        if not m.any():
            continue
        total += 1
        ok += int(np.bincount(world.cause[m]).argmax() == a["cause_id"])
    return dict(correct=ok, total=total, accuracy=ok / max(total, 1))
