"""Build the static results site in web/ (deployed to Vercel). Run validate_real.py first.

Writes web/results.json and web/img/: before/after Sentinel-2 images of the study area plus transparent
overlay layers (Hansen loss, ForestWatch detections, forecast top-risk cells), all on the same 10 m grid.
"""
import json
import pickle
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.warp import reproject

from forestwatch import alerts, data, pipeline, validate
from forestwatch.sim import CAUSES

ROOT = Path(__file__).parent
WEB, IMG = ROOT / "web", ROOT / "web" / "img"
IMG.mkdir(parents=True, exist_ok=True)
for old in IMG.glob("*"):
    old.unlink()
STEP = 2  # 10 m pixels -> 20 m on the web map

real = json.loads((ROOT / "results" / "real_validation.json").read_text())
ml_path, mask_path = ROOT / "results" / "detection_ml.json", ROOT / "results" / "detection_ml_mask.npz"
learned = json.loads(ml_path.read_text()) if ml_path.exists() else None


def pool_max(mask, k=STEP):
    h, w = mask.shape[0] // k * k, mask.shape[1] // k * k
    return mask[:h, :w].reshape(h // k, k, w // k, k).max(axis=(1, 3))


def pool_mean(a, k=STEP):
    h, w = a.shape[0] // k * k, a.shape[1] // k * k
    return np.nanmean(a[:h, :w].reshape(h // k, k, w // k, k), axis=(1, 3))


def false_colour(red, nir, lo, hi):
    """Vegetation-style composite shared by both dates so they compare fairly: forest green, bare ground earth-brown."""
    r = np.clip((red - lo[0]) / (hi[0] - lo[0]), 0, 1)
    g = np.clip((nir - lo[1]) / (hi[1] - lo[1]), 0, 1)
    img = np.stack([r * 0.92 + 0.08, g * 0.55 + r * 0.38 + 0.08, r * 0.38 + g * 0.08 + 0.05], -1) ** 0.9
    return (np.nan_to_num(np.clip(img, 0, 1)) * 255).astype(np.uint8)


def layer(mask, rgba):
    out = np.zeros(mask.shape + (4,), np.uint8)
    out[mask] = rgba
    return Image.fromarray(out, "RGBA")


# ---------------- real study area ----------------
dt = validate.detection_experiment(log=lambda *_: None)
b, c = dt["base"], dt["cur"]
both = np.concatenate([b["red"][np.isfinite(b["red"])], c["red"][np.isfinite(c["red"])]])
bothn = np.concatenate([b["nir"][np.isfinite(b["nir"])], c["nir"][np.isfinite(c["nir"])]])
lo = (np.percentile(both, 1), np.percentile(bothn, 1))
hi = (np.percentile(both, 99.5), np.percentile(bothn, 99.5))
for name, d in (("before", b), ("after", c)):
    img = false_colour(pool_mean(d["red"]), pool_mean(d["nir"]), lo, hi)
    Image.fromarray(img).save(IMG / f"{name}.jpg", quality=86, optimize=True)

pred = dt["det"]["loss"] & dt["valid"]
if learned and mask_path.exists():  # show the learned detector (validate_detection.py) instead of the NDVI rule
    mz = np.load(mask_path)
    shape = tuple(mz["shape"])
    if shape == pred.shape:
        pred = np.unpackbits(mz["detected"])[: shape[0] * shape[1]].reshape(shape).astype(bool)
layer(pool_max(dt["truth"]), (242, 194, 48, 235)).save(IMG / "layer_loss.png", optimize=True)
layer(pool_max(pred), (34, 211, 238, 255)).save(IMG / "layer_detected.png", optimize=True)

fz = np.load(ROOT / "results" / "forecast_last.npz")
risk = np.where(fz["inside"], fz["risk"], np.nan)
top = (risk >= np.nanpercentile(risk, 85)).astype(np.uint8)
on_grid = np.zeros(b["shape"], np.uint8)
reproject(top, on_grid, src_transform=rasterio.Affine(*fz["cell_transform"]), src_crs="EPSG:4326",
          dst_transform=b["transform"], dst_crs=data.UTM, resampling=Resampling.nearest)
risk_rgba = np.zeros(pool_max(on_grid > 0).shape + (4,), np.uint8)
m = pool_max(on_grid > 0)
risk_rgba[m] = (224, 71, 91, 85)
edge = m & ~np.pad(m, 1)[2:, 1:-1] | m & ~np.pad(m, 1)[:-2, 1:-1] | m & ~np.pad(m, 1)[1:-1, 2:] | m & ~np.pad(m, 1)[1:-1, :-2]
risk_rgba[edge] = (224, 71, 91, 230)
Image.fromarray(risk_rgba, "RGBA").save(IMG / "layer_risk.png", optimize=True)
map_size = Image.open(IMG / "before.jpg").size

# ---------------- practice scenes ----------------
cache = ROOT / ".cache" / "forecaster.pkl"
trained = pickle.loads(cache.read_bytes()) if cache.exists() else pipeline.train_forecaster()
practice = []
for seed in (100, 101, 102, 103):
    s = pipeline.run_scene(seed, trained)
    practice.append(dict(seed=seed, f1=s["det_scores"]["f1"], cause_ok=s["cause_scores"]["correct"],
                         cause_total=s["cause_scores"]["total"], capture=s["fc_scores"]["capture"],
                         auc=s["fc_scores"]["auc"], watch_hits=int(sum(w["hit"] for w in s["watch"]))))
    if seed == 100:
        red, nir = s["cur"]
        img = false_colour(red, nir, (0.0, 0.0), (0.6, 0.7)).astype(float)
        lut = np.zeros(s["det"]["groups"].max() + 1, int)
        for a in s["det"]["alerts"]:
            lut[a["gid"]] = a["cause_id"]
        cause = lut[s["det"]["groups"]]
        colours = {1: (242, 194, 48), 2: (224, 71, 91), 3: (168, 120, 255), 4: (34, 211, 238)}
        for k, col in colours.items():
            img[cause == k] = col
        Image.fromarray(img.astype(np.uint8)).save(IMG / "practice.jpg", quality=86)
        messages = [alerts.detection_message(s["det"]["alerts"][0]), alerts.watch_message(s["watch"][0])]
        practice_alerts = [dict(id=a["id"], cause=a["cause"], area_ha=round(a["area_ha"], 1),
                                confidence=round(a["confidence"], 2), msg=alerts.detection_message(a), x=a["col"] / red.shape[1], y=a["row"] / red.shape[0])
                           for a in s["det"]["alerts"]]

site = dict(
    real=real,
    learned=learned,
    map=dict(width=map_size[0], height=map_size[1], pixel_m=10 * STEP, bbox=data.STUDY.bbox, forecast_year=int(fz["year"])),
    practice=dict(
        scenes=practice, messages=messages, alerts=practice_alerts, causes=[CAUSES[k] for k in (1, 2, 3, 4)],
        mean=dict(f1=float(np.mean([p["f1"] for p in practice])),
                  cause_ok=sum(p["cause_ok"] for p in practice), cause_total=sum(p["cause_total"] for p in practice),
                  capture=float(np.mean([p["capture"] for p in practice])),
                  auc=float(np.mean([p["auc"] for p in practice])))),
)
(WEB / "results.json").write_text(json.dumps(site, indent=2))
print("site written to", WEB, "map", map_size)
