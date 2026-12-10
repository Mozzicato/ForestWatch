"""Phase 2: validate ForestWatch Sentinel on real Cross River data. Writes results/real_validation.json and maps.

First run downloads Hansen GFC and Sentinel-2 data into data/ (a few minutes); later runs use the cache.
"""
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from forestwatch import data, validate

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
t0 = time.time()

print("== forecast: Hansen loss, study area held out in space and time")
fc = validate.forecast_experiment()
print("\n== detection: Sentinel-2 dry season 2022/23 vs 2024/25, checked against Hansen 2024 loss")
dt = validate.detection_experiment()


def mean(key, who):
    return float(np.mean([r[who][key] for r in fc["rows"]]))


summary = dict(
    study_area=dict(name="Oban forest belt, Cross River State", bbox_wgs84=data.STUDY.bbox),
    forecast=dict(
        train=f"Cross River forest outside the study area, label years {validate.TRAIN_FIRST}-{validate.TRAIN_LAST}",
        test_years=list(validate.TEST_YEARS), cell="about 300 m", positive=f">= {validate.MIN_LOSS_PX} Hansen pixels new loss",
        n_train=fc["n_train"], per_year=fc["rows"],
        mean=dict(model_capture=mean("capture", "model"), model_auc=mean("auc", "model"),
                  model_watch_hits=mean("watch_hits", "model"), rule_capture=mean("capture", "rule"),
                  rule_auc=mean("auc", "rule"), base_rate=mean("base_rate", "model")),
    ),
    detection=dict(
        baseline_scenes=dt["base"]["scenes"], current_scenes=dt["cur"]["scenes"], truth=f"Hansen loss {dt['year']}",
        threshold=dict(scene_shift=dt["shift"], min_drop=dt["min_drop"], tuned_on_labels=False),
        pixel=dt["pixel"], cell_300m=dt["cell"], patch=dt["patch"], alerts=len(dt["det"]["alerts"]),
        alert_area_ha=float(sum(a["area_ha"] for a in dt["det"]["alerts"])),
    ),
)
(OUT / "real_validation.json").write_text(json.dumps(summary, indent=2))
m = summary["forecast"]["mean"]
print(f"\nforecast mean: model capture {m['model_capture']:.0%} (rule {m['rule_capture']:.0%}, random 15%), "
      f"AUC {m['model_auc']:.2f}, watch-list hits {m['model_watch_hits']:.1f}/10")

# ---- detection map ----
b, c = dt["base"], dt["cur"]


def rgb(d):
    return np.clip(np.nan_to_num(np.stack([d["red"] * 4, d["nir"] * 2.2, d["red"] * 2.5], -1)), 0, 1)


pred, truth = dt["det"]["loss"] & dt["valid"], dt["truth"]
over = np.zeros(pred.shape + (4,))
over[truth & ~pred] = (1, 0.85, 0, 0.9)  # missed: yellow
over[pred & ~truth] = (1, 0.1, 0.6, 0.9)  # false alarm / not in Hansen: magenta
over[pred & truth] = (0, 1, 1, 0.9)  # agreed: cyan
fig, ax = plt.subplots(1, 3, figsize=(18, 6.4))
for a, img, title in [(ax[0], rgb(b), "Dry season 2022/23 (before)"), (ax[1], rgb(c), "Dry season 2024/25 (after)"), (ax[2], rgb(c), "Detected vs Hansen 2024 loss")]:
    a.imshow(img)
    a.set_title(title)
    a.axis("off")
ax[2].imshow(over)
ax[2].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=col) for col in ("cyan", "#ff1a99", "#ffd900")],
             labels=["both", "detected only", "Hansen only"], loc="lower left", fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "real_detection.png", dpi=110)
plt.close(fig)

# ---- forecast map (last test year) ----
L = fc["last"]
cell_tf = np.array(data.hansen(data.REGION)["transform"] * __import__("rasterio").Affine.scale(validate.CELL))[:6]
np.savez_compressed(OUT / "forecast_last.npz", risk=L["risk"], cleared=L["cleared"], inside=L["inside"],
                    year=L["year"], cell_transform=cell_tf)
rows_, cols_ = np.nonzero(L["inside"])
sl = np.s_[rows_.min():rows_.max() + 1, cols_.min():cols_.max() + 1]
risk, cleared = L["risk"][sl], L["cleared"][sl]
fig, ax = plt.subplots(1, 2, figsize=(13, 6.4))
im = ax[0].imshow(risk, cmap="YlOrRd")
ax[0].set_title(f"Forecast risk for {L['year']} (from data up to {L['year'] - 1})")
fig.colorbar(im, ax=ax[0], fraction=0.046)
ok = np.isfinite(risk)
thr = np.nanpercentile(risk, 85)
top = ok & (risk >= thr)
show = np.zeros(risk.shape + (3,)) + 0.92
show[ok] = (0.75, 0.88, 0.72)
show[ok & cleared.astype(bool)] = (0.85, 0.55, 0.2)
show[top & ~cleared.astype(bool)] = (0.55, 0.75, 0.95)
show[top & cleared.astype(bool)] = (0.75, 0.1, 0.1)
ax[1].imshow(show)
ax[1].set_title(f"Top 15% risk cells vs actual {L['year']} clearing")
ax[1].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in [(0.75, 0.1, 0.1), (0.55, 0.75, 0.95), (0.85, 0.55, 0.2)]],
             labels=["flagged and cleared", "flagged, not cleared", "cleared, missed"], loc="lower left", fontsize=9)
for a in ax:
    a.axis("off")
fig.tight_layout()
fig.savefig(OUT / "real_forecast.png", dpi=110)
print(f"\nwrote {OUT / 'real_validation.json'} and maps in {time.time() - t0:.0f}s")
