"""Phase 2b: learned detection with shortwave-infrared bands, tested on an area it never saw.

Train on forests elsewhere in Nigeria (by default Okomu, Afi, Omo and Ise); test on the Oban study area. Compare with the NDVI-drop rule
on the same images. Writes results/detection_ml.json and results/detection_ml.png.
"""
import json
import pickle
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from forestwatch import anywhere, data, detect_ml

OUT = Path(__file__).parent / "results"
t0 = time.time()


def box(name, lat, lon):
    a = data.Area(name, *anywhere.box_around(lat, lon))
    w, s, e, n = a.bbox
    return a, data.sub_area(anywhere.hansen_box(w - anywhere.PAD, s - anywhere.PAD, e + anywhere.PAD, n + anywhere.PAD), None, a)


LABELS = {"okomu": "Okomu forest, Edo", "afi": "Afi River forest, Cross River",
          "omo": "Omo forest, Ogun", "ise": "Ise forest, Ekiti"}
POINTS = {"okomu": (6.35, 5.30), "afi": (6.30, 8.95), "omo": (6.85, 4.40), "ise": (7.40, 5.40)}
# python validate_detection.py okomu afi  -> train on a subset (default: all four)
train_areas = [box(name, *POINTS[name]) for name in (sys.argv[1:] or POINTS)]
test_area = (data.STUDY, data.sub_area(data.hansen(data.REGION), data.REGION, data.STUDY))

trained = detect_ml.train(train_areas)
print(f"trained on {', '.join(a.name for a, _ in train_areas)}: threshold {trained['threshold']:.3f} "
      f"(cross-area F1 {trained['cv_f1']:.2f}, each area scored by a model trained on the others)")
ml = detect_ml.detect_area(trained, *test_area)
base = detect_ml.ndvi_baseline(*test_area)


def line(name, r):
    p, c, q = r["pixel"], r["cell"], r["patch"]
    return (f"{name:12s} pixel P {p['precision']:.2f} R {p['recall']:.2f} F1 {p['f1']:.2f} | "
            f"300 m cell P {c['precision']:.2f} R {c['recall']:.2f} | "
            f"patches found {q['true_found']}/{q['true_patches']}, alerts on real loss {q['detected_on_loss']}/{q['detected']}")


print("Oban (never seen):")
print(line("NDVI rule", base))
print(line("learned", ml))

summary = dict(
    train_areas=[LABELS[a.name] for a, _ in train_areas], test_area="Oban forest belt (study area)",
    bands=list(detect_ml.BANDS), seasons=detect_ml.SEASONS, year=detect_ml.YEAR, scenes_per_season=detect_ml.MAX_SCENES,
    threshold=trained["threshold"], cross_area_f1=trained["cv_f1"], per_area_cross_f1=trained["per_area_cv"],
    learned=dict(pixel=ml["pixel"], cell_300m=ml["cell"], patch=ml["patch"], alerts=len(ml["det"]["alerts"])),
    ndvi_rule=dict(pixel=base["pixel"], cell_300m=base["cell"], patch=base["patch"]),
)
(OUT / "detection_ml.json").write_text(json.dumps(summary, indent=2))
models = Path(__file__).parent / "models"
models.mkdir(exist_ok=True)
(models / "detector.pkl").write_bytes(pickle.dumps(dict(model=trained["model"], threshold=trained["threshold"],
                                                         names=trained["names"], bands=detect_ml.BANDS)))

c = ml["cur"]
np.savez_compressed(OUT / "detection_ml_mask.npz", detected=np.packbits(ml["det"]["loss"] & ml["valid"]),
                    shape=np.array(ml["valid"].shape))
img = np.clip(np.nan_to_num(np.stack([c["red"] * 4, c["nir"] * 2.2, c["red"] * 2.5], -1)), 0, 1)
pred, truth = ml["det"]["loss"] & ml["valid"], ml["truth"]
over = np.zeros(pred.shape + (4,))
over[truth & ~pred] = (1, 0.85, 0, 0.9)
over[pred & ~truth] = (1, 0.1, 0.6, 0.9)
over[pred & truth] = (0, 1, 1, 0.9)
fig, ax = plt.subplots(1, 2, figsize=(14, 7))
ax[0].imshow(img); ax[0].set_title("Dry season 2024/25")
ax[1].imshow(img); ax[1].imshow(over); ax[1].set_title("Learned detector vs Hansen 2024 loss")
ax[1].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=col) for col in ("cyan", "#ff1a99", "#ffd900")],
             labels=["both", "detected only", "Hansen only"], loc="lower left")
for a in ax:
    a.axis("off")
fig.tight_layout()
fig.savefig(OUT / "detection_ml.png", dpi=100)
print(f"done in {time.time() - t0:.0f}s")
