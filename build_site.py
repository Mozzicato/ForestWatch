"""Build the static results site in web/ (deployed to Vercel). Run validate_real.py first."""
import json
import pickle
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np

from forestwatch import alerts, pipeline
from forestwatch.viz import detection_map, forecast_map

ROOT = Path(__file__).parent
WEB, IMG = ROOT / "web", ROOT / "web" / "img"
IMG.mkdir(parents=True, exist_ok=True)

real = json.loads((ROOT / "results" / "real_validation.json").read_text())
for name in ("real_detection.png", "real_forecast.png"):
    shutil.copy(ROOT / "results" / name, IMG / name)

cache = ROOT / ".cache" / "forecaster.pkl"
trained = pickle.loads(cache.read_bytes()) if cache.exists() else pipeline.train_forecaster()
practice = []
for seed in (100, 101, 102, 103):
    s = pipeline.run_scene(seed, trained)
    practice.append(dict(seed=seed, f1=s["det_scores"]["f1"], cause_ok=s["cause_scores"]["correct"],
                         cause_total=s["cause_scores"]["total"], capture=s["fc_scores"]["capture"],
                         auc=s["fc_scores"]["auc"], watch_hits=int(sum(w["hit"] for w in s["watch"]))))
    if seed == 100:
        detection_map(s).savefig(IMG / "practice_detection.png", dpi=100)
        forecast_map(s, s["p"], s["valid"], s["watch"], True).savefig(IMG / "practice_forecast.png", dpi=100)
        messages = [alerts.detection_message(s["det"]["alerts"][0]), alerts.watch_message(s["watch"][0])]

site = dict(real=real, practice=dict(
    scenes=practice, messages=messages,
    mean=dict(f1=float(np.mean([p["f1"] for p in practice])),
              cause_ok=sum(p["cause_ok"] for p in practice), cause_total=sum(p["cause_total"] for p in practice),
              capture=float(np.mean([p["capture"] for p in practice])),
              auc=float(np.mean([p["auc"] for p in practice])))))
(WEB / "results.json").write_text(json.dumps(site, indent=2))
from PIL import Image  # noqa: E402  (JPEG keeps the page light)

for n in ("real_detection", "practice_detection", "practice_forecast"):
    png = IMG / f"{n}.png"
    Image.open(png).convert("RGB").save(IMG / f"{n}.jpg", quality=85, optimize=True)
    png.unlink()
print("site data written to", WEB)
