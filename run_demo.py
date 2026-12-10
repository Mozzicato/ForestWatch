import time

import numpy as np

from forestwatch import alerts, pipeline

t0 = time.time()
trained = pipeline.train_forecaster()
print(f"trained on {len(trained['y'])} cell-years in {time.time() - t0:.0f}s")

captures = []
for seed in (100, 101, 102, 103):
    s = pipeline.run_scene(seed, trained)
    captures.append(s["fc_scores"]["capture"])
    d, c, f = s["det_scores"], s["cause_scores"], s["fc_scores"]
    hits = sum(w["hit"] for w in s["watch"])
    print(
        f"seed {seed}: F1 {d['f1']:.2f} (P {d['precision']:.2f} R {d['recall']:.2f}) | "
        f"cause {c['correct']}/{c['total']} | top15% capture {f['capture']:.0%} AUC {f['auc']:.2f} | "
        f"watch-list hits {hits}/10 | alerts {len(s['det']['alerts'])}"
    )
print(f"mean top-15% capture {np.mean(captures):.0%} (random 15%)")

s = pipeline.run_scene(100, trained)
print(alerts.detection_message(s["det"]["alerts"][0]))
print(alerts.watch_message(s["watch"][0]))
