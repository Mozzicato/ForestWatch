"""Train the forecast model used by "Check a forest" and save it to models/.

Same features and settings as the held-out test in validate.py (which scored 54% capture on unseen
area and years), trained on the whole Cross River region with label years up to 2023. Leaving 2024 out
keeps the app's per-area back-test (forecast 2024, check against real 2024 loss) honest everywhere.
"""
import pickle
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from forestwatch import data, validate

OUT = Path(__file__).parent / "models" / "forecast_crossriver.pkl"
t0 = time.time()
h = data.hansen(data.REGION)
Xs, ys = [], []
LAST_LABEL = data.HANSEN_LAST_YEAR - 1
for year in range(validate.TRAIN_FIRST, LAST_LABEL + 1):
    X, valid, _ = validate.cell_features(h, year - 1)
    Xs.append(X[valid])
    ys.append(validate.cell_labels(h, year)[valid])
    print(f"label year {year}: {valid.sum():,} cells", flush=True)
X, y = np.vstack(Xs), np.concatenate(ys)
model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                       l2_regularization=1.0, random_state=0).fit(X, y)
OUT.parent.mkdir(exist_ok=True)
OUT.write_bytes(pickle.dumps(dict(model=model, features=validate.FEATURES, trained_on="Cross River State, label years "
                                  f"{validate.TRAIN_FIRST}-{LAST_LABEL}", n=int(len(y)))))
print(f"saved {OUT} ({OUT.stat().st_size / 1e6:.1f} MB) from {len(y):,} cell-years in {time.time() - t0:.0f}s")
