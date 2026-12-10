"""End-to-end run: simulate, detect, forecast, alert, and retrain on replies."""
import numpy as np

from . import alerts, detect as det_mod, forecast as fc
from .sim import YEARS, make_world, render

TRAIN_SEEDS = (1, 2, 3, 4, 5)
REPLY_WEIGHT = 5


def train_forecaster(seeds=TRAIN_SEEDS):
    X, y = fc.training_set(seeds)
    return dict(model=fc.fit(X, y), X=X, y=y)


def run_scene(seed, trained):
    world = make_world(seed)
    rng = np.random.default_rng(seed + 1000)
    base = render(world, YEARS - 2, rng)[:2]
    cur = render(world, YEARS - 1, rng)[:2]
    det = det_mod.detect(base, cur)

    X, valid = fc.cell_features(world, YEARS - 2)
    y = fc.cell_labels(world, YEARS - 1)
    p = trained["model"].predict_proba(X)[:, 1]
    Xn, valid_n = fc.cell_features(world, YEARS - 1)
    return dict(
        world=world, base=base, cur=cur, det=det,
        det_scores=det_mod.score_detection(det, world, YEARS - 1),
        cause_scores=det_mod.score_causes(det, world, YEARS - 1),
        X=X, valid=valid, y=y, p=p, fc_scores=fc.forecast_metrics(p, y, valid),
        watch=fc.watch_list(p, X, valid, y), Xn=Xn, valid_n=valid_n,
        next_watch=fc.watch_list(trained["model"].predict_proba(Xn)[:, 1], Xn, valid_n),
    )


def collect_replies(scene, seed=0):
    rng = np.random.default_rng(seed)
    return [dict(w, reply=alerts.simulate_reply(w, rng)) for w in scene["watch"]]


def retrain_with_replies(trained, scene, replies):
    """Add each YES/NO reply as a weighted training label, refit, and re-score next year's cells."""
    Xr = scene["X"][[r["idx"] for r in replies]]
    yr = np.array([r["reply"] == "YES" for r in replies], int)
    X = np.vstack([trained["X"], Xr])
    y = np.concatenate([trained["y"], yr])
    w = np.concatenate([np.ones(len(trained["y"])), np.full(len(yr), REPLY_WEIGHT)])
    model = fc.fit(X, y, w)
    p = model.predict_proba(scene["Xn"])[:, 1]
    return dict(model=model, X=X, y=y, next_watch=fc.watch_list(p, scene["Xn"], scene["valid_n"]))
