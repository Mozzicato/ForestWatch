"""Field messages and the YES/NO reply loop."""
import numpy as np


def detection_message(a):
    return (
        f"ForestWatch alert #{a['id']}: possible {a['cause']}, about {a['area_ha']:.1f} ha, "
        f"at {a['lat']:.4f}N {a['lon']:.4f}E (confidence {a['confidence']:.0%}). "
        "Please check on the ground."
    )


def watch_message(w):
    return (
        f"ForestWatch watch cell {w['cell']} ({w['lat']:.4f}N {w['lon']:.4f}E): high risk of clearing "
        f"next ({w['reason']}). Please visit and reply YES if you see new clearing or NO if not. "
        "Attach a photo of the land only, no people."
    )


def simulate_reply(w, rng, accuracy=0.9):
    truth = bool(w["hit"])
    answer = truth if rng.random() < accuracy else not truth
    return "YES" if answer else "NO"
