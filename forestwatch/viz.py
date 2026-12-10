"""Map plots shared by the dashboard and the static site."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle

from . import forecast as fc
from .sim import CAUSES, SIZE

CAUSE_COLORS = {1: "#f2a541", 2: "#e4572e", 3: "#a259ff", 4: "#29b6f6"}


def false_colour(red, nir):
    """Vegetation-style composite: forest green, cleared ground brown, cloud white."""
    img = np.stack([red * 2.2, nir * 1.6, red * 1.2], axis=-1)
    return np.clip(img, 0, 1)


def base_ax(figsize=(6, 6)):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    return fig, ax


def detection_map(scene):
    red, nir = scene["cur"]
    det = scene["det"]
    fig, ax = base_ax()
    ax.imshow(false_colour(red, nir))
    ax.imshow(np.ma.masked_where(~det["cloud"], det["cloud"]), cmap=ListedColormap(["#ffffff"]), alpha=0.35)
    lut = np.zeros(det["groups"].max() + 1, int)
    for a in det["alerts"]:
        lut[a["gid"]] = a["cause_id"]
    cause_map = lut[det["groups"]]
    cmap = ListedColormap([CAUSE_COLORS[c] for c in (1, 2, 3, 4)])
    ax.imshow(np.ma.masked_where(cause_map == 0, cause_map), cmap=cmap, vmin=1, vmax=4, interpolation="nearest")
    for a in det["alerts"]:
        ax.annotate(str(a["id"]), (a["col"], a["row"]), xytext=(8, -8), textcoords="offset points",
                    color="white", fontsize=9, weight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.7, lw=0))
    handles = [Rectangle((0, 0), 1, 1, color=CAUSE_COLORS[c]) for c in (1, 2, 3, 4)]
    ax.legend(handles, [CAUSES[c] for c in (1, 2, 3, 4)], loc="lower left", fontsize=8, framealpha=0.85)
    fig.tight_layout()
    return fig


def forecast_map(scene, p, valid, watch, show_truth):
    red, nir = scene["cur"]
    fig, ax = base_ax()
    ax.imshow(false_colour(red, nir), alpha=0.55)
    risk = np.where(valid, p, np.nan).reshape(fc.N, fc.N)
    im = ax.imshow(risk, cmap="YlOrRd", alpha=0.6, extent=(0, SIZE, SIZE, 0), vmin=0, vmax=np.nanmax(risk))
    for w in watch:
        ax.add_patch(Rectangle((w["c"] * fc.CELL, w["r"] * fc.CELL), fc.CELL, fc.CELL, fill=False,
                               ec="#00e5ff" if not w["hit"] else "#00e676", lw=2.2))
    if show_truth:
        truth = scene["y"].reshape(fc.N, fc.N)
        for r, c in zip(*np.nonzero(truth)):
            ax.plot(c * fc.CELL + fc.CELL / 2, r * fc.CELL + fc.CELL / 2, "x", color="black", ms=6, mew=1.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("risk of clearing next year", fontsize=8)
    fig.tight_layout()
    return fig
