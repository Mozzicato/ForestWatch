"""Synthetic practice scenes: a 6 km x 6 km forest reserve (10 m pixels) with yearly clearing."""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

SIZE = 600
PX_M = 10
YEARS = 7  # years 0..6; detection compares year 5 and 6 images
ORIGIN_LAT, ORIGIN_LON = 5.80, 8.70  # north-west corner, roughly Cross River State

CAUSES = {0: "none", 1: "farm clearing", 2: "logging road", 3: "mining or sand pit", 4: "selective logging"}
# (red, nir) reflectance of cleared ground by cause
SPECTRA = {1: (0.15, 0.30), 2: (0.20, 0.28), 3: (0.32, 0.28), 4: (0.18, 0.26)}
FOREST = (0.04, 0.40)
OTHER = (0.12, 0.14)

_YY, _XX = np.mgrid[:SIZE, :SIZE]


@dataclass
class World:
    forest0: np.ndarray
    other: np.ndarray
    main_road: np.ndarray
    loss_year: np.ndarray
    cause: np.ndarray
    red_off: np.ndarray
    nir_off: np.ndarray
    texture: np.ndarray
    seed: int


def _rot(cy, cx, ang):
    dy, dx = _YY - cy, _XX - cx
    c, s = np.cos(ang), np.sin(ang)
    return dx * c + dy * s, -dx * s + dy * c


def _rect(cy, cx, h, w, ang):
    u, v = _rot(cy, cx, ang)
    return (np.abs(u) <= w / 2) & (np.abs(v) <= h / 2)


def _ellipse(cy, cx, ry, rx, ang):
    u, v = _rot(cy, cx, ang)
    return (u / rx) ** 2 + (v / ry) ** 2 <= 1


def _segment(y0, x0, ang, length, width):
    dy, dx = np.sin(ang), np.cos(ang)
    ty, tx = _YY - y0, _XX - x0
    t = np.clip(tx * dx + ty * dy, 0, length)
    return np.hypot(tx - t * dx, ty - t * dy) <= width / 2


def _dist(mask):
    return ndi.distance_transform_edt(~mask) if mask.any() else np.full(mask.shape, 1e3)


def make_world(seed):
    rng = np.random.default_rng(seed)
    f = ndi.gaussian_filter(rng.normal(size=(SIZE, SIZE)), 35)
    f = (f - f.mean()) / f.std()
    main_road = _segment(rng.integers(150, 450), 0, rng.uniform(-0.4, 0.4), SIZE * 1.2, 4)
    other = (f < -1.25) | main_road
    w = World(
        forest0=~other, other=other, main_road=main_road,
        loss_year=np.full((SIZE, SIZE), -1, np.int8), cause=np.zeros((SIZE, SIZE), np.int8),
        red_off=np.zeros((SIZE, SIZE), np.float32), nir_off=np.zeros((SIZE, SIZE), np.float32),
        texture=(ndi.gaussian_filter(rng.normal(size=(SIZE, SIZE)), 3) * 0.12).astype(np.float32),
        seed=seed,
    )
    for year in range(YEARS):
        remaining = w.forest0 & (w.loss_year < 0)
        cleared = w.loss_year >= 0
        hot = remaining & (_dist(cleared | main_road) < 25)
        for _ in range(8 if year == 0 else int(rng.integers(5, 9))):
            cause = int(rng.choice([1, 2, 3, 4], p=[0.45, 0.2, 0.12, 0.23]))
            pool = hot if hot.any() and rng.random() < 0.75 else remaining
            ys, xs = np.nonzero(pool)
            i = rng.integers(len(ys))
            cy, cx = int(ys[i]), int(xs[i])
            ang = rng.uniform(0, np.pi)
            if cause == 1:
                h = rng.uniform(12, 28)
                mask = _rect(cy, cx, h, h * rng.uniform(1, 2), ang)
            elif cause == 2:
                mask = _segment(cy, cx, ang, rng.uniform(60, 150), 3)
            elif cause == 3:
                r = rng.uniform(7, 12)
                mask = _ellipse(cy, cx, r, r * rng.uniform(1, 1.4), ang)
            else:
                mask = np.zeros((SIZE, SIZE), bool)
                for _ in range(int(rng.integers(6, 11))):
                    sy, sx = cy + rng.normal(0, 6), cx + rng.normal(0, 6)
                    mask |= _rect(sy, sx, 4, 4, 0)
            mask &= remaining
            w.loss_year[mask] = year
            w.cause[mask] = cause
            w.red_off[mask] = rng.normal(0, 0.02)
            w.nir_off[mask] = rng.normal(0, 0.02)
            remaining &= ~mask
    return w


def render(world, year, rng, clouds=True):
    """Return (red, nir, cloud_truth) for the given year, with haze and optional cloud."""
    cleared = (world.loss_year >= 0) & (world.loss_year <= year)
    red = np.full((SIZE, SIZE), FOREST[0], np.float32)
    nir = FOREST[1] + world.texture
    red[world.other], nir[world.other] = OTHER
    for c, (r, n) in SPECTRA.items():
        m = cleared & (world.cause == c)
        red[m] = r + world.red_off[m]
        nir[m] = n + world.nir_off[m]
    haze = ndi.gaussian_filter(rng.normal(size=(SIZE, SIZE)), 60)
    haze = (haze - haze.min()) / (haze.max() - haze.min()) * 0.05
    red = red + haze + rng.normal(0, 0.01, red.shape)
    nir = nir + haze + rng.normal(0, 0.015, nir.shape)
    cloud = np.zeros((SIZE, SIZE), bool)
    if clouds:
        c = ndi.gaussian_filter(rng.normal(size=(SIZE, SIZE)), 16)
        cloud = c > np.percentile(c, 92)
        red[cloud] = 0.55 + rng.normal(0, 0.02, cloud.sum())
        nir[cloud] = 0.58 + rng.normal(0, 0.02, cloud.sum())
    return np.clip(red, 0, 1), np.clip(nir, 0, 1), cloud


def to_latlon(row, col):
    lat = ORIGIN_LAT - row * PX_M / 111320
    lon = ORIGIN_LON + col * PX_M / (111320 * np.cos(np.radians(lat)))
    return float(lat), float(lon)
