"""Real data: Hansen Global Forest Change and Sentinel-2 L2A dry-season composites, cached on disk.

Both sources are free and need no login:
- Hansen GFC v1.12 (loss to 2024), 30 m, from Google Cloud Storage.
- Sentinel-2 L2A cloud-optimised GeoTIFFs, 10 m, from the Earth Search STAC catalogue on AWS.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

DATA = Path(__file__).resolve().parent.parent / "data"
HANSEN = ("https://storage.googleapis.com/earthenginepartners-hansen/GFC-2024-v1.12/"
          "Hansen_GFC-2024-v1.12_{layer}_10N_000E.tif")
HANSEN_LAST_YEAR = 2024
STAC = "https://earth-search.aws.element84.com/v1"
UTM = "EPSG:32632"  # UTM zone 32N covers 6-12 E
GDAL_ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2",
                GDAL_HTTP_LOW_SPEED_TIME="60", GDAL_HTTP_LOW_SPEED_LIMIT="1",
                CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif")


@dataclass(frozen=True)
class Area:
    name: str
    west: float
    south: float
    east: float
    north: float

    @property
    def bbox(self):
        return (self.west, self.south, self.east, self.north)


# Study area: forest belt near Oban, Cross River State; picked for high recent loss in Hansen data.
STUDY = Area("oban", 8.45, 5.20, 8.65, 5.40)
# Wider training region around it (Cross River State forest zone).
REGION = Area("crossriver", 8.20, 5.00, 9.40, 6.60)


# ---------------- Hansen ----------------

def hansen(area):
    """Return dict(lossyear, treecover, transform) on Hansen's own 0.00025 deg grid, cached as .npz.

    lossyear: 0 = no loss, 1..24 = loss in 2001..2024. treecover: % canopy in 2000.
    """
    path = DATA / f"hansen_{area.name}.npz"
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        out = {}
        with rasterio.Env(**GDAL_ENV):
            for key, layer in (("lossyear", "lossyear"), ("treecover", "treecover2000")):
                with rasterio.open("/vsicurl/" + HANSEN.format(layer=layer)) as ds:
                    win = from_bounds(*area.bbox, ds.transform).round_offsets().round_lengths()
                    out[key] = ds.read(1, window=win)
                    out["transform"] = np.array(ds.window_transform(win))[:6]
        np.savez_compressed(path, **out)
    z = np.load(path)
    return dict(lossyear=z["lossyear"], treecover=z["treecover"], transform=rasterio.Affine(*z["transform"]))


def sub_area(h, outer, inner):
    """Crop a Hansen dict for `outer` down to the `inner` area."""
    win = from_bounds(*inner.bbox, h["transform"]).round_offsets().round_lengths()
    r, c = int(win.row_off), int(win.col_off)
    sl = np.s_[r:r + int(win.height), c:c + int(win.width)]
    return dict(lossyear=h["lossyear"][sl], treecover=h["treecover"][sl],
                transform=h["transform"] * rasterio.Affine.translation(c, r))


# ---------------- Sentinel-2 ----------------

def utm_grid(area, res=10):
    """A north-up 10 m UTM grid covering the area: (transform, height, width)."""
    w, s, e, n = transform_bounds("EPSG:4326", UTM, *area.bbox)
    w, n = np.floor(w / res) * res, np.ceil(n / res) * res
    width, height = int(np.ceil((e - w) / res)), int(np.ceil((n - s) / res))
    return from_origin(w, n, res, res), height, width


def _scale(item):
    """Digital number to reflectance. Baseline 04.00+ adds 1000 unless Earth Search already removed it."""
    p = item.properties
    offset = 0
    if float(p.get("s2:processing_baseline", "0")) >= 4 and not p.get("earthsearch:boa_offset_applied", False):
        offset = -1000
    return offset


def _read(href, transform, height, width, resampling=Resampling.nearest, tries=3):
    """Read one band onto the target grid, retrying transient network errors."""
    import time

    for attempt in range(tries):
        try:
            return _read_once(href, transform, height, width, resampling)
        except rasterio.errors.RasterioIOError:
            if attempt == tries - 1:
                raise
            time.sleep(2 * (attempt + 1))


def _read_once(href, transform, height, width, resampling):
    with rasterio.open(href) as src, WarpedVRT(src, crs=UTM, transform=transform, height=height, width=width,
                                               resampling=resampling, nodata=0) as vrt:
        return vrt.read(1)


# SCL classes kept as clear land: 4 vegetation, 5 bare soil, 6 water, 7 unclassified
CLEAR = (4, 5, 6, 7)


def _scene(item, grid, keys=("red", "nir")):
    scl = _read(item.assets["scl"].href, *grid)
    ok = np.isin(scl, CLEAR)
    if ok.mean() < 0.05:
        return None
    off = _scale(item)
    bands = []
    for key in keys:  # 20 m bands (swir16, swir22) are resampled to the 10 m grid
        rs = Resampling.bilinear if key.startswith("swir") else Resampling.nearest
        dn = _read(item.assets[key].href, *grid, resampling=rs).astype(np.float32)
        refl = (dn + off) / 10000
        refl[~ok | (dn == 0)] = np.nan
        bands.append(refl.astype(np.float16))
    return np.stack(bands), float(ok.mean())


def _safe_scene(item, grid, bands):
    """A scene that still fails after retries is skipped; the median uses the others."""
    try:
        return _scene(item, grid, bands)
    except rasterio.errors.RasterioIOError as err:
        print(f"skipping {item.id}: {err}")
        return None


def composite(area, start, end, max_scenes=14, max_cloud=60, bands=("red", "nir")):
    """Median composite of the clearest scenes between start and end (ISO dates). Cached.

    bands: Earth Search asset keys, e.g. ("red", "nir", "swir16", "swir22").
    Returns dict with one array per band plus n_valid, scenes, transform, shape.
    """
    bands = tuple(bands)
    extra = "" if bands == ("red", "nir") else "_" + "-".join(bands) + f"_{max_scenes}"
    path = DATA / f"s2_{area.name}_{start}_{end}{extra}.npz"
    grid = utm_grid(area)
    if not path.exists():
        from pystac_client import Client

        items = Client.open(STAC).search(
            collections=["sentinel-2-l2a"], bbox=area.bbox, datetime=f"{start}/{end}",
            query={"eo:cloud_cover": {"lt": max_cloud}},
        ).item_collection()
        # one copy per tile and date (Earth Search sometimes lists a reprocessed duplicate)
        seen, picked = set(), []
        for it in sorted(items, key=lambda i: i.properties["eo:cloud_cover"]):
            key = (it.properties.get("s2:mgrs_tile") or it.id.split("_")[1], it.properties["datetime"][:10])
            if key not in seen:
                seen.add(key)
                picked.append(it)
        picked = picked[:max_scenes]
        with rasterio.Env(**GDAL_ENV), ThreadPoolExecutor(6) as pool:
            got = list(pool.map(lambda it: _safe_scene(it, grid, bands), picked))
        stacks = [g[0] for g in got if g is not None]
        names = [it.id for it, g in zip(picked, got) if g is not None]
        if not stacks:
            raise RuntimeError(f"no usable Sentinel-2 scenes for {area.name} {start}..{end}")
        arr = np.stack(stacks)  # scenes, band, y, x
        med = np.empty(arr.shape[1:], np.float32)
        for r in range(0, arr.shape[2], 256):  # chunked to keep memory down
            med[:, r:r + 256] = np.nanmedian(arr[:, :, r:r + 256].astype(np.float32), axis=0)
        valid = np.isfinite(arr[:, 0]).sum(0).astype(np.uint8)
        DATA.mkdir(exist_ok=True)
        np.savez_compressed(path, **{b: med[i] for i, b in enumerate(bands)}, n_valid=valid, scenes=np.array(names))
    z = np.load(path)
    out = {b: z[b] for b in bands}
    out.update(n_valid=z["n_valid"], scenes=list(z["scenes"]), transform=grid[0], shape=(grid[1], grid[2]))
    return out


def hansen_on_grid(h, transform, shape, resampling=Resampling.nearest):
    """Reproject Hansen lossyear and treecover onto another grid (e.g. the 10 m UTM grid)."""
    from rasterio.warp import reproject

    out = {}
    for key in ("lossyear", "treecover"):
        dst = np.zeros(shape, np.uint8)
        reproject(h[key], dst, src_transform=h["transform"], src_crs="EPSG:4326",
                  dst_transform=transform, dst_crs=UTM, resampling=resampling)
        out[key] = dst
    return out
