"""Shared native 30 m ASTER GDEM V3 GeoTIFF reader and terrain metrics."""
import glob
import io
import math
import os
import zipfile

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, '奥维地图等高线叠加(高程数据ASTER GDEM 3）')
TILE_INDEX = {}
for _p in glob.glob(os.path.join(SRC, '**', '*.zip'), recursive=True):
    with zipfile.ZipFile(_p) as _z:
        for _n in _z.namelist():
            if _n.lower().endswith('_dem.tif'):
                TILE_INDEX[_n] = _p
CACHE = {}


def get_tile(lon, lat):
    name = 'ASTGTMV003_N%02dE%03d_dem.tif' % (int(math.floor(lat)), int(math.floor(lon)))
    path = TILE_INDEX.get(name)
    if not path:
        raise FileNotFoundError(name)
    if name not in CACHE:
        with zipfile.ZipFile(path) as z:
            im = Image.open(io.BytesIO(z.read(name)))
            arr = np.asarray(im, dtype=np.float32)
            tie = im.tag_v2.get(33922)
            scale = abs(im.tag_v2.get(33550)[0])
        arr = np.where((arr > 9000) | (arr < -500), np.nan, arr)
        CACHE[name] = (arr, tie[3], tie[4], scale)
    return CACHE[name]


def get_window(lon, lat, half_m=2200):
    arr, lon_ul, lat_ul, res = get_tile(lon, lat)
    cx = int(round((lon - lon_ul) / res))
    cy = int(round((lat_ul - lat) / res))
    px_m = res * 111320.0 * math.cos(math.radians(lat))
    py_m = res * 110570.0
    r = int(round(half_m / px_m))
    y0, y1 = max(0, cy - r), min(arr.shape[0], cy + r + 1)
    x0, x1 = max(0, cx - r), min(arr.shape[1], cx + r + 1)
    return arr[y0:y1, x0:x1].copy(), (cy - y0, cx - x0), px_m, py_m, (x0, y0)


def fill_nan(a):
    b = a.copy()
    if not np.isnan(b).any():
        return b
    for _ in range(80):
        if not np.isnan(b).any():
            break
        pad = np.pad(b, 1, mode='edge')
        acc = np.zeros_like(b)
        cnt = np.zeros_like(b)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                v = pad[1 + dy:1 + dy + b.shape[0], 1 + dx:1 + dx + b.shape[1]]
                m = ~np.isnan(v)
                acc += np.where(m, v, 0)
                cnt += m
        new = np.where(np.isnan(b) & (cnt > 0), acc / np.maximum(cnt, 1), b)
        if np.array_equal(np.isnan(new), np.isnan(b)):
            break
        b = new
    return np.nan_to_num(b, nan=float(np.nanmean(a)))


def d8_flow(a):
    h, w = a.shape
    f = a.copy()
    for _ in range(80):
        pad = np.pad(f, 1, mode='edge')
        low = np.ones_like(f) * 1e9
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                low = np.minimum(low, pad[1 + dy:1 + dy + h, 1 + dx:1 + dx + w])
        new = np.maximum(f, low + 0.05)
        if np.max(np.abs(new - f)) < 0.01:
            break
        f = new
    dy = np.array([-1, -1, -1, 0, 0, 1, 1, 1])
    dx = np.array([-1, 0, 1, -1, 1, -1, 0, 1])
    dist = np.sqrt(dy * dy + dx * dx)
    best = np.full((h, w), -1, np.int8)
    slope = np.zeros((h, w), np.float32)
    for k in range(8):
        y0 = max(0, -dy[k]); y1 = min(h, h - dy[k])
        x0 = max(0, -dx[k]); x1 = min(w, w - dx[k])
        sy0, sy1 = y0 + dy[k], y1 + dy[k]
        sx0, sx1 = x0 + dx[k], x1 + dx[k]
        s = (f[y0:y1, x0:x1] - f[sy0:sy1, sx0:sx1]) / dist[k]
        better = s > slope[y0:y1, x0:x1]
        slope[y0:y1, x0:x1] = np.where(better, s, slope[y0:y1, x0:x1])
        best[y0:y1, x0:x1] = np.where(better, k, best[y0:y1, x0:x1])
    order = np.argsort(f.ravel())[::-1]
    acc = np.ones((h, w), np.float32)
    for flat in order:
        y, x = divmod(int(flat), w)
        k = best[y, x]
        if k < 0:
            continue
        ny, nx = y + dy[k], x + dx[k]
        if 0 <= ny < h and 0 <= nx < w:
            acc[ny, nx] += acc[y, x]
    return acc


def terrain_metrics(dem, px_m, py_m):
    gy, gx = np.gradient(dem, py_m, px_m)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    acc = d8_flow(dem)
    return slope, acc
