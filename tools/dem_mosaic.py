"""Build a unified 6-arcsec WGS84 DEM mosaic from all local ASTER GDEM V3 tiles.

Supports both ERDAS HFA (.img, UTM 48N) and GeoTIFF (.tif, geographic 1 arcsec)
tiles found in the project folder, without GDAL.
"""
import glob
import io
import json
import math
import os
import sys
import zipfile
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hfa_reader import HfaTile
from analyze_baise import ll_to_utm, utm_to_ll

ROOT = r'E:/WorkBuddy/用卫星地图和等高线数据选择宜居地'
SRC = os.path.join(ROOT, '奥维地图等高线叠加(高程数据ASTER GDEM 3）')
OUT = os.path.join(ROOT, 'analysis')
LON0, LAT_TOP = 103.0, 30.5
STEP = 6.0 / 3600.0          # 6 arcsec ~ 150-185 m
NX, NY = 6901, 4561          # covers 103-114.5E, 22.9-30.5N
NODATA = -32768
A, F = 6378137.0, 1 / 298.257223563
E2 = 2 * F - F * F
EP2 = E2 / (1 - E2)
K0 = 0.9996
LON0_UTM = math.radians(105.0)


def ll_to_utm_vec(lon, lat):
    phi, lam = np.radians(lat), np.radians(lon) - LON0_UTM
    sinp, cosp, tanp = np.sin(phi), np.cos(phi), np.tan(phi)
    N = A / np.sqrt(1 - E2 * sinp ** 2)
    T = tanp ** 2
    C = EP2 * cosp ** 2
    AA = cosp * lam
    M = A * ((1 - E2 / 4 - 3 * E2 ** 2 / 64 - 5 * E2 ** 3 / 256) * phi
             - (3 * E2 / 8 + 3 * E2 ** 2 / 32 + 45 * E2 ** 3 / 1024) * np.sin(2 * phi)
             + (15 * E2 ** 2 / 256 + 45 * E2 ** 3 / 1024) * np.sin(4 * phi)
             - (35 * E2 ** 3 / 3072) * np.sin(6 * phi))
    east = 500000 + K0 * N * (AA + (1 - T + C) * AA ** 3 / 6
                              + (5 - 18 * T + T ** 2 + 72 * C - 58 * EP2) * AA ** 5 / 120)
    north = K0 * (M + N * tanp * (AA ** 2 / 2
                                  + (5 - T + 9 * C + 4 * C ** 2) * AA ** 4 / 24
                                  + (61 - 58 * T + T ** 2 + 600 * C - 330 * EP2) * AA ** 6 / 720))
    return east, north


def hfa_corners(t):
    ulx, uly = t.map_info['upper_left']
    psx, psy = t.map_info['pixel_size']
    corners = [utm_to_ll(ulx, uly), utm_to_ll(ulx + t.width * psx, uly),
               utm_to_ll(ulx, uly - t.height * psy),
               utm_to_ll(ulx + t.width * psx, uly - t.height * psy)]
    return (min(c[0] for c in corners), min(c[1] for c in corners),
            max(c[0] for c in corners), max(c[1] for c in corners))


def paste_hfa(mosaic, path):
    t = HfaTile(path)
    a = t.read()
    a = np.where((a > 9000) | (a < -500), NODATA, a).astype(np.float32)
    ulx, uly = t.map_info['upper_left']
    psx, psy = t.map_info['pixel_size']
    lon0, lat0, lon1, lat1 = hfa_corners(t)
    j0 = max(0, int(math.floor((lon0 - LON0) / STEP)))
    j1 = min(NX, int(math.ceil((lon1 - LON0) / STEP)) + 1)
    i0 = max(0, int(math.floor((LAT_TOP - lat1) / STEP)))
    i1 = min(NY, int(math.ceil((LAT_TOP - lat0) / STEP)) + 1)
    lons = LON0 + (np.arange(j0, j1) + 0.5) * STEP
    lats = LAT_TOP - (np.arange(i0, i1) + 0.5) * STEP
    east, north = ll_to_utm_vec(lons[None, :], lats[:, None])
    fx = (east - ulx) / psx - 0.5
    fy = (uly - north) / abs(psy) - 0.5
    x0 = np.floor(fx).astype(int)
    y0 = np.floor(fy).astype(int)
    dx = fx - x0
    dy = fy - y0
    def sample(xx, yy):
        ok = (xx >= 0) & (xx < t.width) & (yy >= 0) & (yy < t.height)
        v = np.where(ok, a[np.clip(yy, 0, t.height - 1), np.clip(xx, 0, t.width - 1)], NODATA)
        return v
    v00 = sample(x0, y0)
    v10 = sample(x0 + 1, y0)
    v01 = sample(x0, y0 + 1)
    v11 = sample(x0 + 1, y0 + 1)
    ok = (v00 != NODATA) & (v10 != NODATA) & (v01 != NODATA) & (v11 != NODATA)
    v = (v00 * (1 - dx) * (1 - dy) + v10 * dx * (1 - dy)
         + v01 * (1 - dx) * dy + v11 * dx * dy)
    v = np.where(ok, v, NODATA).astype(np.int16)
    sub = mosaic[i0:i1, j0:j1]
    m = (v != NODATA) & (sub == NODATA)
    sub[m] = v[m]
    print('  HFA %-26s grid %dx%d valid %d' % (t.name, j1 - j0, i1 - i0, int((v != NODATA).sum())))


def paste_tif(mosaic, path):
    with zipfile.ZipFile(path) as z:
        inner = [n for n in z.namelist() if n.lower().endswith('_dem.tif') or n.lower().endswith('.tif')][0]
        d = z.read(inner)
    im = Image.open(io.BytesIO(d))
    a = np.asarray(im, dtype=np.float32)
    a = np.where((a > 9000) | (a < -500), NODATA, a)
    tags = im.tag_v2
    tie = tags.get(33922)
    scale = tags.get(33550)
    lon_ul, lat_ul = tie[3], tie[4]
    sx, sy = abs(scale[0]), abs(scale[1])
    factor = 6
    h, w = (a.shape[0] // factor) * factor, (a.shape[1] // factor) * factor
    b = a[:h, :w].reshape(h // factor, factor, w // factor, factor)
    valid = b != NODATA
    cnt = valid.sum(axis=(1, 3))
    sm = np.where(valid, b, 0).sum(axis=(1, 3))
    small = np.where(cnt > 0, sm / np.maximum(cnt, 1), NODATA).astype(np.int16)
    j0 = int(round((lon_ul - LON0) / STEP))
    i0 = int(round((LAT_TOP - lat_ul) / STEP))
    h2, w2 = small.shape
    y0, y1 = max(0, i0), min(NY, i0 + h2)
    x0, x1 = max(0, j0), min(NX, j0 + w2)
    sy0, sx0 = y0 - i0, x0 - j0
    sub = small[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)]
    dst = mosaic[y0:y1, x0:x1]
    m = (sub != NODATA) & (dst == NODATA)
    dst[m] = sub[m]
    print('  TIF %-26s grid %dx%d valid %d' % (inner, w2, h2, int((sub != NODATA).sum())))


def main():
    paths = sorted(glob.glob(os.path.join(SRC, '**', '*.zip'), recursive=True))
    mosaic = np.full((NY, NX), NODATA, dtype=np.int16)
    seen = set()
    for p in paths:
        with zipfile.ZipFile(p) as z:
            inner = z.namelist()[0]
        if inner in seen:
            continue
        seen.add(inner)
        try:
            if inner.lower().endswith('.img'):
                paste_hfa(mosaic, p)
            else:
                paste_tif(mosaic, p)
        except Exception as e:
            print('  SKIP/ERR', os.path.basename(p), inner, e)
    valid = mosaic != NODATA
    print('mosaic', NX, 'x', NY, 'valid', int(valid.sum()),
          'elev', int(mosaic[valid].min()), '-', int(mosaic[valid].max()))
    np.save(os.path.join(OUT, 'dem_regional.npy'), mosaic)
    meta = dict(lon0=LON0, lat_top=LAT_TOP, step=STEP, nx=NX, ny=NY, nodata=NODATA,
                tiles=len(seen), valid_pixels=int(valid.sum()))
    with open(os.path.join(OUT, 'dem_regional_meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=1)


if __name__ == '__main__':
    main()
