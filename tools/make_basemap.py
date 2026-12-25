"""Generate a Web-Mercator georeferenced hillshade basemap from ASTER GDEM V3 tiles.

The output PNG has exact lon/lat bounds so it can be overlaid on Tianditu _w
(Web Mercator) tiles without any projection offset.
"""
import json
import math
import os
import sys
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_baise import load_mosaic, ll_to_utm, utm_to_ll, PXS

ROOT = r'E:/WorkBuddy/用卫星地图和等高线数据选择宜居地'
OUT = os.path.join(ROOT, 'analysis')

# Local basemap extent around the 15 candidates
LON0, LAT0, LON1, LAT1 = 106.22, 22.88, 107.02, 23.76
METERS_PER_PX = 110.0
R = 6378137.0


def merc_x(lon):
    return R * math.radians(lon)


def merc_y(lat):
    # slippy-map convention: y grows southward
    return -R * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))


def inv_merc(x, y):
    lon = math.degrees(x / R)
    lat = math.degrees(2 * math.atan(math.exp(-y / R)) - math.pi / 2)
    return lon, lat


def main():
    elev, x0, ytop = load_mosaic()
    mx0, mx1 = merc_x(LON0), merc_x(LON1)
    my_top, my_bot = merc_y(LAT1), merc_y(LAT0)
    w = int(round((mx1 - mx0) / METERS_PER_PX))
    h = int(round((my_bot - my_top) / METERS_PER_PX))
    xs = mx0 + (np.arange(w) + 0.5) * (mx1 - mx0) / w
    ys = my_top + (np.arange(h) + 0.5) * (my_bot - my_top) / h
    lon_row = np.degrees(xs / R)
    lat_col = np.degrees(2 * np.arctan(np.exp(-ys / R)) - np.pi / 2)

    # vectorized WGS84 -> UTM 48N (good to <1 m over this extent)
    phi = np.radians(lat_col)[:, None]
    lam = np.radians(lon_row)[None, :] - math.radians(105.0)
    A = 6378137.0
    F = 1 / 298.257223563
    E2 = 2 * F - F * F
    EP2 = E2 / (1 - E2)
    K0 = 0.9996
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
    ix = np.rint((east - x0) / PXS).astype(int)
    iy = np.rint((ytop - north) / PXS).astype(int)
    valid = (ix >= 0) & (ix < elev.shape[1]) & (iy >= 0) & (iy < elev.shape[0])
    z = np.full((h, w), np.nan, dtype=np.float32)
    z[valid] = elev[iy[valid], ix[valid]]
    z[(z < 0) | (z > 9000)] = np.nan
    print('basemap valid pixels', int(np.isfinite(z).sum()), 'of', z.size)

    # fill nodata for smooth derivatives, then mask back
    med = float(np.nanmedian(z))
    zf = np.where(np.isfinite(z), z, med).astype(np.float32)
    zf = cv2.GaussianBlur(zf, (5, 5), 0)
    scale = PXS / METERS_PER_PX  # DEM m per output pixel
    gy, gx = np.gradient(zf, scale)
    slope = np.pi / 2 - np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    az = math.radians(315)
    alt = math.radians(45)
    hs = (np.sin(alt) * np.sin(slope)
          + np.cos(alt) * np.cos(slope) * np.cos(az - aspect))
    hs = np.clip(hs, 0, 1)

    # hypsometric tint
    stops = np.array([0, 200, 400, 600, 800, 1000, 1300, 1800], dtype=np.float32)
    colors = np.array([
        [130, 178, 118], [163, 196, 132], [206, 210, 152],
        [222, 196, 140], [206, 164, 120], [188, 145, 118],
        [166, 138, 126], [226, 224, 222],
    ], dtype=np.float32)
    t = np.clip(zf, 0, 1800)
    rgb = np.empty((h, w, 3), dtype=np.float32)
    for c in range(3):
        rgb[:, :, c] = np.interp(t, stops, colors[:, c])
    shade = 0.55 + 0.75 * hs
    rgb = np.clip(rgb * shade[:, :, None], 0, 255).astype(np.uint8)

    # contour lines every 100 m (anti-aliased-ish by band test)
    contour = (np.floor(zf / 100) != np.floor(np.roll(zf, 1, 0) / 100)) | \
              (np.floor(zf / 100) != np.floor(np.roll(zf, 1, 1) / 100))
    major = (np.floor(zf / 500) != np.floor(np.roll(zf, 1, 0) / 500)) | \
            (np.floor(zf / 500) != np.floor(np.roll(zf, 1, 1) / 500))
    rgb[contour] = (rgb[contour] * 0.62 + np.array([70, 55, 40]) * 0.38).astype(np.uint8)
    rgb[major] = (rgb[major] * 0.35 + np.array([70, 45, 30]) * 0.65).astype(np.uint8)

    alpha = np.where(np.isfinite(z), 255, 0).astype(np.uint8)
    rgba = np.dstack([rgb, alpha])
    path = os.path.join(OUT, 'baise_hillshade.png')
    ok, buf = cv2.imencode('.png', cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    assert ok
    with open(path, 'wb') as f:
        f.write(buf.tobytes())
    meta = dict(lon0=LON0, lat0=LAT0, lon1=LON1, lat1=LAT1,
                mx0=mx0, mx1=mx1, my_top=my_top, my_bot=my_bot,
                width=w, height=h, source='ASTER GDEM V3 30m')
    with open(os.path.join(OUT, 'baise_hillshade.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=1)
    print('saved', path, w, 'x', h, 'bounds', LON0, LAT0, LON1, LAT1)


if __name__ == '__main__':
    main()
