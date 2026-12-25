"""Generate a Web-Mercator georeferenced hillshade basemap for the whole DEM coverage."""
import json
import math
import os
import cv2
import numpy as np

ROOT = r'E:/WorkBuddy/用卫星地图和等高线数据选择宜居地'
OUT = os.path.join(ROOT, 'analysis')
R = 6378137.0
LON0_W, LAT0_W, LON1_W, LAT1_W = 103.0, 22.9, 114.5, 30.5
MPP = 600.0


def merc_x(lon):
    return R * math.radians(lon)


def merc_y(lat):
    return -R * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))


def main():
    m = np.load(os.path.join(OUT, 'dem_regional.npy'))
    meta = json.load(open(os.path.join(OUT, 'dem_regional_meta.json'), encoding='utf-8'))
    LON0, LAT_TOP, STEP = meta['lon0'], meta['lat_top'], meta['step']
    mx0, mx1 = merc_x(LON0_W), merc_x(LON1_W)
    my_top, my_bot = merc_y(LAT1_W), merc_y(LAT0_W)
    w = int(round((mx1 - mx0) / MPP))
    h = int(round((my_bot - my_top) / MPP))
    xs = mx0 + (np.arange(w) + 0.5) * (mx1 - mx0) / w
    ys = my_top + (np.arange(h) + 0.5) * (my_bot - my_top) / h
    lon = np.degrees(xs / R)
    lat = np.degrees(2 * np.arctan(np.exp(-ys / R)) - np.pi / 2)
    fj = (lon[None, :] - LON0) / STEP - 0.5
    fi = (LAT_TOP - lat[:, None]) / STEP - 0.5
    j0 = np.floor(fj).astype(int)
    i0 = np.floor(fi).astype(int)
    dj = fj - j0
    di = fi - i0
    ok = (i0 >= 0) & (i0 + 1 < m.shape[0]) & (j0 >= 0) & (j0 + 1 < m.shape[1])
    ii = np.clip(i0, 0, m.shape[0] - 1)
    jj = np.clip(j0, 0, m.shape[1] - 1)
    z00 = m[ii, jj].astype(np.float32)
    z10 = m[ii, jj + 1].astype(np.float32)
    z01 = m[ii + 1, jj].astype(np.float32)
    z11 = m[ii + 1, jj + 1].astype(np.float32)
    nd = meta['nodata']
    v00 = (z00 != nd) & (z00 > -400) & (z00 < 9000)
    v10 = (z10 != nd) & (z10 > -400) & (z10 < 9000)
    v01 = (z01 != nd) & (z01 > -400) & (z01 < 9000)
    v11 = (z11 != nd) & (z11 > -400) & (z11 < 9000)
    z = z00 * (1 - dj) * (1 - di) + z10 * dj * (1 - di) + z01 * (1 - dj) * di + z11 * dj * di
    z = np.where(v00 & v10 & v01 & v11, z, np.nan).astype(np.float32)
    valid = np.isfinite(z)
    print('regional basemap valid', int(valid.sum()), 'of', z.size)

    cell = MPP / (111320.0 * math.cos(math.radians(26.5)))
    med = float(np.nanmedian(z))
    zf = np.where(valid, z, med).astype(np.float32)
    zf = cv2.GaussianBlur(zf, (3, 3), 0)
    gy, gx = np.gradient(zf, cell * 1.6, cell)  # mild vertical exaggeration
    slope = np.pi / 2 - np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    az, alt = math.radians(315), math.radians(45)
    hs = np.clip(np.sin(alt) * np.sin(slope) + np.cos(alt) * np.cos(slope) * np.cos(az - aspect), 0, 1)

    stops = np.array([0, 200, 500, 800, 1200, 1600, 2200, 3000], np.float32)
    colors = np.array([[136, 184, 120], [176, 206, 140], [216, 214, 158],
                       [222, 194, 146], [204, 166, 128], [184, 148, 124],
                       [168, 142, 130], [232, 230, 228]], np.float32)
    t = np.clip(zf, 0, 3000)
    rgb = np.empty((h, w, 3), np.float32)
    for c in range(3):
        rgb[:, :, c] = np.interp(t, stops, colors[:, c])
    rgb = np.clip(rgb * (0.55 + 0.75 * hs)[:, :, None], 0, 255).astype(np.uint8)
    contour = (np.floor(zf / 200) != np.floor(np.roll(zf, 1, 0) / 200)) | \
              (np.floor(zf / 200) != np.floor(np.roll(zf, 1, 1) / 200))
    rgb[contour & valid] = (rgb[contour & valid] * 0.65 + np.array([80, 60, 45]) * 0.35).astype(np.uint8)
    alpha = np.where(valid, 255, 0).astype(np.uint8)
    rgba = np.dstack([rgb, alpha])
    path = os.path.join(OUT, 'regional_hillshade.png')
    ok, buf = cv2.imencode('.png', cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    assert ok
    with open(path, 'wb') as f:
        f.write(buf.tobytes())
    with open(os.path.join(OUT, 'regional_hillshade.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(lon0=LON0_W, lat0=LAT0_W, lon1=LON1_W, lat1=LAT1_W,
                       width=w, height=h, source='ASTER GDEM V3 30m resampled'), f, indent=1)
    print('saved', path, w, 'x', h)


if __name__ == '__main__':
    main()
