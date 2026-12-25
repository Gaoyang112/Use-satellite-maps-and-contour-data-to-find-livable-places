"""Point-level terrain hazard assessment for the top-5 'mild winter & cool summer' sites.

Uses the original 30 m ASTER GDEM V3 HFA tiles (UTM 48N) instead of the 6-arcsec
regional mosaic, so slope, gully/flow-accumulation and cliff proximity are
evaluated at native resolution.
"""
import csv
import math
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle


def lonlat_to_utm48n(lon, lat):
    """WGS84 -> UTM zone 48N (Snyder), metres; no external dependency."""
    a = 6378137.0
    f = 1 / 298.257223563
    e2 = f * (2 - f)
    ep2 = e2 / (1 - e2)
    k0 = 0.9996
    lon0 = math.radians(105.0)
    phi = math.radians(lat)
    lam = math.radians(lon)
    N = a / math.sqrt(1 - e2 * math.sin(phi) ** 2)
    T = math.tan(phi) ** 2
    C = ep2 * math.cos(phi) ** 2
    A = math.cos(phi) * (lam - lon0)
    M = a * ((1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256) * phi
             - (3 * e2 / 8 + 3 * e2 ** 2 / 32 + 45 * e2 ** 3 / 1024) * math.sin(2 * phi)
             + (15 * e2 ** 2 / 256 + 45 * e2 ** 3 / 1024) * math.sin(4 * phi)
             - (35 * e2 ** 3 / 3072) * math.sin(6 * phi))
    E = 500000.0 + k0 * N * (A + (1 - T + C) * A ** 3 / 6
                            + (5 - 18 * T + T * T + 72 * C - 58 * ep2) * A ** 5 / 120)
    Ncoord = k0 * (M + N * math.tan(phi) * (A * A / 2 + (5 - T + 9 * C + 4 * C * C) * A ** 4 / 24
                                            + (61 - 58 * T + T * T + 600 * C - 330 * ep2) * A ** 6 / 720))
    return E, Ncoord

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
from hfa_reader import HfaTile

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

GDEM_DIR = os.path.join(ROOT, '奥维地图等高线叠加(高程数据ASTER GDEM 3）', '广西百色')
OUT = os.path.join(ROOT, 'analysis')
PTS = [
    (1, 105.88250, 23.03250, '那坡县城南'),
    (2, 105.91250, 23.08417, '那坡县城南'),
    (3, 106.57417, 23.23917, '德保县城西南'),
    (4, 106.51750, 23.26583, '德保县城西南'),
    (5, 106.34583, 23.36750, '渠洋镇方向'),
]
TILES = {}
for name in ['ASTGTM_N23E105.img.zip', 'ASTGTM_N23E106.img.zip']:
    t = HfaTile(os.path.join(GDEM_DIR, name))
    TILES[int(name[11:14])] = (t, t.read())
    print('loaded', name, t.width, t.height, t.map_info)


def tile_for(lon, lat):
    return int(math.floor(lon))


def get_window(lon, lat, half_m=1650):
    """Return elevation window, centre (row,col), pixel size, and UTM bounds."""
    E, N = lonlat_to_utm48n(lon, lat)
    tid = tile_for(lon, lat)
    t, arr = TILES[tid]
    ulx, uly = t.map_info['upper_left']
    psx, psy = t.map_info['pixel_size']
    res = abs(psx)
    cx = int(round((E - ulx) / psx))
    cy = int(round((uly - N) / abs(psy)))
    r = int(round(half_m / res))
    y0, y1 = max(0, cy - r), min(arr.shape[0], cy + r + 1)
    x0, x1 = max(0, cx - r), min(arr.shape[1], cx + r + 1)
    sub = arr[y0:y1, x0:x1].astype(np.float32)
    sub[sub < -1000] = np.nan
    return sub, (cy - y0, cx - x0), res, (ulx + x0 * psx, uly - y0 * abs(psy))


def fill_nan(a):
    b = a.copy()
    bad = np.isnan(b)
    if not bad.any():
        return b
    # iterative nearest valid average fill
    for _ in range(60):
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
    """D8 flow accumulation on a filled DEM (approximate, window-local)."""
    h, w = a.shape
    # simple pit filling via priority-like iterative lowering of neighbours to min+eps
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
    return acc, slope


def window_stats(a, cy, cx, rad):
    y0, y1 = max(0, cy - rad), min(a.shape[0], cy + rad + 1)
    x0, x1 = max(0, cx - rad), min(a.shape[1], cx + rad + 1)
    return a[y0:y1, x0:x1]


rows = []
fig, axes = plt.subplots(1, 5, figsize=(19, 4.3))
for ax, (rank, lon, lat, label) in zip(axes, PTS):
    sub, (cy, cx), res, (ulx, uly) = get_window(lon, lat)
    dem = fill_nan(sub)
    h, w = dem.shape
    # slope in degrees (30 m)
    gy, gx = np.gradient(dem, res)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    # local relief 300 m / 1000 m
    r300 = max(1, int(round(150 / res)))
    r1000 = max(1, int(round(500 / res)))
    w300 = window_stats(dem, cy, cx, r300)
    w1000 = window_stats(dem, cy, cx, r1000)
    relief300 = float(w300.max() - w300.min())
    relief1000 = float(w1000.max() - w1000.min())
    rel_pos = float((dem[cy, cx] - w1000.min()) / max(relief1000, 1))
    # flow accumulation & gully
    acc, _ = d8_flow(dem)
    channel = acc >= 60  # ~ 54,000 m2 upstream approx
    # distance to channel within 1 km
    r1km = int(round(1000 / res))
    ch = channel[max(0, cy - r1km):min(h, cy + r1km + 1), max(0, cx - r1km):min(w, cx + r1km + 1)]
    yy, xx = np.where(ch)
    if len(yy):
        y0c = max(0, cy - r1km); x0c = max(0, cx - r1km)
        d_ch = float(np.min(np.hypot(yy + y0c - cy, xx + x0c - cx)) * res)
    else:
        d_ch = 9999.0
    # steep / cliff proximity within 500 m and 1000 m
    r500 = int(round(500 / res))
    steep500 = window_stats(slope, cy, cx, r500)
    steep1000 = window_stats(slope, cy, cx, r1km)
    # hillshade for display
    az = math.radians(315); alt = math.radians(45)
    shade = np.sin(alt) * np.cos(np.radians(slope)) + np.cos(alt) * np.sin(np.radians(slope)) * np.cos(az - np.arctan2(-gx, -gy))
    shade = np.clip(shade, 0.15, 1.0)
    # base colour hypsometric
    lo, hi = np.nanpercentile(dem, [2, 98])
    t = np.clip((dem - lo) / max(hi - lo, 1), 0, 1)
    rgb = np.zeros((h, w, 3), np.float32)
    rgb[..., 0] = 0.30 + 0.58 * t
    rgb[..., 1] = 0.46 + 0.42 * t
    rgb[..., 2] = 0.26 + 0.24 * t
    rgb *= shade[..., None]
    ax.imshow(rgb, extent=[0, w * res / 1000, h * res / 1000, 0])
    # contour every 50 m
    ax.contour(np.arange(w) * res / 1000, np.arange(h) * res / 1000, dem,
               levels=np.arange(math.floor(lo / 50) * 50, hi + 50, 50),
               colors='white', linewidths=0.45, alpha=0.55)
    # overlay channels & steep slopes
    ax.imshow(np.ma.masked_where(~channel, channel), extent=[0, w * res / 1000, h * res / 1000, 0],
              cmap='Blues', alpha=0.55, vmin=0, vmax=1)
    ax.imshow(np.ma.masked_where(slope < 25, slope), extent=[0, w * res / 1000, h * res / 1000, 0],
              cmap='Reds', alpha=0.35, vmin=25, vmax=45)
    ax.scatter([cx * res / 1000], [cy * res / 1000], s=75, c='#ffdd00', edgecolors='#b91c1c',
               linewidths=2, zorder=6)
    ax.add_patch(Circle((cx * res / 1000, cy * res / 1000), 0.5, fill=False,
                        edgecolor='#b91c1c', lw=1.2, ls='--', zorder=5))
    ax.set_title('#%d %s\n%.4fE %.4fN' % (rank, label, lon, lat), fontsize=10)
    ax.set_xlabel('km (E)'); ax.set_ylabel('km (S)')
    ax.set_xticks([0, 1, 2, 3]); ax.set_yticks([0, 1, 2, 3])

    rows.append(dict(
        rank=rank, lon=lon, lat=lat, label=label, elev=int(round(float(dem[cy, cx]))),
        slope=round(float(slope[cy, cx]), 1),
        steep_frac_500=round(float((steep500 > 20).mean()), 3),
        max_slope_500=round(float(steep500.max()), 1),
        relief_300=round(relief300), relief_1000=round(relief1000),
        rel_position=round(rel_pos, 2),
        flow_acc=int(round(float(acc[cy, cx]))),
        channel_dist_m=round(d_ch) if d_ch < 9000 else -1,
        on_channel=bool(channel[cy, cx]),
        steep_frac_1000=round(float((steep1000 > 25).mean()), 3)))
    print('POINT #%d' % rank, rows[-1])

fig.suptitle('Top-5 兼得点 30m DEM 地形灾害要素（蓝=沟道汇流，红=坡度>25°，黄点=候选点，虚线圈=半径500m）',
             fontsize=12, y=1.02)
plt.tight_layout()
fig.savefig(os.path.join(OUT, 'top5_hazard_terrain.png'), dpi=140, bbox_inches='tight')
plt.close(fig)

with open(os.path.join(OUT, 'top5_hazard_check.csv'), 'w', encoding='utf-8-sig', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print('saved csv & figure')
