"""Point-level 30 m terrain hazard check for the two Hunan 150 km circles.

Reads native 1-arcsec ASTER GDEM V3 GeoTIFF tiles (LZW, Pillow) directly from
the project folder: no GDAL required. Evaluates slope, local relief, D8 channel
proximity and steep-slope fraction around selected summer-cool / compromise sites.
"""
import csv
import glob
import io
import math
import os
import zipfile

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, '奥维地图等高线叠加(高程数据ASTER GDEM 3）')
OUT = os.path.join(ROOT, 'analysis')
NODATA = -32768
RES_DEG = 1.0 / 3600.0

# index tile archives by inner GeoTIFF name
TILE_INDEX = {}
for p in glob.glob(os.path.join(SRC, '**', '*.zip'), recursive=True):
    with zipfile.ZipFile(p) as z:
        for n in z.namelist():
            if n.lower().endswith('_dem.tif'):
                TILE_INDEX[n] = p
print('indexed', len(TILE_INDEX), 'GeoTIFF tiles')

CACHE = {}


def get_tile(lon, lat):
    name = 'ASTGTMV003_N%02dE%03d_dem.tif' % (int(math.floor(lat)), int(math.floor(lon)))
    path = TILE_INDEX.get(name)
    if not path:
        raise FileNotFoundError(name)
    if name not in CACHE:
        with zipfile.ZipFile(path) as z:
            arr = np.asarray(Image.open(io.BytesIO(z.read(name))), dtype=np.float32)
        arr = np.where((arr > 9000) | (arr < -500), np.nan, arr)
        tie = None
        with zipfile.ZipFile(path) as z:
            im = Image.open(io.BytesIO(z.read(name)))
            tie = im.tag_v2.get(33922)
        CACHE[name] = (arr, tie[3], tie[4], abs(im.tag_v2.get(33550)[0]))
    return CACHE[name]


def get_window(lon, lat, half_m=1650):
    arr, lon_ul, lat_ul, res = get_tile(lon, lat)
    # ASTER tile tie point is the centre of the top-left pixel
    cx = int(round((lon - lon_ul) / res))
    cy = int(round((lat_ul - lat) / res))
    r = int(round(half_m / (res * 111320.0 * math.cos(math.radians(lat)))))
    y0, y1 = max(0, cy - r), min(arr.shape[0], cy + r + 1)
    x0, x1 = max(0, cx - r), min(arr.shape[1], cx + r + 1)
    sub = arr[y0:y1, x0:x1].copy()
    px_m = res * 111320.0 * math.cos(math.radians(lat))
    py_m = res * 110570.0
    return sub, (cy - y0, cx - x0), px_m, py_m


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


def window_stats(a, cy, cx, rad):
    return a[max(0, cy - rad):min(a.shape[0], cy + rad + 1),
             max(0, cx - rad):min(a.shape[1], cx + rad + 1)]


def read_top(name, n=3):
    with open(os.path.join(OUT, name), encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))[:n]


PTS = []
for r in read_top('shimen_150km_candidates.csv', 3):
    PTS.append(('石门·夏凉#' + r['rank'], float(r['lon']), float(r['lat']), r['nearest_town'],
                float(r['slope_deg']), float(r['T1_C']), float(r['T7_C'])))
for r in read_top('shimen_150km_compromise.csv', 2):
    PTS.append(('石门·折中#' + r['rank'], float(r['lon']), float(r['lat']), r['nearest_town'],
                float(r['slope_deg']), float(r['T1_C']), float(r['T7_C'])))
for r in read_top('yuelu_150km_candidates.csv', 3):
    PTS.append(('岳麓·夏凉#' + r['rank'], float(r['lon']), float(r['lat']), r['nearest_town'],
                float(r['slope_deg']), float(r['T1_C']), float(r['T7_C'])))
for r in read_top('yuelu_150km_compromise.csv', 2):
    PTS.append(('岳麓·折中#' + r['rank'], float(r['lon']), float(r['lat']), r['nearest_town'],
                float(r['slope_deg']), float(r['T1_C']), float(r['T7_C'])))

rows = []
fig, axes = plt.subplots(2, 5, figsize=(19, 8), dpi=125)
for ax, (label, lon, lat, town, coarse_slope, t1, t7) in zip(axes.ravel(), PTS):
    sub, (cy, cx), px_m, py_m = get_window(lon, lat)
    dem = fill_nan(sub)
    h, w = dem.shape
    gy, gx = np.gradient(dem, py_m, px_m)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    r300 = max(1, int(round(150 / px_m)))
    r1000 = max(1, int(round(500 / px_m)))
    w300 = window_stats(dem, cy, cx, r300)
    w1000 = window_stats(dem, cy, cx, r1000)
    relief300 = float(w300.max() - w300.min())
    relief1000 = float(w1000.max() - w1000.min())
    rel_pos = float((dem[cy, cx] - w1000.min()) / max(relief1000, 1))
    acc = d8_flow(dem)
    channel = acc >= 60
    r1km = int(round(1000 / px_m))
    y0c, x0c = max(0, cy - r1km), max(0, cx - r1km)
    ch = channel[y0c:min(h, cy + r1km + 1), x0c:min(w, cx + r1km + 1)]
    yy, xx = np.where(ch)
    if len(yy):
        d_ch = float(np.min(np.hypot(yy + y0c - cy, xx + x0c - cx)) * px_m)
    else:
        d_ch = 9999.0
    steep500 = window_stats(slope, cy, cx, max(1, int(round(500 / px_m))))
    steep1000 = window_stats(slope, cy, cx, r1km)
    az = math.radians(315); alt = math.radians(45)
    shade = np.sin(alt) * np.cos(np.radians(slope)) + np.cos(alt) * np.sin(np.radians(slope)) * np.cos(az - np.arctan2(-gx, -gy))
    shade = np.clip(shade, 0.15, 1.0)
    lo, hi = np.nanpercentile(dem, [2, 98])
    t = np.clip((dem - lo) / max(hi - lo, 1), 0, 1)
    rgb = np.zeros((h, w, 3), np.float32)
    rgb[..., 0] = 0.30 + 0.58 * t
    rgb[..., 1] = 0.46 + 0.42 * t
    rgb[..., 2] = 0.26 + 0.24 * t
    rgb *= shade[..., None]
    ax.imshow(rgb, extent=[0, w * px_m / 1000, h * py_m / 1000, 0])
    ax.contour(np.arange(w) * px_m / 1000, np.arange(h) * py_m / 1000, dem,
               levels=np.arange(math.floor(lo / 50) * 50, hi + 50, 50),
               colors='white', linewidths=0.45, alpha=0.55)
    ax.imshow(np.ma.masked_where(~channel, channel), extent=[0, w * px_m / 1000, h * py_m / 1000, 0],
              cmap='Blues', alpha=0.55, vmin=0, vmax=1)
    ax.imshow(np.ma.masked_where(slope < 25, slope), extent=[0, w * px_m / 1000, h * py_m / 1000, 0],
              cmap='Reds', alpha=0.35, vmin=25, vmax=45)
    ax.scatter([cx * px_m / 1000], [cy * py_m / 1000], s=75, c='#ffdd00', edgecolors='#b91c1c',
               linewidths=2, zorder=6)
    ax.add_patch(Circle((cx * px_m / 1000, cy * py_m / 1000), 0.5, fill=False,
                        edgecolor='#b91c1c', lw=1.2, ls='--', zorder=5))
    sl = float(slope[cy, cx])
    risk = '高' if sl > 20 or (steep500 > 25).mean() > 0.35 else ('中' if sl > 12 or (steep500 > 25).mean() > 0.15 else '低')
    ax.set_title('%s\n%.4fE %.4fN  30m坡度%.1f° 风险%s' % (label, lon, lat, sl, risk), fontsize=9)
    ax.set_xticks([0, 1, 2, 3]); ax.set_yticks([0, 1, 2, 3])
    rows.append(dict(label=label, lon=round(lon, 5), lat=round(lat, 5), town=town,
                     coarse_slope=coarse_slope, elev=int(round(float(dem[cy, cx]))),
                     slope_30m=round(sl, 1), steep_frac_500=round(float((steep500 > 20).mean()), 3),
                     max_slope_500=round(float(steep500.max()), 1),
                     relief_300=round(relief300), relief_1000=round(relief1000),
                     rel_position=round(rel_pos, 2),
                     flow_acc=int(round(float(acc[cy, cx]))),
                     channel_dist_m=round(d_ch) if d_ch < 9000 else -1,
                     on_channel=bool(channel[cy, cx]),
                     steep_frac_1000=round(float((steep1000 > 25).mean()), 3),
                     T1_C=t1, T7_C=t7, terrain_risk=risk))
    print('%-14s 30m slope=%5.1f° (coarse %4.1f°) steep500=%.2f relief1000=%4d ch_dist=%4d risk=%s' % (
        label, sl, coarse_slope, (steep500 > 20).mean(), relief1000, d_ch, risk))

fig.suptitle('湘西北 / 长株潭两圆域重点候选 30 m 地形灾害要素（蓝=沟道汇流，红=坡度>25°，黄点=候选点，虚线圈=半径500m）',
             fontsize=13, y=1.01)
plt.tight_layout()
fig.savefig(os.path.join(OUT, 'hunan_circles_hazard_terrain.png'), dpi=130, bbox_inches='tight')
plt.close(fig)
with open(os.path.join(OUT, 'hunan_circles_hazard_check.csv'), 'w', encoding='utf-8-sig', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print('saved hunan_circles_hazard_check.csv & hunan_circles_hazard_terrain.png')
