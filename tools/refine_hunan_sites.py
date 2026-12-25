"""Refine Hunan 150 km circle candidates at native 30 m DEM resolution.

The 6-arcsec (~170 m) regional mosaic smooths steep slopes; this script searches
within 1.8 km of each coarse-screen seed for a genuinely flat, channel-free
bench using the original 30 m ASTER GDEM V3 GeoTIFF tiles.
"""
import csv
import json
import math
import os
import sys

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gdem30 import get_window, fill_nan, terrain_metrics

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'analysis')
CIRCLES = [('石门县城150km', 'shimen_150km'), ('长沙岳麓区150km', 'yuelu_150km')]


def read_csv(name):
    with open(os.path.join(OUT, name), encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def refine_seed(lon, lat):
    sub, (cy, cx), px_m, py_m, (x0, y0) = get_window(lon, lat, half_m=2300)
    dem = fill_nan(sub)
    slope, acc = terrain_metrics(dem, px_m, py_m)
    channel = acc >= 60
    # distance to channel in metres
    ch_dist = cv2.distanceTransform((~channel).astype(np.uint8), cv2.DIST_L2, 5) * px_m
    mean_slope = cv2.blur(slope.astype(np.float32), (5, 5))  # ~150 m footprint
    r500 = max(1, int(round(500 / px_m)))
    steep500 = cv2.blur((slope > 20).astype(np.float32), (2 * r500 + 1, 2 * r500 + 1))
    r_seed = int(round(1800 / px_m))
    h, w = dem.shape
    yy, xx = np.mgrid[0:h, 0:w]
    d_seed = np.hypot((xx - cx) * px_m, (yy - cy) * py_m)
    ok = ((d_seed <= 1800) & (mean_slope <= 11.0) & (slope <= 13.0)
          & (ch_dist >= 80) & (steep500 <= 0.22))
    if not ok.any():
        ok = (d_seed <= 1800) & (mean_slope <= 14.0) & (slope <= 16.0) & (ch_dist >= 50)
    if not ok.any():
        return None
    cost = np.where(ok, mean_slope + 0.0015 * d_seed + 8.0 * steep500, 1e9)
    iy, ix = np.unravel_index(np.argmin(cost), cost.shape)
    glon = (x0 + ix) * (1.0 / 3600.0) + 1.0 / 7200.0
    glat = (y0 + iy) * (-1.0 / 3600.0) + (int(math.floor(lat)) + 1) - 1.0 / 7200.0
    # recompute exact tile coordinates from tie point for accuracy
    arr, lon_ul, lat_ul, res = _tile_ref(lon, lat)
    glon = lon_ul + (x0 + ix) * res
    glat = lat_ul - (y0 + iy) * res
    dy = np.array([-1, -1, -1, 0, 0, 1, 1, 1])
    dx = np.array([-1, 0, 1, -1, 1, -1, 0, 1])
    return dict(lon=round(glon, 5), lat=round(glat, 5),
                elev=int(round(float(dem[iy, ix]))),
                slope_30m=round(float(slope[iy, ix]), 1),
                mean_slope_150m=round(float(mean_slope[iy, ix]), 1),
                channel_dist_m=round(float(ch_dist[iy, ix])),
                steep_frac_500=round(float(steep500[iy, ix]), 3),
                shift_m=round(float(d_seed[iy, ix])),
                _dem=dem, _slope=slope, _channel=channel, _px=px_m, _py=py_m,
                _cy=iy, _cx=ix)


def _tile_ref(lon, lat):
    from gdem30 import get_tile
    arr, lon_ul, lat_ul, res = get_tile(lon, lat)
    return arr, lon_ul, lat_ul, res


for cname, slug in CIRCLES:
    seeds = read_csv(slug + '_candidates.csv')[:20] + read_csv(slug + '_compromise.csv')[:10]
    refined = []
    used = []
    for i, s in enumerate(seeds, 1):
        slon, slat = float(s['lon']), float(s['lat'])
        if any(math.hypot((slon - u[0]) * 100000, (slat - u[1]) * 111000) < 1200 for u in used):
            continue
        used.append((slon, slat))
        r = refine_seed(slon, slat)
        if r is None:
            continue
        # climate from seed (shift <= 1.8 km => < 0.2 C difference)
        t1, t7 = float(s['T1_C']), float(s['T7_C'])
        w_warm = np.clip((t1 - 2.2) / 3.0, 0, 1)
        w_cool = np.clip((29.0 - t7) / 4.5, 0, 1)
        w_safe = np.clip((14.0 - r['mean_slope_150m']) / 10.0, 0, 1)
        w_ch = np.clip(r['channel_dist_m'] / 300.0, 0, 1)
        w_town = np.clip((18.0 - float(s['town_straight_km'])) / 12.0, 0, 1)
        r['score'] = round(0.25 * w_warm + 0.25 * w_cool + 0.22 * w_safe + 0.13 * w_ch + 0.15 * w_town, 3)
        r['T1_C'] = t1; r['T7_C'] = t7
        r['seed_lon'] = slon; r['seed_lat'] = slat
        r['nearest_town'] = s['nearest_town']
        r['town_straight_km'] = float(s['town_straight_km'])
        r['seed_type'] = ('夏凉' if i <= 20 else '折中') + '#' + s['rank']
        r['circle'] = cname
        refined.append(r)
    refined.sort(key=lambda x: -x['score'])
    # suppress duplicates within 1 km
    picked = []
    for r in refined:
        if any(math.hypot((r['lon'] - p['lon']) * 100000, (r['lat'] - p['lat']) * 111000) < 1000 for p in picked):
            continue
        picked.append(r)
        r['rank'] = len(picked)
        if len(picked) >= 12:
            break
    with open(os.path.join(OUT, slug + '_refined.csv'), 'w', encoding='utf-8-sig', newline='') as f:
        keys = ['rank', 'circle', 'seed_type', 'lon', 'lat', 'elev', 'slope_30m', 'mean_slope_150m',
                'steep_frac_500', 'channel_dist_m', 'shift_m', 'T1_C', 'T7_C', 'nearest_town',
                'town_straight_km', 'score']
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        w.writerows(picked)
    with open(os.path.join(OUT, slug + '_refined.geojson'), 'w', encoding='utf-8') as f:
        json.dump({'type': 'FeatureCollection', 'features': [
            {'type': 'Feature', 'geometry': {'type': 'Point', 'coordinates': [r['lon'], r['lat']]},
             'properties': {k: r[k] for k in keys}} for r in picked]}, f, ensure_ascii=False, indent=1)
    print('--- %s refined: %d points' % (cname, len(picked)))
    for r in picked[:8]:
        print('  %2d %-9s %.4f,%.4f elev=%4d 30m坡度=%4.1f° 150m均坡=%4.1f° 沟距=%3dm 距%s %.1fkm T1=%4.1f T7=%4.1f score=%.3f' % (
            r['rank'], r['seed_type'], r['lon'], r['lat'], r['elev'], r['slope_30m'],
            r['mean_slope_150m'], r['channel_dist_m'], r['nearest_town'], r['town_straight_km'],
            r['T1_C'], r['T7_C'], r['score']))
    fig, axes = plt.subplots(1, 5, figsize=(18, 4))
    for ax, r in zip(axes, picked[:5]):
        dem, slope, channel = r['_dem'], r['_slope'], r['_channel']
        px, py = r['_px'], r['_py']
        lo, hi = np.nanpercentile(dem, [2, 98])
        t = np.clip((dem - lo) / max(hi - lo, 1), 0, 1)
        gy, gx = np.gradient(dem, py, px)
        az = math.radians(315); alt = math.radians(45)
        shade = np.clip(np.sin(alt) * np.cos(np.radians(slope)) + np.cos(alt) * np.sin(np.radians(slope))
                        * np.cos(az - np.arctan2(-gx, -gy)), 0.2, 1.0)
        rgb = np.stack([0.30 + 0.58 * t, 0.46 + 0.42 * t, 0.26 + 0.24 * t], axis=-1) * shade[..., None]
        ax.imshow(rgb, extent=[0, dem.shape[1] * px / 1000, dem.shape[0] * py / 1000, 0])
        ax.imshow(np.ma.masked_where(~channel, channel), extent=[0, dem.shape[1] * px / 1000, dem.shape[0] * py / 1000, 0],
                  cmap='Blues', alpha=0.55, vmin=0, vmax=1)
        ax.scatter([r['_cx'] * px / 1000], [r['_cy'] * py / 1000], s=80, c='#ffdd00',
                   edgecolors='#b91c1c', linewidths=2, zorder=6)
        ax.add_patch(Circle((r['_cx'] * px / 1000, r['_cy'] * py / 1000), 0.5, fill=False,
                            edgecolor='#b91c1c', lw=1.2, ls='--', zorder=5))
        ax.set_title('#%d %.4f,%.4f\n30m坡%.1f° 均坡%.1f° %dm' % (
            r['rank'], r['lon'], r['lat'], r['slope_30m'], r['mean_slope_150m'], r['elev']), fontsize=9)
        ax.set_xticks([0, 1, 2, 3, 4]); ax.set_yticks([0, 1, 2, 3, 4])
    fig.suptitle(cname + ' — 30 m 精修平缓台地 Top5（蓝=沟道，黄点=精修点，虚线圈=500 m）', fontsize=12)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT, slug + '_refined_terrain.png'), dpi=130, bbox_inches='tight')
    plt.close(fig)
print('done')
