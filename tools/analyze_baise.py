"""Baise 100km livability screening from ASTER GDEM V3 tiles + public climate normals.

Outputs: analysis/baise_candidates.csv, baise_candidates.geojson, baise_overview.png
"""
import glob
import json
import math
import os
import sys
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hfa_reader import HfaTile

ROOT = r'E:/WorkBuddy/用卫星地图和等高线数据选择宜居地'
TILE_DIR = os.path.join(ROOT, '奥维地图等高线叠加(高程数据ASTER GDEM 3）', '广西百色')
OUT_DIR = os.path.join(ROOT, 'analysis')
os.makedirs(OUT_DIR, exist_ok=True)

# WGS84 / UTM zone 48N (central meridian 105E)
A = 6378137.0
F = 1 / 298.257223563
E2 = 2 * F - F * F
EP2 = E2 / (1 - E2)
K0 = 0.9996
LON0 = math.radians(105.0)


def ll_to_utm(lon, lat):
    phi, lam = math.radians(lat), math.radians(lon)
    sinp, cosp, tanp = math.sin(phi), math.cos(phi), math.tan(phi)
    N = A / math.sqrt(1 - E2 * sinp ** 2)
    T = tanp ** 2
    C = EP2 * cosp ** 2
    AA = cosp * (lam - LON0)
    M = A * ((1 - E2 / 4 - 3 * E2 ** 2 / 64 - 5 * E2 ** 3 / 256) * phi
             - (3 * E2 / 8 + 3 * E2 ** 2 / 32 + 45 * E2 ** 3 / 1024) * math.sin(2 * phi)
             + (15 * E2 ** 2 / 256 + 45 * E2 ** 3 / 1024) * math.sin(4 * phi)
             - (35 * E2 ** 3 / 3072) * math.sin(6 * phi))
    east = 500000 + K0 * N * (AA + (1 - T + C) * AA ** 3 / 6
                              + (5 - 18 * T + T ** 2 + 72 * C - 58 * EP2) * AA ** 5 / 120)
    north = K0 * (M + N * tanp * (AA ** 2 / 2
                                  + (5 - T + 9 * C + 4 * C ** 2) * AA ** 4 / 24
                                  + (61 - 58 * T + T ** 2 + 600 * C - 330 * EP2) * AA ** 6 / 720))
    return east, north


def utm_to_ll(east, north):
    M = north / K0
    e1 = (1 - math.sqrt(1 - E2)) / (1 + math.sqrt(1 - E2))
    mu = M / (A * (1 - E2 / 4 - 3 * E2 ** 2 / 64 - 5 * E2 ** 3 / 256))
    phi1 = (mu + (3 * e1 / 2 - 27 * e1 ** 3 / 32) * math.sin(2 * mu)
            + (21 * e1 ** 2 / 16 - 55 * e1 ** 4 / 32) * math.sin(4 * mu)
            + (151 * e1 ** 3 / 96) * math.sin(6 * mu)
            + (1097 * e1 ** 4 / 512) * math.sin(8 * mu))
    sinp, cosp, tanp = math.sin(phi1), math.cos(phi1), math.tan(phi1)
    C1 = EP2 * cosp ** 2
    T1 = tanp ** 2
    N1 = A / math.sqrt(1 - E2 * sinp ** 2)
    R1 = A * (1 - E2) / (1 - E2 * sinp ** 2) ** 1.5
    D = (east - 500000) / (N1 * K0)
    lat = phi1 - (N1 * tanp / R1) * (D ** 2 / 2
                                     - (5 + 3 * T1 + 10 * C1 - 4 * C1 ** 2 - 9 * EP2) * D ** 4 / 24
                                     + (61 + 90 * T1 + 298 * C1 + 45 * T1 ** 2 - 252 * EP2 - 3 * C1 ** 2) * D ** 6 / 720)
    lon = LON0 + (D - (1 + 2 * T1 + C1) * D ** 3 / 6
                  + (5 - 2 * C1 + 28 * T1 - 3 * C1 ** 2 + 8 * EP2 + 24 * T1 ** 2) * D ** 5 / 120) / cosp
    return math.degrees(lon), math.degrees(lat)


BAISE = (106.6156, 23.9023)
CX, CY = ll_to_utm(*BAISE)
RADIUS = 100000.0
PXS = 30.0

# Public climate normals (monthly mean temperature, deg C) from county government / gazetteers
STATIONS = [
    # name, lon, lat, Jan, Jul, note
    ('百色右江', 106.6156, 23.9023, 11.5, 28.5, '右江河谷'),
    ('田阳', 106.9167, 23.7333, 12.0, 28.5, '右江河谷'),
    ('田东', 107.1333, 23.6167, 12.0, 28.2, '右江河谷'),
    ('平果', 107.5833, 23.3333, 12.2, 28.3, '右江河谷'),
    ('德保', 106.6167, 23.3333, 11.0, 25.7, '县志 1958-1990'),
    ('凌云', 106.7500, 24.3500, 11.4, 26.4, '县政府自然地理'),
    ('乐业', 106.5500, 24.7833, 7.4, 23.4, '县政府 / 县志'),
    ('靖西', 106.4167, 23.1333, 10.5, 24.5, '年均19.1℃'),
    ('田林', 106.2000, 24.3000, 9.5, 26.5, '近似'),
    ('那坡', 105.8333, 23.1333, 10.0, 24.0, '近似'),
]

# Towns with county hospitals and large markets (30-min drive anchor)
TOWNS = [
    ('百色市区', 106.6156, 23.9023), ('田阳', 106.9167, 23.7333),
    ('田东', 107.1333, 23.6167), ('平果', 107.5833, 23.3333),
    ('靖西', 106.4167, 23.1333), ('德保', 106.6167, 23.3333),
    ('凌云', 106.7500, 24.3500), ('乐业', 106.5500, 24.7833),
    ('田林', 106.2000, 24.3000), ('那坡', 105.8333, 23.1333),
    ('隆林', 105.3333, 24.7833), ('西林', 105.1000, 24.5000),
    ('坡洪镇', 106.7500, 23.4833), ('古美/渠洋镇', 106.3000, 23.2833),
]


def load_mosaic():
    tiles = [HfaTile(p) for p in sorted(glob.glob(os.path.join(TILE_DIR, '*.zip')))]
    # common UTM grid origin
    x0 = math.floor((CX - RADIUS) / PXS) * PXS
    y0 = math.floor((CY - RADIUS) / PXS) * PXS
    x1 = math.ceil((CX + RADIUS) / PXS) * PXS
    y1 = math.ceil((CY + RADIUS) / PXS) * PXS
    nx, ny = int(round((x1 - x0) / PXS)), int(round((y1 - y0) / PXS))
    mosaic = np.full((ny, nx), -32768, dtype=np.int32)
    count = np.zeros((ny, nx), dtype=np.uint8)
    for t in tiles:
        ulx, uly = t.map_info['upper_left']
        pxs = t.map_info['pixel_size'][0]
        a = t.read()
        a = np.where((a > 9000) | (a < -500), -32768, a)
        # output pixel centers aligned to tile origin
        gx = np.rint((ulx - x0) / PXS).astype(int)
        gy = np.rint((y1 - uly) / PXS).astype(int)
        sx0, sy0 = max(0, -gx), max(0, -gy)
        dx0, dy0 = max(0, gx), max(0, gy)
        w = min(t.width - sx0, nx - dx0)
        h = min(t.height - sy0, ny - dy0)
        if w <= 0 or h <= 0:
            continue
        sub = a[sy0:sy0 + h, sx0:sx0 + w]
        dst = mosaic[dy0:dy0 + h, dx0:dx0 + w]
        valid = sub != -32768
        dst[valid] = sub[valid]
        count[dy0:dy0 + h, dx0:dx0 + w][valid] += 1
    print('mosaic', nx, 'x', ny, 'valid', (mosaic != -32768).sum(), 'tiles', len(tiles))
    return mosaic, x0, y1


def sample_elev(elev, x0, ytop, east, north):
    ix = int(round((east - x0) / PXS))
    iy = int(round((ytop - north) / PXS))
    if 0 <= iy < elev.shape[0] and 0 <= ix < elev.shape[1]:
        v = elev[iy, ix]
        if v != -32768:
            return float(v)
    return np.nan


def main():
    elev, x0, ytop = load_mosaic()
    ny, nx = elev.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    east = x0 + xx * PXS
    north = ytop - yy * PXS
    dist = np.hypot(east - CX, north - CY)
    valid = (elev != -32768) & (dist <= RADIUS)
    # fill nodata for terrain derivatives with nearest-ish median
    filled = np.where(elev == -32768, np.nanmedian(elev[elev != -32768]), elev).astype(np.float32)
    filled = cv2.GaussianBlur(filled, (5, 5), 0)

    gy, gx = np.gradient(filled, PXS)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    aspect = (np.degrees(np.arctan2(-gx, gy)) + 360) % 360  # 0=N, 180=S

    k15 = np.ones((15, 15), np.uint8)
    relief = cv2.dilate(filled, k15) - cv2.erode(filled, k15)
    k31 = np.ones((31, 31), np.uint8)
    valley = cv2.erode(filled, k31)
    rel_above_valley = filled - valley

    # north barrier: max elevation 3-8 km north of each point (approx 100-267 px)
    kn = np.ones((167, 101), np.uint8)
    kn[:100, :] = 0
    north_max = cv2.dilate(filled, kn)
    north_barrier = north_max - filled

    # ---- climate model: lapse-rate base + IDW residual correction from stations ----
    t7_base = 28.5 - 0.52 * (filled - 130) / 100.0
    t1_base = 11.5 - 0.20 * (filled - 130) / 100.0
    st = []
    for name, lon, lat, t1, t7, note in STATIONS:
        e, n = ll_to_utm(lon, lat)
        h = sample_elev(elev, x0, ytop, e, n)
        if np.isnan(h):
            continue
        r = t1 - (11.5 - 0.20 * (h - 130) / 100.0)
        s = t7 - (28.5 - 0.52 * (h - 130) / 100.0)
        st.append((name, e, n, h, r, s, t1, t7))
        print('station %-6s elev=%6.0f  T1=%4.1f T7=%4.1f  res1=%+.1f res7=%+.1f' % (name, h, t1, t7, r, s))
    w1 = np.zeros_like(filled)
    w7 = np.zeros_like(filled)
    for _, e, n, h, r, s, _, _ in st:
        d2 = (east - e) ** 2 + (north - n) ** 2
        w = 1.0 / (d2 + 3000.0 ** 2)
        w1 += w * r
        w7 += w * s
    norm = sum(1.0 / ((east - e) ** 2 + (north - n) ** 2 + 3000.0 ** 2) for _, e, n, *_ in st)
    t1 = t1_base + w1 / norm
    t7 = t7_base + w7 / norm

    # ---- suitability scoring ----
    def smoothstep(a, b, x):
        t = np.clip((x - a) / (b - a), 0, 1)
        return t * t * (3 - 2 * t)

    s_warm = smoothstep(7.5, 11.0, t1)                    # winter warmth
    s_cool = 1.0 - smoothstep(24.5, 28.0, t7)             # summer coolness
    s_slope = smoothstep(1.0, 4.0, slope) * (1.0 - smoothstep(14.0, 25.0, slope))
    s_sunny = 1.0 - np.abs(((aspect - 180 + 180) % 360) - 180) / 180.0
    s_sunny = 0.5 + 0.5 * s_sunny
    s_shield = smoothstep(50, 300, north_barrier)
    s_valley = smoothstep(10, 80, rel_above_valley) * (1.0 - smoothstep(350, 700, rel_above_valley))
    s_relief = 1.0 - smoothstep(200, 600, relief)

    # distance to nearest town (road factor ~1.4 for mountains; 30 min @ 40 km/h ~ 20 km road ~ 14 km straight)
    town_dist = np.full((ny, nx), 1e9, dtype=np.float32)
    for name, lon, lat in TOWNS:
        e, n = ll_to_utm(lon, lat)
        town_dist = np.minimum(town_dist, np.hypot(east - e, north - n))
    s_access = 1.0 - smoothstep(12000, 22000, town_dist)

    score = (0.28 * s_warm + 0.28 * s_cool + 0.14 * s_slope + 0.08 * s_sunny
             + 0.08 * s_shield + 0.06 * s_valley + 0.04 * s_relief) * (0.25 + 0.75 * s_access)
    score = np.where(valid, score, 0)

    # ---- top candidate clusters ----
    mask = valid & (town_dist <= 18000) & (slope <= 18)
    cand = []
    work = np.where(mask, score, 0).copy()
    for _ in range(15):
        iy, ix = np.unravel_index(np.argmax(work), work.shape)
        sc = float(work[iy, ix])
        if sc < 0.45:
            break
        e, n = float(east[iy, ix]), float(north[iy, ix])
        lon, lat = utm_to_ll(e, n)
        tidx = int(np.argmin([math.hypot(e - ll_to_utm(t[1], t[2])[0], n - ll_to_utm(t[1], t[2])[1]) for t in TOWNS]))
        tname, _, _ = TOWNS[tidx]
        td = float(min(math.hypot(e - ll_to_utm(t[1], t[2])[0], n - ll_to_utm(t[1], t[2])[1]) for t in TOWNS))
        cand.append(dict(lon=round(lon, 5), lat=round(lat, 5), elev=round(float(elev[iy, ix])),
                         slope=round(float(slope[iy, ix]), 1), aspect=round(float(aspect[iy, ix])),
                         T1=round(float(t1[iy, ix]), 1), T7=round(float(t7[iy, ix]), 1),
                         relief=round(float(relief[iy, ix])), barrier=round(float(north_barrier[iy, ix])),
                         town=tname, town_km=round(td / 1000, 1), score=round(sc, 3)))
        cv2.circle(work, (ix, iy), 130, 0, -1)  # suppress within 3.9 km

    with open(os.path.join(OUT_DIR, 'baise_candidates.csv'), 'w', encoding='utf-8-sig') as f:
        f.write('rank,lon,lat,elev_m,slope_deg,aspect_deg,T1_C,T7_C,relief_m,north_barrier_m,nearest_town,town_straight_km,score\n')
        for i, c in enumerate(cand, 1):
            f.write('%d,%.5f,%.5f,%d,%.1f,%.0f,%.1f,%.1f,%d,%d,%s,%.1f,%.3f\n' % (
                i, c['lon'], c['lat'], c['elev'], c['slope'], c['aspect'], c['T1'], c['T7'],
                c['relief'], c['barrier'], c['town'], c['town_km'], c['score']))
    with open(os.path.join(OUT_DIR, 'baise_candidates.geojson'), 'w', encoding='utf-8') as f:
        json.dump({'type': 'FeatureCollection', 'features': [
            {'type': 'Feature', 'geometry': {'type': 'Point', 'coordinates': [c['lon'], c['lat']]},
             'properties': c} for c in cand]}, f, ensure_ascii=False, indent=1)

    # ---- quick overview figure ----
    step = 6
    fig, ax = plt.subplots(figsize=(10, 9), dpi=130)
    sh = np.where(valid, np.clip(t7, 19, 30), np.nan)[::step, ::step]
    im = ax.imshow(sh, extent=[x0, x0 + nx * PXS, ytop - ny * PXS, ytop],
                   cmap='RdYlBu_r', vmin=20, vmax=29)
    ax.contour(np.where(valid, elev, np.nan)[::step, ::step], levels=[400, 800, 1200, 1600],
               extent=[x0, x0 + nx * PXS, ytop - ny * PXS, ytop], colors='k', linewidths=0.4, alpha=0.5)
    for name, lon, lat in TOWNS:
        e, n = ll_to_utm(lon, lat)
        if math.hypot(e - CX, n - CY) <= RADIUS:
            ax.plot(e, n, 'ks', ms=3)
            ax.text(e, n, ' ' + name, color='black', fontsize=7)
    for i, c in enumerate(cand[:10], 1):
        e, n = ll_to_utm(c['lon'], c['lat'])
        ax.plot(e, n, 'r*', ms=9, mec='white', mew=0.6)
        ax.text(e, n, ' %d' % i, color='red', fontsize=8, fontweight='bold')
    ax.set_title('Baise 100km summer mean temp (T7) + elevation contours + candidates')
    ax.set_xlabel('UTM 48N Easting (m)'); ax.set_ylabel('Northing (m)')
    plt.colorbar(im, ax=ax, label='Estimated July mean T (C)')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'baise_overview.png'))
    print('candidates:', len(cand))
    for i, c in enumerate(cand[:12], 1):
        print('%2d  %.4f,%.4f  elev=%4d  slope=%4.1f  T1=%4.1f T7=%4.1f  %s %4.1fkm  score=%.3f' % (
            i, c['lon'], c['lat'], c['elev'], c['slope'], c['T1'], c['T7'], c['town'], c['town_km'], c['score']))


if __name__ == '__main__':
    main()
