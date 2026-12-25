"""Region-wide livability screening over all local ASTER GDEM V3 coverage.

Extends tools/analyze_baise.py to the full 6-arcsec DEM mosaic covering
southwest China (Yunnan/Guizhou/Guangxi) and Hunan, with regional climate
calibrated from published station normals.
"""
import json
import math
import os
import sys
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

ROOT = r'E:/WorkBuddy/用卫星地图和等高线数据选择宜居地'
OUT = os.path.join(ROOT, 'analysis')

# Published station normals (1 Jan mean, July mean, deg C) + source note
STATIONS = [
    # --- Southwest cluster (Yunnan / Guizhou / Guangxi) ---
    ('百色右江',106.6156,23.9023,11.5,28.5,'公开常年值'),
    ('田阳',106.9167,23.7333,12.0,28.5,'公开常年值'),
    ('田东',107.1333,23.6167,12.0,28.2,'公开常年值'),
    ('平果',107.5833,23.3333,12.2,28.3,'公开常年值'),
    ('德保',106.6167,23.3333,11.0,25.7,'县志1958-1990'),
    ('凌云',106.7500,24.3500,11.4,26.4,'县政府自然地理'),
    ('乐业',106.5500,24.7833,7.4,23.4,'县政府/县志'),
    ('靖西',106.4167,23.1333,10.5,24.5,'年均19.1℃'),
    ('田林',106.2000,24.3000,9.5,26.5,'近似'),
    ('那坡',105.8333,23.1333,10.0,24.0,'近似'),
    ('兴义',104.895,25.088,7.1,22.2,'兴义市政府(站海拔1299m)'),
    ('兴仁',105.187,25.437,6.1,22.1,'兴仁县政府'),
    ('安龙',105.467,25.117,6.0,21.8,'安龙县政府'),
    ('广南董堡',105.40,23.55,8.4,22.6,'广南县政府生态修复方案'),
    # --- Hunan cluster ---
    ('怀化',109.98,27.55,4.4,28.5,'中国天气网'),
    ('邵阳',111.47,27.24,5.2,28.2,'中国天气网1971-2000'),
    ('郴州北湖',113.01,25.78,6.4,29.4,'郴州市政府1981-2010'),
    ('永州冷水滩',111.60,26.42,6.4,29.4,'永州环评报告'),
    ('衡阳',112.62,26.95,4.6,30.3,'衡阳县政府'),
    ('通道县溪',109.61,26.26,5.2,26.2,'通道县政府环评'),
    ('张家界',110.48,29.12,5.1,28.0,'公开气候资料'),
    ('桑植',110.17,29.40,5.35,27.65,'月均最高/最低推算'),
    ('宁远',111.93,25.46,6.9,29.1,'永州市政府PDF'),
    # --- 湘西北 / 常德 / 岳阳 / 长株潭 (public station normals) ---
    ('石门',111.38,29.58,4.9,27.9,'石门县气象灾害防御规划'),
    ('桃源',111.49,28.90,4.5,28.5,'桃源县水利划界方案'),
    ('慈利',111.14,29.47,4.8,28.8,'慈利县环评报告(递减0.57C/100m)'),
    ('沅陵',110.39,28.45,4.7,27.8,'沅陵县气象局'),
    ('汉寿',111.97,28.99,4.6,29.0,'汉寿县政府(年均17.5C,年较差24C)'),
    ('长沙',112.94,28.23,4.7,29.4,'长沙市环评/气象资料'),
    ('宁乡',112.56,28.28,4.5,28.9,'宁乡市政府自然地理'),
    ('平江',113.58,28.70,4.9,28.6,'平江县政府'),
    ('岳阳',113.13,29.36,4.5,29.1,'岳阳市政府2026月均表'),
    ('华容',112.57,29.53,4.3,29.6,'岳阳市政府2026月均表'),
    ('湘阴',112.88,28.68,4.5,29.1,'岳阳市政府2026月均表'),
    ('临湘',113.45,29.47,3.9,28.9,'岳阳市政府2026月均表'),
    ('汨罗',113.08,28.81,4.4,28.9,'岳阳市政府2026月均表'),
    ('南岳高山站',112.6946,27.2940,0.4,21.4,'中国天气网/南岳高山站1265m'),
]
# station elevation overrides where the 6-arcsec grid differs from the real station
ELEV_OVERRIDE = {'南岳高山站': 1265.0}

# County seats / large towns with hospitals and markets (approximate 0.01 deg)
TOWNS = [
    # 广西百色
    ('百色',106.62,23.90),('田阳',106.92,23.73),('田东',107.13,23.62),('平果',107.58,23.33),
    ('德保',106.62,23.33),('靖西',106.42,23.13),('那坡',105.83,23.13),('凌云',106.75,24.35),
    ('乐业',106.55,24.78),('田林',106.20,24.30),('隆林',105.33,24.78),('西林',105.10,24.50),
    ('坡洪镇',106.75,23.48),('渠洋镇',106.30,23.28),
    # 贵州黔西南
    ('兴义',104.90,25.09),('兴仁',105.19,25.44),('安龙',105.47,25.12),('贞丰',105.65,25.39),
    ('册亨',105.81,24.99),('望谟',106.19,25.01),('晴隆',105.23,25.84),('普安',105.27,26.09),
    # 云南文山/曲靖
    ('文山',104.24,23.37),('砚山',104.33,23.61),('丘北',104.18,24.17),('广南',105.47,23.62),
    ('富宁',105.63,23.63),('麻栗坡',104.70,23.12),('马关',104.69,23.02),('西畴',104.68,23.43),
    ('罗平',104.35,25.09),('师宗',103.79,25.07),('陆良',103.67,25.03),('曲靖',103.80,25.49),
    # 湖南怀化/湘西
    ('怀化',109.98,27.55),('芷江',109.69,27.45),('麻阳',109.80,27.86),('新晃',109.18,27.36),
    ('洪江',110.00,27.12),('会同',109.84,26.87),('靖州',109.68,26.59),('通道',109.78,26.16),
    ('溆浦',110.55,27.91),('辰溪',110.17,27.96),('沅陵',110.39,28.45),('泸溪',110.32,28.30),
    ('凤凰',109.60,27.95),('吉首',109.74,28.31),('花垣',109.54,28.65),('保靖',109.65,28.74),
    ('永顺',109.85,28.99),('龙山',109.45,29.45),('古丈',109.95,28.80),
    # 湖南张家界/常德/益阳
    ('张家界',110.48,29.12),('桑植',110.17,29.40),('慈利',111.14,29.47),('武陵源',110.54,29.35),
    ('常德',111.70,29.05),('桃源',111.49,28.90),('石门',111.38,29.58),('澧县',111.76,29.63),
    ('临澧',111.63,29.47),('益阳',112.36,28.58),('安化',111.22,28.38),('桃江',112.13,28.53),
    # 湖南娄底/邵阳
    ('娄底',112.17,27.70),('新化',111.31,27.72),('冷水江',111.43,27.69),('双峰',112.19,27.46),
    ('邵阳',111.47,27.24),('武冈',110.63,26.72),('洞口',110.58,27.06),('绥宁',110.05,26.70),
    ('新宁',110.85,26.40),('城步',110.28,26.37),('隆回',110.83,27.12),('邵东',111.47,27.21),
    # 湖南衡阳/株洲/湘潭/长沙/岳阳
    ('衡阳',112.57,26.89),('衡山',112.86,27.23),('衡东',112.96,27.09),('祁东',112.10,26.79),
    ('常宁',112.39,26.42),('耒阳',112.85,26.42),('株洲',113.13,27.83),('炎陵',113.77,26.49),
    ('茶陵',113.54,26.81),('攸县',113.33,27.00),('醴陵',113.50,27.66),('湘潭',112.94,27.83),
    ('湘乡',112.52,27.66),('长沙',112.94,28.23),('宁乡',112.56,28.28),('浏阳',113.64,28.15),
    ('岳阳',113.13,29.36),('平江',113.58,28.70),('湘阴',112.88,28.68),
    # 湖南郴州/永州
    ('郴州',113.01,25.78),('桂阳',112.76,25.73),('宜章',113.00,25.40),('临武',112.60,25.28),
    ('嘉禾',112.38,25.27),('永兴',113.11,26.08),('资兴',113.26,25.96),('汝城',113.69,25.55),
    ('桂东',113.89,25.89),('永州',111.60,26.42),('祁阳',111.84,26.56),('东安',111.27,26.39),
    ('双牌',111.74,26.11),('道县',111.60,25.53),('江永',111.34,25.27),('江华',111.75,25.10),
    ('宁远',111.93,25.46),('新田',112.21,25.95),('蓝山',112.18,25.38),
    # 湘西北/鄂西南县城与大镇
    ('壶瓶山镇',110.7837,29.9351),('东山峰管理区',110.6954,29.9202),
    ('津市',111.88,29.65),('安乡',112.18,29.42),('汉寿',111.97,28.99),
    ('五峰渔洋关',110.84,30.27),('松滋新江口',111.77,30.18),('公安',112.23,30.06),
    ('鹤峰',110.03,29.90),
    # 长株潭及湘阴/汨罗/望城
    ('望城',112.88,28.67),('长沙县星沙',113.08,28.25),('汨罗',113.08,28.81),
    ('韶山',112.53,27.92),('南岳',112.72,27.30),('渌口',113.15,27.72),
    ('加义镇',113.8456,28.6517),('大围山镇',114.0146,28.4542),
]


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def main():
    m = np.load(os.path.join(OUT, 'dem_regional.npy'))
    meta = json.load(open(os.path.join(OUT, 'dem_regional_meta.json'), encoding='utf-8'))
    LON0, LAT_TOP, STEP = meta['lon0'], meta['lat_top'], meta['step']
    NX, NY = meta['nx'], meta['ny']
    valid = m != meta['nodata']
    elev = np.where(valid, m, -32768).astype(np.int32)
    elev = np.where((elev > 9000) | (elev < -450), -32768, elev)
    valid = elev != -32768
    print('loaded', NX, 'x', NY, 'valid', int(valid.sum()))

    lons = LON0 + (np.arange(NX) + 0.5) * STEP
    lats = LAT_TOP - (np.arange(NY) + 0.5) * STEP
    lon_g = lons[None, :]
    lat_g = lats[:, None]
    dx = 111320.0 * math.cos(math.radians(26.0)) * STEP
    dy = 110570.0 * STEP
    print('cell size %.1f x %.1f m' % (dx, dy))

    # two connected coverage clusters
    nlab, labels = cv2.connectedComponents(valid.astype(np.uint8), connectivity=4)
    sizes = np.bincount(labels.ravel())
    big = [i for i in range(1, nlab) if sizes[i] > 100000]
    print('clusters', [(i, int(sizes[i])) for i in big])
    cluster = np.zeros((NY, NX), np.uint8)
    for idx, lab in enumerate(big):
        ys, xs = np.where(labels == lab)
        clon = float(lons[xs].mean())
        cluster[labels == lab] = 1 if clon < 108.3 else 2   # 1=滇黔桂, 2=湖南

    # fill nodata for terrain derivatives
    med = float(np.median(elev[valid]))
    filled = np.where(valid, elev, med).astype(np.float32)
    filled = cv2.GaussianBlur(filled, (5, 5), 0)
    gy, gx = np.gradient(filled, dy, dx)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    aspect = (np.degrees(np.arctan2(-gx, gy)) + 360) % 360

    k15 = np.ones((15, 15), np.uint8)
    relief = cv2.dilate(filled, k15) - cv2.erode(filled, k15)
    k31 = np.ones((31, 31), np.uint8)
    valley = cv2.erode(filled, k31)
    rel_above_valley = filled - valley
    # north barrier: max elevation 3-8 km to the north (rows 16..48 north, cols +-18)
    kn = np.ones((49, 37), np.uint8)
    kn[16:, :] = 0
    north_max = cv2.dilate(filled, kn)
    north_barrier = north_max - filled

    def sample_elev(lon, lat):
        j = int(round((lon - LON0) / STEP))
        i = int(round((LAT_TOP - lat) / STEP))
        for r in range(0, 6):
            for di in range(-r, r + 1):
                for dj in range(-r, r + 1):
                    ii, jj = i + di, j + dj
                    if 0 <= ii < NY and 0 <= jj < NX and valid[ii, jj]:
                        return float(elev[ii, jj])
        return np.nan

    # climate model per cluster: fixed physical lapse rates + latitude term + IDW residuals
    st_by_cl = {1: [], 2: []}
    for name, lon, lat, t1, t7, src in STATIONS:
        h = ELEV_OVERRIDE.get(name)
        if h is None:
            h = sample_elev(lon, lat)
        cl = 1 if lon < 108.3 else 2
        if np.isnan(h):
            print('station outside DEM', name, lon, lat)
            continue
        st_by_cl[cl].append((name, lon, lat, t1, t7, h, src))
    t1 = np.zeros((NY, NX), np.float32)
    t7 = np.zeros((NY, NX), np.float32)
    for cl, sts in st_by_cl.items():
        mask = cluster == cl
        ys, xs = np.where(mask)
        i0, i1, j0, j1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
        submask = mask[i0:i1, j0:j1]
        yy, xx = np.mgrid[i0:i1, j0:j1].astype(np.float32)
        lat0 = float(np.mean([s[2] for s in sts]))
        href = 500.0 if cl == 1 else 250.0
        # Hunan stations are all low-elevation; fix physical lapse rates to avoid
        # an under-fit lapse from collinearity, and fit intercept + latitude only.
        # Hunan lapse calibrated against Nanyue high-mountain station (1265 m)
        # vs Hengyang lowland: T1 -0.36/100m, T7 -0.70/100m; use slightly
        # conservative values so ridges are not over-cooled.
        lapse1 = -0.30 if cl == 1 else -0.38
        lapse7 = -0.50 if cl == 1 else -0.62
        if cl == 1:
            X = np.array([[1.0, s[2] - lat0, (s[5] - href) / 100.0] for s in sts])
        else:
            X = np.array([[1.0, s[2] - lat0] for s in sts])
        wsum = np.zeros((i1 - i0, j1 - j0), np.float32)
        rsum1 = np.zeros_like(wsum)
        rsum7 = np.zeros_like(wsum)
        coefs = {}
        for k, tidx in [(0, 3), (1, 4)]:
            y = np.array([s[tidx] for s in sts])
            coef, *_ = np.linalg.lstsq(X, y, rcond=None)
            coefs[k] = coef
            print('cluster %d T%d fit: base=%.2f lat=%.2f/deg (n=%d)' % (
                cl, 1 if k == 0 else 7, coef[0], coef[1], len(sts)))
        for name, lon, lat, s1, s7, h, src in sts:
            j = (lon - LON0) / STEP - 0.5
            i = (LAT_TOP - lat) / STEP - 0.5
            d2 = ((xx - j) * dx) ** 2 + ((yy - i) * dy) ** 2
            w = (1.0 / (d2 + 12000.0 ** 2)).astype(np.float32)
            wsum += w
            c1, c7 = coefs[0], coefs[1]
            p1 = c1[0] + c1[1] * (lat - lat0) + lapse1 * (h - href) / 100.0
            p7 = c7[0] + c7[1] * (lat - lat0) + lapse7 * (h - href) / 100.0
            rsum1 += w * (s1 - p1)
            rsum7 += w * (s7 - p7)
            print('  st %-8s h=%5.0f T1 obs=%4.1f fit=%4.1f res=%+.1f | T7 obs=%4.1f fit=%4.1f res=%+.1f' % (
                name, h, s1, p1, s1 - p1, s7, p7, s7 - p7))
        c1, c7 = coefs[0], coefs[1]
        sub_lat = lat_g[i0:i1, :]
        sub_filled = filled[i0:i1, j0:j1]
        out1 = c1[0] + c1[1] * (sub_lat - lat0) + lapse1 * (sub_filled - href) / 100.0 + rsum1 / np.maximum(wsum, 1e-12)
        out7 = c7[0] + c7[1] * (sub_lat - lat0) + lapse7 * (sub_filled - href) / 100.0 + rsum7 / np.maximum(wsum, 1e-12)
        t1[i0:i1, j0:j1] = np.where(submask, out1, t1[i0:i1, j0:j1])
        t7[i0:i1, j0:j1] = np.where(submask, out7, t7[i0:i1, j0:j1])

    # distance to nearest town
    town_dist = np.full((NY, NX), 1e9, np.float32)
    rad = 30000.0
    for name, lon, lat in TOWNS:
        j = (lon - LON0) / STEP - 0.5
        i = (LAT_TOP - lat) / STEP - 0.5
        j0, j1 = max(0, int(j - rad / dx)), min(NX, int(j + rad / dx) + 2)
        i0, i1 = max(0, int(i - rad / dy)), min(NY, int(i + rad / dy) + 2)
        d = np.hypot((np.arange(j0, j1, dtype=np.float32)[None, :] - j) * dx,
                     (np.arange(i0, i1, dtype=np.float32)[:, None] - i) * dy)
        np.minimum(town_dist[i0:i1, j0:j1], d, out=town_dist[i0:i1, j0:j1])

    s_warm = smoothstep(6.0, 10.5, t1)
    s_cool = 1.0 - smoothstep(24.0, 28.5, t7)
    s_slope = smoothstep(1.0, 4.0, slope) * (1.0 - smoothstep(14.0, 25.0, slope))
    s_sunny = 0.5 + 0.5 * (1.0 - np.minimum(180, np.abs(((aspect - 180 + 180) % 360) - 180)) / 180.0)
    s_shield = smoothstep(50, 300, north_barrier)
    s_valley = smoothstep(10, 80, rel_above_valley) * (1.0 - smoothstep(350, 700, rel_above_valley))
    s_relief = 1.0 - smoothstep(200, 600, relief)
    s_access = 1.0 - smoothstep(12000, 22000, town_dist)
    score = (0.28 * s_warm + 0.28 * s_cool + 0.14 * s_slope + 0.08 * s_sunny
             + 0.08 * s_shield + 0.06 * s_valley + 0.04 * s_relief) * (0.25 + 0.75 * s_access)
    score = np.where(valid, score, 0)

    def make_rec(iy, ix, sc, area=''):
        lon = float(lons[ix]); lat = float(lats[iy])
        ti = int(np.argmin([math.hypot((lon - t[1]) * dx / STEP, (lat - t[2]) * dy / STEP) for t in TOWNS]))
        tname, _, _ = TOWNS[ti]
        td = float(min(math.hypot((lon - t[1]) * dx / STEP, (lat - t[2]) * dy / STEP) for t in TOWNS))
        reg = '滇黔桂' if cluster[iy, ix] == 1 else '湖南'
        cat = '冬暖夏凉兼得' if (t1[iy, ix] >= 8.0 and t7[iy, ix] <= 25.5) else ('夏凉优先' if t7[iy, ix] <= 25.5 else '冬暖优先')
        return dict(area=area, lon=round(lon, 5), lat=round(lat, 5), region=reg, category=cat,
                    elev=int(elev[iy, ix]), slope=round(float(slope[iy, ix]), 1),
                    aspect=int(round(float(aspect[iy, ix]))),
                    T1=round(float(t1[iy, ix]), 1), T7=round(float(t7[iy, ix]), 1),
                    relief=int(round(float(relief[iy, ix]))),
                    barrier=int(round(float(north_barrier[iy, ix]))),
                    town=tname, town_km=round(td / 1000, 1), score=round(sc, 3))

    def extract(work, count, radius_px, area='', min_score=0.35):
        out = []
        for _ in range(count):
            iy, ix = np.unravel_index(np.argmax(work), work.shape)
            sc = float(work[iy, ix])
            if sc < min_score:
                break
            out.append(make_rec(iy, ix, sc, area))
            cv2.circle(work, (ix, iy), radius_px, 0, -1)
        return out

    # 主榜：滇黔桂（真正冬暖夏凉兼得）+ 湖南（相对最优，冬季仍偏冷）
    mask_sw = valid & (cluster == 1) & (town_dist <= 18000) & (slope <= 18) & (t1 >= 7.0) & (t7 <= 26.5)
    mask_hn = valid & (cluster == 2) & (town_dist <= 18000) & (slope <= 18) & (t1 >= 3.5) & (t7 <= 26.0)
    cand = extract(np.where(mask_sw, score, 0).copy(), 30, 24) + \
           extract(np.where(mask_hn, score, 0).copy(), 10, 36)
    cand.sort(key=lambda c: -c['score'])
    for i, c in enumerate(cand, 1):
        c['rank'] = i

    with open(os.path.join(OUT, 'regional_candidates.csv'), 'w', encoding='utf-8-sig') as f:
        f.write('rank,region,category,lon,lat,elev_m,slope_deg,aspect_deg,T1_C,T7_C,relief_m,north_barrier_m,nearest_town,town_straight_km,score\n')
        for c in cand:
            f.write('%d,%s,%s,%.5f,%.5f,%d,%.1f,%d,%.1f,%.1f,%d,%d,%s,%.1f,%.3f\n' % (
                c['rank'], c['region'], c['category'], c['lon'], c['lat'], c['elev'], c['slope'], c['aspect'],
                c['T1'], c['T7'], c['relief'], c['barrier'], c['town'], c['town_km'], c['score']))
    with open(os.path.join(OUT, 'regional_candidates.geojson'), 'w', encoding='utf-8') as f:
        json.dump({'type': 'FeatureCollection', 'features': [
            {'type': 'Feature', 'geometry': {'type': 'Point', 'coordinates': [c['lon'], c['lat']]},
             'properties': c} for c in cand]}, f, ensure_ascii=False, indent=1)

    # area representatives: best 3 per sub-region
    AREAS = [
        ('滇东南·靖西德保那坡', 105.5, 107.0, 23.0, 23.65),
        ('滇东南·麻栗坡马关西畴', 104.3, 105.05, 22.9, 23.6),
        ('滇东南·广南富宁丘北', 104.0, 106.0, 23.5, 24.5),
        ('黔西南·兴义安龙兴仁', 104.5, 105.9, 24.8, 25.7),
        ('湘西南·雪峰山', 109.3, 110.7, 25.9, 27.1),
        ('湘南·南岭', 111.0, 113.8, 24.9, 26.2),
        ('湘西·武陵山', 109.0, 111.2, 27.5, 29.8),
    ]
    area_best = []
    j_all = np.arange(NX)[None, :]
    i_all = np.arange(NY)[:, None]
    for aname, lo0, lo1, la0, la1 in AREAS:
        box = valid & (lon_g >= lo0) & (lon_g <= lo1) & (lat_g >= la0) & (lat_g <= la1) \
              & (town_dist <= 18000) & (slope <= 18)
        area_best.extend(extract(np.where(box, score, 0).copy(), 3, 24, aname))
    with open(os.path.join(OUT, 'regional_area_best.csv'), 'w', encoding='utf-8-sig') as f:
        f.write('area,region,category,lon,lat,elev_m,slope_deg,aspect_deg,T1_C,T7_C,relief_m,north_barrier_m,nearest_town,town_straight_km,score\n')
        for c in area_best:
            f.write('%s,%s,%s,%.5f,%.5f,%d,%.1f,%d,%.1f,%.1f,%d,%d,%s,%.1f,%.3f\n' % (
                c['area'], c['region'], c['category'], c['lon'], c['lat'], c['elev'], c['slope'], c['aspect'],
                c['T1'], c['T7'], c['relief'], c['barrier'], c['town'], c['town_km'], c['score']))
    print('--- area best ---')
    for c in area_best:
        print('%-16s %.4f,%.4f elev=%4d T1=%4.1f T7=%4.1f %s %4.1fkm score=%.3f' % (
            c['area'], c['lon'], c['lat'], c['elev'], c['T1'], c['T7'], c['town'], c['town_km'], c['score']))

    # ===== 两个 150 km 圆域专项筛查（石门县城、长沙岳麓区） =====
    CIRCLES = [
        ('石门县城150km', 111.38, 29.58, 'shimen_150km'),
        ('长沙岳麓区150km', 112.93, 28.23, 'yuelu_150km'),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(15, 12), dpi=120)
    for row, (cname, clon, clat, slug) in enumerate(CIRCLES):
        dist = np.hypot((lon_g - clon) * 111320.0 * math.cos(math.radians(clat)),
                        (lat_g - clat) * 110570.0)
        inside = dist <= 150000
        base = valid & inside
        n_strict = int((base & (t1 >= 8.0) & (t7 <= 25.5)).sum())
        n_mild = int((base & (t1 >= 6.0) & (t7 <= 26.0)).sum())
        n_cool = int((base & (t7 <= 25.5)).sum())
        elig = base & (town_dist <= 18000) & (slope <= 18) & (t1 >= 2.5) & (t7 <= 27.0)
        cs = extract(np.where(elig, score, 0).copy(), 20, 22, cname, min_score=0.20)
        # Hunan-local compromise: winter and summer weighted equally within the
        # local 2.5-5.5C / 24-29C range, so mid-slope "half-cool" sites surface.
        s_warm_hn = smoothstep(2.2, 5.2, t1)
        s_cool_hn = 1.0 - smoothstep(24.5, 29.0, t7)
        score_hn = (0.30 * s_warm_hn + 0.30 * s_cool_hn + 0.14 * s_slope + 0.08 * s_sunny
                    + 0.08 * s_shield + 0.06 * s_valley + 0.04 * s_relief) * (0.25 + 0.75 * s_access)
        score_hn = np.where(valid, score_hn, 0)
        elig_c = base & (town_dist <= 18000) & (slope <= 15) & (t1 >= 3.0) & (t7 <= 27.5)
        comp = extract(np.where(elig_c, score_hn, 0).copy(), 10, 26, cname, min_score=0.20)
        for i, c in enumerate(comp, 1):
            c['rank'] = i
            c['circle'] = cname
            c['category'] = '折中最佳'
        with open(os.path.join(OUT, slug + '_compromise.csv'), 'w', encoding='utf-8-sig') as f:
            f.write('rank,circle,category,lon,lat,elev_m,slope_deg,aspect_deg,T1_C,T7_C,relief_m,north_barrier_m,nearest_town,town_straight_km,score\n')
            for c in comp:
                f.write('%d,%s,%s,%.5f,%.5f,%d,%.1f,%d,%.1f,%.1f,%d,%d,%s,%.1f,%.3f\n' % (
                    c['rank'], c['circle'], c['category'], c['lon'], c['lat'], c['elev'], c['slope'],
                    c['aspect'], c['T1'], c['T7'], c['relief'], c['barrier'], c['town'], c['town_km'], c['score']))
        for i, c in enumerate(cs, 1):
            c['rank'] = i
            c['circle'] = cname
            if c['T1'] >= 8.0 and c['T7'] <= 25.5:
                c['category'] = '冬暖夏凉兼得'
            elif c['T7'] <= 25.5:
                c['category'] = '夏凉优先'
            elif c['T1'] >= 5.5 and c['T7'] <= 26.2:
                c['category'] = '折中最佳'
            else:
                c['category'] = '冬暖优先'
        with open(os.path.join(OUT, slug + '_candidates.csv'), 'w', encoding='utf-8-sig') as f:
            f.write('rank,circle,category,lon,lat,elev_m,slope_deg,aspect_deg,T1_C,T7_C,relief_m,north_barrier_m,nearest_town,town_straight_km,score\n')
            for c in cs:
                f.write('%d,%s,%s,%.5f,%.5f,%d,%.1f,%d,%.1f,%.1f,%d,%d,%s,%.1f,%.3f\n' % (
                    c['rank'], c['circle'], c['category'], c['lon'], c['lat'], c['elev'], c['slope'],
                    c['aspect'], c['T1'], c['T7'], c['relief'], c['barrier'], c['town'], c['town_km'], c['score']))
        with open(os.path.join(OUT, slug + '_candidates.geojson'), 'w', encoding='utf-8') as f:
            json.dump({'type': 'FeatureCollection', 'features': [
                {'type': 'Feature', 'geometry': {'type': 'Point', 'coordinates': [c['lon'], c['lat']]},
                 'properties': c} for c in cs]}, f, ensure_ascii=False, indent=1)
        print('--- %s: valid=%d strict_mild=%d mild=%d cool_summer=%d eligible=%d -> %d candidates' % (
            cname, int(base.sum()), n_strict, n_mild, n_cool, int(elig.sum()), len(cs)))
        print('  >> 折中 Top5:')
        for c in comp[:5]:
            print('  %2d %-7s %.4f,%.4f elev=%4d T1=%4.1f T7=%4.1f %s %4.1fkm score=%.3f' % (
                c['rank'], c['category'], c['lon'], c['lat'], c['elev'], c['T1'], c['T7'],
                c['town'], c['town_km'], c['score']))
        ext = [clon - 1.7, clon + 1.7, clat - 1.5, clat + 1.5]
        for col, field, title, vmin, vmax, cmap in [
            (0, score, cname + ' 综合适宜性', 0, 0.8, 'YlGnBu'),
            (1, t7, cname + ' 估算7月均温 (°C)', 21, 30, 'RdYlBu_r')]:
            ax = axes[row, col]
            v = np.where(base, field, np.nan)[::3, ::3]
            im = ax.imshow(v, extent=[LON0, LON0 + NX * STEP, LAT_TOP - NY * STEP, LAT_TOP],
                           cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
            ax.contour(np.where(valid, elev, np.nan)[::3, ::3], levels=[500, 1000, 1500],
                       extent=[LON0, LON0 + NX * STEP, LAT_TOP - NY * STEP, LAT_TOP],
                       colors='k', linewidths=0.35, alpha=0.45)
            for tname, tlon, tlat in TOWNS:
                if ext[0] <= tlon <= ext[1] and ext[2] <= tlat <= ext[3]:
                    ax.plot(tlon, tlat, 'ks', ms=2.5)
                    ax.text(tlon, tlat, ' ' + tname, color='#222', fontsize=6)
            for j, c in enumerate(comp[:8], 1):
                ax.plot(c['lon'], c['lat'], 'o', ms=7, mfc='#f59e0b', mec='#78350f', mew=0.8, zorder=5)
                ax.text(c['lon'], c['lat'], ' C%d' % j, color='#92400e', fontsize=7, fontweight='bold')
            for i, c in enumerate(cs[:10], 1):
                ax.plot(c['lon'], c['lat'], 'r*', ms=9, mec='white', mew=0.6, zorder=6)
                ax.text(c['lon'], c['lat'], ' %d' % i, color='#b91c1c', fontsize=8, fontweight='bold')
            ax.plot(clon, clat, 'w^', ms=9, mec='#2563eb', mew=1.2, zorder=7)
            ax.set_title(title, fontsize=11)
            plt.colorbar(im, ax=ax, shrink=0.82)
    fig.suptitle('红色★=夏凉优先Top10   橙色●=折中最佳Top8   黑■=县城/集镇   白▲=中心点', fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    plt.savefig(os.path.join(OUT, 'hunan_two_circles.png'))
    print('saved hunan_two_circles.png')

    print('candidates', len(cand))
    for i, c in enumerate(cand, 1):
        print('%2d %-4s %-7s %.4f,%.4f elev=%4d T1=%4.1f T7=%4.1f %s %4.1fkm score=%.3f' % (
            i, c['region'], c['category'], c['lon'], c['lat'], c['elev'], c['T1'], c['T7'],
            c['town'], c['town_km'], c['score']))

    # save diagnostic grids for map rendering
    np.savez_compressed(os.path.join(OUT, 'regional_layers.npz'),
                        t1=t1.astype(np.float16), t7=t7.astype(np.float16),
                        score=score.astype(np.float16), slope=slope.astype(np.float16),
                        valid=valid.astype(np.uint8), cluster=cluster)

    # overview figure
    step = 4
    fig, axes = plt.subplots(1, 2, figsize=(16, 9), dpi=120)
    for ax, field, title, vmin, vmax, cmap in zip(
        axes, [t7, score], ['Estimated July mean T (C)', 'Suitability score'],
        [20, 0], [29, 1], ['RdYlBu_r', 'YlGnBu']):
        v = np.where(valid & (town_dist <= 25000), field, np.nan)[::step, ::step]
        ext = [LON0, LON0 + NX * STEP, LAT_TOP - NY * STEP, LAT_TOP]
        im = ax.imshow(v, extent=ext, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.contour(np.where(valid, elev, np.nan)[::step, ::step], levels=[500, 1000, 1500, 2000],
                   extent=ext, colors='k', linewidths=0.3, alpha=0.4)
        for name, lon, lat in TOWNS:
            if LON0 <= lon <= LON0 + NX * STEP and LAT_TOP - NY * STEP <= lat <= LAT_TOP:
                ax.plot(lon, lat, 'ks', ms=2)
        for i, c in enumerate(cand[:30], 1):
            ax.plot(c['lon'], c['lat'], 'r*', ms=7, mec='white', mew=0.5)
            ax.text(c['lon'], c['lat'], ' %d' % i, color='red', fontsize=7, fontweight='bold')
        ax.set_title(title)
        ax.set_xlabel('Longitude'); ax.set_ylabel('Latitude')
        plt.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, 'regional_overview.png'))
    print('saved regional_overview.png')


if __name__ == '__main__':
    main()
