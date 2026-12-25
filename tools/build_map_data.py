"""Generate analysis/livability_data.js from the CSV result tables."""
import csv
import json
import os
import sys

ROOT = r'E:/WorkBuddy/用卫星地图和等高线数据选择宜居地'
OUT = os.path.join(ROOT, 'analysis')
sys.path.insert(0, os.path.join(ROOT, 'tools'))
from analyze_regional import TOWNS


def read_csv(name):
    with open(os.path.join(OUT, name), encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def num(row, key, cast=float):
    return cast(row[key]) if row.get(key) else None


baise = []
for i, r in enumerate(read_csv('baise_candidates.csv'), 1):
    baise.append(dict(rank=i, region='百色100km', category='冬暖夏凉兼得', area='',
                      lon=num(r, 'lon'), lat=num(r, 'lat'), elev=num(r, 'elev_m', int),
                      slope=num(r, 'slope_deg'), aspect=num(r, 'aspect_deg', int),
                      T1=num(r, 'T1_C'), T7=num(r, 'T7_C'), relief=num(r, 'relief_m', int),
                      barrier=num(r, 'north_barrier_m', int), town=r['nearest_town'],
                      town_km=num(r, 'town_straight_km'), score=num(r, 'score')))

regional = []
for r in read_csv('regional_candidates.csv'):
    regional.append(dict(rank=num(r, 'rank', int), region=r['region'], category=r['category'], area='',
                         lon=num(r, 'lon'), lat=num(r, 'lat'), elev=num(r, 'elev_m', int),
                         slope=num(r, 'slope_deg'), aspect=num(r, 'aspect_deg', int),
                         T1=num(r, 'T1_C'), T7=num(r, 'T7_C'), relief=num(r, 'relief_m', int),
                         barrier=num(r, 'north_barrier_m', int), town=r['nearest_town'],
                         town_km=num(r, 'town_straight_km'), score=num(r, 'score')))

area_best = []
for r in read_csv('regional_area_best.csv'):
    area_best.append(dict(area=r['area'], region=r['region'], category=r['category'],
                          lon=num(r, 'lon'), lat=num(r, 'lat'), elev=num(r, 'elev_m', int),
                          slope=num(r, 'slope_deg'), aspect=num(r, 'aspect_deg', int),
                          T1=num(r, 'T1_C'), T7=num(r, 'T7_C'), relief=num(r, 'relief_m', int),
                          barrier=num(r, 'north_barrier_m', int), town=r['nearest_town'],
                          town_km=num(r, 'town_straight_km'), score=num(r, 'score')))

def read_refined(name, region):
    rows = []
    for r in read_csv(name):
        rows.append(dict(rank=num(r, 'rank', int), region=region, category='30m精修台地', area='',
                         lon=num(r, 'lon'), lat=num(r, 'lat'), elev=num(r, 'elev', int),
                         slope=num(r, 'mean_slope_150m'), slope_30m=num(r, 'slope_30m'),
                         channel_dist_m=num(r, 'channel_dist_m', int), seed_type=r['seed_type'],
                         aspect=0, T1=num(r, 'T1_C'), T7=num(r, 'T7_C'),
                         relief=0, barrier=0, town=r['nearest_town'],
                         town_km=num(r, 'town_straight_km'), score=num(r, 'score')))
    return rows


shimen = read_refined('shimen_150km_refined.csv', '石门150km')
yuelu = read_refined('yuelu_150km_refined.csv', '岳麓150km')

local_baise = json.load(open(os.path.join(OUT, 'baise_hillshade.json'), encoding='utf-8'))
local_reg = json.load(open(os.path.join(OUT, 'regional_hillshade.json'), encoding='utf-8'))
local_baise = {k: local_baise[k] for k in ('lon0', 'lat0', 'lon1', 'lat1')}
local_reg = {k: local_reg[k] for k in ('lon0', 'lat0', 'lon1', 'lat1')}

lines = [
    '// Auto-generated from analysis/*.csv by tools/build_map_data.py',
    'const DATA_BAISE = ' + json.dumps(baise, ensure_ascii=False) + ';',
    'const DATA_REGIONAL = ' + json.dumps(regional, ensure_ascii=False) + ';',
    'const DATA_AREA_BEST = ' + json.dumps(area_best, ensure_ascii=False) + ';',
    'const DATA_SHIMEN = ' + json.dumps(shimen, ensure_ascii=False) + ';',
    'const DATA_YUELU = ' + json.dumps(yuelu, ensure_ascii=False) + ';',
    'const TOWNS_BAISE = ' + json.dumps([list(t) for t in TOWNS[:12]], ensure_ascii=False) + ';',
    'const TOWNS_REGIONAL = ' + json.dumps([list(t) for t in TOWNS], ensure_ascii=False) + ';',
    'const LOCAL_BAISE = ' + json.dumps(local_baise) + ';',
    'const LOCAL_REGIONAL = ' + json.dumps(local_reg) + ';',
]
with open(os.path.join(OUT, 'livability_data.js'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines) + '\n')
print('wrote livability_data.js', len(baise), len(regional), len(area_best), len(TOWNS), len(shimen), len(yuelu))
