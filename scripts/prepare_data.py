"""Статистика набору даних для Таблиці 1: python scripts/prepare_data.py --config config.yaml"""
import argparse, json, yaml, numpy as np, pandas as pd
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import load_speed_table, chronological_split, window_starts
from src.graph import load_adj_pkl

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config.yaml"); a = ap.parse_args()
cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
ts, ids, v = load_speed_table(cfg["data"]["speed_h5"], cfg["data"]["source_units"], cfg["data"]["zero_is_missing"])
sp = chronological_split(v.shape[0], tuple(cfg["data"]["split"].values()))
_, _, adj = load_adj_pkl(cfg["data"]["adj_pkl"])
L = cfg["data"]["input_steps"]; mh = max(cfg["data"]["horizons_steps"])
out = dict(
    nodes=int(v.shape[1]), directed_links=int((adj > 0).sum()), timestamps=int(v.shape[0]),
    period=[str(ts[0]), str(ts[-1])], step_minutes=cfg["data"]["step_minutes"],
    missing_share_percent=round(float(np.isnan(v).mean() * 100), 2),
    train_mean_speed_kmh=round(float(np.nanmean(v[sp.train[0]:sp.train[1]])), 2), train_std_speed_kmh=round(float(np.nanstd(v[sp.train[0]:sp.train[1]])), 2),
    splits={k: dict(range=[str(ts[lo]), str(ts[hi - 1])], steps=int(hi - lo),
                    samples=int(len(window_starts(lo, hi, L, mh))))
            for k, (lo, hi) in dict(train=sp.train, val=sp.val, test=sp.test).items()},
)
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/data_summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(json.dumps(out, ensure_ascii=False, indent=2))
