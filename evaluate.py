"""Оцінювання на тесті: DCRNN (усі зерна) vs наївний метод. Результати -> results/*.csv, results/paste_ready.txt"""
from __future__ import annotations
import argparse, glob, os
import numpy as np, pandas as pd, yaml, torch

from src.data import load_speed_table, chronological_split, window_starts, Windows
from src.graph import load_adj_pkl, diffusion_supports
from src.model import DCRNN
from src.metrics import (naive_forecast, pair_mask, day_sums, day_ids_from_timestamps,
                         bootstrap_diff, peak_mask, mae, rmse, ha_table, ha_forecast)


@torch.no_grad()
def predict(model, W, t_idx, dev, bs=256):
    model.eval(); out = []
    for i in range(0, len(t_idx), bs):
        x = torch.as_tensor(W.batch(t_idx[i:i + bs])["X"]).to(dev)
        out.append((model(x) * W.std + W.mean).cpu().numpy())
    return np.concatenate(out)                                      # (B, H, N) км/год


def table_for(sel, W, ts, t_idx, preds, naive, true, mask, cfg, label, base_name='last_obs'):
    day_ids, n_days = day_ids_from_timestamps(ts, t_idx[sel])
    m = mask[sel]
    ns = day_sums(naive[sel], true[sel], m, day_ids, n_days)
    ms = [day_sums(p[sel], true[sel], m, day_ids, n_days) for p in preds]
    model_sums = tuple(np.stack([s[k] for s in ms]) for k in range(3))
    r = bootstrap_diff(ns, model_sums, cfg["eval"]["bootstrap_reps"], cfg["eval"]["bootstrap_seed"])
    rows = []
    for h, step in enumerate(cfg["data"]["horizons_steps"]):
        rows.append(dict(subset=label, baseline=base_name, horizon_min=step * cfg["data"]["step_minutes"], n_pairs=int(r["n"][h]),
                         mae_naive=r["mae_naive"][h], mae_dcrnn=r["mae_model"][h],
                         mae_gain=r["mae_diff"][h, 0], mae_gain_lo=r["mae_diff"][h, 1], mae_gain_hi=r["mae_diff"][h, 2],
                         rmse_naive=r["rmse_naive"][h], rmse_dcrnn=r["rmse_model"][h],
                         rmse_gain=r["rmse_diff"][h, 0], rmse_gain_lo=r["rmse_diff"][h, 1], rmse_gain_hi=r["rmse_diff"][h, 2]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml"); ap.add_argument("--runs", default="results/runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--runs-nograph", default="results/runs_nograph", help="результати train.py --no-graph (необов'язково)"); a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8")); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ts, ids, speed = load_speed_table(cfg["data"]["speed_h5"], cfg["data"]["source_units"], cfg["data"]["zero_is_missing"])
    sp = chronological_split(speed.shape[0], tuple(cfg["data"]["split"].values()))
    W = Windows(speed, ts, sp.train, cfg)
    L = cfg["data"]["input_steps"]; H = len(cfg["data"]["horizons_steps"])
    te = window_starts(*sp.test, L, max(cfg["data"]["horizons_steps"]))
    b = W.batch(te)
    true, mask = b["y_kmh"], pair_mask(b["ymask"], b["last_ok"])
    naive = naive_forecast(b["last_kmh"], H)
    _, _, adj = load_adj_pkl(cfg["data"]["adj_pkl"]); sup = diffusion_supports(adj)
    m = cfg["model"]
    preds = []
    for ck in sorted(glob.glob(os.path.join(a.runs, "seed*", "best.pt"))):
        m = cfg["model"]; net = DCRNN(sup, W.in_dim, m["hidden"], m["layers"], m["max_diffusion_step"], H).to(dev)
        net.load_state_dict(torch.load(ck, map_location=dev)["state"]); preds.append(predict(net, W, te, dev))
    assert preds, "не знайдено жодного best.pt"
    all_sel = np.ones(len(te), bool); pk = peak_mask(ts, te, cfg["eval"]["peak_hours"])
    rows = table_for(all_sel, W, ts, te, preds, naive, true, mask, cfg, "all")
    rows += table_for(pk, W, ts, te, preds, naive, true, mask, cfg, "peak")
    rows += table_for(~pk, W, ts, te, preds, naive, true, mask, cfg, "offpeak")
    # --- вторинні порівняння (не входять до основного питання): HA та модель без графа ---
    sec = []
    tab, slot = ha_table(speed, ts, sp.train, cfg["data"]["step_minutes"])
    ha = ha_forecast(tab, slot, te, cfg["data"]["horizons_steps"])
    sec += table_for(all_sel, W, ts, te, preds, ha, true, mask, cfg, "all", "historical_average")
    ng_ckpts = sorted(glob.glob(os.path.join(a.runs_nograph, "seed*", "best.pt")))
    if ng_ckpts:
        ng_preds = []
        for ck in ng_ckpts:
            net = DCRNN([np.eye(adj.shape[0], dtype=np.float32)], W.in_dim, m["hidden"], m["layers"], m["max_diffusion_step"], H).to(dev)
            net.load_state_dict(torch.load(ck, map_location=dev)["state"]); ng_preds.append(predict(net, W, te, dev))
        # обидві моделі — ансамблі за зернами (однакові умови); Δ = помилка(без графа) − помилка(DCRNN)
        sec_ng = table_for(all_sel, W, ts, te, [np.mean(preds, axis=0)], np.mean(ng_preds, axis=0), true, mask, cfg, "all", "no_graph_seedmean")
        sec += sec_ng
    os.makedirs(a.out, exist_ok=True)
    pd.DataFrame(sec).to_csv(os.path.join(a.out, "results_secondary.csv"), index=False)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "results_table.csv"), index=False)
    # розкид за зернами (для контролю стабільності)
    per_seed = [dict(seed=i, **{f"mae_{(s)*cfg['data']['step_minutes']}": v for s, v in zip(cfg['data']['horizons_steps'], mae(p, true, mask))},
                     **{f"rmse_{(s)*cfg['data']['step_minutes']}": v for s, v in zip(cfg['data']['horizons_steps'], rmse(p, true, mask))})
                for i, p in enumerate(preds)]
    pd.DataFrame(per_seed).to_csv(os.path.join(a.out, "per_seed_metrics.csv"), index=False)
    # готові рядки для вставки в таблицю статті
    with open(os.path.join(a.out, "paste_ready.txt"), "w", encoding="utf-8") as f:
        for _, r in df[df.subset == "all"].iterrows():
            f.write(f"{int(r.horizon_min)} хв | N={int(r.n_pairs)} | MAE: {r.mae_naive:.2f} / {r.mae_dcrnn:.2f} / Δ={r.mae_gain:.2f} [{r.mae_gain_lo:.2f}; {r.mae_gain_hi:.2f}]"
                    f" | RMSE: {r.rmse_naive:.2f} / {r.rmse_dcrnn:.2f} / Δ={r.rmse_gain:.2f} [{r.rmse_gain_lo:.2f}; {r.rmse_gain_hi:.2f}]\n")
    print(df.round(3).to_string())


if __name__ == "__main__":
    main()
