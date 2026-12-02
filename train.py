"""Навчання DCRNN: python train.py --config config.yaml [--seed 0]. Вибір моделі — лише за валідацією."""
from __future__ import annotations
import argparse, copy, csv, os, random, time
import numpy as np
import yaml
import torch

from src.data import load_speed_table, chronological_split, window_starts, Windows
from src.graph import load_adj_pkl, diffusion_supports
from src.model import DCRNN, masked_mae, scheduled_sampling_ratio


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(name):
    return torch.device("cuda" if (name == "auto" and torch.cuda.is_available()) else ("cpu" if name == "auto" else name))


def to_t(batch, dev):
    return {k: torch.as_tensor(v).to(dev) for k, v in batch.items() if k in ("X", "y_z", "ymask", "y_kmh")}


@torch.no_grad()
def validate(model, W, t_idx, dev, bs):
    """MAE (км/год) на валідації за наявними цілями, усереднена по горизонтах."""
    model.eval()
    sae, n = 0.0, 0
    for i in range(0, len(t_idx), bs):
        b = to_t(W.batch(t_idx[i:i + bs]), dev)
        pred = model(b["X"]) * W.std + W.mean
        m = b["ymask"]
        sae += (torch.abs(pred - b["y_kmh"]) * m).sum().item(); n += m.sum().item()
    return sae / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default="results/runs")
    ap.add_argument("--no-graph", action="store_true", help="абляція: одиничні опорні матриці (без графа), решта без змін")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    seeds = [a.seed] if a.seed is not None else cfg["train"]["seeds"]
    dev = get_device(cfg["train"]["device"])
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")          # TF32 на Ampere+: швидше, точність достатня
        print(f"device: cuda | {torch.cuda.get_device_name(0)} | torch {torch.__version__} | CUDA {torch.version.cuda}")
    else:
        print(f"device: cpu | torch {torch.__version__} (CUDA недоступна — навчання буде повільним)")

    ts, ids, speed = load_speed_table(cfg["data"]["speed_h5"], cfg["data"]["source_units"], cfg["data"]["zero_is_missing"])
    sp = chronological_split(speed.shape[0], tuple(cfg["data"]["split"].values()))
    W = Windows(speed, ts, sp.train, cfg)
    max_h = max(cfg["data"]["horizons_steps"]); L = cfg["data"]["input_steps"]
    tr_idx = window_starts(*sp.train, L, max_h)
    va_idx = window_starts(*sp.val, L, max_h)
    sensor_ids, _, adj = load_adj_pkl(cfg["data"]["adj_pkl"])
    assert [str(s) for s in sensor_ids] == [str(c) for c in ids], "порядок вузлів у графі ≠ порядку стовпців даних"
    supports = diffusion_supports(adj)
    if a.no_graph:
        supports = [np.eye(adj.shape[0], dtype=np.float32)]

    for seed in seeds:
        set_seed(seed)
        run_dir = os.path.join(a.out, f"seed{seed}"); os.makedirs(run_dir, exist_ok=True)
        yaml.safe_dump(cfg, open(os.path.join(run_dir, "config_used.yaml"), "w", encoding="utf-8"), allow_unicode=True)
        m = cfg["model"]; t = cfg["train"]
        model = DCRNN(supports, W.in_dim, m["hidden"], m["layers"], m["max_diffusion_step"], len(cfg["data"]["horizons_steps"])).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=t["lr"])
        sched = torch.optim.lr_scheduler.MultiStepLR(opt, t["lr_milestones"], t["lr_gamma"])
        best, best_state, bad, step = float("inf"), None, 0, 0
        hist = []
        for ep in range(t["epochs"]):
            model.train(); perm = np.random.permutation(tr_idx); t0 = time.time(); losses = []
            for i in range(0, len(perm), t["batch_size"]):
                b = to_t(W.batch(perm[i:i + t["batch_size"]]), dev)
                ratio = scheduled_sampling_ratio(step, m["cl_decay_steps"])
                pred = model(b["X"], b["y_z"], b["ymask"], ratio)
                loss = masked_mae(pred, b["y_z"], b["ymask"])
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), t["max_grad_norm"])
                opt.step(); step += 1; losses.append(loss.item())
            sched.step()
            val = validate(model, W, va_idx, dev, t["batch_size"])
            hist.append((ep, float(np.mean(losses)), val, time.time() - t0))
            sec = time.time() - t0
            print(f"seed {seed} epoch {ep+1}/{t['epochs']} train_loss(z) {np.mean(losses):.4f} val_MAE {val:.3f} км/год | {sec:.0f} с/епоху, верхня оцінка до кінця ≤ {sec*(t['epochs']-ep-1)/60:.0f} хв")
            if val < best - t.get("min_delta", 1e-4):
                best, bad, best_state = val, 0, copy.deepcopy(model.state_dict())
                torch.save({"state": best_state, "mean": W.mean, "std": W.std, "val_mae": best}, os.path.join(run_dir, "best.pt"))
            else:
                bad += 1
                if bad >= t["patience"]:
                    break
        with open(os.path.join(run_dir, "history.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["epoch", "train_loss_z", "val_mae_kmh", "sec"]); w.writerows(hist)
        print(f"seed {seed}: best val MAE = {best:.3f} км/год")


if __name__ == "__main__":
    main()
