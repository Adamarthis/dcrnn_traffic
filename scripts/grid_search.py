"""Мала сітка гіперпараметрів ЛИШЕ за валідацією (Table 2, дія A4).

Запуск:   python scripts/grid_search.py --config config.yaml
Що робить: 12 комбінацій (hidden x K x lr), кожна — один запуск train.py із seed 0.
Результати: results/grid/<run>/seed0/history.csv, results/grid/summary.csv, results/grid/grid_heatmap.png,
            results/grid/best_config.yaml (скопіюйте його в config.yaml).
Тестові дані тут не використовуються.
"""
import argparse, itertools, os, subprocess, sys
import numpy as np, pandas as pd, yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--out", default="results/grid")
ap.add_argument("--hidden", type=int, nargs="+", default=[32, 64])
ap.add_argument("--K", type=int, nargs="+", default=[1, 2, 3])
ap.add_argument("--lr", type=float, nargs="+", default=[0.01, 0.003])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--patience", type=int, default=None, help="ранній останов (епох без покращення); для сітки радимо 5")
ap.add_argument("--min-delta", type=float, default=None, help="мінімальне покращення val MAE (км/год), що скидає лічильник; радимо 0.01")
ap.add_argument("--epochs", type=int, default=None, help="лише для швидкої перевірки; для фінальної сітки не задавайте")
ap.add_argument("--train-script", default="train.py")
ap.add_argument("--dry-run", action="store_true", help="лише показати список запусків")
ap.add_argument("--force", action="store_true", help="перезапустити навіть якщо history.csv уже є")
a = ap.parse_args()

cfg0 = yaml.safe_load(open(a.config, encoding="utf-8"))
combos = list(itertools.product(a.hidden, a.K, a.lr))
print(f"Запусків: {len(combos)}")
rows = []
os.makedirs(a.out, exist_ok=True)
for i, (hid, K, lr) in enumerate(combos, 1):
    name = f"hid{hid}_K{K}_lr{lr}"
    run_dir = os.path.join(a.out, name)
    print(f"[{i}/{len(combos)}] {name}")
    if a.dry_run:
        continue
    hist = os.path.join(run_dir, f"seed{a.seed}", "history.csv")
    if a.force or not os.path.exists(hist):
        cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
        cfg["model"]["hidden"] = hid
        cfg["model"]["max_diffusion_step"] = K
        cfg["train"]["lr"] = lr
        if a.epochs:
            cfg["train"]["epochs"] = a.epochs
        if a.patience:
            cfg["train"]["patience"] = a.patience
        if a.min_delta:
            cfg["train"]["min_delta"] = a.min_delta
        os.makedirs(run_dir, exist_ok=True)
        cfg_path = os.path.join(run_dir, "config_grid.yaml")
        yaml.safe_dump(cfg, open(cfg_path, "w", encoding="utf-8"), allow_unicode=True)
        subprocess.run([sys.executable, a.train_script, "--config", cfg_path, "--seed", str(a.seed), "--out", run_dir], check=True)
    h = pd.read_csv(hist)
    j = int(h["val_mae_kmh"].idxmin())
    rows.append(dict(run=name, hidden=hid, K=K, lr=lr, best_val_mae_kmh=float(h.loc[j, "val_mae_kmh"]),
                     best_epoch=int(h.loc[j, "epoch"]) + 1, epochs_run=len(h)))
if a.dry_run:
    sys.exit(0)

df = pd.DataFrame(rows).sort_values("best_val_mae_kmh").reset_index(drop=True)
df.to_csv(os.path.join(a.out, "summary.csv"), index=False)
print("\n", df.round(4).to_string(index=False))
best = df.iloc[0]
cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
cfg["model"]["hidden"] = int(best.hidden); cfg["model"]["max_diffusion_step"] = int(best.K); cfg["train"]["lr"] = float(best.lr)
yaml.safe_dump(cfg, open(os.path.join(a.out, "best_config.yaml"), "w", encoding="utf-8"), allow_unicode=True)
print(f"\nНайкраща за валідацією: hidden={int(best.hidden)}, K={int(best.K)}, lr={best.lr} (val MAE = {best.best_val_mae_kmh:.3f} km/h)")
print("Збережено results/grid/best_config.yaml — перенесіть ці три значення в config.yaml.")

# --- рисунок: теплові карти hidden x K для кожної швидкості навчання ---
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
lrs = sorted(df.lr.unique(), reverse=True)
vmin, vmax = df.best_val_mae_kmh.min(), df.best_val_mae_kmh.max()
fig, axes = plt.subplots(1, len(lrs), figsize=(4.6 * len(lrs), 3.4), squeeze=False)
for ax_i, (ax, lr) in enumerate(zip(axes[0], lrs)):
    sub = df[df.lr == lr]
    hs, Ks = sorted(sub.hidden.unique()), sorted(sub.K.unique())
    M = np.full((len(hs), len(Ks)), np.nan)
    for r in sub.itertuples():
        M[hs.index(r.hidden), Ks.index(r.K)] = r.best_val_mae_kmh
    im = ax.imshow(M, cmap="viridis_r", vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(Ks))); ax.set_xticklabels([f"K={k}" for k in Ks])
    ax.set_yticks(range(len(hs))); ax.set_yticklabels([f"hidden={h}" for h in hs] if ax_i == 0 else [])
    ax.set_title(f"learning rate = {lr}")
    for i in range(len(hs)):
        for j in range(len(Ks)):
            if not np.isnan(M[i, j]):
                star = " ★" if (hs[i] == best.hidden and Ks[j] == best.K and lr == best.lr) else ""
                ax.text(j, i, f"{M[i, j]:.3f}{star}", ha="center", va="center", color=("black" if M[i, j] < vmin + 0.5 * (vmax - vmin) else "white"), fontsize=9)
fig.colorbar(im, ax=axes[0].tolist(), label="validation MAE, km/h", shrink=0.9)
fig.suptitle("Hyperparameter search (validation only; ★ = selected)", y=1.02)
fig.savefig(os.path.join(a.out, "grid_heatmap.png"), dpi=200, bbox_inches="tight")
print("Рисунок: results/grid/grid_heatmap.png")
