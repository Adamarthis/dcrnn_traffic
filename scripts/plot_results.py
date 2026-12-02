"""Рис. 5 для статті з results/results_table.csv: python scripts/plot_results.py"""
import argparse, os, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(); ap.add_argument("--csv", default="results/results_table.csv"); ap.add_argument("--out", default="results/fig5_mae_rmse_by_horizon.png")
ap.add_argument("--lang", default="uk", choices=["uk", "en"]); a = ap.parse_args()
EN = a.lang == "en"
U = "km/h" if EN else "км/год"; MIN = "min" if EN else "хв"; LBL = "Last observation" if EN else "Остання вимірка"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
d = pd.read_csv(a.csv); d = d[d.subset == "all"].sort_values("horizon_min")
x = np.arange(len(d)); w = 0.36
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for k, (m, title) in enumerate([("mae", f"MAE, {U}"), ("rmse", f"RMSE, {U}")]):
    ax[k].bar(x - w / 2, d[f"{m}_naive"], w, label=LBL, color="#bfbfbf", edgecolor="black")
    ax[k].bar(x + w / 2, d[f"{m}_dcrnn"], w, label="DCRNN", color="#5b9bd5", edgecolor="black")
    ax[k].set_xticks(x); ax[k].set_xticklabels([f"{int(h)} {MIN}" for h in d.horizon_min]); ax[k].set_title(title); ax[k].grid(axis="y", alpha=.3)
    for i, r in enumerate(d.itertuples()):
        ax[k].text(i - w / 2, getattr(r, f"{m}_naive"), f"{getattr(r, f'{m}_naive'):.2f}", ha="center", va="bottom", fontsize=8)
        ax[k].text(i + w / 2, getattr(r, f"{m}_dcrnn"), f"{getattr(r, f'{m}_dcrnn'):.2f}", ha="center", va="bottom", fontsize=8)
ax[0].legend(frameon=False)
fig.tight_layout(); os.makedirs(os.path.dirname(a.out), exist_ok=True); fig.savefig(a.out, dpi=220)
print("збережено", a.out)
