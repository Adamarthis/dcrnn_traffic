"""Метрики, наївний базовий метод і блоковий бутстреп за днями (numpy, без torch)."""
from __future__ import annotations
import numpy as np
import pandas as pd


def naive_forecast(last_kmh: np.ndarray, n_horizons: int) -> np.ndarray:
    """Прогноз = остання доступна на момент прогнозу швидкість на всіх горизонтах. (B,N)->(B,H,N)"""
    return np.repeat(last_kmh[:, None, :], n_horizons, axis=1)


def pair_mask(ymask: np.ndarray, last_ok: np.ndarray) -> np.ndarray:
    """Спільна множина пар «сегмент — момент прогнозу»: є факт І є остання вимірка. (B,H,N)"""
    return ymask & last_ok[:, None, :]


def mae(pred, true, mask):
    """MAE по кожному горизонту (вісь 1). Усереднення за B та N лише по масці."""
    out = []
    for h in range(pred.shape[1]):
        m = mask[:, h]
        out.append(np.abs(pred[:, h][m] - true[:, h][m]).mean())
    return np.array(out)


def rmse(pred, true, mask):
    out = []
    for h in range(pred.shape[1]):
        m = mask[:, h]
        out.append(np.sqrt(np.square(pred[:, h][m] - true[:, h][m]).mean()))
    return np.array(out)


def day_sums(pred, true, mask, day_ids, n_days):
    """Суми |e|, e^2 та кількості за (горизонт, день). Повертає sae, sse, n форми (H, D)."""
    B, H, N = pred.shape
    err = (pred - true)
    sae = np.zeros((H, n_days))
    sse = np.zeros((H, n_days))
    cnt = np.zeros((H, n_days))
    for h in range(H):
        m = mask[:, h]
        e = np.where(m, err[:, h], 0.0)
        a = np.abs(e).sum(axis=1)
        s = np.square(e).sum(axis=1)
        c = m.sum(axis=1)
        np.add.at(sae[h], day_ids, a)
        np.add.at(sse[h], day_ids, s)
        np.add.at(cnt[h], day_ids, c)
    return sae, sse, cnt


def day_ids_from_timestamps(ts, t_idx):
    """Ідентифікатор календарного дня для моменту прогнозу."""
    d = pd.DatetimeIndex(ts)[t_idx].normalize()
    codes, uniques = pd.factorize(d)
    return codes, len(uniques)


def bootstrap_diff(naive_sums, model_sums, reps=2000, seed=12345, alpha=0.05):
    """Блоковий бутстреп за днями для різниці (naive - model).

    naive_sums: (sae, sse, cnt) для наївного методу, форма (H, D).
    model_sums: (sae, sse, cnt), форма (S, H, D) — S запусків (зерен); метрика моделі усереднюється за S.
    Повертає dict: mae_diff, rmse_diff — масиви (H, 3): оцінка, нижня, верхня межі ДІ.
    """
    sae_n, sse_n, cnt = naive_sums
    sae_m, sse_m, _ = model_sums
    H, D = cnt.shape
    rng = np.random.default_rng(seed)
    w = rng.multinomial(D, np.full(D, 1.0 / D), size=reps).astype(np.float64)   # (R, D)

    def metrics(sae, sse, weights):
        n = weights @ cnt.T                                                      # (R, H)
        mae_ = (weights @ sae.T) / n
        rmse_ = np.sqrt((weights @ sse.T) / n)
        return mae_, rmse_

    ones = np.ones((1, D))
    mae_n_pt, rmse_n_pt = metrics(sae_n, sse_n, ones)
    mae_n, rmse_n = metrics(sae_n, sse_n, w)
    S = sae_m.shape[0]
    mae_m_pt = np.mean([metrics(sae_m[s], sse_m[s], ones)[0] for s in range(S)], axis=0)
    rmse_m_pt = np.mean([metrics(sae_m[s], sse_m[s], ones)[1] for s in range(S)], axis=0)
    mae_m = np.mean([metrics(sae_m[s], sse_m[s], w)[0] for s in range(S)], axis=0)
    rmse_m = np.mean([metrics(sae_m[s], sse_m[s], w)[1] for s in range(S)], axis=0)

    def summarize(point, boots):
        lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2], axis=0)
        return np.stack([point, lo, hi], axis=1)

    return dict(
        mae_diff=summarize(mae_n_pt[0] - mae_m_pt[0], mae_n - mae_m),
        rmse_diff=summarize(rmse_n_pt[0] - rmse_m_pt[0], rmse_n - rmse_m),
        mae_naive=mae_n_pt[0], mae_model=mae_m_pt[0],
        rmse_naive=rmse_n_pt[0], rmse_model=rmse_m_pt[0], n=cnt.sum(axis=1),
    )


def peak_mask(ts, t_idx, peak_hours=((7, 10), (16, 19))):
    """Булева маска (B,): будні + година моменту прогнозу у пікових інтервалах [h0, h1)."""
    t = pd.DatetimeIndex(ts)[t_idx]
    wk = t.day_of_week < 5
    h = t.hour
    inpk = np.zeros(len(t_idx), dtype=bool)
    for h0, h1 in peak_hours:
        inpk |= (h >= h0) & (h < h1)
    return np.asarray(wk & inpk)


def ha_table(speed_kmh, timestamps, train_range, step_minutes=5):
    """Історичне середнє: середня спостережена швидкість у навчальному діапазоні за (день тижня, слот доби).
    Повертає (table[n_slots, N], slot_of_each_timestep[T]). Слоти без даних заповнюються середнім вузла."""
    ts = pd.DatetimeIndex(timestamps)
    per_day = 24 * 60 // step_minutes
    slot = (ts.day_of_week.values * per_day + (ts.hour.values * 60 + ts.minute.values) // step_minutes).astype(int)
    lo, hi = train_range
    n_slots = 7 * per_day
    N = speed_kmh.shape[1]
    tab = np.full((n_slots, N), np.nan)
    sub = speed_kmh[lo:hi]; sl = slot[lo:hi]
    for s in np.unique(sl):
        tab[s] = np.nanmean(np.where(np.isnan(sub[sl == s]), np.nan, sub[sl == s]), axis=0) if (~np.isnan(sub[sl == s])).any() else np.nan
    node_mean = np.nanmean(sub, axis=0)
    tab = np.where(np.isnan(tab), node_mean[None, :], tab)
    return tab, slot


def ha_forecast(table, slot, t_idx, h_steps):
    """Прогноз HA для моментів t_idx і горизонтів h_steps. Повертає (B, H, N)."""
    ti = np.asarray(t_idx)[:, None] + np.asarray(h_steps)[None, :]
    return table[slot[ti]]
