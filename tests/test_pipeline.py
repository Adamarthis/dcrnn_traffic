"""Перевірки без torch на синтетичних даних. Запуск: pytest -q"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, pytest
from src.graph import line_graph_adjacency, gaussian_kernel_adjacency, random_walk_matrix, diffusion_supports
from src.data import chronological_split, window_starts, Windows, age_of_last_obs
from src.metrics import (naive_forecast, pair_mask, mae, rmse, day_sums, day_ids_from_timestamps,
                         bootstrap_diff, peak_mask, ha_table, ha_forecast)

CFG = dict(data=dict(input_steps=12, horizons_steps=[1, 2, 3], ffill_limit_steps=12, max_last_obs_age_steps=12,
                     step_minutes=5, use_time_of_day=True, use_observed_mask=True))


def synth(T=3000, N=8, miss=0.1, seed=0):
    rng = np.random.default_rng(seed)
    x = np.zeros((T, N)); x[0] = 60
    for t in range(1, T):
        x[t] = 60 + 0.9 * (x[t - 1] - 60) + rng.normal(0, 4, N)
    x[rng.random((T, N)) < miss] = np.nan
    ts = pd.date_range("2012-03-01", periods=T, freq="5min")
    return ts, x.astype(np.float32)


def test_line_graph_toy():
    edges = [(0, 1), (1, 2), (2, 1), (1, 3)]
    A = line_graph_adjacency(edges)
    assert A[0, 1] == 1 and A[0, 3] == 1          # 0->1 продовжується на 1->2 та 1->3
    assert A[1, 2] == 0                            # 1->2 і 2->1 — розворот, виключено
    assert A[2, 3] == 1 and A.sum() == 3
    assert line_graph_adjacency(edges, exclude_uturn=False)[1, 2] == 1


def test_gaussian_kernel_and_supports():
    d = np.array([[0, 1, np.inf], [2, 0, 1], [np.inf, 1, 0]], dtype=float)
    W = gaussian_kernel_adjacency(d, 0.1)
    assert W.shape == (3, 3) and (W >= 0).all() and W[0, 2] == 0
    Pf, Pb = diffusion_supports(W)
    for P in (Pf, Pb):
        s = P.sum(axis=1)
        assert np.all((np.abs(s - 1) < 1e-5) | (s == 0))


def test_split_has_no_leakage():
    sp = chronological_split(3000, (0.7, 0.1, 0.2))
    for lo, hi in (sp.train, sp.val, sp.test):
        t = window_starts(lo, hi, 12, 3)
        assert t.min() - 11 >= lo and t.max() + 3 <= hi - 1
    assert sp.train[1] == sp.val[0] and sp.val[1] == sp.test[0]


def test_normalization_uses_train_only_and_input_is_causal():
    ts, x = synth()
    sp = chronological_split(len(x))
    W1 = Windows(x, ts, sp.train, CFG)
    x2 = x.copy(); x2[sp.test[0]:] += 50                      # змінюємо лише тест
    W2 = Windows(x2, ts, sp.train, CFG)
    assert W1.mean == W2.mean and W1.std == W2.std
    t = np.array([2500])   # момент прогнозу всередині тестового діапазону (параметри нормалізації не змінюються)
    x3 = x.copy(); x3[t[0] + 1:] = 999                         # змінюємо все, що ПІСЛЯ моменту прогнозу
    W3 = Windows(x3, ts, sp.train, CFG)
    assert np.allclose(W1.batch(t)["X"], W3.batch(t)["X"])     # вхід не залежить від майбутнього
    assert np.allclose(W1.batch(t)["last_kmh"], W3.batch(t)["last_kmh"])


def test_last_obs_age():
    v = np.array([[1.0], [np.nan], [np.nan], [4.0], [np.nan]])
    a = age_of_last_obs(v)[:, 0]
    assert list(a) == [0, 1, 2, 0, 1]
    v2 = np.array([[np.nan], [1.0]])
    assert np.isinf(age_of_last_obs(v2)[0, 0])


def test_metrics_and_pair_mask():
    ts, x = synth()
    sp = chronological_split(len(x)); W = Windows(x, ts, sp.train, CFG)
    te = window_starts(*sp.test, 12, 3); b = W.batch(te)
    m = pair_mask(b["ymask"], b["last_ok"]); naive = naive_forecast(b["last_kmh"], 3)
    # ручна перевірка MAE на горизонті 5 хв
    sel = m[:, 0]
    manual = np.abs(naive[:, 0][sel] - b["y_kmh"][:, 0][sel]).mean()
    assert np.isclose(mae(naive, b["y_kmh"], m)[0], manual)
    assert (rmse(naive, b["y_kmh"], m) >= mae(naive, b["y_kmh"], m) - 1e-9).all()
    # цілі, яких немає, не потрапляють у маску
    assert not m[~b["ymask"]].any()


def test_bootstrap_detects_improvement_and_null():
    ts, x = synth(T=6000)
    sp = chronological_split(len(x)); W = Windows(x, ts, sp.train, CFG)
    te = window_starts(*sp.test, 12, 3); b = W.batch(te)
    m = pair_mask(b["ymask"], b["last_ok"]); naive = naive_forecast(b["last_kmh"], 3)
    ids, nd = day_ids_from_timestamps(ts, te)
    ns = day_sums(naive, b["y_kmh"], m, ids, nd)
    same = tuple(a[None] for a in ns)
    r0 = bootstrap_diff(ns, same, reps=300)
    assert np.allclose(r0["mae_diff"], 0, atol=1e-9)                    # однакові прогнози -> різниця 0
    better = naive + 0.5 * (b["y_kmh"] - naive)                          # «модель» поблизу істини
    ms = tuple(a[None] for a in day_sums(better, b["y_kmh"], m, ids, nd))
    r1 = bootstrap_diff(ns, ms, reps=300)
    assert (r1["mae_diff"][:, 1] > 0).all()                              # нижня межа ДІ > 0


def test_peak_mask_weekdays_only():
    ts = pd.date_range("2012-03-05", periods=288 * 7, freq="5min")       # понеділок..неділя
    pk = peak_mask(ts, np.arange(len(ts)))
    assert pk[:288].sum() == (3 + 3) * 12                                # 07–10 та 16–19 у понеділок
    assert pk[288 * 5:].sum() == 0                                       # вихідні


def test_historical_average_uses_train_only_and_matches_manual():
    ts, x = synth(T=3000, miss=0.0)
    sp = chronological_split(len(x))
    tab, slot = ha_table(x, ts, sp.train)
    x2 = x.copy(); x2[sp.test[0]:] += 100                         # зміна тесту не впливає на HA
    tab2, _ = ha_table(x2, ts, sp.train)
    assert np.allclose(tab, tab2)
    s0 = slot[sp.train[0]]                                          # ручна перевірка одного слоту
    idx = [i for i in range(*sp.train) if slot[i] == s0]
    assert np.allclose(tab[s0], x[idx].mean(axis=0), atol=1e-4)
    f = ha_forecast(tab, slot, np.array([2500]), [1, 2, 3])
    assert f.shape == (1, 3, x.shape[1]) and np.isfinite(f).all()
