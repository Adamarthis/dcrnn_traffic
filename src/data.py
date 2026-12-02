"""Підготовка часових рядів швидкості та формування навчальних прикладів.

Принципи (розділи 3–4 статті):
  * усі перетворення причинні: у вході немає даних пізніших за момент прогнозу t;
  * приклад належить розбиттю, лише якщо ВСІ його кроки (вхід + ціль) лежать у межах цього розбиття;
  * параметри нормалізації обчислюються лише на навчальній частині;
  * пропуски не імпутуються з майбутнього: ffill з обмеженням + маска спостережень.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd

MPH_TO_KMH = 1.609344


def _to_datetime(idx):
    """Цілі мітки часу -> datetime; одиницю визначаємо за порядком величини (у metr-la.h5 це наносекунди)."""
    m = float(np.abs(idx.astype("float64")).max())
    unit = "s" if m < 1e11 else "ms" if m < 1e14 else "us" if m < 1e17 else "ns"
    return pd.to_datetime(idx, unit=unit)


def _read_h5_raw(path: str) -> pd.DataFrame:
    """Запасне читання pandas-fixed .h5 через h5py (metr-la.h5 записано старою версією pandas/Python 2)."""
    import h5py
    with h5py.File(path, "r") as f:
        key = "df" if "df" in f else list(f.keys())[0]
        g = f[key]
        cols = g["axis0"][:]
        idx = g["axis1"][:]
        parts, names = [], []
        for name in sorted(k for k in g.keys() if k.startswith("block") and k.endswith("_values")):
            vals = g[name][:]
            items = g[name.replace("_values", "_items")][:]
            if vals.shape[0] == len(items) and vals.shape[1] == len(idx):     # (items, rows) -> (rows, items)
                vals = vals.T
            assert vals.shape == (len(idx), len(items)), f"несподівана форма {name}: {vals.shape}"
            parts.append(vals); names.append(items)
        values = np.concatenate(parts, axis=1)
        items = np.concatenate(names)
    dec = lambda a: [x.decode() if isinstance(x, bytes) else x for x in a]
    df = pd.DataFrame(values, index=_to_datetime(idx), columns=dec(items))
    return df[dec(cols)]                                                          # порядок стовпців як в axis0


def load_speed_table(path: str, source_units: str = "mph", zero_is_missing: bool = True):
    """Повертає (timestamps, sensor_ids, speed[T, N] у км/год з NaN на пропусках)."""
    try:
        df = pd.read_hdf(path)
    except (TypeError, ValueError, KeyError, ImportError):
        df = _read_h5_raw(path)
    v = df.values.astype(np.float32)
    if zero_is_missing:
        v[v <= 0] = np.nan
    if source_units == "mph":
        v = v * MPH_TO_KMH
    return df.index, list(df.columns), v


def causal_ffill(v: np.ndarray, limit: int) -> np.ndarray:
    """Заповнення пропусків останнім відомим значенням (лише з минулого), не далі ніж на limit кроків."""
    return pd.DataFrame(v).ffill(limit=limit).values.astype(np.float32)


def age_of_last_obs(v: np.ndarray) -> np.ndarray:
    """age[t, i] = t - (індекс останнього спостереження у вузлі i не пізніше t); inf, якщо його немає."""
    T, N = v.shape
    obs = ~np.isnan(v)
    idx = np.where(obs, np.arange(T)[:, None], -1)
    last = np.maximum.accumulate(idx, axis=0)
    age = (np.arange(T)[:, None] - last).astype(np.float64)
    age[last < 0] = np.inf
    return age


@dataclass
class Splits:
    train: tuple
    val: tuple
    test: tuple


def chronological_split(T: int, frac=(0.7, 0.1, 0.2)) -> Splits:
    a = int(T * frac[0])
    b = int(T * (frac[0] + frac[1]))
    return Splits((0, a), (a, b), (b, T))


def window_starts(lo: int, hi: int, input_steps: int, max_h: int) -> np.ndarray:
    """Моменти прогнозу t (останній відомий крок). Кроки t-input+1 .. t+max_h лежать у [lo, hi)."""
    first = lo + input_steps - 1
    last = hi - 1 - max_h
    return np.arange(first, last + 1)


class Windows:
    """Формує пакети (X, Y, маски, остання вимірка) за індексами моментів прогнозу."""

    def __init__(self, speed_kmh, timestamps, train_range, cfg):
        d = cfg["data"]
        self.T, self.N = speed_kmh.shape
        self.input_steps = d["input_steps"]
        self.h_steps = list(d["horizons_steps"])
        self.max_h = max(self.h_steps)
        lo, hi = train_range
        tr = speed_kmh[lo:hi]
        self.mean = float(np.nanmean(tr))          # параметри — лише з навчального діапазону
        self.std = float(np.nanstd(tr))
        self.raw = speed_kmh
        self.observed = ~np.isnan(speed_kmh)
        self.filled_kmh = causal_ffill(speed_kmh, d["ffill_limit_steps"])
        z = (self.filled_kmh - self.mean) / self.std
        self.z = np.nan_to_num(z, nan=0.0).astype(np.float32)   # немає даних у межах ліміту -> 0 (середнє)
        self.age = age_of_last_obs(speed_kmh)
        self.max_age = d["max_last_obs_age_steps"]
        ts = pd.DatetimeIndex(timestamps)
        minutes = (ts.hour * 60 + ts.minute).values
        self.tod = (minutes / (24 * 60)).astype(np.float32)
        self.use_tod = d["use_time_of_day"]
        self.use_mask = d["use_observed_mask"]
        self.in_dim = 1 + int(self.use_mask) + int(self.use_tod)

    def batch(self, t_idx: np.ndarray):
        B, L = len(t_idx), self.input_steps
        steps = t_idx[:, None] + np.arange(-L + 1, 1)[None, :]            # (B, L)
        chans = [self.z[steps]]                                             # (B, L, N)
        if self.use_mask:
            chans.append(self.observed[steps].astype(np.float32))
        if self.use_tod:
            chans.append(np.broadcast_to(self.tod[steps][:, :, None], (B, L, self.N)).copy())
        X = np.stack(chans, axis=-1)                                        # (B, L, N, C)
        ti = t_idx[:, None] + np.array(self.h_steps)[None, :]               # (B, H)
        y_raw = self.raw[ti]                                                # (B, H, N) км/год, NaN = немає
        ymask = ~np.isnan(y_raw)
        yz = np.nan_to_num((y_raw - self.mean) / self.std, nan=0.0).astype(np.float32)
        last_ok = self.age[t_idx] <= self.max_age                           # (B, N)
        last_val = self.filled_kmh[t_idx]                                   # (B, N) остання доступна, км/год
        return dict(X=X, y_z=yz, y_kmh=np.nan_to_num(y_raw), ymask=ymask,
                    last_kmh=np.nan_to_num(last_val), last_ok=last_ok, t_idx=t_idx)
