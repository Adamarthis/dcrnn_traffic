"""Побудова спрямованого графа сегментів і опорних матриць дифузії для DCRNN."""
from __future__ import annotations
import pickle
import numpy as np


def line_graph_adjacency(edges, exclude_uturn: bool = True) -> np.ndarray:
    """Похідний (line) граф спрямованого дорожнього графа.

    edges: список пар (u, v) — спрямоване ребро u -> v. Вузол похідного графа = ребро.
    A[a, b] = 1, якщо кінець ребра a збігається з початком ребра b (head(a) == tail(b)).
    exclude_uturn: не з'єднувати ребро з його зворотним (розворот на місці).
    """
    n = len(edges)
    by_tail: dict = {}
    for j, (u, _) in enumerate(edges):
        by_tail.setdefault(u, []).append(j)
    A = np.zeros((n, n), dtype=np.float32)
    for a, (u, v) in enumerate(edges):
        for b in by_tail.get(v, []):
            if exclude_uturn and edges[b][1] == u:
                continue
            A[a, b] = 1.0
    return A


def gaussian_kernel_adjacency(dist: np.ndarray, threshold: float = 0.1) -> np.ndarray:
    """W_ij = exp(-d_ij^2 / sigma^2), елементи < threshold обнуляються (Li та ін., 2018).

    dist: матриця відстаней вздовж мережі (асиметрична), недосяжні пари = inf.
    sigma — стандартне відхилення скінченних відстаней.
    """
    finite = dist[np.isfinite(dist)]
    sigma = finite.std()
    with np.errstate(over="ignore", invalid="ignore"):
        W = np.exp(-np.square(dist / sigma))
    W[~np.isfinite(W)] = 0.0
    W[W < threshold] = 0.0
    return W.astype(np.float32)


def load_adj_pkl(path: str):
    """Читає adj_mx.pkl з репозиторію DCRNN: (sensor_ids, sensor_id_to_ind, adj_mx)."""
    with open(path, "rb") as f:
        sensor_ids, sensor_id_to_ind, adj = pickle.load(f, encoding="latin1")
    return list(sensor_ids), sensor_id_to_ind, np.asarray(adj, dtype=np.float32)


def random_walk_matrix(W: np.ndarray) -> np.ndarray:
    """D^{-1} W; рядки з нульовою сумою залишаються нульовими."""
    d = W.sum(axis=1)
    inv = np.zeros_like(d, dtype=np.float64)
    nz = d > 0
    inv[nz] = 1.0 / d[nz]
    return (inv[:, None] * W).astype(np.float32)


def diffusion_supports(W: np.ndarray):
    """[P_f, P_b] = [D_O^{-1} W, D_I^{-1} W^T] — прямий і зворотний випадкові блукання."""
    return [random_walk_matrix(W), random_walk_matrix(W.T)]
