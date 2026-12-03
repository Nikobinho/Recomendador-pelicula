"""
evaluate.py — Métricas top-K compartidas por KGAT y el baseline.

Las dos implementaciones anteriores (evaluate() de train_kgat.py y
Baseline/evaluation.py) calculaban Recall y NDCG con la misma fórmula, pero
KGAT no calculaba Precision, Hit Rate ni MRR. Ahora ambos modelos pasan por
estas mismas funciones.

Definiciones (promedio sobre usuarios con al menos un relevante):
    Recall@K     aciertos en el top-K / total de relevantes del usuario
    Precision@K  aciertos en el top-K / K
    NDCG@K       DCG / IDCG, relevancia binaria, descuento log2(posición+1),
                 IDCG con min(|relevantes|, K) aciertos ideales
    HitRate@K    1 si hay al menos un acierto en el top-K
    MRR@K        1 / posición del primer acierto (0 si no hay)
    NDCG_bench@K NDCG tal como lo calcula el benchmark de Balloccu et al. (ECIR 2023,
                 rec_quality_metrics.py): el ideal se arma reordenando SOLO los aciertos
                 que quedaron en el top-K (no con todos los relevantes) y las posiciones
                 1 y 2 pesan lo mismo. No es la NDCG estándar (suele dar valores más
                 altos); se reporta solo para comparar con las cifras de ese benchmark.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence

import numpy as np


def user_metrics(ranked: Sequence, relevant: set, k: int) -> Dict[str, float]:
    top = list(ranked[:k])
    hits = [1 if item in relevant else 0 for item in top]
    n_hits = sum(hits)
    dcg = sum(h / math.log2(i + 2) for i, h in enumerate(hits))
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    first = next((i for i, h in enumerate(hits) if h), None)
    dcg0 = lambda r: (r[0] + sum(r[i] / math.log2(i + 1) for i in range(1, len(r)))) if r else 0.0
    ideal0 = dcg0(sorted(hits, reverse=True))
    return {
        f"recall@{k}": n_hits / len(relevant),
        f"precision@{k}": n_hits / k,
        f"ndcg@{k}": dcg / idcg if idcg > 0 else 0.0,
        f"hit_rate@{k}": 1.0 if n_hits else 0.0,
        f"mrr@{k}": 1.0 / (first + 1) if first is not None else 0.0,
        f"ndcg_bench@{k}": dcg0(hits) / ideal0 if ideal0 > 0 else 0.0,
    }


def evaluate_rankings(rankings: Dict, ground_truth: Dict[object, Iterable],
                      ks: Sequence[int]) -> Dict[str, float]:
    """rankings: {usuario: [ítems ordenados]} · ground_truth: {usuario: relevantes}."""
    users = [u for u, rel in ground_truth.items() if rel]
    if not users:
        return {}
    totals: Dict[str, float] = {}
    for u in users:
        relevant = set(ground_truth[u])
        ranked = rankings.get(u, [])
        for k in ks:
            for name, value in user_metrics(ranked, relevant, k).items():
                totals[name] = totals.get(name, 0.0) + value
    out = {name: value / len(users) for name, value in totals.items()}
    out["n_users"] = len(users)
    return out


def relevant_sets(interactions: List[Dict], threshold: float) -> Dict[str, set]:
    """Relevantes por usuario en una partición: rating >= threshold."""
    rel: Dict[str, set] = {}
    for i in interactions:
        if i["rating"] >= threshold:
            rel.setdefault(i["user"], set()).add(i["movie"])
    return rel


def top_k_from_scores(scores, candidate_ids: np.ndarray, excluded: Dict[int, np.ndarray],
                      k: int) -> List[List[int]]:
    """
    scores: tensor (n_usuarios, n_candidatos) · excluded: fila → columnas a ignorar.
    Devuelve, por fila, los ids de los k candidatos con mayor score.
    Vectorizado: reemplaza el bucle en Python sobre las 36 mil películas por usuario.
    """
    import torch
    scores = scores.clone()
    for row, cols in excluded.items():
        if len(cols):
            scores[row, torch.as_tensor(cols, device=scores.device)] = -float("inf")
    idx = torch.topk(scores, min(k, scores.shape[1]), dim=1).indices.cpu().numpy()
    return [candidate_ids[r].tolist() for r in idx]
