"""
baseline.py — Etapa 5: modelo base híbrido ponderado (Burke, 2002).

    S(u,i) = α · CF_norm(u,i) + (1 − α) · CBF_norm(u,i)

    CBF  perfil de Rocchio: similitud con lo que le gustó − γ · similitud con
         lo que no le gustó, con dos representaciones posibles:
           tfidf  TF-IDF sobre géneros + director + palabras clave (clásico)
           sbert  los mismos vectores SBERT que usa KGAT: sinopsis de cada
                  película y reseñas de train del usuario (baseline semántico,
                  con acceso a la misma información de texto que el modelo)
    CF   dos variantes: Funk-SVD con sesgos (MF) o ItemKNN (coseno, k vecinos)

Mismos modelos y la misma búsqueda en grilla que Baseline/run_baseline.py.
Lo que cambia es que ahora lee la partición, el catálogo y el evaluador del
pipeline: se entrena con las mismas interacciones que KGAT, se evalúa sobre
los mismos usuarios y rankea el mismo catálogo. Antes tenía su propia
partición (70/10/20), su propio catálogo y más interacciones (watched_films).

α y γ se eligen en validación; test y held-out se evalúan una sola vez.
Salida: runs/<nombre>/baseline/metrics.json
"""
from __future__ import annotations

import os
import time
from typing import Dict, List

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors

from .config import Config
from .data import load_movies, load_split
from .evaluate import evaluate_rankings, relevant_sets
from .utils import log, save_json

TOP_K = 50


def _ratings_by_user(interactions) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for i in interactions:
        out.setdefault(i["user"], {})[i["movie"]] = i["rating"]
    return out


class ContentModel:
    """TF-IDF + perfil de Rocchio. Películas sin metadata quedan como vector vacío."""

    def __init__(self, catalog: List[str], movies: Dict, cfg: Config):
        self.cfg = cfg
        self.col = {m: i for i, m in enumerate(catalog)}
        docs = []
        for m in catalog:
            meta = movies.get(m) or {}
            tokens = [str(v).lower().replace(" ", "_")
                      for field in ("genres", "directors", "keywords")
                      for v in (meta.get(field) or []) if v]
            docs.append(" ".join(tokens))
        self.matrix = TfidfVectorizer().fit_transform(docs)

    def components(self, ratings: Dict[str, float], user: str = None):
        like = [self.col[m] for m, r in ratings.items() if r >= self.cfg.like_threshold]
        dislike = [self.col[m] for m, r in ratings.items() if r < self.cfg.dislike_threshold]
        n = self.matrix.shape[0]
        sim_like = (cosine_similarity(self.matrix, np.asarray(self.matrix[like].mean(axis=0))).ravel()
                    if like else np.zeros(n))
        sim_dislike = (cosine_similarity(self.matrix, np.asarray(self.matrix[dislike].mean(axis=0))).ravel()
                       if dislike else np.zeros(n))
        return sim_like, sim_dislike


class SemanticContentModel:
    """
    Contenido con SBERT. Película: vector de su sinopsis + palabras clave.
    Perfil del usuario: promedio de los vectores de las reseñas que escribió en
    train sobre películas que le gustaron (y, aparte, sobre las que no le
    gustaron). Si no escribió reseñas en un grupo, se usa la sinopsis de esas
    películas. Score = coseno con el perfil positivo − γ · coseno con el negativo.
    """

    def __init__(self, catalog: List[str], movies: Dict, split: Dict, cfg: Config):
        from .embeddings import TextEncoder, movie_text
        self.cfg = cfg
        self.col = {m: i for i, m in enumerate(catalog)}
        encoder = TextEncoder(cfg)
        rows, texts = [], []
        for i, m in enumerate(catalog):
            meta = movies.get(m)
            t = movie_text(meta) if meta and meta.get("found") else ""
            if t:
                rows.append(i); texts.append(t)
        self.matrix = np.zeros((len(catalog), TextEncoder.DIM), dtype=np.float32)
        if rows:
            self.matrix[rows] = encoder.encode(texts)
        reviews = {(i["user"], i["movie"]): i["text"] for i in split["train"] if i["text"]}
        keys = sorted(reviews)
        vecs = encoder.encode([reviews[k] for k in keys]) if keys else np.zeros((0, TextEncoder.DIM))
        self.review_vec = dict(zip(keys, vecs))
        self.user = None

    def _profile(self, user: str, movies_: List[str]) -> np.ndarray:
        vecs = [self.review_vec[(user, m)] for m in movies_ if (user, m) in self.review_vec]
        if not vecs:
            vecs = [self.matrix[self.col[m]] for m in movies_]
        if not vecs:
            return np.zeros(self.matrix.shape[1], dtype=np.float32)
        p = np.mean(vecs, axis=0)
        n = np.linalg.norm(p)
        return p / n if n > 0 else p

    def components(self, ratings: Dict[str, float], user: str = None):
        like = [m for m, r in ratings.items() if r >= self.cfg.like_threshold]
        dislike = [m for m, r in ratings.items() if r < self.cfg.dislike_threshold]
        return self.matrix @ self._profile(user, like), self.matrix @ self._profile(user, dislike)


class MatrixFactorization:
    """Funk-SVD con sesgos: r̂ = μ + b_u + b_i + p_u·q_i, SGD en mini-lotes."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)

    def fit(self, train: Dict[str, Dict[str, float]], catalog: List[str]):
        cfg = self.cfg
        self.users = {u: i for i, u in enumerate(sorted(train))}
        self.col = {m: i for i, m in enumerate(catalog)}
        u_all = np.array([self.users[u] for u, rs in train.items() for _ in rs])
        i_all = np.array([self.col[m] for rs in train.values() for m in rs])
        r_all = np.array([r for rs in train.values() for r in rs.values()], dtype=float)
        n_u, n_i = len(self.users), len(catalog)
        self.mu = float(r_all.mean())
        self.bu, self.bi = np.zeros(n_u), np.zeros(n_i)
        self.P = self.rng.normal(0, 0.1, (n_u, cfg.mf_factors))
        self.Q = self.rng.normal(0, 0.1, (n_i, cfg.mf_factors))
        seen_items = np.zeros(n_i, dtype=bool)
        seen_items[i_all] = True
        order = np.arange(len(r_all))
        t0 = time.time()
        for epoch in range(cfg.mf_epochs):
            self.rng.shuffle(order)
            for s in range(0, len(order), cfg.mf_batch_size):
                b = order[s:s + cfg.mf_batch_size]
                u, i, r = u_all[b], i_all[b], r_all[b]
                err = r - (self.mu + self.bu[u] + self.bi[i] + np.sum(self.P[u] * self.Q[i], 1))
                gbu, gbi = np.zeros(n_u), np.zeros(n_i)
                np.add.at(gbu, u, cfg.mf_lr * (err - cfg.mf_reg * self.bu[u]))
                np.add.at(gbi, i, cfg.mf_lr * (err - cfg.mf_reg * self.bi[i]))
                gp, gq = np.zeros_like(self.P), np.zeros_like(self.Q)
                np.add.at(gp, u, cfg.mf_lr * (err[:, None] * self.Q[i] - cfg.mf_reg * self.P[u]))
                np.add.at(gq, i, cfg.mf_lr * (err[:, None] * self.P[u] - cfg.mf_reg * self.Q[i]))
                self.bu += gbu; self.bi += gbi; self.P += gp; self.Q += gq
        # Películas sin ningún rating en train: solo el sesgo del usuario (como antes)
        self.unseen = ~seen_items
        log(f"    MF entrenada en {time.time() - t0:.1f}s")
        return self

    def scores(self, user: str) -> np.ndarray:
        u = self.users[user]
        s = self.mu + self.bu[u] + self.bi + self.Q @ self.P[u]
        s[self.unseen] = self.mu + self.bu[u]
        return s


class ItemKNN:
    """Coseno entre columnas de ratings; predicción = promedio ponderado de los k vecinos calificados."""

    def __init__(self, cfg: Config):
        self.k = cfg.knn_neighbors

    def fit(self, train: Dict[str, Dict[str, float]], catalog: List[str]):
        users = {u: i for i, u in enumerate(sorted(train))}
        self.col = {m: i for i, m in enumerate(catalog)}
        rows, cols, vals = [], [], []
        for u, rs in train.items():
            for m, r in rs.items():
                rows.append(self.col[m]); cols.append(users[u]); vals.append(r)
        self.n_items = len(catalog)
        mat = csr_matrix((vals, (rows, cols)), shape=(self.n_items, len(users)))
        rated_items = np.unique(rows)
        sub = mat[rated_items]
        nn_ = NearestNeighbors(metric="cosine", n_neighbors=min(self.k + 1, len(rated_items))).fit(sub)
        dist, idx = nn_.kneighbors(sub)
        self.neighbors = np.full((self.n_items, idx.shape[1]), -1, dtype=np.int64)
        self.sims = np.zeros((self.n_items, idx.shape[1]))
        self.neighbors[rated_items] = rated_items[idx]
        self.sims[rated_items] = 1 - dist
        self.train = train
        return self

    def scores(self, user: str) -> np.ndarray:
        lookup = np.zeros(self.n_items)
        is_rated = np.zeros(self.n_items, dtype=bool)
        for m, r in self.train[user].items():
            lookup[self.col[m]] = r
            is_rated[self.col[m]] = True
        valid = self.neighbors >= 0
        nb = np.where(valid, self.neighbors, 0)
        mask = valid & is_rated[nb]
        w = self.sims * mask
        num = (w * lookup[nb]).sum(1)
        den = np.abs(w).sum(1)
        return np.divide(num, den, out=np.zeros_like(num), where=den > 0)


def _minmax(v: np.ndarray) -> np.ndarray:
    lo, hi = v.min(), v.max()
    return np.zeros_like(v) if hi - lo < 1e-9 else (v - lo) / (hi - lo)


def tune_and_evaluate(name, cf_model, content, train, catalog, split, cfg: Config) -> Dict:
    log(f"  {name}: grilla de {len(cfg.gammas)} γ × {len(cfg.alphas)} α")
    cat = np.array(catalog, dtype=object)
    col = {m: i for i, m in enumerate(catalog)}
    recs = {(g, a): {} for g in cfg.gammas for a in cfg.alphas}
    for user in sorted(train):
        mask = np.ones(len(catalog), dtype=bool)
        mask[[col[m] for m in train[user]]] = False        # excluir lo visto en train
        cand = np.nonzero(mask)[0]
        cf = _minmax(cf_model.scores(user)[cand])
        like, dislike = content.components(train[user], user)
        for g in cfg.gammas:
            cbf = _minmax((like - g * dislike)[cand])
            for a in cfg.alphas:
                fused = a * cf + (1 - a) * cbf
                k = min(TOP_K, len(fused))
                top = np.argpartition(-fused, k - 1)[:k]
                top = top[np.argsort(-fused[top], kind="stable")]
                recs[(g, a)][user] = cat[cand[top]].tolist()

    valid_gt = relevant_sets(split["valid"], cfg.like_threshold)
    grid = []
    for (g, a), r in recs.items():
        grid.append({"gamma": g, "alpha": a, "valid": evaluate_rankings(r, valid_gt, cfg.ks)})
    best = max(grid, key=lambda x: x["valid"].get(cfg.selection_metric, 0.0))
    g_star, a_star = best["gamma"], best["alpha"]

    test_gt = relevant_sets(split["test"], cfg.like_threshold)
    held_gt = relevant_sets(split["held_out"], cfg.like_threshold)
    result = {
        "alpha": a_star, "gamma": g_star, "valid": best["valid"],
        "test": evaluate_rankings(recs[(g_star, a_star)], test_gt, cfg.ks),
        "held_out": evaluate_rankings(recs[(g_star, a_star)], held_gt, cfg.ks),
        "ablation": {
            label: {"alpha": a_ext,
                    "test": evaluate_rankings(recs[(g_star, a_ext)], test_gt, cfg.ks),
                    "held_out": evaluate_rankings(recs[(g_star, a_ext)], held_gt, cfg.ks)}
            for a_ext, label in ((0.0, "solo_contenido"), (1.0, "solo_colaborativo"))
            if (g_star, a_ext) in recs
        },
        "grid": [{"gamma": x["gamma"], "alpha": x["alpha"],
                  cfg.selection_metric: x["valid"].get(cfg.selection_metric, 0.0)} for x in grid],
    }
    t = result["test"]
    log(f"    α={a_star} γ={g_star} · test NDCG@10 {t.get('ndcg@10', 0):.4f} · "
        f"R@10 {t.get('recall@10', 0):.4f} · held-out NDCG@10 "
        f"{result['held_out'].get('ndcg@10', 0):.4f}")
    return result


def run(cfg: Config) -> Dict:
    log("── Etapa BASELINE ─────────────────────────────────────────")
    split, catalog, _ = load_split(cfg)
    movies = load_movies(cfg)
    train = _ratings_by_user(split["train"])
    mf = MatrixFactorization(cfg).fit(train, catalog)
    knn = ItemKNN(cfg).fit(train, catalog)
    results = {}
    for kind in cfg.baseline_content:
        if kind == "tfidf":
            content, prefix, label = ContentModel(catalog, movies, cfg), "contenido", "Contenido TF-IDF"
        elif kind == "sbert":
            content, prefix, label = SemanticContentModel(catalog, movies, split, cfg), "semantico", "Contenido SBERT"
        else:
            raise ValueError(f"baseline_content desconocido: {kind}")
        results[f"{prefix}_mf"] = tune_and_evaluate(f"{label} + MF", mf, content, train, catalog, split, cfg)
        results[f"{prefix}_knn"] = tune_and_evaluate(f"{label} + ItemKNN", knn, content, train, catalog, split, cfg)
    save_json(results, os.path.join(cfg.run_dir, "baseline", "metrics.json"))
    return results
