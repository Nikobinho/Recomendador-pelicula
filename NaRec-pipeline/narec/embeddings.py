"""
embeddings.py — Etapa 3: vectores iniciales de las entidades (e(0)).

    película → SBERT(sinopsis [SEP] palabras clave)
    reseña   → SBERT(texto de la reseña)                 (nodos reseña, solo train)
    usuario  → promedio de SBERT de sus reseñas de TRAIN (user_init="sbert_mean")
    resto    → aleatorio (Xavier), igual que antes

Los vectores SBERT (384) se reducen a emb_dim (64) con PCA ajustado sobre
esos mismos vectores (usuarios, películas y reseñas de train): conserva las
direcciones de mayor varianza, es determinista y reporta cuánta varianza
retiene. Reemplaza a la MLP 384→128→64 de la versión anterior, que tenía pesos
aleatorios fijos (nunca se entrenó).

La corrección de la fuga: antes el vector del usuario promediaba TODAS sus
reseñas, incluidas las de películas que después estaban en test o held-out.
Ahora solo usa reseñas de train.

Los vectores SBERT se guardan en cache/ para no recalcularlos en cada corrida.

Salida: runs/<nombre>/embeddings/init_embeddings.npy  (n_entidades, emb_dim)
"""
from __future__ import annotations

import hashlib
import os
from typing import Dict, List

import numpy as np

from .config import Config
from .data import load_movies, load_split
from .graph import load_graph
from .utils import log, save_json


# ─────────────────────────────────────────────────────────────────────────────
# Codificador de texto con caché en disco
# ─────────────────────────────────────────────────────────────────────────────

class TextEncoder:
    DIM = 384

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.kind = cfg.text_encoder
        name = cfg.sbert_model if self.kind == "sbert" else "hash"
        safe = name.replace("/", "_")
        self.cache_path = os.path.join(cfg.cache_dir, f"text_cache_{safe}.npz")
        self.cache: Dict[str, np.ndarray] = {}
        if os.path.exists(self.cache_path):
            data = np.load(self.cache_path, allow_pickle=False)
            self.cache = dict(zip(data["keys"].tolist(), data["vecs"]))
        self.model = None

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    def encode(self, texts: List[str]) -> np.ndarray:
        keys = [self._key(t) for t in texts]
        missing = sorted({k: t for k, t in zip(keys, texts) if k not in self.cache}.items())
        if missing:
            log(f"    codificando {len(missing):,} textos nuevos ({self.kind})")
            vecs = self._encode_raw([t for _, t in missing])
            for (k, _), v in zip(missing, vecs):
                self.cache[k] = v
            self._save()
        if not texts:
            return np.zeros((0, self.DIM), dtype=np.float32)
        return np.stack([self.cache[k] for k in keys]).astype(np.float32)

    def _encode_raw(self, texts: List[str]) -> np.ndarray:
        if self.kind == "hash":
            # Solo para pruebas sin internet: vector pseudoaleatorio fijo por texto.
            out = np.empty((len(texts), self.DIM), dtype=np.float32)
            for i, t in enumerate(texts):
                seed = int(self._key(t)[:8], 16)
                v = np.random.default_rng(seed).normal(size=self.DIM)
                out[i] = v / np.linalg.norm(v)
            return out
        if self.model is None:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.cfg.sbert_model)
        return self.model.encode(
            texts, batch_size=self.cfg.sbert_batch_size, show_progress_bar=True,
            convert_to_numpy=True, normalize_embeddings=True,
        ).astype(np.float32)

    def _save(self) -> None:
        os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
        keys = np.array(list(self.cache.keys()))
        vecs = np.stack(list(self.cache.values())).astype(np.float32)
        np.savez(self.cache_path, keys=keys, vecs=vecs)


def movie_text(meta: Dict) -> str:
    """Mismo texto que la versión anterior: sinopsis [SEP] palabras clave."""
    overview = (meta.get("overview") or "").strip()
    keywords = [k for k in (meta.get("keywords") or []) if k]
    parts = ([overview] if overview else []) + ([" ".join(keywords)] if keywords else [])
    return " [SEP] ".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
# Proyección 384 → emb_dim
# ─────────────────────────────────────────────────────────────────────────────

def project(vectors: np.ndarray, cfg: Config):
    """PCA de 384 a emb_dim dimensiones, con normalización L2 al final.
    Devuelve (vectores proyectados, fracción de varianza explicada)."""
    if len(vectors) == 0:
        return np.zeros((0, cfg.emb_dim), dtype=np.float32), None
    from sklearn.decomposition import PCA
    n_comp = min(cfg.emb_dim, vectors.shape[0], vectors.shape[1])
    pca = PCA(n_components=n_comp, random_state=cfg.seed)
    out = pca.fit_transform(vectors)
    if n_comp < cfg.emb_dim:
        out = np.pad(out, ((0, 0), (0, cfg.emb_dim - n_comp)))
    variance = float(pca.explained_variance_ratio_.sum())
    log(f"    PCA: varianza explicada {variance:.3f}")
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return (out / np.maximum(norms, 1e-12)).astype(np.float32), variance


# ─────────────────────────────────────────────────────────────────────────────
# Etapa completa
# ─────────────────────────────────────────────────────────────────────────────

def run(cfg: Config) -> None:
    log("── Etapa EMBED ────────────────────────────────────────────")
    split, _, _ = load_split(cfg)
    _, entities, _, reviews = load_graph(cfg)
    if cfg.movie_init == "sbert" and not os.path.exists(cfg.movies_file):
        raise SystemExit(f"Falta {cfg.movies_file} (texto de las películas). En el benchmark ML1M "
                         f"se genera una vez con: python tools/ml1m_tmdb.py")
    movies = load_movies(cfg) if cfg.movie_init == "sbert" else {}
    encoder = TextEncoder(cfg)
    index = {e: i for i, e in enumerate(entities)}

    rows: List[int] = []
    vecs: List[np.ndarray] = []

    # Películas
    if cfg.movie_init == "sbert":
        m_rows, m_texts = [], []
        for e, i in index.items():
            if e.startswith("movie::"):
                meta = movies.get(e[7:])
                text = movie_text(meta) if meta and meta.get("found") else ""
                if text:
                    m_rows.append(i)
                    m_texts.append(text)
        log(f"  Películas con texto: {len(m_rows):,}")
        rows += m_rows
        vecs.append(encoder.encode(m_texts))

    # Nodos reseña (solo existen para reseñas de train)
    if reviews:
        r_names = sorted(reviews)
        rows += [index[n] for n in r_names]
        vecs.append(encoder.encode([reviews[n]["text"] for n in r_names]))
        log(f"  Nodos reseña: {len(r_names):,}")

    # Usuarios: promedio de sus reseñas (train, o todas si se pide reproducir lo anterior)
    if cfg.user_init == "sbert_mean":
        texts_by_user: Dict[str, List[str]] = {}
        for inter in split["train"]:
            if inter["text"]:
                texts_by_user.setdefault(inter["user"], []).append(inter["text"])
        # Una sola llamada al codificador para todos los textos: así el caché
        # se escribe una vez y no una por usuario.
        encoder.encode(sorted({t for ts in texts_by_user.values() for t in ts}))
        u_rows, u_vecs = [], []
        for user, texts in sorted(texts_by_user.items()):
            key = f"user::{user}"
            if key not in index:
                continue
            mean = encoder.encode(texts).mean(axis=0)
            norm = np.linalg.norm(mean)
            if norm > 0:
                u_rows.append(index[key])
                u_vecs.append(mean / norm)
        log(f"  Usuarios con perfil de reseñas de train: {len(u_rows)}")
        rows += u_rows
        vecs.append(np.asarray(u_vecs, dtype=np.float32).reshape(-1, TextEncoder.DIM))

    semantic = np.concatenate(vecs) if vecs else np.zeros((0, TextEncoder.DIM), np.float32)
    projected, variance = project(semantic, cfg)

    # Resto: aleatorio con la misma escala que la versión anterior
    rng = np.random.default_rng(cfg.seed)
    std = np.sqrt(2.0 / (2 * cfg.emb_dim))
    init = rng.normal(0, std, (len(entities), cfg.emb_dim)).astype(np.float32)
    if rows:
        init[np.asarray(rows)] = projected

    out_dir = os.path.join(cfg.run_dir, "embeddings")
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "init_embeddings.npy"), init)
    save_json({"entities": len(entities), "semantic_rows": len(rows),
               "random_rows": len(entities) - len(rows),
               "projection": "pca",
               "pca_explained_variance": variance,
               "user_init": cfg.user_init,
               "movie_init": cfg.movie_init},
              os.path.join(out_dir, "stats.json"))
    log(f"  Matriz inicial {init.shape} · {len(rows):,} filas semánticas")
