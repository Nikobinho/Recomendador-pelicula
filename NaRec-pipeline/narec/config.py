"""
config.py — Toda la configuración del pipeline en un solo lugar.

Cada corrida guarda una copia de su Config en runs/<nombre>/config.json, así
cada número del informe queda asociado a los parámetros exactos que lo
produjeron.

Los experimentos se definen como archivos JSON en configs/ que solo contienen
los campos que cambian respecto a los valores por defecto de abajo.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from typing import List, Optional


@dataclass
class Config:
    # ── Rutas de entrada (relativas a la carpeta desde donde se ejecuta) ────
    reviews_dir: str = "data/letterboxd_scraped/reviews"
    movies_file: str = "data/movies/movies_slug_clean.json"
    runs_dir: str = "runs"
    cache_dir: str = "cache"          # embeddings SBERT reutilizables entre corridas
    run_name: str = "default"

    # ── Datos ───────────────────────────────────────────────────────────────
    # "letterboxd": el dataset propio (reseñas de Letterboxd + metadata de TMDB).
    # "ml1m": benchmark MovieLens-1M + grafo DBpedia de Balloccu et al. (ECIR 2023),
    #         con su partición temporal oficial 60/20/20 (ver tools/ml1m_tmdb.py).
    dataset: str = "letterboxd"
    bench_dir: str = "data/benchmark/ml1m/preprocessed"   # carpeta con train/valid/test, kg_final, ...
    positives: str = "like"            # positivos de BPR · "like": rating >= like_threshold · "all": toda interacción de train
    relevance: str = "like"            # relevantes al evaluar · "like": rating >= like_threshold · "all": todo lo visto
    seed: int = 42
    use_watched_ratings: bool = False  # True: suma los ratings sin reseña de watched_films
    k_core: int = 3                    # películas con menos de k usuarios se descartan
    like_threshold: float = 4.0        # rating >= esto → LIKED, positivo de BPR y relevante
    dislike_threshold: float = 3.0     # rating <  esto → DISLIKED
    hold_out_ratio: float = 0.2        # fracción de los likes de cada usuario que se aparta
    train_ratio: float = 0.8
    valid_ratio: float = 0.1           # el resto es test

    # ── Grafo ───────────────────────────────────────────────────────────────
    interaction_relations: str = "rating"  # "rating": LIKED/NEUTRAL/DISLIKED · "single": una sola
                                           # relación INTERACT, como el KGAT original
    use_similar_genre: bool = True
    min_genres_for_similar: int = 2
    max_similar_out: int = 50
    max_similar_in: int = 50
    use_review_nodes: bool = True      # reseñas de train como nodos: usuario→reseña→película
    add_inverse_relations: bool = False  # como el paper de KGAT: cada arista también al revés

    # ── Embeddings iniciales ────────────────────────────────────────────────
    text_encoder: str = "sbert"        # "sbert" o "hash" (solo para pruebas sin internet)
    sbert_model: str = "all-MiniLM-L6-v2"
    sbert_batch_size: int = 64
    user_init: str = "sbert_mean"      # "sbert_mean" (promedio de reseñas de train) o "xavier"
    movie_init: str = "sbert"          # "sbert" o "xavier"

    # ── Modelo ──────────────────────────────────────────────────────────────
    model: str = "kgat"                # "kgat" o "lightgcn" (comparación sin grafo de conocimiento)
    emb_dim: int = 64
    n_layers: int = 3
    dropout: float = 0.1
    normalize_layer_output: bool = False  # el código oficial de KGAT normaliza cada capa

    # ── Entrenamiento ───────────────────────────────────────────────────────
    epochs: int = 400
    batch_size_cf: int = 1024
    batch_size_kg: int = 2048
    lr: float = 1e-4
    l2_reg: float = 1e-5
    eval_every: int = 5
    early_stop: int = 20               # evaluaciones sin mejora antes de parar
    selection_metric: str = "ndcg@10"
    lr_decay_start: int = 100          # desde esta época el LR baja 5 % cada 10 épocas
    grad_clip: float = 1.0
    device: str = "auto"               # "auto", "cuda" o "cpu"

    # ── Evaluación ──────────────────────────────────────────────────────────
    ks: List[int] = field(default_factory=lambda: [10, 20])
    # Al rankear para TEST, excluir también lo visto en validación (además de train).
    # Así evalúa el benchmark ML1M (Balloccu et al., batch_test.py: test_items =
    # todas − train − valid). En Letterboxd queda en False: protocolo propio.
    exclude_valid_in_test: bool = False

    # ── Baseline ────────────────────────────────────────────────────────────
    mf_factors: int = 32
    mf_epochs: int = 400
    mf_lr: float = 0.005
    mf_reg: float = 0.02
    mf_batch_size: int = 2048
    knn_neighbors: int = 30
    alphas: List[float] = field(default_factory=lambda: [round(i * 0.1, 1) for i in range(11)])
    gammas: List[float] = field(default_factory=lambda: [0.0, 0.25, 0.5, 0.75, 1.0])
    # Representación del componente de contenido. "tfidf": géneros + director +
    # palabras clave (baseline clásico). "sbert": los mismos vectores SBERT que
    # usa KGAT (sinopsis de las películas y reseñas de train del usuario).
    baseline_content: List[str] = field(default_factory=lambda: ["tfidf", "sbert"])

    # ── Graph-RAG ───────────────────────────────────────────────────────────
    llm_backend: str = "groq"          # "groq", "claude", "gemini" o "none"
    groq_model: str = "openai/gpt-oss-120b"
    claude_model: str = "claude-sonnet-4-20250514"
    gemini_model: str = "gemini-2.0-flash"
    explain_top_k: int = 5             # recomendaciones explicadas por usuario
    explain_max_paths: int = 6         # caminos del grafo por recomendación
    explain_max_per_type: dict = field(default_factory=lambda: {
        "HAS_GENRE": 1, "HAS_KEYWORD": 2, "HAS_ACTOR": 2, "DIRECTED_BY": 2, "SIMILAR_GENRE": 2})
    explain_max_per_seen: int = 2      # caminos que pueden pasar por una misma película vista
    explain_review_chars: int = 300    # largo máximo del fragmento de reseña
    llm_temperature: float = 0.7
    llm_max_tokens: int = 1024

    # ── Prueba de humo: reduce el problema para verificar que todo corre ────
    smoke_users: Optional[int] = None  # si se define, usa solo estos N usuarios

    # ────────────────────────────────────────────────────────────────────────
    @property
    def run_dir(self) -> str:
        return os.path.join(self.runs_dir, self.run_name)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: Optional[str] = None, overrides: Optional[List[str]] = None) -> "Config":
        cfg = cls()
        if path:
            with open(path, encoding="utf-8") as f:
                cfg.update(json.load(f))
        for item in overrides or []:
            key, _, raw = item.partition("=")
            cfg.update({key.strip(): _parse_value(raw.strip())})
        return cfg

    def update(self, values: dict) -> None:
        valid = {f.name for f in fields(self)}
        for key, value in values.items():
            if key.startswith("_"):          # comentarios dentro del JSON
                continue
            if key not in valid:
                raise KeyError(f"Parámetro desconocido en la configuración: {key}")
            setattr(self, key, value)


def _parse_value(raw: str):
    """Convierte 'true', '3', '0.5', '[10,20]' al tipo que corresponde."""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw
