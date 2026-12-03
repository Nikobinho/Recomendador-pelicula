"""
data.py — Etapa 1: carga, K-core, held-out y partición.

Es la ÚNICA fuente de datos del proyecto: KGAT y el baseline leen los mismos
archivos que produce esta etapa, así que ambos modelos se entrenan con las
mismas interacciones, se evalúan sobre los mismos usuarios y compiten por el
mismo catálogo de películas.

Todo es determinista: los archivos se leen en orden alfabético, cada usuario
se procesa en orden, y cada sorteo usa su propio generador con semilla. En la
versión anterior el orden dependía de os.listdir() y de un random.seed()
global, así que la partición podía cambiar entre sistemas operativos.

Salidas en runs/<nombre>/data/:
    split.json     train / valid / test / held_out, con el texto de la reseña
    catalog.json   lista ordenada de películas candidatas (la misma para ambos modelos)
    user_seen.json todo lo que cada usuario vio (para excluir al recomendar)
    stats.json
"""
from __future__ import annotations

import json
import os
import random
from collections import defaultdict
from typing import Dict, List, Tuple

from .config import Config
from .utils import log, save_json

Interaction = Dict  # {"user", "movie", "rating", "text"}


# ─────────────────────────────────────────────────────────────────────────────
# Carga
# ─────────────────────────────────────────────────────────────────────────────

def load_movies(cfg: Config) -> Dict[str, Dict]:
    with open(cfg.movies_file, encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {m["slug"]: m for m in data}


def load_interactions(cfg: Config) -> Tuple[List[Interaction], Dict[str, set]]:
    """
    Una interacción por par (usuario, película): la reseña con rating. Si el
    mismo par aparece dos veces, se conserva la última (la más reciente en el
    archivo), igual que antes.

    Con use_watched_ratings=True se agregan también los ratings de
    watched_films que no tienen reseña. El baseline anterior los usaba y KGAT
    no; ahora es una decisión explícita e igual para los dos.
    """
    files = sorted(f for f in os.listdir(cfg.reviews_dir) if f.endswith(".json"))
    if cfg.smoke_users:
        files = files[: cfg.smoke_users]

    interactions: Dict[Tuple[str, str], Interaction] = {}
    user_seen: Dict[str, set] = defaultdict(set)

    for fname in files:
        with open(os.path.join(cfg.reviews_dir, fname), encoding="utf-8") as f:
            data = json.load(f)
        user = data.get("username") or fname[:-5]

        for slug in data.get("all_seen_slugs") or []:
            if slug:
                user_seen[user].add(slug.strip())

        if cfg.use_watched_ratings:
            for w in data.get("watched_films", []):
                slug = (w.get("movie_slug") or "").strip()
                if slug and w.get("rating") is not None:
                    interactions[(user, slug)] = {
                        "user": user, "movie": slug,
                        "rating": float(w["rating"]), "text": "",
                    }

        for w in data.get("watched_films", []):
            slug = (w.get("movie_slug") or "").strip()
            if slug:
                user_seen[user].add(slug)

        for r in data.get("reviews", []):
            slug = (r.get("movie_slug") or "").strip()
            if not slug:
                continue
            user_seen[user].add(slug)
            if r.get("rating") is None:
                continue
            interactions[(user, slug)] = {
                "user": user, "movie": slug,
                "rating": float(r["rating"]),
                "text": (r.get("review_text") or "").strip(),
            }

    result = list(interactions.values())
    log(f"  {len(files)} archivos · {len(result):,} interacciones con rating "
        f"· {sum(1 for i in result if i['text']):,} con texto")
    return result, dict(user_seen)


def kcore_filter(interactions: List[Interaction], k: int) -> List[Interaction]:
    """Elimina, iterativamente, las películas con menos de k usuarios."""
    current = interactions
    while True:
        users_per_movie = defaultdict(set)
        for i in current:
            users_per_movie[i["movie"]].add(i["user"])
        kept = [i for i in current if len(users_per_movie[i["movie"]]) >= k]
        if len(kept) == len(current):
            break
        current = kept
    log(f"  K-core (k={k}): {len(current):,} interacciones · "
        f"{len({i['user'] for i in current})} usuarios · "
        f"{len({i['movie'] for i in current}):,} películas")
    return current


def _by_user(interactions: List[Interaction]) -> Dict[str, List[Interaction]]:
    groups = defaultdict(list)
    for i in interactions:
        groups[i["user"]].append(i)
    return {u: sorted(v, key=lambda x: x["movie"]) for u, v in sorted(groups.items())}


def create_hold_out(interactions, cfg: Config):
    """
    Aparta hold_out_ratio de los likes de cada usuario ANTES de todo lo demás.
    Siempre deja al menos un like en entrenamiento.
    """
    rng = random.Random(cfg.seed)
    remaining, held_out = [], []
    for user, items in _by_user(interactions).items():
        liked = [i for i in items if i["rating"] >= cfg.like_threshold]
        other = [i for i in items if i["rating"] < cfg.like_threshold]
        rng.shuffle(liked)
        n_hold = max(0, min(int(len(liked) * cfg.hold_out_ratio), len(liked) - 1))
        held_out.extend(liked[:n_hold])
        remaining.extend(liked[n_hold:] + other)
    log(f"  Held-out: {len(held_out):,} likes apartados")
    return remaining, held_out


def split_interactions(interactions, cfg: Config):
    """Partición por usuario: train_ratio / valid_ratio / resto test."""
    rng = random.Random(cfg.seed)
    train, valid, test = [], [], []
    for user, items in _by_user(interactions).items():
        items = list(items)
        rng.shuffle(items)
        n = len(items)
        n_train = max(1, int(n * cfg.train_ratio))
        n_valid = max(1, int(n * cfg.valid_ratio))
        train.extend(items[:n_train])
        valid.extend(items[n_train:n_train + n_valid])
        test.extend(items[n_train + n_valid:])
    log(f"  Partición: train {len(train):,} · valid {len(valid):,} · test {len(test):,}")
    return train, valid, test


# ─────────────────────────────────────────────────────────────────────────────
# Etapa completa
# ─────────────────────────────────────────────────────────────────────────────

def _read_bench_split(path: str, ratings: Dict[Tuple[str, str], float]) -> List[Interaction]:
    """Un archivo train/valid/test del benchmark: uid, pid, 1, timestamp (sin encabezado).
    El benchmark reemplaza el rating por 1; se recupera el original desde ratings.txt."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 2:
                continue
            u, m = parts[0], parts[1]
            out.append({"user": u, "movie": m, "rating": ratings[(u, m)], "text": ""})
    return out


def run_ml1m(cfg: Config) -> None:
    """
    Benchmark ML1M (Balloccu et al., ECIR 2023): se usa SU partición temporal
    (60 % train, 20 % valid, 20 % test por usuario), sin K-core ni hold-out
    adicionales, para que los números sean comparables con los publicados.
    El rating original (1–5) se recupera de ratings.txt para poder crear las
    relaciones LIKED/NEUTRAL/DISLIKED.
    """
    out_dir = os.path.join(cfg.run_dir, "data")
    log("── Etapa DATA (benchmark ML1M) ────────────────────────────")
    base = cfg.bench_dir
    ratings: Dict[Tuple[str, str], float] = {}
    with open(os.path.join(base, "ratings.txt"), encoding="utf-8") as f:
        next(f)
        for line in f:
            uid, pid, rating, _ = line.strip().split("\t")
            ratings[(uid, pid)] = float(rating)
    parts = {name: _read_bench_split(os.path.join(base, f"{name}.txt"), ratings)
             for name in ("train", "valid", "test")}
    if cfg.smoke_users:   # prueba de humo: los primeros N usuarios
        keep = set(sorted({i["user"] for i in parts["train"]}, key=int)[: cfg.smoke_users])
        parts = {k: [i for i in v if i["user"] in keep] for k, v in parts.items()}
    with open(os.path.join(base, "products.txt"), encoding="utf-8") as f:
        next(f)
        products = sorted({line.split("\t")[0] for line in f if line.strip()}, key=int)
    in_splits = {i["movie"] for v in parts.values() for i in v}
    catalog = sorted(in_splits if cfg.smoke_users else set(products) | in_splits, key=int)
    users = sorted({i["user"] for i in parts["train"]}, key=int)
    user_seen: Dict[str, set] = defaultdict(set)
    for i in parts["train"]:   # el benchmark solo excluye lo visto en train
        user_seen[i["user"]].add(i["movie"])

    split = {**parts, "held_out": []}
    save_json(split, os.path.join(out_dir, "split.json"))
    save_json(catalog, os.path.join(out_dir, "catalog.json"))
    save_json({u: sorted(user_seen[u]) for u in users}, os.path.join(out_dir, "user_seen.json"))
    stats = {"dataset": "ml1m", "users": len(users), "catalog": len(catalog),
             "train": len(parts["train"]), "valid": len(parts["valid"]), "test": len(parts["test"]),
             "held_out": 0,
             "train_liked": sum(1 for i in parts["train"] if i["rating"] >= cfg.like_threshold)}
    save_json(stats, os.path.join(out_dir, "stats.json"))
    log(f"  {len(users)} usuarios · catálogo {len(catalog):,} · train {stats['train']:,} · "
        f"valid {stats['valid']:,} · test {stats['test']:,}")


def run(cfg: Config) -> None:
    if cfg.dataset == "ml1m":
        return run_ml1m(cfg)
    if cfg.dataset != "letterboxd":
        raise ValueError(f"dataset desconocido: {cfg.dataset}")
    out_dir = os.path.join(cfg.run_dir, "data")
    log("── Etapa DATA ─────────────────────────────────────────────")
    movies = load_movies(cfg)
    interactions, user_seen = load_interactions(cfg)
    interactions = kcore_filter(interactions, cfg.k_core)
    remaining, held_out = create_hold_out(interactions, cfg)
    train, valid, test = split_interactions(remaining, cfg)

    # Catálogo: todas las películas con metadata más todas las que aparecen en
    # alguna partición. Antes, una película del held-out sin metadata y sin
    # otra interacción no existía como entidad y se descartaba de la
    # evaluación; ahora está en el catálogo de ambos modelos.
    in_splits = {i["movie"] for part in (train, valid, test, held_out) for i in part}
    with_meta = {k for k, m in movies.items() if m.get("found")}
    catalog = sorted(in_splits | with_meta)
    if cfg.smoke_users:   # prueba de humo: solo las películas de esos usuarios
        catalog = sorted(in_splits)
    users = sorted({i["user"] for i in train})

    split = {"train": train, "valid": valid, "test": test, "held_out": held_out}
    save_json(split, os.path.join(out_dir, "split.json"))
    save_json(catalog, os.path.join(out_dir, "catalog.json"))
    save_json({u: sorted(user_seen.get(u, set())) for u in users},
              os.path.join(out_dir, "user_seen.json"))

    stats = {
        "users": len(users),
        "catalog": len(catalog),
        "movies_with_metadata": len(with_meta),
        "movies_only_in_interactions": len(in_splits - with_meta),
        "interactions_after_kcore": len(interactions),
        "train": len(train), "valid": len(valid), "test": len(test),
        "held_out": len(held_out),
        "train_with_text": sum(1 for i in train if i["text"]),
    }
    save_json(stats, os.path.join(out_dir, "stats.json"))
    log(f"  Catálogo: {len(catalog):,} películas · {len(users)} usuarios")


def load_split(cfg: Config) -> Tuple[Dict, List[str], Dict[str, List[str]]]:
    base = os.path.join(cfg.run_dir, "data")
    with open(os.path.join(base, "split.json"), encoding="utf-8") as f:
        split = json.load(f)
    with open(os.path.join(base, "catalog.json"), encoding="utf-8") as f:
        catalog = json.load(f)
    with open(os.path.join(base, "user_seen.json"), encoding="utf-8") as f:
        user_seen = json.load(f)
    return split, catalog, user_seen
