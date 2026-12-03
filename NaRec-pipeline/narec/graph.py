"""
graph.py — Etapa 2: construcción del grafo de conocimiento colaborativo (CKG).

Parte colaborativa (solo interacciones de TRAIN):
    usuario ─USER_LIKED / USER_NEUTRAL / USER_DISLIKED→ película
             (o una sola relación INTERACT, para el KGAT original)
    usuario ─WROTE→ reseña ─ABOUT→ película           (si use_review_nodes)

Parte de conocimiento (metadata de TMDB, todas las películas del catálogo):
    película ─DIRECTED_BY / HAS_ACTOR / HAS_GENRE / HAS_KEYWORD→ atributo
    película ─SIMILAR_GENRE→ película                 (si use_similar_genre)

Dirección: la cabeza RECIBE información de la cola durante la propagación.
El usuario recibe de sus películas y de sus reseñas; la reseña recibe de su
película; la película recibe de sus atributos y de sus similares. Con
add_inverse_relations=True se agrega además cada arista al revés, como hace
el paper de KGAT; así la película también recibe de los usuarios.

Las reseñas de validación, test y held-out NUNCA entran al grafo: una reseña
revela que el usuario vio la película, que es justamente lo que se evalúa.

Salidas en runs/<nombre>/graph/:
    triples.npy     (n_aristas, 3) con cabeza, relación, cola
    entities.json   nombre de cada entidad; su posición es su id
    relations.json  nombre de cada relación; su posición es su id
    reviews.json    {entidad_reseña: {user, movie, rating, text}}
    stats.json
"""
from __future__ import annotations

import os
from collections import Counter, defaultdict
from typing import Dict, List

import numpy as np

from .config import Config
from .data import load_movies, load_split
from .utils import log, save_json

USER_RELS = ("USER_LIKED", "USER_NEUTRAL", "USER_DISLIKED")
KG_RELS = ("DIRECTED_BY", "HAS_ACTOR", "HAS_GENRE", "HAS_KEYWORD")


def review_entity(user: str, movie: str) -> str:
    return f"review::{user}::{movie}"


def relation_names(cfg: Config) -> List[str]:
    if cfg.interaction_relations == "single":
        names = ["INTERACT", *KG_RELS]
    elif cfg.interaction_relations == "rating":
        names = [*USER_RELS, *KG_RELS]
    else:
        raise ValueError(f"interaction_relations desconocido: {cfg.interaction_relations}")
    if cfg.use_similar_genre:
        names.append("SIMILAR_GENRE")
    if cfg.use_review_nodes:
        names += ["WROTE", "ABOUT"]
    if cfg.add_inverse_relations:
        names += [f"{n}_INV" for n in names]
    return names


def rating_relation(rating: float, cfg: Config) -> str:
    if cfg.interaction_relations == "single":
        return "INTERACT"
    if rating >= cfg.like_threshold:
        return "USER_LIKED"
    if rating >= cfg.dislike_threshold:
        return "USER_NEUTRAL"
    return "USER_DISLIKED"


def _similar_genre_edges(catalog, movies, cfg: Config):
    """
    Película → película cuando comparten al menos min_genres_for_similar
    géneros. Orden total (géneros compartidos, popularidad, nombre) para que
    el grafo sea reproducible, con tope de aristas salientes y entrantes para
    que ninguna película se vuelva un hub. Misma regla que la versión anterior.
    """
    genres = {m: set(movies[m].get("genres") or []) - {""} for m in catalog
              if m in movies and movies[m].get("found")}
    by_genre = defaultdict(list)
    for m in sorted(genres):
        for g in genres[m]:
            by_genre[g].append(m)
    popularity = {}
    for m in genres:
        try:
            popularity[m] = float(movies[m].get("tmdb_votes") or 0)
        except (TypeError, ValueError):
            popularity[m] = 0.0

    incoming = defaultdict(int)
    edges = []
    for m in sorted(genres):
        mine = genres[m]
        if len(mine) < cfg.min_genres_for_similar:
            continue
        shared = defaultdict(int)
        for g in sorted(mine):
            for other in by_genre[g]:
                if other != m:
                    shared[other] += 1
        candidates = [(o, s) for o, s in shared.items() if s >= cfg.min_genres_for_similar]
        candidates.sort(key=lambda x: (-x[1], -popularity.get(x[0], 0.0), x[0]))
        taken = 0
        for other, _ in candidates:
            if taken >= cfg.max_similar_out:
                break
            if incoming[other] >= cfg.max_similar_in:
                continue
            edges.append((m, other))
            incoming[other] += 1
            taken += 1
    return edges


def run_ml1m(cfg: Config) -> None:
    """
    CKG sobre el benchmark ML1M (Balloccu et al., ECIR 2023).

    Parte colaborativa (solo train): usuario ─USER_LIKED/NEUTRAL/DISLIKED→ película
        (o INTERACT), con el rating original de MovieLens.
    Parte de conocimiento: las tripletas de DBpedia del benchmark (kg_final.txt,
        11 relaciones: director, actores, guionista, categoría, etc.) y
        película ─HAS_GENRE→ género con el género de products.txt.
    SIMILAR_GENRE no se usa: en el benchmark cada película tiene un solo género
    y la regla del CKG pide al menos min_genres_for_similar géneros en común.
    ML1M no tiene reseñas, así que tampoco hay nodos reseña.
    """
    import csv
    log("── Etapa GRAPH (benchmark ML1M) ───────────────────────────")
    split, catalog, _ = load_split(cfg)
    base = cfg.bench_dir
    if cfg.use_similar_genre:
        log("  SIMILAR_GENRE se omite en ML1M (un solo género por película)")
    if cfg.use_review_nodes:
        log("  ML1M no tiene reseñas: no se crean nodos reseña")

    def read_tsv(name):
        with open(os.path.join(base, name), encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f, delimiter="\t"))

    kg_rel_names = {r["id"]: r["name"].upper() for r in read_tsv("r_map.txt")}
    eid2pid = {r["eid"]: r["pid"] for r in read_tsv("i2kg_map.txt")}
    genres = {r["pid"]: r["genre"] for r in read_tsv("products.txt")}

    inter = ["INTERACT"] if cfg.interaction_relations == "single" else list(USER_RELS)
    names = inter + sorted(set(kg_rel_names.values())) + ["HAS_GENRE"]
    if cfg.add_inverse_relations:
        names += [f"{n}_INV" for n in names]
    rid = {n: i for i, n in enumerate(names)}

    entities: List[str] = []
    eid: Dict[str, int] = {}

    def get(name: str) -> int:
        if name not in eid:
            eid[name] = len(entities)
            entities.append(name)
        return eid[name]

    for u in sorted({i["user"] for i in split["train"]}, key=int):
        get(f"user::{u}")
    for m in catalog:
        get(f"movie::{m}")
    in_catalog = set(catalog)

    triples: List[tuple] = []
    for i in sorted(split["train"], key=lambda x: (int(x["user"]), int(x["movie"]))):
        triples.append((eid[f"user::{i['user']}"], rid[rating_relation(i["rating"], cfg)], eid[f"movie::{i['movie']}"]))

    skipped = 0
    for row in read_tsv("kg_final.txt"):
        h, r, t = row["entity_head"], row["relation"], row["entity_tail"]
        h_name = f"movie::{eid2pid[h]}" if h in eid2pid else None
        if h_name is None or eid2pid[h] not in in_catalog:
            skipped += 1
            continue
        t_name = f"movie::{eid2pid[t]}" if t in eid2pid else f"dbpedia::{t}"
        if t_name.startswith("movie::") and eid2pid[t] not in in_catalog:
            skipped += 1
            continue
        triples.append((eid[h_name], rid[kg_rel_names[r]], get(t_name)))
    for m in catalog:
        g = genres.get(m)
        if g:
            triples.append((eid[f"movie::{m}"], rid["HAS_GENRE"], get(f"genre::{g}")))
    if skipped:
        log(f"  {skipped:,} tripletas fuera del catálogo se descartan")

    if cfg.add_inverse_relations:
        triples.extend([(t, rid[f"{names[r]}_INV"], h) for h, r, t in list(triples)])
    _save(cfg, entities, triples, names, {})


def run(cfg: Config) -> None:
    if cfg.dataset == "ml1m":
        return run_ml1m(cfg)
    log("── Etapa GRAPH ────────────────────────────────────────────")
    split, catalog, _ = load_split(cfg)
    movies = load_movies(cfg)
    train = split["train"]

    rel_names = relation_names(cfg)
    base_rels = [n for n in rel_names if not n.endswith("_INV")]
    rid = {n: i for i, n in enumerate(rel_names)}

    # ── Entidades en orden fijo ────────────────────────────────────────────
    entities: List[str] = []
    eid: Dict[str, int] = {}

    def get(name: str) -> int:
        if name not in eid:
            eid[name] = len(entities)
            entities.append(name)
        return eid[name]

    users = sorted({i["user"] for i in train})
    for u in users:
        get(f"user::{u}")
    for m in catalog:
        get(f"movie::{m}")

    triples: List[tuple] = []

    # ── Parte colaborativa: SOLO train ─────────────────────────────────────
    reviews = {}
    for inter in sorted(train, key=lambda x: (x["user"], x["movie"])):
        u = eid[f"user::{inter['user']}"]
        m = eid[f"movie::{inter['movie']}"]
        triples.append((u, rid[rating_relation(inter["rating"], cfg)], m))
        if cfg.use_review_nodes and inter["text"]:
            name = review_entity(inter["user"], inter["movie"])
            r = get(name)
            triples.append((u, rid["WROTE"], r))
            triples.append((r, rid["ABOUT"], m))
            reviews[name] = {"user": inter["user"], "movie": inter["movie"],
                             "rating": inter["rating"], "text": inter["text"]}

    # ── Parte de conocimiento: metadata de todas las películas ─────────────
    fields = {"DIRECTED_BY": ("directors", "director"),
              "HAS_ACTOR": ("actors", "actor"),
              "HAS_GENRE": ("genres", "genre"),
              "HAS_KEYWORD": ("keywords", "keyword")}
    for m_key in catalog:
        meta = movies.get(m_key)
        if not meta or not meta.get("found"):
            continue
        m = eid[f"movie::{m_key}"]
        for rel, (field, prefix) in fields.items():
            for value in meta.get(field) or []:
                if value:
                    triples.append((m, rid[rel], get(f"{prefix}::{value}")))

    if cfg.use_similar_genre:
        for a, b in _similar_genre_edges(catalog, movies, cfg):
            triples.append((eid[f"movie::{a}"], rid["SIMILAR_GENRE"], eid[f"movie::{b}"]))

    if cfg.add_inverse_relations:
        inverse = [(t, rid[f"{rel_names[r]}_INV"], h) for h, r, t in triples]
        triples.extend(inverse)

    _save(cfg, entities, triples, rel_names, reviews)


def _save(cfg: Config, entities: List[str], triples: List[tuple], rel_names: List[str], reviews: Dict) -> None:
    base_rels = [n for n in rel_names if not n.endswith("_INV")]
    arr = np.asarray(triples, dtype=np.int64)
    out_dir = os.path.join(cfg.run_dir, "graph")
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "triples.npy"), arr)
    save_json(entities, os.path.join(out_dir, "entities.json"), indent=None)
    save_json(rel_names, os.path.join(out_dir, "relations.json"))
    save_json(reviews, os.path.join(out_dir, "reviews.json"), indent=None)

    per_rel = Counter(arr[:, 1].tolist())
    per_type = Counter(e.split("::", 1)[0] for e in entities)
    stats = {
        "entities": len(entities),
        "entities_by_type": dict(per_type),
        "triples": int(len(arr)),
        "triples_by_relation": {rel_names[r]: int(c) for r, c in sorted(per_rel.items())},
        "relations": rel_names,
        "review_nodes": len(reviews),
    }
    save_json(stats, os.path.join(out_dir, "stats.json"))
    log(f"  {len(entities):,} entidades · {len(arr):,} tripletas · "
        f"{len(rel_names)} relaciones · {len(reviews):,} nodos reseña")
    for name in base_rels:
        log(f"    {name:<15} {stats['triples_by_relation'].get(name, 0):>10,}")


def load_graph(cfg: Config):
    from .utils import load_json
    base = os.path.join(cfg.run_dir, "graph")
    triples = np.load(os.path.join(base, "triples.npy"))
    entities = load_json(os.path.join(base, "entities.json"))
    relations = load_json(os.path.join(base, "relations.json"))
    reviews = load_json(os.path.join(base, "reviews.json"))
    return triples, entities, relations, reviews
