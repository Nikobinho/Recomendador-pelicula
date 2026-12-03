"""
explain.py — Etapa 6: recomendación + explicación con Graph-RAG.

Diferencia con recommend.py: antes la "evidencia" se armaba mirando la
metadata de TMDB y TODAS las reseñas del usuario (incluidas las de test),
sin consultar el grafo. Ahora toda la evidencia sale del grafo entrenado:

  1. Recuperación: caminos del grafo de TRAIN que unen al usuario con la
     película recomendada:
        usuario ─USER_LIKED→ película vista ─ATRIBUTO→ x ←ATRIBUTO─ recomendada
        usuario ─USER_LIKED→ película vista ←SIMILAR_GENRE─ recomendada
  2. Orden: cada camino se puntúa con el producto de los pesos de atención
     de sus aristas (promedio de las capas). Así la explicación refleja lo
     que el modelo usó para propagar, como en el análisis de caso del paper
     de KGAT.
  3. Evidencia: los caminos más el texto de la reseña (nodo reseña de train)
     que el usuario escribió sobre la película del camino.
  4. Sin caminos no se inventa: el sistema lo declara y no llama al LLM.

Parámetros (todos en config.py, sección Graph-RAG, y copiados en cada salida
bajo "parameters"): explain_top_k, explain_max_paths, explain_max_per_type,
explain_max_per_seen, explain_review_chars, llm_backend, llm_temperature,
llm_max_tokens. Ninguno se entrena: el único componente aprendido que se usa
es la atención de KGAT para ordenar los caminos.

Las claves de API se leen SOLO de variables de entorno
(GROQ_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY).

Uso: python run_pipeline.py --config ... --stages explain --user kurstboy
Salida: runs/<nombre>/recommendations/<usuario>.json
"""
from __future__ import annotations

import os
import textwrap
import time
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
import torch

from .config import Config
from .data import load_movies, load_split
from .graph import load_graph, review_entity
from .model import build_model
from .utils import get_device, log, require, save_json

ATTRIBUTE_LABEL = {
    "DIRECTED_BY": "Director compartido",
    "HAS_ACTOR": "Actor compartido",
    "HAS_KEYWORD": "Temática compartida",
    "HAS_GENRE": "Género compartido",
}
# Parámetros del Graph-RAG que quedan registrados en cada salida.
PARAM_FIELDS = ("explain_top_k", "explain_max_paths", "explain_max_per_type", "explain_max_per_seen",
                "explain_review_chars", "llm_backend", "llm_temperature", "llm_max_tokens")


class GraphExplainer:
    def __init__(self, cfg: Config):
        require(os.path.join(cfg.run_dir, "model", "best_model.pt"), "train")
        if cfg.model != "kgat":
            raise SystemExit("La etapa explain usa la atención de KGAT; no aplica a model=lightgcn.")
        self.cfg = cfg
        self.device = get_device(cfg.device)
        triples, self.entities, self.relations, self.reviews = load_graph(cfg)
        self.split, self.catalog, self.user_seen = load_split(cfg)
        self.movies = load_movies(cfg)
        self.index = {e: i for i, e in enumerate(self.entities)}
        self.rel_id = {r: i for i, r in enumerate(self.relations)}

        _, self.model = build_model(len(self.entities), len(self.relations), cfg, self.device)
        state = torch.load(os.path.join(cfg.run_dir, "model", "best_model.pt"), map_location=self.device)
        self.model.load_state_dict(state)
        self.model.eval()

        t = torch.as_tensor(triples, dtype=torch.long, device=self.device)
        emb, attn = self.model.forward_with_attention(torch.stack([t[:, 0], t[:, 2]]), t[:, 1])
        self.emb = emb
        weight = torch.stack(attn).mean(0).cpu().numpy()   # atención promedio de las capas

        # Aristas salientes por cabeza con su peso: out[h][rel] = {cola: peso}
        self.out: Dict[int, Dict[int, Dict[int, float]]] = defaultdict(lambda: defaultdict(dict))
        for (h, r, tl), w in zip(triples.tolist(), weight.tolist()):
            if not self.relations[r].endswith("_INV"):
                self.out[h][r][tl] = w
        self.movie_ids = np.array([self.index[f"movie::{m}"] for m in self.catalog])

    # ── utilidades de nombres ────────────────────────────────────────────
    def title(self, movie_key: str) -> str:
        meta = self.movies.get(movie_key) or {}
        year = meta.get("year") or ""
        return f"{meta.get('title') or movie_key}" + (f" ({year})" if year else "")

    def name(self, entity: str) -> str:
        kind, _, value = entity.partition("::")
        return self.title(value) if kind == "movie" else value

    # ── recomendación ────────────────────────────────────────────────────
    def recommend(self, user: str, k: int) -> List[Dict]:
        u = self.index[f"user::{user}"]
        scores = (self.emb[u] @ self.emb[torch.as_tensor(self.movie_ids, device=self.device)].t()).cpu().numpy()
        seen = set(self.user_seen.get(user, [])) | {i["movie"] for i in self.split["train"] if i["user"] == user}
        order = np.argsort(-scores)
        recs = []
        for c in order:
            if self.catalog[c] in seen:
                continue
            recs.append({"movie": self.catalog[c], "score": float(scores[c])})
            if len(recs) == k:
                break
        return recs

    # ── recuperación de caminos ──────────────────────────────────────────
    def paths(self, user: str, movie_key: str) -> List[Dict]:
        u = self.index[f"user::{user}"]
        m = self.index[f"movie::{movie_key}"]
        if "USER_LIKED" in self.rel_id:
            liked = self.out[u].get(self.rel_id["USER_LIKED"], {})   # películas que le gustaron (train)
        else:   # grafo con una sola relación: se filtra por rating de train
            liked_keys = {i["movie"] for i in self.split["train"]
                          if i["user"] == user and i["rating"] >= self.cfg.like_threshold}
            liked = {t: w for t, w in self.out[u].get(self.rel_id["INTERACT"], {}).items()
                     if self.entities[t][7:] in liked_keys}
        target_attrs = {r: self.out[m].get(r, {}) for r in (self.rel_id.get(n) for n in ATTRIBUTE_LABEL)
                        if r is not None}
        similar_rel = self.rel_id.get("SIMILAR_GENRE")
        target_similar = self.out[m].get(similar_rel, {}) if similar_rel is not None else {}

        found = []
        for seen_id, w_user in liked.items():
            seen_key = self.entities[seen_id][7:]
            if seen_id in target_similar:
                found.append({"type": "SIMILAR_GENRE", "via": None, "seen": seen_key,
                              "score": w_user * target_similar[seen_id]})
            for r, attrs in target_attrs.items():
                seen_attrs = self.out[seen_id].get(r, {})
                for a in seen_attrs.keys() & attrs.keys():
                    found.append({"type": self.relations[r], "via": self.entities[a], "seen": seen_key,
                                  "score": w_user * seen_attrs[a] * attrs[a]})

        found.sort(key=lambda p: -p["score"])
        chosen, per_type, used_seen = [], defaultdict(int), defaultdict(int)
        for p in found:
            if (per_type[p["type"]] >= self.cfg.explain_max_per_type.get(p["type"], 2)
                    or used_seen[p["seen"]] >= self.cfg.explain_max_per_seen):
                continue
            per_type[p["type"]] += 1
            used_seen[p["seen"]] += 1
            chosen.append(p)
            if len(chosen) == self.cfg.explain_max_paths:
                break
        for p in chosen:
            p["rating"] = self._train_rating(user, p["seen"])
            review = self.reviews.get(review_entity(user, p["seen"]))
            p["review"] = review["text"][: self.cfg.explain_review_chars] if review else None
            p["text"] = self._describe(p)
        return chosen

    def _train_rating(self, user: str, movie_key: str) -> Optional[float]:
        for i in self.split["train"]:
            if i["user"] == user and i["movie"] == movie_key:
                return i["rating"]
        return None

    def _describe(self, p: Dict) -> str:
        seen = f"'{self.title(p['seen'])}'"
        rating = f", que calificaste con {p['rating']}" if p.get("rating") else ""
        if p["type"] == "SIMILAR_GENRE":
            return f"Comparte géneros con {seen}{rating}"
        return f"{ATTRIBUTE_LABEL[p['type']]}: {self.name(p['via'])} (también en {seen}{rating})"

    # ── prompt y LLM ─────────────────────────────────────────────────────
    def prompt(self, user: str, movie_key: str, rank: int, paths: List[Dict]) -> str:
        meta = self.movies.get(movie_key) or {}
        evidence = "\n".join(f"  - {p['text']}" for p in paths)
        reviews = "\n".join(
            f"  - Sobre '{self.title(p['seen'])}': \"{p['review']}\"" for p in paths if p.get("review"))
        return f"""Eres un recomendador cinematográfico. Explica al usuario @{user} por qué se le recomienda una película.

PELÍCULA RECOMENDADA (#{rank}): {self.title(movie_key)}
Director: {", ".join(meta.get("directors") or []) or "desconocido"}
Géneros: {", ".join(meta.get("genres") or []) or "desconocidos"}
Sinopsis: {meta.get("overview") or "sin sinopsis"}

EVIDENCIA DEL GRAFO (caminos que unen al usuario con la película, ordenados por importancia):
{evidence}

RESEÑAS DEL USUARIO QUE APARECEN EN ESOS CAMINOS:
{reviews or "  (el usuario no escribió reseña sobre esas películas)"}

INSTRUCCIONES:
- Escribe 2 o 3 párrafos en español, en segunda persona, como un cinéfilo que conversa.
- Cada afirmación sobre los gustos del usuario debe apoyarse en la evidencia o en sus reseñas de arriba.
- No inventes conexiones, películas ni opiniones que no estén en la evidencia.
- No menciones puntajes ni términos técnicos."""

    def call_llm(self, prompt: str):
        import requests
        backend = self.cfg.llm_backend
        temp, max_tok = self.cfg.llm_temperature, self.cfg.llm_max_tokens
        if backend == "none":
            return "(LLM desactivado: solo se muestran los caminos del grafo)", None
        if backend == "groq":
            key, model = os.environ.get("GROQ_API_KEY"), self.cfg.groq_model
            url = "https://api.groq.com/openai/v1/chat/completions"
            headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
            body = {"model": model, "max_tokens": max_tok, "temperature": temp,
                    "messages": [{"role": "user", "content": prompt}]}
            parse = lambda j: j["choices"][0]["message"]["content"]
        elif backend == "claude":
            key, model = os.environ.get("ANTHROPIC_API_KEY"), self.cfg.claude_model
            url = "https://api.anthropic.com/v1/messages"
            headers = {"x-api-key": key, "anthropic-version": "2023-06-01",
                       "content-type": "application/json"}
            body = {"model": model, "max_tokens": max_tok, "temperature": temp,
                    "messages": [{"role": "user", "content": prompt}]}
            parse = lambda j: j["content"][0]["text"]
        elif backend == "gemini":
            key, model = os.environ.get("GEMINI_API_KEY"), self.cfg.gemini_model
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
            headers = {"Content-Type": "application/json"}
            body = {"contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {"maxOutputTokens": max_tok, "temperature": temp}}
            parse = lambda j: j["candidates"][0]["content"]["parts"][0]["text"]
        else:
            raise ValueError(f"llm_backend desconocido: {backend}")
        if not key:
            return f"[Falta la variable de entorno de la clave para {backend}]", model
        for attempt in range(3):
            r = requests.post(url, headers=headers, json=body, timeout=60)
            if r.status_code == 200:
                return parse(r.json()), model
            if r.status_code in (429, 529):
                time.sleep(15 * (attempt + 1))
                continue
            return f"[Error {backend} {r.status_code}]: {r.text[:300]}", model
        return f"[{backend} no respondió tras 3 intentos]", model

    # ── flujo completo para un usuario ───────────────────────────────────
    def explain_user(self, user: str) -> Dict:
        if f"user::{user}" not in self.index:
            raise SystemExit(f"El usuario {user} no está en el grafo de esta corrida.")
        results = []
        for rank, rec in enumerate(self.recommend(user, self.cfg.explain_top_k), start=1):
            paths = self.paths(user, rec["movie"])
            item = {"rank": rank, "movie": rec["movie"], "title": self.title(rec["movie"]),
                    "score": rec["score"], "graph_paths": paths}
            if paths:
                item["explanation"], item["llm_model"] = self.call_llm(
                    self.prompt(user, rec["movie"], rank, paths))
            else:
                item["explanation"] = ("No hay caminos en el grafo que unan tu historial con esta "
                                       "película; el sistema no genera una justificación sin evidencia.")
                item["llm_model"] = None
            results.append(item)
            log(f"  #{rank} {item['title']} · {len(paths)} caminos")
            # Mostrar en la terminal los caminos y la explicación
            top = paths[0]["score"] if paths else 1.0
            for p in paths:
                print(f"      · {p['text']}  (peso relativo {p['score'] / top:.2f})")
            for parrafo in item["explanation"].split("\n"):
                if parrafo.strip():
                    print(textwrap.fill(parrafo.strip(), width=100,
                                        initial_indent="    ", subsequent_indent="    "))
            print()
        out = {"user": user, "run": self.cfg.run_name,
               "parameters": {f: getattr(self.cfg, f) for f in PARAM_FIELDS},
               "recommendations": results}
        save_json(out, os.path.join(self.cfg.run_dir, "recommendations", f"{user}.json"), indent=2)
        return out


def run(cfg: Config, users: List[str]) -> None:
    log("── Etapa EXPLAIN ──────────────────────────────────────────")
    explainer = GraphExplainer(cfg)
    for user in users:
        explainer.explain_user(user)
