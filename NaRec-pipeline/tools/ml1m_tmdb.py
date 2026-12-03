"""
ml1m_tmdb.py — Texto de las películas del benchmark ML1M desde TMDB (se corre UNA vez).

El benchmark ML1M de Balloccu et al. (ECIR 2023) trae el grafo de DBpedia pero
no la sinopsis de las películas. Para inicializar las películas con SBERT igual
que en el dataset propio, este script busca cada película de products.txt en
TMDB por título y año y guarda sinopsis, palabras clave, géneros y directores
en el mismo formato que data/movies/movies_slug_clean.json.

La clave se toma de la variable de entorno TMDB_API_KEY; si no está definida,
se lee del scraper de TMDB del proyecto
(../recoleccion/MovieScrapper/tmdb_movies_scraper.py), sin copiarla ni mostrarla.

Uso (desde la carpeta NaRec-pipeline, con el entorno virtual activado):
    python tools/ml1m_tmdb.py

Opciones:
    --bench-dir  carpeta del benchmark (por defecto data/benchmark/ml1m/preprocessed)
    --out        archivo de salida (por defecto data/benchmark/ml1m/movies_tmdb.json)
    --limit N    solo las primeras N películas (para probar)
    --key-file   archivo .py de donde leer la clave si no hay variable de entorno

Se guarda el avance cada 50 películas: si se corta, al volver a correrlo
continúa donde quedó.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

TMDB = "https://api.themoviedb.org/3"
MAX_ACTORS, MAX_KEYWORDS = 10, 20
ARTICLES = {"the", "a", "an", "la", "le", "les", "l'", "il", "el", "los", "las", "das", "der", "die", "den", "det", "lo"}


PLACEHOLDER = "PON_TU_API_KEY_AQUI"


def key_from_file(path: str):
    """Lee el valor por defecto de TMDB_API_KEY en el scraper del proyecto (sin imprimirlo)."""
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        m = re.search(r"""TMDB_API_KEY\s*=\s*os\.environ\.get\(\s*["']TMDB_API_KEY["']\s*,\s*["']([^"']+)["']""", f.read())
    return m.group(1) if m and m.group(1) != PLACEHOLDER else None


def get(path: str, params: dict, key: str):
    params = {**params, "api_key": key}
    url = f"{TMDB}{path}?{urllib.parse.urlencode(params)}"
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=15) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(int(e.headers.get("Retry-After", 5)))
                continue
            if e.code == 401:
                sys.exit("TMDB rechazó la clave (401). Revisa la variable TMDB_API_KEY.")
            if e.code == 404:
                return None
            time.sleep(2 ** attempt)
        except (urllib.error.URLError, TimeoutError):
            time.sleep(2 ** attempt)
    return None


def fix_article(title: str) -> str:
    """'American President, The' → 'The American President'."""
    m = re.match(r"^(.*), (\w+'?)$", title.strip())
    if m and m.group(2).lower() in ARTICLES:
        sep = "" if m.group(2).endswith("'") else " "
        return f"{m.group(2)}{sep}{m.group(1)}"
    return title.strip()


def parse_name(name: str):
    """'City of Lost Children, The (Cité des enfants perdus, La) (1995)' →
    ('The City of Lost Children', ['La Cité des enfants perdus'], '1995')."""
    m = re.match(r"^(.*)\((\d{4})\)\s*$", name.strip())
    title, year = (m.group(1).strip(), m.group(2)) if m else (name.strip(), "")
    alts = [fix_article(a) for a in re.findall(r"\(([^()]*)\)", title)]
    main = fix_article(re.sub(r"\s*\([^()]*\)", "", title))
    return main, [a for a in alts if a and not a.lower().startswith("a.k.a")], year


def search(title: str, year: str, key: str):
    for params in ({"query": title, "year": year}, {"query": title}):
        if not params["query"] or ("year" in params and not year):
            continue
        data = get("/search/movie", {**params, "include_adult": "false"}, key)
        results = (data or {}).get("results") or []
        if not results:
            continue
        if "year" in params:
            return results[0]["id"]
        for r in results[:5]:   # sin año: el primero con año a ±1
            y = (r.get("release_date") or "")[:4]
            if y.isdigit() and year and abs(int(y) - int(year)) <= 1:
                return r["id"]
    return None


def details(tmdb_id: int, key: str):
    d = get(f"/movie/{tmdb_id}", {"language": "en-US", "append_to_response": "credits,keywords"}, key)
    if not d:
        return None
    crew, cast = d.get("credits", {}).get("crew", []), d.get("credits", {}).get("cast", []) or []
    return {
        "tmdb_id": d.get("id"), "imdb_id": d.get("imdb_id"),
        "title": (d.get("title") or "").strip(), "year": (d.get("release_date") or "")[:4],
        "overview": (d.get("overview") or "").strip(),
        "genres": [g["name"] for g in d.get("genres") or [] if g.get("name")],
        "directors": [p["name"] for p in crew if p.get("job") == "Director" and p.get("name")],
        "actors": [p["name"] for p in cast[:MAX_ACTORS] if p.get("name")],
        "keywords": [k["name"] for k in (d.get("keywords", {}).get("keywords") or [])[:MAX_KEYWORDS] if k.get("name")],
        "tmdb_votes": d.get("vote_count"),
        "found": True,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Sinopsis y keywords de TMDB para el benchmark ML1M")
    ap.add_argument("--bench-dir", default="data/benchmark/ml1m/preprocessed")
    ap.add_argument("--out", default="data/benchmark/ml1m/movies_tmdb.json")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--key-file", default=os.path.join("..", "recoleccion", "MovieScrapper", "tmdb_movies_scraper.py"))
    args = ap.parse_args()

    key = os.environ.get("TMDB_API_KEY")
    if key:
        print("Clave de TMDB: variable de entorno TMDB_API_KEY")
    else:
        key = key_from_file(args.key_file)
        if not key:
            sys.exit(f"No hay clave de TMDB: define TMDB_API_KEY o revisa {args.key_file}")
        print(f"Clave de TMDB: tomada de {args.key_file}")
    with open(os.path.join(args.bench_dir, "products.txt"), encoding="utf-8", newline="") as f:
        products = list(csv.DictReader(f, delimiter="\t"))
    if args.limit:
        products = products[: args.limit]

    out = {}
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            out = json.load(f)
    todo = [p for p in products if p["pid"] not in out]
    print(f"{len(products)} películas · {len(out)} ya listas · {len(todo)} por buscar")

    def save():
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)

    for n, p in enumerate(todo, 1):
        main_title, alts, year = parse_name(p["name"])
        tmdb_id = None
        for t in [main_title, *alts]:
            tmdb_id = search(t, year, key)
            if tmdb_id:
                break
        meta = details(tmdb_id, key) if tmdb_id else None
        out[p["pid"]] = meta or {"title": main_title, "year": year, "found": False}
        out[p["pid"]]["ml1m_name"] = p["name"]
        if n % 50 == 0:
            save()
            print(f"  {n}/{len(todo)}")
        time.sleep(0.05)
    save()

    found = sum(1 for m in out.values() if m.get("found"))
    with_text = sum(1 for m in out.values() if m.get("found") and (m.get("overview") or m.get("keywords")))
    print(f"Listo: {found}/{len(out)} encontradas en TMDB · {with_text} con sinopsis o keywords → {args.out}")
    missing = [m["ml1m_name"] for m in out.values() if not m.get("found")]
    if missing:
        print("No encontradas (quedan con vector inicial al azar):", ", ".join(missing[:20]),
              "…" if len(missing) > 20 else "")


if __name__ == "__main__":
    main()
