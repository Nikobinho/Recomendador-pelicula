"""
tmdb_user_movies_scraper.py
Scraper de metadata para películas de usuarios (Letterboxd slugs → TMDB)
Proyecto: Recomendador de Películas Narrativo con LLMs
Autor: Nicolás Barraza — PUCV

Instalación:
    pip install requests

Qué hace:
    Lee todos los reviews/*.json, extrae los slugs únicos de películas
    que los usuarios reseñaron, y busca su metadata en TMDB por título + año.
    Estas son las películas que PUEDEN ser recomendadas (tienen interacciones).

Salidas:
    data/movies/movies_users.json          ← metadata de películas de usuarios
    data/movies/movies_users_progress.json ← checkpoint
"""

import os
import json
import time
import random
import requests
from typing import Optional, Dict

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURACIÓN
# ─────────────────────────────────────────────────────────────────────────────

TMDB_API_KEY  = os.environ.get("TMDB_API_KEY", "")
TMDB_BASE     = "https://api.themoviedb.org/3"

REVIEWS_DIR   = "C:/Users/Nicob/Desktop/Graph-test/data/letterboxd_scraped/reviews"
OUTPUT_FILE   = "C:/Users/Nicob/Downloads/MovieScrapper/data/movies/movies_users.json"
PROGRESS_FILE = "C:/Users/Nicob/Downloads/MovieScrapper/data/movies/movies_users_progress.json"

MAX_ACTORS   = 5
MAX_KEYWORDS = 10

RATE_LIMIT_MIN = 0.28
RATE_LIMIT_MAX = 0.45
MAX_RETRIES    = 3


# ─────────────────────────────────────────────────────────────────────────────
# PASO 1 — Extraer slugs únicos de reviews/*.json
# ─────────────────────────────────────────────────────────────────────────────

def extract_user_movies() -> Dict[str, Dict]:
    """
    Lee todos los reviews de usuarios y extrae películas únicas.
    Retorna { slug: { slug, title, year } }
    """
    movies = {}
    files  = [f for f in os.listdir(REVIEWS_DIR) if f.endswith(".json")]
    print(f"  📂 Leyendo {len(files)} archivos de usuarios...")

    for filename in files:
        try:
            with open(os.path.join(REVIEWS_DIR, filename), encoding="utf-8") as f:
                data = json.load(f)
            for review in data.get("reviews", []):
                slug = (review.get("movie_slug") or "").strip()
                if not slug or slug in movies:
                    continue
                movies[slug] = {
                    "slug":  slug,
                    "title": (review.get("movie_title") or "").strip(),
                    "year":  str(review.get("movie_year") or "").strip(),
                }
        except Exception as e:
            print(f"  ⚠️  Error en {filename}: {e}")

    print(f"  → {len(movies):,} películas únicas de usuarios")
    return movies


# ─────────────────────────────────────────────────────────────────────────────
# HTTP
# ─────────────────────────────────────────────────────────────────────────────

def _get(session: requests.Session, url: str, params: dict) -> Optional[dict]:
    params = dict(params)
    params["api_key"] = TMDB_API_KEY
    for attempt in range(MAX_RETRIES):
        try:
            r = session.get(url, params=params, timeout=10)
            if r.status_code == 429:
                wait = int(r.headers.get("Retry-After", 10))
                print(f"\n    ⏳ Rate limit — esperando {wait}s...", end="", flush=True)
                time.sleep(wait)
                continue
            r.raise_for_status()
            return r.json()
        except requests.exceptions.RequestException as e:
            if attempt < MAX_RETRIES - 1:
                time.sleep(2 ** attempt)
            else:
                print(f"\n    ⚠️  Error: {e}")
                return None
    return None


# ─────────────────────────────────────────────────────────────────────────────
# BUSCAR Y OBTENER DETALLES
# ─────────────────────────────────────────────────────────────────────────────

def search_movie(session, title: str, year: str) -> Optional[dict]:
    """Busca película en TMDB por título + año."""
    if year and year.isdigit():
        data = _get(session, f"{TMDB_BASE}/search/movie", {
            "query": title, "year": year,
            "language": "en-US", "include_adult": "false",
        })
        if data and data.get("results"):
            results = data["results"]
            for r in results[:5]:
                r_year  = (r.get("release_date") or "")[:4]
                r_title = (r.get("title") or "").lower().strip()
                if r_year == year and r_title == title.lower().strip():
                    return r
            return results[0]

    data = _get(session, f"{TMDB_BASE}/search/movie", {
        "query": title, "language": "en-US", "include_adult": "false",
    })
    if data and data.get("results"):
        return data["results"][0]
    return None


def fetch_details(session, tmdb_id: int) -> Optional[dict]:
    """Obtiene detalles completos con credits y keywords en una sola request."""
    data = _get(
        session,
        f"{TMDB_BASE}/movie/{tmdb_id}",
        {"language": "en-US", "append_to_response": "credits,keywords"},
    )
    if not data:
        return None

    directors = [
        p["name"] for p in data.get("credits", {}).get("crew", [])
        if p.get("job") == "Director" and p.get("name")
    ]
    actors = [
        p["name"]
        for p in (data.get("credits", {}).get("cast", []) or [])[:MAX_ACTORS]
        if p.get("name")
    ]
    genres   = [g["name"] for g in (data.get("genres") or []) if g.get("name")]
    keywords = [
        k["name"]
        for k in (data.get("keywords", {}).get("keywords") or [])[:MAX_KEYWORDS]
        if k.get("name")
    ]
    release_date = data.get("release_date") or ""
    year = release_date[:4] if release_date else ""

    return {
        "tmdb_id":           data.get("id"),
        "imdb_id":           data.get("imdb_id"),
        "title":             (data.get("title") or "").strip(),
        "original_title":    (data.get("original_title") or "").strip(),
        "year":              year,
        "overview":          (data.get("overview") or "").strip(),
        "runtime":           data.get("runtime"),
        "original_language": data.get("original_language") or "",
        "genres":            genres,
        "directors":         directors,
        "actors":            actors,
        "keywords":          keywords,
        "tmdb_rating":       data.get("vote_average"),
        "tmdb_votes":        data.get("vote_count"),
        "found":             True,
    }


# ─────────────────────────────────────────────────────────────────────────────
# CHECKPOINT
# ─────────────────────────────────────────────────────────────────────────────

def load_progress() -> Dict:
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_progress(progress: Dict):
    os.makedirs(os.path.dirname(PROGRESS_FILE), exist_ok=True)
    with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
        json.dump(progress, f, indent=2, ensure_ascii=False)


def save_output(data: Dict):
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE PRINCIPAL
# ─────────────────────────────────────────────────────────────────────────────

def scrape_user_movies():
    print("\n" + "="*65)
    print("  🎬  SCRAPER DE PELÍCULAS DE USUARIOS — TMDB API v3")
    print("  Películas que los usuarios reseñaron en Letterboxd")
    print("="*65)

    if not TMDB_API_KEY:
        print("❌ Falta la API key. Define la variable de entorno TMDB_API_KEY.")
        return

    # 1. Extraer slugs únicos
    print("\n── Extrayendo películas de usuarios ─────────────────────────")
    raw_movies = extract_user_movies()

    # 2. Cargar progreso
    progress = load_progress()
    done     = set(progress.keys())
    pending  = {k: v for k, v in raw_movies.items() if k not in done}

    print(f"\n  Ya procesadas:  {len(done):,}")
    print(f"  Pendientes:     {len(pending):,}")
    print(f"{'─'*65}")

    if not pending:
        print("🎉 Todo ya procesado.")
        save_output(progress)
        return

    session   = requests.Session()
    session.headers.update({"Accept": "application/json"})
    not_found = []
    processed = 0
    total     = len(pending)

    print(f"\n🚀 Iniciando fetch...\n")

    for slug, info in pending.items():
        title = info.get("title") or slug.replace("-", " ").title()
        year  = info.get("year", "")

        print(f"[{processed+1:>{len(str(total))}}/{total}] 🔍 {title!r} ({year or '?'})",
              end="  ", flush=True)

        # Buscar en TMDB
        result = search_movie(session, title, year)
        time.sleep(random.uniform(RATE_LIMIT_MIN, RATE_LIMIT_MAX))

        if not result:
            print("→ ❌ No encontrada")
            not_found.append(slug)
            progress[slug] = {
                "slug": slug, "title": title,
                "year": year, "found": False,
            }
            save_progress(progress)
            processed += 1
            continue

        tmdb_id = result["id"]
        details = fetch_details(session, tmdb_id)
        time.sleep(random.uniform(RATE_LIMIT_MIN, RATE_LIMIT_MAX))

        if not details:
            print(f"→ ⚠️  Sin detalles (ID {tmdb_id})")
            progress[slug] = {
                "slug": slug, "title": title, "year": year,
                "tmdb_id": tmdb_id, "found": True,
            }
        else:
            details["slug"] = slug
            dir_str = ", ".join(details["directors"][:2]) if details["directors"] else "?"
            gen_str = ", ".join(details["genres"][:2])    if details["genres"]    else "?"
            rat_str = str(details["tmdb_rating"])          if details["tmdb_rating"] else "?"
            print(f"→ ✅ {details['title']} ({details['year']}) "
                  f"| ⭐{rat_str} | {dir_str} | {gen_str}")
            progress[slug] = details

        processed += 1
        if processed % 100 == 0:
            save_progress(progress)
            save_output(progress)
            print(f"\n  💾 Checkpoint — {processed}/{total}\n")

    # Guardado final
    save_progress(progress)
    save_output(progress)

    found_n   = sum(1 for v in progress.values() if v.get("found"))
    nofound_n = sum(1 for v in progress.values() if not v.get("found"))

    print("\n" + "="*65)
    print("  ✅  COMPLETADO")
    print("="*65)
    print(f"  Total películas:    {len(progress):,}")
    print(f"  Con metadata:       {found_n:,}")
    print(f"  Sin metadata:       {nofound_n:,}")
    print(f"  Output:             {OUTPUT_FILE}")
    if not_found[:10]:
        print(f"\n  ⚠️  Sin match ({len(not_found)}):")
        for s in not_found[:10]:
            print(f"     - {s}")
    print("="*65)


if __name__ == "__main__":
    scrape_user_movies()
