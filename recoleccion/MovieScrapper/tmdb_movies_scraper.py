"""
tmdb_movies_scraper.py
Dataset de películas para el Knowledge Graph — TMDB API v3
Proyecto: Recomendador de Películas Narrativo con LLMs
Autor: Nicolás Barraza — PUCV

Instalación:
    pip install requests

Uso:
    python tmdb_movies_scraper.py

Qué hace:
    Lee TODAS las reviews de los usuarios en data/letterboxd_scraped/reviews/
    y extrae las películas únicas (slug + title + year).
    Luego busca CADA UNA en TMDB usando /search/movie para obtener
    su metadata completa (géneros, director, actores, keywords, sinopsis).

    El resultado es movies.json con keys = slugs de Letterboxd,
    que es exactamente el formato que usa kgat_graph_builder.py para
    conectar interacciones de usuarios con metadata de películas.

    Diferencia con la versión anterior:
        ❌ Antes: /discover/movie → películas populares aleatorias (TMDB IDs)
        ✅ Ahora: /search/movie  → exactamente las películas que vieron los usuarios (slugs)

Salidas:
    data/movies/movies.json          ← dataset final (key = slug Letterboxd)
    data/movies/movies_progress.json ← checkpoint para reanudar si se interrumpe
"""

import os
import json
import time
import random
import requests 
from typing import Optional, Dict, Set
from collections import defaultdict

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURACIÓN
# ─────────────────────────────────────────────────────────────────────────────

TMDB_API_KEY = os.environ.get("TMDB_API_KEY", "")
TMDB_BASE    = "https://api.themoviedb.org/3"

REVIEWS_DIR   = "data/letterboxd_scraped/reviews"   # ← carpeta con los 50 JSONs de usuarios
OUTPUT_DIR    = "data/movies"
OUTPUT_FILE   = "data/movies/movies_slug.json"
PROGRESS_FILE = "data/movies/movies_slug_progress.json"

MAX_ACTORS   = 5    # top N actores por película
MAX_KEYWORDS = 10   # top N keywords por película

# Rate limiting — TMDB permite 40 req/10s en plan gratuito
RATE_LIMIT_MIN = 0.28
RATE_LIMIT_MAX = 0.45
MAX_RETRIES    = 3


# ─────────────────────────────────────────────────────────────────────────────
# PASO 1 — Recolectar slugs únicos de todos los usuarios
# ─────────────────────────────────────────────────────────────────────────────

def collect_all_slugs(reviews_dir: str) -> Dict[str, Dict]:
    """
    Lee todos los archivos de reviews y extrae las películas únicas.

    Retorna un dict:
        { slug: { "title": ..., "year": ..., "slug": ... } }

    Si el mismo slug aparece en múltiples usuarios, conserva el
    title y year de la primera aparición (son idénticos).
    """
    if not os.path.exists(reviews_dir):
        print(f"❌ No existe: {reviews_dir}")
        return {}

    files = sorted(f for f in os.listdir(reviews_dir) if f.endswith(".json"))
    print(f"  📂 Leyendo {len(files)} archivos de usuarios...")

    slugs: Dict[str, Dict] = {}
    user_count = 0

    for filename in files:
        try:
            with open(os.path.join(reviews_dir, filename), encoding="utf-8") as f:
                data = json.load(f)
            user_count += 1

            for review in data.get("reviews", []):
                slug  = (review.get("movie_slug") or "").strip()
                title = (review.get("movie_title") or "").strip()
                year  = str(review.get("movie_year") or "").strip()

                if slug and title and slug not in slugs:
                    slugs[slug] = {
                        "slug":  slug,
                        "title": title,
                        "year":  year,
                    }

        except Exception as e:
            print(f"    ⚠️  Error leyendo {filename}: {e}")

    print(f"  ✅ {user_count} usuarios | {len(slugs):,} películas únicas a buscar")
    return slugs


# ─────────────────────────────────────────────────────────────────────────────
# HTTP helper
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
# PASO 2 — Buscar película en TMDB por título + año
# ─────────────────────────────────────────────────────────────────────────────

def search_tmdb_id(session: requests.Session, title: str, year: str) -> Optional[int]:
    """
    Busca el TMDB ID de una película por título y año.

    Estrategia:
        1. Búsqueda exacta: title + year
        2. Si no encuentra, búsqueda solo por title (year puede estar mal en Letterboxd)
        3. Retorna el ID del primer resultado con año dentro de ±1 año del esperado
    """
    # Intento 1: título + año exacto
    data = _get(session, f"{TMDB_BASE}/search/movie", {
        "query":         title,
        "year":          year,
        "language":      "en-US",
        "include_adult": "false",
    })
    time.sleep(random.uniform(RATE_LIMIT_MIN, RATE_LIMIT_MAX))

    if data and data.get("results"):
        best = data["results"][0]
        return best["id"]

    # Intento 2: solo título (sin año) — Letterboxd a veces usa el año de estreno
    # en festival, TMDB usa el año de lanzamiento oficial
    if year:
        data2 = _get(session, f"{TMDB_BASE}/search/movie", {
            "query":         title,
            "language":      "en-US",
            "include_adult": "false",
        })
        time.sleep(random.uniform(RATE_LIMIT_MIN, RATE_LIMIT_MAX))

        if data2 and data2.get("results"):
            year_int = int(year) if year.isdigit() else 0
            for result in data2["results"][:5]:
                release = (result.get("release_date") or "")[:4]
                if release.isdigit():
                    diff = abs(int(release) - year_int)
                    if diff <= 2:   # tolerancia de ±2 años
                        return result["id"]
            # Si ninguno matchea por año, tomar el primero de todas formas
            return data2["results"][0]["id"]

    return None


# ─────────────────────────────────────────────────────────────────────────────
# PASO 3 — Obtener metadata completa por TMDB ID
# ─────────────────────────────────────────────────────────────────────────────

def fetch_details(session: requests.Session, tmdb_id: int) -> Optional[dict]:
    """
    Obtiene metadata completa: géneros, directores, actores, keywords, sinopsis.
    Una sola request con append_to_response=credits,keywords.
    """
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
    genres = [g["name"] for g in (data.get("genres") or []) if g.get("name")]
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
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
        json.dump(progress, f, indent=2, ensure_ascii=False)


def save_output(data: Dict):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE PRINCIPAL
# ─────────────────────────────────────────────────────────────────────────────

def scrape_movies():
    print("\n" + "="*65)
    print("  🎬  DATASET DE PELÍCULAS — TMDB API v3")
    print("  Modo: búsqueda por slug de Letterboxd (title + year)")
    print("="*65)

    if not TMDB_API_KEY:
        print("❌ Falta la API key de TMDB.")
        print("   Regístrate gratis en https://www.themoviedb.org/settings/api")
        print("   Luego: export TMDB_API_KEY=tu_key && python tmdb_movies_scraper.py")
        return

    session = requests.Session()
    session.headers.update({"Accept": "application/json"})

    # 1. Recolectar todos los slugs de las reviews
    print("\n── Recolectando películas de las reviews ────────────────────")
    all_slugs = collect_all_slugs(REVIEWS_DIR)
    if not all_slugs:
        print("❌ No se encontraron películas en las reviews.")
        return

    # 2. Cargar checkpoint — no reprocesar los ya hechos
    progress  = load_progress()
    done_slugs = set(progress.keys())
    pending    = {
        slug: info for slug, info in all_slugs.items()
        if slug not in done_slugs
    }

    print(f"\n{'─'*65}")
    print(f"  Películas únicas totales:   {len(all_slugs):,}")
    print(f"  Ya procesadas (checkpoint): {len(done_slugs):,}")
    print(f"  Pendientes:                 {len(pending):,}")
    print(f"  Tiempo estimado:            ~{len(pending) * 0.8 / 60:.0f} minutos")
    print(f"{'─'*65}\n")

    if not pending:
        print("🎉 Todo ya procesado. Guardando output final...")
        save_output(progress)
        print_stats(progress)
        return

    total     = len(pending)
    found_ok  = 0
    not_found = 0
    errors    = 0

    for i, (slug, info) in enumerate(pending.items(), 1):
        title = info["title"]
        year  = info["year"]

        print(f"[{i:>{len(str(total))}}/{total}] {title!r} ({year})", end="  ", flush=True)

        # Buscar TMDB ID
        tmdb_id = search_tmdb_id(session, title, year)

        if not tmdb_id:
            print("→ ❌ No encontrada en TMDB")
            not_found += 1
            progress[slug] = {
                "slug":  slug,
                "title": title,
                "year":  year,
                "found": False,
            }
            continue

        # Obtener metadata completa
        details = fetch_details(session, tmdb_id)
        time.sleep(random.uniform(RATE_LIMIT_MIN, RATE_LIMIT_MAX))

        if not details:
            print("→ ⚠️  Sin detalles de metadata")
            errors += 1
            progress[slug] = {
                "slug":    slug,
                "title":   title,
                "year":    year,
                "tmdb_id": tmdb_id,
                "found":   False,
            }
            continue

        # Añadir el slug como campo para trazabilidad
        details["slug"] = slug

        dir_str = ", ".join(details["directors"][:2]) if details["directors"] else "?"
        gen_str = ", ".join(details["genres"][:2])    if details["genres"]    else "?"
        rat_str = str(details["tmdb_rating"])         if details["tmdb_rating"] else "?"
        print(f"→ ✅ {details['title']!r} ({details['year']}) ⭐{rat_str} | {dir_str} | {gen_str}")

        progress[slug] = details
        found_ok += 1

        # Guardar checkpoint cada 100 películas
        if i % 100 == 0:
            save_progress(progress)
            save_output(progress)
            pct = 100 * found_ok / i
            print(f"\n  💾 Checkpoint — {i}/{total} | encontradas: {found_ok} ({pct:.0f}%)\n")

    # Guardado final
    save_progress(progress)
    save_output(progress)

    print("\n" + "="*65)
    print("  ✅  COMPLETADO")
    print("="*65)
    print(f"  Total procesadas:   {total:,}")
    print(f"  Encontradas:        {found_ok:,} ({100*found_ok/total:.1f}%)")
    print(f"  No encontradas:     {not_found:,}")
    print(f"  Errores:            {errors:,}")
    print(f"  Output:             {OUTPUT_FILE}")
    print(f"\n  Próximo paso:")
    print(f"  → python clean_movies.py")
    print("="*65)
    print_stats(progress)


# ─────────────────────────────────────────────────────────────────────────────
# ESTADÍSTICAS
# ─────────────────────────────────────────────────────────────────────────────

def print_stats(progress: Dict = None):
    if progress is None:
        if not os.path.exists(OUTPUT_FILE):
            print("⚠️  movies.json no existe aún.")
            return
        with open(OUTPUT_FILE, encoding="utf-8") as f:
            progress = json.load(f)

    found = [v for v in progress.values() if v.get("found")]
    if not found:
        return

    genres_count = defaultdict(int)
    dir_count    = defaultdict(int)
    decade_count = defaultdict(int)
    kw_count     = defaultdict(int)
    ratings      = []

    for m in found:
        for g in m.get("genres", []):
            genres_count[g] += 1
        for d in m.get("directors", []):
            dir_count[d] += 1
        for k in m.get("keywords", []):
            kw_count[k] += 1
        year = str(m.get("year") or "")
        if year.isdigit():
            decade = (int(year) // 10) * 10
            decade_count[decade] += 1
        if m.get("tmdb_rating"):
            ratings.append(m["tmdb_rating"])

    avg_r = round(sum(ratings) / len(ratings), 2) if ratings else 0
    max_g = max(genres_count.values()) if genres_count else 1
    max_d = max(decade_count.values()) if decade_count else 1

    print("\n📊 ESTADÍSTICAS — movies.json")
    print(f"  Películas con metadata: {len(found):,}")
    print(f"  Rating TMDB promedio:   {avg_r}")

    print(f"\n  Top 10 géneros:")
    for g, c in sorted(genres_count.items(), key=lambda x: -x[1])[:10]:
        bar = "█" * int(c * 25 / max_g)
        print(f"    {g:<22} {bar} {c}")

    print(f"\n  Top 10 directores:")
    for d, c in sorted(dir_count.items(), key=lambda x: -x[1])[:10]:
        print(f"    {d:<30} {c}")

    print(f"\n  Top 10 keywords:")
    for k, c in sorted(kw_count.items(), key=lambda x: -x[1])[:10]:
        print(f"    {k:<30} {c}")

    print(f"\n  Distribución por década:")
    for dec in sorted(decade_count.keys()):
        bar = "█" * int(decade_count[dec] * 25 / max_d)
        print(f"    {dec}s  {bar} {decade_count[dec]}")


if __name__ == "__main__":
    scrape_movies()