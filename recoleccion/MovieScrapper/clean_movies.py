"""
clean_movies.py
Limpieza del dataset de películas — movies.json
Proyecto: Recomendador de Películas Narrativo con LLMs
Autor: Nicolás Barraza — PUCV

Qué hace:
    1. Elimina películas sin datos mínimos (sin título, sin géneros, sin director)
    2. Elimina duplicados por tmdb_id
    3. Filtra keywords genéricas que no aportan al grafo (blacklist)
    4. Normaliza campos vacíos (None → [] o "")
    5. Elimina películas sin overview (necesaria para SBERT)
    6. Reporta estadísticas antes y después de la limpieza

Entrada:  data/movies/movies.json
Salida:   data/movies/movies_clean.json
          data/movies/movies_removed.json  ← las descartadas, para auditar
"""

import os
import json
from collections import defaultdict
from typing import Dict, List, Tuple

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURACIÓN
# ─────────────────────────────────────────────────────────────────────────────

INPUT_FILE   = "data/movies/movies_slug.json"
OUTPUT_FILE  = "data/movies/movies_slug_clean.json"
REMOVED_FILE = "data/movies/movies_slug_removed.json"

# Keywords demasiado genéricas para el grafo.
# Aparecen en cientos de películas y no aportan información temática útil.
# Se eliminan del campo keywords de cada película.
KEYWORDS_BLACKLIST = {
    # Meta-descriptivas (hablan del formato, no del contenido)
    "based on novel or book",
    "based on true story",
    "based on real events",
    "based on short story",
    "based on play or musical",
    "based on comic book",
    "based on comic",
    "based on video game",
    "based on tv series",
    "remake",
    "sequel",
    "independent film",
    "cult film",

    # Elementos narrativos demasiado comunes
    "flashback",
    "voice over narration",
    "female protagonist",
    "male protagonist",
    "ensemble cast",
    "nonlinear timeline",
    "prologue",
    "epilogue",
    "montage",

    # Lugares demasiado genéricos (hubs enormes)
    "new york city",
    "los angeles",
    "london",
    "paris",
    "europe",
    "america",
    "usa",
    "california",
    "england",
    "france",
    "italy",       # aparece en miles de películas
    "japan",
    "russia",
    "germany",

    # Elementos visuales genéricos
    "violence",
    "blood",
    "nudity",
    "sex",
    "drugs",
    "alcohol",
    "smoking",
    "gun",
    "fight",
    "car chase",

    # Relaciones humanas genéricas
    "friendship",
    "love",
    "marriage",
    "divorce",
    "family",
    "father son relationship",
    "mother son relationship",
    "father daughter relationship",
    "brother brother relationship",
    "husband wife relationship",
    "death",
    "murder",
    "suicide",

    # Temporales genéricas
    "1970s",
    "1980s",
    "1990s",
    "2000s",
    "19th century",
    "20th century",
    "middle ages",
    "world war ii",   # demasiado amplio como keyword de grafo

    # Otras muy comunes
    "surprise ending",
    "twist ending",
    "dark comedy",
    "black comedy",
    "satire",
    "dystopia",

    # Nuevas — aparecen mucho en movies_slug.json
    "woman director",
    "short film",
    "biography",
    "musical",
    "aftercreditsstinger",
    "duringcreditsstinger",
}

# Mínimo de datos requeridos para que una película entre al dataset limpio
MIN_OVERVIEW_WORDS = 10   # sinopsis con menos de 10 palabras es inútil para SBERT
MIN_KEYWORDS_AFTER_FILTER = 0  # puede quedar con 0 keywords y aun así ser válida
MIN_YEAR = 1970   # películas anteriores a 1970 no son relevantes para el grafo


# ─────────────────────────────────────────────────────────────────────────────
# FUNCIONES DE LIMPIEZA
# ─────────────────────────────────────────────────────────────────────────────

def normalize_fields(movie: Dict) -> Dict:
    """
    Normaliza campos que pueden venir como None.
    Garantiza que listas sean listas y strings sean strings.
    """
    movie["genres"]    = [g.strip() for g in (movie.get("genres")    or []) if g and g.strip()]
    movie["directors"] = [d.strip() for d in (movie.get("directors") or []) if d and d.strip()]
    movie["actors"]    = [a.strip() for a in (movie.get("actors")    or []) if a and a.strip()]
    movie["keywords"]  = [k.strip() for k in (movie.get("keywords")  or []) if k and k.strip()]
    movie["overview"]  = (movie.get("overview") or "").strip()
    movie["title"]     = (movie.get("title") or "").strip()
    movie["year"]      = str(movie.get("year") or "").strip()
    return movie


def filter_keywords(movie: Dict) -> Dict:
    """
    Elimina keywords de la blacklist.
    Convierte a minúsculas para comparar, pero conserva capitalización original.
    """
    original_count = len(movie.get("keywords", []))
    movie["keywords"] = [
        kw for kw in movie.get("keywords", [])
        if kw.lower().strip() not in KEYWORDS_BLACKLIST
    ]
    removed = original_count - len(movie["keywords"])
    return movie, removed


def check_minimum_data(movie: Dict) -> Tuple[bool, str]:
    """
    Verifica que la película tenga los datos mínimos necesarios.
    Retorna (es_válida, razón_de_rechazo).
    """
    if not movie.get("found"):
        return False, "not_found_in_tmdb"

    if not movie.get("title"):
        return False, "no_title"

    if not movie.get("genres"):
        return False, "no_genres"

    if not movie.get("directors"):
        return False, "no_director"

    overview = movie.get("overview", "")
    if not overview or len(overview.split()) < MIN_OVERVIEW_WORDS:
        return False, "no_overview_or_too_short"

    year = movie.get("year", "")
    if not year or not year.isdigit():
        return False, "no_valid_year"

    if int(year) < MIN_YEAR:
        return False, "year_too_old"

    if int(year) > 2026:
        return False, "year_future"

    return True, "ok"


# ─────────────────────────────────────────────────────────────────────────────
# DETECCIÓN DE DUPLICADOS
# ─────────────────────────────────────────────────────────────────────────────

def find_duplicates(movies: Dict) -> Dict[int, List[str]]:
    """
    Encuentra películas duplicadas por tmdb_id.
    Retorna { tmdb_id: [key1, key2, ...] } para los que tienen más de 1 entrada.
    """
    by_tmdb_id = defaultdict(list)
    for key, movie in movies.items():
        tmdb_id = movie.get("tmdb_id")
        if tmdb_id:
            by_tmdb_id[tmdb_id].append(key)
    return {tid: keys for tid, keys in by_tmdb_id.items() if len(keys) > 1}


# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE PRINCIPAL
# ─────────────────────────────────────────────────────────────────────────────

def clean_movies():
    print("\n" + "="*65)
    print("  🧹  LIMPIEZA DE DATASET — movies.json")
    print("="*65)

    # 1. Cargar dataset
    if not os.path.exists(INPUT_FILE):
        print(f"❌ No existe: {INPUT_FILE}")
        print("   Ejecuta tmdb_movies_scraper.py primero.")
        return

    with open(INPUT_FILE, encoding="utf-8") as f:
        movies = json.load(f)

    total_original = len(movies)
    print(f"\n📂 Películas cargadas: {total_original:,}")

    # ── Stats antes de limpiar ──
    stats_before = _compute_stats(movies)
    print(f"   Con found=True:     {stats_before['found']:,}")
    print(f"   Sin géneros:        {stats_before['no_genres']:,}")
    print(f"   Sin director:       {stats_before['no_director']:,}")
    print(f"   Sin overview:       {stats_before['no_overview']:,}")
    print(f"   Keywords totales:   {stats_before['total_keywords']:,}")

    # ── Paso 1: Normalizar campos ──
    print(f"\n{'─'*65}")
    print("  Paso 1 — Normalizando campos...")
    for key in movies:
        movies[key] = normalize_fields(movies[key])
    print("  ✅ Campos normalizados")

    # ── Paso 2: Detectar y resolver duplicados ──
    print(f"\n{'─'*65}")
    print("  Paso 2 — Detectando duplicados por tmdb_id...")
    duplicates = find_duplicates(movies)

    if duplicates:
        removed_dup = 0
        for tmdb_id, keys in duplicates.items():
            # Conservar la primera clave, eliminar el resto
            keys_to_remove = keys[1:]
            for k in keys_to_remove:
                del movies[k]
                removed_dup += 1
        print(f"  ✅ {removed_dup} duplicados eliminados ({len(duplicates)} tmdb_ids duplicados)")
    else:
        print("  ✅ Sin duplicados")

    # ── Paso 3: Filtrar keywords genéricas ──
    print(f"\n{'─'*65}")
    print(f"  Paso 3 — Filtrando keywords genéricas ({len(KEYWORDS_BLACKLIST)} en blacklist)...")
    total_kw_removed = 0
    movies_kw_affected = 0
    for key in movies:
        movies[key], removed = filter_keywords(movies[key])
        if removed > 0:
            total_kw_removed  += removed
            movies_kw_affected += 1
    print(f"  ✅ {total_kw_removed:,} keywords eliminadas en {movies_kw_affected:,} películas")

    # ── Paso 4: Eliminar películas sin datos mínimos ──
    print(f"\n{'─'*65}")
    print("  Paso 4 — Eliminando películas sin datos mínimos...")

    clean   = {}
    removed = {}
    reasons = defaultdict(int)

    for key, movie in movies.items():
        valid, reason = check_minimum_data(movie)
        if valid:
            clean[key] = movie
        else:
            removed[key] = {**movie, "_removed_reason": reason}
            reasons[reason] += 1

    print(f"  ✅ {len(clean):,} películas válidas")
    print(f"  ❌ {len(removed):,} películas descartadas:")
    for reason, count in sorted(reasons.items(), key=lambda x: -x[1]):
        print(f"     {reason:<35} {count}")

    # ── Guardar resultados ──
    print(f"\n{'─'*65}")
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(clean, f, indent=2, ensure_ascii=False)
    print(f"  💾 {OUTPUT_FILE}  ({len(clean):,} películas)")

    with open(REMOVED_FILE, "w", encoding="utf-8") as f:
        json.dump(removed, f, indent=2, ensure_ascii=False)
    print(f"  💾 {REMOVED_FILE}  ({len(removed):,} películas descartadas)")

    # ── Resumen final ──
    stats_after = _compute_stats(clean)
    print(f"\n{'='*65}")
    print("  ✅  LIMPIEZA COMPLETADA")
    print(f"{'='*65}")
    print(f"  Antes:              {total_original:,} películas")
    print(f"  Después:            {len(clean):,} películas")
    print(f"  Descartadas:        {total_original - len(clean):,} películas")
    print(f"  Keywords antes:     {stats_before['total_keywords']:,}")
    print(f"  Keywords después:   {stats_after['total_keywords']:,}")
    print(f"  Keywords eliminadas:{stats_before['total_keywords'] - stats_after['total_keywords']:,}")
    print(f"{'='*65}")

    print_stats(clean)


# ─────────────────────────────────────────────────────────────────────────────
# ESTADÍSTICAS
# ─────────────────────────────────────────────────────────────────────────────

def _compute_stats(movies: Dict) -> Dict:
    found       = sum(1 for v in movies.values() if v.get("found"))
    no_genres   = sum(1 for v in movies.values() if not v.get("genres"))
    no_director = sum(1 for v in movies.values() if not v.get("directors"))
    no_overview = sum(1 for v in movies.values()
                      if not v.get("overview") or len(v.get("overview","").split()) < MIN_OVERVIEW_WORDS)
    total_kw    = sum(len(v.get("keywords", [])) for v in movies.values())
    return {
        "found":          found,
        "no_genres":      no_genres,
        "no_director":    no_director,
        "no_overview":    no_overview,
        "total_keywords": total_kw,
    }


def print_stats(movies: Dict):
    found = [v for v in movies.values() if v.get("found")]
    if not found:
        return

    genres_count  = defaultdict(int)
    dir_count     = defaultdict(int)
    kw_count      = defaultdict(int)
    decade_count  = defaultdict(int)
    ratings       = []
    kw_per_movie  = []

    for m in found:
        for g in m.get("genres", []):
            genres_count[g] += 1
        for d in m.get("directors", []):
            dir_count[d] += 1
        kws = m.get("keywords", [])
        kw_per_movie.append(len(kws))
        for k in kws:
            kw_count[k] += 1
        year = str(m.get("year") or "")
        if year.isdigit():
            decade = (int(year) // 10) * 10
            decade_count[decade] += 1
        if m.get("tmdb_rating"):
            ratings.append(m["tmdb_rating"])

    avg_r   = round(sum(ratings) / len(ratings), 2) if ratings else 0
    avg_kw  = round(sum(kw_per_movie) / len(kw_per_movie), 1) if kw_per_movie else 0
    max_g   = max(genres_count.values()) if genres_count else 1
    max_dec = max(decade_count.values()) if decade_count else 1

    print(f"\n📊 ESTADÍSTICAS — movies_clean.json")
    print(f"  Total películas:          {len(found):,}")
    print(f"  Rating TMDB promedio:     {avg_r}")
    print(f"  Keywords por película:    {avg_kw} (promedio)")

    print(f"\n  Géneros únicos: {len(genres_count)}")
    print(f"  Top 10 géneros:")
    for g, c in sorted(genres_count.items(), key=lambda x: -x[1])[:10]:
        bar = "█" * int(c * 25 / max_g)
        print(f"    {g:<22} {bar} {c}")

    print(f"\n  Top 15 keywords temáticas:")
    for k, c in sorted(kw_count.items(), key=lambda x: -x[1])[:15]:
        print(f"    {k:<35} {c}")

    print(f"\n  Top 10 directores:")
    for d, c in sorted(dir_count.items(), key=lambda x: -x[1])[:10]:
        print(f"    {d:<30} {c}")

    print(f"\n  Distribución por década:")
    for dec in sorted(decade_count.keys()):
        bar = "█" * int(decade_count[dec] * 30 / max_dec)
        print(f"    {dec}s  {bar} {decade_count[dec]}")


if __name__ == "__main__":
    clean_movies()