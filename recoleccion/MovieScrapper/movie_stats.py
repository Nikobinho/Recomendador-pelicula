"""
movie_stats.py
Estadísticas generales del dataset de películas ya limpio (movies_slug_clean.json).
No modifica nada — solo reporta.

Uso:
    python movie_stats.py
"""

import os
import json
from collections import Counter

INPUT_FILE = "data/movies/movies_slug_clean.json"
TOP_N = 15


def load_movies() -> list:
    if not os.path.exists(INPUT_FILE):
        print(f"❌ No existe: {INPUT_FILE}")
        print(f"   Corre primero: python tmdb_movies_scraper.py  &&  python clean_movies.py")
        return []
    with open(INPUT_FILE, encoding="utf-8") as f:
        data = json.load(f)
    # Soporta tanto dict {slug: {...}} como list [{...}, ...]
    return list(data.values()) if isinstance(data, dict) else data


def bar(count, max_count, width=25):
    filled = int(width * count / max_count) if max_count else 0
    return "█" * filled


def section(title):
    print(f"\n{'─'*65}")
    print(f"  {title}")
    print(f"{'─'*65}")


def main():
    movies = load_movies()
    if not movies:
        return

    total = len(movies)

    print(f"\n{'='*65}")
    print(f"  🎬  ESTADÍSTICAS GENERALES DEL DATASET DE PELÍCULAS")
    print(f"  Total de películas: {total:,}")
    print(f"{'='*65}")

    # ── Cobertura general ────────────────────────────────────────────
    all_directors = set()
    all_actors    = set()
    all_keywords  = set()
    all_languages = set()

    for m in movies:
        all_directors.update(m.get("directors") or [])
        all_actors.update(m.get("actors") or [])
        all_keywords.update(m.get("keywords") or [])
        if m.get("original_language"):
            all_languages.add(m["original_language"])

    section("COBERTURA GENERAL")
    print(f"  Directores únicos:        {len(all_directors):,}")
    print(f"  Actores únicos:           {len(all_actors):,}")
    print(f"  Keywords únicas:          {len(all_keywords):,}")
    print(f"  Idiomas originales:       {len(all_languages):,}")

    # ── Géneros ───────────────────────────────────────────────────────
    genre_multi = Counter()
    genre_main  = Counter()
    for m in movies:
        genres = m.get("genres") or []
        genre_multi.update(genres)
        if genres:
            genre_main[genres[0]] += 1

    section(f"GÉNEROS ({len(genre_multi)} distintos)")
    print("  Distribución completa (una película puede sumar en varios géneros):")
    max_g = max(genre_multi.values()) if genre_multi else 1
    for genre, count in genre_multi.most_common():
        print(f"    {genre:<20} {bar(count, max_g):<25} {count:,}")

    print(f"\n  Género principal — 1 por película, sin doble conteo (suma = {total:,}):")
    max_gm = max(genre_main.values()) if genre_main else 1
    for genre, count in genre_main.most_common():
        print(f"    {genre:<20} {bar(count, max_gm):<25} {count:,}")

    # ── Directores y actores ─────────────────────────────────────────
    director_counts = Counter()
    actor_counts    = Counter()
    for m in movies:
        director_counts.update(m.get("directors") or [])
        actor_counts.update(m.get("actors") or [])

    section(f"TOP {TOP_N} DIRECTORES (de {len(director_counts):,} únicos)")
    for name, count in director_counts.most_common(TOP_N):
        print(f"    {name:<30} {count}")

    only_one    = sum(1 for c in director_counts.values() if c == 1)
    two_to_four = sum(1 for c in director_counts.values() if 2 <= c <= 4)
    five_plus   = sum(1 for c in director_counts.values() if c >= 5)
    print(f"\n  Cola larga de directores:")
    print(f"    Con 1 sola película:      {only_one:,}")
    print(f"    Con 2-4 películas:        {two_to_four:,}")
    print(f"    Con 5+ películas:         {five_plus:,}")

    section(f"TOP {TOP_N} ACTORES (de {len(actor_counts):,} únicos)")
    for name, count in actor_counts.most_common(TOP_N):
        print(f"    {name:<30} {count}")

    # ── Idioma original ──────────────────────────────────────────────
    lang_counts = Counter()
    for m in movies:
        if m.get("original_language"):
            lang_counts[m["original_language"]] += 1

    section(f"IDIOMA ORIGINAL ({len(lang_counts)} distintos)")
    max_l = max(lang_counts.values()) if lang_counts else 1
    for lang, count in lang_counts.most_common(TOP_N):
        pct = 100 * count / total
        print(f"    {lang:<8} {bar(count, max_l):<25} {count:,} ({pct:.1f}%)")

    # ── Duración ──────────────────────────────────────────────────────
    runtimes = [m.get("runtime") for m in movies if m.get("runtime")]
    section("DURACIÓN")
    if runtimes:
        avg_runtime = sum(runtimes) / len(runtimes)
        shorts    = sum(1 for r in runtimes if r < 40)
        standard  = sum(1 for r in runtimes if 40 <= r <= 150)
        long_ones = sum(1 for r in runtimes if r > 150)
        print(f"  Runtime promedio:          {avg_runtime:.0f} min")
        print(f"  Cortometrajes (<40 min):   {shorts:,}")
        print(f"  Largometrajes (40-150):    {standard:,}")
        print(f"  Muy largas (>150 min):     {long_ones:,}")
        print(f"  Sin dato de runtime:       {total - len(runtimes):,}")
    else:
        print("  Sin datos de runtime.")

    # ── Temporalidad ──────────────────────────────────────────────────
    decade_counts = Counter()
    for m in movies:
        year = m.get("year")
        if year and str(year).isdigit():
            decade_counts[f"{(int(year)//10)*10}s"] += 1

    section("PELÍCULAS POR DÉCADA")
    max_d = max(decade_counts.values()) if decade_counts else 1
    for decade in sorted(decade_counts, key=lambda d: int(d[:-1])):
        count = decade_counts[decade]
        print(f"    {decade:<8} {bar(count, max_d):<25} {count:,}")

    # ── Keywords ──────────────────────────────────────────────────────
    keyword_counts = Counter()
    total_kw = 0
    for m in movies:
        kws = m.get("keywords") or []
        keyword_counts.update(kws)
        total_kw += len(kws)

    section(f"TOP {TOP_N} KEYWORDS (de {len(keyword_counts):,} únicas)")
    for kw, count in keyword_counts.most_common(TOP_N):
        print(f"    {kw:<30} {count}")
    print(f"\n  Promedio de keywords por película: {total_kw/total:.1f}")

    print(f"\n{'='*65}\n")


if __name__ == "__main__":
    main()