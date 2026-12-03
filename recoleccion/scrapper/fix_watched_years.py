"""
fix_watched_years.py
Parcha movie_year en las entradas de reviews que vinieron de watched_films.
No requiere re-scraping — lee el año directamente desde watched_films del mismo JSON.

Uso:
    python fix_watched_years.py          # todos los usuarios
    python fix_watched_years.py --user kurstboy
"""

import os
import re
import json
import argparse

REVIEWS_DIR = "data/letterboxd_scraped/reviews"


def fix_user(filepath: str) -> dict:
    with open(filepath, encoding="utf-8") as f:
        data = json.load(f)

    username = data.get("username", os.path.basename(filepath))

    # Construir índice slug → year desde watched_films (fuente de verdad)
    watched_year = {}
    for w in data.get("watched_films", []):
        slug = (w.get("movie_slug") or "").strip()
        year = w.get("movie_year")
        if slug and year:
            watched_year[slug] = str(year)

    reviews     = data.get("reviews", [])
    fixed       = 0
    slug_year   = 0
    still_empty = 0

    for r in reviews:
        if r.get("movie_year"):
            continue  # ya tiene año, no tocar

        slug = (r.get("movie_slug") or "").strip()

        # Intento 1: desde watched_films index
        if slug in watched_year:
            r["movie_year"] = watched_year[slug]
            fixed += 1
            continue

        # Intento 2: desde el slug mismo (ej: coward-2026 → 2026)
        m = re.search(r"-(\d{4})$", slug)
        if m:
            r["movie_year"] = m.group(1)
            slug_year += 1
            continue

        still_empty += 1

    # Guardar solo si hubo cambios
    if fixed + slug_year > 0:
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    return {
        "username":    username,
        "fixed":       fixed,
        "slug_year":   slug_year,
        "still_empty": still_empty,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", type=str, default=None)
    args = parser.parse_args()

    if args.user:
        files = [os.path.join(REVIEWS_DIR, f"{args.user}.json")]
    else:
        files = [
            os.path.join(REVIEWS_DIR, f)
            for f in sorted(os.listdir(REVIEWS_DIR))
            if f.endswith(".json")
        ]

    print(f"\n{'='*60}")
    print(f"  FIX movie_year en reviews de watched_films")
    print(f"  Archivos a procesar: {len(files)}")
    print(f"{'='*60}\n")

    total_fixed = total_slug = total_empty = 0

    for fpath in files:
        if not os.path.exists(fpath):
            print(f"  ❌ No existe: {fpath}")
            continue
        result = fix_user(fpath)
        total_fixed += result["fixed"]
        total_slug  += result["slug_year"]
        total_empty += result["still_empty"]
        print(f"  @{result['username']:<20} "
              f"watched→year: {result['fixed']:>4} | "
              f"slug→year: {result['slug_year']:>4} | "
              f"sin año: {result['still_empty']:>4}")

    print(f"\n{'='*60}")
    print(f"  Arreglados desde watched_films: {total_fixed:,}")
    print(f"  Arreglados desde slug:          {total_slug:,}")
    print(f"  Sin año (TMDB buscará por título): {total_empty:,}")
    print(f"{'='*60}")
    print(f"\n  Próximo paso:")
    print(f"  → python tmdb_movies_scraper.py")


if __name__ == "__main__":
    main()
