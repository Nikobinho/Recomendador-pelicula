"""
fix_duplicates.py
Elimina reviews duplicadas en los JSONs de usuarios.
Los duplicados vienen del scraper original que paginaba reviews y repetía entradas.

Criterio de deduplicación por slug:
  1. Priorizar la que tiene review_text (texto escrito)
  2. Si ambas tienen texto, priorizar la de mayor rating
  3. Si empatan en todo, quedarse con la más reciente por review_date

Uso:
    python fix_duplicates.py              # todos los usuarios
    python fix_duplicates.py --user kurstboy
"""

import os
import json
import argparse
from collections import defaultdict

REVIEWS_DIR = "data/letterboxd_scraped/reviews"


def deduplicate_user(filepath: str) -> dict:
    with open(filepath, encoding="utf-8") as f:
        data = json.load(f)

    username = data.get("username", os.path.basename(filepath))
    reviews  = data.get("reviews", [])
    original_count = len(reviews)

    # Agrupar por slug
    by_slug    = defaultdict(list)
    no_slug    = []

    for r in reviews:
        slug = (r.get("movie_slug") or "").strip()
        if slug:
            by_slug[slug].append(r)
        else:
            no_slug.append(r)

    # Para cada slug, elegir la mejor entrada
    deduped = []
    duplicates_found = 0

    for slug, entries in by_slug.items():
        if len(entries) == 1:
            deduped.append(entries[0])
            continue

        duplicates_found += len(entries) - 1

        # Ordenar por criterio de calidad:
        # 1. tiene review_text (True > False)
        # 2. rating más alto
        # 3. review_date más reciente
        def sort_key(r):
            has_text  = bool((r.get("review_text") or "").strip())
            rating    = float(r.get("rating") or 0)
            date      = r.get("review_date") or ""
            source    = r.get("source", "review")
            # Priorizar reviews originales sobre las de watched_films
            is_real   = 1 if source == "review" else 0
            return (is_real, has_text, rating, date)

        best = sorted(entries, key=sort_key, reverse=True)[0]
        deduped.append(best)

    # Restaurar las sin slug al final
    deduped.extend(no_slug)

    # Filtrar películas con año futuro (> 2026) — aún no estrenadas
    # Se quedan en watched_films como dato crudo pero no en reviews/interacciones
    current_year = 2026
    future_removed = 0
    filtered = []
    for r in deduped:
        year = r.get("movie_year")
        if year is not None:
            try:
                if int(str(year)) > current_year:
                    future_removed += 1
                    continue
            except (ValueError, TypeError):
                pass
        filtered.append(r)

    if future_removed > 0:
        deduped = filtered

    # Guardar solo si hubo cambios
    total_removed_here = duplicates_found + future_removed
    if total_removed_here > 0:
        data["reviews"] = deduped
        # Actualizar all_seen_slugs también (excluir futuros)
        valid_slugs = {(r.get("movie_slug") or "").strip() for r in deduped if r.get("movie_slug")}
        watched_slugs = {
            (w.get("movie_slug") or "").strip()
            for w in data.get("watched_films", [])
            if w.get("movie_slug") and (
                w.get("movie_year") is None or
                (str(w.get("movie_year","0")).isdigit() and int(str(w.get("movie_year","0"))) <= current_year)
            )
        }
        data["all_seen_slugs"] = list(valid_slugs | watched_slugs)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    return {
        "username":       username,
        "before":         original_count,
        "after":          len(deduped),
        "removed":        duplicates_found,
        "future_removed": future_removed,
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
    print(f"  DEDUPLICACIÓN DE REVIEWS")
    print(f"  Archivos: {len(files)}")
    print(f"{'='*60}\n")

    total_removed = 0
    total_future  = 0
    affected      = 0

    for fpath in files:
        if not os.path.exists(fpath):
            print(f"  ❌ No existe: {fpath}")
            continue
        result = deduplicate_user(fpath)
        total_removed += result["removed"]
        total_future  += result["future_removed"]
        if result["removed"] > 0 or result["future_removed"] > 0:
            affected += 1
            print(f"  @{result['username']:<20} "
                  f"{result['before']:>5} → {result['after']:>5} reviews  "
                  f"(-{result['removed']} duplicados, -{result['future_removed']} futuros)")

    print(f"\n{'='*60}")
    print(f"  Usuarios afectados:          {affected}")
    print(f"  Duplicados eliminados:       {total_removed:,}")
    print(f"  Películas futuras (>2026):   {total_future:,}")
    print(f"{'='*60}")
    print(f"\n  Próximo paso:")
    print(f"  → python tmdb_movies_scraper.py")


if __name__ == "__main__":
    main()
