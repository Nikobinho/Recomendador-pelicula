"""
user_stats.py
Muestra estadísticas específicas de un usuario ya scrapeado:
películas vistas, ratings dados y reviews con texto escrito.
No modifica nada — solo reporta.

Uso:
    python user_stats.py --user kurstboy
    python user_stats.py              # todos los usuarios
"""

import os
import json
import argparse

REVIEWS_DIR = "data/letterboxd_scraped/reviews"


def get_stats(filepath: str) -> dict:
    with open(filepath, encoding="utf-8") as f:
        data = json.load(f)

    username      = data.get("username", os.path.basename(filepath))
    watched_films = data.get("watched_films", [])
    reviews       = data.get("reviews", [])

    # Ratings dados: películas con estrellas puestas, sin duplicar
    # entre watched_films y reviews (una misma película puede estar en ambas)
    rated_slugs = set()
    for w in watched_films:
        if w.get("rating") and w.get("movie_slug"):
            rated_slugs.add(w["movie_slug"].strip())
    for r in reviews:
        if r.get("rating") and r.get("movie_slug"):
            rated_slugs.add(r["movie_slug"].strip())

    # Reviews escritas: entradas de reviews con texto real (no solo rating)
    reviews_written = sum(
        1 for r in reviews if (r.get("review_text") or "").strip()
    )

    # Slugs vistos por este usuario (para deduplicar a nivel de todo el dataset)
    seen_slugs = {s.strip() for s in data.get("all_seen_slugs", []) if s}

    return {
        "username":        username,
        "watched":         len(watched_films),
        "ratings":         len(rated_slugs),
        "reviews_written": reviews_written,
        "seen_slugs":      seen_slugs,
    }


def print_user(s: dict):
    print(f"\n👤 @{s['username']}")
    print(f"   Películas vistas:   {s['watched']:>6,}")
    print(f"   Ratings dados:      {s['ratings']:>6,}")
    print(f"   Reviews escritas:   {s['reviews_written']:>6,}")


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

    print(f"\n{'='*50}")
    print(f"  ESTADÍSTICAS POR USUARIO")
    print(f"{'='*50}")

    total_watched = total_ratings = total_reviews = 0
    global_slugs = set()
    counted = 0

    for fpath in files:
        if not os.path.exists(fpath):
            print(f"\n❌ No existe: {fpath}")
            continue
        s = get_stats(fpath)
        print_user(s)
        total_watched += s["watched"]
        total_ratings += s["ratings"]
        total_reviews += s["reviews_written"]
        global_slugs |= s["seen_slugs"]
        counted += 1

    if counted > 1:
        print(f"\n{'='*50}")
        print(f"  TOTAL ({counted} usuarios)")
        print(f"  Películas vistas (suma):        {total_watched:>6,}")
        print(f"  Ratings dados (suma):            {total_ratings:>6,}")
        print(f"  Reviews escritas (suma):          {total_reviews:>6,}")
        print(f"  Películas únicas en el dataset:  {len(global_slugs):>6,}")
        print(f"{'='*50}")


if __name__ == "__main__":
    main()