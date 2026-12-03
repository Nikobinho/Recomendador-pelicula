"""
check_duplicates.py
Verifica cuántos duplicados quedan en cada JSON de usuario.
No modifica nada — solo reporta.

Uso:
    python check_duplicates.py
    python check_duplicates.py --user kurstboy
"""

import os
import json
import argparse
from collections import Counter

REVIEWS_DIR = "data/letterboxd_scraped/reviews"


def check_user(filepath: str) -> dict:
    with open(filepath, encoding="utf-8") as f:
        data = json.load(f)

    username = data.get("username", os.path.basename(filepath))
    reviews  = data.get("reviews", [])

    slug_counts = Counter(
        (r.get("movie_slug") or "").strip()
        for r in reviews
        if r.get("movie_slug")
    )
    dups = {s: c for s, c in slug_counts.items() if c > 1}

    # Future films
    future = [
        r for r in reviews
        if r.get("movie_year") and str(r["movie_year"]).isdigit()
        and int(str(r["movie_year"])) > 2026
    ]

    return {
        "username":   username,
        "total":      len(reviews),
        "unique":     len(slug_counts),
        "dup_slugs":  len(dups),
        "dup_entries": sum(c - 1 for c in dups.values()),
        "future":     len(future),
        "examples":   list(dups.items())[:3],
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

    print(f"\n{'='*65}")
    print(f"  VERIFICACIÓN DE DUPLICADOS")
    print(f"{'='*65}\n")

    total_dups   = 0
    total_future = 0
    clean_users  = 0
    dirty_users  = 0

    for fpath in files:
        if not os.path.exists(fpath):
            print(f"  ❌ No existe: {fpath}")
            continue

        r = check_user(fpath)
        total_dups   += r["dup_entries"]
        total_future += r["future"]

        if r["dup_slugs"] > 0 or r["future"] > 0:
            dirty_users += 1
            status = "⚠️ "
            print(f"  {status} @{r['username']:<20} "
                  f"reviews={r['total']:>5} | "
                  f"duplicados={r['dup_entries']:>4} | "
                  f"futuros={r['future']:>2}")
            for slug, count in r["examples"]:
                print(f"       dup ejemplo: {slug!r} × {count}")
        else:
            clean_users += 1
            print(f"  ✅ @{r['username']:<20} "
                  f"reviews={r['total']:>5} | limpio")

    print(f"\n{'='*65}")
    print(f"  Usuarios limpios:       {clean_users}")
    print(f"  Usuarios con problemas: {dirty_users}")
    print(f"  Duplicados totales:     {total_dups:,}")
    print(f"  Futuros totales:        {total_future:,}")
    if total_dups > 0:
        print(f"\n  → Corre: python fix_duplicates.py")
    else:
        print(f"\n  → Todo limpio. Continúa con: python tmdb_movies_scraper.py")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
