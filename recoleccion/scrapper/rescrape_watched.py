"""
rescrape_watched.py
Re-scraping de watched_films para usuarios ya scrapeados
Proyecto: Recomendador de Películas Narrativo con LLMs
Autor: Nicolás Barraza — PUCV

Uso:
    python rescrape_watched.py                    # todos los usuarios
    python rescrape_watched.py --user kurstboy    # solo un usuario

Qué hace:
    Lee los JSONs existentes en data/letterboxd_scraped/reviews/,
    scrappea SOLO la lista de films vistas (/{username}/films/)
    y actualiza los campos watched_films y all_seen_slugs en el JSON,
    sin tocar las reviews que ya están.

    Util cuando el scraping original falló en watched_films
    (por cambio de selector, timeout, etc.) y no queremos
    re-scrappear las miles de reviews desde cero.
"""

import os
import sys
import json
import argparse
from datetime import datetime
from letterboxd_scraper import LetterboxdScraper

REVIEWS_DIR      = "data/letterboxd_scraped/reviews"
MAX_WATCHED      = 10000


def rescrape_user(scraper: LetterboxdScraper, username: str) -> bool:
    """
    Re-scrappea watched_films de un usuario y actualiza su JSON.
    Retorna True si tuvo éxito.
    """
    user_file = os.path.join(REVIEWS_DIR, f"{username}.json")
    if not os.path.exists(user_file):
        print(f"  ❌ No existe {user_file}. Scrappea el usuario primero con main.py")
        return False

    with open(user_file, encoding="utf-8") as f:
        user_data = json.load(f)

    current_watched = len(user_data.get("watched_films", []))
    print(f"\n👤 @{username}")
    print(f"   Reviews existentes:    {len(user_data.get('reviews', [])):,}")
    print(f"   Watched anterior:      {current_watched:,}")

    # Scrappear watched_films
    watched_films = scraper.get_user_watched_films(username, max_films=MAX_WATCHED)

    if not watched_films:
        print(f"   ⚠️  Sin resultados. Revisa si el perfil es público.")
        return False

    # Set de slugs ya existentes en reviews (para evitar duplicados)
    existing_slugs = {
        (r.get("movie_slug") or "").strip()
        for r in user_data.get("reviews", [])
        if r.get("movie_slug")
    }

    # Películas vistas con rating pero SIN review existente
    # Solo agregar si el slug NO existe ya en reviews (con texto o sin él)
    new_interactions = 0
    for w in watched_films:
        slug   = (w.get("movie_slug") or "").strip()
        rating = w.get("rating")
        if not slug or not rating:
            continue
        if slug in existing_slugs:
            continue   # ya tiene review o entrada previa — no duplicar
        user_data["reviews"].append({
            "movie_slug":   slug,
            "movie_title":  w.get("movie_title", ""),
            "movie_year":   w.get("movie_year"),   # usar el año del watched
            "movie_url":    w.get("movie_url", ""),
            "rating":       rating,
            "review_text":  None,
            "review_date":  None,
            "likes":        0,
            "source":       "watched_films",
        })
        existing_slugs.add(slug)   # evitar duplicados dentro del mismo watched_films
        new_interactions += 1

    # Deduplicar reviews por slug — en caso de que hubiera duplicados previos
    # Prioridad: mantener la que tiene review_text, luego la de mayor rating
    seen_slugs_dedup = {}
    for r in user_data["reviews"]:
        slug = (r.get("movie_slug") or "").strip()
        if not slug:
            continue
        if slug not in seen_slugs_dedup:
            seen_slugs_dedup[slug] = r
        else:
            existing = seen_slugs_dedup[slug]
            # Preferir la que tiene texto de review
            if r.get("review_text") and not existing.get("review_text"):
                seen_slugs_dedup[slug] = r
            # Si ambas tienen texto, preferir la más reciente
            elif r.get("review_text") and existing.get("review_text"):
                if (r.get("review_date") or "") > (existing.get("review_date") or ""):
                    seen_slugs_dedup[slug] = r

    duplicates_removed = len(user_data["reviews"]) - len(seen_slugs_dedup)
    user_data["reviews"] = list(seen_slugs_dedup.values())
    if duplicates_removed > 0:
        print(f"   🔧 Duplicados eliminados: {duplicates_removed}")

    # Construir all_seen_slugs: union de watched + slugs de reviews
    watched_slugs = {w["movie_slug"] for w in watched_films if w.get("movie_slug")}
    review_slugs  = {r["movie_slug"] for r in user_data.get("reviews", []) if r.get("movie_slug")}
    all_seen      = list(watched_slugs | review_slugs)

    # Actualizar el JSON
    user_data["watched_films"]  = watched_films
    user_data["all_seen_slugs"] = all_seen
    user_data["rescraped_at"]   = datetime.now().isoformat()

    with open(user_file, "w", encoding="utf-8") as f:
        json.dump(user_data, f, indent=2, ensure_ascii=False)

    print(f"   ✅ Watched actualizado: {current_watched:,} → {len(watched_films):,}")
    print(f"   ✅ Ratings sin review agregados al grafo: {new_interactions:,}")
    print(f"   ✅ all_seen_slugs: {len(all_seen):,} películas únicas")
    print(f"   💾 Guardado: {user_file}")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Re-scraping de watched_films para usuarios existentes"
    )
    parser.add_argument(
        "--user", type=str, default=None,
        help="Username específico (ej: kurstboy). Sin este arg, procesa todos."
    )
    args = parser.parse_args()

    if not os.path.exists(REVIEWS_DIR):
        print(f"❌ No existe {REVIEWS_DIR}. Ejecuta main.py primero.")
        sys.exit(1)

    # Determinar lista de usuarios a procesar
    if args.user:
        usernames = [args.user]
    else:
        usernames = [
            f.replace(".json", "")
            for f in sorted(os.listdir(REVIEWS_DIR))
            if f.endswith(".json")
        ]

    print("\n" + "="*65)
    print("  👁️   RE-SCRAPING WATCHED FILMS")
    print(f"  Usuarios a procesar: {len(usernames)}")
    print("="*65)

    scraper = LetterboxdScraper()
    ok = 0
    fail = 0

    try:
        for i, username in enumerate(usernames, 1):
            print(f"\n[{i}/{len(usernames)}]", end="")
            success = rescrape_user(scraper, username)
            if success:
                ok += 1
            else:
                fail += 1
            if i < len(usernames):
                scraper._ethical_sleep()

    except KeyboardInterrupt:
        print("\n\n⚠️  Interrumpido.")
    finally:
        scraper.close()

    print("\n" + "="*65)
    print(f"  ✅ Exitosos: {ok}")
    print(f"  ❌ Fallidos: {fail}")
    print("="*65)
    print("\n  Próximo paso:")
    print("  → python kgat_graph_builder.py  (reconstruir el grafo)")
    print("="*65)


if __name__ == "__main__":
    main()