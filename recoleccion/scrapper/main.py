import os
import sys
import json
import time
from datetime import datetime
from letterboxd_scraper import LetterboxdScraper
from utils import save_json, load_json, get_dataset_stats

# Para raspar páginas completas
MAX_REVIEWS_TO_SCRAPE = 10000
MAX_WATCHED_TO_SCRAPE = 10000

REVIEWS_DIR = "data/letterboxd_scraped/reviews"
USERS_FILE  = "data/letterboxd_scraped/users.json"

os.makedirs(REVIEWS_DIR, exist_ok=True)


def print_banner():
    print("\n" + "="*70)
    print("  🎬  LETTERBOXD SCRAPER — REVIEWS Y WATCHED LIST")
    print("="*70)


def main(num_users: int = 2):
    print_banner()
    scraper = LetterboxdScraper()
    start_time = datetime.now()

    try:
        print("─"*70)
        print("📋 PASO 1/3 — Obteniendo lista de top reviewers")
        print("─"*70)

        reviewers = scraper.get_top_reviewers(limit=num_users)

        if not reviewers:
            print("❌ No se pudieron obtener reviewers.")
            sys.exit(1)

        print("─"*70)
        print("📚 PASO 2/3 — Scrapeando Reviews y Watched de usuarios")
        print("─"*70)

        # Cargar usuarios ya registrados en corridas anteriores para hacer merge,
        # en vez de sobrescribir el consolidado cada vez que se corre el script.
        # Si el archivo no existe, está vacío o viene corrupto, se trata como
        # "sin datos previos" — no afecta el skip por usuario, que se decide
        # por la existencia del JSON individual en reviews/.
        users_data = {}
        if os.path.exists(USERS_FILE):
            try:
                for u in load_json(USERS_FILE):
                    users_data[u["username"]] = u
            except (json.JSONDecodeError, ValueError):
                print(f"⚠️  {USERS_FILE} está vacío o corrupto, se reconstruye desde cero.")

        new_users     = 0
        skipped_users = 0

        for i, reviewer in enumerate(reviewers, 1):
            username  = reviewer['username']
            user_file = os.path.join(REVIEWS_DIR, f"{username}.json")

            # Si ya tenemos el JSON completo de este usuario, no lo volvemos
            # a scrapear (evita horas de trabajo repetido y no pisa datos
            # ya limpiados con fix_duplicates.py / fix_watched_years.py).
            if os.path.exists(user_file):
                print(f"\n[{i}/{len(reviewers)}] ⏭️  @{username} — ya scrapeado, se salta")
                skipped_users += 1
                continue

            print(f"\n[{i}/{len(reviewers)}] 👤 @{username}")
            print("   " + "·"*50)

            stats = scraper.get_user_stats(username)
            reviewer.update(stats)
            scraper._ethical_sleep()

            # EXTRAER REVIEWS Y RATING
            reviews = scraper.get_user_reviews(username, max_reviews=MAX_REVIEWS_TO_SCRAPE)

            # EXTRAER PELICULAS VISTAS (SOLO TITULO)
            watched_films = scraper.get_user_watched_films(username, max_films=MAX_WATCHED_TO_SCRAPE)

            # Construir set de todas las películas vistas:
            # union de watched_films + slugs de reviews (con y sin rating)
            watched_slugs_from_reviews = list({
                r["movie_slug"] for r in reviews
                if r.get("movie_slug")
            })
            watched_slugs_from_films = list({
                w["movie_slug"] for w in watched_films
                if w.get("movie_slug")
            })
            all_seen_slugs = list(set(watched_slugs_from_reviews + watched_slugs_from_films))

            user_full_data = {
                "username": username,
                "profile_url": reviewer['profile_url'],
                "stats": stats,
                "watched_films": watched_films,
                "all_seen_slugs": all_seen_slugs,   # ← union completa para user_seen
                "reviews": reviews,
                "scraped_at": datetime.now().isoformat()
            }

            save_json(user_full_data, user_file)

            users_data[username] = {
                "username": username,
                "total_films": stats.get('total_films', 0),
                "total_reviews": stats.get('total_reviews', 0),
                "reviews_scraped": len(reviews),
                "watched_scraped": len(watched_films)
            }
            new_users += 1

            # Guardado incremental: si el scraping se interrumpe a la mitad,
            # los usuarios ya completados en esta corrida quedan registrados.
            save_json(list(users_data.values()), USERS_FILE)

            print(f"   💾 Guardado: {user_file}")

        print("\n" + "─"*70)
        print("💾 PASO 3/3 — Guardando Base de Datos")
        print("─"*70)

        save_json(list(users_data.values()), USERS_FILE)
        print(f"✅ {USERS_FILE}")
        print(f"   Usuarios nuevos scrapeados:     {new_users}")
        print(f"   Usuarios ya existentes (saltados): {skipped_users}")

        elapsed = datetime.now() - start_time
        print("="*70)
        print("✅  SCRAPING COMPLETADO EXITOSAMENTE")
        print("="*70)

    except KeyboardInterrupt:
        print("\n\n⚠️  Interrumpido por el usuario.")
    except Exception as e:
        print(f"\n\n❌ Ocurrió un error inesperado: {e}")
    finally:
        print("Cerrando navegador...")
        scraper.close()


if __name__ == "__main__":
    NUM_USERS = 100
    main(num_users=NUM_USERS)