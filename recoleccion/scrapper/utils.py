"""
Utilidades para procesar y analizar datos de Letterboxd
Proyecto: Recomendador de Películas Narrativo con LLMs
Autor: Nicolás Barraza - PUCV
"""

import json
import os
import csv
from typing import Dict, List, Optional
from config import SCRAPER_CONFIG


# ─────────────────────────────────────────────────────────────────────────────
# Funciones de I/O
# ─────────────────────────────────────────────────────────────────────────────

def load_json(filepath: str) -> Dict:
    """Carga un archivo JSON"""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_json(data, filepath: str):
    """Guarda datos en JSON con formato legible"""
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_user_reviews(username: str) -> Dict:
    """
    Carga las reviews de un usuario específico.

    Args:
        username: Nombre de usuario de Letterboxd

    Returns:
        Diccionario con datos completos del usuario
    """
    filepath = os.path.join(SCRAPER_CONFIG["REVIEWS_DIR"], f"{username}.json")
    return load_json(filepath)


# ─────────────────────────────────────────────────────────────────────────────
# Análisis del dataset
# ─────────────────────────────────────────────────────────────────────────────

def get_dataset_stats():
    """Imprime estadísticas completas del dataset"""
    users_file = os.path.join(SCRAPER_CONFIG["DATA_DIR"], "users.json")

    if not os.path.exists(users_file):
        print("⚠️  No hay datos. Ejecuta el scraper primero con: python main.py")
        return

    users = load_json(users_file)
    movies_file = os.path.join(SCRAPER_CONFIG["DATA_DIR"], "movies.json")
    movies = load_json(movies_file) if os.path.exists(movies_file) else []

    total_reviews = sum(u['reviews_scraped'] for u in users)
    avg_reviews = total_reviews / len(users) if users else 0
    review_counts = [u['reviews_scraped'] for u in users]

    # Reviews con texto
    total_text_reviews = 0
    for user in users:
        try:
            user_data = load_user_reviews(user['username'])
            text_reviews = [r for r in user_data.get('reviews', []) if r.get('review_text')]
            total_text_reviews += len(text_reviews)
        except Exception:
            pass

    print("\n" + "="*60)
    print("📊 ESTADÍSTICAS DEL DATASET")
    print("="*60)
    print(f"Total usuarios:              {len(users)}")
    print(f"Total reviews:               {total_reviews:,}")
    print(f"Reviews con texto:           {total_text_reviews:,}")
    print(f"Películas únicas:            {len(movies):,}")
    print(f"Promedio reviews/usuario:    {avg_reviews:.1f}")
    print(f"Min reviews:                 {min(review_counts) if review_counts else 0}")
    print(f"Max reviews:                 {max(review_counts) if review_counts else 0}")
    print("="*60 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Conversión a formatos para el pipeline
# ─────────────────────────────────────────────────────────────────────────────

def convert_to_sbert_format(min_reviews: int = 5, max_reviews_profile: int = 50):
    """
    Convierte el dataset al formato necesario para SBERT.
    Genera perfiles narrativos concatenando todas las reviews de cada usuario.

    Args:
        min_reviews: Mínimo de reviews con texto requeridas por usuario
        max_reviews_profile: Máximo de reviews a incluir en el perfil
    """
    users_file = os.path.join(SCRAPER_CONFIG["DATA_DIR"], "users.json")

    if not os.path.exists(users_file):
        print("⚠️  No hay datos para convertir.")
        return

    users = load_json(users_file)
    user_profiles = []

    print("🔄 Convirtiendo a formato SBERT...")

    for user in users:
        try:
            user_data = load_user_reviews(user['username'])
            reviews = user_data.get('reviews', [])

            # Filtrar reviews que tienen texto
            text_reviews = [r for r in reviews if r.get('review_text')]

            if len(text_reviews) < min_reviews:
                continue

            # Concatenar reviews como perfil narrativo
            narrative_profile = " | ".join([
                r['review_text'] for r in text_reviews[:max_reviews_profile]
            ])

            # Rating promedio
            ratings = [r['rating'] for r in reviews if r.get('rating') is not None]
            avg_rating = round(sum(ratings) / len(ratings), 2) if ratings else None

            # Películas más gustadas (rating >= 4.0)
            liked_movies = [
                r['movie_title'] for r in reviews
                if r.get('rating') and r['rating'] >= 4.0
            ]

            user_profiles.append({
                "user_id": user['username'],
                "profile_url": user.get('profile_url'),
                "narrative_profile": narrative_profile,
                "total_reviews": len(reviews),
                "text_reviews_count": len(text_reviews),
                "avg_rating": avg_rating,
                "liked_movies": liked_movies[:20]
            })

        except Exception as e:
            print(f"  ⚠️  Error procesando {user['username']}: {e}")

    output_file = os.path.join(SCRAPER_CONFIG["DATA_DIR"], "user_profiles_sbert.json")
    save_json(user_profiles, output_file)

    print(f"✅ {len(user_profiles)} perfiles narrativos creados para SBERT")
    print(f"📁 Guardado en: {output_file}\n")


def convert_to_kgat_format():
    """
    Genera los archivos de interacciones necesarios para KGAT.
    Produce: user-item interactions con ratings.
    """
    users_file = os.path.join(SCRAPER_CONFIG["DATA_DIR"], "users.json")

    if not os.path.exists(users_file):
        print("⚠️  No hay datos para convertir.")
        return

    users = load_json(users_file)

    # Mapear IDs numéricos
    user_id_map = {}
    movie_id_map = {}
    interactions = []

    user_counter = 0
    movie_counter = 0

    print("🔄 Convirtiendo a formato KGAT...")

    for user in users:
        username = user['username']

        if username not in user_id_map:
            user_id_map[username] = user_counter
            user_counter += 1

        try:
            user_data = load_user_reviews(username)
            reviews = user_data.get('reviews', [])

            for review in reviews:
                movie_slug = review.get('movie_slug')
                rating = review.get('rating')

                if not movie_slug or rating is None:
                    continue

                if movie_slug not in movie_id_map:
                    movie_id_map[movie_slug] = movie_counter
                    movie_counter += 1

                interactions.append({
                    "user_id": user_id_map[username],
                    "movie_id": movie_id_map[movie_slug],
                    "rating": rating,
                    "username": username,
                    "movie_slug": movie_slug,
                    "movie_title": review.get('movie_title')
                })

        except Exception as e:
            print(f"  ⚠️  Error procesando {username}: {e}")

    # Guardar archivos KGAT
    kgat_dir = os.path.join(SCRAPER_CONFIG["DATA_DIR"], "kgat_format")
    os.makedirs(kgat_dir, exist_ok=True)

    save_json(interactions, os.path.join(kgat_dir, "interactions.json"))
    save_json(user_id_map, os.path.join(kgat_dir, "user_id_map.json"))
    save_json(movie_id_map, os.path.join(kgat_dir, "movie_id_map.json"))

    print(f"✅ Formato KGAT generado:")
    print(f"   • {len(user_id_map)} usuarios únicos")
    print(f"   • {len(movie_id_map)} películas únicas")
    print(f"   • {len(interactions)} interacciones")
    print(f"📁 Guardado en: {kgat_dir}\n")


def export_to_csv():
    """Exporta todas las reviews a un único archivo CSV para análisis"""
    users_file = os.path.join(SCRAPER_CONFIG["DATA_DIR"], "users.json")

    if not os.path.exists(users_file):
        print("⚠️  No hay datos para exportar.")
        return

    users = load_json(users_file)
    output_file = os.path.join(SCRAPER_CONFIG["DATA_DIR"], "all_reviews.csv")

    print("🔄 Exportando a CSV...")

    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            'username', 'movie_title', 'movie_slug', 'movie_year',
            'rating', 'review_text', 'review_date', 'likes', 'tags'
        ])

        total_rows = 0
        for user in users:
            try:
                user_data = load_user_reviews(user['username'])
                reviews = user_data.get('reviews', [])

                for review in reviews:
                    writer.writerow([
                        user['username'],
                        review.get('movie_title'),
                        review.get('movie_slug'),
                        review.get('movie_year'),
                        review.get('rating'),
                        review.get('review_text'),
                        review.get('review_date'),
                        review.get('likes'),
                        ', '.join(review.get('tags', []))
                    ])
                    total_rows += 1

            except Exception as e:
                print(f"  ⚠️  Error exportando {user['username']}: {e}")

    print(f"✅ {total_rows:,} reviews exportadas a CSV")
    print(f"📁 {output_file}\n")


# ─────────────────────────────────────────────────────────────────────────────
# Utilidades de búsqueda
# ─────────────────────────────────────────────────────────────────────────────

def get_user_profile_summary(username: str) -> Optional[Dict]:
    """
    Retorna un resumen del perfil narrativo de un usuario.

    Args:
        username: Nombre de usuario

    Returns:
        Diccionario con resumen del perfil
    """
    try:
        user_data = load_user_reviews(username)
        reviews = user_data.get('reviews', [])

        text_reviews = [r for r in reviews if r.get('review_text')]
        ratings = [r['rating'] for r in reviews if r.get('rating') is not None]

        liked = [r for r in reviews if r.get('rating') and r['rating'] >= 4.0]
        disliked = [r for r in reviews if r.get('rating') and r['rating'] <= 2.0]

        all_tags = []
        for r in reviews:
            all_tags.extend(r.get('tags', []))

        # Tags más frecuentes
        from collections import Counter
        top_tags = Counter(all_tags).most_common(10)

        return {
            "username": username,
            "total_reviews": len(reviews),
            "text_reviews": len(text_reviews),
            "avg_rating": round(sum(ratings) / len(ratings), 2) if ratings else None,
            "top_liked": [r['movie_title'] for r in liked[:5]],
            "top_disliked": [r['movie_title'] for r in disliked[:5]],
            "top_tags": [tag for tag, _ in top_tags],
            "sample_review": text_reviews[0]['review_text'][:300] if text_reviews else None
        }

    except Exception as e:
        print(f"⚠️  Error obteniendo perfil de {username}: {e}")
        return None