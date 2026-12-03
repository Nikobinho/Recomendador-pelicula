"""
merge_movies.py
Fusiona movies_discover.json + movies_users.json → movies_final.json
Proyecto: Recomendador de Películas Narrativo con LLMs
Autor: Nicolás Barraza — PUCV

Qué hace:
    Combina los dos datasets de películas eliminando duplicados.
    Las películas de usuarios tienen prioridad porque tienen slug
    de Letterboxd que es la clave usada en el grafo CF.

    Estrategia de deduplicación:
        - Si una película de discover coincide en tmdb_id con una
          de usuarios, se conserva la entrada del usuario (con su slug)
        - Si no hay coincidencia, se agrega la de discover con su
          clave tmdb_id como slug provisional

Entradas:
    data/movies/movies_users.json    ← películas de usuarios (slug Letterboxd)
    data/movies/movies_discover.json ← películas del discover (clave tmdb_id)

Salida:
    data/movies/movies_final.json   ← dataset fusionado para clean_movies.py
"""

import os
import json
from typing import Dict

USERS_FILE    = "data/movies/movies_users.json"
DISCOVER_FILE = "data/movies/movies_discover.json"
OUTPUT_FILE   = "data/movies/movies_final.json"


def merge():
    print("\n" + "="*65)
    print("  🔀  FUSIÓN DE DATASETS DE PELÍCULAS")
    print("="*65)

    # Cargar datasets
    print("\n── Cargando datasets ────────────────────────────────────────")

    users_movies = {}
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE, encoding="utf-8") as f:
            users_movies = json.load(f)
        print(f"  movies_users.json:    {len(users_movies):,} películas")
    else:
        print(f"  ⚠️  {USERS_FILE} no existe")

    discover_movies = {}
    if os.path.exists(DISCOVER_FILE):
        with open(DISCOVER_FILE, encoding="utf-8") as f:
            discover_movies = json.load(f)
        print(f"  movies_discover.json: {len(discover_movies):,} películas")
    else:
        print(f"  ⚠️  {DISCOVER_FILE} no existe")

    if not users_movies and not discover_movies:
        print("❌ No hay datos para fusionar.")
        return

    # Construir índice de tmdb_id → slug de usuarios
    # para detectar duplicados
    print("\n── Detectando duplicados ────────────────────────────────────")
    user_tmdb_ids = {}
    for slug, meta in users_movies.items():
        tmdb_id = meta.get("tmdb_id")
        if tmdb_id:
            user_tmdb_ids[int(tmdb_id)] = slug

    # Fusionar
    final = dict(users_movies)  # empezar con todas las de usuarios
    added_discover   = 0
    skipped_dupes    = 0

    for key, meta in discover_movies.items():
        tmdb_id = meta.get("tmdb_id")

        if tmdb_id and int(tmdb_id) in user_tmdb_ids:
            # Ya existe con slug de usuario → enriquecer si falta info
            user_slug = user_tmdb_ids[int(tmdb_id)]
            existing  = final[user_slug]

            # Enriquecer campos vacíos con datos del discover
            for field in ["overview", "genres", "directors", "actors", "keywords"]:
                if not existing.get(field) and meta.get(field):
                    final[user_slug][field] = meta[field]

            skipped_dupes += 1
        else:
            # Nueva película — agregar con clave del discover
            final[key] = meta
            added_discover += 1

    print(f"  Películas de usuarios:    {len(users_movies):,}")
    print(f"  Películas de discover:    {len(discover_movies):,}")
    print(f"  Duplicados enriquecidos:  {skipped_dupes:,}")
    print(f"  Nuevas del discover:      {added_discover:,}")
    print(f"  Total final:              {len(final):,}")

    # Guardar
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(final, f, indent=2, ensure_ascii=False)

    # Stats
    found_n    = sum(1 for v in final.values() if v.get("found"))
    with_genres = sum(1 for v in final.values() if v.get("genres"))
    with_dir    = sum(1 for v in final.values() if v.get("directors"))
    with_kw     = sum(1 for v in final.values() if v.get("keywords"))

    print(f"\n{'='*65}")
    print("  ✅  FUSIÓN COMPLETADA")
    print(f"{'='*65}")
    print(f"  Total películas:          {len(final):,}")
    print(f"  Con metadata completa:    {found_n:,}")
    print(f"  Con géneros:              {with_genres:,}")
    print(f"  Con director:             {with_dir:,}")
    print(f"  Con keywords:             {with_kw:,}")
    print(f"  Output:                   {OUTPUT_FILE}")
    print(f"\n  Próximo paso:")
    print(f"  → python clean_movies.py  (limpiar el dataset fusionado)")
    print(f"{'='*65}")


if __name__ == "__main__":
    merge()
