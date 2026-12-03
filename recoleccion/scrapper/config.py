"""
Configuración para scraping ético de Letterboxd
Proyecto: Recomendador de Películas Narrativo con LLMs
Autor: Nicolás Barraza - PUCV
"""

import os

# Configuración ética del scraper
SCRAPER_CONFIG = {
    # User agent identificable (Camuflado como Chrome)
    "USER_AGENT": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",

    # Rate limiting (segundos entre requests)
    "RATE_LIMIT_MIN": 3.0,
    "RATE_LIMIT_MAX": 5.0,

    # Límites del dataset
    "MAX_USERS": 300,
    "MAX_REVIEWS_PER_USER": 200,

    # Timeout de requests
    "TIMEOUT": 10,

    # URLs base
    "BASE_URL": "https://letterboxd.com",

    # Directorios de salida
    "DATA_DIR": "data/letterboxd_scraped",
    "REVIEWS_DIR": "data/letterboxd_scraped/reviews",
}

# Headers HTTP
HTTP_HEADERS = {
    "User-Agent": SCRAPER_CONFIG["USER_AGENT"],
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
    "DNT": "1",
    "Connection": "keep-alive",
    "Upgrade-Insecure-Requests": "1"
}

# Crear directorios si no existen
os.makedirs(SCRAPER_CONFIG["DATA_DIR"], exist_ok=True)
os.makedirs(SCRAPER_CONFIG["REVIEWS_DIR"], exist_ok=True)
