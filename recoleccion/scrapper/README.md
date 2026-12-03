# 🎬 Letterboxd Scraper
### Recomendador de Películas Narrativo con LLMs
**Pontificia Universidad Católica de Valparaíso — Nicolás Barraza**

---

## ⚠️ Aviso Legal

Este código es **exclusivamente para fines de investigación académica** sin ánimo de lucro.
El usuario es responsable del cumplimiento de los términos de servicio de Letterboxd.

---

## 📁 Estructura del Proyecto

```
letterboxd_scraper/
├── config.py                  # Configuración del scraper
├── letterboxd_scraper.py      # Lógica de scraping
├── utils.py                   # Utilidades y conversiones
├── main.py                    # Script principal
├── requirements.txt           # Dependencias
└── data/                      # Generado automáticamente
    └── letterboxd_scraped/
        ├── users.json
        ├── movies.json
        ├── user_profiles_sbert.json
        ├── all_reviews.csv
        ├── reviews/
        │   ├── usuario1.json
        │   └── ...
        └── kgat_format/
            ├── interactions.json
            ├── user_id_map.json
            └── movie_id_map.json
```

---

## 🚀 Instalación

```bash
# 1. Crear entorno virtual
python -m venv venv

# 2. Activar entorno virtual
source venv/bin/activate         # macOS / Linux
venv\Scripts\activate            # Windows

# 3. Instalar dependencias
pip install -r requirements.txt
```

---

## ⚙️ Configuración

Antes de ejecutar, edita `config.py` y cambia tu email académico:

```python
"USER_AGENT": "Mozilla/5.0 (Academic Research Bot; contact: TU_EMAIL@pucv.cl)",
```

Para cambiar el número de usuarios, edita `main.py`:

```python
NUM_USERS = 200  # Recomendado: 200-300
```

---

## ▶️ Ejecución

```bash
python main.py
```

El script ejecuta **4 pasos automáticamente**:

1. Obtener lista de top reviewers
2. Scrapear reviews de cada usuario
3. Guardar archivos consolidados
4. Convertir a formatos SBERT, KGAT y CSV

---

## ⏱️ Tiempo Estimado

| Usuarios | Tiempo aproximado |
|----------|------------------|
| 50       | ~10 minutos      |
| 100      | ~20 minutos      |
| 200      | ~40 minutos      |
| 300      | ~60 minutos      |

---

## 📊 Archivos Generados

### `users.json`
Lista de todos los usuarios scrapeados con metadata:
```json
[
  {
    "username": "karsten",
    "profile_url": "https://letterboxd.com/karsten/",
    "total_films": 5234,
    "total_reviews": 1823,
    "reviews_scraped": 200
  }
]
```

### `reviews/username.json`
Reviews completas de un usuario:
```json
{
  "username": "karsten",
  "stats": { "total_films": 5234, "total_reviews": 1823 },
  "reviews": [
    {
      "movie_title": "Lost in Translation",
      "movie_slug": "lost-in-translation",
      "movie_year": "2003",
      "rating": 4.5,
      "review_text": "A melancholic masterpiece...",
      "review_date": "23 May 2024",
      "likes": 42,
      "tags": ["melancholic", "contemplative"]
    }
  ]
}
```

### `user_profiles_sbert.json`
Perfiles narrativos listos para SBERT:
```json
[
  {
    "user_id": "karsten",
    "narrative_profile": "Review 1 texto... | Review 2 texto...",
    "total_reviews": 200,
    "avg_rating": 3.8,
    "liked_movies": ["Lost in Translation", "..."]
  }
]
```

### `kgat_format/interactions.json`
Interacciones numéricas para KGAT:
```json
[
  {
    "user_id": 0,
    "movie_id": 42,
    "rating": 4.5,
    "username": "karsten",
    "movie_slug": "lost-in-translation"
  }
]
```

---

## 🔧 Uso de Utilidades

```python
from utils import get_dataset_stats, get_user_profile_summary

# Ver estadísticas del dataset
get_dataset_stats()

# Ver resumen de un usuario específico
profile = get_user_profile_summary("karsten")
print(profile)
```

---

## 📚 Pipeline Completo (Contexto de la Tesis)

```
Letterboxd (reviews)
        ↓
  letterboxd_scraper.py
        ↓
  user_profiles_sbert.json
        ↓
  SBERT (embeddings R^768)
        ↓
  MLP projection (R^768 → R^64)
        ↓
  KGAT (knowledge graph)
        ↓
  RAG + LLM (Claude Sonnet)
        ↓
  Explicaciones cinematográficas
        ↓
  LLM-as-a-Judge (Claude Opus)
```

---

## 📧 Contacto

Nicolás Barraza — tu_email@pucv.cl  
Pontificia Universidad Católica de Valparaíso
