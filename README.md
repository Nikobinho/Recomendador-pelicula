# Recomendador de películas con KGAT y explicaciones (NaRec)

Proyecto de Título de Ingeniería Civil Informática, PUCV (2026).
Autor: Nicolás Barraza Alvarado · Profesor guía: Ignacio Araya · Profesor correferente: Bady Gana.

**Sistema Híbrido de Recomendación Cinematográfica con KGAT y Generación de Explicaciones.**
El sistema integra las reseñas de los usuarios en un grafo de conocimiento colaborativo
(cada reseña es un nodo y las valoraciones se modelan en tres niveles), entrena el modelo
KGAT sobre ese grafo y explica cada recomendación con caminos del mismo grafo mediante un
módulo Graph-RAG y un modelo de lenguaje.

## Estructura

```
NaRec-pipeline/          pipeline completo: datos → grafo → embeddings → KGAT → evaluación → explicaciones
  run_pipeline.py        punto de entrada único
  compare_runs.py        reúne las métricas de todas las corridas en una tabla
  configs/               un JSON por experimento (modelo propuesto, KGAT original, LightGCN, ablación, MovieLens-1M)
  narec/                 código del sistema (grafo, SBERT + PCA, KGAT, entrenamiento, evaluación, modelo base, Graph-RAG)
  tools/ml1m_tmdb.py     sinopsis y keywords de TMDB para el benchmark MovieLens-1M
  README.md              detalle del diseño experimental y de cada configuración
recoleccion/
  scrapper/              scraper de perfiles y reseñas públicas de Letterboxd
  MovieScrapper/         metadata de películas desde la API de TMDB
```

## Datos

El repositorio **no incluye datos**: ni las reseñas recolectadas de Letterboxd (son textos de
personas reales), ni la metadata de TMDB, ni las corridas o modelos entrenados.
Para reproducir el trabajo:

1. Recolectar perfiles y reseñas con `recoleccion/scrapper` (ver su `README.md`).
2. Obtener la metadata de las películas con `recoleccion/MovieScrapper` (requiere `TMDB_API_KEY`).
3. Copiar los resultados a las rutas que espera el pipeline:
   - `NaRec-pipeline/data/letterboxd_scraped/reviews/` (un JSON por usuario)
   - `NaRec-pipeline/data/movies/movies_slug_clean.json`
4. Para el benchmark MovieLens-1M: descargar el `data.zip` del repositorio del benchmark de
   Balloccu et al. (2023) y descomprimirlo en `NaRec-pipeline/data/benchmark/ml1m/preprocessed/`.

## Instalación

Requiere Python 3.10 o superior. Con GPU, instalar primero PyTorch con CUDA según
https://pytorch.org.

```bash
cd NaRec-pipeline
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1   ·   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Claves de API

Las claves se leen **solo desde variables de entorno**; nunca se escriben en el código.
Copia `.env.example` como referencia y define las que uses:

| Variable | Para qué |
| --- | --- |
| `GROQ_API_KEY` | Generar explicaciones con `gpt-oss-120b` (etapa `explain`) |
| `TMDB_API_KEY` | Descargar metadata de películas (scripts de `recoleccion/MovieScrapper` y `tools/ml1m_tmdb.py`) |
| `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` | Opcionales, si se cambia `llm_backend` |

En PowerShell: `$env:GROQ_API_KEY = "tu_clave"` (vale solo para esa ventana).

## Uso

Desde `NaRec-pipeline/`:

```bash
# Prueba rápida de punta a punta
python run_pipeline.py --config configs/smoke.json --stages all

# Modelo propuesto y modelo base, tres semillas
python run_pipeline.py --config configs/pca.json --stages all --seeds 42 7 13

# Recomendaciones explicadas para un usuario (requiere GROQ_API_KEY)
python run_pipeline.py --config configs/pca.json --stages explain --user <usuario>

# Tabla con las métricas de todas las corridas
python compare_runs.py
```

Las demás configuraciones (KGAT original, LightGCN + SBERT, ablación y MovieLens-1M) y sus
comandos están descritos en `NaRec-pipeline/README.md`.

## Resultados principales

NDCG@10, promedio de 3 semillas, misma partición y catálogo (36.605 películas) para todos los modelos:

| Modelo | Test | Hold-out |
| --- | --- | --- |
| Propuesta (KGAT + reseñas como nodos) | 0,124 | **0,319** |
| KGAT original | 0,128 | 0,306 |
| LightGCN + SBERT | **0,145** | 0,307 |
| Mejor modelo base (TF-IDF + MF) | 0,090 | 0,215 |

Las reseñas reciben el 81,4 % de la atención de cada usuario siendo el 43,2 % de sus aristas.
En MovieLens-1M, el componente estructural obtiene NDCG@10 de 0,302, frente a 0,31 del KGAT publicado.
