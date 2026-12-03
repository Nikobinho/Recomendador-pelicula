# NaRec-pipeline

Pipeline unificado del Proyecto de Título: **CKG + KGAT + Graph-RAG**, con el
baseline híbrido integrado en la misma partición y el mismo evaluador.

Reemplaza a los cinco scripts sueltos de la versión anterior (`kgat_graph_builder.py`,
`sbert_embeddings.py`, `mlp_projection.py`, `train_kgat.py`, `recommend.py`) y a
`Baseline/run_baseline.py`, que quedaron en `../_archivo/`. Los datos se leen
desde `data/` (reseñas de Letterboxd y metadata de TMDB) y todo lo que se genera
se escribe en `runs/` y `cache/`.

## Estructura

```
NaRec-pipeline/
  run_pipeline.py     punto de entrada único
  compare_runs.py     junta las métricas de todas las corridas en una tabla
  configs/            un JSON por experimento (solo lo que cambia)
  narec/
    config.py         todos los parámetros en un solo lugar
    data.py           carga, K-core, held-out y partición (la usan KGAT y baseline)
    graph.py          construcción del CKG, con nodos reseña
    embeddings.py     SBERT + proyección a 64 con PCA
    model.py          TransR, KGAT y LightGCN: una sola definición
    train.py          optimización alternada, early stopping, evaluación final
    evaluate.py       Recall, Precision, NDCG, HitRate y MRR, iguales para todos
    baseline.py       contenido (TF-IDF o SBERT, perfil de Rocchio) + MF o ItemKNN
    explain.py        Graph-RAG: caminos del grafo ordenados por atención
  data/               reseñas (letterboxd_scraped/reviews) y películas (movies/movies_slug_clean.json)
  runs/<corrida>/     salida de cada corrida (config, datos, grafo, modelo, métricas)
  cache/              vectores SBERT reutilizables entre corridas
```

## Qué cambió respecto a Graph-test-2

1. **Las reseñas están en el grafo.** Cada reseña de entrenamiento es un nodo:
   `usuario ─WROTE→ reseña ─ABOUT→ película`, inicializado con el vector SBERT
   de su texto. La atención de KGAT decide qué reseñas pesan más.
2. **Sin fuga de reseñas.** El vector inicial del usuario promedia solo sus
   reseñas de entrenamiento. Antes usaba todas, incluidas las de películas que
   después estaban en test o held-out.
3. **Graph-RAG sobre el grafo.** La evidencia son caminos reales del grafo de
   entrenamiento (por ejemplo, usuario → Interstellar → Christopher Nolan ←
   Inception), ordenados por los pesos de atención del modelo, más el texto de la
   reseña que el usuario escribió sobre la película del camino. Si no hay
   camino, no se llama al LLM ni se inventa una explicación.
4. **Baseline comparable.** Lee la misma partición, el mismo catálogo y usa el
   mismo evaluador que KGAT. Antes tenía su propia partición (70/10/20), su
   propio catálogo y más interacciones (sumaba watched_films).
5. **Métricas completas para los dos modelos:** Recall, Precision, NDCG,
   HitRate y MRR, en @10 y @20.
6. **Una sola definición del modelo.** El error `rel_scale`/`rel_proj` venía de
   tener las clases copiadas en dos archivos.
7. **Reproducible.** Los archivos se leen en orden alfabético y cada sorteo
   tiene su propia semilla. Cada corrida guarda su `config.json` y nada se
   sobrescribe entre corridas.
8. **La clave de Groq se lee solo de la variable de entorno** `GROQ_API_KEY`.

### Verificado en la sesión de desarrollo

- La proyección es PCA. La MLP anterior se eliminó: tenía pesos aleatorios
  fijos, nunca se entrenó, y en validación quedó por debajo de PCA.
- Con el `best_model.pt` anterior, `model.py` + `evaluate.py` reproducen
  exactamente las métricas del informe (test NDCG@10 0,0952, Recall@10 0,0205;
  held-out NDCG@10 0,3053, Recall@10 0,0242).
- La etapa `data` reproduce los mismos tamaños: 180.177 interacciones,
  15.441 en held-out, 131.751 / 16.431 / 16.554 en train / valid / test.
- Con las reseñas como nodos, el grafo completo tiene 242.057 entidades
  (97.403 nodos reseña) y 1.912.983 tripletas, un 11 % más que antes.
- Todas las configuraciones de `configs/` y las dos variantes del baseline
  corren de punta a punta en la prueba de humo.

## Diseño experimental

Las reseñas son parte de la propuesta: el modelo propuesto siempre las usa.
Todos los modelos se comparan sobre la MISMA partición, con el MISMO catálogo y
el MISMO evaluador:

| Config (corrida) | Qué es | Pregunta que responde |
|---|---|---|
| `pca.json` (`pca`) | Modelo propuesto: CKG con nodos reseña, LIKED/NEUTRAL/DISLIKED, SIMILAR_GENRE, SBERT (solo train) proyectado con PCA | — |
| `kgat_original.json` (`kgat_original_lr1e-3`) | KGAT de Wang et al. (2019): una relación de interacción, sin reseñas, sin SBERT, sin SIMILAR_GENRE, con relaciones inversas y normalización por capa | ¿La propuesta mejora a KGAT? |
| `pca_bidireccional.json` (`pca_bidireccional`) | El propuesto con relaciones inversas (grafo bidireccional, como el KGAT original); único cambio respecto a `pca.json` | ¿Conviene que la película reciba de sus usuarios y reseñas? Se adopta solo si el promedio top-5 de validación NDCG@10 llega a 0,126 (pca 0,1208 + ruido 0,005) |
| `lightgcn_sbert.json` (`lightgcn_sbert`) | LightGCN (He et al., 2020) sobre el grafo usuario–película, con la misma inicialización SBERT, sin grafo de conocimiento | ¿El grafo de conocimiento aporta por sobre un GNN que también tiene el texto? |
| baseline TF-IDF (dentro de `pca`) | Híbrido ponderado clásico (contenido TF-IDF + MF o ItemKNN) | ¿Supera a los métodos clásicos? |
| baseline SBERT (dentro de `pca`) | El mismo híbrido con el contenido representado con los vectores SBERT | ¿La ventaja viene del grafo y no solo de tener el texto? |

### Protocolo de comparación

| Regla | Valor |
|---|---|
| Datos | Misma partición, catálogo (36.605 películas), exclusión de lo visto en train y umbral de relevancia (rating ≥ 4) |
| Representación | d = 64 para todos; los modelos con texto usan los mismos vectores SBERT proyectados con PCA |
| Presupuesto de ajuste | Tasa de aprendizaje en {0,0001; 0,001} para los tres modelos neuronales; grilla de 55 (α, γ) para el baseline |
| Selección de época | Máximo NDCG@10 de validación; early stopping de 20 evaluaciones; máximo 200 épocas |
| Selección de hiperparámetro | Promedio de las 5 mejores evaluaciones de validación (robusto a picos aislados, ruido medido ≈ 0,005) |
| Arquitectura | Cada modelo como en su paper; el propuesto como fue diseñado |
| Evaluación final | Test y held-out, una sola vez, con la configuración elegida |
| Semillas | 42, 7 y 13; se reporta promedio ± desviación |

Tasas elegidas con la semilla 42: propuesto 0,0001; KGAT original 0,001;
LightGCN 0,001 (pendiente de confirmar contra 0,0001). Las configs ya traen
esos valores.

## Instalación (una vez)

El entorno virtual vive dentro de esta carpeta (`.venv\`). No se puede mover
de carpeta: si se mueve el proyecto, hay que crearlo de nuevo.

```powershell
cd "C:\Users\Nicob\Downloads\Tesis\NaRec-pipeline"
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

Cada vez que abras PowerShell: `cd` a esta carpeta y `.\.venv\Scripts\Activate.ps1`.

## Cómo correr

Todo desde la carpeta `NaRec-pipeline`, con el entorno activado.

**0. Prueba de humo (1–3 minutos).** Sus números no significan nada.

```powershell
python run_pipeline.py --config configs/smoke.json --stages all
```

**1. Modelo propuesto con sus baselines, tres semillas (~2,9 h por semilla).**
Salta las semillas que ya tienen resultados.

```powershell
python run_pipeline.py --config configs/pca.json --stages all --seeds 42 7 13
```

**2. KGAT original, tres semillas (~1,8 h por semilla).**

```powershell
python run_pipeline.py --config configs/kgat_original.json --stages data,graph,embed,train --seeds 42 7 13
```

**3. LightGCN con SBERT, tres semillas (minutos).**

```powershell
python run_pipeline.py --config configs/lightgcn_sbert.json --stages data,graph,embed,train --seeds 42 7 13
```

**3b. Propuesto con grafo bidireccional, una semilla (~5–6 h estimadas).**
Si la GPU se queda sin memoria, agrega `--set batch_size_cf=512`.

```powershell
python run_pipeline.py --config configs/pca_bidireccional.json --stages data,graph,embed,train --seeds 42
```

**3c. Ablación en Letterboxd, tres semillas cada una.** Mismas condiciones que
`pca`; solo cambia qué información usa el modelo.

| Config | Variante | Reseñas | LIKED/NEUTRAL/DISLIKED | Usuario inicial |
|---|---|---|---|---|
| `v1_resenas.json` | V1 · Reseñas | sí | no (una sola relación) | SBERT de sus reseñas |
| `v2_ratings_grafo.json` | V2 · Ratings + grafo | no | sí | Xavier |
| `v3_ambos.json` | V3 · Ambos (= `pca`) | sí | sí | SBERT de sus reseñas |

```powershell
python run_pipeline.py --config configs/v1_resenas.json --stages data,graph,embed,train --seeds 42 7 13
python run_pipeline.py --config configs/v2_ratings_grafo.json --stages data,graph,embed,train --seeds 42 7 13
python run_pipeline.py --config configs/v3_ambos.json --stages data,graph,embed,train --seeds 42 7 13   # reutiliza pca
```

**3d. Benchmark externo ML1M** (Balloccu et al., ECIR 2023): MovieLens-1M con el
grafo de DBpedia y su partición temporal oficial 60/20/20. Sirve para comparar con
las cifras publicadas de KGAT, CKE, CFKG, PGPR, UCPR, CAFE y PEARLM.

- Datos: `data/benchmark/ml1m/preprocessed/` (del `data.zip` del repositorio
  del benchmark).
- Protocolo del benchmark: todo lo visto es positivo y relevante
  (`positives="all"`, `relevance="all"`). ML1M no tiene reseñas ni varios
  géneros por película, así que no hay nodos reseña ni SIMILAR_GENRE.
- Métricas: además de las nuestras se guarda `ndcg_bench@K`, la NDCG tal como la
  calcula el benchmark (ideal armado solo con los aciertos del top-K). Las
  cifras publicadas en ese benchmark se comparan con `ndcg_bench@10`; nuestra
  NDCG estándar es `ndcg@10`.

Una vez, el texto de las películas desde TMDB (sinopsis + keywords):

```powershell
$env:TMDB_API_KEY = "tu_clave"
python tools/ml1m_tmdb.py
```

Luego, tres semillas de cada modelo:

```powershell
python run_pipeline.py --config configs/ml1m_kgat_original.json --stages data,graph,embed,train --seeds 42 7 13
python run_pipeline.py --config configs/ml1m_v2.json --stages data,graph,embed,train --seeds 42 7 13
```

**4. Tabla final** (promedio ± desviación entre semillas).

```powershell
python compare_runs.py pca kgat_original_lr1e-3 lightgcn_sbert
```

Escribe `runs/comparacion.csv` (una fila por corrida) y `runs/resumen.csv`
(promedio ± desviación por modelo).

**5. Recomendaciones explicadas** (solo modelos KGAT).

```powershell
$env:GROQ_API_KEY = "tu_clave_nueva"
python run_pipeline.py --config configs/pca.json --stages explain --user kurstboy
```

Queda en `runs/pca/recommendations/kurstboy.json`, con los caminos del grafo,
el texto generado, el modelo de LLM que realmente se usó y los parámetros del
Graph-RAG con que se generó (campo `parameters`).

### Parámetros del Graph-RAG

Ninguno se entrena. Están en `narec/config.py` y se pueden cambiar con `--set`.

| Parte | Parámetro | Valor | Qué controla |
|---|---|---|---|
| Recuperación | (fijo) | grafo de train, caminos de 2 saltos | usuario → película que le gustó → director/actor/keyword/género ← recomendada, o ← SIMILAR_GENRE |
| | (fijo) | producto de la atención de KGAT | orden de los caminos (promedio de las 3 capas) |
| | `explain_max_paths` | 6 | caminos por recomendación |
| | `explain_max_per_type` | género 1, keyword 2, actor 2, director 2, SIMILAR_GENRE 2 | variedad de la evidencia |
| | `explain_max_per_seen` | 2 | caminos que pueden pasar por una misma película vista |
| | `explain_review_chars` | 300 | largo del fragmento de reseña (nodo reseña) |
| Generación | `llm_backend` / `groq_model` | groq / openai/gpt-oss-120b | LLM que redacta |
| | `llm_temperature` | 0,7 | variación del texto |
| | `llm_max_tokens` | 1024 | largo máximo de la respuesta |
| | `explain_top_k` | 5 | recomendaciones explicadas por usuario |

Sin caminos no se llama al LLM. No hay chunking: las reseñas tienen como
máximo 107 palabras.

## Salidas de cada corrida

```
runs/<corrida>/
  config.json                  parámetros exactos usados
  data/        split.json, catalog.json, user_seen.json, stats.json
  graph/       triples.npy, entities.json, relations.json, reviews.json, stats.json
  embeddings/  init_embeddings.npy, stats.json
  model/       best_model.pt, training_log.json, metrics.json
  baseline/    metrics.json (TF-IDF y SBERT, cada uno con MF e ItemKNN: α, γ,
               test, held-out, ablación y grilla completa)
  recommendations/<usuario>.json
```

`training_log.json` tiene el mismo formato que antes, así que `losses.py` sirve
para las figuras cambiando la ruta `TRAINING_LOG`.

## Notas

- **Protección contra sobrescritura.** Si una corrida ya existe con otros
  parámetros (por ejemplo, `--set add_inverse_relations=true` sobre `pca`), el
  pipeline se detiene y muestra la diferencia en vez de sobrescribir. Usa otro
  `run_name` o, si de verdad quieres reemplazarla, `--overwrite`. Las rutas de
  datos, el dispositivo y los parámetros del Graph-RAG y del LLM se pueden
  cambiar libremente sobre una corrida existente.

- El usuario `ahbr` no tiene ninguna reseña con rating (1.098 reseñas, todas
  sin nota), por eso quedan 100 de los 101 usuarios. No es efecto del K-core.
- Si la GPU se queda sin memoria con los nodos reseña, baja `batch_size_cf`
  (por ejemplo `--set batch_size_cf=512`). El costo principal es la
  propagación del grafo completo en cada tanda.
- La clave de Groq que estaba escrita en `recommend.py` y en `KEY groq.txt`
  debe revocarse en la consola de Groq y reemplazarse por una nueva en la
  variable de entorno.
