"""
run_pipeline.py — Punto de entrada único del proyecto NaRec.

Etapas, en orden: data → graph → embed → train → eval → baseline → explain
(eval es opcional: recalcula las métricas con el modelo ya entrenado)

Ejemplos (desde la carpeta NaRec-pipeline, con el entorno virtual activado):

    # Modelo propuesto completo + baselines TF-IDF y SBERT
    python run_pipeline.py --config configs/pca.json --stages all

    # KGAT original sobre la misma partición
    python run_pipeline.py --config configs/kgat_original.json --stages data,graph,embed,train

    # Solo los baselines, con un modelo ya entrenado
    python run_pipeline.py --config configs/pca.json --stages baseline

    # Recomendaciones explicadas para un usuario
    python run_pipeline.py --config configs/pca.json --stages explain --user kurstboy

    # Mismo experimento con tres semillas (salta las que ya están hechas)
    python run_pipeline.py --config configs/pca.json --stages all --seeds 42 7 13

    # Propuesto con grafo bidireccional (relaciones inversas)
    python run_pipeline.py --config configs/pca_bidireccional.json --stages data,graph,embed,train --seeds 42

    # Cambiar cualquier parámetro sin editar archivos
    # (si la corrida ya existe con otros parámetros, el pipeline se detiene:
    #  usa otro run_name o --overwrite)
    python run_pipeline.py --config configs/lightgcn_sbert.json --stages data,graph,embed,train --set lr=0.0001 run_name=lightgcn_sbert_lr1e-4
"""
import argparse
import copy
import json
import os
import sys

from narec import baseline, data, embeddings, explain, graph, train
from narec.config import Config
from narec.utils import log

ORDER = ["data", "graph", "embed", "train", "eval", "baseline", "explain"]
# "all" no incluye explain: necesita un usuario y una clave de API
ALL = ["data", "graph", "embed", "train", "baseline"]
DEFAULT_SEED = 42
# Parámetros que no cambian los resultados del modelo: se pueden variar sobre
# una corrida existente (por ejemplo, para la etapa explain o si se mueve la carpeta).
FREE_KEYS = {"reviews_dir", "movies_file", "runs_dir", "cache_dir", "device",
             "sbert_batch_size", "llm_backend", "groq_model", "claude_model", "gemini_model",
             "exclude_valid_in_test"}   # solo cambia la evaluación (etapa eval), no el entrenamiento
FREE_PREFIXES = ("explain_", "llm_", "_")


def seed_run_name(base: str, seed: int) -> str:
    """La semilla 42 conserva el nombre base; las demás llevan el sufijo _s<semilla>."""
    return base if seed == DEFAULT_SEED else f"{base}_s{seed}"


def already_done(cfg: Config, stages) -> bool:
    """True si ya existen los resultados finales de las etapas pedidas."""
    outputs = []
    if "train" in stages:
        outputs.append(os.path.join(cfg.run_dir, "model", "metrics.json"))
    if "baseline" in stages:
        outputs.append(os.path.join(cfg.run_dir, "baseline", "metrics.json"))
    return bool(outputs) and all(os.path.exists(o) for o in outputs)


def check_overwrite(cfg: Config, overwrite: bool) -> None:
    """
    Si la carpeta de la corrida ya existe con OTROS parámetros, se detiene en vez
    de sobrescribir resultados que pueden haber tomado horas. Solo compara los
    parámetros que afectan los resultados y que existen en ambas versiones.
    """
    path = os.path.join(cfg.run_dir, "config.json")
    if overwrite or not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        saved = json.load(f)
    current = vars(cfg)
    diffs = [k for k in sorted(set(saved) & set(current))
             if k not in FREE_KEYS and not k.startswith(FREE_PREFIXES) and saved[k] != current[k]]
    if diffs:
        detail = "\n".join(f"    {k}: guardado {saved[k]!r} → pedido {current[k]!r}" for k in diffs)
        sys.exit(f"La corrida '{cfg.run_name}' ya existe en {cfg.run_dir} con otros parámetros:\n"
                 f"{detail}\n"
                 f"Para no perder esos resultados, usa otro nombre (--set run_name=...).\n"
                 f"Si de verdad quieres reemplazarla, agrega --overwrite.")


def run_stages(cfg: Config, stages, users, overwrite: bool = False) -> None:
    check_overwrite(cfg, overwrite)
    cfg.save(f"{cfg.run_dir}/config.json")
    log(f"Corrida '{cfg.run_name}' (semilla {cfg.seed}) · etapas: {', '.join(stages)} "
        f"· salida en {cfg.run_dir}")
    for stage in sorted(stages, key=ORDER.index):
        if stage == "data":
            data.run(cfg)
        elif stage == "graph":
            graph.run(cfg)
        elif stage == "embed":
            embeddings.run(cfg)
        elif stage == "train":
            train.run(cfg)
        elif stage == "eval":       # recalcula metrics.json con el modelo guardado, sin reentrenar
            train.evaluate_saved(cfg)
        elif stage == "baseline":
            baseline.run(cfg)
        elif stage == "explain":
            explain.run(cfg, users)


def main() -> None:
    p = argparse.ArgumentParser(description="Pipeline NaRec: CKG + KGAT + Graph-RAG")
    p.add_argument("--config", help="archivo JSON con los parámetros que cambian")
    p.add_argument("--stages", default="all",
                   help="etapas separadas por coma, o 'all' (" + ",".join(ORDER) + ")")
    p.add_argument("--set", nargs="*", default=[], metavar="CLAVE=VALOR",
                   help="sobrescribe parámetros, p. ej. epochs=50")
    p.add_argument("--seeds", nargs="*", type=int, default=None,
                   help="corre el mismo experimento con varias semillas, una tras otra "
                        "(p. ej. --seeds 42 7 13). Salta las que ya tienen resultados.")
    p.add_argument("--user", nargs="*", default=[], help="usuarios para la etapa explain")
    p.add_argument("--overwrite", action="store_true",
                   help="permite reemplazar una corrida existente que tiene otros parámetros")
    args = p.parse_args()

    cfg = Config.load(args.config, args.set)
    stages = ALL if args.stages == "all" else [s.strip() for s in args.stages.split(",")]
    unknown = set(stages) - set(ORDER)
    if unknown:
        sys.exit(f"Etapas desconocidas: {', '.join(sorted(unknown))}")
    if "explain" in stages and not args.user:
        sys.exit("La etapa explain necesita --user <nombre>")

    if not args.seeds:
        run_stages(cfg, stages, args.user, args.overwrite)
    else:
        base = cfg.run_name
        for seed in args.seeds:
            run_cfg = copy.deepcopy(cfg)
            run_cfg.seed = seed
            run_cfg.run_name = seed_run_name(base, seed)
            if already_done(run_cfg, stages):
                log(f"Corrida '{run_cfg.run_name}' ya tiene resultados: se salta.")
                continue
            run_stages(run_cfg, stages, args.user, args.overwrite)
    log("Listo.")


if __name__ == "__main__":
    main()
