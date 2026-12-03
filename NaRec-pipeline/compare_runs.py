"""
compare_runs.py — Junta las métricas de todas las corridas en dos tablas.

    python compare_runs.py                                  # todas las corridas de runs/
    python compare_runs.py pca kgat_original_lr1e-3 lightgcn_sbert

Al pasar un nombre base se incluyen también sus semillas (pca, pca_s7, pca_s13…).

Escribe:
    runs/comparacion.csv   una fila por corrida y modelo, con todas las métricas y
                           la validación (promedio de las 5 mejores evaluaciones)
    runs/resumen.csv       promedio ± desviación entre semillas de cada modelo

El baseline de cada corrida usa la misma partición que su modelo de grafo.
"""
import csv
import json
import os
import re
import statistics as st
import sys

RUNS = "runs"
METRICS = ["recall@10", "ndcg@10", "precision@10", "hit_rate@10", "mrr@10",
           "recall@20", "ndcg@20"]
BASELINES = (("contenido_mf", "TF-IDF + MF"), ("contenido_knn", "TF-IDF + ItemKNN"),
             ("semantico_mf", "SBERT + MF"), ("semantico_knn", "SBERT + ItemKNN"))
SEED_SUFFIX = re.compile(r"_s\d+$")


def valid_top5(run):
    """Promedio de las 5 mejores evaluaciones de validación (criterio de selección)."""
    path = os.path.join(RUNS, run, "model", "training_log.json")
    if not os.path.exists(path):
        return None
    values = sorted((row.get("ndcg@10", 0.0) for row in json.load(open(path, encoding="utf-8"))),
                    reverse=True)
    return round(st.mean(values[:5]), 4) if values else None


def rows_for(run):
    group = SEED_SUFFIX.sub("", run)
    rows = []
    model_file = os.path.join(RUNS, run, "model", "metrics.json")
    if os.path.exists(model_file):
        m = json.load(open(model_file, encoding="utf-8"))
        name = {"kgat": "KGAT", "lightgcn": "LightGCN"}.get(m.get("model", "kgat"), m.get("model"))
        rows.append({"run": run, "group": group, "model": name,
                     "detail": f"época {m['best_epoch']}", "metrics": m, "valid": valid_top5(run)})
    base_file = os.path.join(RUNS, run, "baseline", "metrics.json")
    if os.path.exists(base_file):
        b = json.load(open(base_file, encoding="utf-8"))
        for key, label in BASELINES:
            if key in b:
                rows.append({"run": run, "group": group, "model": label,
                             "detail": f"α={b[key]['alpha']}, γ={b[key]['gamma']}",
                             "metrics": b[key], "valid": None})
    return rows


def select_runs(args):
    all_runs = sorted(d for d in os.listdir(RUNS) if os.path.isdir(os.path.join(RUNS, d)))
    if not args:
        return all_runs
    return [r for r in all_runs if SEED_SUFFIX.sub("", r) in args or r in args]


def fmt(values):
    if len(values) == 1:
        return f"{values[0]:.4f}"
    return f"{st.mean(values):.4f} ± {st.stdev(values):.4f}"


def main():
    runs = select_runs(sys.argv[1:])
    table = [row for run in runs for row in rows_for(run)]
    if not table:
        sys.exit("No hay métricas todavía. Corre primero las etapas train o baseline.")

    cols = [f"{part} {m}" for part in ("test", "held_out") for m in METRICS]
    with open(os.path.join(RUNS, "comparacion.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["corrida", "modelo", "detalle", "valid ndcg@10 (top-5)"] + cols)
        for r in table:
            w.writerow([r["run"], r["model"], r["detail"], r["valid"]] +
                       [round(r["metrics"].get(part, {}).get(k, 0.0), 4)
                        for part in ("test", "held_out") for k in METRICS])

    groups = {}
    for r in table:
        groups.setdefault((r["group"], r["model"]), []).append(r)
    with open(os.path.join(RUNS, "resumen.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["experimento", "modelo", "semillas"] +
                   [f"{c} {s}" for c in cols for s in ("promedio", "desviacion")])
        for (group, model), rows in groups.items():
            out = [group, model, len(rows)]
            for part in ("test", "held_out"):
                for k in METRICS:
                    vals = [r["metrics"].get(part, {}).get(k, 0.0) for r in rows]
                    out += [round(st.mean(vals), 4),
                            round(st.stdev(vals), 4) if len(vals) > 1 else ""]
            w.writerow(out)

    print("experimento | modelo | semillas | valid NDCG@10 | test NDCG@10 | test R@10 | "
          "held-out NDCG@10 | held-out R@10")
    for (group, model), rows in groups.items():
        get = lambda part, k: [r["metrics"].get(part, {}).get(k, 0.0) for r in rows]
        valid = [r["valid"] for r in rows if r["valid"] is not None]
        print(f"{group} | {model} | {len(rows)} | {fmt(valid) if valid else '—'} | "
              f"{fmt(get('test', 'ndcg@10'))} | {fmt(get('test', 'recall@10'))} | "
              f"{fmt(get('held_out', 'ndcg@10'))} | {fmt(get('held_out', 'recall@10'))}")
    print(f"\nDetalle por corrida en {RUNS}/comparacion.csv · resumen en {RUNS}/resumen.csv")


if __name__ == "__main__":
    main()
