"""
train.py — Etapa 4: entrenamiento de KGAT con optimización alternada.

En cada época:
    1. TransR recorre todas las tripletas del grafo (L_KG), con negativos del
       mismo tipo que la cola verdadera.
    2. KGAT recorre los pares (usuario, película que le gustó) con BPR (L_CF);
       cada tanda propaga el grafo completo por las L capas.
Las dos pérdidas actualizan la misma tabla de entidades, relaciones y Wr.

Cada eval_every épocas se mide selection_metric en validación y se guarda el
mejor modelo; se detiene tras early_stop evaluaciones sin mejora. Al final se
evalúa UNA vez en test y en held-out con todas las métricas.

Salidas en runs/<nombre>/model/: best_model.pt, training_log.json, metrics.json
"""
from __future__ import annotations

import math
import os
import time
from collections import defaultdict
from typing import Dict, List

import numpy as np
import torch

from .config import Config
from .data import load_split
from .evaluate import evaluate_rankings, relevant_sets, top_k_from_scores
from .graph import load_graph
from .model import LightGCN, build_model
from .utils import get_device, load_json, log, require, save_json, set_seed


class TrainingData:
    """Todo lo que el entrenamiento y la evaluación necesitan, en ids de entidad."""

    def __init__(self, cfg: Config, device):
        require(os.path.join(cfg.run_dir, "graph", "triples.npy"), "graph")
        require(os.path.join(cfg.run_dir, "embeddings", "init_embeddings.npy"), "embed")
        self.cfg = cfg
        self.device = device
        triples, self.entities, self.relations, _ = load_graph(cfg)
        self.split, catalog, _ = load_split(cfg)
        self.index = {e: i for i, e in enumerate(self.entities)}
        self.n_entities = len(self.entities)
        self.n_relations = len(self.relations)

        t = torch.as_tensor(triples, dtype=torch.long)
        self.heads, self.rels, self.tails = t[:, 0].to(device), t[:, 1].to(device), t[:, 2].to(device)
        self.edge_index = torch.stack([self.heads, self.tails])
        self.edge_type = self.rels

        self.movie_ids = np.array([self.index[f"movie::{m}"] for m in catalog], dtype=np.int64)
        self.movie_col = {int(e): c for c, e in enumerate(self.movie_ids)}

        def uid(u): return self.index.get(f"user::{u}")
        def mid(m): return self.index.get(f"movie::{m}")
        self.uid, self.mid = uid, mid

        self.train_pos: Dict[int, set] = defaultdict(set)
        self.train_seen: Dict[int, set] = defaultdict(set)
        pairs = []
        for i in self.split["train"]:
            u, m = uid(i["user"]), mid(i["movie"])
            self.train_seen[u].add(m)
            if cfg.positives == "all" or i["rating"] >= cfg.like_threshold:
                self.train_pos[u].add(m)
                pairs.append((u, m))
        self.train_pairs = np.asarray(pairs, dtype=np.int64)
        self.users = sorted(self.train_seen)
        self.excluded = {row: np.array([self.movie_col[m] for m in self.train_seen[u]], dtype=np.int64)
                         for row, u in enumerate(self.users)}
        # Para test con exclude_valid_in_test: train + validación (protocolo del benchmark ML1M)
        valid_seen: Dict[int, set] = defaultdict(set)
        for i in self.split["valid"]:
            u, m = uid(i["user"]), mid(i["movie"])
            if u is not None and m is not None:
                valid_seen[u].add(m)
        self.excluded_test = {row: np.array([self.movie_col[m] for m in self.train_seen[u] | valid_seen[u]],
                                            dtype=np.int64)
                              for row, u in enumerate(self.users)}

        # Colas válidas por relación, para negativos de TransR coherentes con el tipo
        self.tail_pools = {r: torch.unique(self.tails[self.rels == r])
                           for r in range(self.n_relations) if (self.rels == r).any()}

    def ground_truth(self, part: str) -> Dict[int, set]:
        # "like": relevante si rating >= like_threshold · "all": todo lo visto en la partición
        threshold = self.cfg.like_threshold if self.cfg.relevance == "like" else float("-inf")
        rel = relevant_sets(self.split[part], threshold)
        out = {}
        for user, movies in rel.items():
            u = self.uid(user)
            if u is None:
                continue
            ids = {self.mid(m) for m in movies if self.mid(m) is not None}
            if ids:
                out[u] = ids
        return out


def sample_bpr_negatives(users: np.ndarray, data: TrainingData, rng: np.random.Generator) -> np.ndarray:
    """Película al azar del catálogo que no esté entre las positivas de train del usuario."""
    neg = data.movie_ids[rng.integers(0, len(data.movie_ids), len(users))]
    for _ in range(50):
        bad = np.fromiter((n in data.train_pos[u] for u, n in zip(users, neg)), bool, len(users))
        if not bad.any():
            break
        neg[bad] = data.movie_ids[rng.integers(0, len(data.movie_ids), int(bad.sum()))]
    return neg


def sample_kg_negatives(r: torch.Tensor, data: TrainingData) -> torch.Tensor:
    neg = torch.empty_like(r)
    for rel in torch.unique(r).tolist():
        idx = (r == rel).nonzero(as_tuple=True)[0]
        pool = data.tail_pools[rel]
        neg[idx] = pool[torch.randint(0, pool.numel(), (idx.numel(),), device=pool.device)]
    return neg


@torch.no_grad()
def rank_users(model, data: TrainingData, k: int, excluded=None) -> Dict[int, List[int]]:
    model.eval()
    all_emb = model(data.edge_index, data.edge_type)
    u = all_emb[torch.as_tensor(data.users, device=data.device)]
    m = all_emb[torch.as_tensor(data.movie_ids, device=data.device)]
    top = top_k_from_scores(u @ m.t(), data.movie_ids, data.excluded if excluded is None else excluded, k)
    return dict(zip(data.users, top))


def evaluate_model(model, data: TrainingData, part: str) -> Dict[str, float]:
    excluded = data.excluded_test if (part == "test" and data.cfg.exclude_valid_in_test) else data.excluded
    rankings = rank_users(model, data, max(data.cfg.ks), excluded)
    return evaluate_rankings(rankings, data.ground_truth(part), data.cfg.ks)


def build(cfg: Config, data: TrainingData, device):
    """Crea el modelo (y TransR si es KGAT) con los vectores iniciales de la etapa embed."""
    init = torch.from_numpy(np.load(os.path.join(cfg.run_dir, "embeddings", "init_embeddings.npy")))
    if cfg.model == "lightgcn":
        model = LightGCN(data.n_entities, cfg.emb_dim, cfg.n_layers, data.train_pairs, device)
        model.entity_emb.weight.data.copy_(init)
        return None, model
    if cfg.model == "kgat":
        transr, model = build_model(data.n_entities, data.n_relations, cfg, device)
        transr.entity_emb.weight.data.copy_(init)
        return transr, model
    raise ValueError(f"model desconocido: {cfg.model}")


def final_metrics(model, data: TrainingData, cfg: Config, best_epoch, best) -> Dict:
    metrics = {
        "model": cfg.model,
        "best_epoch": best_epoch,
        f"best_valid_{cfg.selection_metric}": best,
        "exclude_valid_in_test": cfg.exclude_valid_in_test,
        "valid": evaluate_model(model, data, "valid"),
        "test": evaluate_model(model, data, "test"),
        "held_out": evaluate_model(model, data, "held_out"),
    }
    save_json(metrics, os.path.join(cfg.run_dir, "model", "metrics.json"))
    log(f"  Mejor época {best_epoch}")
    for part in ("test", "held_out"):
        m = metrics[part]
        if not m:          # el benchmark ML1M no tiene held-out
            continue
        keys = ["recall@10", "ndcg@10", "precision@10", "hit_rate@10", "mrr@10"]
        if cfg.dataset == "ml1m":
            keys.append("ndcg_bench@10")
        log(f"  {part:<8} " + " · ".join(f"{k} {m.get(k, 0):.4f}" for k in keys))
    return metrics


def evaluate_saved(cfg: Config) -> Dict:
    """
    Etapa EVAL: vuelve a calcular metrics.json con el best_model.pt ya entrenado,
    sin reentrenar (p. ej. tras cambiar el protocolo de evaluación). Conserva la
    mejor época y su NDCG de validación; la versión anterior queda en
    metrics_prev.json.
    """
    log("── Etapa EVAL (modelo guardado) ───────────────────────────")
    path = os.path.join(cfg.run_dir, "model", "best_model.pt")
    require(path, "train")
    device = get_device(cfg.device)
    data = TrainingData(cfg, device)
    _, model = build(cfg, data, device)
    model.load_state_dict(torch.load(path, map_location=device))
    old_path = os.path.join(cfg.run_dir, "model", "metrics.json")
    best_epoch, best = None, None
    if os.path.exists(old_path):
        old = load_json(old_path)
        best_epoch, best = old.get("best_epoch"), old.get(f"best_valid_{cfg.selection_metric}")
        save_json(old, os.path.join(cfg.run_dir, "model", "metrics_prev.json"))
    return final_metrics(model, data, cfg, best_epoch, best)


def run(cfg: Config) -> Dict:
    log("── Etapa TRAIN ────────────────────────────────────────────")
    set_seed(cfg.seed)
    device = get_device(cfg.device)
    data = TrainingData(cfg, device)
    transr, model = build(cfg, data, device)
    if transr is None:   # LightGCN: solo el grafo usuario–película, sin TransR
        n_edges, params = 2 * len(data.train_pairs), list(model.parameters())
    else:
        n_edges = len(data.heads)
        params = list({id(p): p for p in list(model.parameters()) + list(transr.parameters())}.values())
    log(f"  Modelo {cfg.model} · dispositivo {device} · {data.n_entities:,} entidades · "
        f"{n_edges:,} aristas · {sum(p.numel() for p in params):,} parámetros · "
        f"{len(data.train_pairs):,} pares positivos")

    decay = lambda ep: 1.0 if ep < cfg.lr_decay_start else 0.95 ** ((ep - cfg.lr_decay_start) // 10)
    opt_cf = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sch_cf = torch.optim.lr_scheduler.LambdaLR(opt_cf, decay)
    if transr is not None:
        opt_kg = torch.optim.Adam(transr.parameters(), lr=cfg.lr)
        sch_kg = torch.optim.lr_scheduler.LambdaLR(opt_kg, decay)

    out_dir = os.path.join(cfg.run_dir, "model")
    os.makedirs(out_dir, exist_ok=True)
    best_path = os.path.join(out_dir, "best_model.pt")
    rng = np.random.default_rng(cfg.seed)
    n_kg = len(data.heads)
    log_rows, best, best_epoch, no_improve = [], -1.0, 0, 0

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        model.train()

        # ── 1. TransR sobre todas las tripletas (solo KGAT) ────────────────
        kg_loss_sum, n_kg_batches = 0.0, max(1, n_kg // cfg.batch_size_kg)
        if transr is None:
            n_kg_batches = 0
        else:
            transr.train()
            perm = torch.randperm(n_kg, device=device)
        for b in range(n_kg_batches):
            idx = perm[b * cfg.batch_size_kg:(b + 1) * cfg.batch_size_kg]
            h, r, t = data.heads[idx], data.rels[idx], data.tails[idx]
            opt_kg.zero_grad()
            loss = transr.kg_loss(h, r, t, sample_kg_negatives(r, data))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(transr.parameters(), cfg.grad_clip)
            opt_kg.step()
            kg_loss_sum += loss.item()

        # ── 2. KGAT + BPR sobre los pares positivos ────────────────────────
        pairs = data.train_pairs[rng.permutation(len(data.train_pairs))]
        cf_loss_sum, n_cf_batches = 0.0, max(1, math.ceil(len(pairs) / cfg.batch_size_cf))
        for b in range(n_cf_batches):
            batch = pairs[b * cfg.batch_size_cf:(b + 1) * cfg.batch_size_cf]
            neg = sample_bpr_negatives(batch[:, 0], data, rng)
            users = torch.as_tensor(batch[:, 0], device=device)
            pos = torch.as_tensor(batch[:, 1], device=device)
            negs = torch.as_tensor(neg, device=device)
            opt_cf.zero_grad()
            all_emb = model(data.edge_index, data.edge_type)
            loss = model.bpr_loss(users, pos, negs, all_emb, cfg.l2_reg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt_cf.step()
            cf_loss_sum += loss.item()

        sch_cf.step()
        if transr is not None:
            sch_kg.step()
        kg_avg, cf_avg = kg_loss_sum / max(1, n_kg_batches), cf_loss_sum / n_cf_batches
        secs = time.time() - t0

        if epoch % cfg.eval_every == 0 or epoch == cfg.epochs:
            valid = evaluate_model(model, data, "valid")
            score = valid.get(cfg.selection_metric, 0.0)
            row = {"epoch": epoch, "loss_kg": round(kg_avg, 6), "loss_cf": round(cf_avg, 6),
                   "seconds": round(secs, 1), **{k: round(v, 4) for k, v in valid.items()
                                                 if k != "n_users"}}
            log_rows.append(row)
            mark = ""
            if score > best:
                best, best_epoch, no_improve, mark = score, epoch, 0, "  ← mejor"
                torch.save(model.state_dict(), best_path)
            else:
                no_improve += 1
            log(f"  época {epoch:>4} · {secs:5.1f}s · KG {kg_avg:.4f} · CF {cf_avg:.4f} · "
                f"R@10 {valid.get('recall@10', 0):.4f} · NDCG@10 {valid.get('ndcg@10', 0):.4f}{mark}")
            save_json(log_rows, os.path.join(out_dir, "training_log.json"))
            if no_improve >= cfg.early_stop:
                log(f"  Early stopping en la época {epoch}")
                break
        elif epoch % 10 == 0:
            log(f"  época {epoch:>4} · {secs:5.1f}s · KG {kg_avg:.4f} · CF {cf_avg:.4f}")

    # ── Evaluación final, una sola vez, con el mejor modelo ───────────────
    model.load_state_dict(torch.load(best_path, map_location=device))
    return final_metrics(model, data, cfg, best_epoch, best)
