"""
model.py — ÚNICA definición de TransR y KGAT.

Antes estas clases estaban copiadas en train_kgat.py y en recommend.py; el
error rel_scale / rel_proj apareció justamente porque las dos copias se
desalinearon. Ahora entrenamiento, evaluación y Graph-RAG importan de aquí.

Los nombres de los parámetros son los mismos de la versión anterior, así que
un best_model.pt entrenado con train_kgat.py también carga en estas clases.

    TransR   g(h,r,t) = ‖Wr·eh + er − Wr·et‖²        (Lin et al., 2015)
    KGAT     atención π(h,r,t) = (Wr·et)ᵀ tanh(Wr·eh + er), softmax por cabeza
             Bi-Interaction: LeakyReLU(W1(e + eN)) + LeakyReLU(W2(e ⊙ eN))
             concatenación de las L+1 salidas y score por producto punto
"""
from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint


class TransR(nn.Module):
    """Tabla de entidades, vectores de relación y matrices Wr (compartidas con KGAT)."""

    def __init__(self, n_entities: int, n_relations: int, emb_dim: int):
        super().__init__()
        self.emb_dim = emb_dim
        self.entity_emb = nn.Embedding(n_entities, emb_dim)
        self.rel_emb = nn.Embedding(n_relations, emb_dim)
        self.rel_proj = nn.Embedding(n_relations, emb_dim * emb_dim)
        nn.init.xavier_uniform_(self.entity_emb.weight)
        nn.init.xavier_uniform_(self.rel_emb.weight)
        # Wr parte como identidad + ruido: comienza comportándose como TransE
        eye = torch.eye(emb_dim).unsqueeze(0).repeat(n_relations, 1, 1)
        eye = eye + torch.randn_like(eye) * 0.01
        self.rel_proj.weight.data.copy_(eye.view(n_relations, -1))

    def project(self, e: torch.Tensor, rel_ids: torch.Tensor) -> torch.Tensor:
        Wr = self.rel_proj(rel_ids).view(-1, self.emb_dim, self.emb_dim)
        return F.normalize(torch.bmm(Wr, e.unsqueeze(2)).squeeze(2), p=2, dim=1)

    def score(self, h, r, t) -> torch.Tensor:
        eh = F.normalize(self.entity_emb(h), p=2, dim=1)
        et = F.normalize(self.entity_emb(t), p=2, dim=1)
        er = self.rel_emb(r)
        return ((self.project(eh, r) + er - self.project(et, r)) ** 2).sum(dim=1)

    def kg_loss(self, h, r, t, t_neg) -> torch.Tensor:
        """L_KG = −ln σ(g(h,r,t') − g(h,r,t))"""
        return -F.logsigmoid(self.score(h, r, t_neg) - self.score(h, r, t)).mean()


class KGATLayer(nn.Module):
    def __init__(self, emb_dim: int, n_relations: int, rel_emb: nn.Embedding,
                 rel_proj: nn.Embedding, dropout: float = 0.1, normalize: bool = False):
        super().__init__()
        self.emb_dim = emb_dim
        self.n_relations = n_relations
        self.rel_emb = rel_emb        # compartido con TransR
        self.rel_proj = rel_proj      # compartido con TransR
        self.W1 = nn.Linear(emb_dim, emb_dim, bias=True)
        self.W2 = nn.Linear(emb_dim, emb_dim, bias=True)
        self.dropout = nn.Dropout(dropout)
        self.normalize = normalize
        nn.init.xavier_uniform_(self.W1.weight)
        nn.init.xavier_uniform_(self.W2.weight)

    def attention_scores(self, e_head, e_tail, edge_type) -> torch.Tensor:
        """
        π sin normalizar para cada arista. Se agrupan las aristas por relación:
        una multiplicación por relación en vez de copiar Wr por arista, con
        memoria O(aristas·d) en vez de O(aristas·d²).
        """
        scores = torch.zeros(e_head.shape[0], device=e_head.device, dtype=e_head.dtype)
        for r in range(self.n_relations):
            idx = (edge_type == r).nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                continue
            Wr = self.rel_proj.weight[r].view(self.emb_dim, self.emb_dim)
            er = self.rel_emb.weight[r]
            eh = e_head.index_select(0, idx) @ Wr.t()
            et = e_tail.index_select(0, idx) @ Wr.t()
            scores = scores.index_copy(0, idx, (et * torch.tanh(eh + er)).sum(dim=1))
        return scores

    @staticmethod
    def softmax_by_head(scores, heads, n_nodes) -> torch.Tensor:
        max_s = torch.zeros(n_nodes, device=scores.device, dtype=scores.dtype)
        max_s.scatter_reduce_(0, heads, scores, reduce="amax", include_self=True)
        exp = torch.exp((scores - max_s[heads]).clamp(-10, 10))
        denom = torch.zeros(n_nodes, device=scores.device, dtype=scores.dtype)
        denom.scatter_add_(0, heads, exp)
        return exp / (denom[heads] + 1e-8)

    def attention(self, emb, edge_index, edge_type) -> torch.Tensor:
        heads, tails = edge_index[0], edge_index[1]
        raw = self.attention_scores(emb[heads], emb[tails], edge_type)
        return self.softmax_by_head(raw, heads, emb.shape[0])

    def forward(self, emb, edge_index, edge_type) -> torch.Tensor:
        heads, tails = edge_index[0], edge_index[1]
        weights = self.attention(emb, edge_index, edge_type)
        e_n = torch.zeros_like(emb)
        e_n.scatter_add_(0, heads.unsqueeze(1).expand(-1, self.emb_dim),
                         weights.unsqueeze(1) * emb[tails])
        out = F.leaky_relu(self.W1(emb + e_n)) + F.leaky_relu(self.W2(emb * e_n))
        out = self.dropout(out)
        return F.normalize(out, p=2, dim=1) if self.normalize else out


class KGAT(nn.Module):
    def __init__(self, n_entities: int, n_relations: int, emb_dim: int, n_layers: int,
                 transr: TransR, dropout: float = 0.1, normalize: bool = False):
        super().__init__()
        self.emb_dim = emb_dim
        self.n_layers = n_layers
        self.entity_emb = transr.entity_emb          # misma tabla que TransR
        self.layers = nn.ModuleList([
            KGATLayer(emb_dim, n_relations, transr.rel_emb, transr.rel_proj, dropout, normalize)
            for _ in range(n_layers)
        ])

    def forward(self, edge_index, edge_type) -> torch.Tensor:
        """Devuelve [e(0) | e(1) | … | e(L)] para todas las entidades."""
        emb = self.entity_emb.weight
        outs = [emb]
        for layer in self.layers:
            if self.training:
                # checkpointing: recalcula activaciones en el backward para ahorrar memoria
                emb = torch.utils.checkpoint.checkpoint(layer, emb, edge_index, edge_type,
                                                        use_reentrant=False)
            else:
                emb = layer(emb, edge_index, edge_type)
            outs.append(emb)
        return torch.cat(outs, dim=1)

    @torch.no_grad()
    def forward_with_attention(self, edge_index, edge_type) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Igual que forward (en modo evaluación) pero devuelve además la atención de cada capa."""
        emb = self.entity_emb.weight
        outs, attn = [emb], []
        for layer in self.layers:
            attn.append(layer.attention(emb, edge_index, edge_type))
            emb = layer(emb, edge_index, edge_type)
            outs.append(emb)
        return torch.cat(outs, dim=1), attn

    def bpr_loss(self, users, pos, neg, all_emb, l2_reg: float) -> torch.Tensor:
        """L_CF = −ln σ(ŷ(u,i) − ŷ(u,j)) + regularización L2 de los vectores iniciales."""
        u, p, n = all_emb[users], all_emb[pos], all_emb[neg]
        loss = -F.logsigmoid((u * p).sum(1) - (u * n).sum(1)).mean()
        w = self.entity_emb.weight
        reg = (w[users].norm(2).pow(2) + w[pos].norm(2).pow(2) + w[neg].norm(2).pow(2)) / users.shape[0]
        return loss + l2_reg * reg


class LightGCN(nn.Module):
    """
    LightGCN (He et al., SIGIR 2020): propagación lineal sobre el grafo
    usuario–película, sin atención, sin transformaciones y sin grafo de
    conocimiento. e(l+1) = Â · e(l), con Â la adyacencia simétrica normalizada
    D^-1/2 A D^-1/2. Representación final: promedio de las L+1 capas.

    Se usa como comparación: con la misma inicialización SBERT que el modelo
    propuesto, mide cuánto aporta el grafo de conocimiento por sobre un GNN
    que también tiene el texto.
    """

    def __init__(self, n_entities: int, emb_dim: int, n_layers: int, pairs, device):
        super().__init__()
        self.n_layers = n_layers
        self.entity_emb = nn.Embedding(n_entities, emb_dim)
        nn.init.xavier_uniform_(self.entity_emb.weight)
        u = torch.as_tensor(pairs[:, 0], dtype=torch.long)
        m = torch.as_tensor(pairs[:, 1], dtype=torch.long)
        rows, cols = torch.cat([u, m]), torch.cat([m, u])          # grafo no dirigido
        deg = torch.zeros(n_entities).index_add_(0, rows, torch.ones(len(rows)))
        inv_sqrt = deg.pow(-0.5)
        inv_sqrt[torch.isinf(inv_sqrt)] = 0
        values = inv_sqrt[rows] * inv_sqrt[cols]
        self.register_buffer("adj", torch.sparse_coo_tensor(
            torch.stack([rows, cols]), values, (n_entities, n_entities),
            check_invariants=True).coalesce(),
            persistent=False)   # se reconstruye desde los pares; no va en el checkpoint
        self.to(device)

    def forward(self, edge_index=None, edge_type=None) -> torch.Tensor:
        emb = self.entity_emb.weight
        total = emb
        for _ in range(self.n_layers):
            emb = torch.sparse.mm(self.adj, emb)
            total = total + emb
        return total / (self.n_layers + 1)

    def bpr_loss(self, users, pos, neg, all_emb, l2_reg: float) -> torch.Tensor:
        return KGAT.bpr_loss(self, users, pos, neg, all_emb, l2_reg)


def build_model(n_entities: int, n_relations: int, cfg, device) -> Tuple[TransR, KGAT]:
    transr = TransR(n_entities, n_relations, cfg.emb_dim).to(device)
    model = KGAT(n_entities, n_relations, cfg.emb_dim, cfg.n_layers, transr,
                 cfg.dropout, cfg.normalize_layer_output).to(device)
    assert model.entity_emb is transr.entity_emb
    return transr, model
