"""utils.py — Funciones pequeñas compartidas por todas las etapas."""
from __future__ import annotations

import json
import os
import random
import sys
import time

import numpy as np

_T0 = time.time()


def log(msg: str) -> None:
    elapsed = time.time() - _T0
    print(f"[{elapsed:7.1f}s] {msg}", flush=True)


def save_json(obj, path: str, indent: int = 1) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent, ensure_ascii=False)


def load_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device(name: str):
    import torch
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def require(path: str, stage: str) -> None:
    if not os.path.exists(path):
        sys.exit(f"Falta {path}. Corre antes la etapa '{stage}'.")
