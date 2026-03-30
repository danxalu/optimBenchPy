from __future__ import annotations

"""Небольшие утилиты проекта: копирование словарей, pickle, генерация seed и линейная алгебра."""

import itertools
import pickle
from pathlib import Path
from typing import Any

import numpy as np

COLOURS = {
    "red": np.array([0.80, 0.20, 0.20]),
    "violet": np.array([0.53, 0.35, 0.72]),
    "orange": np.array([0.94, 0.58, 0.10]),
    "yellow": np.array([0.86, 0.78, 0.25]),
    "green": np.array([0.22, 0.58, 0.36]),
    "blue": np.array([0.18, 0.40, 0.78]),
    "white": np.array([1.0, 1.0, 1.0]),
}


def table_copy(obj: dict | None) -> dict:
    """Создаёт неглубокую копию словаря и корректно обрабатывает None."""
    return dict(obj or {})



def sort_by_value(d: dict) -> list:
    """Сортирует словарь по значениям."""
    return sorted(d.items(), key=lambda kv: kv[1])



def save_pickle(obj: Any, path: str | Path) -> None:
    """Сохраняет объект в pickle-файл."""
    with open(path, "wb") as f:
        pickle.dump(obj, f)



def load_pickle(path: str | Path) -> Any:
    """Загружает объект из pickle-файла."""
    with open(path, "rb") as f:
        return pickle.load(f)



def deterministic_seeds(n: int, start_seed: int = 15485863) -> list[int]:
    """Генерирует воспроизводимую последовательность seed-значений."""
    return [start_seed + 97 * i for i in range(n)]



def orthonormal_matrix(dim: int, seed: int | None = None) -> np.ndarray:
    """Строит случайную ортонормальную матрицу через QR-разложение."""
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(dim, dim)))
    # d: Направление поиска.
    d = np.sign(np.diag(r))
    d[d == 0] = 1.0
    return q @ np.diag(d)



def ensure_vector(x: Any) -> np.ndarray:
    """Приводит вход к одномерному numpy-вектору float."""
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    return arr.astype(float).reshape(-1)



def product_dict(name: str, spec: dict) -> list[dict]:
    """Разворачивает словарь гиперпараметров в декартово произведение конфигураций."""
    scalar = {}
    varying = {}
    # Цикл по набору элементов/шагов.
    for k, v in spec.items():
        # Ветвление: обрабатываем отдельный сценарий.
        if isinstance(v, (list, tuple)):
            varying[k] = list(v)
        # Базовый путь, если предыдущие условия не сработали.
        else:
            scalar[k] = v
    # Ветвление: обрабатываем отдельный сценарий.
    if not varying:
        return [table_copy(scalar)]
    keys = list(varying)
    values = [varying[k] for k in keys]
    out = []
    # Цикл по набору элементов/шагов.
    for combo in itertools.product(*values):
        row = table_copy(scalar)
        # Цикл по набору элементов/шагов.
        for k, v in zip(keys, combo):
            row[k] = v
        out.append(row)
    return out
