from __future__ import annotations

"""Комбинаторы для многомерных функций: нормы, поворот, curl и смещение."""

import numpy as np

from .utils import ensure_vector, orthonormal_matrix


def L2norm(funs):
    """Комбинирует 1D-функции в многомерную через L2-норму."""
    def fun(x):
        """Функция проекта; см. комментарии ниже по ходу тела."""
        # xx: Нормализованная копия входного вектора.
        xx = ensure_vector(x)
        # vals: Промежуточный список компонентных значений.
        vals = []
        # grads: Промежуточный список компонентных градиентов.
        grads = np.zeros_like(xx)
        # Цикл по набору элементов/шагов.
        for i, ff in enumerate(funs):
            fi, gi = ff(np.array([xx[i]]))
            vals.append(float(fi))
            grads[i] = float(np.asarray(gi).reshape(-1)[0])
        # vals: Промежуточный список компонентных значений.
        vals = np.asarray(vals)
        norm = np.sqrt(np.sum(vals * vals))
        # Ветвление: обрабатываем отдельный сценарий.
        if norm < 1e-12:
            return 0.0, np.zeros_like(xx)
        return float(norm), vals * grads / norm
    return fun


def L1norm(funs):
    """Комбинирует 1D-функции в многомерную через L1-норму."""
    def fun(x):
        """Функция проекта; см. комментарии ниже по ходу тела."""
        # xx: Нормализованная копия входного вектора.
        xx = ensure_vector(x)
        # vals: Промежуточный список компонентных значений.
        vals = []
        # grads: Промежуточный список компонентных градиентов.
        grads = np.zeros_like(xx)
        # Цикл по набору элементов/шагов.
        for i, ff in enumerate(funs):
            fi, gi = ff(np.array([xx[i]]))
            vals.append(float(fi))
            grads[i] = float(np.asarray(gi).reshape(-1)[0])
        # vals: Промежуточный список компонентных значений.
        vals = np.asarray(vals)
        return float(np.sum(np.abs(vals))), np.sign(vals) * grads
    return fun


def LInfnorm(funs):
    """Комбинирует 1D-функции в многомерную через L∞-норму."""
    def fun(x):
        """Функция проекта; см. комментарии ниже по ходу тела."""
        # xx: Нормализованная копия входного вектора.
        xx = ensure_vector(x)
        # vals: Промежуточный список компонентных значений.
        vals = []
        # grads: Промежуточный список компонентных градиентов.
        grads = np.zeros_like(xx)
        # Цикл по набору элементов/шагов.
        for i, ff in enumerate(funs):
            fi, gi = ff(np.array([xx[i]]))
            vals.append(float(fi))
            grads[i] = float(np.asarray(gi).reshape(-1)[0])
        # vals: Промежуточный список компонентных значений.
        vals = np.asarray(vals)
        idx = int(np.argmax(np.abs(vals)))
        outg = np.zeros_like(xx)
        outg[idx] = np.sign(vals[idx]) * grads[idx]
        return float(np.abs(vals[idx])), outg
    return fun


def Rotation(fun, dim, rot_seed=None, rotationMatrix_=None):
    """Поворачивает пространство входов ортонормальной матрицей."""
    # R: Матрица поворота.
    R = rotationMatrix_ if rotationMatrix_ is not None else orthonormal_matrix(dim, rot_seed)
    def wrapped(x):
        """Функция проекта; см. комментарии ниже по ходу тела."""
        # xx: Нормализованная копия входного вектора.
        xx = ensure_vector(x)
        xr = R @ xx
        f, g = fun(xr)
        return f, R.T @ ensure_vector(g)
    return wrapped


def Curl(fun, scale=0.1, rot_seed=None):
    """Добавляет вихревую добавку к градиенту в первых двух координатах."""
    # R: Матрица поворота.
    R = orthonormal_matrix(2, rot_seed)
    # Ветвление: обрабатываем отдельный сценарий.
    if R.shape[0] == 2:
        # C: Матрица поворота на 90° для curl-добавки.
        C = np.array([[0.0, -1.0], [1.0, 0.0]])
    # Базовый путь, если предыдущие условия не сработали.
    else:
        # C: Матрица поворота на 90° для curl-добавки.
        C = np.eye(R.shape[0])
    def wrapped(x):
        """Функция проекта; см. комментарии ниже по ходу тела."""
        # xx: Нормализованная копия входного вектора.
        xx = ensure_vector(x)
        f, g = fun(xx)
        # Ветвление: обрабатываем отдельный сценарий.
        if xx.size == 1:
            return f, ensure_vector(g)
        swirl = scale * (C @ xx[:2])
        # gg: Модифицированный градиент.
        gg = ensure_vector(g)
        gg[:2] += swirl
        return f, gg
    return wrapped


def OffSet(fun, vector):
    """Смещает аргумент функции на фиксированный вектор."""
    # offset: Вектор смещения.
    offset = ensure_vector(vector)
    def wrapped(x):
        """Функция проекта; см. комментарии ниже по ходу тела."""
        return fun(ensure_vector(x) - offset)
    return wrapped
