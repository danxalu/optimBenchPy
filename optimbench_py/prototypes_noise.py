from __future__ import annotations

"""Обёртки для добавления шума к значению и/или градиенту функции."""

import numpy as np


class NoisyFunction:
    """Обёртка, добавляющая стохастику к значению и/или градиенту базовой функции."""
    def __init__(self, base_fun, sampler, mode, scale, name):
        """Функция проекта; см. комментарии ниже по ходу тела."""
        self.base_fun = base_fun
        self.sampler = sampler
        self.mode = mode
        self.scale = scale
        self.name = name

    def __call__(self, x):
        """Делает объект вызываемым как функцию."""
        f, g = self.base_fun(x)
        n = self.sampler()
        # Ветвление: обрабатываем отдельный сценарий.
        if self.mode in ("gaussian_additive", "cauchy"):
            return f + float(n), np.asarray(g, dtype=float) + float(n)
        # Ветвление: обрабатываем отдельный сценарий.
        if self.mode == "gaussian_multiplicative":
            m = 1.0 + float(n)
            return f * m, np.asarray(g, dtype=float) * m
        # Ветвление: обрабатываем отдельный сценарий.
        if self.mode == "maskout":
            # keep: Набор индексов шагов, которые нужно сохранить в трассе.
            keep = float(n)
            return f, np.asarray(g, dtype=float) * keep
        return f, g

    def expected(self, x, samples=512, seed=None):
        """Численно оценивает математическое ожидание шумной функции по Monte Carlo."""
        # Ветвление: обрабатываем отдельный сценарий.
        if self.mode == "none":
            return self.base_fun(x)
        rng_state = np.random.get_state() if hasattr(np.random, 'get_state') else None
        # Ветвление: обрабатываем отдельный сценарий.
        if seed is not None:
            np.random.seed(seed)
        vals, grads = [], []
        # Цикл по набору элементов/шагов.
        for _ in range(samples):
            f, g = self(x)
            vals.append(float(f))
            grads.append(np.asarray(g, dtype=float))
        # Ветвление: обрабатываем отдельный сценарий.
        if seed is not None and rng_state is not None:
            np.random.set_state(rng_state)
        return float(np.mean(vals)), np.mean(grads, axis=0)


def gaussian_additive(scale, fun):
    """Оборачивает функцию аддитивным гауссовым шумом."""
    return NoisyFunction(fun, lambda: np.random.normal(0.0, scale), "gaussian_additive", scale, f"gauss_add:{scale}")


def gaussian_multiplicative(scale, fun):
    """Оборачивает функцию мультипликативным гауссовым шумом."""
    return NoisyFunction(fun, lambda: np.random.normal(0.0, scale), "gaussian_multiplicative", scale, f"gauss_mul:{scale}")


def cauchy(scale, fun):
    """Оборачивает функцию шумом Коши."""
    return NoisyFunction(fun, lambda: np.random.standard_cauchy() * scale, "cauchy", scale, f"cauchy:{scale}")


def maskout(probability_of_non_zero, fun):
    """С вероятностью зануляет градиент."""
    return NoisyFunction(fun, lambda: 1.0 if np.random.random() < probability_of_non_zero else 0.0, "maskout", probability_of_non_zero, f"maskout:{probability_of_non_zero}")


NOISES = {
    "gaussian_additive": gaussian_additive,
    "gauss_add": gaussian_additive,
    "gaussian_multiplicative": gaussian_multiplicative,
    "gauss_mul": gaussian_multiplicative,
    "cauchy": cauchy,
    "maskout": maskout,
    "None": lambda scale, fun: fun,
    "noiseless": lambda scale, fun: fun,
    "normal": lambda scale, fun: fun,
}


def WrapNoise(noise_name, fun, spec=0.1):
    """Выбирает нужный генератор шума по имени."""
    key = noise_name or "noiseless"
    # Ветвление: обрабатываем отдельный сценарий.
    if key not in NOISES:
        raise KeyError(f"Unknown noise {key}")
    return NOISES[key](spec, fun)
