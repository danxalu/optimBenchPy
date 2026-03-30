from __future__ import annotations

"""Одна ячейка матрицы benchmark: конкретный алгоритм, конкретная функция, несколько повторов."""

import math

import numpy as np

from .utils import COLOURS, deterministic_seeds, ensure_vector


class experiment_entry:
    """Один benchmark-эксперимент для пары «алгоритм × функция»."""
    def __init__(self, algo, fun, repetitions=10, steps=100):
        """Функция проекта; см. комментарии ниже по ходу тела."""
        self.algo = algo
        self.fun = fun
        self.opt = dict(algo.config)
        self.repetitions = int(repetitions)
        self.steps = int(steps)
        self.seeds = deterministic_seeds(self.repetitions)
        self.fmins = []
        self.xmins = []
        self.fmin = None
        self.xmin = None
        self.colour = None
        self.normalisedValue = None
        self.validExperiments = 0

    def run(self):
        """Выполняет несколько повторов одного эксперимента и берёт медианный по качеству исход."""
        self.fmins = []
        self.xmins = []
        # x0: Стартовая точка оптимизации.
        x0 = ensure_vector(self.fun.opt["xs"])
        for seed in self.seeds:
            np.random.seed(seed)
            self.fun.restore()
            fvalues, xvalues = self.algo.minimise(self.fun, x0, self.steps)
            if not xvalues:
                continue
            step = max(xvalues)
            xf = xvalues[step]
            ff, _ = self.fun.integrate(xf, samples=64)
            if math.isfinite(ff):
                self.fmins.append(float(ff))
                self.xmins.append(np.array(xf, dtype=float))
        self.validExperiments = len(self.fmins)
        if not self.fmins:
            self.fmin = None
            self.xmin = None
            return self
        order = np.argsort(self.fmins)
        mid = len(order) // 2
        idx = int(order[mid])
        self.fmin = float(self.fmins[idx])
        self.xmin = self.xmins[idx]
        return self

    def restore(self):
        """Сбрасывает внутреннее состояние всех функций/экспериментов перед повторным использованием."""
        self.fun.restore()

    def expectedValue(self):
        """Возвращает итоговую оценку эксперимента: fmin и xmin."""
        return self.fmin, self.xmin

    def qualitativeAssess(self, initValue, bestValue):
        """Переводит численный результат в цветовую категорию качества."""
        if self.validExperiments == 0 or self.fmin is None:
            self.colour = COLOURS["red"]
            self.normalisedValue = float("-inf")
            return self.colour
        if self.validExperiments < self.repetitions:
            self.colour = COLOURS["violet"]
        denom = bestValue - initValue
        if abs(denom) < 1e-12:
            lnorm = 0.0
        else:
            lnorm = (self.fmin - initValue) / denom
        self.normalisedValue = float(lnorm)
        if self.validExperiments < self.repetitions:
            return self.colour
        if lnorm < 0.1:
            self.colour = COLOURS["orange"]
            return self.colour
        poor = 0
        for f in self.fmins:
            ln = 0.0 if abs(denom) < 1e-12 else (f - initValue) / denom
            if ln < 0.1:
                poor += 1
        if lnorm > 2.0:
            self.colour = COLOURS["blue"]
        elif poor >= max(1, self.repetitions // 4):
            self.colour = COLOURS["yellow"]
        else:
            self.colour = COLOURS["green"]
        return self.colour
