from __future__ import annotations

"""Набор 1D-прототипов функций и сборщик составной кусочно-заданной функции."""

from dataclasses import dataclass

import numpy as np

from .utils import ensure_vector


@dataclass
class SegmentConfig:
    """Параметры одного 1D-сегмента при сборке составной функции."""
    xs: float
    xe: float
    fs: float = 0.0
    fprime: float = 1.0
    oldfprime: float = 1.0
    sign: float = 1.0
    angle: float = 1.0


class Piecewise1D:
    """Простая кусочно-заданная 1D-функция по списку сегментов."""
    def __init__(self, segments, name="piecewise"):
        """Функция проекта; см. комментарии ниже по ходу тела."""
        self.segments = segments
        self.name = name

    def __call__(self, x):
        """Делает объект вызываемым как функцию."""
        # xx: Нормализованная копия входного вектора.
        xx = float(np.asarray(x).reshape(-1)[0])
        # Цикл по набору элементов/шагов.
        for xs, xe, fun in self.segments:
            # Ветвление: обрабатываем отдельный сценарий.
            if xs <= xx <= xe:
                return fun(xx)
        # Ветвление: обрабатываем отдельный сценарий.
        if xx < self.segments[0][0]:
            return self.segments[0][2](xx)
        return self.segments[-1][2](xx)


def line_generator(opt):
    """Генерирует линейный сегмент."""
    xs, fs, fp = opt.xs, opt.fs, opt.fprime
    def fun(x):
        """Функция проекта; см. комментарии ниже по ходу тела."""
        dx = x - xs
        return fs + fp * dx, fp
    return fun


def relu_generator(opt):
    """Генерирует кусочную линейную функцию с плато после середины интервала."""
    xs, xe, fs, fp = opt.xs, opt.xe, opt.fs, opt.fprime
    xm = 0.5 * (xs + xe)
    plateau = fs + fp * (xm - xs)
    def fun(x):
        """Функция проекта; см. комментарии ниже по ходу тела."""
        # Ветвление: обрабатываем отдельный сценарий.
        if x <= xm:
            return fs + fp * (x - xs), fp
        return plateau, 0.0
    return fun


def angle_generator(opt):
    """Генерирует сегмент с изломом наклона в середине."""
    xs, xe, fs, ls = opt.xs, opt.xe, opt.fs, opt.fprime
    xm = 0.5 * (xs + xe)
    le = opt.oldfprime if abs(opt.oldfprime) > 1e-12 else -ls
    fm = fs + ls * (xm - xs)
    def fun(x):
        """Функция проекта; см. комментарии ниже по ходу тела."""
        # Ветвление: обрабатываем отдельный сценарий.
        if x <= xm:
            return fs + ls * (x - xs), ls
        return fm + le * (x - xm), le
    return fun


def abs_generator(opt):
    """Генерирует V-образную функцию абсолютного значения."""
    xs, xe = opt.xs, opt.xe
    xm = 0.5 * (xs + xe)
    a = abs(opt.fprime)
    def fun(x):
        """Функция проекта; см. комментарии ниже по ходу тела."""
        dx = x - xm
        return a * abs(dx), a * np.sign(dx)
    return fun


def bend_generator(opt):
    """Генерирует сегмент с мягким изгибом и квадратичной частью."""
    xs, xe, fs, fp = opt.xs, opt.xe, opt.fs, opt.fprime
    xm = 0.5 * (xs + xe)
    # k: Счётчик/индекс шага или служебный ключ.
    k = fp / max(1e-6, (xe - xs))
    fm = fs + fp * (xm - xs)
    def fun(x):
        """Функция проекта; см. комментарии ниже по ходу тела."""
        # Ветвление: обрабатываем отдельный сценарий.
        if x <= xm:
            dx = x - xs
            return fs + 0.25 * fp * dx, 0.25 * fp
        dx = x - xm
        return fm + 0.5 * k * dx * dx + 0.25 * fp * dx, k * dx + 0.25 * fp
    return fun


def cliff_generator(opt):
    """Генерирует функцию-обрыв со значительно более крутым правым участком."""
    xs, xe, fs, fp = opt.xs, opt.xe, opt.fs, opt.fprime
    xm = 0.5 * (xs + xe)
    steep = 10.0 * fp if fp != 0 else 10.0
    fm = fs + fp * (xm - xs)
    def fun(x):
        """Функция проекта; см. комментарии ниже по ходу тела."""
        # Ветвление: обрабатываем отдельный сценарий.
        if x <= xm:
            return fs + fp * (x - xs), fp
        return fm + steep * (x - xm), steep
    return fun


def ridge_generator(opt):
    """Генерирует перевёрнутую V-образную функцию-хребет."""
    xs, xe = opt.xs, opt.xe
    xm = 0.5 * (xs + xe)
    a = abs(opt.fprime)
    def fun(x):
        """Функция проекта; см. комментарии ниже по ходу тела."""
        dx = x - xm
        return -a * abs(dx), -a * np.sign(dx)
    return fun


def quad_bowl_generator(opt):
    """Генерирует симметричную квадратичную чашу."""
    xs, xe = opt.xs, opt.xe
    xm = 0.5 * (xs + xe)
    # k: Счётчик/индекс шага или служебный ключ.
    k = 2.0 / max(1e-6, (xe - xs) ** 2)
    def fun(x):
        """Функция проекта; см. комментарии ниже по ходу тела."""
        dx = x - xm
        return k * dx * dx, 2.0 * k * dx
    return fun


def quad_convex_generator(opt):
    """Генерирует выпуклую квадратичную функцию с линейной составляющей."""
    xs, fs, fp = opt.xs, opt.fs, opt.fprime
    # k: Счётчик/индекс шага или служебный ключ.
    k = abs(fp) / max(1e-6, abs(opt.xe - xs)) + 0.5
    def fun(x):
        """Функция проекта; см. комментарии ниже по ходу тела."""
        dx = x - xs
        return fs + fp * dx + 0.5 * k * dx * dx, fp + k * dx
    return fun


def quad_concave_generator(opt):
    """Генерирует вогнутую квадратичную функцию с линейной составляющей."""
    xs, fs, fp = opt.xs, opt.fs, opt.fprime
    # k: Счётчик/индекс шага или служебный ключ.
    k = abs(fp) / max(1e-6, abs(opt.xe - xs)) + 0.5
    def fun(x):
        """Функция проекта; см. комментарии ниже по ходу тела."""
        dx = x - xs
        return fs + fp * dx - 0.5 * k * dx * dx, fp - k * dx
    return fun


def exp_generator(opt):
    """Генерирует экспоненциальный сегмент."""
    xs, fs, fp = opt.xs, opt.fs, opt.fprime
    sign = 1.0 if fp >= 0 else -1.0
    scale = abs(fp) + 0.5
    def fun(x):
        """Функция проекта; см. комментарии ниже по ходу тела."""
        dx = x - xs
        val = fs + sign * (np.exp(scale * 0.1 * dx) - 1.0)
        grad = sign * scale * 0.1 * np.exp(scale * 0.1 * dx)
        return val, grad
    return fun


PROTOTYPES = {
    "line": line_generator,
    "relu": relu_generator,
    "abs": abs_generator,
    "bend": bend_generator,
    "cliff": cliff_generator,
    "ridge": ridge_generator,
    "quad_bowl": quad_bowl_generator,
    "quad_convex": quad_convex_generator,
    "quad_concave": quad_concave_generator,
    "exp": exp_generator,
}


class Composite1D:
    """Кусочно-заданная функция, собранная из последовательности прототипов."""
    def __init__(self, parts, name="composite"):
        """Функция проекта; см. комментарии ниже по ходу тела."""
        self.parts = parts
        self.name = name

    def __call__(self, x):
        """Делает объект вызываемым как функцию."""
        # xx: Нормализованная копия входного вектора.
        xx = float(np.asarray(x).reshape(-1)[0])
        # Цикл по набору элементов/шагов.
        for xs, xe, fun in self.parts:
            # Ветвление: обрабатываем отдельный сценарий.
            if xs <= xx <= xe:
                return fun(xx)
        # Ветвление: обрабатываем отдельный сценарий.
        if xx < self.parts[0][0]:
            return self.parts[0][2](xx)
        return self.parts[-1][2](xx)


def FunctionGenerator(opt: dict, fun_tokens: list[str], ascend=None):
    """Собирает составную 1D-функцию из списка токенов-прототипов."""
    # xs: Левые/стартовые координаты сегментов.
    xs = float(opt.get("xs", -1.0))
    # xe: Правые координаты сегментов.
    xe = float(opt.get("xe", 1.0))
    # fs: Базовые значения функции в начале сегмента.
    fs = float(opt.get("fs", 0.0))
    # fprime: Базовые производные в начале сегмента.
    fprime = float(opt.get("fprime", 1.0))
    n = max(1, len(fun_tokens))
    width = (xe - xs) / n
    # parts: Сегменты составной функции.
    parts = []
    current_fs = fs
    current_fp = fprime
    left = xs
    # Цикл по набору элементов/шагов.
    for token in fun_tokens:
        right = left + width
        # cfg: Локальная конфигурация конкретного варианта.
        cfg = SegmentConfig(xs=left, xe=right, fs=current_fs, fprime=current_fp, oldfprime=current_fp)
        gen = PROTOTYPES[token]
        loc = gen(cfg)
        f_end, g_end = loc(right)
        parts.append((left, right, loc))
        current_fs = float(f_end)
        current_fp = float(g_end)
        left = right
    return Composite1D(parts, name="-".join(fun_tokens))
