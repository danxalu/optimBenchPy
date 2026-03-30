from __future__ import annotations

"""Каталог алгоритмов и разворачивание сетки гиперпараметров в конкретные варианты запуска."""

from collections import OrderedDict

import numpy as np

from .algorithm_wrapper import Algo
from .utils import product_dict

parameters = {
    "learningRate": [1e-10, 1.4174741629268028e-5, 1e-3],
    "learningRateDecay": [1e-4, 1e-2],
    "momentum": [0.5, 0.9],
    "lambda": [1e-4],
    "alpha": [0.75],
    "decay": [0.9, 0.95],
    "maxLearningRate": [0.05],
    "epsilon": [1e-8, 1e-6],
    "stepsize": [1e-2, 1e-1],
    "eta0": [1e-2],
    "t0": [1.0],
    "theta": [1e-3],
}

# algorithms: Спецификация семейств алгоритмов и их параметров.
algorithms = OrderedDict(
    {
        "sgd": {"fun": "sgd", "learningRate": parameters["learningRate"]},
        "sgd_annealing": {"fun": "sgd_annealing", "learningRate": parameters["learningRate"], "learningRateDecay": parameters["learningRateDecay"]},
        "sgd_momentum": {"fun": "sgd", "learningRate": parameters["learningRate"], "momentum": parameters["momentum"]},
        "sgd_nesterov": {"fun": "sgd_nesterov", "learningRate": parameters["learningRate"], "momentum": parameters["momentum"]},
        "sgd_averaging": {"fun": "sgd_averaging", "eta0": parameters["eta0"], "lambda": parameters["lambda"], "alpha": parameters["alpha"], "t0": parameters["t0"]},
        "adagrad": {"fun": "adagrad", "learningRate": [1e-2, 1e-1], "epsilon": [1e-8]},
        "adadelta": {"fun": "adadelta", "decay": parameters["decay"], "epsilon": [1e-6]},
        "rmsprop": {"fun": "rmsprop", "learningRate": [1e-3, 1e-2], "decay": parameters["decay"], "maxLearningRate": parameters["maxLearningRate"], "epsilon": [1e-8]},
        "rprop": {"fun": "rprop", "stepsize": parameters["stepsize"]},
        "cg": {"fun": "cg"},
        "idbd": {"fun": "idbd", "stepsize": [1e-2], "theta": parameters["theta"]},
    }
)

# algorithms_list: Развёрнутый словарь конкретных вариантов алгоритмов.
algorithms_list = OrderedDict()
for name, spec in algorithms.items():
    fun_name = spec["fun"]
    grid = {k: v for k, v in spec.items() if k != "fun"}
    for cfg in product_dict(name, grid):
        algo = Algo(name, fun_name, cfg)
        algorithms_list[algo.hash()] = algo
