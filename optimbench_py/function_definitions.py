from __future__ import annotations

"""DSL-описания тестовых функций и их группировка."""

from collections import OrderedDict

from .functions_factory import build_factory_from_name

DIFFERENTIABLE_1D = ["line", "bend", "quad_bowl", "quad_convex", "quad_concave", "exp"]
NONDIFFERENTIABLE_1D = ["relu", "abs", "cliff", "ridge"]


def _spec(function_spec, noise_spec="noiseless|1|", scale="normal", norm="None", rotation="None", curl="normal", non_stat="normal"):
    """Собирает одну DSL-строку, описывающую тестовую функцию целиком."""
    return f"{{{function_spec}}}_{{{noise_spec}}}_{{{scale}}}_{{{norm}}}_{{{rotation}}}_{{{curl}}}_{{{non_stat}}}"


PAPER_FUNCTION_GROUPS = OrderedDict(
    {
        "figure5_noiseless": [
            _spec("line|1|"),
            _spec("quad_bowl|1|"),
            _spec("abs|1|"),
            _spec("cliff|1|"),
        ],
        "figure5_differentiable": [_spec(f"{name}|1|", "gauss_add:0.05|1|") for name in DIFFERENTIABLE_1D],
        "figure5_nondiff": [_spec(f"{name}|1|", "gauss_add:0.05|1|") for name in NONDIFFERENTIABLE_1D],
        "figure5_heavy_noise": [
            _spec("quad_bowl|1|", "cauchy:0.05|1|"),
            _spec("cliff|1|", "cauchy:0.05|1|"),
            _spec("quad_bowl|1|", "gauss_mul:0.10|1|"),
            _spec("relu|1|", "maskout:0.5|1|"),
        ],
        "figure6_1d_smooth": [
            _spec("quad_bowl|1|", "noiseless|1|", non_stat="moving_target"),
            _spec("exp|1|", "gauss_add:0.05|1|", non_stat="moving_target"),
        ],
        "figure6_1d_nondiff": [
            _spec("cliff|1|", "noiseless|1|", non_stat="moving_target"),
            _spec("relu|1|", "gauss_add:0.05|1|", non_stat="moving_target"),
        ],
        "figure6_1d_noisy": [
            _spec("quad_bowl|1|", "cauchy:0.05|1|", non_stat="moving_target"),
            _spec("abs|1|", "gauss_mul:0.10|1|", non_stat="moving_target"),
        ],
        "figure6_2d_structured": [
            _spec("quad_bowl|1|,cliff|1|", "noiseless|2|", norm="L2", rotation="rotation", non_stat="moving_target"),
            _spec("quad_bowl|1|,relu|1|", "gauss_add:0.05|2|", norm="L1", rotation="rotation", curl="curl:0.10", non_stat="moving_target"),
        ],
    }
)

PAPER_PANEL_LAYOUT = OrderedDict(
    {
        "figure5": [
            ("1D Noiseless", PAPER_FUNCTION_GROUPS["figure5_noiseless"]),
            ("1D Differentiable", PAPER_FUNCTION_GROUPS["figure5_differentiable"]),
            ("1D Non-Differentiable", PAPER_FUNCTION_GROUPS["figure5_nondiff"]),
            ("1D Heavy Noise", PAPER_FUNCTION_GROUPS["figure5_heavy_noise"]),
        ],
        "figure6": [
            ("1D Smooth", PAPER_FUNCTION_GROUPS["figure6_1d_smooth"]),
            ("1D Non-Differentiable", PAPER_FUNCTION_GROUPS["figure6_1d_nondiff"]),
            ("1D Noisy", PAPER_FUNCTION_GROUPS["figure6_1d_noisy"]),
            ("2D / Structured", PAPER_FUNCTION_GROUPS["figure6_2d_structured"]),
        ],
    }
)

DEFAULT_DEFINITIONS = list(dict.fromkeys(spec for members in PAPER_FUNCTION_GROUPS.values() for spec in members))
functions_list = OrderedDict((spec, build_factory_from_name(spec)) for spec in DEFAULT_DEFINITIONS)
