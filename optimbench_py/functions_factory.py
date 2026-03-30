from __future__ import annotations

"""Фабрика сборки тестовой функции из DSL: прототипы, шум, нормы, повороты и нестационарность."""

import re

import numpy as np

from .multivariate_functions import Curl, L1norm, L2norm, LInfnorm, Rotation
from .non_stationarity import abrupt_switching, moving_target
from .prototypes_functions import FunctionGenerator
from .prototypes_noise import WrapNoise
from .utils import ensure_vector

# SCALE_MAP задаёт коэффициент масштабирования области определения.
#
# Идея:
# базовые одномерные прототипы обычно задаются на некотором стандартном интервале,
# а затем этот интервал масштабируется.
#
# Например:
#   normal -> диапазон порядка [-1, 1]
#   small  -> диапазон порядка [-0.1, 0.1]
#   large  -> диапазон порядка [-10, 10]
SCALE_MAP = {"normal": 1.0, "small": 0.1, "low": 0.1, "high": 10.0, "large": 10.0}

# NORM_MAP определяет, как из набора одномерных компонент строится многомерная функция.
#
# Математически это выбор способа агрегирования координатных вкладов:
# - L2norm   -> евклидова структура
# - L1norm   -> сумма модулей / ромбическая геометрия
# - LInfnorm -> максимум по координатам / кубическая геометрия
#
# То есть одна и та же система 1D-компонент может индуцировать
# разные многомерные рельефы функции.
NORM_MAP = {
    "L2": "L2norm",
    "L1": "L1norm",
    "Linf": "LInfnorm",
    "normal": "L2norm",
    "None": None,
    None: None,
}


class factory:
    """Сборщик и обёртка над тестовой функцией из DSL-описания."""

    def __init__(self, opt: dict):
        """Инициализирует описание тестовой функции и сразу строит её базовую версию."""
        # opt — полная спецификация функции:
        # какие 1D-прототипы по координатам,
        # какой шум, масштаб, норма, поворот, curl, нестационарность и т.д.
        self.opt = opt

        # name — краткое имя базового функционального шаблона.
        self.name = opt["name"]

        # noisename — описание шума, например "gaussian:0.1" или "noiseless".
        self.noisename = opt.get("noise_name", "noiseless")

        # scalename — выбранный масштаб области.
        self.scalename = opt.get("scale_name", "normal")

        # norm — способ многомерной агрегации компонент.
        self.norm = opt.get("norm")

        # rotation — включён ли поворот пространства координат.
        self.rotation = opt.get("rotation")

        # curl — включено ли дополнительное "закручивание" градиентного поля.
        self.curl = opt.get("curl")

        # non_statname — тип нестационарности:
        # normal / moving_target / abrupt_switching / ...
        self.non_statname = opt.get("non_stat", "normal")

        # dim — размерность пространства R^n.
        # Обычно равна числу компонент в self.opt["funs"].
        self.dim = int(opt.get("dim", len(opt["funs"])))

        # _xs — стартовая точка benchmark.
        #
        # Математически это x_0, в котором часто измеряется начальное значение:
        #   f(x_0)
        self._xs = ensure_vector(opt.get("xs", np.full(self.dim, -1.0)))

        # _fun — текущая активная функция, возможно уже с нестационарностью.
        self._fun = None

        # base_fun — "базовая" версия функции:
        # уже с шумом/нормой/поворотом/curl,
        # но ещё без временной нестационарности.
        self.base_fun = self._build()

        # По умолчанию текущая функция совпадает с базовой.
        self._fun = self.base_fun

    def _build(self):
        """Собирает итоговую функцию из 1D-прототипов, шума и многомерных обёрток."""
        # funs — список одномерных компонентных функций.
        #
        # Идея:
        # сначала каждая координата получает свой 1D-прототип,
        # потом эти прототипы объединяются в многомерную функцию.
        funs = []

        for i, tokens in enumerate(self.opt["funs"]):
            # subopt — параметры генерации i-й одномерной функции.
            #
            # Обычно это:
            # - xs, xe: интервал по оси
            # - fs: значение функции в начале
            # - fprime: производная в начале
            #
            # То есть прототип строится как локально согласованная функция
            # с заданными граничными / стартовыми характеристиками.
            subopt = {
                "xs": float(self.opt["xs"][i]),
                "xe": float(self.opt["xe"][i]),
                "fs": float(self.opt["fs"][i]),
                "fprime": float(self.opt["fprime"][i]),
            }

            # FunctionGenerator строит 1D-функцию по DSL-токенам.
            #
            # Математически на выходе получаем функцию одной переменной:
            #   f_i : R -> R
            # и её производную:
            #   f_i'(x_i)
            ff = FunctionGenerator(subopt, tokens)

            # noise_name, noise_scale — тип и масштаб шума для i-й координаты.
            noise_name, noise_scale = self.opt["noise"][i]

            # WrapNoise превращает детерминированную компоненту в шумную:
            #   \tilde f_i(x) = f_i(x) + ξ_i(x)
            # и аналогично может шумить производную / градиентный отклик.
            ff = WrapNoise(noise_name, ff, noise_scale)

            funs.append(ff)

        # Если размерность 1, отдельная многомерная норма не нужна:
        # просто оборачиваем одномерную функцию в единый интерфейс,
        # return:
        #   scalar f(x)
        #   gradient g(x) ∈ R^1
        if len(funs) == 1:
            def base(x):
                """Одномерная обёртка: приводит интерфейс к виду (f, g) с g ∈ R^1."""
                xx = ensure_vector(x)

                # Берём только первую координату, так как функция одномерная.
                f, g = funs[0](np.array([xx[0]]))

                # Возвращаем значение и 1D-градиент в векторной форме.
                return float(f), np.array([float(np.asarray(g).reshape(-1)[0])])

        else:
            # В многомерном случае выбираем способ агрегирования компонент.
            #
            # Пусть есть набор одномерных вкладов:
            #   f_1(x_1), ..., f_n(x_n)
            #
            # Тогда итоговая функция F(x) строится через выбранную норму/агрегатор.
            #
            # Примеры:
            # - L2 может давать "сферическую/эллиптическую" геометрию
            # - L1 — более "угловатую"
            # - Linf — с доминированием худшей координаты
            norm_name = NORM_MAP.get(self.opt.get("norm", "L2"), "L2norm")
            base = {"L2norm": L2norm, "L1norm": L1norm, "LInfnorm": LInfnorm}[norm_name](funs)

        # Rotation — линейное преобразование координат:
        #   x -> R x
        # где R — ортогональная матрица поворота.
        #
        # Математически это разрушает простую покоординатную сепарабельность:
        # если без поворота функция могла раскладываться по осям,
        # то после поворота координаты становятся смешанными.
        if self.rotation not in (None, "None", "normal"):
            base = Rotation(base, len(self.opt["funs"]), rot_seed=self.opt.get("seed", 1234))

        # Curl — дополнительная деформация поля.
        #
        # Интуитивно:
        # это делает геометрию задачи менее "потенциально-простой",
        # добавляя закрученность и усложняя траектории оптимизации.
        #
        # В двумерной/многомерной картине это похоже на искривление
        # или поворот локальных направлений изменения функции.
        if self.curl not in (None, "None", "normal") and len(self.opt["funs"]) > 1:
            scale = 0.1
            if isinstance(self.curl, str) and self.curl.startswith("curl:"):
                scale = float(self.curl.split(":", 1)[1])

            # rot_seed меняется, чтобы curl-преобразование не совпадало
            # с обычным rotation.
            base = Curl(base, scale=scale, rot_seed=self.opt.get("seed", 1234) + 11)

        return base

    def __call__(self, x):
        """Делает объект вызываемым как функцию."""
        return self._fun(x)

    def hash(self):
        """Строит детерминированный строковый идентификатор по имени и конфигурации."""
        # hash здесь — это не криптографический hash,
        # а строковой идентификатор полной DSL-спецификации функции.
        return self.opt["hash"]

    def initValue(self):
        """Вычисляет значение функции в стартовой точке benchmark."""
        # Вычисляем:
        #   f(x_0)
        # где x_0 = self._xs
        #
        # Это начальное качество, с которым сравнивается прогресс оптимизатора.
        f, _ = self.base_fun(self._xs)
        return float(f)

    def restore(self):
        """Сбрасывает внутреннее состояние функции перед повторным использованием."""
        # Возвращаемся к базовой версии функции.
        self._fun = self.base_fun

        # И заново применяем выбранную нестационарность.
        #
        # Это важно, если _fun имела внутреннее состояние:
        # накопленный сдвиг, время t, фазу переключения и т.д.
        self.nonStationaritySet(self.non_statname)

    def nonStationaritySet(self, non_stat):
        """Включает нужный тип нестационарности поверх базовой функции."""
        self.non_statname = non_stat or "normal"

        # normal -> функция стационарна:
        #   F_t(x) = F(x)
        if self.non_statname in (None, "None", "normal"):
            self._fun = self.base_fun

        # moving_target:
        #   F_t(x) = F(x - offset_t)
        # где offset_t — случайный дрейф с направлением и шумом.
        #
        # Это означает, что форма рельефа сохраняется,
        # но сам оптимум движется по пространству.
        elif self.non_statname == "moving_target":
            self._fun = moving_target(
                self.base_fun,
                {"direction": np.full(self.dim, 0.01), "randomness": 0.01},
            )

        # abrupt_switching:
        # среда скачком переключается между двумя функциями:
        #   F_t(x) ∈ {F(x), F_alt(x)}
        #
        # Здесь альтернативная функция строится поворотом исходной,
        # то есть геометрия резко меняется во времени.
        elif self.non_statname == "abrupt_switching":
            alt = (
                Rotation(self.base_fun, self.dim, rot_seed=self.opt.get("seed", 1234) + 7)
                if self.dim > 1
                else self.base_fun
            )
            self._fun = abrupt_switching([self.base_fun, alt], stepsize=10)

        # Неизвестная нестационарность — fallback к стационарной функции.
        else:
            self._fun = self.base_fun

    def integrate(self, x, samples=64):
        """Оценивает ожидаемые value/gradient многократным усреднением по шуму."""
        x = ensure_vector(x)

        # Если функция без шума, математическое ожидание равно одному вызову.
        if self.noisename in ("noiseless", "normal", "None"):
            return self._fun(x)

        vals, grads = [], []

        # При шумной функции один вызов даёт случайную реализацию:
        #   (f(x, ξ), g(x, ξ))
        #
        # Тогда integrate строит эмпирическую оценку математических ожиданий:
        #   E[f(x, ξ)]
        #   E[g(x, ξ)]
        #
        # через Монте-Карло-усреднение по samples независимым вызовам.
        for _ in range(samples):
            f, g = self._fun(x)
            vals.append(float(f))
            grads.append(ensure_vector(g))

        # Возвращаем:
        #   mean value ≈ E[f(x, ξ)]
        #   mean gradient ≈ E[g(x, ξ)]
        return float(np.mean(vals)), np.mean(grads, axis=0)


def _parse_repeated_groups(spec: str):
    """Разбирает DSL-конструкции вида token|repeat|."""
    out = []

    # Пустая спецификация означает отсутствие токенов.
    if spec in (None, "", "None"):
        return out

    # Шаблон вида:
    #   something|3|
    #
    # что означает "повторить token = something три раза".
    pattern = re.compile(r"([^|]+)\|(\d+)\|")
    pos = 0

    for m in pattern.finditer(spec):
        token = m.group(1)
        repeat = int(m.group(2))
        out.append((token, repeat))
        pos = m.end()

    # Если шаблон repeat не найден, считаем, что дан один токен с multiplicity = 1.
    if not out and spec:
        out.append((spec, 1))

    return out


def parse_function_dimension_spec(spec: str):
    """Разбирает описание многомерной функции в список 1D-прототипов по координатам."""
    groups = []

    # На входе DSL может кодировать:
    # - какие типы 1D-прототипов стоят на координатах
    # - сколько раз они повторяются
    #
    # Например, по смыслу можно задать:
    #   "quad|3|"
    # что создаст три одинаковые координаты с квадратичным профилем.
    for token, repeat in _parse_repeated_groups(spec):
        # Один token сам может состоять из нескольких под-токенов,
        # разделённых запятой.
        subtokens = [t.strip() for t in token.split(",") if t.strip()]

        for _ in range(repeat):
            groups.append(subtokens)

    # На выходе groups — это список длины dim,
    # где каждый элемент описывает 1D-прототип одной координаты.
    return groups


def parse_noise_spec(spec: str, dim: int):
    """Разбирает описание шума по измерениям."""
    groups = []
    pairs = _parse_repeated_groups(spec)

    # Если шум не указан, все координаты считаются noiseless.
    if not pairs:
        return [["noiseless", 0.0] for _ in range(dim)]

    for token, repeat in pairs:
        # Формат token может быть:
        #   "gaussian:0.1"
        # тогда
        #   name = gaussian
        #   scale = 0.1
        #
        # либо просто:
        #   "noiseless"
        # тогда scale = 0
        if ":" in token:
            name, scale = token.split(":", 1)
            scale = float(scale)
        else:
            name, scale = token, 0.0

        for _ in range(repeat):
            groups.append([name, scale])

    # Если спецификация короче, чем размерность,
    # последний шаблон шума продолжается на оставшиеся координаты.
    if len(groups) < dim:
        groups.extend([[groups[-1][0], groups[-1][1]] for _ in range(dim - len(groups))])

    return groups[:dim]


def scale_defaults(scale_name, dim):
    """Возвращает стандартные диапазоны и стартовые параметры для выбранного масштаба."""
    mult = SCALE_MAP.get(scale_name, 1.0)

    # xs, xe задают базовый интервал по каждой координате:
    #   [x_s, x_e]
    #
    # Этот интервал масштабируется множителем mult.
    xs = np.full(dim, -1.0 * mult)
    xe = np.full(dim, 1.0 * mult)

    # fs — стартовые значения функции в начале каждого сегмента.
    # Часто это просто нулевой baseline для генератора прототипа.
    fs = np.zeros(dim)

    # fprime — стартовые производные.
    #
    # Это влияет на локальную форму 1D-прототипа:
    # наклон, кривизну и общий характер спуска в начале интервала.
    fprime = np.full(dim, 1.0 * mult)

    return xs, xe, fs, fprime


def build_factory_from_name(name_spec: str, seed: int = 12345):
    """Строит factory-объект из полной DSL-строки."""
    # Извлекаем блоки внутри {...}.
    #
    # Ожидается 7 блоков:
    # 1) function_spec
    # 2) noise_spec
    # 3) scale_name
    # 4) norm
    # 5) rotation
    # 6) curl
    # 7) non_stat
    inner = re.findall(r"\{([^}]*)\}", name_spec)

    if len(inner) != 7:
        raise ValueError(f"Expected 7 DSL blocks, got {len(inner)} in {name_spec}")

    function_spec, noise_spec, scale_name, norm, rotation, curl, non_stat = inner

    # Разбираем описание координатных 1D-прототипов.
    funs = parse_function_dimension_spec(function_spec)

    # Размерность функции равна числу координатных компонент.
    dim = len(funs)

    # Разбираем шумовую спецификацию по координатам.
    noise = parse_noise_spec(noise_spec, dim)

    # Получаем базовые диапазоны и стартовые параметры для заданного масштаба.
    xs, xe, fs, fprime = scale_defaults(scale_name, dim)

    # Собираем полную внутреннюю спецификацию.
    opt = {
        "hash": name_spec,
        "name": function_spec,
        "funs": funs,
        "noise": noise,
        "noise_name": noise_spec,
        "scale_name": scale_name,
        "norm": None if norm in ("None", "") else norm,
        "rotation": None if rotation in ("None", "") else rotation,
        "curl": None if curl in ("None", "") else curl,
        "non_stat": None if non_stat in ("None", "") else non_stat,
        "xs": xs,
        "xe": xe,
        "fs": fs,
        "fprime": fprime,
        "dim": dim,
        "seed": seed,
    }

    # Строим фабрику функций.
    ff = factory(opt)

    # Применяем выбранную нестационарность поверх base_fun.
    ff.nonStationaritySet(opt["non_stat"])

    return ff