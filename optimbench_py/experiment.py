from __future__ import annotations

"""Запуск набора экспериментов, оценка качества, экспорт манифестов и построение визуализаций."""

import csv
from collections import OrderedDict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

from .algorithms_list import algorithms_list
from .experiment_entry import experiment_entry
from .function_definitions import PAPER_FUNCTION_GROUPS, PAPER_PANEL_LAYOUT, functions_list
from .utils import COLOURS, load_pickle, save_pickle

# Словарь для перевода внутренних идентификаторов алгоритмов
# в человекочитаемые подписи на графиках и в манифестах.
ALGO_DISPLAY = {
    "sgd": "SGD",
    "sgd_annealing": "SGD+anneal",
    "sgd_momentum": "SGD+momentum",
    "sgd_nesterov": "SGD+Nesterov",
    "sgd_averaging": "ASGD",
    "rmsprop": "RMSprop",
    "rprop": "Rprop",
    "adagrad": "AdaGrad",
    "adadelta": "AdaDelta",
    "cg": "CG",
    "idbd": "IDBD",
}


class experimentsDB:
    """Контейнер для полного benchmark-набора: эксперименты, индексы, оценка и экспорт."""

    def __init__(self, opt: dict | None = None):
        """Инициализация базы экспериментов и глобальных параметров benchmark."""
        opt = opt or {}

        # Индексы группировок функций.
        #
        # Идея:
        # одна и та же тестовая функция может быть описана сразу по нескольким осям:
        # - базовая форма (sphere, rosenbrock, ...)
        # - тип шума
        # - масштаб
        # - тип нестационарности
        #
        # Эти словари позволяют потом быстро получать семейства функций по признаку.
        self.functions_indexing = {}
        self.algorithms_indexing = {}
        self.noise_indexing = {}
        self.scale_indexing = {}
        self.non_stat_indexing = {}

        # repetitions — число независимых повторов одного и того же эксперимента.
        #
        # Математически это нужно для оценки устойчивости:
        # если функция или алгоритм стохастические, один прогон не даёт надёжной картины.
        self.repetitions = int(opt.get("repetitions", 10))

        # steps — горизонт оптимизации, то есть число итераций T.
        #
        # Фактически каждый эксперимент оценивает поведение алгоритма
        # на конечном интервале времени t = 1, ..., T.
        self.steps = int(opt.get("steps", 100))

        # referenceExperiments — словарь референсных экспериментов по функциям.
        #
        # Для каждой тестовой функции здесь будет храниться "эталон",
        # относительно которого сравниваются остальные методы.
        self.referenceExperiments = None

        # experiments[algo_key][fun_key] = experiment_entry(...)
        #
        # Это основная матрица benchmark:
        # строки — варианты алгоритмов,
        # столбцы — тестовые функции.
        self.experiments = {}

        # cleaned показывает, что база отфильтрована:
        # оставлены только функции, для которых удалось вычислить референс.
        self.cleaned = False

    def runExperiments(self, funs=None, algos=None):
        """Прогоняет все комбинации функций и алгоритмов и сохраняет результаты в матрицу экспериментов."""
        funs_list = funs or functions_list
        algos_list = algos or algorithms_list

        # Полный декартов продукт:
        # для каждой функции запускаем каждый вариант алгоритма.
        #
        # Математически получаем таблицу E(a, f),
        # где a — алгоритм, f — тестовая функция.
        for kf, vf in funs_list.items():
            # Наполняем обратные индексы по признакам функций.
            self.functions_indexing.setdefault(vf.name, {})[kf] = True
            self.noise_indexing.setdefault(vf.noisename, {})[kf] = True
            self.scale_indexing.setdefault(vf.scalename, {})[kf] = True
            self.non_stat_indexing.setdefault(vf.non_statname, {})[kf] = True

            for ka, va in algos_list.items():
                self.experiments.setdefault(ka, {})

                # Наполняем индекс алгоритмов по семействам.
                self.algorithms_indexing.setdefault(va.name, {})[ka] = True

                # Создаём объект одного benchmark-эксперимента.
                #
                # experiment_entry обычно агрегирует несколько повторов,
                # считает минимум, дисперсию, цветовую оценку и т.д.
                self.experiments[ka][kf] = experiment_entry(
                    va.clone(), vf, self.repetitions, self.steps
                )

                # Запускаем сам эксперимент.
                self.experiments[ka][kf].run()

        return self

    def restore(self):
        """Сбрасывает внутреннее состояние всех функций/экспериментов перед повторным использованием."""
        # Это важно для нестационарных или stateful-функций:
        # если функция имеет внутреннее время t или дрейфующее состояние,
        # его нужно обнулить перед новым циклом запусков.
        for v in self.experiments.values():
            for vv in v.values():
                vv.restore()

    def ComputeReferenceValues(self):
        """Находит референс: лучший SGD-вариант для каждой тестовой функции."""
        # Если уже вычислили — повторно не считаем.
        if self.referenceExperiments is not None:
            return

        self.referenceExperiments = {}

        # Берём только варианты семейства SGD.
        #
        # сравнение идёт не с глобально лучшим методом,
        # а с лучшим представителем базового класса SGD.
        sgd_variants = list(self.algorithms_indexing.get("sgd", {}))
        if not sgd_variants:
            raise RuntimeError("Missing SGD variants for reference computation")

        # Для каждой функции ищем лучший из SGD-вариантов.
        for kf, vf in functions_list.items():
            # Начальное значение функции f(x_0).
            #
            # Это базовая точка отсчёта: если даже лучший SGD не улучшил старт,
            # функция не подходит для осмысленного сравнения.
            f_init = vf.initValue()

            best_exp = None
            best_val = np.inf

            for ka in sgd_variants:
                exp = self.experiments.get(ka, {}).get(kf)

                # Выбираем эксперимент с минимальным найденным значением функции.
                #
                # Формально:
                #   ref(f) = argmin_a fmin(a, f),   a ∈ SGD-family
                if exp is not None and exp.fmin is not None and exp.fmin < best_val:
                    best_exp = exp
                    best_val = exp.fmin

            # Референс принимаем только если он действительно улучшает старт:
            #   f_min < f(x_0)
            #
            # Иначе функция не даёт полезной точки сравнения.
            if best_exp is not None and best_val < f_init:
                self.referenceExperiments[kf] = best_exp

    def cleanDB(self):
        """Оставляет в базе только функции, для которых удалось вычислить референс."""
        # После вычисления референсов оставляем только "валидные" задачи:
        # те, где существует осмысленный baseline.
        keep = set(self.referenceExperiments or {})

        for ka in list(self.experiments.keys()):
            for kf in list(self.experiments[ka].keys()):
                if kf not in keep:
                    self.experiments[ka].pop(kf, None)

        self.cleaned = True

    def assessPerformance(self):
        """Присваивает каждой ячейке качественную оценку относительно референса."""
        # Гарантируем наличие референсов.
        if self.referenceExperiments is None:
            self.ComputeReferenceValues()

        # Гарантируем, что база очищена от нерелевантных функций.
        if not self.cleaned:
            self.cleanDB()

        # Для каждой ячейки benchmark-матрицы сравниваем алгоритм
        # с референсным результатом на той же функции.
        #
        # То есть строится относительная, а не абсолютная оценка:
        # качество определяется не само по себе, а по отношению к baseline.
        for _, fam in self.experiments.items():
            for kf, exp in fam.items():
                ref = self.referenceExperiments.get(kf)
                if ref is None:
                    continue

                # qualitativeAssess обычно получает:
                # - стартовое значение функции
                # - лучшее значение референса
                #
                # и на этой основе раскрашивает результат:
                # divergence / poor progress / good / better-than-SGD и т.д.
                exp.qualitativeAssess(ref.fun.initValue(), ref.fmin)

    def _algo_sort_key(self, algo_hash: str):
        """Ключ сортировки вариантов алгоритма по наиболее важному гиперпараметру."""
        algo = algorithms_list[algo_hash]
        cfg = algo.config

        # Здесь сортировка нужна не математически, а для удобства чтения heatmap:
        # варианты внутри семейства идут по "главному" гиперпараметру.
        #
        # Например:
        # SGD обычно разумно сортировать по learningRate,
        # RMSProp — по decay или learningRate,
        # IDBD — по theta.
        for key in (
            "learningRate",
            "eta0",
            "stepsize",
            "decay",
            "momentum",
            "lambda",
            "alpha",
            "epsilon",
            "theta",
        ):
            if key in cfg:
                return float(cfg[key])
        return 0.0

    def _select_fun_variants(self, specs):
        """Фильтрует список функций, оставляя только доступные и пригодные для построения графика."""
        out = []

        # Из списка функций для панели оставляем только те,
        # для которых есть референс и, следовательно, валидная benchmark-оценка.
        for spec in specs:
            if spec in self.referenceExperiments:
                out.append(spec)

        return out

    def _select_algo_variants(self, algos=None):
        """Разворачивает семейства алгоритмов в отсортированный список конкретных вариантов."""
        algos = algos or list(self.algorithms_indexing.keys())
        out = []

        # Каждое семейство (например, SGD) может содержать несколько конкретных конфигураций.
        # Здесь семейства "разворачиваются" в линейный список вариантов,
        # пригодный для строк heatmap.
        for family in algos:
            variants = list(self.algorithms_indexing.get(family, {}))
            variants = sorted(variants, key=self._algo_sort_key)
            out.extend(variants)

        return out

    def _row_manifest(self, algo_variants):
        """Строит табличное описание строк heatmap: какая строка какому алгоритму соответствует."""
        rows = []

        # Каждая строка heatmap = один конкретный вариант алгоритма.
        # Здесь строится audit-таблица: по row_id можно однозначно понять,
        # какой именно метод и с какими гиперпараметрами использовался.
        for idx, ak in enumerate(algo_variants, start=1):
            algo = algorithms_list[ak]
            cfg = algo.config

            label = (
                f"{algo.name}("
                + ", ".join(
                    f"{k}={v:.2e}" if isinstance(v, float) and abs(v) < 0.001 else f"{k}={v}"
                    for k, v in cfg.items()
                )
                + ")"
            )

            if label.endswith("()"):
                label = f"{algo.name}()"

            row = OrderedDict(
                row_order=idx,
                row_id=f"A{idx:02d}",
                algorithm_family=algo.name,
                display_family=ALGO_DISPLAY.get(algo.name, algo.name),
                variant_hash=ak,
                optim_function=algo.optim_algo_name if isinstance(algo.optim_algo_name, str) else "callable",
                full_label=label,

                # Ниже — просто выгрузка гиперпараметров в табличный вид,
                # чтобы строку можно было восстановить и интерпретировать.
                learningRate=cfg.get("learningRate", ""),
                learningRateDecay=cfg.get("learningRateDecay", ""),
                momentum=cfg.get("momentum", ""),
                eta0=cfg.get("eta0", ""),
                **{"lambda": cfg.get("lambda", "")},
                alpha=cfg.get("alpha", ""),
                t0=cfg.get("t0", ""),
                decay=cfg.get("decay", ""),
                maxLearningRate=cfg.get("maxLearningRate", ""),
                stepsize=cfg.get("stepsize", ""),
                epsilon=cfg.get("epsilon", ""),
                theta=cfg.get("theta", ""),
            )
            rows.append(row)

        return rows

    def _parse_fun_spec(self, spec):
        """Разбирает DSL-хэш функции в человекочитаемый набор полей."""
        inner = [s for s in spec.split("}_{")]

        # Вместо ручного парсинга строкового DSL берём уже собранный объект функции.
        fun = functions_list[spec]

        # Это табличное описание одного теста.
        # Оно раскладывает функцию на оси benchmark-дизайна:
        # размерность, шум, масштаб, вращение, кривизна, нестационарность и т.д.
        return OrderedDict(
            function_hash=spec,
            prototype_sequence=fun.name,
            dimension=fun.dim,
            noise_type=(fun.noisename.split(":", 1)[0] if fun.noisename else "noiseless"),
            noise_scale=(fun.noisename.split(":", 1)[1] if ":" in (fun.noisename or "") else ""),
            noise_name=fun.noisename,
            scale=fun.scalename,
            norm=fun.norm or "",
            rotation=fun.rotation or "None",
            curl=fun.curl or "normal",
            non_stationarity=fun.non_statname or "normal",
            dsl_spec=spec,
            human_label=f"{fun.name} | {fun.noisename}",
        )

    def _column_manifest(self):
        """Строит табличное описание столбцов heatmap по layout paper-фигуры."""
        rows = []
        order = 1

        # Здесь строится колонночный манифест.
        #
        # Логика такая:
        # статья/рисунок задаёт панели;
        # каждая панель содержит набор функций;
        # каждая функция получает уникальный test_id.
        #
        # В результате столбец heatmap можно связать с точной спецификацией теста.
        for figure_key, panels in PAPER_PANEL_LAYOUT.items():
            for panel_order, (panel_title, specs) in enumerate(panels, start=1):
                members = self._select_fun_variants(specs)

                for panel_col_order, spec in enumerate(members, start=1):
                    row = OrderedDict(
                        column_order=order,
                        test_id=f"T{order:03d}",
                        figure_key=figure_key,
                        panel_order=panel_order,
                        panel_title=panel_title,
                        panel_column_order=panel_col_order,
                    )
                    row.update(self._parse_fun_spec(spec))
                    rows.append(row)
                    order += 1

        return rows

    def _write_csv(self, rows, path):
        """Сохраняет список словарей в CSV."""
        if not rows:
            return

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    def _write_excel(self, row_rows, col_rows, path):
        """Сохраняет те же манифесты в Excel с базовым форматированием."""
        wb = Workbook()
        ws1 = wb.active
        ws1.title = "row_manifest"
        ws2 = wb.create_sheet("column_manifest")

        # Это чисто экспортный слой:
        # математического смысла здесь почти нет,
        # задача — сделать audit-артефакт читаемым.
        for ws, rows in [(ws1, row_rows), (ws2, col_rows)]:
            if not rows:
                continue

            headers = list(rows[0].keys())
            ws.append(headers)

            for row in rows:
                ws.append([row[h] for h in headers])

            # Визуально выделяем header.
            for cell in ws[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="1F4E78")

            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions

            # Подстраиваем ширину столбцов под содержимое,
            # чтобы манифест был удобен для ручного чтения.
            for i, header in enumerate(headers, start=1):
                max_len = max(len(str(header)), *(len(str(r[header])) for r in rows))
                ws.column_dimensions[get_column_letter(i)].width = min(max_len + 2, 36)

        wb.save(path)

    def export_manifests(self, out_dir, algo_variants=None):
        """Экспортирует row/column manifests в целевую директорию."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        algo_variants = algo_variants or self._select_algo_variants()

        # row_manifest описывает строки heatmap,
        # column_manifest описывает столбцы heatmap.
        #
        # Вместе они делают фигуру "аудируемой":
        # можно восстановить точный смысл любой ячейки.
        row_rows = self._row_manifest(algo_variants)
        col_rows = self._column_manifest()

        self._write_csv(row_rows, out_dir / "row_manifest.csv")
        self._write_csv(col_rows, out_dir / "column_manifest.csv")
        self._write_excel(row_rows, col_rows, out_dir / "optimbench_manifests.xlsx")

        return row_rows, col_rows

    def _legend_patches(self):
        """Готовит элементы легенды для цветовой схемы benchmark."""
        # Это словесное описание качественной шкалы benchmark.
        #
        # Фактически heatmap кодирует не численное значение loss,
        # а категориальную оценку поведения алгоритма.
        return [
            Patch(color=COLOURS["red"], label="Red — divergence / numerical instability in all runs"),
            Patch(color=COLOURS["violet"], label="Violet — instability in at least one run"),
            Patch(color=COLOURS["orange"], label="Orange — insufficient progress"),
            Patch(color=COLOURS["yellow"], label="Yellow — good progress, high variability"),
            Patch(color=COLOURS["green"], label="Green — good progress, low variability"),
            Patch(color=COLOURS["blue"], label="Blue — better than best SGD"),
        ]

    def plot_paper_figure(self, figure_key, algo_variants=None, out_path=None):
        """Строит figure5/figure6 в формате heatmap с audit-id строк и столбцов."""
        # Перед построением графика гарантируем,
        # что референсы и качественные оценки уже посчитаны.
        if self.referenceExperiments is None:
            self.ComputeReferenceValues()
        if not self.cleaned:
            self.cleanDB()
        self.assessPerformance()

        algo_variants = algo_variants or self._select_algo_variants()

        # Формируем панели для данной figure.
        #
        # Каждая панель = подмножество тестовых функций,
        # объединённых общей темой (например, noise, scale, non-stationarity).
        panels = [
            (title, members)
            for title, specs in PAPER_PANEL_LAYOUT[figure_key]
            if (members := self._select_fun_variants(specs))
        ]

        if not panels:
            raise RuntimeError(f"No plottable unit tests for {figure_key}")

        # Манифест строк и отображение variant_hash -> row_id.
        row_rows = self._row_manifest(algo_variants)
        row_id_map = {r["variant_hash"]: r["row_id"] for r in row_rows}

        # Манифест столбцов и отображение function_hash -> test_id.
        col_rows = [r for r in self._column_manifest() if r["figure_key"] == figure_key]
        test_id_map = {r["function_hash"]: r["test_id"] for r in col_rows}

        # width_ratios задаёт ширину панелей пропорционально числу тестов в панели.
        width_ratios = [max(1, len(members)) for _, members in panels] + [4]

        fig = plt.figure(
            figsize=(max(16, 4 + sum(width_ratios) * 0.7), max(8, len(algo_variants) * 0.35))
        )

        gs = fig.add_gridspec(
            1, len(panels) + 1, width_ratios=width_ratios, wspace=0.05
        )

        shared_ax = None

        for panel_idx, (title, members) in enumerate(panels):
            ax = fig.add_subplot(gs[0, panel_idx], sharey=shared_ax)
            if shared_ax is None:
                shared_ax = ax

            # data — трёхмерный массив размера:
            #   [число алгоритмов] × [число функций в панели] × [RGB]
            #
            # То есть каждая ячейка heatmap хранит не число, а цвет.
            # Цвет уже закодировал результат qualitativeAssess.
            data = np.ones((len(algo_variants), len(members), 3), dtype=float)

            for i, ak in enumerate(algo_variants):
                for j, fk in enumerate(members):
                    exp = self.experiments.get(ak, {}).get(fk)

                    # Если у эксперимента рассчитан цветовой класс,
                    # кладём его в матрицу пикселей.
                    if exp is not None and exp.colour is not None:
                        data[i, j] = exp.colour

            # Визуализация матрицы benchmark-классов.
            ax.imshow(data, aspect="auto", interpolation="nearest")

            ax.set_title(title, fontsize=10, pad=12)
            ax.set_xticks(range(len(members)))
            ax.set_xticklabels(
                [test_id_map[m] for m in members], rotation=90, fontsize=7
            )

            if panel_idx == 0:
                ax.set_yticks(range(len(algo_variants)))
                ax.set_yticklabels([row_id_map[a] for a in algo_variants], fontsize=7)
                ax.set_ylabel("Algorithm variants")
            else:
                ax.tick_params(axis="y", left=False, labelleft=False)

            # Убираем рамки для более "табличного" вида heatmap.
            for spine in ax.spines.values():
                spine.set_visible(False)

        # Правая часть фигуры — легенда и текстовые пояснения.
        legend_ax = fig.add_subplot(gs[0, -1])
        legend_ax.axis("off")
        legend_ax.text(
            0.0, 1.0, f"{figure_key.upper()}\n",
            fontsize=13, fontweight="bold", va="top"
        )
        legend_ax.text(
            0.0, 0.90,
            "Rows: Axx = algorithm variants\nColumns: Txxx = unit tests\nDetails are in row_manifest / column_manifest",
            fontsize=10, va="top", linespacing=1.5
        )
        legend_ax.legend(
            handles=self._legend_patches(),
            loc="upper left",
            bbox_to_anchor=(0.0, 0.62),
            frameon=False,
            fontsize=9
        )
        legend_ax.text(
            0.0, 0.08,
            "Reference is the best SGD for each function.\nBlue means better than that reference.",
            fontsize=9.5, va="bottom"
        )

        # Общий заголовок фигуры.
        fig.suptitle(
            f"optimbench-py {figure_key} (paper-style with audit IDs)",
            fontsize=14, y=0.98
        )
        fig.tight_layout(rect=(0.02, 0.02, 0.98, 0.95))

        # При необходимости сохраняем figure на диск.
        if out_path is not None:
            fig.savefig(out_path, dpi=200, bbox_inches="tight")

        return fig

    def save(self, path):
        """Сериализует объект experimentsDB в pickle."""
        # Это просто сохранение собранной benchmark-базы на диск.
        save_pickle(self, path)

    @staticmethod
    def load(path):
        """Загружает объект experimentsDB из pickle."""
        return load_pickle(path)