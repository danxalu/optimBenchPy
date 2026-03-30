from __future__ import annotations

from pathlib import Path

import optimbench_py as optimbench


def select_representative_algorithms():
    """Выбирает по нескольку характерных вариантов из каждого семейства алгоритмов."""
    selected = {}
    family_seen = {}
    for algo_hash, algo in optimbench.algorithms_list.items():
        family_seen.setdefault(algo.name, []).append((algo_hash, algo))
    for family, items in family_seen.items():
        items = sorted(items, key=lambda kv: len(str(kv[0])) + sum(float(v) if isinstance(v, (int, float)) else 0.0 for v in kv[1].config.values()))
        if len(items) <= 3:
            picks = items
        else:
            picks = [items[0], items[len(items)//2], items[-1]]
        for k, v in picks:
            selected[k] = v
    return selected


def main():
    """Главная функция демо: запуск, построение графиков и экспорт файлов."""
    # out_dir: Директория, куда складываются результаты.
    out_dir = Path(__file__).resolve().parent
    exp = optimbench.experimentsDB({"repetitions": 3, "steps": 40})
    algos = select_representative_algorithms()
    exp.runExperiments(optimbench.functions_list, algos)
    exp.ComputeReferenceValues()
    exp.assessPerformance()
    algo_variants = list(algos.keys())
    exp.plot_paper_figure("figure5", algo_variants, out_dir / "figure5_stationary_1d.png")
    exp.plot_paper_figure("figure6", algo_variants, out_dir / "figure6_nonstationary.png")
    exp.export_manifests(out_dir, algo_variants)
    print("OK")


if __name__ == "__main__":
    main()
