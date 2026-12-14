import argparse
import csv
import math
import os
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


# =====================================================================
# 1. БАЗА ВСЕХ 20 ВАРИАНТОВ ТЕСТОВЫХ ФУНКЦИЙ
# =====================================================================
@dataclass
class BenchmarkFunction:
    variant: int
    name: str
    low: float
    high: float
    theoretical_min: str
    func: Callable[[np.ndarray], float]


def get_benchmark(variant: int, d: int) -> BenchmarkFunction:
    idx = np.arange(1, d + 1, dtype=float)

    if variant == 1:
        return BenchmarkFunction(
            1,
            "Функция сферы (Sphere)",
            -100.0,
            100.0,
            "0 в точке (0,...,0)",
            lambda x: float(np.sum(x**2)),
        )
    elif variant == 2:
        return BenchmarkFunction(
            2,
            "Функция Розенброка (Rosenbrock)",
            -5.0,
            10.0,
            "0 в точке (1,...,1)",
            lambda x: float(
                np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (x[:-1] - 1.0) ** 2)
            ),
        )
    elif variant == 3:
        return BenchmarkFunction(
            3,
            "Функция Растригина (Rastrigin)",
            -5.12,
            5.12,
            "0 в точке (0,...,0)",
            lambda x: float(
                10.0 * d + np.sum(x**2 - 10.0 * np.cos(2.0 * np.pi * x))
            ),
        )
    elif variant == 4:
        return BenchmarkFunction(
            4,
            "Функция Экли (Ackley)",
            -32.768,
            32.768,
            "0 в точке (0,...,0)",
            lambda x: float(
                -20.0 * np.exp(-0.2 * np.sqrt(np.mean(x**2)))
                - np.exp(np.mean(np.cos(2.0 * np.pi * x)))
                + 20.0
                + np.e
            ),
        )
    elif variant == 5:
        return BenchmarkFunction(
            5,
            "Функция Гриванка (Griewank)",
            -600.0,
            600.0,
            "0 в точке (0,...,0)",
            lambda x: float(
                1.0
                + np.sum(x**2) / 4000.0
                - np.prod(np.cos(x / np.sqrt(idx)))
            ),
        )
    elif variant == 6:
        return BenchmarkFunction(
            6,
            "Функция Швефеля (Schwefel)",
            -500.0,
            500.0,
            "0 в точке (420.9687,...,420.9687)",
            lambda x: float(
                418.9829 * d - np.sum(x * np.sin(np.sqrt(np.abs(x))))
            ),
        )
    elif variant == 7:

        def levy(x: np.ndarray) -> float:
            w = 1.0 + (x - 1.0) / 4.0
            term1 = np.sin(np.pi * w[0]) ** 2
            term2 = np.sum(
                (w[:-1] - 1.0) ** 2
                * (1.0 + 10.0 * np.sin(np.pi * w[:-1] + 1.0) ** 2)
            )
            term3 = (w[-1] - 1.0) ** 2 * (
                1.0 + np.sin(2.0 * np.pi * w[-1]) ** 2
            )
            return float(term1 + term2 + term3)

        return BenchmarkFunction(
            7,
            "Функция Леви (Levy)",
            -10.0,
            10.0,
            "0 в точке (1,...,1)",
            levy,
        )
    elif variant == 8:

        def zakharov(x: np.ndarray) -> float:
            s = np.sum(0.5 * idx * x)
            return float(np.sum(x**2) + s**2 + s**4)

        return BenchmarkFunction(
            8,
            "Функция Захарова (Zakharov)",
            -5.0,
            10.0,
            "0 в точке (0,...,0)",
            zakharov,
        )
    elif variant == 9:
        return BenchmarkFunction(
            9,
            "Функция Диксона-Прайса (Dixon-Price)",
            -10.0,
            10.0,
            "0",
            lambda x: float(
                (x[0] - 1.0) ** 2
                + np.sum(idx[1:] * (2.0 * x[1:] ** 2 - x[:-1]) ** 2)
            ),
        )
    elif variant == 10:
        return BenchmarkFunction(
            10,
            "Функция Михалевича (Michalewicz)",
            0.0,
            np.pi,
            f"≈ -{0.966 * d:.2f} (зависит от d)",
            lambda x: float(
                -np.sum(np.sin(x) * (np.sin(idx * (x**2) / np.pi)) ** 20)
            ),
        )
    elif variant == 11:
        return BenchmarkFunction(
            11,
            "Функция Альпина № 1 (Alpine N.1)",
            -10.0,
            10.0,
            "0 в точке (0,...,0)",
            lambda x: float(np.sum(np.abs(x * np.sin(x) + 0.1 * x))),
        )
    elif variant == 12:
        return BenchmarkFunction(
            12,
            "Функция Цин (Qing)",
            -500.0,
            500.0,
            "0 в точке (±√1, ±√2, ..., ±√d)",
            lambda x: float(np.sum((x**2 - idx) ** 2)),
        )
    elif variant == 13:

        def salomon(x: np.ndarray) -> float:
            norm = np.sqrt(np.sum(x**2))
            return float(1.0 - np.cos(2.0 * np.pi * norm) + 0.1 * norm)

        return BenchmarkFunction(
            13,
            "Функция Саломона (Salomon)",
            -100.0,
            100.0,
            "0 в точке (0,...,0)",
            salomon,
        )
    elif variant == 14:
        return BenchmarkFunction(
            14,
            "Функция Стыблинского-Танга (Styblinski-Tang)",
            -5.0,
            5.0,
            f"{-39.166165 * d:.4f} в (-2.9035,...)",
            lambda x: float(0.5 * np.sum(x**4 - 16.0 * x**2 + 5.0 * x)),
        )
    elif variant == 15:
        return BenchmarkFunction(
            15,
            "Функция суммы квадратов (Sum Squares)",
            -10.0,
            10.0,
            "0 в точке (0,...,0)",
            lambda x: float(np.sum(idx * (x**2))),
        )
    elif variant == 16:
        return BenchmarkFunction(
            16,
            "Функция «изогнутая сигара» (Bent Cigar)",
            -100.0,
            100.0,
            "0 в точке (0,...,0)",
            lambda x: float(x[0] ** 2 + 1e6 * np.sum(x[1:] ** 2)),
        )
    elif variant == 17:
        powers = 2.0 + 4.0 * (idx - 1.0) / max(1.0, (d - 1.0))
        return BenchmarkFunction(
            17,
            "Функция различных степеней (Sum of Different Powers)",
            -1.0,
            1.0,
            "0 в точке (0,...,0)",
            lambda x: float(np.sum(np.abs(x) ** powers)),
        )
    elif variant == 18:
        return BenchmarkFunction(
            18,
            "Функция «диск» (Discus)",
            -100.0,
            100.0,
            "0 в точке (0,...,0)",
            lambda x: float(1e6 * (x[0] ** 2) + np.sum(x[1:] ** 2)),
        )
    elif variant == 19:

        def happy_cat(x: np.ndarray) -> float:
            r2 = np.sum(x**2)
            return float(
                np.abs(r2 - d) ** 0.25 + (0.5 * r2 + np.sum(x)) / d + 0.5
            )

        return BenchmarkFunction(
            19,
            "Функция «счастливая кошка» (HappyCat)",
            -20.0,
            20.0,
            "0 в точке (-1,...,-1)",
            happy_cat,
        )
    elif variant == 20:

        def hgbat(x: np.ndarray) -> float:
            r2 = np.sum(x**2)
            s = np.sum(x)
            return float(
                np.abs(r2**2 - s**2) ** 0.5 + (0.5 * r2 + s) / d + 0.5
            )

        return BenchmarkFunction(
            20,
            "Функция HGBat",
            -15.0,
            15.0,
            "0 в точке (-1,...,-1)",
            hgbat,
        )
    else:
        raise ValueError("Вариант V должен быть в диапазоне от 1 до 20.")


# =====================================================================
# 2. КОНФИГУРАЦИЯ И РЕАЛИЗАЦИЯ ГЕНЕТИЧЕСКОГО АЛГОРИТМА
# =====================================================================
@dataclass
class GAConfig:
    pop_size: int = 50  # Размер популяции (>= 30 по требованию)
    max_evals: int = 10000  # Фиксированный бюджет вычислений фитнес-функции
    crossover_rate: float = 0.85  # Вероятность кроссинговера
    mutation_rate: float = 0.20  # Вероятность мутации гена
    mutation_scale: float = (
        0.10  # Начальный масштаб мутации (доля от ширины области)
    )
    tournament_k: int = 3  # Размер турнира
    elite_size: int = 2  # Число элитных особей
    blx_alpha: float = 0.5  # Параметр расширения для BLX-alpha кроссовера
    adaptive_mutation: bool = (
        True  # Адаптивное затухание масштаба мутации (доп. задание)
    )


@dataclass
class RunResult:
    seed: int
    best_fitness: float
    best_solution: np.ndarray
    history_best: List[float]
    evaluations: int
    elapsed_sec: float


def tournament_selection(
    pop: np.ndarray, fitness: np.ndarray, k: int, rng: np.random.Generator
) -> np.ndarray:
    """Турнирный отбор: выбираем k случайных особей, возвращаем лучшую (с минимальным fitness)."""
    candidates_idx = rng.integers(0, len(pop), size=k)
    best_idx = candidates_idx[np.argmin(fitness[candidates_idx])]
    return pop[best_idx].copy()


def blx_alpha_crossover(
    p1: np.ndarray,
    p2: np.ndarray,
    alpha: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Вещественный кроссинговер BLX-alpha (выполняет дополнительное задание)."""
    c_min = np.minimum(p1, p2)
    c_max = np.maximum(p1, p2)
    diff = c_max - c_min
    low_bound = c_min - alpha * diff
    high_bound = c_max + alpha * diff
    child1 = rng.uniform(low_bound, high_bound)
    child2 = rng.uniform(low_bound, high_bound)
    return child1, child2


def gaussian_mutation(
    ind: np.ndarray,
    mut_rate: float,
    sigma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Гауссовская мутация вещественного вектора."""
    mask = rng.random(size=ind.shape) < mut_rate
    if np.any(mask):
        noise = rng.normal(0.0, sigma, size=ind.shape)
        ind = ind + mask * noise
    return ind


def handle_bounds(ind: np.ndarray, low: float, high: float) -> np.ndarray:
    """Обработка выхода за границы допустимой области D методом проекции (clipping)."""
    return np.clip(ind, low, high)


def run_genetic_algorithm(
    bench: BenchmarkFunction, d: int, cfg: GAConfig, seed: int
) -> RunResult:
    """Запуск одного независимого цикла Генетического Алгоритма."""
    start_time = time.perf_counter()
    rng = np.random.default_rng(seed)
    domain_range = bench.high - bench.low

    # 1. Инициализация в допустимой области D
    pop = rng.uniform(bench.low, bench.high, size=(cfg.pop_size, d))
    fitness = np.array([bench.func(ind) for ind in pop])
    evals = cfg.pop_size

    best_idx = int(np.argmin(fitness))
    best_fit = float(fitness[best_idx])
    best_sol = pop[best_idx].copy()
    history_best = [best_fit]

    total_generations = max(1, (cfg.max_evals - cfg.pop_size) // cfg.pop_size)

    # 2. Основной эволюционный цикл по поколениям
    for gen in range(total_generations):
        # Адаптивный масштаб мутации (уменьшается от mutation_scale до 1% от него)
        if cfg.adaptive_mutation:
            progress = gen / max(1, total_generations - 1)
            current_scale = cfg.mutation_scale * ((0.01) ** progress)
        else:
            current_scale = cfg.mutation_scale
        sigma = current_scale * domain_range

        # Сортировка для элитизма
        sorted_indices = np.argsort(fitness)
        new_pop = [pop[i].copy() for i in sorted_indices[: cfg.elite_size]]

        # Генерация потомков
        while len(new_pop) < cfg.pop_size:
            parent1 = tournament_selection(pop, fitness, cfg.tournament_k, rng)
            parent2 = tournament_selection(pop, fitness, cfg.tournament_k, rng)

            if rng.random() < cfg.crossover_rate:
                child1, child2 = blx_alpha_crossover(
                    parent1, parent2, cfg.blx_alpha, rng
                )
            else:
                child1, child2 = parent1.copy(), parent2.copy()

            child1 = gaussian_mutation(child1, cfg.mutation_rate, sigma, rng)
            child2 = gaussian_mutation(child2, cfg.mutation_rate, sigma, rng)

            child1 = handle_bounds(child1, bench.low, bench.high)
            child2 = handle_bounds(child2, bench.low, bench.high)

            new_pop.append(child1)
            if len(new_pop) < cfg.pop_size:
                new_pop.append(child2)

        pop = np.array(new_pop)

        # Оценка целевой функции (с контролем бюджета вычислений)
        new_fitness = []
        for ind in pop:
            if evals < cfg.max_evals:
                new_fitness.append(bench.func(ind))
                evals += 1
            else:
                new_fitness.append(float("inf"))
        fitness = np.array(new_fitness)

        gen_best_idx = int(np.argmin(fitness))
        if fitness[gen_best_idx] < best_fit:
            best_fit = float(fitness[gen_best_idx])
            best_sol = pop[gen_best_idx].copy()

        history_best.append(best_fit)
        if evals >= cfg.max_evals:
            break

    elapsed = time.perf_counter() - start_time
    return RunResult(seed, best_fit, best_sol, history_best, evals, elapsed)


def run_random_search(
    bench: BenchmarkFunction, d: int, cfg: GAConfig, seed: int
) -> RunResult:
    """Базовый случайный поиск при том же бюджете вычислений целевой функции."""
    start_time = time.perf_counter()
    rng = np.random.default_rng(seed)

    best_fit = float("inf")
    best_sol = np.zeros(d)
    history_best = []
    evals = 0

    steps = cfg.max_evals // cfg.pop_size
    for _ in range(steps):
        samples = rng.uniform(bench.low, bench.high, size=(cfg.pop_size, d))
        for ind in samples:
            f_val = bench.func(ind)
            evals += 1
            if f_val < best_fit:
                best_fit = f_val
                best_sol = ind.copy()
        history_best.append(best_fit)

    elapsed = time.perf_counter() - start_time
    return RunResult(seed, best_fit, best_sol, history_best, evals, elapsed)


# =====================================================================
# 3. СТАТИСТИКА, СОХРАНЕНИЕ CSV И ПОСТРОЕНИЕ ГРАФИКОВ
# =====================================================================
def compute_stats(results: List[RunResult]) -> Dict[str, float]:
    vals = np.array([r.best_fitness for r in results])
    times = np.array([r.elapsed_sec for r in results])
    evals = np.array([r.evaluations for r in results])
    return {
        "best": float(np.min(vals)),
        "mean": float(np.mean(vals)),
        "median": float(np.median(vals)),
        "std": float(np.std(vals)),
        "worst": float(np.max(vals)),
        "mean_time_sec": float(np.mean(times)),
        "mean_evals": float(np.mean(evals)),
    }


def save_results_csv(results: List[RunResult], filepath: str) -> None:
    with open(filepath, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        d = len(results[0].best_solution)
        header = (
            ["run_id", "seed", "best_fitness", "evaluations", "elapsed_sec"]
            + [f"x_{i+1}" for i in range(d)]
        )
        writer.writerow(header)
        for idx, r in enumerate(results, start=1):
            row = [
                idx,
                r.seed,
                f"{r.best_fitness:.8e}",
                r.evaluations,
                f"{r.elapsed_sec:.4f}",
            ] + [f"{val:.6f}" for val in r.best_solution]
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(
        description="Лабораторная работа №1: Многомерная оптимизация ГА"
    )
    parser.add_argument(
        "--N",
        type=int,
        default=3,
        help="Порядковый номер студента в списке группы (от 1)",
    )
    parser.add_argument(
        "--Q",
        type=int,
        default=0,
        help="Индекс группы: 0 (507), 1 (517), 2 (527)",
    )
    parser.add_argument(
        "--Y",
        type=int,
        default=26,
        help="Две последние цифры года (по умолчанию 26)",
    )
    parser.add_argument(
        "--variant",
        type=int,
        default=None,
        help="Задать номер варианта V напрямую (1..20)",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=20,
        help="Число независимых запусков (минимум 20)",
    )
    parser.add_argument(
        "--base-seed",
        type=int,
        default=1000,
        help="Начальный seed для воспроизводимости",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="output_lab1",
        help="Папка для сохранения результатов",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Вычисление варианта V и размерности d
    if args.variant is not None:
        V = args.variant
    else:
        V = 1 + ((17 * args.N + 7 * args.Q + args.Y) % 20)
    d = 5 + (V % 6)

    bench = get_benchmark(V, d)
    seeds = [args.base_seed + i for i in range(args.runs)]

    print("=" * 70)
    print(f"ЛАБОРАТОРНАЯ РАБОТА № 1 | Параметры студента: N={args.N}, Q={args.Q}, Y={args.Y}")
    print(f"Вычисленный вариант V = {V} | Размерность пространства d = {d}")
    print(f"Целевая функция: {bench.name}")
    print(f"Область поиска D: [{bench.low}, {bench.high}]^{d}")
    print(f"Теоретический минимум: {bench.theoretical_min}")
    print("=" * 70)

    # -----------------------------------------------------------------
    # ЭКСПЕРИМЕНТ 1 и 2: Базовая серия из 20 запусков и траектория сходимости
    # -----------------------------------------------------------------
    cfg_base = GAConfig(
        pop_size=50,
        max_evals=10000,
        crossover_rate=0.85,
        mutation_rate=0.20,
        mutation_scale=0.10,
        adaptive_mutation=True,
    )
    results_base = [
        run_genetic_algorithm(bench, d, cfg_base, s) for s in seeds
    ]
    stats_base = compute_stats(results_base)
    save_results_csv(
        results_base, os.path.join(args.out_dir, "results_baseline_20runs.csv")
    )

    # -----------------------------------------------------------------
    # ЭКСПЕРИМЕНТ 3: Сравнение двух конфигураций параметров (меняем 1 фактор)
    # Меняем вероятность мутации: 0.20 (базовая) vs 0.02 (низкая мутация)
    # -----------------------------------------------------------------
    cfg_low_mut = GAConfig(
        pop_size=50,
        max_evals=10000,
        crossover_rate=0.85,
        mutation_rate=0.02,
        mutation_scale=0.10,
        adaptive_mutation=True,
    )
    results_low_mut = [
        run_genetic_algorithm(bench, d, cfg_low_mut, s) for s in seeds
    ]
    stats_low_mut = compute_stats(results_low_mut)
    save_results_csv(
        results_low_mut,
        os.path.join(args.out_dir, "results_low_mutation_20runs.csv"),
    )

    # -----------------------------------------------------------------
    # ЭКСПЕРИМЕНТ 4: Сравнение с базовой случайной выборкой (Random Search)
    # -----------------------------------------------------------------
    results_random = [run_random_search(bench, d, cfg_base, s) for s in seeds]
    stats_random = compute_stats(results_random)
    save_results_csv(
        results_random,
        os.path.join(args.out_dir, "results_random_search_20runs.csv"),
    )

    # Вывод сводной таблицы в консоль
    print(f"\nСВОДНАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ ({args.runs} независимых запусков, бюджет = {cfg_base.max_evals} вычислений):")
    print("-" * 95)
    print(f"{'Метод / Конфигурация':<32} | {'Лучшее (Min)':<12} | {'Среднее':<12} | {'Медиана':<12} | {'Ст. откл.':<10} | {'Худшее (Max)':<12}")
    print("-" * 95)
    for label, st in [
        ("1. ГА Базовый (mut_rate=0.20)", stats_base),
        ("2. ГА Низкая мутация (0.02)", stats_low_mut),
        ("3. Случайный поиск (Baseline)", stats_random),
    ]:
        print(
            f"{label:<32} | {st['best']:<12.4e} | {st['mean']:<12.4e} | "
            f"{st['median']:<12.4e} | {st['std']:<10.4e} | {st['worst']:<12.4e}"
        )
    print("-" * 95)

    best_overall = min(results_base, key=lambda r: r.best_fitness)
    print(f"\nЛучшее найденное решение (seed={best_overall.seed}):")
    print(f"  f(x*) = {best_overall.best_fitness:.8e}")
    print(f"  x*    = {np.round(best_overall.best_solution, 5)}")
    print(f"  Среднее время одного запуска ГА: {stats_base['mean_time_sec']*1000:.2f} мс")

    # -----------------------------------------------------------------
    # ПОСТРОЕНИЕ ГРАФИКОВ
    # -----------------------------------------------------------------
    hist_base = np.array([r.history_best for r in results_base])
    hist_low_mut = np.array([r.history_best for r in results_low_mut])
    hist_rand = np.array([r.history_best for r in results_random])
    gens = np.arange(hist_base.shape[1])

    # График 1: Сходимость базового ГА (Min, Mean, Max + доверительный интервал)
    plt.figure(figsize=(9, 5))
    min_curve = np.min(hist_base, axis=0)
    mean_curve = np.mean(hist_base, axis=0)
    max_curve = np.max(hist_base, axis=0)

    plt.plot(gens, mean_curve, label="Среднее по 20 запускам (Mean)", color="blue", linewidth=2)
    plt.plot(gens, min_curve, label="Лучшее по 20 запускам (Min)", color="green", linestyle="--")
    plt.plot(gens, max_curve, label="Худшее по 20 запускам (Max)", color="red", linestyle=":")
    plt.fill_between(gens, min_curve, max_curve, color="blue", alpha=0.15, label="Диапазон [Min, Max]")
    plt.title(f"Сходимость ГА по поколениям: {bench.name} (V={V}, d={d})")
    plt.xlabel("Поколение")
    plt.ylabel("Лучшее значение целевой функции f(x)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "plot1_convergence.png"), dpi=150)
    plt.close()

    # График 2: Сравнение параметров и случайного поиска
    plt.figure(figsize=(9, 5))
    plt.plot(gens, np.mean(hist_base, axis=0), label="ГА: Базовый (mut_rate = 0.20)", color="blue", linewidth=2)
    plt.plot(gens, np.mean(hist_low_mut, axis=0), label="ГА: Низкая мутация (mut_rate = 0.02)", color="orange", linewidth=2)
    plt.plot(gens, np.mean(hist_rand, axis=0), label="Случайный поиск (Random Search)", color="gray", linestyle="--", linewidth=2)
    plt.title(f"Сравнение конфигураций ГА и случайного поиска ({bench.name})")
    plt.xlabel("Итерация / Поколение (одинаковый бюджет вычислений)")
    plt.ylabel("Среднее лучшее значение f(x) по 20 запускам")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "plot2_comparison.png"), dpi=150)
    plt.close()

    print(f"\nВсе таблицы (.csv) и графики (.png) успешно сохранены в папку: ./{args.out_dir}/")


if __name__ == "__main__":
    main()
