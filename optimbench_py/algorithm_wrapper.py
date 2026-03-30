from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .utils import ensure_vector, table_copy


@dataclass
class Algo:
    """Лёгкая обёртка над реализацией оптимизатора и его конфигурацией."""
    # name — человекочитаемое имя экземпляра алгоритма.
    # Это имя используется скорее как метка в экспериментах, логах и таблицах результатов.
    name: str

    # optim_algo_name — либо строковый ключ, по которому алгоритм ищется в реестре ALGORITHMS,
    # либо уже готовая функция-реализация оптимизатора.
    optim_algo_name: str | Callable

    # config — словарь гиперпараметров алгоритма:
    # learning rate, momentum, число шагов и т.д.
    config: dict | None = None

    # error — поле для фиксации аварийного поведения оптимизации:
    # NaN, взрыв значений и т.п.
    error: str | None = field(default=None, init=False)

    # steps — вспомогательное поле для хранения служебных данных по шагам.
    steps: dict = field(default_factory=dict, init=False)

    def __post_init__(self):
        """Инициализирует безопасные копии изменяемых полей после создания dataclass-экземпляра."""
        # Копируем config, чтобы экземпляр не разделял изменяемый словарь с внешним кодом.
        # Это важно для воспроизводимости: внутреннее состояние алгоритма не должно неожиданно
        # меняться из-за внешней мутации словаря.
        self.config = table_copy(self.config)

        # При создании экземпляра ошибки ещё нет.
        self.error = None

        # Инициализируем пустое хранилище служебных шагов.
        self.steps = {}

    @property
    def state(self):
        """Свойство-обёртка: возвращает текущее состояние алгоритма в виде словаря."""
        return self.getState()

    def hash(self) -> str:
        """Строит детерминированный строковый идентификатор по имени и конфигурации."""
        # Формируем строковый "отпечаток" алгоритма:
        # имя + отсортированные параметры.
        #
        # Идея математически простая:
        # один и тот же набор гиперпараметров должен давать один и тот же идентификатор,
        # чтобы можно было сравнивать и кэшировать результаты экспериментов.
        bits = [self.name]

        # Добавляем параметры в фиксированном порядке,
        # чтобы результат не зависел от внутреннего порядка ключей словаря.
        for k in sorted(self.config):
            bits.append(f"{k}{self.config[k]}")

        return "".join(bits)

    def getState(self):
        """Возвращает снимок конфигурации алгоритма."""
        # Возвращаем копию конфигурации как словарь состояния.
        # Это не динамическое внутреннее состояние оптимизатора во время обучения,
        # а именно его конфигурация/гиперпараметры.
        return dict(self.config)

    def clone(self):
        """Создаёт независимую копию алгоритма с той же конфигурацией."""
        # Клонирование полезно в экспериментах:
        # можно запускать одинаковый алгоритм на разных функциях/стартах,
        # не опасаясь побочных эффектов между запусками.
        return Algo(self.name, self.optim_algo_name, self.config)

    def _resolved_algorithm(self):
        """Преобразует строковое имя алгоритма в реальную функцию-реализацию."""
        # Если уже передана функция, используем её напрямую.
        if callable(self.optim_algo_name):
            return self.optim_algo_name

        # Если строковое имя не найдено в реестре, это ошибка конфигурации.
        if self.optim_algo_name not in ALGORITHMS:
            raise KeyError(f"Unknown algorithm: {self.optim_algo_name}")

        # Иначе возвращаем функцию оптимизатора по имени.
        return ALGORITHMS[self.optim_algo_name]

    def minimise(self, fun, xo, steps=None):
        """Запускает алгоритм оптимизации, отслеживает траекторию и фильтрует проблемные запуски."""
        # steps — число итераций оптимизации.
        # Если явно не задано, берём из config или используем 100 по умолчанию.
        steps = int(steps or self.config.get("steps", 100))

        # Перед новым запуском сбрасываем возможную старую ошибку.
        self.error = None

        # x — начальная точка x_0 в пространстве параметров R^n.
        x = ensure_vector(xo)

        # Получаем конкретную реализацию оптимизатора.
        algo = self._resolved_algorithm()

        # state — контейнер под внутреннее состояние алгоритма.
        # В данном коде большинство реализаций хранят состояние локально,
        # но интерфейс оставляет возможность передавать его наружу.
        state = {}

        # trace — траектория оптимизации:
        # последовательность пар (x_t, f_t).
        #
        # Формально:
        #   trace = [(x_1, f(x_0)), (x_2, f(x_1)), ..., (x_T, f(x_{T-1}))]
        #
        # Тут важно понимать: многие реализации сначала считают f,g в текущей точке,
        # потом делают шаг, и уже после шага сохраняют новую x вместе со старым f.
        trace = algo(fun, x, self.config, state, steps)

        # xvalues — сохранённые точки траектории на отдельных шагах.
        xvalues = {}

        # fvalues — сохранённые значения функции на отдельных шагах.
        fvalues = {}

        # keep — множество шагов, которые хотим сохранить.
        # Сохраняются:
        #   1, 2, 4, 8, ... , steps
        #
        # Это логарифмическое сэмплирование траектории:
        # в начале шаги сохраняются часто, потом реже.
        # Такой подход удобен для длинных прогонов.
        keep = {0}
        k = 1
        while k <= steps:
            keep.add(k)
            k *= 2
        keep.add(steps)

        # Обходим траекторию и отбираем нужные шаги.
        for i, (xi, fi) in enumerate(trace, start=1):
            # Если в точке или значении функции появился NaN/Inf,
            # считаем запуск аварийным.
            if not np.all(np.isfinite(xi)) or not np.isfinite(fi):
                self.error = "Nan"
                break

            # Если значение функции слишком велико по модулю,
            # считаем, что произошёл "взрыв" траектории.
            # Это грубый численный критерий расходимости.
            if abs(float(fi)) > 1e10:
                self.error = "explosion"
                break

            # Сохраняем только выбранные шаги.
            if i in keep:
                xvalues[i] = np.array(xi, dtype=float)
                fvalues[i] = float(fi)

        # Если ничего не сохранили, но trace не пустой,
        # сохраняем хотя бы последнюю точку.
        if not xvalues and trace:
            xvalues[steps] = np.array(trace[-1][0], dtype=float)
            fvalues[steps] = float(trace[-1][1])

        return fvalues, xvalues


def _fun_eval(fun, x):
    """Нормализует результат вызова функции: scalar loss и вектор градиента."""
    # Предполагается, что fun(x) возвращает пару:
    #   (f(x), ∇f(x))
    #
    # То есть это не просто целевая функция, а
    # умеет отдавать и значение, и градиент.
    f, g = fun(x)

    # Приводим значение к скаляру, а градиент к вектору R^n.
    return float(f), ensure_vector(g)


def sgd(fun, x0, config, state, steps):
    """Базовый стохастический градиентный спуск с поддержкой momentum и decay learning rate."""
    # lr — базовый шаг обучения η.
    lr = float(config.get("learningRate", 1e-2))

    # lr_decay — коэффициент уменьшения learning rate по времени.
    # Формула шага:
    #   η_t = η / (1 + decay * (t - 1))
    lr_decay = float(config.get("learningRateDecay", 0.0))

    # momentum — коэффициент инерции μ.
    momentum = float(config.get("momentum", 0.0))

    # x — текущая точка x_t.
    x = ensure_vector(x0)

    # velocity — вектор инерции.
    # Математически это экспоненциально сглаженная история прошлых шагов.
    velocity = np.zeros_like(x)

    # trace — траектория (x_t, f_t).
    trace = []

    for t in range(1, steps + 1):
        # Вычисляем значение функции и градиент в текущей точке.
        f, g = _fun_eval(fun, x)

        # Затухающий шаг обучения.
        step_lr = lr / (1.0 + lr_decay * (t - 1))

        # Обновление velocity:
        #   v_t = μ v_{t-1} - η_t ∇f(x_t)
        #
        # Здесь:
        # - часть μ v_{t-1} сохраняет направление прошлого движения
        # - часть -η_t ∇f(x_t) тянет в сторону антиградиента
        velocity = momentum * velocity - step_lr * g

        # Обновление точки:
        #   x_{t+1} = x_t + v_t
        x = x + velocity

        trace.append((x.copy(), f))

    return trace


def nesterov(fun, x0, config, state, steps):
    """Вариант SGD с lookahead-шагом Нестерова."""
    # lr — шаг обучения η.
    lr = float(config.get("learningRate", 1e-2))

    # momentum — коэффициент инерции μ.
    momentum = float(config.get("momentum", 0.9))

    # x — текущая точка.
    x = ensure_vector(x0)

    # velocity — инерционная составляющая.
    velocity = np.zeros_like(x)

    trace = []

    for _ in range(steps):
        # Сначала смотрим "вперёд" в предполагаемую точку:
        #   x_look = x_t + μ v_{t-1}
        #
        # Это ключевая идея Нестерова:
        # градиент оценивается не в текущей точке, а в точке lookahead.
        lookahead = x + momentum * velocity

        # Вычисляем градиент в упреждённой точке.
        f, g = _fun_eval(fun, lookahead)

        # Обновляем скорость:
        #   v_t = μ v_{t-1} - η ∇f(x_look)
        velocity = momentum * velocity - lr * g

        # Делаем шаг:
        #   x_{t+1} = x_t + v_t
        x = x + velocity

        trace.append((x.copy(), f))

    return trace


def asgd(fun, x0, config, state, steps):
    """Averaged SGD: обновляет параметры и отдельное усреднённое решение."""
    # eta0 — базовый шаг η_0.
    eta0 = float(config.get("eta0", config.get("learningRate", 1e-2)))

    # alpha — степень в формуле затухания learning rate.
    alpha = float(config.get("alpha", 0.75))

    # lamb — коэффициент, участвующий в убывании шага.
    lamb = float(config.get("lambda", 1e-4))

    # t0 — сдвиг для начала эффективного усреднения.
    t0 = float(config.get("t0", 1.0))

    # x — текущая точка параметров.
    x = ensure_vector(x0)

    # avg — усреднённое решение.
    #
    # Идея ASGD:
    # сами x_t могут шуметь, а их усреднение часто имеет лучшую сходимость.
    avg = x.copy()

    trace = []

    for t in range(1, steps + 1):
        # Убывающий шаг:
        #   η_t = η_0 / (1 + λ η_0 t)^α
        lr = eta0 / ((1.0 + lamb * eta0 * t) ** alpha)

        # Считаем градиент в текущей точке.
        f, g = _fun_eval(fun, x)

        # Обычный SGD-шаг:
        #   x_{t+1} = x_t - η_t ∇f(x_t)
        x = x - lr * g

        # Коэффициент усреднения.
        # Чем больше t, тем меньше вклад новой точки.
        mu = 1.0 / max(1.0, t - t0)

        # Рекуррентное усреднение:
        #   avg_{t+1} = (1 - μ_t) avg_t + μ_t x_{t+1}
        avg = (1 - mu) * avg + mu * x

        # В trace сохраняем именно усреднённую точку,
        # так как она считается "рабочим" решением ASGD.
        trace.append((avg.copy(), f))

    return trace


def rmsprop(fun, x0, config, state, steps):
    """RMSProp с накоплением среднего квадрата градиента."""
    # lr — базовый learning rate η.
    lr = float(config.get("learningRate", 1e-3))

    # decay — коэффициент экспоненциального забывания ρ.
    decay = float(config.get("decay", 0.9))

    # eps — малое число для численной устойчивости.
    eps = float(config.get("epsilon", 1e-8))

    # max_lr — ограничение на покоординатный шаг.
    max_lr = float(config.get("maxLearningRate", np.inf))

    x = ensure_vector(x0)

    # avg_sq — экспоненциальное скользящее среднее квадратов градиента:
    #   s_t = ρ s_{t-1} + (1 - ρ) g_t^2
    avg_sq = np.zeros_like(x)

    trace = []

    for _ in range(steps):
        f, g = _fun_eval(fun, x)

        # Обновляем оценку масштаба градиента по координатам.
        avg_sq = decay * avg_sq + (1.0 - decay) * (g * g)

        # Нормированный шаг:
        #   step_t = η * g_t / sqrt(s_t + ε)
        #
        # Если по какой-то координате градиенты исторически большие,
        # знаменатель растёт, и шаг по этой координате уменьшается.
        step = lr * g / np.sqrt(avg_sq + eps)

        # При необходимости дополнительно ограничиваем шаг.
        step = np.clip(step, -max_lr, max_lr)

        # Шаг антиградиентный:
        #   x_{t+1} = x_t - step_t
        x = x - step

        trace.append((x.copy(), f))

    return trace


def rprop(fun, x0, config, state, steps):
    """RProp: подбирает индивидуальный размер шага по знаку производной."""
    # В RProp величина градиента почти не используется;
    # важен в основном его знак и то, согласуется ли он с прошлым знаком.
    eta_plus = 1.2
    eta_minus = 0.5
    step_min = 1e-6
    step_max = 50.0
    init_step = float(config.get("stepsize", 1e-2))

    x = ensure_vector(x0)

    # stepsizes_i — индивидуальный размер шага по каждой координате.
    stepsizes = np.full_like(x, init_step)

    # prev_g — прошлый градиент.
    prev_g = np.zeros_like(x)

    trace = []

    for _ in range(steps):
        f, g = _fun_eval(fun, x)

        # prod_i = g_{t-1,i} * g_{t,i}
        #
        # Интерпретация:
        # - prod > 0: знак производной сохранился, двигаемся "уверенно",
        #   шаг можно увеличить
        # - prod < 0: знак сменился, вероятно, перескочили минимум,
        #   шаг надо уменьшить
        prod = prev_g * g

        # Если знак стабилен, увеличиваем покоординатный шаг.
        stepsizes = np.where(prod > 0, np.minimum(stepsizes * eta_plus, step_max), stepsizes)

        # Если знак сменился, уменьшаем шаг.
        stepsizes = np.where(prod < 0, np.maximum(stepsizes * eta_minus, step_min), stepsizes)

        # Если знак сменился, градиент по этой координате временно зануляем,
        # чтобы не сделать немедленный шаг в потенциально плохом направлении.
        g_eff = np.where(prod < 0, 0.0, g)

        # Обновление использует только знак градиента:
        #   x_{t+1,i} = x_{t,i} - sign(g_i) * Δ_i
        x = x - np.sign(g_eff) * stepsizes

        prev_g = g_eff
        trace.append((x.copy(), f))

    return trace


def adagrad(fun, x0, config, state, steps):
    """AdaGrad с накоплением суммы квадратов градиента."""
    # lr — базовый learning rate.
    lr = float(config.get("learningRate", 1e-2))

    # eps — стабилизатор в знаменателе.
    eps = float(config.get("epsilon", 1e-8))

    x = ensure_vector(x0)

    # acc — накопленная сумма квадратов градиента:
    #   G_t = Σ_{τ=1..t} g_τ^2
    acc = np.zeros_like(x)

    trace = []

    for _ in range(steps):
        f, g = _fun_eval(fun, x)

        # Наращиваем накопитель энергии градиента.
        acc += g * g

        # Адаптивный шаг:
        #   x_{t+1} = x_t - η * g_t / sqrt(G_t + ε)
        #
        # Чем чаще/сильнее координата имела большие градиенты в прошлом,
        # тем меньше шаг по ней в будущем.
        x = x - lr * g / np.sqrt(acc + eps)

        trace.append((x.copy(), f))

    return trace


def adadelta(fun, x0, config, state, steps):
    """AdaDelta с накоплением статистик градиента и обновления."""
    # decay — коэффициент забывания ρ.
    decay = float(config.get("decay", 0.95))

    # eps — стабилизатор.
    eps = float(config.get("epsilon", 1e-6))

    x = ensure_vector(x0)

    # Eg2 — EMA квадратов градиента:
    #   E[g^2]_t
    Eg2 = np.zeros_like(x)

    # Edx2 — EMA квадратов обновления:
    #   E[(Δx)^2]_t
    Edx2 = np.zeros_like(x)

    trace = []

    for _ in range(steps):
        f, g = _fun_eval(fun, x)

        # Обновляем экспоненциальную оценку квадрата градиента.
        Eg2 = decay * Eg2 + (1.0 - decay) * (g * g)

        # Основная идея AdaDelta:
        # масштаб нового шага берётся не из внешнего learning rate,
        # а из отношения RMS прошлых обновлений к RMS текущих градиентов.
        #
        # Формула:
        #   Δx_t = - sqrt(E[Δx^2]_{t-1} + ε) / sqrt(E[g^2]_t + ε) * g_t
        dx = - np.sqrt(Edx2 + eps) / np.sqrt(Eg2 + eps) * g

        # Обновляем параметры.
        x = x + dx

        # Обновляем EMA квадратов обновлений.
        Edx2 = decay * Edx2 + (1.0 - decay) * (dx * dx)

        trace.append((x.copy(), f))

    return trace


def cg(fun, x0, config, state, steps):
    """Нелинейный сопряжённый градиент с простым backtracking line search."""
    # x — текущая точка.
    x = ensure_vector(x0)

    # Инициализируем значение и градиент.
    f, g = _fun_eval(fun, x)

    # Начальное направление — обычный антиградиент:
    #   d_0 = -g_0
    d = -g

    trace = []

    for _ in range(steps):
        # Начинаем line search с шага 1.
        step = 1.0

        # Константа Армихо.
        c1 = 1e-4

        # gd = <g, d> — производная вдоль направления d.
        # Для направления спуска обычно gd < 0.
        gd = np.dot(g, d)

        # Простой backtracking:
        # уменьшаем step, пока не выполнится условие Армихо:
        #
        #   f(x + α d) <= f(x) + c1 α <g, d>
        #
        # Это гарантирует "достаточное уменьшение" функции.
        for _ in range(20):
            xn = x + step * d
            fn, gn = _fun_eval(fun, xn)
            if fn <= f + c1 * step * gd:
                break
            step *= 0.5

        # Коэффициент сопряжённости β по формуле Поляка–Рибьера:
        #
        #   β = max(0, <g_n, g_n - g> / <g, g>)
        #
        # max(0, ·) нужен для рестарта:
        # если формула даёт отрицательное значение, возвращаемся к антиградиенту.
        beta = max(0.0, np.dot(gn, gn - g) / max(1e-12, np.dot(g, g)))

        # Переходим в новую точку.
        x, f, g = xn, fn, gn

        # Новое сопряжённое направление:
        #   d_n = -g_n + β d_{n-1}
        d = -g + beta * d

        trace.append((x.copy(), f))

    return trace


def idbd(fun, x0, config, state, steps):
    """Функция проекта; см. комментарии ниже по ходу тела."""
    # theta — скорость адаптации логарифма шага.
    # То есть это мета-learning rate для самих learning rates.
    theta = float(config.get("theta", 1e-3))

    # beta_i = log(alpha_i), где alpha_i — шаг по i-й координате.
    #
    # Храним именно beta, а не alpha напрямую, чтобы:
    #   alpha_i = exp(beta_i) > 0
    #
    # Так автоматически гарантируется положительность learning rate.
    beta = np.zeros_like(ensure_vector(x0)) + np.log(float(config.get("stepsize", 1e-2)))

    # h — вспомогательная трасса чувствительности,
    # которая оценивает, как изменение beta повлияет на будущие обновления.
    #
    # Это ключевая идея IDBD:
    # адаптируется не только x, но и сами индивидуальные шаги обучения.
    h = np.zeros_like(beta)

    x = ensure_vector(x0)
    trace = []

    for _ in range(steps):
        f, g = _fun_eval(fun, x)

        # Текущие покоординатные learning rates:
        #   alpha_i = exp(beta_i)
        alpha = np.exp(beta)

        # Основной шаг оптимизации:
        #   x_{t+1} = x_t - alpha_t ⊙ g_t
        #
        # Здесь ⊙ — покоординатное умножение.
        x = x - alpha * g

        # Обновление h.
        #
        # Интуитивно:
        # h хранит "след" того, как метапараметр beta влияет на x,
        # а через x — на последующие ошибки/градиенты.
        #
        # Формула:
        #   h <- h * max(0, 1 - alpha * g^2) - alpha * g
        #
        # В оригинальной идее IDBD это своего рода eligibility trace
        # для адаптации индивидуальных шагов.
        h = h * np.maximum(0.0, 1.0 - alpha * (g * g)) - alpha * g

        # Обновление beta:
        #   beta <- beta + theta * g * h
        #
        # Если произведение g_i * h_i положительно,
        # шаг по координате i увеличивается.
        # Если отрицательно — уменьшается.
        #
        # Так алгоритм учится сам подстраивать покоординатные learning rates.
        beta = beta + theta * g * h

        trace.append((x.copy(), f))

    return trace


# Реестр доступных алгоритмов.
# Это отображение:
#   строковое имя -> функция-реализация
ALGORITHMS = {
    "sgd": sgd,
    "sgd_annealing": sgd,
    "sgd_momentum": sgd,
    "sgd_nesterov": nesterov,
    "sgd_averaging": asgd,
    "rmsprop": rmsprop,
    "rprop": rprop,
    "adagrad": adagrad,
    "adadelta": adadelta,
    "cg": cg,
    "idbd": idbd,
}