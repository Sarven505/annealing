import argparse
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter


# целевая функция Растригина: много локальных минимумов, глобальный в (0, 0)
def rastrigin(p):
    x, y = p[0], p[1]
    return 20 + x**2 + y**2 - 10 * (np.cos(2 * np.pi * x) + np.cos(2 * np.pi * y))


# обычный спуск: берём случайный шаг и принимаем его только если стало лучше
def local_search(f, start, steps, step_size, rng, lim):
    p = np.array(start, float)
    fp = f(p)
    path = [p.copy()]
    for _ in range(steps):
        q = np.clip(p + rng.normal(0, step_size, 2), -lim, lim)
        fq = f(q)
        if fq < fp:
            p, fp = q, fq
        path.append(p.copy())
    return np.array(path)


# имитация отжига: худшее решение принимаем с вероятностью exp(-dF/T)
def anneal(f, start, steps, t0, alpha, step_size, rng, lim):
    p = np.array(start, float)
    fp = f(p)
    best, fbest = p.copy(), fp
    t = t0
    path, temps, accepted = [p.copy()], [t], 0
    for _ in range(steps):
        q = np.clip(p + rng.normal(0, step_size, 2), -lim, lim)
        fq = f(q)
        d = fq - fp
        if d < 0 or rng.random() < np.exp(-d / t):
            p, fp = q, fq
            accepted += 1
        if fp < fbest:
            best, fbest = p.copy(), fp
        t *= alpha  # геометрическое охлаждение
        path.append(p.copy())
        temps.append(t)
    return best, fbest, np.array(path), np.array(temps), accepted / steps


def make_parser():
    ap = argparse.ArgumentParser(
        description="Имитация отжига для функции Растригина в сравнении с обычным спуском")
    ap.add_argument("--steps", type=int, default=4000, help="число шагов (по умолчанию 4000)")
    ap.add_argument("--t0", type=float, default=10.0, help="начальная температура (10)")
    ap.add_argument("--alpha", type=float, default=0.998, help="коэффициент охлаждения, 0<a<1 (0.998)")
    ap.add_argument("--step", type=float, default=0.3, help="размер случайного шага (0.3)")
    ap.add_argument("--lim", type=float, default=5.12, help="граница области поиска (5.12)")
    ap.add_argument("--runs", type=int, default=100, help="число запусков для статистики (100)")
    ap.add_argument("--seed", type=int, default=1, help="начальное значение генератора (1)")
    ap.add_argument("--out", default="results", help="папка для графиков (results)")
    ap.add_argument("--gif", action="store_true", help="сделать images/animation.gif")
    return ap


def check(ap, a):
    if a.steps < 10:
        ap.error("steps должно быть не меньше 10")
    if a.t0 <= 0:
        ap.error("t0 должна быть больше 0")
    if not 0 < a.alpha < 1:
        ap.error("alpha должно быть в интервале (0, 1)")
    if a.step <= 0:
        ap.error("step должен быть больше 0")
    if a.lim <= 0:
        ap.error("lim должна быть больше 0")
    if a.runs < 1:
        ap.error("runs должно быть не меньше 1")


def contour(ax, lim):
    g = np.linspace(-lim, lim, 300)
    X, Y = np.meshgrid(g, g)
    ax.contourf(X, Y, rastrigin((X, Y)), 30, cmap="viridis")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")


def make_gif(path_sa, path_ls, temps, lim, fname):
    n = len(path_sa)
    frames = np.linspace(0, n - 1, 80).astype(int)
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(5.5, 7),
                                  gridspec_kw={"height_ratios": [4, 1]})
    contour(ax, lim)
    ax.set_title("Поиск минимума функции Растригина")
    l1, = ax.plot([], [], color="white", lw=0.8, alpha=0.8)
    l2, = ax.plot([], [], color="red", lw=0.8, alpha=0.8)
    p1, = ax.plot([], [], "wo", ms=7, label="отжиг")
    p2, = ax.plot([], [], "r^", ms=7, label="обычный спуск")
    ax.plot(0, 0, "k*", ms=12)
    ax.legend(loc="upper right", fontsize=8)
    txt = ax.text(0.02, 0.96, "", transform=ax.transAxes, color="white", va="top")
    ax2.semilogy(temps, color="gray")
    ax2.set_xlabel("шаг")
    ax2.set_ylabel("температура")
    cur, = ax2.plot([], [], "ro")
    fig.tight_layout()

    def upd(i):
        k = frames[i]
        l1.set_data(path_sa[:k + 1, 0], path_sa[:k + 1, 1])
        l2.set_data(path_ls[:k + 1, 0], path_ls[:k + 1, 1])
        p1.set_data([path_sa[k, 0]], [path_sa[k, 1]])
        p2.set_data([path_ls[k, 0]], [path_ls[k, 1]])
        txt.set_text(f"шаг {k}, T = {temps[k]:.3f}")
        cur.set_data([k], [temps[k]])
        return l1, l2, p1, p2, txt, cur

    ani = FuncAnimation(fig, upd, frames=len(frames))
    os.makedirs(os.path.dirname(fname), exist_ok=True)
    ani.save(fname, writer=PillowWriter(fps=12), dpi=60)
    plt.close(fig)


def main(argv=None):
    ap = make_parser()
    a = ap.parse_args(argv)
    check(ap, a)
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    start = rng.uniform(-a.lim, a.lim, 2)

    best, fbest, path_sa, temps, acc = anneal(
        rastrigin, start, a.steps, a.t0, a.alpha, a.step, rng, a.lim)
    path_ls = local_search(rastrigin, start, a.steps, a.step, rng, a.lim)
    f_ls = rastrigin(path_ls[-1])
    print(f"старт: ({start[0]:.2f}, {start[1]:.2f}), F = {rastrigin(start):.3f}")
    print(f"отжиг: лучшая точка ({best[0]:.3f}, {best[1]:.3f}), F = {fbest:.4f}")
    print(f"обычный спуск: точка ({path_ls[-1][0]:.3f}, {path_ls[-1][1]:.3f}), F = {f_ls:.4f}")
    print(f"доля принятых шагов в отжиге: {acc:.3f}")

    # статистика по многим запускам с разными стартами
    fs_sa, fs_ls = [], []
    for _ in range(a.runs):
        s = rng.uniform(-a.lim, a.lim, 2)
        fs_sa.append(anneal(rastrigin, s, a.steps, a.t0, a.alpha, a.step, rng, a.lim)[1])
        fs_ls.append(rastrigin(local_search(rastrigin, s, a.steps, a.step, rng, a.lim)[-1]))
    fs_sa, fs_ls = np.array(fs_sa), np.array(fs_ls)
    print(f"{a.runs} запусков, среднее F: отжиг {fs_sa.mean():.3f}, спуск {fs_ls.mean():.3f}")
    print(f"найден минимум (F < 0.1): отжиг {np.mean(fs_sa < 0.1) * 100:.0f}%, "
          f"спуск {np.mean(fs_ls < 0.1) * 100:.0f}%")

    # график 1: траектории на карте уровней
    fig, ax = plt.subplots(figsize=(6, 6))
    contour(ax, a.lim)
    ax.plot(path_sa[:, 0], path_sa[:, 1], color="white", lw=0.5, label="отжиг")
    ax.plot(path_ls[:, 0], path_ls[:, 1], color="red", lw=1, label="спуск")
    ax.plot(*start, "ko")
    ax.plot(0, 0, "k*", ms=12)
    ax.legend()
    ax.set_title("Траектории поиска")
    fig.savefig(os.path.join(a.out, "trajectory.png"), dpi=120)
    plt.close(fig)

    # график 2: значение функции по шагам
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([rastrigin(p) for p in path_sa], lw=0.6, label="отжиг")
    ax.plot([rastrigin(p) for p in path_ls], label="спуск")
    ax.set_xlabel("шаг")
    ax.set_ylabel("F")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.savefig(os.path.join(a.out, "value.png"), dpi=120)
    plt.close(fig)

    # график 3: температура
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(temps)
    ax.set_xlabel("шаг")
    ax.set_ylabel("T")
    ax.grid(alpha=0.3)
    fig.savefig(os.path.join(a.out, "temperature.png"), dpi=120)
    plt.close(fig)

    # график 4: гистограмма итоговых значений
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, max(fs_sa.max(), fs_ls.max()) + 1, 25)
    ax.hist(fs_ls, bins, alpha=0.6, label="спуск")
    ax.hist(fs_sa, bins, alpha=0.6, label="отжиг")
    ax.set_xlabel("итоговое F")
    ax.set_ylabel("число запусков")
    ax.legend()
    fig.savefig(os.path.join(a.out, "hist.png"), dpi=120)
    plt.close(fig)

    if a.gif:
        make_gif(path_sa, path_ls, temps, a.lim, os.path.join("images", "animation.gif"))
        print("анимация сохранена: images/animation.gif")


if __name__ == "__main__":
    main()
