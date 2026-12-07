import numpy as np
import pytest

import annealing as an


def test_rastrigin_minimum():
    # в нуле значение равно нулю, в других целых точках больше
    assert an.rastrigin(np.array([0.0, 0.0])) == pytest.approx(0.0, abs=1e-12)
    assert an.rastrigin(np.array([1.0, 1.0])) == pytest.approx(2.0)


def test_best_not_worse_than_start():
    rng = np.random.default_rng(0)
    start = np.array([3.0, -2.0])
    best, fbest, *_ = an.anneal(an.rastrigin, start, 500, 10, 0.99, 0.3, rng, 5.12)
    assert fbest <= an.rastrigin(start)
    assert an.rastrigin(best) == pytest.approx(fbest)


def test_temperature_geometric():
    rng = np.random.default_rng(0)
    _, _, _, temps, _ = an.anneal(an.rastrigin, [1, 1], 100, 10, 0.95, 0.3, rng, 5.12)
    assert temps[0] == 10
    assert temps[100] == pytest.approx(10 * 0.95**100)


def test_stays_in_bounds():
    rng = np.random.default_rng(2)
    _, _, path, _, _ = an.anneal(an.rastrigin, [5, 5], 300, 50, 0.99, 2.0, rng, 5.12)
    assert np.abs(path).max() <= 5.12


def test_local_search_never_worse():
    rng = np.random.default_rng(3)
    path = an.local_search(an.rastrigin, [2.5, 2.5], 300, 0.3, rng, 5.12)
    vals = [an.rastrigin(p) for p in path]
    assert all(b <= a + 1e-12 for a, b in zip(vals, vals[1:]))


def test_cold_annealing_is_greedy():
    # при очень малой температуре принимаются только улучшения
    rng = np.random.default_rng(4)
    _, _, path, _, _ = an.anneal(an.rastrigin, [2.5, 2.5], 300, 1e-9, 0.99, 0.3, rng, 5.12)
    vals = [an.rastrigin(p) for p in path]
    assert all(b <= a + 1e-12 for a, b in zip(vals, vals[1:]))


def test_same_seed_same_result():
    r1 = an.anneal(an.rastrigin, [1, 2], 200, 10, 0.99, 0.3, np.random.default_rng(5), 5.12)
    r2 = an.anneal(an.rastrigin, [1, 2], 200, 10, 0.99, 0.3, np.random.default_rng(5), 5.12)
    assert r1[1] == r2[1]


@pytest.mark.parametrize("arg", [["--alpha", "1.5"], ["--t0", "0"], ["--steps", "3"]])
def test_bad_params(arg):
    with pytest.raises(SystemExit):
        an.main(arg)
