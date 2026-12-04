import numpy as np
from radconf.systems import get_system, integrate_truth


def test_ground_truth_bounded():
    for name in ["S1", "S2", "S3", "S4", "S5"]:
        s = get_system(name)
        rng = np.random.default_rng(0)
        x0 = s.sample_ic("interp", 4, rng)
        t = np.arange(0, s.meta["T_long"], s.meta["dt"] * 2)
        X = integrate_truth(s, x0, t)
        assert np.isfinite(X).all(), f"{name} not finite"
        assert np.linalg.norm(X, axis=2).max() < 200, f"{name} unbounded"


def test_hopf_cycle_radius():
    s = get_system("S3")
    rng = np.random.default_rng(0)
    x0 = s.sample_ic("interp", 5, rng)
    t = np.arange(0, s.meta["T_long"], s.meta["dt"])
    X = integrate_truth(s, x0, t)
    tail = np.linalg.norm(X[:, int(0.7 * len(t)):], axis=2)
    assert abs(float(tail.mean()) - np.sqrt(0.5)) < 0.12
