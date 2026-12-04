"""Unit tests for the teacher / velocity-supervision loss term (train.teacher_loss_term)."""
import numpy as np
import torch

from radconf.train import teacher_loss_term
from radconf.models import build_model
from radconf.systems import get_system


def _states(system, k=256):
    rng = np.random.default_rng(0)
    x = system.sample_ic("interp", k, rng)
    return torch.as_tensor(x, dtype=torch.float32)


def _gen(seed=0):
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def test_teacher_zero_when_model_matches_true_field():
    sys = get_system("S3")
    states = _states(sys)
    true_model = lambda z: sys.f_torch(z)  # exactly the ground-truth field
    val = teacher_loss_term(true_model, sys, states, "clean", 0.0, 1.0, _gen())
    assert float(val) < 1e-10


def test_teacher_none_mode_is_exactly_zero():
    sys = get_system("S3")
    states = _states(sys)
    model, _ = build_model("unc", sys.n, {"hidden": 16})
    val = teacher_loss_term(model, sys, states, "none", 0.0, 1.0, _gen())
    assert float(val) == 0.0


def test_teacher_positive_for_untrained_model():
    sys = get_system("S3")
    states = _states(sys)
    model, _ = build_model("unc", sys.n, {"hidden": 16})
    val = teacher_loss_term(model, sys, states, "clean", 0.0, 1.0, _gen())
    assert float(val.detach()) > 0.0


def test_teacher_gradient_flows_to_model():
    sys = get_system("S3")
    states = _states(sys)
    model, _ = build_model("unc", sys.n, {"hidden": 16})
    val = teacher_loss_term(model, sys, states, "clean", 0.0, 1.0, _gen())
    val.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert any(g.abs().sum().item() > 0 for g in grads)


def test_noisy_teacher_at_least_clean_in_expectation():
    sys = get_system("S3")
    states = _states(sys)
    true_model = lambda z: sys.f_torch(z)
    clean = float(teacher_loss_term(true_model, sys, states, "clean", 0.0, 1.0, _gen()))
    noisy = np.mean([
        float(teacher_loss_term(true_model, sys, states, "noisy", 0.5, 1.0, _gen(s)))
        for s in range(6)
    ])
    assert clean < 1e-10
    assert noisy > 0.0
    assert noisy >= clean
