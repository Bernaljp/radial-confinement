import numpy as np
import torch
from radconf.integrators import integrate


class _Decay:
    grad_in_forward = False

    def __call__(self, x):
        return -x


def test_rk4_matches_exponential_decay():
    f = _Decay()
    y0 = torch.tensor([[1.0, 0.0]])
    t = torch.linspace(0, 2, 201)
    traj, _ = integrate(f, y0, t, method="rk4")
    xT = traj[-1, 0, 0].item()
    assert abs(xT - float(np.exp(-2))) < 1e-3
