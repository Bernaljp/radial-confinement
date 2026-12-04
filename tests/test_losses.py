import torch
from radconf.losses import radial_loss, sample_shell


def test_sample_shell_radii():
    x = sample_shell(2000, 3, 2.0, 5.0)
    r = x.norm(dim=1)
    assert r.min().item() >= 2.0 - 1e-3
    assert r.max().item() <= 5.0 + 1e-3


def test_radial_loss_sign():
    x = sample_shell(128, 2, 1.0, 2.0)
    outward = lambda z: z          # r = ||x||^2 > 0 -> penalized
    inward = lambda z: -z          # r = -||x||^2 < 0 -> not penalized
    assert radial_loss(outward, x, 0.0, 0.0).item() > 0
    assert radial_loss(inward, x, 0.0, 0.0).item() == 0.0
