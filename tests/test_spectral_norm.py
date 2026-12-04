import torch
from radconf.models.mlp import SpectralNormMLP, SmoothScalarNet


def _lip_estimate(net, n, trials=4000, eps=0.02):
    x = torch.randn(trials, n)
    y = x + eps * torch.randn(trials, n)
    with torch.no_grad():
        num = (net(x) - net(y)).norm(dim=1)
    den = (x - y).norm(dim=1) + 1e-9
    return (num / den).max().item()


def test_spectralnorm_lip_bound():
    torch.manual_seed(0)
    net = SpectralNormMLP(2, 2, hidden=32, depth=2, activation="relu", target_lip=0.9)
    assert _lip_estimate(net, 2) <= 0.9 * 1.1


def test_smooth_grad_lipschitz():
    torch.manual_seed(0)
    psi = SmoothScalarNet(2, hidden=64, ell=0.9)
    x = torch.randn(600, 2, requires_grad=True)
    g = torch.autograd.grad(psi(x).sum(), x)[0].detach()
    x2 = (x.detach() + 0.02 * torch.randn(600, 2)).requires_grad_(True)
    g2 = torch.autograd.grad(psi(x2).sum(), x2)[0].detach()
    lip = ((g - g2).norm(dim=1) / ((x.detach() - x2.detach()).norm(dim=1) + 1e-9)).max().item()
    assert lip <= 0.9 * 1.3
