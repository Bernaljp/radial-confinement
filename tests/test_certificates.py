import torch
from radconf.models import build_model
from radconf.losses import sample_shell


def _check_inward(model_id):
    torch.manual_seed(0)
    m, flags = build_model(model_id, 2, {})
    m.eval()
    rho = m.absorbing_radius()
    assert rho is not None and 0 < rho < 1e3, f"{model_id} rho={rho}"
    x = sample_shell(600, 2, rho * 1.5, rho * 4.0)
    if m.grad_in_forward:
        f = m(x)
    else:
        with torch.no_grad():
            f = m(x)
    r = (x * f).sum(1)
    assert (r < 1e-4).all(), f"{model_id}: field not inward beyond rho, max r={r.max().item()}"


def test_cert_l3a():
    _check_inward("l3a")


def test_cert_l3b():
    _check_inward("l3b")


def test_cert_l3c():
    _check_inward("l3c")
