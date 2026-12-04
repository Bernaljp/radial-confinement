"""Checks for the radial-dominance (revised theorem) penalty."""
import numpy as np
import torch

from radconf.losses import sample_shell
from radconf.models import build_model
from radconf.radial_dominance import oracle_constants, data_constants, residual_torch
from radconf.systems import get_system, generate_data


def test_oracle_constants_hold_for_true_systems():
    # the analytic inequality must hold for the TRUE field (up to round-off)
    for name in ["S1", "S3", "S4", "S5", "S7"]:
        sysm = get_system(name)
        K = oracle_constants(name)
        torch.manual_seed(0)
        y = sample_shell(4000, sysm.n, 0.01, 3 * sysm.meta["R_far_hi"]).double()
        x = torch.as_tensor(K["x0"], dtype=torch.float64) + y
        res, _ = residual_torch(y, sysm.f_torch(x), K)
        scale = 1.0 + y.norm(dim=1).pow(K["q"])
        assert (res / scale).max().item() < 1e-9, name


def test_van_der_pol_has_no_oracle():
    assert oracle_constants("S2") is None


def test_data_constants_bind_beyond_kappa_radius():
    d = generate_data(get_system("S3"), {"n_train": 20, "n_val": 2, "n_interp": 2, "n_extrap": 2}, seed=0)
    K = data_constants(d["train"]["X"], d["dt"], c_frac=0.1, kappa=1.5)
    assert K["C"] > 0 and K["D"] > 0 and K["q"] == 2.0 and K["p"] == 1.0
    r_star = K["D"] / K["C"]
    assert np.isclose(r_star, 1.5 * K["R_data"])


def test_matched_initialisation_with_plain_field():
    K = oracle_constants("S3")
    torch.manual_seed(3)
    unc, _ = build_model("unc", 2, {"hidden": 16})
    torch.manual_seed(3)
    rd, flags = build_model("rdo", 2, {"hidden": 16, "rd_K": K})
    assert flags["has_penalty"]
    for a, b in zip(unc.net.parameters(), rd.net.parameters()):
        assert torch.equal(a, b)


def test_penalty_zero_for_inward_field_and_positive_for_outward():
    K = dict(x0=[0.0, 0.0, 5.0], C=0.1, D=0.0, E=0.0, p=1.0, q=2.0, R0=0.0)
    m, _ = build_model("rdf_lc", 3, {"hidden": 8, "rd_K": K, "rd_normalize": True,
                                     "rd_learn_center": True, "rd_R_ref": 2.0})
    c = torch.tensor([0.0, 0.0, 5.0])
    x = c + sample_shell(128, 3, 1.0, 4.0)
    m.forward = lambda z: -(z - c)
    assert m.penalty(x).item() < 1e-8
    m.forward = lambda z: (z - c)
    assert m.penalty(x).item() > 0.5
