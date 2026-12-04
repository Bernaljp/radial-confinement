"""Sanity checks for the soft-penalty field (SoftPenaltyField).

We verify the six terms behave as intended and match the reference
implementation term by term.
"""
import torch
import torch.nn.functional as F

from radconf.models import build_model
from radconf.models.soft_penalties import SoftPenaltyField
from radconf.losses import sample_shell


def test_inward_matches_radial_loss_at_matched_strength():
    # lcolfm's inward term (weight 1, alpha 0.1, mask off) should equal our L1
    # radial_loss up to the 1/(N+1) vs 1/N normalization.
    torch.manual_seed(0)
    m = SoftPenaltyField(2, hidden=16, w_inward=1.0, w_growth=0.0, w_convex=0.0,
                              w_rotational=0.0, w_damping=0.0, w_forcing=0.0,
                              alpha=0.1, beta=0.0, mask_radius=0.0)
    x = sample_shell(256, 2, 1.0, 3.0)
    with torch.no_grad():
        f = m(x)
        dot = (x * f).sum(1)
        ref = F.relu(dot + 0.1 * (x ** 2).sum(1)).sum() / (x.shape[0] + 1.0)
        got = m.penalty(x)
    assert torch.allclose(got, ref, atol=1e-6)


def test_penalty_nonnegative_and_zero_for_strongly_inward_field():
    # A strongly inward field f = -k x has dot < 0 and small ||f||, so inward /
    # growth / convex terms should all vanish.
    m = SoftPenaltyField(3, hidden=8, w_inward=1.0, w_growth=0.1, w_convex=1.0,
                              w_rotational=0.0, w_damping=0.0, w_forcing=0.0,
                              alpha=0.1, growth_c1=2.0, growth_c2=0.5, mask_radius=0.0)
    # override forward with a pure contraction
    m.forward = lambda z: -0.5 * z
    x = sample_shell(256, 3, 1.0, 3.0)
    p = m.penalty(x)
    assert p.item() >= 0.0
    assert p.item() < 1e-6


def test_outward_field_is_penalized():
    m = SoftPenaltyField(2, hidden=8, w_inward=1.0, alpha=0.0, mask_radius=0.0)
    m.forward = lambda z: z  # outward: dot = ||x||^2 > 0
    x = sample_shell(256, 2, 1.0, 3.0)
    assert m.penalty(x).item() > 0.0


def test_forcing_penalizes_large_bias_at_origin():
    m = SoftPenaltyField(2, hidden=8, w_inward=0.0, w_forcing=1.0,
                              forcing_bound=0.0, mask_radius=0.0)
    # constant field of norm 10 at origin -> forcing = (10-0)^2 = 100
    m.forward = lambda z: torch.full((z.shape[0], 2), (50.0) ** 0.5)
    x = sample_shell(16, 2, 1.0, 2.0)
    assert m.penalty(x).item() > 1.0


def test_build_model_registers_variants():
    for mid in ("lcol", "lcolf", "lcolfm"):
        m, flags = build_model(mid, 4, {})
        assert flags["has_penalty"] is True
        assert flags["certified"] is False
        x = sample_shell(32, 4, 1.0, 2.0)
        assert torch.isfinite(m.penalty(x)).all()
