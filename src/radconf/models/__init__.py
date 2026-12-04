"""Model factory mapping the plan's model ids to field modules."""
from __future__ import annotations

from .base import FieldModel, PlainField
from .dissipative import BoundedDriftLeak, DissipativeField
from .confined import StructuredField, ConfinedGradPlusRotation
from .lyapunov import LyapunovField
from .weighted import WeightedCertField
from .soft_penalties import SoftPenaltyField
from .radial_dominance import RadialDominanceField

MODEL_IDS = ["unc", "wd", "l0", "l1", "l2", "l3a", "l3b", "l3c", "l4", "lp",
             "lcol", "lcolf", "lcolfm"]
MODEL_ORDER = MODEL_IDS  # alias

MODEL_LABELS = {
    "unc": "Unconstrained",
    "wd": "Weight decay",
    "l0": "Level 0 (radial hinge)",
    "l1": "Level 1 (dissipativity)",
    "l2": "Level 2 (grad+rot)",
    "l3a": "Level 3a (bounded drift)",
    "l3b": "Level 3b (Lipschitz+leak)",
    "l3c": "Level 3c (confined+rot)",
    "l4": "Level 4 (learned Lyapunov)",
    "lp": "Learned metric (weighted+shifted)",
    "lcol": "Alt. penalties (inward+growth)",
    "lcolf": "Alt. penalties (full menu)",
    "lcolfm": "Alt. penalties (matched strength)",
}

HAS_PENALTY = {"l0", "l1", "l2", "l4", "lp", "lcol", "lcolf", "lcolfm"}


def build_model(model_id: str, n: int, mcfg: dict | None = None):
    """Return (model, flags). flags: weight_decay, adjoint, grad_in_forward, certified, has_penalty."""
    mcfg = dict(mcfg or {})
    hidden = mcfg.get("hidden", 64)
    depth = mcfg.get("depth", 2)
    act = mcfg.get("activation", "tanh")
    flags = {"weight_decay": 0.0, "adjoint": False}

    if model_id == "unc":
        m = PlainField(n, hidden, depth, act, "none")
    elif model_id == "wd":
        m = PlainField(n, hidden, depth, act, "none")
        flags["weight_decay"] = mcfg.get("weight_decay", 1e-2)
    elif model_id == "l0":
        m = PlainField(n, hidden, depth, act, "radial", alpha=0.0, beta=0.0)
    elif model_id == "l1":
        m = PlainField(n, hidden, depth, act, "radial",
                       alpha=mcfg.get("alpha", 0.1), beta=mcfg.get("beta", 0.0))
    elif model_id == "l2":
        m = StructuredField(n, hidden, depth, act,
                            rot_hidden=mcfg.get("rot_hidden", 64), alpha=mcfg.get("alpha", 0.1))
    elif model_id == "l3a":
        m = BoundedDriftLeak(n, hidden, depth, mcfg.get("activation", "tanh"),
                             b_init=mcfg.get("b_init", 2.0))
    elif model_id == "l3b":
        m = DissipativeField(n, hidden, depth, mcfg.get("activation", "relu"),
                             L=mcfg.get("L", 0.9), exact_sn=bool(mcfg.get("exact_sn", False)))
    elif model_id == "l3c":
        m = ConfinedGradPlusRotation(n, hidden_psi=mcfg.get("hidden_psi", 128),
                                     ell=mcfg.get("ell", 0.9), kappa=mcfg.get("kappa", 1.0),
                                     rot_hidden=mcfg.get("rot_hidden", 64),
                                     rot_scale=mcfg.get("rot_scale", 1.0))
    elif model_id == "l4":
        m = LyapunovField(n, hidden, depth, act, V_hidden=mcfg.get("V_hidden", 64),
                          eps=mcfg.get("eps", 0.1), c=mcfg.get("c", 0.5),
                          alpha=mcfg.get("alpha", 0.1))
    elif model_id == "lcol":
        # Weak inward-growth penalty: only inward (1e-2) + growth (1e-3) on.
        m = SoftPenaltyField(
            n, hidden, depth, act,
            w_inward=mcfg.get("w_inward", 1e-2), w_growth=mcfg.get("w_growth", 1e-3),
            w_convex=0.0, w_rotational=0.0, w_damping=0.0, w_forcing=0.0,
            alpha=mcfg.get("alpha", 1e-2), beta=mcfg.get("beta", 0.0),
            growth_c1=mcfg.get("growth_c1", 10.0), growth_c2=mcfg.get("growth_c2", 1.0),
            mask_radius=mcfg.get("mask_radius", 0.0))
    elif model_id == "lcolf":
        # Full six-term menu at the default weights/coefficients.
        m = SoftPenaltyField(
            n, hidden, depth, act,
            w_inward=mcfg.get("w_inward", 1e-2), w_growth=mcfg.get("w_growth", 1e-3),
            w_convex=mcfg.get("w_convex", 1e-2), w_rotational=mcfg.get("w_rotational", 1e-3),
            w_damping=mcfg.get("w_damping", 1e-2), w_forcing=mcfg.get("w_forcing", 1e-3),
            alpha=mcfg.get("alpha", 1e-2), beta=mcfg.get("beta", 0.0),
            growth_c1=mcfg.get("growth_c1", 10.0), growth_c2=mcfg.get("growth_c2", 1.0),
            damping_gamma=mcfg.get("damping_gamma", 1e-2),
            rotational_c1=mcfg.get("rotational_c1", 2.0),
            rotational_c2=mcfg.get("rotational_c2", 1.0),
            forcing_bound=mcfg.get("forcing_bound", 5.0),
            mask_radius=mcfg.get("mask_radius", 0.0))
    elif model_id == "lcolfm":
        # Matched-strength control: inward at our L1 strength (weight 1, alpha 0.1)
        # PLUS the extra terms at coefficients loose enough to actually fire, so a
        # null result means the extra terms truly add nothing over dissipativity.
        m = SoftPenaltyField(
            n, hidden, depth, act,
            w_inward=mcfg.get("w_inward", 1.0), w_growth=mcfg.get("w_growth", 0.1),
            w_convex=mcfg.get("w_convex", 1.0), w_rotational=mcfg.get("w_rotational", 0.1),
            w_damping=mcfg.get("w_damping", 0.0), w_forcing=mcfg.get("w_forcing", 0.1),
            alpha=mcfg.get("alpha", 0.1), beta=mcfg.get("beta", 0.0),
            growth_c1=mcfg.get("growth_c1", 2.0), growth_c2=mcfg.get("growth_c2", 0.5),
            rotational_c1=mcfg.get("rotational_c1", 1.0),
            rotational_c2=mcfg.get("rotational_c2", 0.5),
            forcing_bound=mcfg.get("forcing_bound", 2.0),
            mask_radius=mcfg.get("mask_radius", 0.0))
    elif model_id == "lp":
        m = WeightedCertField(n, hidden, depth, act,
                              alpha=mcfg.get("alpha", 0.01), beta=mcfg.get("beta", 0.0),
                              w_center=mcfg.get("w_center", 1e-3),
                              learn_center=mcfg.get("learn_center", True),
                              learn_metric=mcfg.get("learn_metric", True))
    elif model_id.startswith("rd"):
        # Radial-dominance penalty (the theorem's inequality). Constants are injected by
        # the trainer into mcfg["rd_K"] (oracle or data-driven); see radconf/radial_dominance.py.
        K = mcfg.get("rd_K") or {}
        m = RadialDominanceField(
            n, hidden, depth, act, x0=K.get("x0"), C=K.get("C", 0.1), D=K.get("D", 0.0),
            E=K.get("E", 0.0), p=K.get("p", 1.0), q=K.get("q", 2.0), R0=K.get("R0", 0.0),
            normalize=bool(mcfg.get("rd_normalize", False)), R_ref=float(mcfg.get("rd_R_ref", 1.0)),
            learn_center=bool(mcfg.get("rd_learn_center", False)),
            w_center=float(mcfg.get("rd_w_center", 0.05)))
    elif model_id.startswith("sabl"):
        # Simple-interpretation ABLATION: all six terms active by default at matched strength
        # (coefficients loose enough to fire); the config zeroes one term per leave-one-out
        # variant (e.g. sabl_no_growth sets w_growth: 0.0).
        m = SoftPenaltyField(
            n, hidden, depth, act,
            w_inward=mcfg.get("w_inward", 1.0), w_growth=mcfg.get("w_growth", 0.1),
            w_convex=mcfg.get("w_convex", 1.0), w_rotational=mcfg.get("w_rotational", 0.1),
            w_damping=mcfg.get("w_damping", 0.1), w_forcing=mcfg.get("w_forcing", 0.1),
            alpha=mcfg.get("alpha", 0.1), beta=mcfg.get("beta", 0.0),
            growth_c1=mcfg.get("growth_c1", 2.0), growth_c2=mcfg.get("growth_c2", 0.5),
            damping_gamma=mcfg.get("damping_gamma", 0.05),
            rotational_c1=mcfg.get("rotational_c1", 1.0), rotational_c2=mcfg.get("rotational_c2", 0.5),
            forcing_bound=mcfg.get("forcing_bound", 2.0), mask_radius=mcfg.get("mask_radius", 0.0))
    else:
        raise ValueError(f"unknown model id: {model_id}")

    flags["grad_in_forward"] = m.grad_in_forward
    flags["certified"] = m.certified
    flags["has_penalty"] = (model_id in HAS_PENALTY or model_id.startswith("sabl")
                            or model_id.startswith("rd"))
    return m, flags
