"""Training loop for one (system, model, seed) run.

Loss = trajectory MSE (fixed-step RK4 rollout) + optional teacher/velocity supervision
+ lambda(step) * boundedness penalty on far-field shell samples. Penalty weight is warmed
up; gradients are clipped; NaN/inf losses are skipped and, if persistent, the run is marked
diverged-in-training.

The training regime is set by two knobs: `window` (single-step=2 vs multi-step rollout)
and the teacher term (velocity supervision on in-distribution states), so the whole
single/multi x none/clean/noisy factorial is expressible without touching the model.
"""
from __future__ import annotations
import hashlib
import os
from typing import Dict

import numpy as np
import torch

from .integrators import integrate
from .losses import sample_shell
from .metrics import compute_all_metrics
from .models import build_model
from .systems import get_system, generate_data
from .utils import set_seed, pick_device, save_json, timer
from .radial_dominance import oracle_diagnostics


def _t(x, device):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)


def adversarial_shell(model, x, steps: int = 5, lr: float = 0.3):
    """Move shell samples toward the WORST direction on their own sphere.

    The certificate needs sup_{||x||=r} x.f(x); a uniform sample estimates a mean.
    When the outward directions form a thin cone the mean is dominated by the inward
    bulk and the penalty never sees the violating set. A few steps of projected
    gradient ascent on r(x) = x^T f(x), constrained to the sphere, fix that.
    """
    R = x.norm(dim=1, keepdim=True)
    y = x.detach().clone().requires_grad_(True)
    for _ in range(steps):
        r = (y * model(y)).sum()
        g, = torch.autograd.grad(r, y)
        g = g - (g * y).sum(1, keepdim=True) * y / (R * R + 1e-12)   # project onto the sphere
        y = y + lr * R * g / (g.norm(dim=1, keepdim=True) + 1e-12)
        y = (R * y / (y.norm(dim=1, keepdim=True) + 1e-12)).detach().requires_grad_(True)
    return y.detach()


def teacher_loss_term(model, system, states, mode, noise, vel_rms, gen):
    """Velocity-supervision ("teacher") loss: MSE(f_theta(states), true velocity).

    `states` [M, n] are in-distribution training states. The true velocity target is
    computed under no_grad from the system field (same device/dtype, no numpy round-trip);
    model(states) stays OUTSIDE no_grad so gradients flow to f_theta. `mode` in
    {none, clean, noisy}; noisy adds Gaussian noise scaled by `vel_rms` (the per-run
    velocity RMS) drawn from `gen` for reproducibility.
    """
    if mode == "none":
        return states.new_zeros(())
    with torch.no_grad():
        v_true = system.f_torch(states)
        if mode == "noisy" and noise > 0:
            v_true = v_true + noise * vel_rms * torch.randn(
                v_true.shape, generator=gen, device=states.device, dtype=v_true.dtype)
    v_pred = model(states)
    return ((v_pred - v_true) ** 2).mean()


def _fit(model, flags, opt, system, X, t, tcfg, cfg, device, seed,
         pen_sampling="uniform", adv_steps=5, adv_lr=0.3, R_op=1.0, R_far=1.0, pen_sets=None,
         pgen=None, log=None):
    """The training loop (unchanged behaviour for every pre-existing model).

    `pen_sets`, when given, replaces the default far-shell penalty sample: it maps the
    current minibatch's training states [M, n] to a list of point sets, and the penalty is
    the sum of model.penalty over those sets (used by the radial-dominance models).
    Returns (diverged, last_loss, seconds).

    train.rng_streams = "separate" draws minibatches from their own generator (seeded from the
    run seed only), so every model with the same seed sees the same minibatch sequence whatever
    else consumes random numbers; penalty samples then come from `pgen`. The default ("shared",
    the global torch RNG for both) reproduces every earlier campaign bit for bit. `log`, when
    given, receives a hash of the first 20 minibatches.
    """
    n = system.n
    N, T = X.shape[0], X.shape[1]
    max_steps = int(tcfg.get("max_steps", 1500))
    bs = min(int(tcfg.get("batch_size", 64)), N)
    lam_max = float(cfg.get("lambda_max", tcfg.get("lambda_max", 1.0)))
    warm = float(tcfg.get("warmup_frac", 0.3))
    pen_bs = int(tcfg.get("penalty_batch", 256))
    grad_clip = float(tcfg.get("grad_clip", 1.0))
    nan_patience = int(tcfg.get("nan_patience", 20))

    diverged = False
    nan_count = 0
    last_loss = float("nan")
    # short-window (segment) training: stable gradients vs full-trajectory backprop
    window = min(int(tcfg.get("window", 15)), T)
    t_seg = (t[:window] - t[0]).contiguous()
    ar = torch.arange(window, device=device)
    smax = max(1, T - window)

    # teacher / velocity-supervision axis (none | clean | noisy)
    teacher_mode = str(cfg.get("teacher_mode", "none"))
    teacher_weight = float(cfg.get("teacher_weight", 1.0))
    teacher_noise = float(cfg.get("teacher_noise", 0.25))
    tgen = torch.Generator(device=device)
    tgen.manual_seed(int(seed) + 4242)
    bgen = None
    if str(tcfg.get("rng_streams", "shared")) == "separate":
        bgen = torch.Generator(device=device)
        bgen.manual_seed(int(seed) + 5151)
    mb_hash = hashlib.sha1() if log is not None else None
    vel_rms = 1.0
    if teacher_mode == "noisy":
        with torch.no_grad():
            s_all = X.reshape(-1, n)
            sel = torch.randint(0, s_all.shape[0], (min(2048, s_all.shape[0]),), device=device,
                                generator=bgen)
            v0 = system.f_torch(s_all[sel])
            vel_rms = float(v0.pow(2).mean().sqrt().clamp_min(1e-8))

    model.train()
    with timer() as tm:
        for step in range(max_steps):
            ii = torch.randint(0, N, (bs,), device=device, generator=bgen)
            ss = torch.randint(0, smax, (bs,), device=device, generator=bgen)
            if mb_hash is not None and step < 20:
                mb_hash.update(ii.cpu().numpy().tobytes())
                mb_hash.update(ss.cpu().numpy().tobytes())
            seg_idx = ss[:, None] + ar[None, :]                      # [bs, window]
            target = torch.gather(X[ii], 1, seg_idx[:, :, None].expand(-1, -1, n))  # [bs,window,n]
            y0 = target[:, 0]
            traj, _ = integrate(model, y0, t_seg, method="rk4", adjoint=flags["adjoint"])
            pred = traj.transpose(0, 1)  # [bs, window, n]
            data_loss = ((pred - target) ** 2).mean()

            loss = data_loss
            if teacher_mode != "none" and teacher_weight > 0:
                t_loss = teacher_loss_term(model, system, target.reshape(-1, n),
                                           teacher_mode, teacher_noise, vel_rms, tgen)
                loss = loss + teacher_weight * t_loss

            lam = lam_max * min(1.0, step / max(1, int(warm * max_steps)))
            if flags["has_penalty"] and lam > 0:
                if pen_sets is None:
                    xpen = sample_shell(pen_bs, n, 0.3 * R_op, R_far, device=device, generator=pgen)
                    if pen_sampling == "adversarial":
                        half = xpen.shape[0] // 2
                        xpen = torch.cat([xpen[:half],
                                          adversarial_shell(model, xpen[half:], adv_steps, adv_lr)], 0)
                    loss = loss + lam * model.penalty(xpen)
                else:
                    for xpen in pen_sets(target.reshape(-1, n).detach()):
                        loss = loss + lam * model.penalty(xpen)

            if not torch.isfinite(loss):
                nan_count += 1
                if nan_count >= nan_patience:
                    diverged = True
                    break
                continue
            nan_count = 0
            last_loss = float(loss.detach().cpu())

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
    if mb_hash is not None:
        log["mb_hash"] = mb_hash.hexdigest()[:16]
    return diverged, last_loss, tm["seconds"]


def _rd_constants(model_id, mcfg, system, data):
    """Fill mcfg with the radial-dominance constants (oracle or data-driven)."""
    from .radial_dominance import oracle_constants, data_constants, bound_radius
    kind = str(mcfg.get("rd_constants", "data"))
    if kind == "oracle":
        K = oracle_constants(system.name)
        if K is None:
            raise ValueError(f"{model_id}: no analytic radial-dominance constants for {system.name}")
        mcfg["rd_R_ref"] = float(system.meta["R_op"])
        # sample out to where the inequality binds (Lorenz: R* = 101 > R_far_hi = 80)
        mcfg["rd_shell"] = [0.3 * system.meta["R_op"],
                            max(float(system.meta["R_far_hi"]), 2.0 * bound_radius(K))]
    else:
        K = data_constants(data["train"]["X"], float(data["dt"]),
                           c_frac=float(mcfg.get("rd_c_frac", 0.1)),
                           kappa=float(mcfg.get("rd_kappa", 1.5)))
        lo, hi = mcfg.get("rd_shell_frac", [0.5, 3.0])
        mcfg["rd_R_ref"] = float(K["R_data"])
        mcfg["rd_shell"] = [float(lo) * K["R_data"], float(hi) * K["R_data"]]
    mcfg["rd_K"] = K
    return K


def _rd_penalty_sets(model, model_id, mcfg, system, data, cfg, tcfg, flags, device, seed, X, t,
                     pgen=None):
    """Where the radial-dominance inequality is enforced during training.

    rd_where = train        : on the minibatch's training states (direct protocol)
             = shell        : on fresh samples around the centre at radii rd_shell (the fix)
             = frozen       : frozen protocol: training states for every system,
                              PLUS, for Lorenz, a fixed pool of states reached by a matched
                              vanilla model rolled out from the training initial conditions
                              (activated only if that rollout violates the inequality).
    """
    from .metrics import rollout, BLOWUP
    from .radial_dominance import residual_torch
    n = system.n
    where = str(mcfg.get("rd_where", "shell"))
    pen_bs = int(tcfg.get("penalty_batch", 256))
    info = {"rd_where": where, "rd_constants": mcfg.get("rd_constants", "data"),
            "rd_normalize": bool(mcfg.get("rd_normalize", False)),
            "rd_learn_center": bool(mcfg.get("rd_learn_center", False)),
            "rd_K": {k: v for k, v in mcfg["rd_K"].items() if k != "x0"},
            "rd_center": [float(v) for v in mcfg["rd_K"]["x0"]][:8]}

    if where == "train":
        return (lambda xb: [xb]), info
    if where == "shell":
        lo, hi = mcfg["rd_shell"]
        info["rd_shell"] = [lo, hi]
        return (lambda xb: [model.center().detach()
                            + sample_shell(pen_bs, n, lo, hi, device=device, generator=pgen)]), info
    if where != "frozen":
        raise ValueError(f"unknown rd_where={where}")

    pool = None
    if system.name == "S5":
        # matched vanilla model: same seed -> same initial weights as the RD model's MLP
        vcfg = {k: mcfg[k] for k in ("hidden", "depth", "activation") if k in mcfg}
        set_seed(seed)
        vmodel, vflags = build_model("unc", n, vcfg)
        vmodel.to(device)
        vopt = torch.optim.Adam(vmodel.parameters(), lr=tcfg.get("lr", 1e-3))
        _fit(vmodel, vflags, vopt, system, X, t, tcfg, cfg, device, seed)
        vmodel.eval()
        dt = system.meta["dt"]
        t_ext = np.arange(0, system.meta["T_ext"] + 1e-9, dt)
        tr, _ = rollout(vmodel, data["train"]["x0"], t_ext, device)
        tr = tr[:, t_ext > system.meta["T_train"] + 1e-9].reshape(-1, n)
        ok = np.isfinite(tr).all(1) & (np.linalg.norm(tr, axis=1) < BLOWUP)
        cand = torch.as_tensor(tr[ok], dtype=torch.float32, device=device)
        K = mcfg["rd_K"]
        with torch.no_grad():
            c = torch.as_tensor(K["x0"], dtype=torch.float32, device=device)
            res, outside = residual_torch(cand - c, vmodel(cand), K, normalize=False)
            vmax = float(torch.relu(res[outside]).max()) if outside.any() else 0.0
        info["rd_pool_candidates"] = int(cand.shape[0])
        info["rd_pool_vanilla_violation_max"] = vmax
        info["rd_pool_activated"] = bool(vmax > 1e-5 and cand.shape[0] > 0)
        if info["rd_pool_activated"]:
            pool = cand
        del vmodel, vopt
        set_seed(seed)  # the RD training loop starts from the same RNG state as a plain run

    if pool is None:
        return (lambda xb: [xb]), info

    def sets(xb):
        idx = torch.randint(0, pool.shape[0], (pen_bs,), device=device, generator=pgen)
        return [xb, pool[idx]]
    return sets, info


def train_one_run(system_name: str, model_id: str, seed: int, cfg: dict, out_dir: str) -> Dict:
    set_seed(seed)
    device = pick_device(cfg.get("device", "auto"))
    system = get_system(system_name)
    n = system.n
    rng = np.random.default_rng(seed + 777)

    # ---- data ----
    data = generate_data(system, cfg.get("data", {}), seed=seed)
    sigma = float(cfg.get("noise_sigma", 0.0))
    if sigma > 0:
        scale = float(np.sqrt(np.mean(data["train"]["X"] ** 2)))
        data["train"]["X"] = data["train"]["X"] + sigma * scale * rng.standard_normal(data["train"]["X"].shape)
    frac = float(cfg.get("data_fraction", 1.0))
    if frac < 1.0:
        k = max(4, int(len(data["train"]["x0"]) * frac))
        sel = rng.choice(len(data["train"]["x0"]), size=k, replace=False)
        data["train"]["x0"] = data["train"]["x0"][sel]
        data["train"]["X"] = data["train"]["X"][sel]

    # ---- model ----
    mcfg = dict(cfg.get("models", {}).get(model_id, {}))
    # `mask_frac` expresses the penalty's inner cutoff as a multiple of the operating
    # radius, so that the same config is meaningful across systems of different scale.
    if "mask_frac" in mcfg:
        mcfg["mask_radius"] = float(mcfg["mask_frac"]) * float(system.meta["R_op"])
    pen_sampling = str(mcfg.get("pen_sampling", cfg.get("pen_sampling", "uniform")))
    adv_steps = int(mcfg.get("adv_steps", cfg.get("adv_steps", 5)))
    adv_lr = float(mcfg.get("adv_lr", cfg.get("adv_lr", 0.3)))
    if model_id.startswith("rd"):
        _rd_constants(model_id, mcfg, system, data)
    model, flags = build_model(model_id, n, mcfg)
    if flags["grad_in_forward"] and device.type == "mps":
        device = torch.device("cpu")
    model.to(device)
    init_hash = hashlib.sha1()
    for v in (model.net if hasattr(model, "net") else model).state_dict().values():
        init_hash.update(v.detach().cpu().numpy().tobytes())
    init_hash = init_hash.hexdigest()[:16]

    # ---- optimizer ----
    tcfg = cfg.get("train", {})
    lr = tcfg.get("lr", 1e-3)
    wd = flags["weight_decay"]
    if wd > 0:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=lr)

    X = _t(data["train"]["X"], device)   # [N, T, n]
    t = _t(data["t_train"], device)
    N, T = X.shape[0], X.shape[1]
    R_op = system.meta["R_op"]
    R_far = float(cfg.get("R_far_penalty", system.meta["R_far_hi"]))

    # ---- radial-dominance penalty placement ----
    rd_info = {}
    pen_sets = None
    streams = str(tcfg.get("rng_streams", "shared"))
    pgen = None
    if streams == "separate":
        pgen = torch.Generator(device=device)
        pgen.manual_seed(int(seed) + 6161)
    if model_id.startswith("rd"):
        pen_sets, rd_info = _rd_penalty_sets(model, model_id, mcfg, system, data, cfg, tcfg,
                                            flags, device, seed, X, t, pgen=pgen)

    fit_log = {}
    diverged, last_loss, train_seconds = _fit(
        model, flags, opt, system, X, t, tcfg, cfg, device, seed,
        pen_sampling, adv_steps, adv_lr, R_op, R_far, pen_sets, pgen=pgen, log=fit_log)

    # ---- evaluation ----
    metrics, art = compute_all_metrics(model, flags, system, data, cfg, device)
    metrics.update(oracle_diagnostics(model, system, device))
    metrics["train_seconds"] = float(train_seconds)
    metrics["diverged_in_training"] = bool(diverged)
    metrics["final_data_loss"] = last_loss
    metrics["device"] = str(device)
    metrics["rng_streams"] = streams
    metrics["mb_hash"] = fit_log.get("mb_hash")
    metrics["init_hash"] = init_hash
    if model_id.startswith("rd") and getattr(model, "learn_center", False):
        rd_info["rd_center_final"] = [float(v) for v in model.center().detach().cpu()][:8]

    cfgrec = {k: cfg[k] for k in ("lambda_max", "noise_sigma", "data_fraction", "R_far_penalty") if k in cfg}
    cfgrec["pen_sampling"] = pen_sampling
    cfgrec["mask_radius"] = float(mcfg.get("mask_radius", 0.0))
    cfgrec["window"] = int(min(int(tcfg.get("window", 15)), int(X.shape[1])))
    cfgrec["n_train"] = int(N)  # actual number of training trajectories used
    cfgrec["hidden"] = int(mcfg.get("hidden", mcfg.get("hidden_psi", 64)))
    cfgrec["teacher_mode"] = str(cfg.get("teacher_mode", "none"))
    cfgrec["teacher_weight"] = float(cfg.get("teacher_weight", 1.0))
    cfgrec["teacher_noise"] = float(cfg.get("teacher_noise", 0.25))
    if rd_info:
        cfgrec["rd"] = rd_info
    record = {
        "system": system_name, "model": model_id, "seed": int(seed),
        "regime": cfg.get("regime", "core"),
        "config": cfgrec,
        "metrics": metrics,
    }
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        save_json(os.path.join(out_dir, "metrics.json"), record)
        np.savez_compressed(os.path.join(out_dir, "rollouts.npz"),
                            **{k: np.asarray(v) for k, v in art.items()})
    return record
