"""Learned and true Lorenz fields on a plane (for Fig. 2B).

A plane is a center c and two orthonormal in-plane directions e1, e2; a state is c + s1 e1 + s2 e2. Presets:
  xz, xy, yz  coordinate planes through the point with the given offset along the third axis (as before);
  wing+ , wing-  the planes the trajectories move in: through the nonzero fixed points
              C+- = (+-sqrt(beta (rho - 1)), +-sqrt(beta (rho - 1)), rho - 1), spanned by the real and imaginary parts
              of the complex eigenvector of the true Jacobian there (known parameters sigma, rho, beta). The wing- frame
              is the mirror image S e1, S e2 of the wing+ frame, S = diag(-1, -1, 1), the symmetry of the system, so the
              true field has the same in-plane components in both planes.
On a 161 x 161 grid of (s1, s2) it stores: the true field F; for each group (vanilla: 60 models; RD data-derived width
64: 30; width 256: 30) the average field over the group's models (vector mean), the mean over models of ||f - F||
(3-d error of the individual models) and ||mean f - F||; the frame (c, e1, e2, normal); and the training states (seed
of the median pair) within 2 of the plane, in plane coordinates.
Models: the 120 retrained Lorenz models in RADCONF_FIGURES/fig2/models (capture_models.py; ReLU, float32, as in the
campaign). Output: RADCONF_FIGURES/fig2/slice_<preset>.npz.

Usage: python reproducibility/figures/field_slices.py wing+ -20 22 -14 28   -> slice_wing+.npz (Fig. 2B uses wing+ and
       wing-, with these ranges)
       python reproducibility/figures/field_slices.py xz 0 -22 22 2 46     -> slice_xz_0.npz
       (preset, [offset for coordinate planes], s1 min/max, s2 min/max)
"""
import glob
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_models as AM  # noqa: E402

torch.set_num_threads(8)
SIG, RHO, BET = 10.0, 28.0, 8.0 / 3.0
AXES = {"xz": (0, 2, 1), "xy": (0, 1, 2), "yz": (1, 2, 0)}      # horizontal, vertical, normal coordinate


def wing_frame(sign):
    q = np.sqrt(BET * (RHO - 1))
    Cp = np.array([q, q, RHO - 1])
    x, y, z = Cp
    J = np.array([[-SIG, SIG, 0], [RHO - z, -1, -x], [y, x, -BET]])
    w, V = np.linalg.eig(J)
    v = V[:, np.argmax(np.abs(w.imag))]
    e1 = v.real / np.linalg.norm(v.real)
    e2 = v.imag - (v.imag @ e1) * e1
    e2 /= np.linalg.norm(e2)
    if sign < 0:
        S = np.diag([-1.0, -1.0, 1.0])
        return S @ Cp, S @ e1, S @ e2, w
    return Cp, e1, e2, w


def frame(preset, off=0.0):
    if preset in AXES:
        ih, iv, inn = AXES[preset]
        c = np.zeros(3); c[inn] = off
        e1 = np.eye(3)[ih]; e2 = np.eye(3)[iv]
        return c, e1, e2, None
    return wing_frame(+1 if preset == "wing+" else -1)


def main(preset, off, h0, h1, v0, v1, n=161):
    c, e1, e2, eig = frame(preset, off)
    nrm = np.cross(e1, e2)
    hs, vs = np.linspace(h0, h1, n), np.linspace(v0, v1, n)
    H, V = np.meshgrid(hs, vs)
    P = c + H.ravel()[:, None] * e1 + V.ravel()[:, None] * e2
    Ft = AM.f_true(P)
    groups = {"unc": [], "rdf64": [], "rdf256": []}
    trainX = None
    for p in sorted(glob.glob(os.path.join(AM.FIG2, "models", "S5__*.pt"))):
        pt = torch.load(p, weights_only=False)
        net = AM.build(pt).float()
        with torch.no_grad():
            f = net(torch.as_tensor(P, dtype=torch.float32)).double().numpy()
        g = "unc" if pt["model_id"] == "unc" else f"rdf{pt['width']}"
        groups[g].append(f)
        if trainX is None and pt["seed"] == 3:
            trainX = pt["train_X"].reshape(-1, 3)
    out = dict(preset=preset, off=off, hs=hs, vs=vs, center=c, e1=e1, e2=e2, normal=nrm, F=Ft.reshape(n, n, 3))
    if eig is not None:
        out["eig"] = eig
    for g, L in groups.items():
        A = np.array(L)                                            # [models, n*n, 3]
        mean = A.mean(0)
        out[f"{g}_mean"] = mean.reshape(n, n, 3)
        out[f"{g}_err_models"] = np.linalg.norm(A - Ft[None], axis=2).mean(0).reshape(n, n)
        out[f"{g}_err_of_mean"] = np.linalg.norm(mean - Ft, axis=1).reshape(n, n)
        out[f"{g}_n"] = len(L)
    Y = trainX - c
    near = np.abs(Y @ nrm) < 2.0
    out["train_near"] = np.stack([Y[near] @ e1, Y[near] @ e2], 1)
    out["train_near_frac"] = float(near.mean())
    os.makedirs(AM.FIG2, exist_ok=True)
    name = f"slice_{preset}_{off:g}.npz" if preset in AXES else f"slice_{preset}.npz"
    np.savez_compressed(os.path.join(AM.FIG2, name), **out)
    print(preset, off, "train states within 2 of the plane:", int(near.sum()), "of", len(trainX))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] in AXES:
        main(a[0], float(a[1]), *map(float, a[2:6]))
    else:
        main(a[0], 0.0, *map(float, a[1:5]))
