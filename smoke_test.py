from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import cmhn


def check_2d() -> None:
    model = cmhn.CMHN2D(use_bf=True, use_c0=True, symmetric_bc=False)
    checkpoint = ROOT / "results/validation/checkpoints/2d_CMHN_seed0.pt"
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    tau = torch.linspace(0.0, 4.0, 33)
    with torch.no_grad():
        survival, density = model.forward_with_density(
            tau,
            torch.full_like(tau, 0.8),
            torch.full_like(tau, -0.6),
            torch.full_like(tau, 0.75),
            torch.full_like(tau, 0.35),
        )
    assert torch.isfinite(survival).all() and torch.isfinite(density).all()
    assert torch.all(density >= 0.0)
    assert torch.all(survival[1:] <= survival[:-1] + 1e-6)
    assert abs(float(survival[0]) - 1.0) < 1e-6


def check_3d() -> None:
    model = cmhn.CMHN3D(use_bf=True, symmetric_bc=False)
    checkpoint = ROOT / "results/validation/checkpoints/3d_CMHN-3D_seed0.pt"
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    tau = torch.linspace(0.0, 4.0, 33)
    with torch.no_grad():
        survival, density = model.forward_with_density(
            tau,
            torch.full_like(tau, 0.8),
            torch.full_like(tau, 0.2),
            torch.full_like(tau, 0.3),
            torch.full_like(tau, 1.5),
            torch.full_like(tau, 1.2),
            torch.full_like(tau, 0.4),
            torch.full_like(tau, 0.5),
        )
    assert torch.isfinite(survival).all() and torch.isfinite(density).all()
    assert torch.all(density >= 0.0)
    assert torch.all(survival[1:] <= survival[:-1] + 1e-6)
    assert abs(float(survival[0]) - 1.0) < 1e-6


def check_results() -> None:
    curves = np.load(ROOT / "figure_data/curves.npz")
    assert np.isfinite(curves["pde_dens"]).all()
    assert np.isfinite(curves["cm_bdy"]).all()
    nearwall = np.load(ROOT / "results/nearwall/fig3_curves.npz")
    assert np.isfinite(nearwall["mc_0p025"]).all()
    assert np.isfinite(nearwall["cmhn_0p025"]).all()


if __name__ == "__main__":
    check_results()
    check_2d()
    check_3d()
    print("PASS: archived arrays and 2D/3D checkpoints verified.")
