from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


EPS = 1e-9
EF_IS_GPA = True

# Concrete in compression: EN 1992-1-1:2023, 5.1.6(3), Formulae (5.6) to (5.10), with the mean
# strength f_cm taken as the cylinder strength f_c of the beam, as in the training code.
K_E = 9500.0  # Formula (5.1), E_cm = k_E f_cm^(1/3) MPa, quartzite aggregate
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(32)
GL_U = 0.5 * (_GL_NODES + 1.0)  # quadrature points on [0, 1]
GL_W = 0.5 * _GL_WEIGHTS


def eps_cu_of(fc: torch.Tensor) -> torch.Tensor:
    """Ultimate concrete strain eps_cu1, EN 1992-1-1:2023 Formula (5.10).

    (2.8 + 14(1 - f_c/108)^4)/1000, at most 0.0035, with f_c held at 108 MPa above that value.
    """
    f = torch.clamp(fc, max=108.0)
    return torch.clamp(1e-3 * (2.8 + 14.0 * (1.0 - f / 108.0) ** 4), max=0.0035)


def concrete_curve_params(fc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """E_cm (MPa), eps_c1 and k of Formulae (5.1), (5.9) and (5.7)."""
    root = fc ** (1.0 / 3.0)
    eps_c1 = 1e-3 * torch.clamp(0.7 * root, max=2.8)
    E_cm = K_E * root
    return E_cm, eps_c1, 1.05 * E_cm * eps_c1 / fc


def stress_block_factors(eps_top: torch.Tensor, fc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """alpha and beta of the rectangular block equivalent to Formula (5.6) for a top-fibre strain eps_top.

    C = alpha f_c b (beta c), acting at beta c / 2 from the top; integrals of the curve over the
    compression zone by 32-point Gauss-Legendre quadrature.
    """
    _, eps_c1, k = concrete_curve_params(fc)
    u = torch.as_tensor(GL_U, dtype=eps_top.dtype, device=eps_top.device)
    w = torch.as_tensor(GL_W, dtype=eps_top.dtype, device=eps_top.device)
    eta = torch.clamp(eps_top, min=1e-9).unsqueeze(-1) * u / eps_c1.unsqueeze(-1)
    kk = k.unsqueeze(-1)
    ratio = (kk * eta - eta**2) / (1.0 + (kk - 2.0) * eta)  # sigma_c / f_c
    mean = (w * ratio).sum(-1)
    first = (w * ratio * u).sum(-1)
    beta = torch.clamp(2.0 * (1.0 - first / (mean + EPS)), 0.05, 0.95)
    return mean / beta, beta


class PINNFRP(nn.Module):
    def __init__(
        self,
        in_dim: int,
        h1: int = 48,
        h2: int = 24,
        gate_h1: int = 36,
        gate_h2: int = 18,
        dropout: float = 0.0,
        use_failure_head: bool = True,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, h1),
            nn.ReLU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
        )

        self.head_m_pred_cr = nn.Linear(h2, 1)
        self.head_m_pred_fr = nn.Linear(h2, 1)
        self.head_cd_cr = nn.Sequential(nn.Linear(h2, 1), nn.Sigmoid())
        self.head_cd_fr = nn.Sequential(nn.Linear(h2, 1), nn.Sigmoid())

        self.gate_net = None
        if use_failure_head:
            self.gate_net = nn.Sequential(
                nn.Linear(in_dim, gate_h1),
                nn.ReLU(),
                nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
                nn.Linear(gate_h1, gate_h2),
                nn.ReLU(),
                nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
                nn.Linear(gate_h2, 1),
            )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        h = self.net(x)
        m_pred_cr = self.head_m_pred_cr(h)
        m_pred_fr = self.head_m_pred_fr(h)
        cd_cr_raw = self.head_cd_cr(h)
        cd_fr_raw = self.head_cd_fr(h)
        pfr_logits = self.gate_net(x) if self.gate_net is not None else None
        return m_pred_cr, m_pred_fr, cd_cr_raw, cd_fr_raw, pfr_logits


@dataclass(frozen=True)
class PhysicsOutputs:
    c_cr: torch.Tensor
    a_cr: torch.Tensor
    C_cr: torch.Tensor
    T_cr: torch.Tensor
    Mn_cr: torch.Tensor
    cd_cr: torch.Tensor
    stress_ratio_cr_uncapped: torch.Tensor
    alpha_cr: torch.Tensor
    beta_cr: torch.Tensor
    c_fr: torch.Tensor
    a_fr: torch.Tensor
    C_fr: torch.Tensor
    T_fr: torch.Tensor
    Mn_fr: torch.Tensor
    cd_fr: torch.Tensor
    eps_c_fr: torch.Tensor
    alpha_fr: torch.Tensor
    beta_fr: torch.Tensor


def compute_aci_terms_from_raw_two_cd(
    b: torch.Tensor,
    d: torch.Tensor,
    fc: torch.Tensor,
    Af: torch.Tensor,
    Ef: torch.Tensor,
    ffu: torch.Tensor,
    cd_cr_raw: torch.Tensor,
    cd_fr_raw: torch.Tensor,
    cd_min: float,
    cd_max: float,
) -> PhysicsOutputs:
    Ef_mpa = Ef * (1000.0 if EF_IS_GPA else 1.0)
    eps_cu = eps_cu_of(fc)

    u_cr = cd_cr_raw.squeeze(1)
    u_fr = cd_fr_raw.squeeze(1)

    cd_cr_min = (Ef_mpa * eps_cu) / (ffu + Ef_mpa * eps_cu + EPS)
    cd_cr_min = torch.clamp(cd_cr_min, cd_min, cd_max)
    cd_cr = cd_cr_min + (cd_max - cd_cr_min) * u_cr
    cd_cr = torch.clamp(cd_cr, cd_min, cd_max)

    eps_f_fr = ffu / (Ef_mpa + EPS)
    cd_fr_max = eps_cu / (eps_f_fr + eps_cu + EPS)
    cd_fr_max = torch.clamp(cd_fr_max, cd_min, cd_max)
    cd_fr = cd_min + (cd_fr_max - cd_min) * u_fr
    cd_fr = torch.clamp(cd_fr, cd_min, cd_max)

    c_cr = cd_cr * d
    c_fr = cd_fr * d

    eps_f_cr = eps_cu * (d - c_cr) / (c_cr + EPS)
    f_unc_cr = Ef_mpa * eps_f_cr
    stress_ratio_cr_uncapped = f_unc_cr / (ffu + EPS)
    f_cap_cr = torch.minimum(f_unc_cr, ffu)
    T_cr = Af * f_cap_cr

    alpha_cr, beta_cr = stress_block_factors(eps_cu, fc)
    a_cr = beta_cr * c_cr
    C_cr = alpha_cr * fc * b * a_cr
    Mn_cr = T_cr * (d - 0.5 * a_cr) / 1e6

    T_fr = Af * ffu
    eps_c_fr = eps_f_fr * c_fr / (d - c_fr + EPS)
    eps_c_fr = torch.minimum(torch.clamp(eps_c_fr, min=0.0), eps_cu)

    alpha_fr, beta_fr = stress_block_factors(eps_c_fr, fc)
    a_fr = beta_fr * c_fr
    C_fr = alpha_fr * fc * b * a_fr
    Mn_fr = T_fr * (d - 0.5 * a_fr) / 1e6

    return PhysicsOutputs(
        c_cr=c_cr,
        a_cr=a_cr,
        C_cr=C_cr,
        T_cr=T_cr,
        Mn_cr=Mn_cr,
        cd_cr=cd_cr,
        stress_ratio_cr_uncapped=stress_ratio_cr_uncapped,
        alpha_cr=alpha_cr,
        beta_cr=beta_cr,
        c_fr=c_fr,
        a_fr=a_fr,
        C_fr=C_fr,
        T_fr=T_fr,
        Mn_fr=Mn_fr,
        cd_fr=cd_fr,
        eps_c_fr=eps_c_fr,
        alpha_fr=alpha_fr,
        beta_fr=beta_fr,
    )

