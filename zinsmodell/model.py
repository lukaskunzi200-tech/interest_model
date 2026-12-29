"""Compact demand/supply New-Keynesian model and factor bridge.

The only persistent, economically interpreted shocks are aggregate demand and
aggregate supply. An i.i.d. policy residual prevents unexpected rate decisions
from being silently relabelled as either macro shock.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd
from scipy.linalg import ordqz
from statsmodels.tsa.statespace.mlemodel import MLEModel

NAMES = [
    "kappa", "rho_i", "gamma_b", "rho_d", "rho_s",
    "sd_d", "sd_s", "sd_policy", "i_star",
    "me_rate", "me_inflation", "me_gap",
]
BOUNDS = [
    (.0005, .30), (.05, .985), (.05, .90), (0., .98), (0., .98),
    (.005, 3.), (.005, 3.), (.001, 1.), (-1., 7.),
    (.01, .50), (.02, 1.), (.05, 2.),
]
THESIS = {
    "EA": dict(beta=.99, kappa=.015, phi_pi=2., phi_x=1., rho_i=.94,
               gamma_b=.6, gamma_f=.4, rho_s=.3, sd_s_decimal=.028, sigma=1.),
    "US": dict(beta=.99, kappa=.03, phi_pi=2., phi_x=1., rho_i=.8,
               gamma_b=.7, gamma_f=.3, rho_s=.12, sd_s_decimal=.045, sigma=1.),
}
SHOCK_NAMES = ("demand", "supply", "policy_residual")
# One adverse supply unit simultaneously removes 1.5 points of short-run capacity
# and adds 0.03 quarterly inflation point of direct cost pressure. Its estimated
# standard deviation sets the empirical scale; fixing the relative loading keeps
# the deliberately small model identified.
SUPPLY_ACTIVITY_LOADING = 1.5
SUPPLY_INFLATION_LOADING = .03


def reference(region):
    t = THESIS[region]
    return np.array([
        t["kappa"], t["rho_i"], t["gamma_b"], .50, t["rho_s"],
        .30, .30, .05, 3., .10, .25, .50,
    ])


def factor_effects(index, factors: pd.DataFrame | None = None,
                   factor_mapping: Mapping | None = None,
                   stats: Mapping | None = None):
    """Return standardized deterministic demand/supply innovation means.

    Mapping entries have ``shock`` (demand or supply) and a fixed
    ``coefficient``. Inputs are already economically transformed series. V2
    uses an empty mapping; this hook allows later regressors without changing
    the definitions of the latent residual shocks.
    """
    idx = pd.Index(index)
    mapping = dict(factor_mapping or {})
    if not mapping:
        return np.zeros((len(idx), 2)), {}
    if factors is None:
        raise ValueError("factor_mapping requires factors")
    frame = pd.DataFrame(factors).reindex(idx)
    unknown = sorted(set(mapping) - set(frame.columns))
    if unknown:
        raise ValueError("Missing mapped factors: " + ", ".join(unknown))
    selected = frame[list(mapping)].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(selected.to_numpy()).all():
        raise ValueError("Mapped factors contain missing or nonfinite values")
    learned = {}
    effects = np.zeros((len(idx), 2))
    for name, spec in mapping.items():
        if not isinstance(spec, Mapping):
            raise ValueError(f"Mapping for {name} must be an object")
        shock = spec.get("shock")
        if shock not in ("demand", "supply"):
            raise ValueError(f"Factor {name} must map to demand or supply")
        if "coefficient" not in spec:
            raise ValueError(f"Factor {name} requires an explicit coefficient")
        coefficient = float(spec["coefficient"])
        if not np.isfinite(coefficient):
            raise ValueError(f"Nonfinite coefficient for factor {name}")
        if stats is None:
            mean = float(selected[name].mean())
            scale = float(selected[name].std(ddof=0))
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError(f"Factor {name} has zero training variance")
        else:
            if name not in stats:
                raise ValueError(f"Missing training standardization for {name}")
            mean = float(stats[name]["mean"])
            scale = float(stats[name]["scale"])
        learned[name] = {"mean": mean, "scale": scale}
        effects[:, 0 if shock == "demand" else 1] += (
            coefficient * (selected[name].to_numpy() - mean) / scale
        )
    return effects, learned


@dataclass
class Solution:
    transition: np.ndarray
    design: np.ndarray
    selection: np.ndarray
    state_cov: np.ndarray
    obs_cov: np.ndarray
    intercept: np.ndarray
    policy: np.ndarray
    roots: np.ndarray
    residual: float


def system(p, sigma=1.):
    k, ri, gb, rd, rs = p[:5]
    pp, px = 2., 1.  # deliberately calibrated Taylor-rule reactions
    # A E_t z[t+1] = B z[t]
    # z=(x,pi,i,demand,supply,policy_residual,pi[-1],i[-1]).
    A, B = np.zeros((8, 8)), np.zeros((8, 8))
    A[0, 0], A[0, 1] = 1., 1. / sigma
    B[0, [0, 2, 3, 4]] = [1., 1. / sigma, -1., SUPPLY_ACTIVITY_LOADING]
    A[1, 1] = 1. - gb
    B[1, [0, 1, 4, 6]] = [-k, 1., -SUPPLY_INFLATION_LOADING, -gb]
    B[2, [0, 1, 2, 5, 7]] = [-(1.-ri)*px, -(1.-ri)*pp, 1., -1., -ri]
    A[3, 3], B[3, 3] = 1., rd
    A[4, 4], B[4, 4] = 1., rs
    A[5, 5], B[5, 5] = 1., 0.
    A[6, 6], B[6, 1] = 1., 1.
    A[7, 7], B[7, 2] = 1., 1.
    return A, B


def solve(p, target=2., sigma=1.) -> Solution:
    p = np.asarray(p, dtype=float)
    if len(p) != len(NAMES) or not np.isfinite(p).all():
        raise ValueError("Wrong number of parameters or nonfinite parameters")
    A, B = system(p, sigma)
    _, _, alpha, beta, _, Z = ordqz(B, A, sort="iuc", output="real", check_finite=False)
    roots = np.divide(alpha, beta, out=np.full(8, complex(np.inf)), where=np.abs(beta) > 1e-12)
    stable = np.abs(roots) < 1. - 1e-8
    if stable.sum() != 5 or np.any(np.abs(np.abs(roots) - 1) < 1e-8):
        raise ValueError(f"Indeterminate or unstable RE solution ({stable.sum()} stable roots; need 5)")
    V = Z[:, :5]
    pred = [3, 4, 5, 6, 7]
    if np.linalg.cond(V[pred]) > 1e9:
        raise ValueError("Predetermined-state projection is singular")
    policy = np.linalg.solve(V[pred].T, V.T).T
    coreT = np.vstack([
        p[3] * np.eye(5)[0], p[4] * np.eye(5)[1], np.zeros(5),
        policy[1], policy[2],
    ])
    residual = float(np.max(np.abs(A @ policy @ coreT - B @ policy)))
    if residual > 1e-7:
        raise ValueError("RE equation residual exceeds tolerance")
    # State w=(demand,supply,policy_residual,pi[-1],i[-1],pi[-2],pi[-3]).
    T = np.zeros((7, 7)); T[:5, :5] = coreT
    T[5, 3], T[6, 5] = 1., 1.
    D = np.zeros((3, 7))
    D[0, :5] = 4 * policy[2]
    D[1, :5] = policy[1]; D[1, [3, 5, 6]] += 1.
    D[2, :5] = policy[0]
    R = np.zeros((7, 3)); R[0, 0], R[1, 1], R[2, 2] = 1., 1., 1.
    impact = D @ R
    if impact[1, 0] <= 0 or impact[2, 0] <= 0:
        raise ValueError("Demand shock does not raise inflation and activity")
    if impact[1, 1] <= 0 or impact[2, 1] >= 0:
        raise ValueError("Adverse supply shock does not raise inflation and lower activity")
    if impact[0, 2] <= 0 or impact[1, 2] >= 0 or impact[2, 2] >= 0:
        raise ValueError("Positive policy residual does not tighten monetary conditions")
    return Solution(
        T, D, R, np.diag(p[5:8]**2), np.diag(p[9:12]**2),
        np.array([p[8], 100*np.log1p(target/100), 0.]), policy, roots, residual,
    )


class NKModel(MLEModel):
    def __init__(self, endog, target=2., sigma=1., factors=None,
                 factor_mapping=None, factor_stats=None):
        values = np.asarray(endog, dtype=float)
        super().__init__(values, k_states=7, k_posdef=3, initialization="stationary")
        self.target, self.sigma = target, sigma
        index = getattr(endog, "index", pd.RangeIndex(len(values)))
        effects, learned = factor_effects(index, factors, factor_mapping, factor_stats)
        self.factor_mapping = dict(factor_mapping or {})
        self.factor_stats = learned
        self._factor_effects = effects

    @property
    def param_names(self):
        return NAMES

    def update(self, params, **kwargs):
        p = np.asarray(params, dtype=float)
        s = solve(p, self.target, self.sigma)
        self["transition"] = s.transition
        self["design"] = s.design
        self["selection"] = s.selection
        self["state_cov"] = s.state_cov
        self["obs_cov"] = s.obs_cov
        self["obs_intercept"] = s.intercept
        if self.factor_mapping:
            state_intercept = np.zeros((7, self.nobs))
            if self.nobs > 1:
                state_intercept[0:2, :-1] = self._factor_effects[1:].T
            self["state_intercept"] = state_intercept
        return p


def penalty(p, region):
    """Weak, explicit regularisation; log scales for positive quantities."""
    r = reference(region)
    terms = [
        np.log(p[0]/r[0])/1.2, (p[1]-r[1])/.25, (p[2]-r[2])/.25,
        (p[3]-.5)/.35, (p[4]-r[4])/.35,
        np.log(p[5]/.3)/1.2, np.log(p[6]/.3)/1.2,
        np.log(p[7]/.05)/.6, (p[8]-3.)/2.,
        np.log(p[9]/.10)/.7, np.log(p[10]/.25)/.7,
        np.log(p[11]/.5)/.7,
    ]
    return .5 * float(np.dot(terms, terms))
