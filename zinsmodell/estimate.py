"""Bounded regularized likelihood, diagnostics, local parameter uncertainty."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .model import BOUNDS, NAMES, NKModel, SHOCK_NAMES, penalty, reference, solve

LOG = np.array([0, 5, 6, 7, 9, 10, 11])
LOW = np.array(BOUNDS)[:, 0].copy()
HIGH = np.array(BOUNDS)[:, 1].copy()
LOW[LOG], HIGH[LOG] = np.log(LOW[LOG]), np.log(HIGH[LOG])


def encode(p):
    x = np.array(p, dtype=float).copy(); x[LOG] = np.log(x[LOG])
    return (x-LOW)/(HIGH-LOW)


def decode(u):
    x = LOW + np.asarray(u)*(HIGH-LOW); x = x.copy(); x[LOG] = np.exp(x[LOG])
    return x


def objective(model, region, weight=1.):
    def fun(u):
        try:
            p = decode(u)
            ll = model.loglike(p, transformed=True)
            val = -ll + weight * penalty(p, region)
            return float(val) if np.isfinite(val) else 1e12
        except (ValueError, np.linalg.LinAlgError):
            return 1e12
    return fun


def fit(obs, region, config, warm=None, maxiter=None, starts=None, sigma=1.,
        penalty_weight=1., factors=None, factor_mapping=None):
    m = NKModel(obs, config["inflation_target"], sigma, factors, factor_mapping)
    fun = objective(m, region, penalty_weight)
    rng = np.random.default_rng(config["seed"])
    persistent = reference(region)
    persistent[[0,2,3,4,5,6,7]] = [.15,.25,.85,.90,.15,.04,.04]
    intermediate = reference(region)
    intermediate[[0,2,3,4,5,6,7]] = [.06,.35,.60,.75,.10,.08,.03]
    candidates = [encode(reference(region)), encode(persistent), encode(intermediate)]
    if warm is not None:
        candidates.insert(0, encode(warm))
    nstarts = starts if starts is not None else config["starts"]
    while len(candidates) < nstarts:
        # Cover distant basins, rather than only perturbing the thesis calibration.
        proposal = np.clip(candidates[len(candidates)%3] + rng.normal(0, .18, len(NAMES)), .002, .998)
        if fun(proposal) < 1e11:
            candidates.append(proposal)
    attempts = []
    results = []
    for u in candidates[:max(nstarts, 1)]:
        result = minimize(fun, u, method="L-BFGS-B", bounds=[(0., 1.)]*len(NAMES), options={"maxiter": maxiter or config["maxiter"], "ftol": 1e-11, "gtol": 1e-4, "eps": 1e-5, "maxls": 40, "maxfun": 30000})
        attempts.append({"objective": float(result.fun), "success": bool(result.success), "iterations": int(result.nit), "message": str(result.message)})
        results.append(result)
    unrestricted_best = min(results, key=lambda r: r.fun)
    confirmed = [r for r in results if r.success and r.fun < 1e11]
    best = min(confirmed, key=lambda r: r.fun) if confirmed else unrestricted_best
    # A second pass often resolves the iteration limit without changing the objective.
    if not best.success:
        retry = minimize(fun, best.x, method="L-BFGS-B", bounds=[(0., 1.)]*len(NAMES), options={"maxiter": maxiter or config["maxiter"], "ftol": 1e-10, "gtol": 1e-4, "eps": 1e-5, "maxls": 50})
        attempts.append({"objective": float(retry.fun), "success": bool(retry.success), "iterations": int(retry.nit), "message": str(retry.message)})
        if retry.fun <= best.fun + 1e-7:
            best = retry
    if best.fun >= 1e11:
        raise RuntimeError(f"No valid model solution for {region}")
    p = decode(best.x)
    gradient = np.empty(len(NAMES))
    base_value = fun(best.x)
    for j in range(len(NAMES)):
        hi, lo = best.x.copy(), best.x.copy()
        hi[j], lo[j] = min(1.,best.x[j]+1e-5), max(0.,best.x[j]-1e-5)
        high_value, low_value = fun(hi), fun(lo)
        high_ok, low_ok = high_value < 1e11, low_value < 1e11
        if high_ok and low_ok:
            gradient[j] = (high_value-low_value)/(hi[j]-lo[j])
        elif high_ok and hi[j] != best.x[j]:
            gradient[j] = (high_value-base_value)/(hi[j]-best.x[j])
        elif low_ok and lo[j] != best.x[j]:
            gradient[j] = (base_value-low_value)/(best.x[j]-lo[j])
        else:
            gradient[j] = np.nan
    projected = gradient.copy()
    projected[(best.x < 1e-7) & (gradient>0)] = 0
    projected[(best.x > 1-1e-7) & (gradient<0)] = 0
    sol = solve(p, config["inflation_target"], sigma)
    filtered = m.smooth(p, cov_type="none")
    observed = np.asarray(obs)
    fitted = filtered.filtered_state.T @ sol.design.T + sol.intercept
    residuals = observed - fitted
    warnings = []
    if unrestricted_best.fun + 1e-7 < best.fun:
        warnings.append(
            "A lower unconfirmed objective was rejected in favour of the best "
            "optimizer-confirmed solution")
    if not best.success:
        warnings.append("Optimizer did not converge; result is provisional")
    finite_gradient = np.abs(projected[np.isfinite(projected)])
    gradient_max = float(finite_gradient.max()) if len(finite_gradient) else np.inf
    if gradient_max > .1:
        warnings.append("Large projected likelihood gradient: inspect local optimum")
    bound_names = [NAMES[i] for i,v in enumerate(best.x) if min(v, 1-v) < .005]
    if bound_names:
        warnings.append("Parameters near bounds: " + ", ".join(bound_names))
    if p[9] > .25 or p[10] > .5 or p[11] > 1.:
        warnings.append("Large measurement errors: structural matching is limited")
    out = {"region": region, "params": p.tolist(), "names": NAMES, "u": best.x.tolist(), "objective": float(best.fun), "loglike": float(filtered.llf), "penalty": float(penalty(p, region)*penalty_weight), "penalty_weight": penalty_weight, "converged": bool(best.success), "projected_gradient_max":gradient_max, "attempts": attempts, "nobs": len(obs), "start": str(obs.index[0]), "end": str(obs.index[-1]), "sigma": sigma, "equation_residual": sol.residual, "max_stable_root": float(np.max(np.abs(sol.roots[np.isfinite(sol.roots) & (np.abs(sol.roots)<1)]))), "warnings": warnings,
           "filtered_fit_rmse": dict(zip(["rate", "inflation", "gap"], np.sqrt(np.nanmean(residuals**2, axis=0)).tolist())),
           "model_version": "v2-demand-supply", "factor_mapping": dict(factor_mapping or {}),
           "factor_stats": m.factor_stats}
    return out


def numerical_hessian(fun, x, step=1e-4):
    x = np.asarray(x); n = len(x); H = np.zeros((n,n)); f0 = fun(x)
    for i in range(n):
        ei = np.eye(n)[i]*step
        H[i,i] = (fun(x+ei)-2*f0+fun(x-ei))/step**2
        for j in range(i):
            ej = np.eye(n)[j]*step
            H[i,j] = H[j,i] = (fun(x+ei+ej)-fun(x+ei-ej)-fun(x-ei+ej)+fun(x-ei-ej))/(4*step**2)
    return H


def uncertainty(obs, result, config, factors=None):
    m = NKModel(obs, config["inflation_target"], result["sigma"], factors,
                result.get("factor_mapping"), result.get("factor_stats"))
    fun = objective(m, result["region"], result.get("penalty_weight", 1.))
    # At constrained modes a full Hessian need not be positive. Direct Metropolis
    # sampling instead targets exp(-objective) on the admissible unit cube.
    H = numerical_hessian(fun, result["u"])
    eig = np.linalg.eigvalsh(H)
    rng = np.random.default_rng(config["seed"] + (0 if result["region"] == "EA" else 1))
    dim = len(NAMES)
    chains, accepts = [], []
    warmup, steps, thin = config["mcmc_warmup"], config["mcmc_steps"], config["mcmc_thin"]
    for chain in range(config["mcmc_chains"]):
        u = np.asarray(result["u"]).copy()
        for _ in range(1000):
            proposal = np.clip(u+rng.normal(0,.01,dim), .00001, .99999)
            if fun(proposal) < 1e11:
                u = proposal; break
        value = fun(u)
        scales = np.full(dim, .025)
        accepted, tried = np.zeros(dim), np.zeros(dim)
        history, kept = [], []
        chol = np.eye(dim)*.012
        naccept = 0
        for iteration in range(warmup+steps):
            single = rng.random() < .5
            if single:
                j = rng.integers(dim)
                proposal = u.copy()
                # Symmetric reflected univariate random walk.
                v = (u[j]+rng.normal()*scales[j]) % 2
                proposal[j] = v if v <= 1 else 2-v
                tried[j] += 1
            else:
                proposal = u + chol @ rng.normal(size=dim)
            valid = np.all(proposal>=0) and np.all(proposal<=1)
            newvalue = fun(proposal) if valid else np.inf
            if np.log(rng.random()) < value-newvalue:
                u, value = proposal, newvalue
                naccept += 1
                if single:
                    accepted[j] += 1
            if iteration < warmup:
                history.append(u.copy())
                if (iteration+1) % 200 == 0:
                    rates = np.divide(accepted,tried,out=np.full(dim,.4),where=tried>0)
                    scales = np.clip(scales*np.exp(rates-.4), .0003, .3)
                    accepted[:], tried[:] = 0, 0
                    empirical = np.cov(np.array(history).T)
                    chol = np.linalg.cholesky((2.38**2/dim)*(empirical+np.eye(dim)*1e-6))
            elif (iteration-warmup) % thin == 0:
                kept.append(u.copy())
        chains.append(kept); accepts.append(naccept/(warmup+steps))
        print(f"Parameter MCMC {result['region']} chain {chain+1}: acceptance={accepts[-1]:.2f}", flush=True)
    chains = np.array(chains)
    # Split-chain R-hat and conservative autocorrelation-based ESS.
    half = chains.shape[1]//2
    split = np.concatenate([chains[:,:half],chains[:,-half:]],axis=0)
    W = np.var(split,axis=1,ddof=1).mean(axis=0)
    B = half*np.var(split.mean(axis=1),axis=0,ddof=1)
    vhat = (half-1)/half*W+B/half
    rhat = np.sqrt(vhat/np.maximum(W,1e-20))
    ess = []
    for j in range(dim):
        n = split.shape[1]
        centered = split[:,:,j]-split[:,:,j].mean(axis=1,keepdims=True)
        acov = np.array([np.correlate(c,c,mode='full')[n-1:]/np.arange(n,0,-1) for c in centered]).mean(axis=0)
        rho = 1-(W[j]-acov)/max(vhat[j],1e-20)
        total = 0.
        for k in range(1,n-1,2):
            pair = rho[k]+rho[k+1]
            if pair < 0:
                break
            total += pair
        ess.append(float(min(split.shape[0]*n,split.shape[0]*n/max(1,1+2*total))))
    pool = chains.reshape(-1,dim)
    chosen = rng.choice(len(pool),config["parameter_draws"],replace=False)
    draws = np.array([decode(u) for u in pool[chosen]])
    warnings = []
    if rhat.max() > 1.01 or min(ess) < 400:
        warnings.append("MCMC mixing diagnostics insufficient (R-hat > 1.01 or ESS < 400): intervals are provisional")
    diagnostics = {"method": "Adaptive-warmup Metropolis, frozen proposals during sampling; density proportional to exp(-regularized objective) in normalized log/linear coordinates, with admissibility bounds. Conditional quasi-posterior, not calibrated confidence intervals.", "hessian_eigenvalues":eig.tolist(), "hessian_condition":float(np.max(np.abs(eig))/max(np.min(np.abs(eig)),1e-12)), "accepted":len(draws), "acceptance_rate":float(np.mean(accepts)), "chain_acceptance":accepts, "split_rhat":dict(zip(NAMES,rhat.tolist())), "ess":dict(zip(NAMES,ess)), "max_rhat":float(rhat.max()), "min_ess":min(ess), "warnings":warnings, "chains_u":chains.tolist()}
    return draws, diagnostics


def historical_decomposition(obs, p, config, factors=None, factor_mapping=None,
                             factor_stats=None, sigma=1.):
    """Decompose the smoothed model signal into its three innovations.

    The initial-state component is propagated separately. Small conditional-mean
    transition discrepancies outside the selected innovation states are exposed
    as ``state_remainder`` rather than silently assigned to demand or supply.
    """
    m = NKModel(obs, config["inflation_target"], sigma, factors=factors,
                factor_mapping=factor_mapping, factor_stats=factor_stats)
    res = m.smooth(p, cov_type="none")
    sol = solve(p, config["inflation_target"], sigma)
    states = res.smoothed_state.T
    components = {name: np.zeros_like(states) for name in SHOCK_NAMES}
    initial = np.zeros_like(states); remainder = np.zeros_like(states)
    initial[0] = states[0]
    for t in range(1, len(states)):
        for values in components.values():
            values[t] = sol.transition @ values[t-1]
        initial[t] = sol.transition @ initial[t-1]
        remainder[t] = sol.transition @ remainder[t-1]
        deterministic = np.zeros(7)
        deterministic[:2] = m._factor_effects[t]
        innovation = states[t] - sol.transition @ states[t-1] - deterministic
        components["demand"][t, 0] += innovation[0] + deterministic[0]
        components["supply"][t, 1] += innovation[1] + deterministic[1]
        components["policy_residual"][t, 2] += innovation[2]
        selected = np.zeros(7); selected[:3] = innovation[:3]
        remainder[t] += innovation - selected
    rows = []
    observed = np.asarray(obs)
    signal = states @ sol.design.T
    contributions = {k: v @ sol.design.T for k, v in components.items()}
    initial_y = initial @ sol.design.T
    remainder_y = remainder @ sol.design.T
    for t, quarter in enumerate(obs.index):
        for j, variable in enumerate(obs.columns):
            measurement = observed[t, j] - sol.intercept[j] - signal[t, j]
            row = {"quarter": str(quarter), "variable": variable,
                   "steady_state": sol.intercept[j],
                   "initial_condition": initial_y[t, j],
                   "state_remainder": remainder_y[t, j],
                   "measurement_residual": measurement,
                   "observed": observed[t, j]}
            row.update({name: contributions[name][t, j] for name in SHOCK_NAMES})
            row["reconstructed"] = sum(row[x] for x in [
                "steady_state", "initial_condition", "state_remainder",
                "demand", "supply", "policy_residual", "measurement_residual"])
            rows.append(row)
    return pd.DataFrame(rows), res


def save_fit(folder: Path, obs: pd.DataFrame, result: dict, config: dict,
             factors=None):
    folder.mkdir(parents=True, exist_ok=True)
    p = np.array(result["params"])
    (folder / "fit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    pd.DataFrame({"parameter": NAMES, "estimate": p, "lower_bound": np.array(BOUNDS)[:,0], "upper_bound": np.array(BOUNDS)[:,1], "reference_start": reference(result["region"])}).to_csv(folder / "parameters.csv", index=False)
    obs.to_csv(folder / "observations.csv", index_label="quarter")
    mapping, stats = result.get("factor_mapping"), result.get("factor_stats")
    m = NKModel(obs, config["inflation_target"], result["sigma"], factors,
                mapping, stats)
    decomposition, res = historical_decomposition(
        obs, p, config, factors, mapping, stats, result["sigma"])
    sol = solve(p, config["inflation_target"], result["sigma"])
    table = pd.DataFrame(index=obs.index)
    for j, name in enumerate(obs.columns):
        table[name + "_observed"] = obs[name]
        table[name + "_filtered"] = (sol.design @ res.filtered_state + sol.intercept[:, None])[j]
        table[name + "_one_step"] = res.forecasts[j]
    table.to_csv(folder / "historical_fit.csv", index_label="quarter")
    states = pd.DataFrame(index=obs.index)
    for j, name in enumerate(SHOCK_NAMES):
        states[name + "_filtered"] = res.filtered_state[j]
        states[name + "_smoothed"] = res.smoothed_state[j]
    states.to_csv(folder / "shock_states.csv", index_label="quarter")
    # Compatibility path now carries explicit names instead of the old ambiguous pair.
    states.to_csv(folder / "smoothed_shocks.csv", index_label="quarter")
    decomposition.to_csv(folder / "shock_decomposition.csv", index=False)
    # Separate phase diagnostics, explicitly in-sample and filtered, not forecasts.
    groups = {"all": np.ones(len(obs), bool), "post_2021": obs.index >= pd.Period("2021Q1"), "pandemic_2020_2021": (obs.index >= pd.Period("2020Q1")) & (obs.index <= pd.Period("2021Q4")), "low_rates": obs.rate.to_numpy() <= .25}
    rows = []
    for group, mask in groups.items():
        for name in obs:
            err = table.loc[mask, name+"_observed"] - table.loc[mask, name+"_filtered"]
            rows.append({"phase": group, "variable": name, "n": len(err), "mae": err.abs().mean(), "rmse": np.sqrt((err**2).mean())})
    pd.DataFrame(rows).to_csv(folder / "fit_diagnostics.csv", index=False)
