"""Robustness analyses requested in the second review.

    python -m src.robustness --step adjusted_full    # IPW/AIPW effects + adjusted CACE, full and deduplicated file
    python -m src.robustness --step adjusted_eval    # propensity-adjusted top-k uplift and Qini (seed-42 test split)
    python -m src.robustness --step seed_inference   # bootstrap CIs + Holm tests in every seed, between-seed summary
    python -m src.robustness --step cost_sensitivity # cost per contact vs per impression; budget accounting
    python -m src.robustness --step all

Run after `python -m src.pipeline --step all` (it reads the cached samples and
model scores). All randomness is seeded from config.yaml.
"""
from __future__ import annotations

import argparse
import os
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats

from . import data as D
from . import metrics as M
from .models import ALL_METHODS
from .pipeline import boot_weights, feature_groups, holm, load_cfg

NUIS = dict(n_estimators=200, learning_rate=0.1, num_leaves=63, min_child_samples=2000, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=-1)


def _clf(X, y, seed):
    return lgb.LGBMClassifier(**NUIS, random_state=seed).fit(X, y)


def _p(boot):
    """Two-sided bootstrap p-value for a difference (floor 1/B)."""
    boot = np.asarray(boot)
    return max(min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean())), 1 / len(boot))


# ----------------------------------------------------------------------------- 0. who are the duplicate rows?
def step_duplicate_profile(cfg, args):
    full = D.make_synthetic(args.synthetic, cfg["seed"]) if args.synthetic else D.load_full(args.raw)
    dup = full.duplicated().to_numpy()                       # copies beyond the first occurrence
    key = pd.util.hash_pandas_object(full, index=False)
    copies = key.map(key.value_counts()).to_numpy()          # size of each row's exact-duplicate group
    rows = []
    for label, m in [("all_rows", np.ones(len(full), bool)), ("kept_after_dedup", ~dup), ("removed_copies", dup),
                     ("rows_in_duplicated_groups", copies > 1)]:
        g = full[m]
        t = g.treatment.to_numpy() == 1
        rows.append({"rows": label, "n": int(m.sum()), "treated_share": t.mean(),
                     "visit_rate_treated": g.visit.to_numpy()[t].mean(),
                     "visit_rate_control": g.visit.to_numpy()[~t].mean() if (~t).any() else np.nan,
                     "conversion_rate": g.conversion.mean(), "exposure_rate_treated": g.exposure.to_numpy()[t].mean()})
    out = pd.DataFrame(rows)
    out["max_copies_of_one_row"] = int(copies.max())
    out.to_csv(os.path.join(args.results, "duplicate_profile.csv"), index=False)
    print("duplicate_profile done", flush=True)


# ----------------------------------------------------------------------------- 1. adjusted effects (full file)
def _aipw_effects(df, cfg, label):
    """Cross-fitted (2 folds, identical feature vectors kept in one fold) propensity,
    outcome and exposure models; unadjusted, IPW and AIPW effects; adjusted CACE."""
    seed = cfg["seed"]
    X = df[D.FEATURES].to_numpy(np.float32)
    T = df["treatment"].to_numpy().astype(int)
    E = df["exposure"].to_numpy().astype(float)
    g = feature_groups(X)
    fold = np.random.default_rng(seed).integers(0, 2, g.max() + 1)[g]
    e = np.zeros(len(T))
    mu = {k: np.zeros(len(T)) for k in ["v1", "v0", "c1", "c0", "d1"]}
    for k in (0, 1):
        tr, te = fold != k, fold == k
        t0 = time.time()
        e[te] = _clf(X[tr], T[tr], seed + k).predict_proba(X[te])[:, 1]
        for y, name in [("visit", "v"), ("conversion", "c")]:
            Y = df[y].to_numpy()
            mu[name + "1"][te] = _clf(X[tr & (T == 1)], Y[tr & (T == 1)], seed + 10 + k).predict_proba(X[te])[:, 1]
            mu[name + "0"][te] = _clf(X[tr & (T == 0)], Y[tr & (T == 0)], seed + 20 + k).predict_proba(X[te])[:, 1]
        mu["d1"][te] = _clf(X[tr & (T == 1)], E[tr & (T == 1)].astype(int), seed + 30 + k).predict_proba(X[te])[:, 1]
        print(f"  [{label}] fold {k} nuisance models fitted ({time.time() - t0:.0f}s)", flush=True)
    from sklearn.metrics import roc_auc_score
    n = len(T)
    rows = []
    q = np.quantile(e, [0, 0.01, 0.5, 0.99, 1])
    prop = {"data": label, "n": n, "auc_out_of_fold": roc_auc_score(T, e), "e_min": q[0], "e_p01": q[1],
            "e_median": q[2], "e_p99": q[3], "e_max": q[4], "treated_share": T.mean()}
    # exposure (only possible under treatment)
    pi_un = E[T == 1].mean()
    psi_d = mu["d1"] + T * (E - mu["d1"]) / e
    pi_aipw = psi_d.mean()
    for y, name in [("visit", "v"), ("conversion", "c")]:
        Y = df[y].to_numpy().astype(float)
        y1, y0 = Y[T == 1], Y[T == 0]
        itt_un = y1.mean() - y0.mean()
        se_un = np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))
        w1, w0 = T / e, (1 - T) / (1 - e)
        itt_ipw = (w1 * Y).sum() / w1.sum() - (w0 * Y).sum() / w0.sum()
        psi = mu[name + "1"] - mu[name + "0"] + T * (Y - mu[name + "1"]) / e - (1 - T) * (Y - mu[name + "0"]) / (1 - e)
        itt_aipw, se_aipw = psi.mean(), psi.std(ddof=1) / np.sqrt(n)
        cace_un = itt_un / pi_un
        if_un = np.where(T == 1, (Y - y1.mean() - cace_un * (E - pi_un)) / T.mean(), -(Y - y0.mean()) / (1 - T.mean()))
        se_cace_un = (if_un / pi_un).std(ddof=1) / np.sqrt(n)
        cace_aipw = itt_aipw / pi_aipw
        se_cace_aipw = ((psi - cace_aipw * psi_d) / pi_aipw).std(ddof=1) / np.sqrt(n)
        for est, val, se in [("unadjusted", itt_un, se_un), ("ipw", itt_ipw, np.nan), ("aipw", itt_aipw, se_aipw)]:
            rows.append({"data": label, "outcome": y, "quantity": "itt", "estimator": est, "estimate": val, "se": se})
        rows.append({"data": label, "outcome": y, "quantity": "cace", "estimator": "unadjusted", "estimate": cace_un,
                     "se": se_cace_un})
        rows.append({"data": label, "outcome": y, "quantity": "cace", "estimator": "aipw", "estimate": cace_aipw,
                     "se": se_cace_aipw})
    rows.append({"data": label, "outcome": "exposure", "quantity": "exposure_rate_treated", "estimator": "unadjusted",
                 "estimate": pi_un, "se": np.sqrt(pi_un * (1 - pi_un) / (T == 1).sum())})
    rows.append({"data": label, "outcome": "exposure", "quantity": "exposure_rate_treated", "estimator": "aipw",
                 "estimate": pi_aipw, "se": psi_d.std(ddof=1) / np.sqrt(n)})
    out = pd.DataFrame(rows)
    out["ci_low"], out["ci_high"] = out.estimate - 1.96 * out.se, out.estimate + 1.96 * out.se
    out.insert(1, "n_rows", n)
    return out, prop


def step_adjusted_full(cfg, args):
    full = D.make_synthetic(args.synthetic, cfg["seed"]) if args.synthetic else D.load_full(args.raw)
    res, props = [], []
    for label, df in [("full", full), ("dedup", None)]:
        if label == "dedup":
            df = full.drop_duplicates(ignore_index=True)
        r, p = _aipw_effects(df, cfg, label)
        res.append(r)
        props.append(p)
        del df
    pd.concat(res).to_csv(os.path.join(args.results, "adjusted_effects.csv"), index=False)
    pd.DataFrame(props).to_csv(os.path.join(args.results, "propensity_summary.csv"), index=False)
    print("adjusted_full done", flush=True)


# ----------------------------------------------------------------------------- 2. propensity-adjusted ranking evaluation
def _adj_summary(y, t, sw, psi, w, top_k):
    """Hajek-IPW Qini/AUQC and top-k uplift, and AIPW top-k uplift, for pre-sorted arrays.
    w = bootstrap counts (population axis), sw = stabilized inverse-propensity weights."""
    cw = np.cumsum(w)
    a = w * sw
    nt, nc = np.cumsum(a * t), np.cumsum(a * (1 - t))
    yt, yc = np.cumsum(a * y * t), np.cumsum(a * y * (1 - t))
    cpsi = np.cumsum(w * psi)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = yt - yc * np.where(nc > 0, nt / nc, 0.0)
    total = cw[-1]
    x = np.concatenate([[0.0], cw / total])
    qn = np.concatenate([[0.0], q / total])
    out = {"ipw_auqc": np.trapezoid(qn - x * qn[-1], x)}
    for k in top_k:
        i = min(np.searchsorted(cw, k * total), len(cw) - 1)
        kk = int(round(k * 100))
        out[f"ipw_uplift_top{kk}"] = yt[i] / nt[i] - yc[i] / nc[i]
        out[f"aipw_uplift_top{kk}"] = cpsi[i] / cw[i]
    out["aipw_ate"] = cpsi[-1] / total
    return out


def step_adjusted_eval(cfg, args):
    seed, B, top_k = cfg["seed"], cfg["evaluation"]["n_bootstrap"], cfg["evaluation"]["top_k"]
    z = np.load(os.path.join(args.work, "sample_split.npz"))
    X, T, Y, sp = z["X"], z["treatment"].astype(int), z["visit"].astype(int), z["split"]
    tr, te = sp == 0, sp == 2
    e = _clf(X[tr], T[tr], seed).predict_proba(X[te])[:, 1]
    m1 = _clf(X[tr & (T == 1)], Y[tr & (T == 1)], seed + 1).predict_proba(X[te])[:, 1]
    m0 = _clf(X[tr & (T == 0)], Y[tr & (T == 0)], seed + 2).predict_proba(X[te])[:, 1]
    t, y = T[te].astype(float), Y[te].astype(float)
    p = t.mean()
    sw = t * p / e + (1 - t) * (1 - p) / (1 - e)
    psi = m1 - m0 + t * (y - m1) / e - (1 - t) * (y - m0) / (1 - e)
    orders = {m: M.rank_order(np.load(os.path.join(args.results, "predictions", f"visit__{m}.npz"))["test"], seed)
              for m in ALL_METHODS}
    ones = np.ones(len(y))
    point = {m: _adj_summary(y[o], t[o], sw[o], psi[o], ones, top_k) for m, o in orders.items()}
    boot = {m: [] for m in orders}
    for w in boot_weights(X[te], B, seed + 7, cfg):
        for m, o in orders.items():
            boot[m].append(_adj_summary(y[o], t[o], sw[o], psi[o], w[o], top_k))
    boot = {m: pd.DataFrame(v) for m, v in boot.items()}
    rows, diffs = [], []
    for m in orders:
        for k, v in point[m].items():
            lo, hi = M.ci(boot[m][k])
            rows.append({"method": m, "metric": k, "estimate": v, "ci_low": lo, "ci_high": hi})
    for fam in ["ipw", "aipw"]:
        fam_rows = []
        for m in ALL_METHODS[1:]:
            for k in point[m]:
                if not k.startswith(fam) or k == "aipw_ate":
                    continue
                dl = boot[m][k].to_numpy() - boot["response"][k].to_numpy()
                lo, hi = M.ci(dl)
                fam_rows.append({"family": fam, "method": m, "metric": k,
                                 "difference_vs_response": point[m][k] - point["response"][k],
                                 "ci_low": lo, "ci_high": hi, "p_value": _p(dl)})
        for r, a in zip(fam_rows, holm([r["p_value"] for r in fam_rows])):
            r["p_holm"], r["significant_holm_5pct"] = a, bool(a < 0.05)
        diffs += fam_rows
    pd.DataFrame(rows).to_csv(os.path.join(args.results, "adjusted_ranking.csv"), index=False)
    pd.DataFrame(diffs).to_csv(os.path.join(args.results, "adjusted_paired_differences.csv"), index=False)
    q = np.quantile(e, [0.01, 0.5, 0.99])
    pd.DataFrame([{"e_p01": q[0], "e_median": q[1], "e_p99": q[2], "n_test": len(y)}]).to_csv(
        os.path.join(args.results, "adjusted_eval_propensity.csv"), index=False)
    print("adjusted_eval done", flush=True)


# ----------------------------------------------------------------------------- helpers for seeds
def _seed_data(args, seed, cfg):
    if seed == cfg["seed"]:
        z = np.load(os.path.join(args.work, "sample_split.npz"))
        pdir = os.path.join(args.results, "predictions")
    else:
        z = np.load(os.path.join(args.work, f"sample_split_seed{seed}.npz"))
        pdir = os.path.join(args.results, "predictions", f"seed{seed}")
    d = {k: z[k] for k in z.files}
    scores = {m: np.load(os.path.join(pdir, f"visit__{m}.npz")) for m in ALL_METHODS}
    return d, {m: (s["valid"], s["test"]) for m, s in scores.items()}


def _sorted_curves(y, t, ex, score, seed):
    """Sorted arrays plus cumulative treated exposure share."""
    o = M.rank_order(score, seed)
    return y[o], t[o], ex[o], o


# ----------------------------------------------------------------------------- 3. inference in every seed
def step_seed_inference(cfg, args):
    seeds = [cfg["seed"]] + cfg["extra_seeds"]
    B, top_k, b = cfg["evaluation"]["n_bootstrap"], cfg["evaluation"]["top_k"], cfg["budget"]
    phi_grid = np.round(np.arange(0, 1 + 1e-9, b["phi_grid_step"]), 4)
    met_rows, diff_rows = [], []
    for seed in seeds:
        t0 = time.time()
        d, scores = _seed_data(args, seed, cfg)
        va, te = d["split"] == 1, d["split"] == 2
        yv, tv = d["visit"][va].astype(float), d["treatment"][va].astype(float)
        yt, tt = d["visit"][te].astype(float), d["treatment"][te].astype(float)
        orders, phis = {}, {}
        for m, (s_va, s_te) in scores.items():
            ov = M.rank_order(s_va, seed)
            phis[m] = float(phi_grid[int(np.argmax(M.profit_curve(yv[ov], tv[ov], b["V"], b["c"], phi_grid)))])
            orders[m] = M.rank_order(s_te, seed)

        def summ(m, w):
            o = orders[m]
            r = M.summarize(yt[o], tt[o], w=None if w is None else w[o], top_k=top_k)
            r["profit"] = M.profit_curve(yt[o], tt[o], b["V"], b["c"], np.array([phis[m]]),
                                         w=None if w is None else w[o])[0]
            return r
        point = {m: summ(m, None) for m in orders}
        boot = {m: [] for m in orders}
        for w in boot_weights(d["X"][te], B, seed + 7, cfg):
            for m in orders:
                boot[m].append(summ(m, w))
        boot = {m: pd.DataFrame(v) for m, v in boot.items()}
        keys = ["auqc"] + [f"uplift_top{int(round(k * 100))}" for k in top_k] + ["profit"]
        for m in orders:
            for k in keys:
                lo, hi = M.ci(boot[m][k])
                met_rows.append({"seed": seed, "method": m, "metric": k, "estimate": point[m][k], "ci_low": lo,
                                 "ci_high": hi, "phi_selected": phis[m]})
        for fam, fam_keys in [("ranking", keys[:-1]), ("profit", ["profit"])]:
            fr = []
            for m in ALL_METHODS[1:]:
                for k in fam_keys:
                    dl = boot[m][k].to_numpy() - boot["response"][k].to_numpy()
                    lo, hi = M.ci(dl)
                    fr.append({"seed": seed, "family": fam, "method": m, "metric": k,
                               "difference_vs_response": point[m][k] - point["response"][k],
                               "ci_low": lo, "ci_high": hi, "p_value": _p(dl)})
            for r, a in zip(fr, holm([r["p_value"] for r in fr])):
                r["p_holm"], r["significant_holm_5pct"] = a, bool(a < 0.05)
            diff_rows += fr
        print(f"  seed {seed} done ({time.time() - t0:.0f}s)", flush=True)
    met, dif = pd.DataFrame(met_rows), pd.DataFrame(diff_rows)
    met.to_csv(os.path.join(args.results, "seed_inference_metrics.csv"), index=False)
    dif.to_csv(os.path.join(args.results, "seed_inference_differences.csv"), index=False)
    tcrit = stats.t.ppf(0.975, len(seeds) - 1)
    across = []
    for (m, k), g in dif.groupby(["method", "metric"], sort=False):
        v = g.difference_vs_response.to_numpy()
        se = v.std(ddof=1) / np.sqrt(len(v))
        across.append({"method": m, "metric": k, "n_seeds": len(v), "mean_difference": v.mean(), "sd": v.std(ddof=1),
                       "t_ci_low": v.mean() - tcrit * se, "t_ci_high": v.mean() + tcrit * se,
                       "seeds_positive": int((v > 0).sum()),
                       "seeds_significant_positive_holm": int((g.significant_holm_5pct & (v > 0)).sum()),
                       "seeds_significant_negative_holm": int((g.significant_holm_5pct & (v < 0)).sum())})
    for (m, k), g in met.groupby(["method", "metric"], sort=False):
        if m == "response":
            v = g.estimate.to_numpy()
            se = v.std(ddof=1) / np.sqrt(len(v))
            across.append({"method": m, "metric": k, "n_seeds": len(v), "mean_difference": np.nan, "sd": v.std(ddof=1),
                           "t_ci_low": v.mean() - tcrit * se, "t_ci_high": v.mean() + tcrit * se,
                           "mean_estimate": v.mean()})
    pd.DataFrame(across).to_csv(os.path.join(args.results, "seed_across_summary.csv"), index=False)
    print("seed_inference done", flush=True)


# ----------------------------------------------------------------------------- 4. cost sensitivity + accounting
def _curves(y, t, ex, score, seed):
    """Per-user incremental visits U/N, and treated exposure share, at every rank."""
    o = M.rank_order(score, seed)
    y, t, ex = y[o], t[o], ex[o]
    cw, nt, nc, yt, yc = M.cumulative(y, t)
    _, u = M.qini_and_uplift_curves(cw, nt, nc, yt, yc)
    with np.errstate(divide="ignore", invalid="ignore"):
        exp_share = np.where(nt > 0, np.cumsum(ex * t) / nt, 0.0)
        rate_t = np.where(nt > 0, yt / nt, 0.0)
        rate_c = np.where(nc > 0, yc / nc, 0.0)
    return u / len(y), exp_share, rate_t, rate_c


def _profit(curv, phi_grid, V, c, model):
    un, exp_share, _, _ = curv
    n = len(un)
    idx = np.clip(np.ceil(phi_grid * n - 1e-9).astype(int) - 1, 0, n - 1)   # same top-k rule as metrics.profit_curve
    gain = np.where(phi_grid > 0, un[idx], 0.0)
    if model == "per_contact":
        cost = c * phi_grid
    else:                                          # per delivered impression
        cost = c * phi_grid * np.where(phi_grid > 0, exp_share[idx], 0.0)
    return 1000 * (V * gain - cost)


def step_cost_sensitivity(cfg, args):
    seeds = [cfg["seed"]] + cfg["extra_seeds"]
    b = cfg["budget"]
    sens = cfg["budget"]["sensitivity"]
    grids = [("per_contact", V, c) for V in sens["V"] for c in sens["c"]] + \
            [("per_impression", V, c) for V in sens["V"] for c in sens["c_impression"]]
    phi_grid = np.round(np.arange(0, 1 + 1e-9, b["phi_grid_step"]), 4)
    rows, acc = [], []
    for seed in seeds:
        d, scores = _seed_data(args, seed, cfg)
        parts = {}
        for name, code in [("valid", 1), ("test", 2)]:
            m_ = d["split"] == code
            parts[name] = (d["visit"][m_].astype(float), d["treatment"][m_].astype(float),
                           d["exposure"][m_].astype(float))
        curves = {m: {p: _curves(*parts[p], scores[m][0 if p == "valid" else 1], seed) for p in parts}
                  for m in ALL_METHODS}
        rand = {p: _curves(*parts[p], np.zeros(len(parts[p][0])), seed) for p in parts}   # random order
        for model, V, c in grids:
            all_val = _profit(rand["valid"], np.array([1.0]), V, c, model)[0]
            all_test = _profit(rand["test"], np.array([1.0]), V, c, model)[0]
            rows.append({"seed": seed, "cost_model": model, "V": V, "c": c, "policy": "contact_all", "phi": 1.0,
                         "profit_test": all_test})
            rows.append({"seed": seed, "cost_model": model, "V": V, "c": c, "policy": "contact_none", "phi": 0.0,
                         "profit_test": 0.0})
            for m in ALL_METHODS:
                pv = _profit(curves[m]["valid"], phi_grid, V, c, model)
                k = int(np.argmax(pv))
                pt = _profit(curves[m]["test"], phi_grid[k:k + 1], V, c, model)[0]
                rows.append({"seed": seed, "cost_model": model, "V": V, "c": c, "policy": m, "phi": phi_grid[k],
                             "profit_test": pt})
        if seed == cfg["seed"]:                   # budget accounting, main scenario, per 1,000 test users
            for m in ["contact_all"] + ALL_METHODS:
                cur = rand["test"] if m == "contact_all" else curves[m]["test"]
                if m == "contact_all":
                    phi = 1.0
                else:
                    pv = _profit(curves[m]["valid"], phi_grid, b["V"], b["c"], "per_contact")
                    phi = float(phi_grid[int(np.argmax(pv))])
                un, exp_share, rate_t, rate_c = cur
                n = len(un)
                i = max(int(np.ceil(phi * n - 1e-9)) - 1, 0)
                contacts = 1000 * phi
                acc.append({"policy": m, "phi": phi, "contacts": contacts,
                            "expected_ad_exposures": contacts * exp_share[i],
                            "realized_visits_if_contacted": contacts * rate_t[i],
                            "visits_without_contact": contacts * rate_c[i],
                            "incremental_visits": 1000 * un[i],
                            "value": b["V"] * 1000 * un[i], "cost": b["c"] * contacts,
                            "profit": b["V"] * 1000 * un[i] - b["c"] * contacts})
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(args.results, "cost_sensitivity.csv"), index=False)
    pd.DataFrame(acc).to_csv(os.path.join(args.results, "budget_accounting.csv"), index=False)
    tcrit = stats.t.ppf(0.975, len(seeds) - 1)
    summ = []
    for (model, V, c), g in res.groupby(["cost_model", "V", "c"], sort=False):
        piv = g.pivot(index="seed", columns="policy", values="profit_test")
        means = piv.mean()
        best = means[ALL_METHODS].idxmax()
        dlt = piv[best] - piv["response"]
        se = dlt.std(ddof=1) / np.sqrt(len(dlt))
        summ.append({"cost_model": model, "V": V, "c": c,
                     "contact_all_mean": means["contact_all"], "response_mean": means["response"],
                     "response_sd": piv["response"].std(ddof=1), "best_method": best, "best_mean": means[best],
                     "best_sd": piv[best].std(ddof=1), "best_minus_response_mean": dlt.mean(),
                     "best_minus_response_t_ci_low": dlt.mean() - tcrit * se,
                     "best_minus_response_t_ci_high": dlt.mean() + tcrit * se,
                     "seeds_best_beats_response": int((dlt > 0).sum()),
                     "seeds_response_beats_contact_all": int((piv["response"] > piv["contact_all"]).sum())})
    pd.DataFrame(summ).to_csv(os.path.join(args.results, "cost_sensitivity_summary.csv"), index=False)
    print("cost_sensitivity done", flush=True)


STEPS = {"duplicate_profile": step_duplicate_profile, "adjusted_full": step_adjusted_full, "adjusted_eval": step_adjusted_eval,
         "seed_inference": step_seed_inference, "cost_sensitivity": step_cost_sensitivity}


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", default="all", choices=["all"] + list(STEPS))
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--root", default=".")
    ap.add_argument("--raw", default=None)
    ap.add_argument("--results", default="results")
    ap.add_argument("--work", default=None)
    ap.add_argument("--synthetic", type=int, default=0, help="test on N synthetic rows")
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    args.work = args.work or os.path.join(args.root, "data")
    args.raw = args.raw or os.path.join(args.root, cfg["data"]["raw_path"])
    for s in (list(STEPS) if args.step == "all" else [args.step]):
        print(f"\n===== robustness step: {s} =====", flush=True)
        STEPS[s](cfg, args)


if __name__ == "__main__":
    main()
