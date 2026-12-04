"""Figures (PDF + PNG, IEEE single-column width) and booktabs LaTeX tables,
generated only from the CSV files in results/."""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .models import ALL_METHODS, SHORT  # noqa: E402

# validated categorical palette (fixed order); lines also differ by style/marker
COLORS = {"response": "#2a78d6", "t_learner": "#eb6834", "x_learner": "#1baf7a", "trans_out": "#eda100",
          "dr_learner": "#e87ba4", "causal_forest": "#008300", "hybrid": "#6250d6", "random": "#8a8984"}
STYLES = {"response": "-", "t_learner": "--", "x_learner": (0, (5, 1, 1, 1)), "trans_out": "-.",
          "dr_learner": (0, (3, 1, 1, 1, 1, 1)), "causal_forest": "-", "hybrid": (0, (6, 2)), "random": (0, (1, 2))}
MARKERS = {"response": "o", "t_learner": "s", "x_learner": "v", "trans_out": "^", "dr_learner": "P",
           "causal_forest": "D", "hybrid": "*"}
WIDTH = {"response": 1.6, "causal_forest": 1.6, "hybrid": 1.4}
COL_W = 3.45  # inches, IEEE single column
FIG_METHODS = list(ALL_METHODS)  # methods drawn in figures (set in make_all)

plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "legend.fontsize": 6.3,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e4e3df",
                     "grid.linewidth": 0.5, "axes.edgecolor": "#52514e", "axes.linewidth": 0.6,
                     "font.family": "serif", "pdf.fonttype": 42, "lines.linewidth": 1.1})


def _save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, name + ".png"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def _line(ax, x, y, m, label=None, **kw):
    ax.plot(x, y, color=COLORS[m], ls=STYLES[m], lw=WIDTH.get(m, 1.1), label=label or SHORT.get(m, m), **kw)


def fig_qini(curves, outcome, out_dir):
    c = curves[curves.outcome == outcome]
    fig, ax = plt.subplots(figsize=(COL_W, 2.45))
    for m in FIG_METHODS:
        d = c[c.method == m]
        _line(ax, d.phi * 100, d.qini_per_user * 1000, m)
    d = c[c.method == "response"]
    _line(ax, d.phi * 100, d.random_qini_per_user * 1000, "random", label="Random targeting")
    ax.set_xlabel("Users targeted, ranked by model score (%)")
    ax.set_ylabel(f"Incremental {outcome}s per 1,000 users\n(Qini, $Q(k)/N\\times 1000$)")
    ax.set_xlim(0, 100)
    ax.legend(frameon=False, loc="lower right", ncol=2)
    _save(fig, out_dir, f"qini_curves_{outcome}")


def fig_topk(main, outcome, out_dir, top_k):
    d = main[main.outcome == outcome]
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    n = len(FIG_METHODS)
    width = 0.8 / n
    xs = np.arange(len(top_k))
    for j, m in enumerate(FIG_METHODS):
        rr = [d[(d.method == m) & (d.metric == f"uplift_top{int(round(k * 100))}")].iloc[0] for k in top_k]
        est = np.array([r.estimate for r in rr]) * 100
        lo = np.array([r.ci_low for r in rr]) * 100
        hi = np.array([r.ci_high for r in rr]) * 100
        ax.bar(xs + (j - (n - 1) / 2) * width, est, width * 0.88, color=COLORS[m], label=SHORT[m],
               yerr=[est - lo, hi - est], error_kw={"elinewidth": 0.6, "capsize": 1.2, "ecolor": "#3a3936"})
    ate = d[(d.method == "response") & (d.metric == "ate")].iloc[0].estimate * 100
    ax.axhline(ate, color=COLORS["random"], ls="--", lw=0.9, label=f"All users (ATE {ate:.2f} pp)")
    ax.set_xticks(xs, [f"Top {int(round(k * 100))}%" for k in top_k])
    ax.set_ylabel(f"Observed {outcome} uplift (pp)")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.30), columnspacing=0.8,
              handlelength=1.2)
    ax.grid(axis="x", visible=False)
    _save(fig, out_dir, f"uplift_topk_{outcome}")


def fig_profit(curves, budget, V, c, out_dir):
    fig, ax = plt.subplots(figsize=(COL_W, 2.3))
    for m in FIG_METHODS + ["random"]:
        d = curves[curves.method == m]
        _line(ax, d.phi * 100, d.profit_test, m, label="Random targeting" if m == "random" else None)
        if m in MARKERS:
            r = budget[budget.policy == m].iloc[0]
            ax.plot(r.phi_selected * 100, r.profit_test, marker=MARKERS[m], color=COLORS[m], ms=5,
                    mec="white", mew=0.7, ls="none")
    ax.axhline(0, color="#52514e", lw=0.6)
    ax.set_xlabel("Targeting fraction $\\phi$ (%)")
    ax.set_ylabel("Test profit per 1,000 users")
    ax.set_xlim(0, 100)
    ax.set_title(f"$V={V:g}$, $c={c:g}$ (illustrative); markers = $\\phi^*$ chosen on validation", fontsize=6.8)
    ax.legend(frameon=False, loc="lower left", ncol=2, fontsize=6)
    _save(fig, out_dir, "profit_vs_targeting_fraction")


def fig_exposure(dec, out_dir, methods=("response", "x_learner", "causal_forest")):
    """Two panels sharing the decile axis: exposure rate (treated) and ITT."""
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.75), sharex=True)
    for m in methods:
        d = dec[dec.method == m]
        axes[0].plot(d.decile, d.exposure_rate_treated * 100, color=COLORS[m], ls=STYLES[m], marker=MARKERS[m],
                     ms=3.2, lw=WIDTH.get(m, 1.1), label=SHORT[m])
        axes[1].plot(d.decile, d.itt * 100, color=COLORS[m], ls=STYLES[m], marker=MARKERS[m], ms=3.2,
                     lw=WIDTH.get(m, 1.1), label=SHORT[m])
    axes[0].set_ylabel("Exposed, treated users (%)")
    axes[1].set_ylabel("Visit uplift, ITT (pp)")
    axes[1].axhline(0, color="#52514e", lw=0.6)
    for ax in axes:
        ax.set_xlabel("Score decile (1 = top)")
        ax.set_xticks(range(1, 11))
        ax.tick_params(axis="x", labelsize=6)
    axes[0].legend(frameon=False, loc="upper right", fontsize=6)
    fig.tight_layout(w_pad=1.0)
    _save(fig, out_dir, "exposure_by_decile")


# ----------------------------------------------------------------------------- tables
def _num(x, nd, sign=False):
    """Format a number for LaTeX: no negative zero, proper minus sign."""
    v = round(float(x), nd) + 0.0
    s = f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"
    return s.replace("-", "$-$")


def _fmt_ci(est, lo, hi, scale, nd, sign=False):
    return f"{_num(est * scale, nd, sign)} [{_num(lo * scale, nd)}, {_num(hi * scale, nd)}]"


def _write(out_dir, name, body):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name + ".tex"), "w") as fh:
        fh.write("% Auto-generated by src/report.py from results/*.csv -- do not edit by hand.\n" + body)


def tab_profile(prof, quality, out_dir):
    p = prof.set_index("metric")
    q = quality.set_index("metric").value

    def row(label, key, scale=1.0, nd=2, intfmt=False):
        f, s = p.loc[key, "full_file"], p.loc[key, "sample"]
        if intfmt:
            return f"{label} & {int(f):,} & {int(s):,} \\\\\n"
        return f"{label} & {f * scale:.{nd}f} & {s * scale:.{nd}f} \\\\\n"

    body = ("\\begin{tabular}{lrr}\n\\toprule\n & Full file & Sample \\\\\n\\midrule\n"
            + row("Users", "n_rows", intfmt=True)
            + row("Treated share (\\%)", "treatment_share", 100, 2)
            + row("Visit rate, treated (\\%)", "visit_rate_treated", 100, 3)
            + row("Visit rate, control (\\%)", "visit_rate_control", 100, 3)
            + row("Visit ATE (pp)", "visit_ate", 100, 3)
            + row("Conversion rate, treated (\\%)", "conversion_rate_treated", 100, 3)
            + row("Conversion rate, control (\\%)", "conversion_rate_control", 100, 3)
            + row("Conversion ATE (pp)", "conversion_ate", 100, 3)
            + row("Exposure rate, treated (\\%)", "exposure_rate_treated", 100, 2)
            + f"Exact duplicate rows & {int(q['exact_duplicate_rows_full_file']):,} & \\\\\n"
            + "\\midrule\n"
            + "Train / valid / test & \\multicolumn{2}{r}{" + " / ".join(
                f"{int(p.loc[f'n_{s}', 'sample']):,}" for s in ["train", "valid", "test"]) + "} \\\\\n"
            + "\\bottomrule\n\\end{tabular}\n")
    _write(out_dir, "tab_dataset_profile", body)


def tab_randomization(rc, imb, out_dir):
    lines = "".join(
        f"{r.feature} & {_num(r.mean_treated, 3)} & {_num(r.mean_control, 3)} & {_num(r.smd, 4, True)} & "
        f"{_num(r.smd_full_file, 4, True)} & {_num(r.z_full_file, 1, True)} \\\\\n" for r in rc.itertuples())
    auc = imb.set_index("analysis").loc["treatment_classifier_auc_test"]
    sd = rc.sd_smd_under_randomization_full_file.iloc[0]
    body = ("\\begin{tabular}{lrrrrr}\n\\toprule\nFeature & Mean (T) & Mean (C) & SMD & SMD (full) & $z$ (full) \\\\\n"
            "\\midrule\n" + lines + "\\midrule\n"
            + f"\\multicolumn{{6}}{{l}}{{SD of SMD expected under randomization (full file): {sd:.4f}}} \\\\\n"
            + f"\\multicolumn{{6}}{{l}}{{Classifier AUC, treatment from features (test): "
              f"{auc.value:.4f} [{auc.ci_low:.4f}, {auc.ci_high:.4f}]}} \\\\\n"
            "\\bottomrule\n\\end{tabular}\n")
    _write(out_dir, "tab_randomization", body)


def tab_main(main, diffs, out_dir, top_k, outcome="visit"):
    ks = [f"uplift_top{int(round(k * 100))}" for k in top_k]
    d = main[main.outcome == outcome]
    dd = diffs[diffs.outcome == outcome]
    ate = d[(d.method == "response") & (d.metric == "ate")].iloc[0]
    body = ("\\begin{tabular}{l" + "c" * (1 + len(ks)) + "}\n\\toprule\nMethod & AUQC ($\\times10^3$) & "
            + " & ".join(f"Top {k[10:]}\\% uplift (pp)" for k in ks) + " \\\\\n\\midrule\n"
            + f"\\multicolumn{{{2 + len(ks)}}}{{l}}{{\\textit{{Estimates (test ATE {ate.estimate * 100:.3f} pp)}}}} \\\\\n")
    metrics = [("auqc", 1000, 3)] + [(k, 100, 2) for k in ks]
    for m in ALL_METHODS:
        cells = []
        for k, sc, nd in metrics:
            r = d[(d.method == m) & (d.metric == k)].iloc[0]
            cells.append(_fmt_ci(r.estimate, r.ci_low, r.ci_high, sc, nd))
        body += f"{SHORT[m]} & " + " & ".join(cells) + " \\\\\n"
    body += (f"\\midrule\n\\multicolumn{{{2 + len(ks)}}}{{l}}{{\\textit{{Paired difference to the response model"
             f" ($^{{*}}$: significant after Holm correction over all {len(dd)} comparisons)}}}} \\\\\n")
    for m in ALL_METHODS[1:]:
        cells = []
        for k, sc, nd in metrics:
            r = dd[(dd.method == m) & (dd.metric == k)].iloc[0]
            star = "$^{*}$" if r.significant_holm_5pct else ""
            cells.append(_fmt_ci(r.difference_vs_response, r.ci_low, r.ci_high, sc, nd, sign=True) + star)
        body += f"{SHORT[m]} & " + " & ".join(cells) + " \\\\\n"
    body += "\\bottomrule\n\\end{tabular}\n"
    _write(out_dir, "tab_main_results", body)


def tab_conversion(main, diffs, out_dir):
    d = main[main.outcome == "conversion"]
    dd = diffs[(diffs.outcome == "conversion") & (diffs.metric == "auqc")]
    lines = ""
    for m in ALL_METHODS:
        r = d[(d.method == m) & (d.metric == "auqc")].iloc[0]
        diff = "--"
        if m != "response":
            q = dd[dd.method == m].iloc[0]
            diff = _fmt_ci(q.difference_vs_response, q.ci_low, q.ci_high, 1000, 3, sign=True)
        lines += f"{SHORT[m]} & {_fmt_ci(r.estimate, r.ci_low, r.ci_high, 1000, 3)} & {diff} \\\\\n"
    body = ("\\begin{tabular}{lll}\n\\toprule\nMethod & AUQC ($\\times10^3$) & $\\Delta$ vs Resp. \\\\\n\\midrule\n"
            + lines + "\\bottomrule\n\\end{tabular}\n")
    _write(out_dir, "tab_conversion", body)


def tab_budget(budget, out_dir):
    names = {"contact_none": "Contact nobody", "contact_all": "Contact everyone",
             "random": "Random targeting", **SHORT}

    def ci(lo, hi):
        return "" if pd.isna(lo) else f" [{_num(lo, 1)}, {_num(hi, 1)}]"

    lines = ""
    for r in budget.itertuples():
        diff = "--" if pd.isna(getattr(r, "diff_vs_response", np.nan)) else \
            _num(r.diff_vs_response, 1, True) + ci(r.diff_ci_low, r.diff_ci_high)
        orc = "--" if pd.isna(r.profit_test_oracle) else \
            f"{_num(r.profit_test_oracle, 1)} ({r.phi_test_oracle * 100:.0f}\\%)"
        lines += (f"{names[r.policy]} & {r.phi_selected * 100:.0f}\\% & {_num(r.profit_test, 1)}"
                  f"{ci(r.profit_test_ci_low, r.profit_test_ci_high)} & {diff} & {orc} \\\\\n")
    body = ("\\begin{tabular}{lrlll}\n\\toprule\nPolicy & $\\phi^*$ & Test profit [95\\% CI] & "
            "$\\Delta$ vs Resp. [95\\% CI] & Oracle ($\\phi$) \\\\\n\\midrule\n" + lines
            + "\\bottomrule\n\\end{tabular}\n")
    _write(out_dir, "tab_budget", body)


def tab_seeds(summ, out_dir):
    s = summ.set_index("method")
    n = int(s.n_seeds.max())
    lines = ""
    for m in ALL_METHODS:
        r = s.loc[m]
        win = "--" if m == "response" else f"{int(r.auqc_seeds_better_than_response)}/{n}"
        winp = "--" if m == "response" else f"{int(r.profit_test_seeds_better_than_response)}/{n}"
        lines += (f"{SHORT[m]} & {r.auqc_mean * 1000:.2f} $\\pm$ {r.auqc_sd * 1000:.2f} & {win} & "
                  f"{r.uplift_top10_mean * 100:.2f} $\\pm$ {r.uplift_top10_sd * 100:.2f} & "
                  f"{r.profit_test_mean:.0f} $\\pm$ {r.profit_test_sd:.0f} & {winp} \\\\\n")
    body = ("\\begin{tabular}{lccccc}\n\\toprule\n & \\multicolumn{2}{c}{AUQC ($\\times10^3$)} & Top 10\\% (pp) & "
            "\\multicolumn{2}{c}{Profit per 1,000} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){5-6}\n"
            "Method & mean $\\pm$ SD & $>$Resp. & mean $\\pm$ SD & mean $\\pm$ SD & $>$Resp. \\\\\n\\midrule\n"
            + lines + "\\bottomrule\n\\end{tabular}\n")
    _write(out_dir, "tab_seeds", body)


def tab_exposure(expo, out_dir):
    lines = ""
    for r in expo.itertuples():
        lines += (f"{r.outcome.capitalize()} & {_fmt_ci(r.itt, r.itt_ci_low, r.itt_ci_high, 100, 3)} & "
                  f"{r.exposure_rate_treated * 100:.2f} & {_fmt_ci(r.cace, r.cace_ci_low, r.cace_ci_high, 100, 2)} \\\\\n")
    body = ("\\begin{tabular}{llcl}\n\\toprule\nOutcome & ITT (pp) [95\\% CI] & Exposed (\\%) & "
            "CACE (pp) [95\\% CI] \\\\\n\\midrule\n" + lines + "\\bottomrule\n\\end{tabular}\n")
    _write(out_dir, "tab_exposure", body)


# ----------------------------------------------------------------------------- final-revision tables
def _ci_str(est, lo, hi, scale, nd, sign=True, star=False):
    return (_num(est * scale, nd, sign) + f" [{_num(lo * scale, nd)}, {_num(hi * scale, nd)}]"
            + ("$^{*}$" if star else ""))


def tab_adjusted(results, out_dir):
    """Audit + effect estimates under different adjustments, full and deduplicated file."""
    a = pd.read_csv(os.path.join(results, "adjusted_effects.csv"))
    q = pd.read_csv(os.path.join(results, "data_quality.csv")).set_index("metric").value
    imb = {"full": pd.read_csv(os.path.join(results, "imbalance_tests.csv")).set_index("analysis")}
    rc = {"full": pd.read_csv(os.path.join(results, "randomization_check.csv"))}
    dd = os.path.join(results, "dedup")
    if os.path.exists(os.path.join(dd, "imbalance_tests.csv")):
        imb["dedup"] = pd.read_csv(os.path.join(dd, "imbalance_tests.csv")).set_index("analysis")
        rc["dedup"] = pd.read_csv(os.path.join(dd, "randomization_check.csv"))
    prop = pd.read_csv(os.path.join(results, "propensity_summary.csv")).set_index("data")

    def g(data, outcome, quantity, est):
        r = a[(a.data == data) & (a.outcome == outcome) & (a.quantity == quantity) & (a.estimator == est)].iloc[0]
        return r

    def ci(r, scale=100, nd=3):
        return f"{_num(r.estimate * scale, nd)} [{_num(r.ci_low * scale, nd)}, {_num(r.ci_high * scale, nd)}]"

    cols = [c for c in ["full", "dedup"] if c in imb]
    head = " & " + " & ".join({"full": "Full file", "dedup": "Deduplicated"}[c] for c in cols) + " \\\\\n"
    lines = "Rows & " + " & ".join(f"{int(a[a.data == c].n_rows.iloc[0]):,}" for c in cols) + " \\\\\n"
    lines += "Max $|$SMD$|$ / max $|z|$ & " + " & ".join(
        f"{rc[c].smd_full_file.abs().max():.3f} / {rc[c].z_full_file.abs().max():.1f}" for c in cols) + " \\\\\n"
    lines += "Propensity AUC (cross-fitted) & " + " & ".join(f"{prop.loc[c, 'auc_out_of_fold']:.4f}" for c in cols) + " \\\\\n"
    lines += "Propensity 1st--99th pct. & " + " & ".join(
        f"{prop.loc[c, 'e_p01']:.3f}--{prop.loc[c, 'e_p99']:.3f}" for c in cols) + " \\\\\n"
    lines += "\\midrule\n\\multicolumn{%d}{l}{\\textit{Visit effect of assignment, ITT (pp)}} \\\\\n" % (1 + len(cols))
    lines += "Unadjusted & " + " & ".join(ci(g(c, "visit", "itt", "unadjusted")) for c in cols) + " \\\\\n"
    lines += "Linear regression & " + " & ".join(
        f"{_num(imb[c].loc['visit_ate_regression_adjusted', 'value'] * 100, 3)}" for c in cols) + " \\\\\n"
    lines += "IPW (estimated propensity) & " + " & ".join(
        f"{_num(g(c, 'visit', 'itt', 'ipw').estimate * 100, 3)}" for c in cols) + " \\\\\n"
    lines += "AIPW (cross-fitted) & " + " & ".join(ci(g(c, "visit", "itt", "aipw")) for c in cols) + " \\\\\n"
    lines += "\\midrule\n\\multicolumn{%d}{l}{\\textit{Exposure and effect on exposed users (CACE)}} \\\\\n" % (1 + len(cols))
    lines += "Exposed among treated (\\%) & " + " & ".join(
        f"{g(c, 'exposure', 'exposure_rate_treated', 'unadjusted').estimate * 100:.2f}" for c in cols) + " \\\\\n"
    lines += "Visit CACE, unadjusted (pp) & " + " & ".join(ci(g(c, "visit", "cace", "unadjusted"), 100, 2) for c in cols) + " \\\\\n"
    lines += "Visit CACE, AIPW (pp) & " + " & ".join(ci(g(c, "visit", "cace", "aipw"), 100, 2) for c in cols) + " \\\\\n"
    lines += "Conversion CACE, AIPW (pp) & " + " & ".join(ci(g(c, "conversion", "cace", "aipw"), 100, 2) for c in cols) + " \\\\\n"
    body = ("\\begin{tabular}{l" + "r" * len(cols) + "}\n\\toprule\n" + head + "\\midrule\n" + lines
            + "\\bottomrule\n\\end{tabular}\n")
    _write(out_dir, "tab_adjusted", body)


def tab_robust(results, out_dir):
    """Paired differences to the response model under alternative inference (seed 42)."""
    main = pd.read_csv(os.path.join(results, "paired_differences.csv"))
    main = main[main.outcome == "visit"]
    adj = pd.read_csv(os.path.join(results, "adjusted_paired_differences.csv"))
    ddp = os.path.join(results, "dedup", "paired_differences.csv")
    dd = pd.read_csv(ddp) if os.path.exists(ddp) else None

    def cell(df, m, k, col="difference_vs_response", scale=100, nd=2):
        r = df[(df.method == m) & (df.metric == k)].iloc[0]
        return _ci_str(r[col], r.ci_low, r.ci_high, scale, nd, star=bool(r.significant_holm_5pct))

    lines = ""
    for m in ALL_METHODS[1:]:
        c = [cell(main, m, "auqc", scale=1000), cell(dd, m, "auqc", scale=1000) if dd is not None else "--",
             cell(main, m, "uplift_top10"), cell(dd, m, "uplift_top10") if dd is not None else "--",
             cell(adj, m, "ipw_uplift_top10"), cell(adj, m, "aipw_uplift_top10")]
        lines += f"{SHORT[m]} & " + " & ".join(c) + " \\\\\n"
    body = ("\\begin{tabular}{lcccccc}\n\\toprule\n & \\multicolumn{2}{c}{$\\Delta$AUQC ($\\times10^3$)} & "
            "\\multicolumn{4}{c}{$\\Delta$ Top-10\\% uplift (pp)} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-7}\n"
            "Method & Main & Dedup. & Main & Dedup. & IPW & AIPW \\\\\n\\midrule\n" + lines
            + "\\bottomrule\n\\end{tabular}\n")
    _write(out_dir, "tab_robust", body)


def tab_seed_across(results, out_dir):
    acr = pd.read_csv(os.path.join(results, "seed_across_summary.csv"))
    met = pd.read_csv(os.path.join(results, "seed_inference_metrics.csv"))
    n = int(acr.n_seeds.max())
    lines = ""
    for m in ALL_METHODS:
        cells = []
        for k, sc, nd in [("auqc", 1000, 2), ("uplift_top10", 100, 2), ("profit", 1, 0)]:
            v = met[(met.method == m) & (met.metric == k)].estimate * sc
            absval = f"{v.mean():.{nd}f} $\\pm$ {v.std(ddof=1):.{nd}f}"
            if m == "response":
                cells += [absval, "--"]
            else:
                r = acr[(acr.method == m) & (acr.metric == k)].iloc[0]
                cells += [absval, f"{_num(r.mean_difference * sc, nd, True)} [{_num(r.t_ci_low * sc, nd)}, "
                                  f"{_num(r.t_ci_high * sc, nd)}] ({int(r.seeds_significant_positive_holm)}/{n})"]
        lines += f"{SHORT[m]} & " + " & ".join(cells) + " \\\\\n"
    body = ("\\begin{tabular}{lcccccc}\n\\toprule\n & \\multicolumn{2}{c}{AUQC ($\\times10^3$)} & "
            "\\multicolumn{2}{c}{Top-10\\% uplift (pp)} & \\multicolumn{2}{c}{Profit per 1,000} \\\\\n"
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n"
            "Method & mean $\\pm$ SD & $\\Delta$ [95\\% CI] (sig.) & mean $\\pm$ SD & $\\Delta$ [95\\% CI] (sig.) & "
            "mean $\\pm$ SD & $\\Delta$ [95\\% CI] (sig.) \\\\\n\\midrule\n" + lines + "\\bottomrule\n\\end{tabular}\n")
    _write(out_dir, "tab_seed_across", body)


def tab_cost(results, out_dir, V=100):
    s = pd.read_csv(os.path.join(results, "cost_sensitivity_summary.csv"))
    s = s[s.V == V]
    lines = ""
    for r in s.itertuples():
        model = "per contact" if r.cost_model == "per_contact" else "per impression"
        if abs(r.best_mean) < 1e-9 and abs(r.response_mean) < 1e-9:      # every ranking chose phi* = 0
            lines += (f"{model} & {r.c:g} & {_num(r.contact_all_mean, 0)} & 0 & no targeting & 0 & -- & -- \\\\\n")
            continue
        lines += (f"{model} & {r.c:g} & {_num(r.contact_all_mean, 0)} & {_num(r.response_mean, 0)} & "
                  f"{SHORT[r.best_method]} & {_num(r.best_mean, 0)} & {_num(r.best_minus_response_mean, 0, True)} "
                  f"[{_num(r.best_minus_response_t_ci_low, 0)}, {_num(r.best_minus_response_t_ci_high, 0)}] & "
                  f"{int(r.seeds_best_beats_response)}/5 \\\\\n")
    body = ("\\begin{tabular}{lrrrlrlc}\n\\toprule\nCost & $c$ & All & Resp. & Best method & Best & "
            "$\\Delta$ vs Resp. [95\\% CI] & $>$Resp. \\\\\n\\midrule\n" + lines + "\\bottomrule\n\\end{tabular}\n")
    _write(out_dir, "tab_cost", body)


def tab_accounting(results, out_dir):
    acc = pd.read_csv(os.path.join(results, "budget_accounting.csv"))
    bud = pd.read_csv(os.path.join(results, "budget_simulation.csv")).set_index("policy")
    names = {"contact_all": "Contact everyone", **SHORT}
    lines = ""
    for r in acc.itertuples():
        ci = ""
        if r.policy in bud.index and not pd.isna(bud.loc[r.policy].get("profit_test_ci_low", np.nan)):
            ci = f" [{_num(bud.loc[r.policy, 'profit_test_ci_low'], 0)}, {_num(bud.loc[r.policy, 'profit_test_ci_high'], 0)}]"
        lines += (f"{names[r.policy]} & {r.phi * 100:.0f}\\% & {r.contacts:.0f} & {r.expected_ad_exposures:.1f} & "
                  f"{r.realized_visits_if_contacted:.1f} & {r.visits_without_contact:.1f} & {r.incremental_visits:.2f} & "
                  f"{r.value:.0f} & {r.cost:.0f} & {_num(r.profit, 0)}{ci} \\\\\n")
    body = ("\\begin{tabular}{lrrrrrrrrl}\n\\toprule\nPolicy & $\\phi^*$ & Contacts & Exposures & Visits & "
            "Visits w/o & Incr. & Value & Cost & Profit [95\\% CI] \\\\\n & & & & (realized) & contact & visits & "
            "($V$) & ($c$) & \\\\\n\\midrule\n" + lines + "\\bottomrule\n\\end{tabular}\n")
    _write(out_dir, "tab_accounting", body)


# ----------------------------------------------------------------------------- final-revision figures
EST_COLORS = {"Main (seed 42)": "#2a78d6", "Deduplicated": "#eb6834", "IPW-adjusted": "#1baf7a",
              "AIPW-adjusted": "#eda100", "Five-seed mean": "#e87ba4"}
EST_MARKERS = {"Main (seed 42)": "o", "Deduplicated": "s", "IPW-adjusted": "^", "AIPW-adjusted": "v",
               "Five-seed mean": "D"}


def fig_overview(curves, main, prof_curves, budget, cfg, out_dir):
    """Full-width, three panels: (a) Qini curves, (b) top-k uplift, (c) profit vs targeting fraction."""
    top_k = cfg["evaluation"]["top_k"]
    with plt.rc_context({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                         "legend.fontsize": 7.5, "axes.titlesize": 8.5}):
        fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.55))
        c = curves[curves.outcome == "visit"]
        for m in FIG_METHODS:
            d = c[c.method == m]
            _line(ax[0], d.phi * 100, d.qini_per_user * 1000, m)
        d = c[c.method == "response"]
        _line(ax[0], d.phi * 100, d.random_qini_per_user * 1000, "random", label="Random")
        ax[0].set(xlabel="Users targeted (%)", ylabel="Incremental visits per 1,000", xlim=(0, 100),
                  title="(a) Qini curves")
        dm = main[main.outcome == "visit"]
        n = len(FIG_METHODS)
        width = 0.8 / n
        xs = np.arange(len(top_k))
        for j, m in enumerate(FIG_METHODS):
            rr = [dm[(dm.method == m) & (dm.metric == f"uplift_top{int(round(k * 100))}")].iloc[0] for k in top_k]
            est = np.array([r.estimate for r in rr]) * 100
            lo, hi = np.array([r.ci_low for r in rr]) * 100, np.array([r.ci_high for r in rr]) * 100
            ax[1].bar(xs + (j - (n - 1) / 2) * width, est, width * 0.88, color=COLORS[m],
                      yerr=[est - lo, hi - est], error_kw={"elinewidth": 0.6, "capsize": 1.2, "ecolor": "#3a3936"})
        ate = dm[(dm.method == "response") & (dm.metric == "ate")].iloc[0].estimate * 100
        ax[1].axhline(ate, color=COLORS["random"], ls="--", lw=0.9)
        ax[1].text(0.98, 0.97, f"dashed: all users ({ate:.2f} pp)", transform=ax[1].transAxes, fontsize=6.8,
                   color="#52514e", ha="right", va="top")
        ax[1].set_xticks(xs, [f"Top {int(round(k * 100))}%" for k in top_k])
        ax[1].set(ylabel="Observed visit uplift (pp)", title="(b) Uplift among top-ranked users")
        ax[1].grid(axis="x", visible=False)
        for m in FIG_METHODS + ["random"]:
            d = prof_curves[prof_curves.method == m]
            _line(ax[2], d.phi * 100, d.profit_test, m)
            if m in MARKERS:
                r = budget[budget.policy == m].iloc[0]
                ax[2].plot(r.phi_selected * 100, r.profit_test, marker=MARKERS[m], color=COLORS[m], ms=5,
                           mec="white", mew=0.7, ls="none")
        ax[2].axhline(0, color="#52514e", lw=0.6)
        ax[2].set(xlabel="Targeting fraction $\\phi$ (%)", ylabel="Profit per 1,000 users", xlim=(0, 100),
                  title=f"(c) Profit, $V={cfg['budget']['V']:g}$, $c={cfg['budget']['c']:g}$")
        handles, labels = ax[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False,
                   bbox_to_anchor=(0.5, -0.06), columnspacing=1.2, handlelength=2.2)
        fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=1.2)
        _save(fig, out_dir, "overview_visit")


def fig_effects(results, out_dir):
    """Effect of assignment (ITT) and of exposure (CACE): unadjusted vs adjusted, full vs deduplicated."""
    a = pd.read_csv(os.path.join(results, "adjusted_effects.csv"))
    imb = {"full": pd.read_csv(os.path.join(results, "imbalance_tests.csv")).set_index("analysis")}
    if os.path.exists(os.path.join(results, "dedup", "imbalance_tests.csv")):
        imb["dedup"] = pd.read_csv(os.path.join(results, "dedup", "imbalance_tests.csv")).set_index("analysis")
    data = [("full", "Full file", "#2a78d6", "o"), ("dedup", "Deduplicated", "#eb6834", "s")]
    with plt.rc_context({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                         "legend.fontsize": 7.5, "axes.titlesize": 8.5}):
        fig, ax = plt.subplots(1, 2, figsize=(COL_W, 2.0), gridspec_kw={"width_ratios": [1.15, 1]})
        rows_itt = [("unadjusted", "Unadjusted"), ("ols", "Regression"), ("ipw", "IPW"), ("aipw", "AIPW")]
        rows_cace = [("unadjusted", "Unadjusted"), ("aipw", "AIPW")]
        for j, (key, lab, col, mk) in enumerate(data):
            if key not in imb:
                continue
            off = (j - 0.5) * 0.28
            for i, (est, _) in enumerate(rows_itt):
                if est == "ols":
                    v, lo, hi = imb[key].loc["visit_ate_regression_adjusted", "value"], np.nan, np.nan
                else:
                    r = a[(a.data == key) & (a.outcome == "visit") & (a.quantity == "itt") & (a.estimator == est)].iloc[0]
                    v, lo, hi = r.estimate, r.ci_low, r.ci_high
                y = len(rows_itt) - 1 - i + off
                if not np.isnan(lo):
                    ax[0].plot([lo * 100, hi * 100], [y, y], color=col, lw=1.2)
                ax[0].plot(v * 100, y, marker=mk, color=col, ms=5, ls="none", label=lab if i == 0 else None)
            for i, (est, _) in enumerate(rows_cace):
                r = a[(a.data == key) & (a.outcome == "visit") & (a.quantity == "cace") & (a.estimator == est)].iloc[0]
                y = len(rows_cace) - 1 - i + off
                ax[1].plot([r.ci_low * 100, r.ci_high * 100], [y, y], color=col, lw=1.2)
                ax[1].plot(r.estimate * 100, y, marker=mk, color=col, ms=5, ls="none")
        ax[0].set_yticks(range(len(rows_itt)), [l for _, l in rows_itt][::-1])
        ax[1].set_yticks(range(len(rows_cace)), [l for _, l in rows_cace][::-1])
        ax[0].set(xlabel="Visit ITT (pp)", title="(a) Assignment", xlim=(0.4, 1.8))
        ax[0].set_xticks([0.5, 1.0, 1.5])
        ax[1].set(xlabel="Visit CACE (pp)", title="(b) Exposure")
        ax[1].set_ylim(-0.6, 1.6)
        ax[1].set_xlim(15, 45)
        for x in ax:
            x.grid(axis="y", visible=False)
        h, l = ax[0].get_legend_handles_labels()
        fig.legend(h, l, frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.55, -0.02),
                   handletextpad=0.3)
        fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=0.8)
        _save(fig, out_dir, "effects_adjusted")


def fig_robust(results, out_dir):
    """Top-10% uplift gain over the response model under every robustness check."""
    main = pd.read_csv(os.path.join(results, "paired_differences.csv"))
    main = main[(main.outcome == "visit") & (main.metric == "uplift_top10")].set_index("method")
    adj = pd.read_csv(os.path.join(results, "adjusted_paired_differences.csv")).set_index(["metric", "method"])
    ddp = os.path.join(results, "dedup", "paired_differences.csv")
    dd = pd.read_csv(ddp) if os.path.exists(ddp) else None
    if dd is not None:
        dd = dd[dd.metric == "uplift_top10"].set_index("method")
    acr = pd.read_csv(os.path.join(results, "seed_across_summary.csv"))
    acr = acr[acr.metric == "uplift_top10"].set_index("method")
    methods = [m for m in ALL_METHODS[1:] if m != "hybrid"]          # hybrid = X-learner in the main run
    series = [("Main (seed 42)", lambda m: (main.loc[m, "difference_vs_response"], main.loc[m, "ci_low"],
                                            main.loc[m, "ci_high"], main.loc[m, "significant_holm_5pct"]))]
    if dd is not None:
        series.append(("Deduplicated", lambda m: (dd.loc[m, "difference_vs_response"], dd.loc[m, "ci_low"],
                                                  dd.loc[m, "ci_high"], dd.loc[m, "significant_holm_5pct"])))
    for name, key in [("IPW-adjusted", "ipw_uplift_top10"), ("AIPW-adjusted", "aipw_uplift_top10")]:
        series.append((name, lambda m, key=key: (adj.loc[(key, m), "difference_vs_response"], adj.loc[(key, m), "ci_low"],
                                                 adj.loc[(key, m), "ci_high"], adj.loc[(key, m), "significant_holm_5pct"])))
    series.append(("Five-seed mean", lambda m: (acr.loc[m, "mean_difference"], acr.loc[m, "t_ci_low"],
                                                acr.loc[m, "t_ci_high"], acr.loc[m, "t_ci_low"] > 0)))
    with plt.rc_context({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                         "legend.fontsize": 7}):
        fig, ax = plt.subplots(figsize=(COL_W, 2.9))
        k = len(series)
        for i, m in enumerate(methods):
            for j, (name, f) in enumerate(series):
                v, lo, hi, sig = f(m)
                y = len(methods) - 1 - i + (k - 1) / 2 * 0.15 - j * 0.15
                ax.plot([lo * 100, hi * 100], [y, y], color=EST_COLORS[name], lw=1.1)
                ax.plot(v * 100, y, marker=EST_MARKERS[name], ms=4.5, ls="none", mec=EST_COLORS[name],
                        mfc=EST_COLORS[name] if sig else "white", mew=1.0)
        ax.axvline(0, color="#52514e", lw=0.8)
        ax.set_yticks(range(len(methods)), [SHORT[m] for m in methods][::-1])
        ax.set_xlabel("Top-10% visit uplift minus response model (pp)")
        ax.grid(axis="y", visible=False)
        from matplotlib.lines import Line2D
        hs = [Line2D([], [], color=EST_COLORS[n], marker=EST_MARKERS[n], ms=4.5, lw=1.1) for n, _ in series]
        hs += [Line2D([], [], color="#52514e", marker="o", ms=4.5, ls="none", mfc="#52514e"),
               Line2D([], [], color="#52514e", marker="o", ms=4.5, ls="none", mfc="white")]
        ls_ = [n for n, _ in series] + ["filled: significant", "open: not significant"]
        ax.legend(hs, ls_, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.42, 1.27),
                  columnspacing=0.8, handletextpad=0.3)
        _save(fig, out_dir, "robust_top10")


def _plot_methods(results):
    """Methods drawn in figures: the hybrid is left out when its validation-chosen
    weight is 0 or 1, because it is then identical to one of its components."""
    f = os.path.join(results, "tuning.csv")
    if os.path.exists(f):
        t = pd.read_csv(f)
        h = t[(t.method == "hybrid") & (t.outcome == "visit") & (t.selected == True)]  # noqa: E712
        if len(h) and json.loads(h.iloc[0].hyperparameters)["weight_response"] in (0.0, 1.0):
            return [m for m in ALL_METHODS if m != "hybrid"]
    return list(ALL_METHODS)


def make_all(cfg, results):
    global FIG_METHODS
    FIG_METHODS = _plot_methods(results)
    fig_dir, tab_dir = os.path.join(results, "figures"), os.path.join(results, "tables")
    rd = lambda f: pd.read_csv(os.path.join(results, f))  # noqa: E731
    top_k = cfg["evaluation"]["top_k"]
    curves, main, diffs, budget = rd("qini_curves.csv"), rd("main_results.csv"), rd("paired_differences.csv"), \
        rd("budget_simulation.csv")
    for outcome in [cfg["outcomes"]["primary"], cfg["outcomes"]["secondary"]]:
        fig_qini(curves, outcome, fig_dir)
        fig_topk(main, outcome, fig_dir, top_k)
    fig_profit(rd("profit_curves.csv"), budget, cfg["budget"]["V"], cfg["budget"]["c"], fig_dir)
    tab_profile(rd("dataset_profile.csv"), rd("data_quality.csv"), tab_dir)
    tab_randomization(rd("randomization_check.csv"), rd("imbalance_tests.csv"), tab_dir)
    tab_main(main, diffs, tab_dir, top_k)
    tab_conversion(main, diffs, tab_dir)
    tab_budget(budget, tab_dir)
    tab_exposure(rd("exposure_full.csv"), tab_dir)
    if os.path.exists(os.path.join(results, "exposure_by_decile.csv")):
        fig_exposure(rd("exposure_by_decile.csv"), fig_dir)
    if os.path.exists(os.path.join(results, "seed_summary.csv")):
        tab_seeds(rd("seed_summary.csv"), tab_dir)
    fig_overview(curves, main, rd("profit_curves.csv"), budget, cfg, fig_dir)
    if os.path.exists(os.path.join(results, "adjusted_effects.csv")):
        fig_effects(results, fig_dir)
    if os.path.exists(os.path.join(results, "seed_across_summary.csv")) and \
            os.path.exists(os.path.join(results, "adjusted_paired_differences.csv")):
        fig_robust(results, fig_dir)
    for f, fn in [("adjusted_effects.csv", tab_adjusted), ("adjusted_paired_differences.csv", tab_robust),
                  ("seed_across_summary.csv", tab_seed_across), ("cost_sensitivity_summary.csv", tab_cost),
                  ("budget_accounting.csv", tab_accounting)]:
        if os.path.exists(os.path.join(results, f)):
            fn(results, tab_dir)
