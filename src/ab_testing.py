"""
A/B testing module for the Zomato-style analytics project.

Provides a general-purpose statistical testing toolkit:
  - deterministic hash-based variant assignment (no assignment table to persist)
  - two-proportion z-test, for rate-style metrics (conversion, retention day-1, ...)
  - Welch's t-test, for continuous metrics (AOV, delivery time, ...)
  - sample-ratio mismatch (SRM) check via chi-square goodness of fit
  - 95% confidence intervals + absolute/relative lift

Two illustrative experiments are simulated on top of the existing user base to
exercise the toolkit end-to-end:
  1. "checkout_v2"       — a synthetic conversion-rate experiment
  2. "promo_banner_aov"  — a synthetic order-value experiment

Both are independent, self-contained simulations layered over `users.csv` via
deterministic hashing — they do not modify or depend on the generated
orders/sessions tables, so re-running this module never changes any other
processed output.

Run standalone:  python src/ab_testing.py
"""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PROC_DIR = DATA_DIR / "processed"
PROC_DIR.mkdir(exist_ok=True)

Z_95 = 1.959963985


# ----------------------------------------------------------------------------
# Variant assignment
# ----------------------------------------------------------------------------
def assign_variant(users: pd.DataFrame, experiment_name: str, split: float = 0.5) -> pd.Series:
    """Deterministic hash-based bucketing: the same user always lands in the
    same variant for a given experiment name, with no assignment table to
    store or keep in sync."""
    def bucket(uid: str) -> str:
        h = hashlib.md5(f"{experiment_name}:{uid}".encode()).hexdigest()
        frac = int(h[:8], 16) / 0xFFFFFFFF
        return "Treatment" if frac < split else "Control"
    return users["user_id"].map(bucket)


# ----------------------------------------------------------------------------
# Simulated experiments
# ----------------------------------------------------------------------------
def simulate_conversion_experiment(users: pd.DataFrame, experiment_name: str = "checkout_v2",
                                    control_rate: float = 0.34, treatment_rate: float = 0.385,
                                    days: int = 21, seed: int = 7) -> pd.DataFrame:
    """One binary exposure per user, drawn from their variant's true
    conversion rate — the standard shape of a conversion-rate A/B test."""
    rng = np.random.default_rng(seed)
    variant = assign_variant(users, experiment_name)
    n = len(users)
    true_rate = np.where(variant == "Treatment", treatment_rate, control_rate)
    converted = rng.random(n) < true_rate
    exposure_day = rng.integers(0, days, size=n)
    return pd.DataFrame({
        "user_id": users["user_id"].values,
        "variant": variant.values,
        "exposure_day": exposure_day,
        "converted": converted,
    })


def simulate_continuous_experiment(users: pd.DataFrame, experiment_name: str = "promo_banner_aov",
                                    control_mean: float = 380.0, treatment_mean: float = 402.0,
                                    std: float = 110.0, days: int = 21, seed: int = 11) -> pd.DataFrame:
    """One continuous observation per user, drawn from their variant's true
    mean — the standard shape of an AOV / revenue-per-user A/B test."""
    rng = np.random.default_rng(seed)
    variant = assign_variant(users, experiment_name)
    n = len(users)
    true_mean = np.where(variant == "Treatment", treatment_mean, control_mean)
    value = rng.normal(true_mean, std, size=n).clip(min=50)
    exposure_day = rng.integers(0, days, size=n)
    return pd.DataFrame({
        "user_id": users["user_id"].values,
        "variant": variant.values,
        "exposure_day": exposure_day,
        "order_value": value.round(2),
    })


# ----------------------------------------------------------------------------
# Statistical tests
# ----------------------------------------------------------------------------
def srm_check(exp: pd.DataFrame, expected_split: float = 0.5) -> dict:
    """Sample Ratio Mismatch check: confirms the observed variant split
    matches the intended allocation. A significant SRM invalidates the test
    regardless of the metric result — a classic real-world A/B testing gotcha
    (caused by bugs in assignment/logging, not by the treatment itself)."""
    counts = exp["variant"].value_counts()
    control_n = int(counts.get("Control", 0))
    treatment_n = int(counts.get("Treatment", 0))
    total = control_n + treatment_n
    expected = [total * (1 - expected_split), total * expected_split]
    observed = [control_n, treatment_n]
    chi2, p_value = stats.chisquare(observed, expected)
    return {
        "control_n": control_n,
        "treatment_n": treatment_n,
        "chi2": round(float(chi2), 3),
        "p_value": round(float(p_value), 4),
        "srm_detected": bool(p_value < 0.01),
    }


def two_proportion_ztest(exp: pd.DataFrame, metric_col: str = "converted") -> dict:
    """Two-proportion z-test for a rate-style metric (e.g. conversion)."""
    g = exp.groupby("variant")[metric_col].agg(["sum", "count"])
    c_conv, c_n = g.loc["Control", "sum"], g.loc["Control", "count"]
    t_conv, t_n = g.loc["Treatment", "sum"], g.loc["Treatment", "count"]
    p_c, p_t = c_conv / c_n, t_conv / t_n

    p_pool = (c_conv + t_conv) / (c_n + t_n)
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / c_n + 1 / t_n))
    z = (p_t - p_c) / se_pool if se_pool > 0 else 0.0
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))

    se_diff = np.sqrt(p_c * (1 - p_c) / c_n + p_t * (1 - p_t) / t_n)
    diff = p_t - p_c
    ci_low, ci_high = diff - Z_95 * se_diff, diff + Z_95 * se_diff

    return {
        "control_n": int(c_n), "treatment_n": int(t_n),
        "control_rate_pct": round(p_c * 100, 2), "treatment_rate_pct": round(p_t * 100, 2),
        "abs_lift_pct_pts": round(diff * 100, 2),
        "relative_lift_pct": round((p_t / p_c - 1) * 100, 1) if p_c > 0 else None,
        "z_stat": round(float(z), 3), "p_value": round(float(p_value), 4),
        "ci_low_pct_pts": round(ci_low * 100, 2), "ci_high_pct_pts": round(ci_high * 100, 2),
        "significant_95": bool(p_value < 0.05),
    }


def welch_ttest(exp: pd.DataFrame, metric_col: str = "order_value") -> dict:
    """Welch's t-test for a continuous metric (e.g. AOV) — does not assume
    equal variance between control and treatment."""
    c = exp.loc[exp["variant"] == "Control", metric_col]
    t = exp.loc[exp["variant"] == "Treatment", metric_col]
    t_stat, p_value = stats.ttest_ind(t, c, equal_var=False)
    diff = t.mean() - c.mean()
    se_diff = np.sqrt(t.var(ddof=1) / len(t) + c.var(ddof=1) / len(c))
    ci_low, ci_high = diff - Z_95 * se_diff, diff + Z_95 * se_diff

    return {
        "control_n": int(len(c)), "treatment_n": int(len(t)),
        "control_mean": round(float(c.mean()), 2), "treatment_mean": round(float(t.mean()), 2),
        "abs_lift": round(float(diff), 2),
        "relative_lift_pct": round((t.mean() / c.mean() - 1) * 100, 1) if c.mean() else None,
        "t_stat": round(float(t_stat), 3), "p_value": round(float(p_value), 4),
        "ci_low": round(float(ci_low), 2), "ci_high": round(float(ci_high), 2),
        "significant_95": bool(p_value < 0.05),
    }


def daily_metric_trend(exp: pd.DataFrame, metric_col: str, is_binary: bool) -> pd.DataFrame:
    """Cumulative running metric by variant over the experiment window —
    the convergence chart that shows whether a result stabilized or was
    still swinging with more data."""
    rows = []
    for variant, g in exp.groupby("variant"):
        g = g.sort_values("exposure_day")
        cum = g[metric_col].expanding().mean()
        if is_binary:
            cum = cum * 100
        rows.append(pd.DataFrame({
            "exposure_day": g["exposure_day"].values,
            "variant": variant,
            "cumulative_metric": cum.values,
        }))
    return pd.concat(rows, ignore_index=True).sort_values(["variant", "exposure_day"])


# ----------------------------------------------------------------------------
# Main: run both illustrative experiments and persist results
# ----------------------------------------------------------------------------
def main():
    from kpi_analysis import load_data

    print("Loading users...")
    users, *_ = load_data()

    print("Simulating conversion experiment (checkout_v2)...")
    conv_exp = simulate_conversion_experiment(users)
    conv_result = two_proportion_ztest(conv_exp)
    conv_srm = srm_check(conv_exp)
    conv_exp.to_csv(PROC_DIR / "ab_conversion_experiment.csv", index=False)

    print("Simulating AOV experiment (promo_banner_aov)...")
    aov_exp = simulate_continuous_experiment(users)
    aov_result = welch_ttest(aov_exp)
    aov_srm = srm_check(aov_exp)
    aov_exp.to_csv(PROC_DIR / "ab_aov_experiment.csv", index=False)

    print("\n=== Checkout v2 -- Conversion Rate ===")
    for k, v in conv_result.items():
        print(f"  {k}: {v}")
    print(f"  SRM check: {conv_srm}")

    print("\n=== Promo Banner -- Order Value ===")
    for k, v in aov_result.items():
        print(f"  {k}: {v}")
    print(f"  SRM check: {aov_srm}")


if __name__ == "__main__":
    main()
