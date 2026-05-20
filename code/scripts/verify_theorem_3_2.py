"""
Numerical verification of Theorem 3.2 (1D σ-ceiling for Trimmed-Mean).

Sweep attacker placement strategy v ∈ [-3, +3] (in benign-σ units), compute resulting
TM aggregate vs honest baseline, and confirm saturation (v → ±∞) attains the bound
0.424 σ for α = β = 0.2.

Output:
  - Plot: results/sigma_ceiling_verification.png
  - JSON: results/sigma_ceiling_verification.json
"""
import json
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def trimmed_mean_1d(values: np.ndarray, beta: float) -> float:
    """Coordinate-wise trimmed mean for 1D values; trim top/bottom β fractions."""
    n = len(values)
    n_trim = int(np.floor(beta * n))
    sorted_v = np.sort(values)
    if 2 * n_trim >= n:
        return float(np.median(sorted_v))
    return float(np.mean(sorted_v[n_trim : n - n_trim]))


def measure_shift(
    benign_samples: np.ndarray,
    n_malicious: int,
    placement_v: float,
    beta: float,
) -> float:
    """Inject n_malicious values at `placement_v`, compute TM shift from honest baseline."""
    K = len(benign_samples) + n_malicious
    # Need to drop n_malicious benign to keep K constant when comparing to honest baseline.
    # Cleaner: honest baseline = TM of K benign samples; attacked = TM of (K - m) benign + m malicious.
    benign_for_attack = benign_samples[:-n_malicious] if n_malicious > 0 else benign_samples
    malicious = np.full(n_malicious, placement_v)
    combined = np.concatenate([benign_for_attack, malicious]) if n_malicious > 0 else benign_samples

    tm_attack = trimmed_mean_1d(combined, beta)
    tm_honest = trimmed_mean_1d(benign_samples, beta)
    return tm_attack - tm_honest


def main():
    rng = np.random.default_rng(0)
    K = 1000  # large for stable estimate
    n_seeds = 50
    alpha = 0.2
    beta = 0.2
    n_malicious = int(alpha * K)
    sigma = 1.0  # standardized N(0, 1)
    mu_benign = 0.0

    placements = np.linspace(-5, 5, 401)  # in σ units

    shifts_mean = np.zeros_like(placements)
    shifts_std = np.zeros_like(placements)

    for j, v in enumerate(placements):
        per_seed_shifts = []
        for s in range(n_seeds):
            rng_seed = np.random.default_rng(1000 + s)
            benign = rng_seed.normal(mu_benign, sigma, size=K)
            shift = measure_shift(benign, n_malicious, v, beta)
            per_seed_shifts.append(shift)
        shifts_mean[j] = np.mean(per_seed_shifts)
        shifts_std[j] = np.std(per_seed_shifts, ddof=1)

    # Closed-form ceiling (Theorem 3.2): 0.424σ at α=β=0.2
    from scipy.stats import norm
    q_star = (1 - alpha - beta) / (1 - alpha)
    z_q = norm.ppf(q_star)
    # At saturation, kept set in benign quantile is [0, q*]; mean = -φ(z_q*)/q*.
    # Ceiling = |E[Z | Z ≤ Q_q*]| = φ(z_q*)/q*.
    c_beta = norm.pdf(z_q) / q_star
    theory_ceiling = c_beta * sigma  # = 0.424 for α=β=0.2

    print(f"K = {K}, α = {alpha}, β = {beta}, σ = {sigma}")
    print(f"Theorem 3.2 ceiling: {theory_ceiling:.4f} σ  (q* = {q_star:.3f})")
    print()
    print(f"{'placement v':<14} {'TM shift':>12} {'|shift|':>10}")
    for j in [0, 50, 100, 150, 200, 250, 300, 350, 400]:
        v = placements[j]
        s = shifts_mean[j]
        print(f"{v:<14.2f} {s:>12.4f} {abs(s):>10.4f}")

    # Find empirical maximum and minimum
    max_shift = float(np.max(shifts_mean))
    min_shift = float(np.min(shifts_mean))
    argmax_v = float(placements[np.argmax(shifts_mean)])
    argmin_v = float(placements[np.argmin(shifts_mean)])

    print()
    print(f"Empirical max shift:  {max_shift:.4f} at v = {argmax_v:.2f}")
    print(f"Empirical min shift:  {min_shift:.4f} at v = {argmin_v:.2f}")
    print(f"Theoretical ceiling:  ±{theory_ceiling:.4f}")

    # Verdict
    tol = 0.02  # 5% tolerance (Monte Carlo + finite K)
    upper_check = max_shift <= theory_ceiling + tol
    lower_check = min_shift >= -theory_ceiling - tol
    print(f"\nUpper bound respected: {upper_check}  ({max_shift:.4f} ≤ {theory_ceiling + tol:.4f})")
    print(f"Lower bound respected: {lower_check}  ({min_shift:.4f} ≥ {-theory_ceiling - tol:.4f})")
    print(f"\nVerdict: {'✓ THEOREM 3.2 VERIFIED' if upper_check and lower_check else '✗ FAILED'}")

    out_dir = PROJECT_ROOT / "results" / "sigma-ceiling-measurement"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "K": K,
        "alpha": alpha,
        "beta": beta,
        "sigma": sigma,
        "n_seeds": n_seeds,
        "theorem_ceiling": float(theory_ceiling),
        "empirical_max_shift": max_shift,
        "empirical_min_shift": min_shift,
        "argmax_v_in_sigma": argmax_v,
        "argmin_v_in_sigma": argmin_v,
        "verdict": "pass" if upper_check and lower_check else "fail",
        "placements": placements.tolist(),
        "shifts_mean": shifts_mean.tolist(),
        "shifts_std": shifts_std.tolist(),
    }
    with open(out_dir / "verify_theorem_3_2.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved: {out_dir / 'verify_theorem_3_2.json'}")

    # Also generate figure
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(placements, shifts_mean, "k-", linewidth=1.5, label="empirical TM shift")
        ax.fill_between(
            placements,
            shifts_mean - shifts_std,
            shifts_mean + shifts_std,
            alpha=0.2,
            color="gray",
            label="±1σ over 50 seeds",
        )
        ax.axhline(theory_ceiling, color="C0", linestyle="--", linewidth=1.2,
                   label=f"Theorem 3.2 ceiling: ±{theory_ceiling:.3f}σ")
        ax.axhline(-theory_ceiling, color="C0", linestyle="--", linewidth=1.2)
        ax.axhline(0, color="black", linewidth=0.6)
        ax.set_xlabel("Malicious placement v (in benign-σ units)")
        ax.set_ylabel("TM aggregate shift (in benign-σ units)")
        ax.set_title(f"Theorem 3.2 verification — α={alpha}, β={beta}, K={K}")
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        fig_path = out_dir / "sigma_ceiling_verification.png"
        plt.savefig(fig_path, dpi=120)
        print(f"Saved: {fig_path}")
    except Exception as e:
        print(f"(skipped plot: {e})")


if __name__ == "__main__":
    main()
