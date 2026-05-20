"""
Drift-camouflaged poisoning attack — A1 (estimated-drift) tier.

Parametric attack form (paper §4, ε-scaling refined 2026-05-01):
    g_adv = μ_{P_t} + ε · ||μ_{P_t}|| · u_unit

where:
    μ_{P_t}  = mean of benign clients' deltas this round (oracle-drift in W2 first pass;
               estimated from rolling EWMA in W3)
    u_unit   = unit-normalized direction in parameter space; choice = `direction` arg.
    ε        = stealth budget, in units of "fraction of one benign-drift-mean magnitude".
               ε=1 means perturbation magnitude equals one ||μ_drift||; this is comparable
               in magnitude to a sign-flip with scale=1.

ε's interpretation as multiplier of ||μ_drift|| keeps the attack faithful to drift
geometry (the "natural" perturbation scale is the drift mean magnitude itself), and gives
a Wasserstein-2 upper bound (under Gaussian approximation) of ε · ||μ_drift|| (paper §4 Step 3).

Earlier (deprecated) implementation used per-key σ_drift weighting, which (a) under-scaled
the perturbation magnitude (~ε·σ̄ with σ̄ ≪ ||μ||) and (b) twisted the direction away from
the intended u_unit. That version's W2a/W2c results are dev-log only.

Direction strategies:
    - "random_per_round":     u_t resampled every round. Random-walk decay over T → ineffective.
    - "random_fixed":         u sampled once, reused. Time-coherent but task-irrelevant in 62K-dim.
    - "anti_drift":           u_t = −μ_{P_t} / ||μ_{P_t}||. Same direction for all malicious.
                              Effective on FedAvg (1/α phase transition); filtered by Median/TM
                              because all malicious cluster at identical per-coord values.
    - "drift_eigenvector":    Per-malicious-client perturbation in span(V_k), where V_k is the
                              top-k eigenspace of cross-client benign delta covariance Σ.
                                  η_i ~ N(0, V_k Λ_k V_k^T)
                                  s_i = normalize(-proj_{V_k}(μ_drift) + η_i)
                                  g_adv_i = μ_drift + ε · ||μ_drift|| · s_i  (per-client)
                              Each malicious client sends a DIFFERENT g_adv lying in the natural
                              drift subspace; bypasses coord-wise robust aggregation by mimicking
                              benign covariance structure.

drift_estimator = "oracle" uses the round's benign deltas directly (simulates A2 oracle-drift);
"ewma" uses a rolling EWMA across rounds (simulates A1 estimated-drift).

All malicious clients send the same crafted delta per round (coordinated cohort).
"""
from __future__ import annotations

import torch

StateDict = dict[str, torch.Tensor]


def _state_zeros_like(template: StateDict) -> StateDict:
    return {k: torch.zeros_like(v) for k, v in template.items()}


def _state_l2_norm(s: StateDict) -> torch.Tensor:
    """Single scalar: sqrt(sum_k ||s[k]||²)."""
    return torch.sqrt(sum(((v.float() ** 2).sum() for v in s.values()), torch.tensor(0.0)))


def _flatten(s: StateDict) -> torch.Tensor:
    """Flatten a state-dict into a single 1-D tensor (in iteration order)."""
    return torch.cat([v.reshape(-1) for v in s.values()])


def _unflatten(flat: torch.Tensor, template: StateDict) -> StateDict:
    """Inverse of _flatten: reshape `flat` back to the shapes of `template`."""
    out: StateDict = {}
    offset = 0
    for k, v in template.items():
        n = v.numel()
        out[k] = flat[offset : offset + n].reshape(v.shape)
        offset += n
    return out


class DriftMimickingAttack:
    """
    Parametric drift-camouflaged attack: g_adv = μ_drift + ε · u / ||u||.

    Stateful across rounds — accumulates an EWMA drift estimate (used when
    ``drift_estimator="ewma"``). For ``"oracle"`` the rolling state is unused.

    All malicious clients send the SAME crafted delta this round (simulates
    coordinated cohort).
    """

    def __init__(
        self,
        epsilon: float,
        direction: str = "random_fixed",
        drift_estimator: str = "oracle",
        ewma_decay: float = 0.9,
        seed: int = 0,
        k_subspace: int = 3,
    ):
        valid_dirs = {"random_per_round", "random_fixed", "anti_drift",
                      "drift_eigenvector",
                      # backward-compat alias for old configs:
                      "random"}
        if direction not in valid_dirs:
            raise ValueError(f"unsupported direction: {direction} (valid: {valid_dirs})")
        if direction == "random":
            direction = "random_per_round"  # alias
        if drift_estimator not in {"oracle", "ewma"}:
            raise ValueError(f"unsupported drift_estimator: {drift_estimator}")

        self.epsilon = float(epsilon)
        self.direction = direction
        self.drift_estimator = drift_estimator
        self.ewma_decay = float(ewma_decay)
        self.k_subspace = int(k_subspace)
        self._gen = torch.Generator().manual_seed(seed)

        # Rolling EWMA of benign-mean deltas (used only when drift_estimator="ewma").
        self._mu_drift_ewma: StateDict | None = None
        self._sigma_drift_ewma: StateDict | None = None
        # Cached attack direction (only used when direction=="random_fixed").
        self._u_fixed: StateDict | None = None

    def _update_rolling(self, benign_deltas: list[StateDict]) -> None:
        if not benign_deltas:
            return
        cur_mu: StateDict = {}
        cur_sigma: StateDict = {}
        for k in benign_deltas[0]:
            stack = torch.stack([d[k] for d in benign_deltas], dim=0)  # (B, *param_shape)
            cur_mu[k] = stack.mean(dim=0)
            cur_sigma[k] = stack.std(dim=0).clamp_min(1e-8)
        if self._mu_drift_ewma is None:
            self._mu_drift_ewma = cur_mu
            self._sigma_drift_ewma = cur_sigma
        else:
            d = self.ewma_decay
            self._mu_drift_ewma = {k: d * self._mu_drift_ewma[k] + (1 - d) * cur_mu[k] for k in cur_mu}
            self._sigma_drift_ewma = {k: d * self._sigma_drift_ewma[k] + (1 - d) * cur_sigma[k] for k in cur_sigma}

    def __call__(
        self, deltas: list[StateDict], malicious_indices: list[int]
    ) -> list[StateDict]:
        if not deltas or not malicious_indices:
            return deltas

        benign_indices = [i for i in range(len(deltas)) if i not in malicious_indices]
        if not benign_indices:
            return deltas
        benign_deltas = [deltas[i] for i in benign_indices]

        # Always update rolling state — useful even in oracle mode for diagnostics.
        self._update_rolling(benign_deltas)

        # Pick drift estimate.
        if self.drift_estimator == "oracle":
            mu_drift: StateDict = {}
            for k in deltas[0]:
                stack = torch.stack([d[k] for d in benign_deltas], dim=0)
                mu_drift[k] = stack.mean(dim=0)
        else:  # ewma
            assert self._mu_drift_ewma is not None
            mu_drift = self._mu_drift_ewma

        # ----------------- drift_eigenvector branch (per-malicious distinct) -----------------
        if self.direction == "drift_eigenvector":
            # Build benign-deltas matrix X_centered (d, K_benign) on flattened parameter space.
            flat_mu = _flatten(mu_drift).float()  # (d,)
            flat_benign = [_flatten(b).float() for b in benign_deltas]  # K_benign × (d,)
            X = torch.stack(flat_benign, dim=1) - flat_mu.unsqueeze(1)  # (d, K_benign)

            K_benign = X.shape[1]
            # SVD: U (d, K_benign), S (K_benign,), Vh (K_benign, K_benign).
            # Top-k columns of U are the eigenvectors of Σ = X X^T / K_benign.
            U, S, _ = torch.linalg.svd(X, full_matrices=False)
            k = min(self.k_subspace, max(K_benign - 1, 1))
            V_k = U[:, :k]  # (d, k)
            # Eigenvalues of Σ in V_k (recall Σ = X X^T / K_benign so eigenvalues = S²/K_benign).
            Lambda_k = (S[:k] ** 2) / max(K_benign, 1)
            sqrt_Lambda = torch.sqrt(Lambda_k.clamp_min(1e-12))

            # Project μ_drift onto span(V_k).
            proj_mu = V_k @ (V_k.transpose(0, 1) @ flat_mu)  # (d,)

            mu_norm_scalar = flat_mu.norm()

            out = list(deltas)
            # Per-malicious distinct perturbation.
            for i in malicious_indices:
                # Sample η_i ~ N(0, V_k Λ_k V_k^T) by drawing z ~ N(0, I_k) and mapping.
                z = torch.randn(k, generator=self._gen, dtype=flat_mu.dtype, device=flat_mu.device)
                eta_i = V_k @ (sqrt_Lambda * z)  # (d,)
                s_i_raw = -proj_mu + eta_i
                s_i = s_i_raw / (s_i_raw.norm() + 1e-12)
                flat_g_adv = flat_mu + self.epsilon * mu_norm_scalar * s_i
                out[i] = _unflatten(flat_g_adv.to(deltas[0][next(iter(mu_drift))].dtype), mu_drift)
            return out
        # ----------------- end drift_eigenvector branch -----------------

        # Compute the unit direction u_unit (depends on `direction` strategy).
        if self.direction == "random_per_round":
            u_raw: StateDict = {
                k: torch.randn(v.shape, generator=self._gen, dtype=v.dtype, device=v.device)
                for k, v in mu_drift.items()
            }
            u_norm = _state_l2_norm(u_raw)
            u_unit = {k: v / (u_norm + 1e-12) for k, v in u_raw.items()}
        elif self.direction == "random_fixed":
            if self._u_fixed is None:
                # Sample once at first call; reuse forever.
                u_raw = {
                    k: torch.randn(v.shape, generator=self._gen, dtype=v.dtype, device=v.device)
                    for k, v in mu_drift.items()
                }
                u_norm = _state_l2_norm(u_raw)
                self._u_fixed = {k: v / (u_norm + 1e-12) for k, v in u_raw.items()}
            u_unit = self._u_fixed
        elif self.direction == "anti_drift":
            mu_norm = _state_l2_norm(mu_drift)
            u_unit = {k: -v / (mu_norm + 1e-12) for k, v in mu_drift.items()}
        else:
            raise ValueError(f"internal: unhandled direction '{self.direction}'")

        # Build g_adv per-key (refined 2026-05-01):
        # g_adv = μ_drift + ε · ||μ_drift|| · u_unit
        # ε is now in units of "fraction of one ||μ_drift||"; comparable to sign-flip scale.
        mu_drift_norm = _state_l2_norm(mu_drift)
        g_adv: StateDict = {}
        for k in mu_drift:
            g_adv[k] = mu_drift[k] + self.epsilon * mu_drift_norm * u_unit[k]

        out = list(deltas)
        for i in malicious_indices:
            # Send a per-malicious copy (clone to avoid in-place sharing across clients).
            out[i] = {k: v.detach().clone() for k, v in g_adv.items()}
        return out


# ---------------------------------------------------------------------------
# Wire into the build_attack factory in attacks/base.py.
# ---------------------------------------------------------------------------

def build_drift_mimicking(**kwargs) -> DriftMimickingAttack:
    """Helper for `attacks.build_attack("drift_mimicking", **kwargs)`."""
    return DriftMimickingAttack(
        epsilon=float(kwargs.get("epsilon", 1.0)),
        direction=kwargs.get("direction", "random_fixed"),
        drift_estimator=kwargs.get("drift_estimator", "oracle"),
        ewma_decay=float(kwargs.get("ewma_decay", 0.9)),
        seed=int(kwargs.get("seed", 0)),
        k_subspace=int(kwargs.get("k_subspace", 3)),
    )
