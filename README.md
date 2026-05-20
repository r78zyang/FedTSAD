# Reproducibility Package — σ-Bounded Robustness in Federated TS-AD

**Paper**: σ-Bounded Robustness in Federated Time-Series Anomaly Detection
**Authors**: Jingjing Yang, Xia Zhao (Hebei North University)
**Submitted to**: ICDM 2026 Applied Track

This package reproduces every numerical claim in the paper.

## Contents

```
reproducibility_pkg/
├── code/                                  # Training, evaluation, analysis scripts
│   ├── attacks/                           # Attack implementations
│   │   ├── drift_mimicking.py             # 4 direction strategies (anti_drift, drift_eigenvector, random_*)
│   │   ├── gaussian.py                    # A0 baseline noise attack
│   │   └── sign_flip.py                   # A0 baseline sign-flip attack
│   ├── data/                              # Dataset loaders (SMD, PSM, MSL)
│   ├── fl/                                # Federated learning loop
│   │   ├── server.py                      # Synchronous FL server
│   │   ├── client.py                      # Local SGD client
│   │   └── aggregators.py                 # FedAvg / Median / Trimmed-Mean / Krum
│   ├── models/                            # LSTM-AE backbone + USAD (preserved)
│   ├── scripts/
│   │   ├── run_w1_lstmae.py               # W1 baseline (3 aggs × 3 attacks)
│   │   ├── run_w2_pareto_scan.py          # W2 anti-drift Pareto + W3 robust agg
│   │   ├── measure_sigma_benign.py        # σ-Ceiling §7.6 measurement
│   │   ├── verify_theorem_3_2.py          # Theorem 3.2 1-D Monte-Carlo verification
│   │   └── plot_*.py                      # Figure generation
│   ├── tests/                             # unit tests (pytest; CPU, synthetic data)
│   ├── configs/base.yaml                  # All hyperparameters
│   ├── evaluation.py, utils.py            # AUC scoring + seed helpers
│   └── requirements.txt                   # PyTorch 2.5.1+cu121, numpy, scipy
├── per_seed_logs/                         # Per-cell run_log.json + σ measurement
│   ├── matrix-lstmae-*/cell-*.json        # W1 baseline (9 cells)
│   ├── pareto-*-anti_drift_*/             # W2 anti-drift Pareto (8 ε points)
│   ├── pareto-*-w3_*_eps10/               # W3 robust agg × ε=10 (Median/TM/Krum)
│   ├── pareto-*-seed[12]_*/               # Multi-seed (seeds 1, 2) cells
│   ├── pareto-*-psm_*/                    # PSM cross-dataset cells
│   ├── sigma-smd-s0-*.json                # σ measurement on SMD (10 rounds)
│   ├── sigma-psm-s0-*.json                # σ measurement on PSM (10 rounds)
│   ├── verify_theorem_3_2.json            # 1-D ceiling verification (placement sweep)
│   └── sigma_ceiling_verification.png     # σ-ceiling verification plot (supplementary; not a paper figure)
└── README.md
```

## Environment

- Python 3.10+
- PyTorch 2.5.1 + CUDA 12.1
- 1 NVIDIA RTX 3090 Ti (24 GB VRAM)
- numpy, scipy

```bash
pip install torch==2.5.1 numpy scipy
```

## Datasets

Public benchmarks. Download from:

- **SMD**: https://github.com/NetManAIOps/OmniAnomaly (28 industrial machines × 38 features)
- **PSM**: https://github.com/eBay/RANSynCoders (132K rows × 25 features, partitioned into 28 chronological client chunks)

Set environment variables:

```bash
export SMD_ROOT=/path/to/OmniAnomaly/ServerMachineDataset
export PSM_ROOT=/path/to/RANSynCoders/data
# (the configs read ${SMD_ROOT} / ${PSM_ROOT}; or edit configs/base.yaml directly)
```

## Reproducing Main Results

### Theorem 3.1 (FedAvg phase transition, §7.3)

```bash
# 8 ε points × FedAvg; attack direction (anti_drift) is the configs/base.yaml default
python scripts/run_w2_pareto_scan.py --aggregator fedavg \
  --epsilons 0.1,0.25,0.5,1,2,5,10,20 --seeds 0
```

Reproduces Fig. 3a SMD anti-drift Pareto. Multi-seed cells (seeds 1, 2) at ε ∈ {5, 10}:

```bash
for s in 1 2; do
  for e in 5 10; do
    python scripts/run_w2_pareto_scan.py --aggregator fedavg --epsilons $e --seeds $s
  done
done
```

### σ-Ceiling: robust aggregators interrupt the phase transition (§7.4)

```bash
# Robust aggregators × ε=10 (anti_drift direction from config)
for agg in median trimmed_mean krum; do
  python scripts/run_w2_pareto_scan.py --aggregator $agg --epsilons 10 --seeds 0
done
```

Reproduces Table 5 (|ΔAUC| ≤ 0.04 across all three robust aggregators).

### σ-Ceiling empirical verification (§7.6)

```bash
python scripts/measure_sigma_benign.py --datasets smd,psm --rounds 10 --seed 0
```

Reproduces ρ_∥ = 0.017 (SMD) and 0.0075 (PSM) from round 5 onward.

### Theorem 3.2 Gaussian-case Monte-Carlo verification (Corollary 3.2a, §7.6)

```bash
python scripts/verify_theorem_3_2.py
```

Sweeps malicious placement v ∈ [-5, +5] in benign-σ units; confirms saturation max ≈ 0.428σ vs population 0.424σ (the ≈0.4% gap is consistent with the O(√(log(1/δ)/K)) finite-K correction at K=1000).

### PSM cross-dataset replication (§7.6)

```bash
# Anti-drift Pareto on PSM (direction from config)
python scripts/run_w2_pareto_scan.py --dataset psm --aggregator fedavg \
  --epsilons 1,5,10 --seeds 0
# Robust agg on PSM at ε=10
for agg in median trimmed_mean krum; do
  python scripts/run_w2_pareto_scan.py --dataset psm --aggregator $agg --epsilons 10 --seeds 0
done
```

## Key Hyperparameters (Section 6 / configs/base.yaml)

| Component | Hyperparameter | Value |
|-----------|---------------|-------|
| LSTM-AE backbone | hidden / dropout | 64 / 0 |
| | window / stride | 5 / 1 |
| Optimization | Adam lr / batch / local_epochs | 1e-3 / 128 / 5 |
| Federated rounds | T | 30 |
| Trimmed-Mean | trim_ratio β | 0.2 |
| Krum | f / k | 6 / 20 |
| Attacker fraction | α | 0.2 (default) / 0.3 (validation) |

## Per-cell log format

Each `run_log.json` contains:
- `result`: {backbone, aggregator, attack, seed, malicious_ratio, malicious_indices, rounds, global_auc, auc_trajectory, per_client_auc, train_seconds, device}
- `config`: full snapshot of `configs/base.yaml` plus CLI overrides

## σ-measurement log format

Each `sigma-*.json` contains:
- `per_round`: list of {round, K, D, mu_l2, sigma_l2, ratio_l2, sigma_along_mu, proj_ratio, ...}
- `from_round5_aggregate`: {ratio_l2_pooled, ratio_l2_avg_per_round, proj_ratio_avg_per_round}

## Contact

Questions: landryyang@hebeinu.edu.cn (Jingjing Yang) or dear_xiaxiazhao@163.com (Xia Zhao)
