# Code — σ-Bounded Robustness in Federated TS-AD

This directory holds the training / evaluation / analysis code. **For the full reproduction guide
(environment, datasets, and the exact command per paper figure/table), see the package-level
[`../README.md`](../README.md).**

Quick no-GPU sanity check:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest tests/                       # sanity tests on synthetic data (no GPU, no datasets)
python scripts/verify_theorem_3_2.py   # Theorem 3.2 σ-ceiling (1-D Monte Carlo; CPU only)
```

Datasets are read from `${SMD_ROOT}` / `${PSM_ROOT}` (see `../README.md`).

## Layout

```
data/                  SMD / PSM / MSL loaders + federated sharding (env-var roots)
models/lstm_ae.py      LSTM autoencoder backbone (~62K params); usad.py = §7.1 preliminary
fl/
├── server.py          synchronous federated loop
├── client.py          local trainer
└── aggregators.py     FedAvg / Median / Trimmed-Mean / Krum (coordinate-wise)
attacks/               drift-mimicking + gaussian + sign-flip family (Algorithm 1)
configs/               base.yaml (A2 oracle) + _base_ewma.yaml (A1 EWMA)
scripts/               run_w2_pareto_scan.py, measure_sigma_benign.py,
                       verify_theorem_3_2.py, run_w1_lstmae.py, plot_*.py
tests/                 sanity checks (no GPU needed)
results/               JSON output (created on run)
```

## Conventions

- All randomness flows through `seed` in the config (Python / NumPy / PyTorch CPU+CUDA).
- Aggregators operate on state-dict-shaped tensors per coordinate (not flattened).
- Attacks act on **client deltas** (`state_after − state_before`), not on data.
- `ΔAUC = AUC_clean − AUC_attacked` (positive = attack-induced degradation).
- The attack direction (default `anti_drift`) is set in the config, not via a CLI flag.
