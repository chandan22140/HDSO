# Reproducibility assets for HadamardQuant (paper revision)

All paper tables/figures are produced by one self-contained script in this
directory; each writes one JSON artifact to `runs/`. Python 3.12.10, NumPy
1.26.4, SciPy 1.11.4, single CPU (no CUDA needed).

## Environment

```
python -c "import numpy, scipy; print(numpy.__version__, scipy.__version__)"
# 1.26.4 1.11.4
```

GloVe embeddings for the ANN experiment (Table `tab:ann`):

```
project/data/glove.6B.100d.txt   # word vectors, one per line, "w x1 ... x100"
```

## Table -> command map

| Table / figure in paper | Command | JSON artifact |
|---|---|---|
| `tab:mse_sweep`    | `python mse_sweep.py`              | `runs/mse_sweep.json` |
| `tab:ks_results`   | `python experiment.py` (runs `ks_beta` sweep) | `runs/ks_sweep.json` |
| `tab:qprod`        | `python qprod_experiment.py`       | `runs/qprod_d256.json` |
| `tab:sparse_study` + `tab:adversarial` | `python structured_inputs_study.py` | `runs/structured_study.json` |
| `tab:ann`          | `python ann_glove.py`              | `runs/ann_glove.json` |
| `tab:runtime`      | `python rotation_benchmark.py`     | `runs/rotation_benchmark.json` |
| `Gamma_b` constants used in `sec:kb_validation` | `python kb_validation.py` | `runs/kb_validation.json` |

## Notes

- Every script fixes a base seed (see its `--help`) and records the Python/NumPy
  versions in the artifact's `meta` block, matching Table `tab:runtime`.
- Non-power-of-2 dimensions: `ann_glove.py` pads `d=100 -> 128` internally and
  reports bits per *original* coordinate as `b * 128/100`. This is the exact
  mechanism analyzed in `sec:non_power_of_2`.
- The `qprod_experiment.py` script implements the actual one-sided TurboQuant
  Q_prod estimator (MSE + QJL residual); the earlier two-sided proxy script is
  retained only for comparison and is *not* the source of Table `tab:qprod`.
