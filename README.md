# edge-haar-conformal-dml-iad

Code for *"Cross-scale Haar reconstruction, finite-sample conformal calibration, and 16-bit floating-point DirectML deployment for edge industrial anomaly detection"*.

## Setup

```bash
pip install -r requirements.txt
```

Download the public datasets and place them under `data/`:
- `data/mvtec_ad/` — https://www.mvtec.com/company/research/datasets/mvtec-ad
- `data/kolektorsdd2/` — https://www.vicos.si/resources/kolektorsdd2/

## Layout

- `src/` — backbone, 2D Haar modules, detector heads, splits, conformal calibration, metrics
- `configs/` — YAML configs for KolektorSDD2 and MVTec AD runs
- `scripts/` — training, baselines, matched controls, conformal MC audits, DirectML FP16 audits

## Quick Start

```bash
python scripts/prepare_data.py
python scripts/train_eval.py --config configs/exp_ksdd2_linear_attn.yaml --seed 42
```

For `exp_15_efficientad_and_dml_audit.py` and `exp_21_latency_variance.py`, place `common.py` from the official EfficientAD repository on `PYTHONPATH`.
