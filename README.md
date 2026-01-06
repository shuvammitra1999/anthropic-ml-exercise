# anthropic-ml-exercise

This repository contains the solution for the technical exercise. Part 1 implements sentiment analysis with attention visualization using a transformer-based classifier.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Part 1: Sentiment Analysis (SST-2)

Note: This uses Hugging Face `datasets` and `transformers` to download SST-2 and the pretrained model on first run.
SST-2 test labels are hidden, so the validation split is used as a proxy test set.

### Train

```bash
python part1_implementation/train.py --config part1_implementation/config.yaml
```

### Resume from checkpoint

```bash
python part1_implementation/train.py --config part1_implementation/config.yaml --resume
```

### Evaluate + attention visualization

```bash
python part1_implementation/evaluate.py --config part1_implementation/config.yaml
```

### Artifacts and outputs

- Checkpoints (external link): https://drive.google.com/drive/folders/1z3wtab_ZQo57gonG2w17XwID5O7Dw8oo?usp=sharing
- Metrics: `part1_implementation/outputs/test_metrics.json`
- Error analysis: `part1_implementation/outputs/error_analysis.json`
- Edge cases: `part1_implementation/outputs/edge_cases.json`
- Attention heatmaps: `part1_implementation/outputs/attn/`
- TensorBoard logs: `part1_implementation/runs/`

### Ablation

To disable word dropout, set `ablation.disable_word_dropout: true` in `part1_implementation/config.yaml` and rerun train + evaluate.

### TensorBoard

```bash
tensorboard --logdir part1_implementation/runs
```

### Reproducibility

- Set `seed` in `part1_implementation/config.yaml`.
- Environment: Python 3.10+, PyTorch 2.0+, Transformers 4.40+.

## Part 2: Research Analysis

- Report: `part2_research_analysis/technical_document.pdf`

## Part 3: Code Review

- Review: `part3_code_review/review.md`
- Refactor: `part3_code_review/improved_code.py`

## Bonus: Scaling Laws (Optional)

- Notebook: `bonus_scaling_laws/scaling_analysis.ipynb`
- Notes: `bonus_scaling_laws/analysis.md`

## Repository Structure

```
anthropic-ml-exercise/
├── README.md
├── requirements.txt
├── part1_implementation/
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── config.yaml
│   └── report.md
├── part2_research_analysis/
│   └── technical_document.pdf
├── part3_code_review/
│   ├── review.md
│   └── improved_code.py
├── bonus_scaling_laws/
│   ├── analysis.md
│   └── scaling_analysis.ipynb
```
