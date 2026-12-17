# CalmScan — Evaluation

This directory contains the datasets, scripts and results for the classifier and computational efficiency evaluation of CalmScan.

## Directory Structure

### `data/`

- `source/` — Cleaned Reddit source dataset.
- `samples/` — Sampled posts used for evaluation.
- `human_annotations/` — Annotations from the two human annotators.
- `llm_annotations/` — Qwen and Gemma reference annotations.
- `bart_predictions/` — BART classification predictions.

### `data_labelling/`

- `sample_posts.py` — Generates the pilot, validation and combined evaluation samples.
- `annotate_posts.py` — Generates LLM-assisted annotations.
- `annotation_prompt.txt` — Final refined annotation prompt.
- `calculate_annotation_agreement.py` — Calculates human and LLM annotation agreement.

### `classifier_evaluation/`

- `evaluate_classifier.py` — Generates BART zero-shot classification predictions.
- `calculate_classifier_metrics.py` — Calculates classification performance metrics.
- `results/` — Classification statistics and figures.

### `efficiency_evaluation/`

- `sample_efficiency_posts.py` — Selects posts for efficiency testing.
- `test_efficiency.py` — Measures execution time, CPU utilization and memory usage.
- `calculate_efficiency_metrics.py` — Calculates efficiency statistics and generates figures.
- `results/` — Original measurements, summary statistics and figures.

## Reproducibility

The original annotations, predictions and efficiency measurements are retained to support reproduction of the reported results without rerunning model inference.

The combined evaluation dataset preserves the original two-stage sampling procedure and random seeds.

Evaluation dependencies are provided in `requirements.txt`.