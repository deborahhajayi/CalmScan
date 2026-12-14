# CalmScan — Evaluation

This directory contains the scripts and results for the functional
and computational efficiency evaluation of CalmScan (Stage 4).

## Evaluation Overview

- **Functional evaluation:** Assesses the BART zero-shot classifier's
  ability to distinguish between normal health concerns (NHC) and
  health-related worry (HRW) using LLM-assisted reference annotations.
- **Efficiency evaluation:** Measures execution time, CPU utilization
  and memory usage across different input message lengths.

## Scripts

### Functional Evaluation

- `sample_posts.py` — Samples Reddit posts for evaluation.
- `annotate_posts.py` — Generates LLM-assisted reference annotations.
- `evaluate_classifier.py` — Generates BART classification predictions.
- `combine_evaluation_results.py` — Combines classifier evaluation results.
- `calculate_classifier_metrics.py` — Calculates classification metrics
  and generates figures.

The annotation guidelines are provided in `annotation_prompt.txt`.

### Efficiency Evaluation

- `sample_efficiency_posts.py` — Selects posts for efficiency testing.
- `test_efficiency.py` — Measures execution time and resource usage.
- `calculate_efficiency_metrics.py` — Calculates efficiency statistics
  and generates figures.

## Requirements

Python dependencies:
- pandas
- requests
- scikit-learn
- matplotlib
- numpy
- scipy
- psutil

Ollama models:
- `qwen3:4b` — Reference annotation
- `gemma3:4b` — Annotation model comparison
- `qwen3:1.7b` — Response generation

The existing CalmScan backend and classifier dependencies are also required.

The cleaned Reddit dataset is expected at
`evaluation/data/combined_posts_cleaned.csv`.

Scripts should be run from the project root. Fixed random seeds are
used for sampling and annotation. Back up existing results before
rerunning experiments.

## Results

- `combined_results/` — Final classifier statistics and figures.
- `efficiency_results/` — Computational efficiency statistics and figures.