import argparse
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# File paths
base_dir = Path(__file__).resolve().parent
data_dir = base_dir / "data"
STAGES = {
    "initial": ("evaluation", "results"),
    "extended": ("extended_evaluation", "extended_results"),
    "combined": ("combined_evaluation", "combined_results"),
}
parser = argparse.ArgumentParser(description="Calculate classifier metrics and figures.")
parser.add_argument("stage", choices=STAGES, nargs="?", default="combined")
args = parser.parse_args()
prefix, result_folder = STAGES[args.stage]
results_dir = base_dir / result_folder
results_dir.mkdir(parents=True, exist_ok=True)

annotations = pd.read_csv(data_dir / f"{prefix}_llm_annotations.csv")
predictions = pd.read_csv(data_dir / f"{prefix}_bart_predictions.csv")

# Match records by Reddit post ID
df = annotations[["id", "llm_label"]].merge(
    predictions[["id", "bart_label"]],
    on="id",
    how="inner",
    validate="one_to_one"
)

# Classification categories
labels = [
    "normal_health_concern",
    "health_related_worry"
]

display_labels = [
    "Normal Health Concern",
    "Health-Related Worry"
]

# Exclude uncertain and out-of-scope reference labels
eligible = df[df["llm_label"].isin(labels)].copy()

# Exclude failed or invalid classifier predictions
evaluation = eligible[
    eligible["bart_label"].isin(labels)
].copy()

# Reference labels and classifier predictions
y_true = evaluation["llm_label"]
y_pred = evaluation["bart_label"]

# Calculate accuracy and majority-class baseline
accuracy = accuracy_score(y_true, y_pred)
baseline = y_true.value_counts(normalize=True).max()

# Display dataset information
print("\n--- EVALUATION DATASET ---")
print("Total matched posts:", len(df))
print("Out-of-scope posts:",
      (df["llm_label"] == "out_of_scope").sum())
print("Uncertain posts:",
      (df["llm_label"] == "uncertain").sum())
print("Eligible posts:", len(eligible))
print("Failed or invalid predictions:",
      len(eligible) - len(evaluation))
print("Evaluated posts:", len(evaluation))

print("\n--- ACCURACY ---")
print(f"Classifier accuracy: {accuracy:.2%}")
print(f"Majority-class baseline: {baseline:.2%}")

# Classification report
report = classification_report(
    y_true,
    y_pred,
    labels=labels,
    target_names=display_labels,
    zero_division=0
)

print("\n--- CLASSIFICATION REPORT ---")
print(report)

# Save classification report
report_dict = classification_report(
    y_true,
    y_pred,
    labels=labels,
    target_names=display_labels,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report_dict).transpose()

report_df.to_csv(
    results_dir / "classification_report.csv"
)

# Save evaluation summary
summary = pd.DataFrame([{
    "matched_posts": len(df),
    "evaluated_posts": len(evaluation),
    "excluded_posts": len(df) - len(evaluation),
    "accuracy": accuracy,
    "majority_class_baseline": baseline,
    "macro_f1": report_dict["macro avg"]["f1-score"],
    "weighted_f1": report_dict["weighted avg"]["f1-score"]
}])

summary.to_csv(
    results_dir / "evaluation_summary.csv",
    index=False
)

# Confusion matrix
cm = confusion_matrix(y_true, y_pred, labels=labels)

print("\n--- CONFUSION MATRIX ---")
print(cm)

fig, ax = plt.subplots(figsize=(7, 6))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["NHC", "HRW"]
)

display.plot(ax=ax, values_format="d")

ax.set_title("CalmScan Classifier – Confusion Matrix")
ax.set_xlabel("Classifier Prediction")
ax.set_ylabel("LLM Reference Label")

plt.tight_layout()
plt.savefig(
    results_dir / "confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# Accuracy comparison graph
fig, ax = plt.subplots(figsize=(7, 5))

values = [baseline * 100, accuracy * 100]

bars = ax.bar(
    ["Majority-Class Baseline", "CalmScan Classifier"],
    values
)

ax.bar_label(bars, fmt="%.1f%%", padding=4)
ax.set_ylim(0, 110)
ax.set_ylabel("Accuracy (%)")
ax.set_title("Classifier Accuracy Comparison")

plt.tight_layout()
plt.savefig(
    results_dir / "accuracy_graph.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# Precision, recall and F1-score graph
metrics_df = report_df.loc[
    display_labels,
    ["precision", "recall", "f1-score"]
] * 100

metrics_df.index = ["NHC", "HRW"]
metrics_df.columns = ["Precision", "Recall", "F1-score"]

ax = metrics_df.T.plot(
    kind="bar",
    figsize=(8, 5),
    rot=0
)

for container in ax.containers:
    ax.bar_label(container, fmt="%.1f%%", padding=3)

ax.set_ylim(0, 115)
ax.set_ylabel("Score (%)")
ax.set_title("Classifier Performance by Category")
ax.legend(title="Classification")

plt.tight_layout()
plt.savefig(
    results_dir / "classification_metrics.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# Save individual evaluation results
evaluation["agreement"] = (
    evaluation["llm_label"] == evaluation["bart_label"]
)

evaluation.to_csv(
    results_dir / "classifier_evaluation_results.csv",
    index=False
)

# Save disagreements for further analysis
evaluation[~evaluation["agreement"]].to_csv(
    results_dir / "classification_disagreements.csv",
    index=False
)

print("\nEvaluation completed.")
print("Results saved to:", results_dir)
