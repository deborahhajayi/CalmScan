
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"

# Combine Qwen annotations
annotations = pd.concat([
    pd.read_csv(DATA_DIR / "evaluation_llm_annotations.csv"),
    pd.read_csv(DATA_DIR / "extended_evaluation_llm_annotations.csv")
], ignore_index=True)

# Combine BART predictions
predictions = pd.concat([
    pd.read_csv(DATA_DIR / "evaluation_bart_predictions.csv"),
    pd.read_csv(DATA_DIR / "extended_evaluation_bart_predictions.csv")
], ignore_index=True)

# Verify datasets
assert len(annotations) == 1300
assert len(predictions) == 1300

assert not annotations["id"].duplicated().any()
assert not predictions["id"].duplicated().any()

assert set(annotations["id"]) == set(predictions["id"])

# Save combined datasets
annotations.to_csv(
    DATA_DIR / "combined_evaluation_llm_annotations.csv",
    index=False
)

predictions.to_csv(
    DATA_DIR / "combined_evaluation_bart_predictions.csv",
    index=False
)

print("Total annotations:", len(annotations))
print("Total predictions:", len(predictions))

print("\n--- QWEN LABEL DISTRIBUTION ---")
print(annotations["llm_label"].value_counts())

print("\n--- BART LABEL DISTRIBUTION ---")
print(predictions["bart_label"].value_counts())

print("\nCombined datasets saved successfully.")
