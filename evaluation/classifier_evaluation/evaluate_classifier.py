import argparse
import sys
import pandas as pd
from pathlib import Path

# Project and file paths
base_dir = Path(__file__).resolve().parent.parent
project_dir = base_dir.parent

STAGES = {
    "validation": "validation",
    "combined": "combined_evaluation",
}

parser = argparse.ArgumentParser(description="Run BART classification on an evaluation sample.")
parser.add_argument("stage", choices=STAGES)
parser.add_argument("--overwrite", action="store_true")
args = parser.parse_args()
prefix = STAGES[args.stage]
data_path = base_dir / "data" / "samples" / f"{prefix}_posts.csv"
output_path = base_dir / "data" / "bart_predictions" / f"{prefix}_bart_predictions.csv"
if output_path.exists() and not args.overwrite:
    parser.exit(1, f"{output_path} already exists. Use --overwrite only to regenerate it.\n")

# Import the existing CalmScan classifier
sys.path.insert(0, str(project_dir))
from src.zero_shot_detector import detect_health_anxiety

# Load validation dataset
df = pd.read_csv(data_path)

results = []

# Run BART on each Reddit post
for i, row in df.iterrows():

    print(f"Classifying post {i + 1}/{len(df)}...")

    try:
        result = detect_health_anxiety(row["text"])

        prediction = result["prediction"]
        scores = result["scores"]

        # Standardize the classification label
        if prediction == "health_anxiety":
            prediction = "health_related_worry"

        results.append({
            "id": row["id"],
            "year": row["year"],
            "text": row["text"],
            "bart_label": prediction,
            "normal_health_concern_score": scores["normal_health_concern"],
            "health_related_worry_score": scores["health_anxiety"],
            "error": ""
        })

        print("Prediction:", prediction)
        print("Scores:", scores)

    except Exception as error:

        print("Error:", error)

        results.append({
            "id": row["id"],
            "year": row["year"],
            "text": row["text"],
            "bart_label": "",
            "normal_health_concern_score": "",
            "health_related_worry_score": "",
            "error": str(error)
        })

    # Save progress after each prediction
    pd.DataFrame(results).to_csv(output_path, index=False)

print("\nClassification completed.")
print("Results saved to:", output_path)

print("\n--- LABEL DISTRIBUTION ---")
print(pd.DataFrame(results)["bart_label"].value_counts())
