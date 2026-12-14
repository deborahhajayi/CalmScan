from pathlib import Path
import pandas as pd

# File paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "combined_results"

# Load existing evaluation posts
initial = pd.read_csv(DATA_DIR / "evaluation_posts.csv")
extended = pd.read_csv(DATA_DIR / "extended_evaluation_posts.csv")

posts = pd.concat([initial, extended], ignore_index=True)

# Load combined classifier evaluation results
results = pd.read_csv(
    RESULTS_DIR / "classifier_evaluation_results.csv"
)

# Retain posts included in the binary classifier evaluation
df = posts.merge(results, on="id", validate="one_to_one")

print("Available posts:", len(df))

# Calculate message lengths
df["char_count"] = df["text"].str.len()

# Determine length thresholds using tertiles
short_threshold = int(df["char_count"].quantile(1 / 3))
medium_threshold = int(df["char_count"].quantile(2 / 3))

print("Short threshold:", short_threshold)
print("Medium threshold:", medium_threshold)

# Assign message length categories
df["length_group"] = pd.cut(
    df["char_count"],
    bins=[0, short_threshold, medium_threshold, float("inf")],
    labels=["short", "medium", "long"]
)

print("\nAvailable posts by length category:")
print(df["length_group"].value_counts(sort=False))

# Sample equally across length groups and predicted categories
samples = []

for group in ["short", "medium", "long"]:
    for label in ["normal_health_concern", "health_related_worry"]:

        subset = df[
            (df["length_group"] == group) &
            (df["bart_label"] == label)
        ]

        sample = subset.sample(n=5, random_state=46)
        samples.append(sample)

# Combine selected posts
efficiency_sample = pd.concat(samples, ignore_index=True)

# Retain relevant columns
efficiency_sample = efficiency_sample[
    [
        "id",
        "year",
        "text",
        "char_count",
        "length_group",
        "llm_label",
        "bart_label"
    ]
]

# Verify sample
assert len(efficiency_sample) == 30
assert efficiency_sample["id"].is_unique

# Save efficiency evaluation dataset
output_path = DATA_DIR / "efficiency_posts.csv"

efficiency_sample.to_csv(output_path, index=False)

print("\nSample distribution:")
print(pd.crosstab(
    efficiency_sample["length_group"],
    efficiency_sample["bart_label"]
))

print("\nTotal sampled posts:", len(efficiency_sample))
print("Dataset saved to:", output_path)