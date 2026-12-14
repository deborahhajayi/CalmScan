"""Reproduce the four non-overlapping samples used in Stage 4."""
import argparse
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"
STAGES = {
    "pilot": (10, 42, "pilot_posts.csv", []),
    "validation": (30, 43, "validation_posts.csv", ["pilot_posts.csv"]),
    "initial": (300, 44, "evaluation_posts.csv", ["pilot_posts.csv", "validation_posts.csv"]),
    "extended": (1000, 45, "extended_evaluation_posts.csv", ["pilot_posts.csv", "validation_posts.csv", "evaluation_posts.csv"]),
}

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("stage", choices=STAGES)
parser.add_argument("--overwrite", action="store_true", help="Replace the existing sample CSV.")
args = parser.parse_args()
n, seed, filename, previous = STAGES[args.stage]
output = DATA_DIR / filename
if output.exists() and not args.overwrite:
    parser.exit(1, f"{output} already exists. Use --overwrite only if you intend to regenerate it.\n")

df = pd.read_csv(DATA_DIR / "combined_posts_cleaned.csv")
df["title"] = df["title"].fillna("")
df["selftext"] = df["selftext"].fillna("")
df["text"] = (df["title"] + "\n\n" + df["selftext"]).str.strip()
df = df[(df["selftext"].str.strip() != "") & (df["text"].str.len() <= 4000)].copy()
print("Eligible posts before exclusions:", len(df))
excluded = set()
for filename in previous:
    excluded.update(pd.read_csv(DATA_DIR / filename)["id"])
df = df[~df["id"].isin(excluded)]
sample = df.sample(n=n, random_state=seed)[["id", "year", "text"]].copy()
assert sample["id"].is_unique and not sample["id"].isin(excluded).any()
if args.stage == "validation":
    for column in ["human_label", "human_markers", "human_notes"]:
        sample[column] = ""
sample.to_csv(output, index=False)
print("Sample size:", len(sample))
print("Saved to:", output)
