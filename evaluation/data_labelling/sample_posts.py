import argparse
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

STAGES = {
    "pilot": "pilot_posts.csv",
    "validation": "validation_posts.csv",
    "combined": "combined_evaluation_posts.csv",
}

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("stage", choices=STAGES)
parser.add_argument(
    "--overwrite",
    action="store_true",
    help="Replace the existing sample CSV."
)
args = parser.parse_args()

output = DATA_DIR / "samples" / STAGES[args.stage]

if output.exists() and not args.overwrite:
    parser.exit(
        1,
        f"{output} already exists. Use --overwrite only if you intend to regenerate it.\n"
    )

# Load and filter the source dataset
df = pd.read_csv(DATA_DIR / "source" / "combined_posts_cleaned.csv")
df["title"] = df["title"].fillna("")
df["selftext"] = df["selftext"].fillna("")
df["text"] = (df["title"] + "\n\n" + df["selftext"]).str.strip()

df = df[
    (df["selftext"].str.strip() != "") &
    (df["text"].str.len() <= 4000)
].copy()

print("Eligible posts before exclusions:", len(df))

# Exclude posts used in earlier samples
excluded = set()

if args.stage in ["validation", "combined"]:
    excluded.update(
        pd.read_csv(DATA_DIR / "samples" / "pilot_posts.csv")["id"]
    )

if args.stage == "combined":
    excluded.update(
        pd.read_csv(DATA_DIR / "samples" / "validation_posts.csv")["id"]
    )

df = df[~df["id"].isin(excluded)]

# Generate the selected sample
if args.stage == "pilot":
    sample = df.sample(n=10, random_state=42)

elif args.stage == "validation":
    sample = df.sample(n=30, random_state=43)

else:
    # Preserve the original two-stage sampling procedure
    initial = df.sample(n=300, random_state=44)

    remaining = df[~df["id"].isin(initial["id"])]
    extended = remaining.sample(n=1000, random_state=45)

    sample = pd.concat([initial, extended], ignore_index=True)

sample = sample[["id", "year", "text"]].copy()

assert sample["id"].is_unique
assert not sample["id"].isin(excluded).any()

if args.stage == "validation":
    for column in ["human_label", "human_markers", "human_notes"]:
        sample[column] = ""

sample.to_csv(output, index=False)

print("Sample size:", len(sample))
print("Saved to:", output)