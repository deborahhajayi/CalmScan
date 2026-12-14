import argparse
import pandas as pd
import requests
import json
import time
from pathlib import Path

# File paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

STAGES = {
    "pilot": ("pilot_posts.csv", "pilot_annotations_v3.csv"),
    "validation": ("validation_posts.csv", "validation_llm_annotations_v4.csv"),
    "initial": ("evaluation_posts.csv", "evaluation_llm_annotations.csv"),
    "extended": ("extended_evaluation_posts.csv", "extended_evaluation_llm_annotations.csv"),
}
parser = argparse.ArgumentParser(description="Annotate an evaluation sample using Ollama.")
parser.add_argument("stage", choices=STAGES)
parser.add_argument("--model", choices=["qwen3:4b", "gemma3:4b"], default="qwen3:4b")
parser.add_argument("--prompt", type=Path, default=BASE_DIR / "annotation_prompt.txt")
parser.add_argument("--output", type=Path, help="Optional alternative output CSV (e.g. for a different prompt version).")
args = parser.parse_args()
MODEL = args.model
input_name, output_name = STAGES[args.stage]
if MODEL == "gemma3:4b":
    output_name = "validation_gemma_annotations_v2.csv" if args.stage == "validation" else f"{args.stage}_gemma_annotations.csv"
INPUT_FILE = DATA_DIR / input_name
OUTPUT_FILE = args.output or DATA_DIR / output_name
PROMPT_FILE = args.prompt
URL = "http://localhost:11434/api/chat"
MAX_RETRIES = 3

# Load posts and annotation prompt
df = pd.read_csv(INPUT_FILE, dtype={"id": str})

system_prompt = PROMPT_FILE.read_text(encoding="utf-8")

# Load previously completed annotations if resuming
if OUTPUT_FILE.exists():
    results = pd.read_csv(
        OUTPUT_FILE, dtype={"id": str}
    ).to_dict("records")

    existing_ids = [str(row["id"]) for row in results]
    if len(existing_ids) != len(set(existing_ids)) or not set(existing_ids).issubset(set(df["id"])):
        raise ValueError("Existing output contains duplicate IDs or IDs outside the selected sample.")

    completed_ids = {
        str(row["id"])
        for row in results
        if pd.isna(row.get("error"))
        and row.get("llm_label") in [
            "normal_health_concern",
            "health_related_worry",
            "out_of_scope",
            "uncertain"
        ]
    }
else:
    results = []
    completed_ids = set()

remaining = df[~df["id"].isin(completed_ids)]

print("Total posts:", len(df))
print("Previously completed:", len(completed_ids))
print("Remaining posts:", len(remaining))

start_time = time.time()

# Annotate remaining posts
for i, (_, row) in enumerate(remaining.iterrows(), start=1):

    annotation = None
    error = None

    for attempt in range(MAX_RETRIES):
        try:
            response = requests.post(
                URL,
                json={
                    "model": MODEL,
                    "messages": [
                        {
                            "role": "system",
                            "content": system_prompt
                        },
                        {
                            "role": "user",
                            "content": row["text"]
                        }
                    ],
                    **({"think": False} if MODEL == "qwen3:4b" else {}),
                    "stream": False,
                    "format": "json",
                    "options": {
                        "temperature": 0,
                        "seed": 42
                    }
                },
                timeout=180
            )

            response.raise_for_status()

            content = response.json()["message"]["content"]
            annotation = json.loads(content)

            if annotation.get("label") not in [
                "normal_health_concern",
                "health_related_worry",
                "out_of_scope",
                "uncertain"
            ]:
                raise ValueError("Invalid annotation label")

            error = None
            break

        except Exception as e:
            annotation = None
            error = str(e)
            print(f"Attempt {attempt + 1} failed: {error}")

            if attempt < MAX_RETRIES - 1:
                time.sleep(5)

    if annotation is None:
        annotation = {}

    # Remove previous failed record if retrying
    results = [
        r for r in results
        if str(r["id"]) != str(row["id"])
    ]

    results.append({
        "id": row["id"],
        "year": row["year"],
        "text": row["text"],
        "llm_label": annotation.get("label"),
        "markers": json.dumps(
            annotation.get("markers", []),
            ensure_ascii=False
        ),
        "evidence": json.dumps(
            annotation.get("evidence", []),
            ensure_ascii=False
        ),
        "justification": annotation.get("justification"),
        "error": error
    })

    # Save after every post using an atomic replacement
    temp_file = OUTPUT_FILE.with_suffix(".tmp")
    pd.DataFrame(results).to_csv(temp_file, index=False)
    temp_file.replace(OUTPUT_FILE)

    # Estimate remaining runtime
    elapsed = time.time() - start_time
    average_time = elapsed / i
    remaining_time = average_time * (len(remaining) - i)

    print(
        f"[{len(completed_ids) + i}/{len(df)}] "
        f"{annotation.get('label', 'ERROR')} | "
        f"Avg: {average_time:.1f}s/post | "
        f"ETA: {remaining_time / 3600:.2f} hours",
        flush=True
    )

# Final summary
results_df = pd.DataFrame(results)

print("\n--- ANNOTATION DISTRIBUTION ---")
print(results_df["llm_label"].value_counts(dropna=False))

print("\nFailed annotations:",
      results_df["error"].notna().sum())

print("\nResults saved to:", OUTPUT_FILE)
