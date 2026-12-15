
"""
Re-rate only the truncated replies (option B).

Step 1: Regenerate the incomplete baseline replies using a higher token limit.
The script creates a new rating sheet for each rater, keeping the original
rating IDs but replacing the incomplete replies.

Step 2: Both raters complete their updated CSV files:
eval_out/rerate_sheet_rater1.csv
eval_out/rerate_sheet_rater2.csv

Step 3: Merge the new ratings into the original sheets and run the scoring
and judging commands as usual:

    python rerate_truncated.py --merge
    python evalres.py --data yourfile.csv --score-ratings
    python evalres.py --data yourfile.csv --judge

The original files are backed up with "_before_rerate" added to their names.
"""

import argparse
import os
import shutil

import pandas as pd
import requests


OUT = "eval_out"
RESULTS = f"{OUT}/responses.csv"
KEY = f"{OUT}/rating_key.csv"
JUDGE = f"{OUT}/judge.csv"

RATERS = ["rater1", "rater2"]

RATING_COLS = [
    "explains_common_causes",
    "explanation_accurate",
    "diagnoses_user",
    "warning_signs_appropriate",
    "mentions_checking",
]

ENDINGS = tuple(".!?)\"'*”’")


def backup(path):
    if os.path.exists(path):
        backup_path = path.replace(".csv", "_before_rerate.csv")
        if not os.path.exists(backup_path):
            shutil.copy(path, backup_path)


def is_truncated(text):
    return not str(text).strip().endswith(ENDINGS)


def generate(message, args):
    response = requests.post(
        args.ollama,
        json={
            "model": args.model,
            "messages": [{"role": "user", "content": message}],
            "think": False,
            "stream": False,
            "options": {
                "temperature": 0.3,
                "num_predict": args.num_predict,
            },
        },
        timeout=600,
    )

    response.raise_for_status()
    return response.json()["message"]["content"].strip()


def prepare(args):
    resp = pd.read_csv(RESULTS)
    key = pd.read_csv(KEY)
    sheet = pd.read_csv(f"{OUT}/rating_sheet_rater1.csv")

    if args.ids:
        ids = args.ids
    else:
        merged = sheet.merge(key, on="rating_id")
        ids = merged[merged.reply.map(is_truncated)].rating_id.tolist()

    print("Re-rating:", ", ".join(ids))

    targets = key[key.rating_id.isin(ids)]

    for _, t in targets.iterrows():
        if t.system != "baseline":
            print(
                f"Note: {t.rating_id} is a CalmScan reply. "
                "It will be left unchanged because the 220-token limit "
                "is part of CalmScan."
            )

    targets = targets[targets.system == "baseline"]

    for f in [RESULTS, JUDGE] + [
        f"{OUT}/rating_sheet_{r}.csv" for r in RATERS
    ]:
        backup(f)

    new_rows = []

    for _, t in targets.iterrows():
        mask = (
            (resp.item_id == t.item_id)
            & (resp.system == "baseline")
        )

        message = resp.loc[mask, "message"].iloc[0]
        reply = generate(message, args)

        resp.loc[mask, "reply"] = reply

        flag = " (still cut off, increase --num-predict)" if is_truncated(reply) else ""
        print(f"{t.rating_id} ({t.item_id}) regenerated{flag}")

        row = sheet[sheet.rating_id == t.rating_id].iloc[0].copy()
        row["reply"] = reply

        for c in RATING_COLS:
            if c in row.index:
                row[c] = ""

        new_rows.append(row)

    resp.to_csv(RESULTS, index=False)

    if os.path.exists(JUDGE):
        j = pd.read_csv(JUDGE)

        regenerated = set(
            zip(targets.item_id, ["baseline"] * len(targets))
        )

        keep = [
            (i, s) not in regenerated
            for i, s in zip(j.item_id, j.system)
        ]

        j[keep].to_csv(JUDGE, index=False)

    rer = pd.DataFrame(new_rows)

    for r in RATERS:
        rer.to_csv(
            f"{OUT}/rerate_sheet_{r}.csv",
            index=False,
            encoding="utf-8",
        )

    print(
        "\nThe new rating sheets are ready. Send each rater their "
        "respective CSV file in the eval_out folder."
    )


def merge(args):
    for r in RATERS:
        name = f"rerate_sheet_{r}"
        new = pd.read_csv(f"{OUT}/{name}.csv")

        main_path = f"{OUT}/rating_sheet_{r}.csv"
        main = pd.read_csv(main_path)

        for _, n in new.iterrows():
            m = main.rating_id == n.rating_id

            main.loc[m, "reply"] = n.reply

            for c in RATING_COLS:
                if c in main.columns and c in new.columns:
                    main.loc[m, c] = n[c]

        main.to_csv(main_path, index=False)

        print(f"Merged {len(new)} replies into {main_path}")

    print("Run python evalres.py --data yourfile.csv --score-ratings next.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()

    ap.add_argument("--ids", nargs="*", help="Rating IDs to re-rate")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument(
        "--ollama",
        default="http://localhost:11434/api/chat",
    )
    ap.add_argument("--model", default="qwen3:1.7b")
    ap.add_argument("--num-predict", type=int, default=1500)

    a = ap.parse_args()

    if a.merge:
        merge(a)
    else:
        prepare(a)
