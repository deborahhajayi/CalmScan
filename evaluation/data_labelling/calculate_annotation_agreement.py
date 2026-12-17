
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
LABELS = ["normal_health_concern", "health_related_worry", "uncertain", "out_of_scope"]
BINARY_LABELS = LABELS[:2]


def load_labels(filename, column, name):
    df = pd.read_csv(DATA_DIR / filename, dtype={"id": str})[["id", column]].copy()
    df = df.rename(columns={column: name})
    df[name] = df[name].str.strip().str.lower().replace({"oos": "out_of_scope"})
    if len(df) != 30 or df["id"].isna().any() or df["id"].duplicated().any():
        raise ValueError(f"{filename}: expected 30 unique, non-missing post IDs")
    if not df[name].isin(LABELS).all():
        raise ValueError(f"{filename}: missing or unexpected classification labels")
    return df


def match_posts(a, b):
    if set(a["id"]) != set(b["id"]):
        raise ValueError("Annotation files contain different post IDs")
    return a.merge(b, on="id", validate="one_to_one")


def main():
    a = load_labels("human_annotations/validation_human_annotator1.csv", "Human Label", "annotator_1")
    b = load_labels("human_annotations/validation_human_annotator2.csv", "Human Label", "annotator_2")
    human = match_posts(a, b)
    agree = human["annotator_1"] == human["annotator_2"]

    print("--- HUMAN ANNOTATION AGREEMENT ---")
    counts = pd.DataFrame({
        "Annotator 1": human["annotator_1"].value_counts(),
        "Annotator 2": human["annotator_2"].value_counts(),
    }).reindex(LABELS).fillna(0).astype(int)
    print(counts.to_string())
    print(f"\nTotal posts: {len(human)}")
    print(f"Agreements: {agree.sum()}")
    print(f"Disagreements: {(~agree).sum()}")
    print(f"Percentage agreement: {agree.mean():.2%}")
    print(f"Cohen's kappa: {cohen_kappa_score(human['annotator_1'], human['annotator_2']):.3f}")

    # Annotator 2 was the human reference for the reported LLM comparison.
    models = [
        ("Qwen3 4B", "Initial", "llm_annotations/validation_qwen_annotations.csv"),
        ("Qwen3 4B", "Refined", "llm_annotations/validation_qwen_annotations_v2.csv"),
        ("Gemma3 4B", "Initial", "llm_annotations/validation_gemma_annotations.csv"),
        ("Gemma3 4B", "Refined", "llm_annotations/validation_gemma_annotations_v2.csv"),
    ]
    rows = []
    for model, prompt, filename in models:
        llm = load_labels(filename, "llm_label", "llm_label")
        df = match_posts(b, llm)
        correct = df["annotator_2"] == df["llm_label"]
        binary = df["annotator_2"].isin(BINARY_LABELS)
        rows.append({
            "Model": model,
            "Prompt": prompt,
            "Overall agreement": f"{correct.sum()}/{len(df)} ({correct.mean():.1%})",
            "Binary agreement": f"{correct[binary].sum()}/{binary.sum()} ({correct[binary].mean():.1%})",
        })

    print("\n--- LLM AGREEMENT WITH ANNOTATOR 2 ---")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
