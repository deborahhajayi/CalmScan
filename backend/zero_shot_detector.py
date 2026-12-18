
from transformers import pipeline

print("Loading zero-shot classification model...")

classifier = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli"
)

print("Model loaded successfully!")

CANDIDATE_LABELS = [
    "a person asking an ordinary question about a health symptom",
    "a person expressing excessive worry about their health, "
    "such as repeatedly checking symptoms or fearing serious illness"
]

LABEL_MAPPING = {
    CANDIDATE_LABELS[0]: "normal_health_concern",
    CANDIDATE_LABELS[1]: "health_anxiety"
}

# Initial thresholds. These must be tuned using annotated evaluation data.
CONFIDENCE_THRESHOLD = 0.60
MARGIN_THRESHOLD = 0.10


def detect_health_anxiety(text):

    result = classifier(
        text,
        candidate_labels=CANDIDATE_LABELS,
        hypothesis_template="This message is {}."
    )

    # Map BART labels to our original category names
    scores = {
        LABEL_MAPPING[label]: float(score)
        for label, score in zip(
            result["labels"],
            result["scores"]
        )
    }

    # Highest and second-highest scores
    sorted_scores = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    predicted_label = sorted_scores[0][0]
    confidence = sorted_scores[0][1]
    second_score = sorted_scores[1][1]

    # Difference between the two classification scores
    margin = confidence - second_score

    # Determine whether the prediction is sufficiently clear
    is_uncertain = (
        confidence < CONFIDENCE_THRESHOLD
        or margin < MARGIN_THRESHOLD
    )

    prediction = "uncertain" if is_uncertain else predicted_label

    return {
        "prediction": prediction,
        "predicted_label": predicted_label,
        "scores": scores,
        "confidence": confidence,
        "margin": margin,
        "needs_clarification": is_uncertain
    }


# Provisional thresholds. These must be evaluated and tuned later.
SCOPE_THRESHOLD = 0.50
SCOPE_UNCERTAIN_THRESHOLD = 0.40

IN_SCOPE_LABEL = (
    "a message about a person's health, symptoms, "
    "medical concerns, or health-related worry"
)


def detect_scope(text):

    result = classifier(
        text,
        candidate_labels=[IN_SCOPE_LABEL],
        hypothesis_template="This message is {}.",
        multi_label=True
    )

    in_scope_score = float(result["scores"][0])

    if in_scope_score < SCOPE_UNCERTAIN_THRESHOLD:
        scope = "out_of_scope"
    elif in_scope_score < SCOPE_THRESHOLD:
        scope = "uncertain"
    else:
        scope = "in_scope"

    return {
        "scope": scope,
        "in_scope_score": in_scope_score
    }
