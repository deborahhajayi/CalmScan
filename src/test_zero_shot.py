import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from zero_shot_detector import detect_health_anxiety

test_messages = [
    "I have a headache and I am wondering what might be causing it.",
    "I sometimes worry about my health.",
    "I noticed something unusual with my body and I am not sure if I should worry.",
    "I have been feeling unwell lately.",
    "Could this symptom be something serious?",
    "I checked my symptoms online and now I feel a little concerned.",
    "I have a stomach ache. What should I do?"
]

for message in test_messages:
    result = detect_health_anxiety(message)

    print("\nMessage:", message)
    print("Prediction:", result["prediction"])
    print("Confidence:", round(result["confidence"], 4))
    print("Margin:", round(result["margin"], 4))
    print("Needs clarification:", result["needs_clarification"])
