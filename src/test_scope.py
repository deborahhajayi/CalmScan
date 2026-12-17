import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from zero_shot_detector import detect_scope

test_messages = [
    "What causes headaches?",
    "I am scared that my symptoms mean something serious.",
    "What is the capital of France?",
    "Can you help me write a resume?",
    "I have been feeling unwell lately.",
    "Tell me a joke.",
    "I am worried about something but I am not sure what."
]

for message in test_messages:
    result = detect_scope(message)

    print("\nMessage:", message)
    print("Scope:", result["scope"])
    print("In-scope score:", round(result["in_scope_score"], 4))
