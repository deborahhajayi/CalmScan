
from reassurance_detector import detect_reassurance_pattern


# Example 1: Repeated requests for certainty
history = [
    {"role": "user", "content": "I have a headache."},
    {"role": "assistant", "content": "Headaches can have several causes."},
    {"role": "user", "content": "Could my headache be serious?"},
    {"role": "assistant", "content": "There are several possible causes."},
    {"role": "user", "content": "Are you sure?"},
    {"role": "assistant", "content": "I cannot confirm the cause."}
]

current_message = "But are you certain?"

result = detect_reassurance_pattern(history, current_message)

print("\nExample 1: Repeated reassurance")
print(result)


# Example 2: Ordinary follow-up
history = [
    {"role": "user", "content": "What causes headaches?"},
    {"role": "assistant", "content": "There are several common causes."}
]

current_message = "Can dehydration cause them too?"

result = detect_reassurance_pattern(history, current_message)

print("\nExample 2: Ordinary follow-up")
print(result)
