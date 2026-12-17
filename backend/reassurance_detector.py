
import re


# Phrases that may indicate a request for repeated certainty.
REASSURANCE_PHRASES = [
    "are you sure",
    "are you certain",
    "are you positive",
    "can you guarantee",
    "promise me",
    "but what if",
    "is it definitely not",
    "so it is not serious",
    "so nothing is wrong",
    "tell me again",
    "do you really think",

    # Questions about whether a symptom is serious
    "could it be something serious",
    "could it be serious",
    "could this be serious",
    "is it serious",
    "is this serious",
    "is that serious",
    "do you think it is serious",
    "do you think it's serious",
    "but is it serious"
    "is it something serious",
    "could it be something serious",
    "what if it is serious",
    "what if it's serious",
    "but what if it is serious",
    "are you saying it is not serious"
]


# Words that may indicate worry or concern.
WORRY_WORDS = {
    "worried", "scared", "afraid", "anxious",
    "serious", "dangerous", "terrified", "concerned",
    "fear", "worry"
}


# Common words that are not useful for comparing topics.
STOP_WORDS = {
    "i", "me", "my", "the", "a", "an", "is", "it",
    "to", "of", "and", "or", "but", "what", "if",
    "could", "would", "should", "can", "do", "does",
    "did", "have", "has", "had", "be", "been", "being",
    "about", "that", "this", "with", "for", "on",
    "in", "at", "you", "your", "are", "was", "were",
    "not", "so", "really", "just", "again", "think"
}


def get_keywords(text):
    """Extract meaningful words from a message."""

    words = re.findall(r"\b[a-zA-Z]+\b", text.lower())

    return {
        word for word in words
        if word not in STOP_WORDS and len(word) > 2
    }


def detect_reassurance_pattern(history, current_message):
    """
    Look for possible repeated reassurance-seeking patterns
    across the conversation.

    This is a rule-based research prototype, not a diagnosis.
    """

    user_messages = [
        item["content"]
        for item in history
        if item.get("role") == "user"
        and isinstance(item.get("content"), str)
    ]

    # Include the latest message in the analysis.
    all_user_messages = user_messages + [current_message]

    # Count explicit requests for certainty.
    reassurance_count = sum(
        1
        for message in all_user_messages
        if any(
            phrase in message.lower()
            for phrase in REASSURANCE_PHRASES
        )
    )

    # Compare the latest message with previous user messages.
    current_keywords = get_keywords(current_message)

    repeated_concern_count = 0

    for previous_message in user_messages:
        previous_keywords = get_keywords(previous_message)

        if current_keywords.intersection(previous_keywords):
            repeated_concern_count += 1

    # Check whether the latest message expresses worry.
    current_words = set(
        re.findall(r"\b[a-zA-Z]+\b", current_message.lower())
    )

    expresses_worry = bool(current_words.intersection(WORRY_WORDS))

    
    pattern_reasons = []

    # Identify repeated requests for certainty.
    if reassurance_count >= 2:
        pattern_reasons.append(
            "Repeated requests for certainty"
        )

    # Identify repeated concerns about a similar topic.
    if repeated_concern_count >= 2 and expresses_worry:
        pattern_reasons.append(
            "Repeated concern about a similar topic"
        )

    # Determine the conversation stage.
    if (
        reassurance_count >= 3
        or (repeated_concern_count >= 3 and expresses_worry)
    ):
        reassurance_stage = 3

    elif pattern_reasons:
        reassurance_stage = 2

    else:
        reassurance_stage = 1

    reassurance_pattern = reassurance_stage >= 2

    return {
        "reassurance_pattern": reassurance_pattern,
        "reassurance_stage": reassurance_stage,
        "reassurance_request_count": reassurance_count,
        "repeated_concern_count": repeated_concern_count,
        "pattern_reasons": pattern_reasons
    }

