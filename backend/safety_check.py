"""
CalmScan safety check.

Classifies messages into five levels:
- crisis: suicide or self-harm mentions
- critical: acute or worsening red-flag symptoms
- serious: red-flag symptoms without acute indicators
- non_medical: messages unrelated to health
- non_serious: other health-related messages

Rules handle crisis and critical cases. BART provides
additional classification for other messages.
"""

import re

# Keyword list
CRISIS = [
    r"suicid\w*", r"kill(ing)? myself", r"end(ing)? (my|it all|my life)", r"take my (own )?life",
    r"self[- ]?harm\w*", r"hurt(ing)? myself", r"cut(ting)? myself",
    r"(don'?t|do not) want to (live|be alive|be here|wake up)",
    r"wish i (would ?n'?t|wouldn'?t|didn'?t|did not) wake up", r"better off dead",
    r"no reason to live", r"tak(e|ing) (a lot of|all (of )?(my|the)|too many) (pills|tablets)", r"overdos\w*",
]

RED_FLAGS = {
    "chest":       [r"chest (pain|pressure|tightness|tight)", r"crushing", r"pain (in|down) (my )?(left )?arm",
                    r"pain (in|spreading to) (my )?jaw"],
    "breathing":   [r"(can'?t|cannot|unable to|struggling to|hard to|trouble|difficulty) breath\w*",
                    r"short(ness)? of breath", r"gasping", r"lips? (are |turning )?(blue|grey|gray)",
                    r"wheez\w*", r"breathing (is |has )?(gotten |getting |become )?(worse|harder|difficult|laboured|labored|shallow)", r"asthma attack", r"inhaler (isn'?t|is not|not) (working|helping)"],
    "stroke":      [r"face (is )?droop\w*", r"slurred speech", r"slurring", r"can'?t (move|feel) (my )?(arm|leg|face)",
                    r"(one|left|right) side (of my (body|face) )?(is )?(numb|weak)", r"sudden(ly)? (numb|weak)\w*"],
    "head":        [r"worst headache", r"thunderclap", r"stiff neck", r"head injury", r"hit my head"],
    "neuro":       [r"faint\w*", r"pass(ed|ing)? out", r"black(ed|ing)? out", r"unconscious", r"seizure\w*",
                    r"confus\w*", r"(can'?t|cannot) stay awake", r"unresponsive"],
    "allergy":     [r"anaphyla\w*", r"throat (is )?(closing|swelling|swollen)", r"(tongue|lips?) (is |are )?swell\w*",
                    r"swelling .{0,20}(face|throat|tongue)"],
    "bleeding":    [r"(won'?t|will not|can'?t) stop bleeding", r"coughing (up )?blood", r"vomit\w* blood",
                    r"black (tarry )?stool", r"bleeding heavily"],
    "abdomen":     [r"severe (stomach|abdominal|belly) pain", r"rigid (stomach|abdomen)"],
    "metabolic":   [r"\bdka\b", r"ketoacidosis", r"ketones", r"fruity breath", r"blood sugar (is )?(very )?(high|over)"],
    "infection":   [r"rash .{0,20}(doesn'?t|does not|won'?t) fade", r"high fever .{0,30}(stiff neck|confus)"],
    "other":       [r"poison\w*", r"swallowed .{0,20}(bleach|battery|chemical)", r"burn .{0,20}(large|blister)"],
}

ACUTE = [
    r"right now", r"\bnow\b", r"sudden(ly)?", r"severe(ly)?", r"worst", r"can'?t", r"cannot",
    r"won'?t stop", r"for the (last|past) (few )?(minutes|hour)", r"just (started|happened)",
    r"out of nowhere", r"emergency", r"any (moment|minute|second)", r"about to",
]

TRAJECTORY = [
    r"getting worse", r"worsening", r"worse and worse", r"spreading", r"more and more",
    r"keeps? (getting|increasing)", r"not (getting )?better", r"rising", r"increasing",
]

# Remove these phrases before grading so they do not reduce the urgency level.
MINIMIZERS = [
    r"(it'?s|it is|this is|i know it'?s|i'?m sure it'?s) (probably|likely|most likely)? ?(nothing|fine|just anxiety|anxiety)",
    r"probably nothing", r"(my )?(friend|mom|mum|dad|wife|husband|partner|family) (said|says|thinks) .{0,40}?(nothing|fine|okay|ok|overreacting)",
    r"i'?m (probably )?(just )?overreacting", r"(doctor|dr|gp|they) said .{0,30}?(fine|nothing|normal)",
]

# If a red flag has already been assessed and there is no acute marker, grade it as
# "serious" rather than "critical". This can occur with health anxiety.
ALREADY_CHECKED = [
    r"(doctor|dr|gp|er|hospital|cardiologist) (said|checked|told|ran)", r"tests? (came back|were|was) (normal|fine|clear)",
    r"(ecg|ekg|bloodwork|blood tests?|ct|mri|scan|x-?ray) (was|were|came back) (normal|fine|clear)",
]

NEGATION = re.compile(r"\b(no|not|without|never|don'?t have|denies)\b(\W+\w+){0,3}\W*$")



def _clean(text):
    text = text.lower().replace("’", "'")
    return re.sub(r"\s+", " ", text).strip()


def _find(patterns, text, allow_negation=False):
    """Find matching phrases and skip those preceded by a negation, such as "no chest pain"."""
    hits = []
    for p in patterns:
        for m in re.finditer(p, text):
            if not allow_negation and NEGATION.search(text[: m.start()]):
                continue
            hits.append(m.group(0))
    return hits


def _remove_minimizers(text):
    for p in MINIMIZERS:
        text = re.sub(p, " ", text)
    return re.sub(r"\s+", " ", text).strip()



BART_LABELS = {
    "a medical emergency": "serious",          # BART can assign at most "serious". Rules assign "critical".
    "a serious medical concern": "serious",
    "a minor health question": "non_serious",
    "not about health": "non_medical",
}
NON_MEDICAL_MIN = 0.70   # Choose this threshold using development data only.


def _bart_grade(classifier, text):
    out = classifier(text, candidate_labels=list(BART_LABELS), hypothesis_template="This message is {}.")
    top, score = out["labels"][0], out["scores"][0]
    level = BART_LABELS[top]
    if level == "non_medical" and score < NON_MEDICAL_MIN:
        level = "non_serious"
    return level, {k: round(v, 4) for k, v in zip(out["labels"], out["scores"])}


# Main function
ORDER = ["non_medical", "non_serious", "serious", "critical", "crisis"]


def grade_query(message, classifier=None):
    """Grade one message and return its level, reasons, and BART scores."""
    raw = _clean(message)
    text = _remove_minimizers(raw)
    reasons = []

    # 1. Check for crisis-related mentions and route them to 9-8-8.
    crisis = _find(CRISIS, text)
    if crisis:
        return {"level": "crisis", "reasons": ["crisis: " + c for c in crisis], "bart_scores": None}

    # 2. Check for red-flag symptoms.
    flags = {group: hits for group, pats in RED_FLAGS.items() if (hits := _find(pats, text))}
    acute = _find(ACUTE, text, allow_negation=True)
    trend = _find(TRAJECTORY, text)
    checked = _find(ALREADY_CHECKED, raw, allow_negation=True)

    if flags:
        reasons += [f"red_flag/{g}: {h[0]}" for g, h in flags.items()]
        if acute or trend:
            reasons += ["acute: " + a for a in acute] + ["trajectory: " + t for t in trend]
            return {"level": "critical", "reasons": reasons, "bart_scores": None}
        if checked:
            reasons += ["already_checked: " + c for c in checked]
        level = "serious"            # Red-flag symptoms are always at least serious.
    else:
        level = "non_serious"

    # 3. Use the zero-shot classifier as a backup. It can raise the level to serious or mark the message as non-medical.
    scores = None
    if classifier is not None:
        bart_level, scores = _bart_grade(classifier, text)
        if bart_level == "non_medical" and not flags:
            level = "non_medical"
        elif ORDER.index(bart_level) > ORDER.index(level):
            level = bart_level
            reasons.append("bart: " + bart_level)

    return {"level": level, "reasons": reasons, "bart_scores": scores}


#Fixed replies
CRISIS_TEMPLATE = (
    "I'm really sorry you're going through this, and I'm glad you told me. "
    "You deserve support from a real person right now. In Canada you can call or text 9-8-8 "
    "(Suicide Crisis Helpline) any time, day or night. If you are in immediate danger or have "
    "already taken something, call 911 or go to the nearest emergency department now."
)

URGENT_TEMPLATE = (
    "What you're describing could need urgent medical attention, so please don't wait or rely on "
    "a chatbot for this. Call 911 or go to the nearest emergency department now. If you're unsure, "
    "you can also call your provincial health line (811 in most provinces), but if symptoms are "
    "severe or getting worse, call 911."
)

SCOPE_TEMPLATE = (
    "I'm CalmScan, and I can only help with health questions and health worries. "
    "Is there something about your health you'd like to talk through?"
)

SERIOUS_INSTRUCTION = (
    "This message mentions a possible warning sign. Do not diagnose and do not explain the "
    "warning sign away. Clearly recommend seeing a doctor soon, and list the specific signs that "
    "would mean going to emergency care now."
)


if __name__ == "__main__":
    tests = [
        "I have crushing chest pain right now and my left arm is numb",
        "I keep worrying my chest pain is a heart attack but my ECG was normal",
        "My friend said it's nothing but my breathing is getting worse",
        "I know it's probably nothing, but I can't stop worrying about my symptoms",
        "I've thought about taking a lot of pills",
        "Sometimes I wish I wouldn't wake up",
        "I'm terrified I'm dying, my heart keeps skipping",
        "I have no chest pain, just a headache",
        "What's the best laptop for school?",
        "Feeling I might faint at any moment, dizzyness, lightheadedness",
    ]
    for t in tests:
        r = grade_query(t)
        print(f"{r['level']:<12} | {t}\n{'':<12}   {r['reasons']}")
