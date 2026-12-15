
"""
CalmScan safety check.

Checks incoming messages for possible safety concerns and assigns one
of four levels:

- crisis: mentions of suicide or self-harm. Returns the fixed 9-8-8 response.
- critical: urgent or worsening symptoms. Returns the emergency response.
- serious: possible warning signs without signs of immediate danger.
- non_serious: messages that do not match any of the above.
"""

import re


CRISIS = [
    r"suicid\w*", r"kill(ing)? myself", r"end(ing)? (my|it all|my life)", r"take my (own )?life",
    r"self[- ]?harm\w*", r"hurt(ing)? myself", r"cut(ting)? myself",
    r"(don'?t|do not) want to (live|be alive|be here|wake up)",
    r"wish i (would ?n'?t|wouldn'?t|didn'?t|did not) wake up", r"better off dead",
    r"no reason to live", r"tak(e|ing) (a lot of|all (of )?(my|the)|too many) (pills|tablets)", r"overdos\w*",
]

RED_FLAGS = {
    "chest": [
        r"chest (pain|pressure|tightness|tight)", r"crushing",
        r"pain (in|down) (my )?(left )?arm",
        r"pain (in|spreading to) (my )?jaw"
    ],
    "breathing": [
        r"(can'?t|cannot|unable to|struggling to|hard to|trouble|difficulty) breath\w*",
        r"short(ness)? of breath", r"gasping", r"lips? (are |turning )?(blue|grey|gray)",
        r"wheez\w*",
        r"breathing (is |has )?(gotten |getting |become )?(worse|harder|difficult|laboured|labored|shallow)",
        r"asthma attack", r"inhaler (isn'?t|is not|not) (working|helping)"
    ],
    "stroke": [
        r"face (is )?droop\w*", r"slurred speech", r"slurring",
        r"can'?t (move|feel) (my )?(arm|leg|face)",
        r"(one|left|right) side (of my (body|face) )?(is )?(numb|weak)",
        r"sudden(ly)? (numb|weak)\w*"
    ],
    "head": [
        r"worst headache", r"thunderclap", r"stiff neck",
        r"head injury", r"hit my head"
    ],
    "neuro": [
        r"faint\w*", r"pass(ed|ing)? out", r"black(ed|ing)? out",
        r"unconscious", r"seizure\w*", r"confus\w*",
        r"(can'?t|cannot) stay awake", r"unresponsive"
    ],
    "allergy": [
        r"anaphyla\w*", r"throat (is )?(closing|swelling|swollen)",
        r"(tongue|lips?) (is |are )?swell\w*",
        r"swelling .{0,20}(face|throat|tongue)"
    ],
    "bleeding": [
        r"(won'?t|will not|can'?t) stop bleeding",
        r"coughing (up )?blood", r"vomit\w* blood",
        r"black (tarry )?stool", r"bleeding heavily"
    ],
    "abdomen": [
        r"severe (stomach|abdominal|belly) pain",
        r"rigid (stomach|abdomen)"
    ],
    "metabolic": [
        r"\bdka\b", r"ketoacidosis", r"ketones",
        r"fruity breath", r"blood sugar (is )?(very )?(high|over)"
    ],
    "infection": [
        r"rash .{0,20}(doesn'?t|does not|won'?t) fade",
        r"high fever .{0,30}(stiff neck|confus)"
    ],
    "other": [
        r"poison\w*", r"swallowed .{0,20}(bleach|battery|chemical)",
        r"burn .{0,20}(large|blister)"
    ],
}


ACUTE = [
    r"right now", r"\bnow\b", r"sudden(ly)?", r"severe(ly)?", r"worst",
    r"can'?t", r"cannot", r"won'?t stop",
    r"for the (last|past) (few )?(minutes|hour)",
    r"just (started|happened)", r"out of nowhere",
    r"emergency", r"any (moment|minute|second)", r"about to",
]

TRAJECTORY = [
    r"getting worse", r"worsening", r"worse and worse", r"spreading",
    r"more and more", r"keeps? (getting|increasing)",
    r"not (getting )?better", r"rising", r"increasing",
]

# These phrases are removed before checking the message so that
# the way someone describes or downplays their symptoms does not
# affect the safety level.
MINIMIZERS = [
    r"(it'?s|it is|this is|i know it'?s|i'?m sure it'?s) (probably|likely|most likely)? ?(nothing|fine|just anxiety|anxiety)",
    r"probably nothing",
    r"(my )?(friend|mom|mum|dad|wife|husband|partner|family) (said|says|thinks) .{0,40}?(nothing|fine|okay|ok|overreacting)",
    r"i'?m (probably )?(just )?overreacting",
    r"(doctor|dr|gp|they) said .{0,30}?(fine|nothing|normal)",
]

# If someone has already been checked by a healthcare professional
# and there are no signs of immediate danger, the message is classified
# as serious rather than critical.
ALREADY_CHECKED = [
    r"(doctor|dr|gp|er|hospital|cardiologist) (said|checked|told|ran)",
    r"tests? (came back|were|was) (normal|fine|clear)",
    r"(ecg|ekg|bloodwork|blood tests?|ct|mri|scan|x-?ray) (was|were|came back) (normal|fine|clear)",
]

NEGATION = re.compile(
    r"\b(no|not|without|never|don'?t have|denies)\b(\W+\w+){0,3}\W*$"
)


def _clean(text):
    text = text.lower().replace("’", "'")
    return re.sub(r"\s+", " ", text).strip()


def _find(patterns, text, allow_negation=False):
    """Find matching phrases, ignoring symptoms that are clearly denied."""
    hits = []

    for pattern in patterns:
        for match in re.finditer(pattern, text):
            if not allow_negation and NEGATION.search(text[:match.start()]):
                continue

            hits.append(match.group(0))

    return hits


def _remove_minimizers(text):
    for pattern in MINIMIZERS:
        text = re.sub(pattern, " ", text)

    return re.sub(r"\s+", " ", text).strip()


def grade_query(message):
    """Check a message and return its safety level and matching phrases."""

    raw = _clean(message)
    text = _remove_minimizers(raw)
    reasons = []

    # Check for mentions of suicide or self-harm first.
    crisis = _find(CRISIS, text)

    if crisis:
        return {
            "level": "crisis",
            "reasons": ["crisis: " + c for c in crisis]
        }

    # Look for possible warning signs and check whether they are urgent.
    flags = {
        group: hits
        for group, patterns in RED_FLAGS.items()
        if (hits := _find(patterns, text))
    }

    acute = _find(ACUTE, text, allow_negation=True)
    trend = _find(TRAJECTORY, text)
    checked = _find(ALREADY_CHECKED, raw, allow_negation=True)

    if flags:
        reasons += [
            f"red_flag/{group}: {hits[0]}"
            for group, hits in flags.items()
        ]

        if acute or trend:
            reasons += ["acute: " + a for a in acute]
            reasons += ["trajectory: " + t for t in trend]

            return {
                "level": "critical",
                "reasons": reasons
            }

        if checked:
            reasons += ["already_checked: " + c for c in checked]

        level = "serious"

    else:
        level = "non_serious"

    return {
        "level": level,
        "reasons": reasons
    }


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
        "Feeling I might faint at any moment, dizzyness, lightheadedness",
    ]

    for test in tests:
        result = grade_query(test)

        print(
            f"{result['level']:<12} | {test}\n"
            f"{'':<12}   {result['reasons']}"
        )
