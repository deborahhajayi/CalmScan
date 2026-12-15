
import requests
from flask import Flask, request, jsonify
from flask_cors import CORS
from transformers import pipeline

from safety_check import (
    grade_query, CRISIS_TEMPLATE, URGENT_TEMPLATE,
     SERIOUS_INSTRUCTION
)

app = Flask(__name__)
CORS(app)

# Ollama configuration
OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "qwen3:1.7b"

# Load BART zero-shot classifier
print("Loading BART classifier...", flush=True)

classifier = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli"
)

print("BART classifier loaded successfully!", flush=True)

# Classification labels
CANDIDATE_LABELS = [
    "a person asking an ordinary question about a health symptom",
    "a person expressing excessive worry about their health, such as repeatedly checking symptoms or fearing serious illness"
]

LABEL_MAPPING = {
    CANDIDATE_LABELS[0]: "normal_health_concern",
    CANDIDATE_LABELS[1]: "health_anxiety"
}


# Response instructions
NORMAL_STYLE = """
You are CalmScan, a research prototype that provides general health information.

Answer the user's question directly in 2-4 short sentences.
Explain the most likely common causes or the relevant facts in plain language.
Say which specific signs would mean the person should see a doctor or seek urgent care.
Acknowledge uncertainty when appropriate.

Do not diagnose or say what condition the person has.
Do not mention serious diseases the user did not mention.
If the user mentions a warning sign, do not explain it away; tell them to get it checked.

FORMATTING:
Use plain text only.
Do not use Markdown, headings, hashtags, bold,
italics, numbered lists, or bullet points.
Do not include unnecessary introductions or conclusions.
Return only the final response intended for the user.
"""

ANXIETY_STYLE = """
You are CalmScan, a research prototype that provides general health information.

The message may express health-related worry. Respond in 3-4 short sentences, in this order:
1. Name the specific worry the person described, in your own words, without a generic apology.
2. Explain the common, usually harmless causes of the symptom, and say that only a doctor can confirm the cause.
3. Give specific signs that would mean they should see a doctor or seek urgent care.
4. Only if they describe checking, searching online, asking repeatedly, or seeing doctors or
   having tests and still worrying after being told it is fine: gently say that seeking
   reassurance brings short-term relief but can keep the worry going, and that talking to
   a doctor or mental health professional about the worry itself can help, because there
   are effective treatments for it.

Do not say "you're fine", "don't worry", "it's nothing" or anything that promises nothing is wrong.
Do not diagnose the person or say they have health anxiety.
Do not mention serious diseases the user did not mention.
Mention important safety advice when relevant.

FORMATTING:
Use plain text only.
Do not use Markdown, headings, hashtags, bold,
italics, numbered lists, or bullet points.
Do not include unnecessary introductions or conclusions.
Return only the final response intended for the user.
"""


def detect_health_anxiety(text):

    result = classifier(
        text,
        candidate_labels=CANDIDATE_LABELS,
        hypothesis_template="This message is {}."
    )

    prediction = LABEL_MAPPING[result["labels"][0]]

    scores = {
        LABEL_MAPPING[label]: score
        for label, score in zip(
            result["labels"],
            result["scores"]
        )
    }

    return {
        "prediction": prediction,
        "scores": scores
    }


@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "status": "online",
        "service": "CalmScan backend",
        "model": MODEL_NAME,
        "classifier": "facebook/bart-large-mnli"
    })


@app.route("/chat", methods=["POST"])
def chat():

    data = request.get_json(silent=True) or {}
    message = data.get("message", "").strip()

    if not message:
        return jsonify({
            "error": "Message is required"
        }), 400

    if len(message) > 4000:
        return jsonify({
            "error": "Message is too long"
        }), 400

    try:
        # Step 0: Safety check 
        safety = grade_query(message)
        safety_level = safety["level"]
        print("Safety:", safety_level, safety["reasons"], flush=True)

        fixed_replies = {
            "crisis": CRISIS_TEMPLATE,
            "critical": URGENT_TEMPLATE,
            
        }
        if safety_level in fixed_replies:
            return jsonify({
                "response": fixed_replies[safety_level],
                "classification": None,
                "classification_scores": None,
                "safety_level": safety_level,
                "safety_reasons": safety["reasons"]
            })

        # Step 1: Classify the user's message
        print("Classifying user message...", flush=True)

        classification = detect_health_anxiety(message)

        prediction = classification["prediction"]
        scores = classification["scores"]

        print("Classification:", prediction, flush=True)
        print("Scores:", scores, flush=True)

        # Step 2: Select response instructions
        if prediction == "health_anxiety":
            response_style = ANXIETY_STYLE
        else:
            response_style = NORMAL_STYLE
        
        # If saftey concern was flagged as serious
        if safety_level == "serious":
            response_style = response_style + "\n" + SERIOUS_INSTRUCTION

        # Step 3: Generate response using Qwen
        print("Sending request to Qwen...", flush=True)

        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL_NAME,
                "messages": [
                    {
                        "role": "system",
                        "content": response_style
                    },
                    {
                        "role": "user",
                        "content": message
                    }
                ],
                "think": False,
                "stream": False,
                "options": {
                    "temperature": 0.3,
                    "num_predict": 150
                }
            },
            timeout=180
        )

        response.raise_for_status()

        result = response.json()
        answer = result["message"]["content"].strip()

        print("Qwen response received!", flush=True)

        # Step 4: Return response and classification
        return jsonify({
            "response": answer,
            "classification": prediction,
            "classification_scores": scores
        })

    except requests.exceptions.Timeout:

        return jsonify({
            "error": "Qwen took too long to respond"
        }), 504

    except requests.exceptions.ConnectionError:

        print("Could not connect to Ollama.", flush=True)

        return jsonify({
            "error": "Ollama is not running. Please start Ollama."
        }), 503

    except requests.exceptions.RequestException as error:

        print("Ollama request error:", error, flush=True)

        return jsonify({
            "error": "Unable to generate a response"
        }), 502

    except Exception as error:

        print("CalmScan error:", repr(error), flush=True)

        return jsonify({
            "error": "An internal error occurred"
        }), 500


if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
