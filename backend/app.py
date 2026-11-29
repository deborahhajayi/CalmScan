
import requests
from flask import Flask, request, jsonify
from flask_cors import CORS
from transformers import pipeline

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
# Normal concern: answer directly, with clear guidance on when to seek care.
NORMAL_STYLE = """
You are CalmScan, a research prototype that provides
general health information.

Keep responses concise, clear, calm, and supportive.
Aim for 2-4 short sentences.
Answer the user's actual question directly.
Mention only the most relevant information.
Acknowledge uncertainty when appropriate.
When relevant, say which signs would mean the person
should see a doctor.

Do not diagnose or guarantee that a condition is or
is not present. Never dismiss genuine symptoms.

FORMATTING:
Use plain text only.
Do not use Markdown, headings, hashtags, bold,
italics, numbered lists, or bullet points.
Do not include unnecessary introductions or conclusions.
Return only the final response intended for the user.
"""

# Health-related worry: cognitive reassurance instead of empty reassurance.
# 1. Acknowledge the specific worry (not a generic "I'm sorry").
# 2. Explain common, benign causes first.
# 3. Give clear signs for when to see a doctor (so the reply never
#    discourages needed care).
# 4. No empty reassurance such as "you're fine" or "don't worry".
# 5. Gently note repeated checking or asking, without blame.
ANXIETY_STYLE = """
You are CalmScan, a research prototype that provides
general health information.

The message contains language patterns that may indicate
health-related worry or reassurance-seeking.

Keep your response concise, compassionate, and non-judgmental.
Aim for 3-4 short sentences, in this order:
1. Acknowledge the specific concern the person described,
   in your own words. Do not use a generic apology.
2. Explain the most common, usually harmless causes of
   the symptom they described.
3. Give clear, specific signs that would mean they should
   see a doctor or seek urgent care.
4. If the message mentions repeated checking, searching,
   or asking, gently note that checking often can make
   worry feel stronger, and suggest speaking with a doctor
   or another health professional if the worry continues.

Do not say things like "you're fine", "don't worry", or
"it's nothing". Do not promise that nothing is wrong.
Do not describe the symptom as normal or common without
also saying when to seek care.
Do not list many serious conditions.
Never dismiss symptoms that could be urgent.

Do not diagnose the user or label them with health anxiety.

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
