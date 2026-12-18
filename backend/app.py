import requests
from flask import Flask, request, jsonify
from flask_cors import CORS

from zero_shot_detector import detect_health_anxiety, detect_scope
from reassurance_detector import detect_reassurance_pattern

from safety_check import (
    grade_query, CRISIS_TEMPLATE, URGENT_TEMPLATE,
     SERIOUS_INSTRUCTION
)


app = Flask(__name__)
CORS(app)

# Ollama configuration
OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "qwen3:1.7b"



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

REASSURANCE_CONTEXT = """
The user has asked questions that may indicate repeated reassurance seeking.

Review the conversation history before responding.

If you have already explained common causes or warning signs,
do not repeat the same explanation word for word.

Acknowledge that the user has asked about the same concern more than once.
Respond directly to their latest question without promising that nothing
is wrong or repeatedly listing possible serious conditions.

Help the user identify a reasonable next step.
If appropriate, explain that repeatedly seeking certainty can provide
temporary relief without resolving the underlying worry.

Do not diagnose the user or assume they have health anxiety.

IMPORTANT:
If the user describes new or worsening symptoms, address those symptoms
and follow the safety instructions instead of treating them as reassurance seeking.
"""



STAGE_2_CONTEXT = """
You are CalmScan, a health information research prototype.

The user has raised a similar health concern more than once.

Your task is to respond to the repeated concern, not restart the
original health explanation.

1. Briefly acknowledge that the user is still concerned about the
   same symptom.
2. Do not repeat the previous list of possible causes.
3. Do not promise that the user is okay or guarantee that nothing
   is wrong.
4. Focus on what would help the user decide what to do next.
5. If important information is missing, ask one focused question.

Use 2-3 short, natural sentences.
Do not diagnose anxiety or dismiss the user's symptoms.
Address any new symptoms or warning signs.
Return only the response to the user.
"""

STAGE_3_CONTEXT = """
You are CalmScan, a health information research prototype.

The user has continued asking for certainty about the same health concern.

Do not answer by giving another round of reassurance.

Instead:
1. Kindly acknowledge that the user is looking for certainty.
2. Explain that you cannot guarantee a medical outcome through chat.
3. Gently point out that repeatedly asking the same question may not
   provide lasting certainty.
4. Shift the conversation toward an appropriate practical next step.
5. Ask one focused question about whether symptoms have changed,
   if this information is needed.

Do not repeat previous explanations or lists of possible causes.
Do not say the user has anxiety.
Do not dismiss symptoms or discourage appropriate medical care.
Address new or worsening symptoms and warning signs.
Use 2-3 short, natural sentences.
Return only the response to the user.
"""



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

    message = data.get("message", "")

    if not isinstance(message, str):
        return jsonify({
            "error": "Message must be text"
        }), 400

    message = message.strip()

    # Get the previous conversation messages from the frontend
    history = data.get("history", [])

    # Validate conversation history
    if not isinstance(history, list):
        return jsonify({
            "error": "History must be a list"
        }), 400

    # Only keep the 10 most recent messages
    history = history[-10:]

    for item in history:
        if not isinstance(item, dict):
            return jsonify({
                "error": "Invalid history message"
            }), 400

        if item.get("role") not in ["user", "assistant"]:
            return jsonify({
                "error": "Invalid history role"
            }), 400

        if not isinstance(item.get("content"), str):
            return jsonify({
                "error": "Invalid history content"
            }), 400

        if len(item["content"]) > 4000:
            return jsonify({
                "error": "History message is too long"
            }), 400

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

        # Step 1: Check whether the message is health-related
        print("Checking message scope...", flush=True)

        scope_result = detect_scope(message)

        scope = scope_result["scope"]
        scope_score = scope_result["in_scope_score"]

        print("Scope:", scope, flush=True)
        print("In-scope score:", scope_score, flush=True)

        # If the message is unrelated to health
        if scope == "out_of_scope" and safety_level != "serious":
            return jsonify({
                "response": (
                    "I'm CalmScan, a research prototype focused on "
                    "health-related concerns. I can help with questions "
                    "about symptoms, health worries, and general health information."
                ),
                "scope": scope,
                "scope_score": scope_score,
                "classification": None,
                "classification_scores": None,
                "safety_level": safety_level
            })

        # If the message's scope is unclear
        if scope == "uncertain" and safety_level != "serious":
            return jsonify({
                "response": (
                    "I'm not sure whether your message is about a health "
                    "concern. Could you clarify what health-related question "
                    "or concern you'd like help with?"
                ),
                "scope": scope,
                "scope_score": scope_score,
                "classification": "uncertain",
                "classification_scores": None,
                "safety_level": safety_level
            })

        # Step 1: Classify health-related worry
        if safety_level == "serious":

            # Prioritize the safety instructions.
            prediction = "safety_override"
            scores = None

            print("Serious safety concern: using safety-aware response.", flush=True)

        else:

            print("Classifying health-related worry...", flush=True)

            classification = detect_health_anxiety(message)

            prediction = classification["prediction"]
            scores = classification["scores"]

            print("Classification:", prediction, flush=True)
            print("Scores:", scores, flush=True)

            # If the health-related worry classification is unclear
            if prediction == "uncertain":
                return jsonify({
                    "response": (
                        "I want to understand your concern a little better. "
                        "Could you tell me more about what you are experiencing "
                        "or what specifically is worrying you?"
                    ),
                    "scope": scope,
                    "scope_score": scope_score,
                    "classification": "uncertain",
                    "classification_scores": scores,
                    "confidence": classification["confidence"],
                    "margin": classification["margin"],
                    "needs_clarification": True,
                    "safety_level": safety_level
                })

        # Step 2: Detect possible reassurance-seeking patterns
        # Only run this for non-serious health conversations.
        if safety_level == "serious":

            reassurance_result = {
                "reassurance_pattern": False,
                "reassurance_request_count": 0,
                "repeated_concern_count": 0,
                "reassurance_stage": 1,
                "pattern_reasons": []
            }

        else:

            print("Checking conversation for reassurance patterns...", flush=True)

            reassurance_result = detect_reassurance_pattern(
                history,
                message
            )

            print(
                "Reassurance stage:",
                reassurance_result["reassurance_stage"],
                flush=True
            )

            print("Reassurance pattern:", reassurance_result["reassurance_pattern"], flush=True)
            print("Pattern reasons:", reassurance_result["pattern_reasons"], flush=True)
        
        
        
        # Step 3: Select response instructions

        reassurance_stage = reassurance_result.get("reassurance_stage", 1)

        # Stage 2 and 3 use their own instructions instead of
        # combining them with the normal or anxiety response instructions.
        if safety_level == "serious":
            response_style = NORMAL_STYLE + "\n" + SERIOUS_INSTRUCTION

        elif reassurance_stage >= 3:
            response_style = STAGE_3_CONTEXT

        elif reassurance_stage == 2:
            response_style = STAGE_2_CONTEXT

        elif prediction == "health_anxiety":
            response_style = ANXIETY_STYLE

        else:
            response_style = NORMAL_STYLE

        print("Selected reassurance stage:", reassurance_stage, flush=True)
        print("Selected response style:", 
            "Stage 3" if reassurance_stage >= 3 and safety_level != "serious"
            else "Stage 2" if reassurance_stage == 2 and safety_level != "serious"
            else "Normal/Anxiety",
            flush=True)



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
                    *history,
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
            "scope": scope,
            "scope_score": scope_score,
            "classification": prediction,
            "classification_scores": scores,
            "safety_level": safety_level,
            "safety_reasons": safety["reasons"]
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
