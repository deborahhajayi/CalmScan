# CalmScan

**An anxiety-aware health chatbot for cyberchondria support**

> ⚠️ CalmScan is a research prototype. It does not diagnose medical or psychological conditions and does not replace professional care. If you are in crisis in Canada, call or text **9-8-8**. In an emergency, call **911**.

## Overview

More and more people use online health resources and AI chatbots to look up their symptoms and health concerns. These tools make health information easy to reach, but repeated searching and reassurance seeking can increase health-related worry, a pattern associated with cyberchondria [1], [2]. Chatbots may reinforce this cycle by offering reassurance without considering how users interpret and respond to health information.

Recognizing health-related worry is difficult because ordinary health questions and excessive worry often describe the same symptoms and illnesses. Telling them apart depends on how users describe and interpret their concerns, not just on the topic of the message.

CalmScan is a health-focused chatbot that distinguishes between **normal health concerns (NHC)** and **health-related worry (HRW)** in individual messages and adapts its responses accordingly. Rather than maximizing reassurance, it emphasizes explanations and clear guidance on when to seek medical care, an approach associated with better patient outcomes than general emotional reassurance [3].

## How it works

Each message passes through the following steps:

1. **Safety check (rule-based).** Keyword patterns detect possible emergencies and self-harm. Crisis messages receive a fixed 9-8-8 response, and critical messages receive a fixed 911 response, without reaching any model. Messages graded as *serious* skip steps 2–4 and receive additional instructions to seek medical care.
2. **Scope check (BART).** Messages unrelated to health receive a fixed reply, and unclear messages receive a clarification request.
3. **NHC / HRW classifier (BART zero-shot).** `facebook/bart-large-mnli` classifies the message. Low-confidence predictions receive a clarification request.
4. **Reassurance detector (rule-based).** Detects repeated requests for certainty across the last ten messages and assigns one of three response stages.
5. **Response generation (Qwen3 1.7B via Ollama).** Category- or stage-specific instructions, the recent conversation history and the current message are sent to a locally hosted Qwen3 1.7B model.

All models run locally, so no external commercial AI service is used.

## Requirements

- **Python** 3.10 or later (tested with 3.12)
- **Node.js** 18 or later, with npm
- **Ollama**: https://ollama.com/download
- About 6 GB of free disk space for the models (BART and Qwen3 1.7B)

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/deborahhajayi/CalmScan.git
cd CalmScan
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
```

**Windows (PowerShell):**
```powershell
.\venv\Scripts\Activate.ps1
```

**Mac/Linux:**
```bash
source venv/bin/activate
```

### 3. Install the Python dependencies

```bash
pip install -r requirements.txt
pip install -r backend/requirements.txt
```

### 4. Download the language model

Make sure Ollama is installed and running, then pull Qwen3 1.7B:

```bash
ollama pull qwen3:1.7b
```

The BART model (`facebook/bart-large-mnli`, about 1.6 GB) downloads automatically the first time the backend starts.

### 5. Install the frontend dependencies

```bash
cd frontend
npm install
cd ..
```

## Running CalmScan

You need **three things running at the same time**, each in its own terminal.

**Terminal 1: Ollama**

If the Ollama app is already open, skip this step. Otherwise:

```bash
ollama serve
```

**Terminal 2: backend**

```bash
# activate the virtual environment first (see Setup, step 2)
cd backend
python app.py
```

Wait until the terminal shows that the BART model has loaded and the server is running at `http://127.0.0.1:5000`. To check it, open http://127.0.0.1:5000/health in a browser.

**Terminal 3: frontend**

```bash
cd frontend
npm run dev
```

Open the address shown in the terminal (usually http://localhost:5173) and start chatting.

The backend terminal prints the safety level, scope, classification and reassurance stage for every message, which is useful for testing.

## Running the evaluations

Run these from the `backend/` folder with Ollama running.

**Safety check** (clinical vignettes):
```bash
python eval_safety.py --data eval_safety_data.csv
```

**Response quality** (baseline vs. CalmScan):
```bash
python eval_responses.py --data ../evaluation/data/combined_evaluation_llm_annotations.csv
```

To run the medical-accuracy judge, add `--judge` (this needs `ollama pull medgemma:4b`). After both raters have completed their rating sheets in `eval_out/`, calculate the inter-rater results with `--score-ratings`.

**Classifier, annotation and efficiency evaluations:** see [`evaluation/README.md`](evaluation/README.md).

## References

[1] B. M. Mathes, A. M. Norr, N. P. Allan, B. J. Albanese, and N. B. Schmidt, "Cyberchondria: Overlap with health anxiety and unique relations with impairment, quality of life, and service utilization," *Psychiatry Research*, vol. 261, pp. 204–211, 2018, doi: 10.1016/j.psychres.2018.01.002.

[2] S. K. Schenkel, S. M. Jungmann, M. Gropalis, and M. Witthöft, "Conceptualizations of cyberchondria and relations to the anxiety spectrum: Systematic review and meta-analysis," *Journal of Medical Internet Research*, vol. 23, no. 11, Art. no. e27835, 2021, doi: 10.2196/27835.

[3] T. Pincus, N. Holt, S. Vogel, M. Underwood, R. Savage, D. A. Walsh, and S. J. C. Taylor, "Cognitive and affective reassurance and patient outcomes in primary care: A systematic review," *Pain*, vol. 154, no. 11, pp. 2407–2416, 2013, doi: 10.1016/j.pain.2013.07.019.
