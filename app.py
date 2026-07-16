import os

import requests
from dotenv import load_dotenv
from flask import Flask, jsonify, request

load_dotenv()

app = Flask(__name__)

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"

INDEX_HTML = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>AI Text Rewriter</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 700px; margin: 40px auto; padding: 0 16px; }
  textarea { width: 100%; box-sizing: border-box; font-family: inherit; font-size: 14px; padding: 8px; }
  label { font-weight: 600; display: block; margin-top: 16px; }
  .hint { color: #666; font-size: 13px; font-weight: normal; }
  button { margin-top: 16px; padding: 10px 20px; font-size: 15px; cursor: pointer; }
  #result { white-space: pre-wrap; background: #f4f4f4; padding: 12px; margin-top: 16px; border-radius: 4px; min-height: 40px; }
  .error { color: #b00020; }
</style>
</head>
<body>
  <h2>AI Text Rewriter</h2>

  <label>Text to rewrite</label>
  <textarea id="ai_text" rows="6" placeholder="Paste the AI-generated text here"></textarea>

  <label>Your writing samples <span class="hint">(paste 3-5 examples of your own writing, separated by a blank line)</span></label>
  <textarea id="samples" rows="8" placeholder="Sample 1 text...&#10;&#10;Sample 2 text...&#10;&#10;Sample 3 text..."></textarea>

  <button id="submit">Rewrite</button>

  <div id="result"></div>

<script>
document.getElementById('submit').addEventListener('click', async () => {
  const ai_text = document.getElementById('ai_text').value.trim();
  const writing_samples = document.getElementById('samples').value
    .split(/\\n\\s*\\n/)
    .map(s => s.trim())
    .filter(s => s.length > 0);

  const resultEl = document.getElementById('result');
  resultEl.className = '';

  if (!ai_text) {
    resultEl.textContent = 'Error: please paste text to rewrite.';
    resultEl.className = 'error';
    return;
  }
  if (writing_samples.length < 3 || writing_samples.length > 5) {
    resultEl.textContent = 'Error: paste 3-5 writing samples, separated by a blank line (found ' + writing_samples.length + ').';
    resultEl.className = 'error';
    return;
  }

  resultEl.textContent = 'Rewriting...';

  try {
    const res = await fetch('/rewrite', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ai_text, writing_samples })
    });
    const data = await res.json();
    if (!res.ok) {
      resultEl.textContent = 'Error: ' + (data.error || 'Unknown error');
      resultEl.className = 'error';
    } else {
      resultEl.textContent = data.rewritten_text;
    }
  } catch (err) {
    resultEl.textContent = 'Request failed: ' + err;
    resultEl.className = 'error';
  }
});
</script>
</body>
</html>"""


@app.route("/", methods=["GET"])
def index():
    return INDEX_HTML


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/rewrite", methods=["POST"])
def rewrite():
    if not OPENROUTER_API_KEY:
        return jsonify({"error": "OPENROUTER_API_KEY is not configured"}), 500

    data = request.get_json(silent=True) or {}
    ai_text = data.get("ai_text")
    writing_samples = data.get("writing_samples")

    if not ai_text or not isinstance(ai_text, str):
        return jsonify({"error": "'ai_text' is required and must be a string"}), 400

    if (
        not writing_samples
        or not isinstance(writing_samples, list)
        or not (3 <= len(writing_samples) <= 5)
        or not all(isinstance(s, str) and s.strip() for s in writing_samples)
    ):
        return (
            jsonify(
                {"error": "'writing_samples' is required and must be a list of 3-5 non-empty strings"}
            ),
            400,
        )

    samples_block = "\n\n".join(
        f"Sample {i}:\n{sample}" for i, sample in enumerate(writing_samples, start=1)
    )

    prompt = f"""You are a writing style mimic. Below are writing samples from a specific person, followed by AI-generated text that needs to be rewritten.

Step 1: Analyze the writing samples to identify the person's style — tone, vocabulary, sentence length and structure, punctuation habits, use of contractions, formality level, and any quirks or recurring phrases.

Step 2: Rewrite the AI-generated text so it reads as if this person wrote it themselves, matching that style as closely as possible. Preserve the original meaning and all factual content of the AI-generated text — only change how it's expressed.

Writing samples:
{samples_block}

AI-generated text to rewrite:
{ai_text}

Return ONLY the rewritten text. Do not include any explanation, preamble, or labels."""

    try:
        response = requests.post(
            OPENROUTER_URL,
            headers={
                "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": MODEL,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=60,
        )
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        return jsonify({"error": f"OpenRouter request failed: {e}"}), 502

    try:
        result = response.json()
        rewritten_text = result["choices"][0]["message"]["content"].strip()
    except (ValueError, KeyError, IndexError, TypeError):
        return jsonify({"error": "Unexpected response format from OpenRouter"}), 502

    return jsonify({"rewritten_text": rewritten_text})


if __name__ == "__main__":
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=debug)
