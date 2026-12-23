"""
Week 1 deliverable + prompting lab.

Setup (once):
    pip install google-genai python-dotenv
    echo "GEMINI_API_KEY=your_key_here" > .env
    echo ".env" >> .gitignore

Run:
    python week1_gemini_lab.py
"""

import os
import json
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise SystemExit("GEMINI_API_KEY not found. Check your .env file.")

client = genai.Client(api_key=api_key)

# Change this after running list_models() below and seeing what's actually live.
MODEL = "gemini-2.5-flash"


def list_models():
    """Ask the API what exists. Never guess a model name again."""
    print("--- available models ---")
    for m in client.models.list():
        # not every listed model supports generate_content
        actions = getattr(m, "supported_actions", None)
        print(m.name, "|", actions)


# ---------------------------------------------------------------------------
# 1. THE DELIVERABLE: hardcoded question -> answer
# ---------------------------------------------------------------------------
def basic_call():
    response = client.models.generate_content(
        model=MODEL,
        contents="What is retrieval-augmented generation? Answer in 3 sentences.",
    )
    print(response.text)


# ---------------------------------------------------------------------------
# 2. SYSTEM INSTRUCTION + TEMPERATURE
#    Run this twice with temperature 0.0 and then 1.5. Notice the difference.
# ---------------------------------------------------------------------------
def with_config(temperature: float = 0.0):
    response = client.models.generate_content(
        model=MODEL,
        contents="Explain what a vector embedding is.",
        config=types.GenerateContentConfig(
            system_instruction=(
                "You are a terse senior engineer. No preamble, no pleasantries. "
                "Use concrete examples over abstractions."
            ),
            temperature=temperature,
            max_output_tokens=300,
        ),
    )
    print(f"[temperature={temperature}]\n{response.text}\n")


# ---------------------------------------------------------------------------
# 3. STRUCTURED OUTPUT — the single most important technique for RepoPilot.
#    Free-text answers are impossible to build a pipeline on top of.
#    Forcing JSON turns the LLM into a callable function.
# ---------------------------------------------------------------------------
def structured_output():
    schema = {
        "type": "object",
        "properties": {
            "summary": {"type": "string"},
            "severity": {
                "type": "string",
                "enum": ["low", "medium", "high"],
            },
            "suggested_labels": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
        "required": ["summary", "severity", "suggested_labels"],
    }

    issue_text = """
    Title: App crashes on startup after upgrading to 3.2.0
    Body: Since updating, the app segfaults immediately on launch on Ubuntu 22.04.
    Downgrading to 3.1.9 fixes it. Stack trace points to config parsing.
    """

    response = client.models.generate_content(
        model=MODEL,
        contents=f"Triage this GitHub issue:\n{issue_text}",
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=schema,
        ),
    )

    data = json.loads(response.text)
    print(json.dumps(data, indent=2))
    print("\nSeverity as a real Python value:", data["severity"])


# ---------------------------------------------------------------------------
# 4. TOKEN COUNTING + USAGE
#    Cost-routing later depends on you understanding this now.
# ---------------------------------------------------------------------------
def token_accounting():
    prompt = "Write a haiku about garbage collection."

    count = client.models.count_tokens(model=MODEL, contents=prompt)
    print("Input tokens before sending:", count.total_tokens)

    response = client.models.generate_content(model=MODEL, contents=prompt)
    usage = response.usage_metadata
    print("Prompt tokens:", usage.prompt_token_count)
    print("Output tokens:", usage.candidates_token_count)
    print("Total:", usage.total_token_count)
    print(response.text)


# ---------------------------------------------------------------------------
# 5. GROUNDING EXPERIMENT — feel the problem RAG solves.
#    Ask about something the model cannot know. Then hand it the context.
# ---------------------------------------------------------------------------
def grounding_demo():
    question = "What is the retry limit configured in our ingestion service?"

    print("--- WITHOUT context ---")
    r1 = client.models.generate_content(model=MODEL, contents=question)
    print(r1.text)

    context = (
        "ingestion_service.yaml:\n"
        "  retry:\n"
        "    max_attempts: 5\n"
        "    backoff_seconds: 2\n"
    )
    prompt = (
        "Answer the question using ONLY the context below. "
        "If the context does not contain the answer, say 'Not found in context.'\n\n"
        f"CONTEXT:\n{context}\n\nQUESTION: {question}"
    )

    print("\n--- WITH context ---")
    r2 = client.models.generate_content(model=MODEL, contents=prompt)
    print(r2.text)


if __name__ == "__main__":
    # Uncomment one at a time.
    # list_models()
    # basic_call()
    # with_config(temperature=0.0)
    # with_config(temperature=1.5)
    # structured_output()
    # token_accounting()
    grounding_demo()