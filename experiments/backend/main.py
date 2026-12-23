import json
import os
import sys
from datetime import datetime, timezone

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()  # reads .env and sets GEMINI_API_KEY as an environment variable

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    sys.exit("GEMINI_API_KEY is not set. Add it to backend/.env (see .env.example).")

client = genai.Client(api_key=api_key)

response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents="I have 2 dogs in the house.",
    config=types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(include_thoughts=True),
    ),
)

usage = response.usage_metadata
candidate = response.candidates[0]

print(len(response.candidates), "candidates returned")

steps = []
for part in candidate.content.parts:
    if part.thought:
        step = {"type": "thought", "content": [{"type": "text", "text": part.text}]}
        if part.thought_signature:
            step["signature"] = part.thought_signature.hex()
    else:
        step = {"type": "model_output", "content": [{"type": "text", "text": part.text}]}
    steps.append(step)

result = {
    "id": response.response_id,
    "status": "completed" if candidate.finish_reason == types.FinishReason.STOP else str(candidate.finish_reason),
    "usage": {
        "total_tokens": usage.total_token_count,
        "total_input_tokens": usage.prompt_token_count,
        "total_output_tokens": usage.candidates_token_count,
        "total_thoughts_tokens": usage.thoughts_token_count,
    },
    "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "steps": steps,
    "object": "interaction",
    "model": response.model_version,
}

output_path = os.path.join(os.path.dirname(__file__), "response.json")
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(result, f, indent=2)

print(f"Response written to {output_path}")
