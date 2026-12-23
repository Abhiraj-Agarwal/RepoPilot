import base64  # FIX: needed to encode the downloaded image bytes (see below)
import logging
import os
from pathlib import Path

import requests
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chat_models import init_chat_model

load_dotenv(Path(__file__).resolve().parent.parent / "backend" / ".env")

# FIX: hide google-genai's harmless "Direct use of automatic function calling (AFC)" warning
logging.getLogger("google_genai.models").setLevel(logging.ERROR)

model = init_chat_model('gemini-2.5-flash', model_provider='google_genai', google_api_key=os.getenv("GEMINI_API_KEY"))

# FIX: the URL must point straight at an image file (.jpg/.png), not a web page like the iStock search page
image_url = 'https://upload.wikimedia.org/wikipedia/commons/1/15/Red_Apple.jpg'

# FIX: passing the URL directly made LangChain download it without a browser User-Agent, and many
#      image hosts (like Wikimedia) reject that with "403 Forbidden". So we download it ourselves
#      with a User-Agent header and send the raw bytes to Gemini as base64.
image_response = requests.get(image_url, headers={'User-Agent': 'Mozilla/5.0'})
image_response.raise_for_status()
image_base64 = base64.b64encode(image_response.content).decode('utf-8')

message = {
    'role': 'user',
    'content': [
        {'type': 'text', 'text': 'Describe the contexts of this image.'},
        # FIX: an image block uses 'url' or 'base64' (+ 'mime_type'), not 'image_url'
        #      ("ValueError: Unrecognized message part type: image")
        {'type': 'image', 'base64': image_base64, 'mime_type': 'image/jpeg'}
    ]
}

response = model.invoke([message])

# FIX: typo 'respone' -> 'response' (NameError)
print(response.content)
