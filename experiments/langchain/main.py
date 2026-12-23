import logging
import os
from pathlib import Path

import requests
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chat_models import init_chat_model

# reads backend/.env and sets GEMINI_API_KEY as an environment variable
load_dotenv(Path(__file__).resolve().parent.parent / "backend" / ".env")

# hide google-genai's harmless "Direct use of automatic function calling (AFC)" warning
logging.getLogger("google_genai.models").setLevel(logging.ERROR)

# @tool('get_weather', description = "Get the current weather for a given city.", return_direct = False)
# def get_weather(city: str) -> str:
#     # using a weather api to get the current weather for a given city
#     response = requests.get(f"https://wttr.in/{city}?format=j1")
#     return response.json()

# # Create the agent
# agent = create_agent(
#     # Gemini API (API key), not Vertex AI (which needs a GCP project)
#     model = ChatGoogleGenerativeAI(
#         model="gemini-2.5-flash",
#         google_api_key=os.getenv("GEMINI_API_KEY"),
#     ),
#     tools = [get_weather],
#     system_prompt = "You are a helpful assistant that can provide weather information for cities."
# )
# # Invoke the agent with a user query
# response = agent.invoke({
#     'messages': [
#         {"role": "user", "content": "What is the weather like in New York City?"}
#     ]
# })

# # Print the response
# print(response)

# # Print the content of the last message in the response
# print(response['messages'][-1].content)


model = init_chat_model(
    model = 'gemini-2.5-flash',
    model_provider = 'google_genai',  # Gemini API key, not Vertex AI
    google_api_key = os.getenv("GEMINI_API_KEY"),
    temperature = 0.1,
)

for chunk in model.stream('What is Python?'):
    print(chunk.text, end="", flush=True)

