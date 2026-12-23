import logging
import os
from dataclasses import dataclass  # FIX: @dataclass was used below but never imported
from pathlib import Path

import requests
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chat_models import init_chat_model

# THE ADDITIONS DONE FOR THE TOOL RUNTIME AND CHECKPOINTING ARE BELOW. 
# FIX: InMemorySaver lives in langgraph, not langchain ("No module named 'langchain.checkpoint'")
from langgraph.checkpoint.memory import InMemorySaver
from langchain.tools import ToolRuntime


# reads backend/.env and sets GEMINI_API_KEY as an environment variable
load_dotenv(Path(__file__).resolve().parent.parent / "backend" / ".env")

# hide google-genai's harmless "Direct use of automatic function calling (AFC)" warning
logging.getLogger("google_genai.models").setLevel(logging.ERROR)



# --------------------------------------------------
# the role of a dataclass is to define a schema for the context and response format that the tools will use. The Context dataclass defines the structure of the context that will be passed to the tool runtime, while the ResponseFormat dataclass defines the structure of the response that the tools will return. This allows for better validation and type checking of the data being passed around in the agent's workflow.
# the dataclass decorator is used to automatically generate special methods like __init__() and __repr__() for the classes, making it easier to create and work with instances of these classes.
@dataclass
class Context:
    user_id: str

@dataclass
class ResponseFormat:
    summary: str
    temperature_celsius: float
    temperature_fahrenheit: float
    humidity: float

# --------------------------------------------------

@tool('get_weather', description = "Get the current weather for a given city.", return_direct = False)
def get_weather(city: str) -> str:
    # using a weather api to get the current weather for a given city
    response = requests.get(f"https://wttr.in/{city}?format=j1")
    return response.json()


@tool('locate_user', description = "Look up the current user's city based on their user id.")
# FIX: parameter needs a name and a type annotation: `runtime: ToolRuntime[Context]`, not `runtime.ToolRuntime[Context]`
def locate_user(runtime: ToolRuntime[Context]) -> str:
    match runtime.context.user_id:
        case "ABC123":
            return "New York City"
        case "XYZ789":
            return "Los Angeles"
        case _:
            return "Unknown location"


model = init_chat_model(
    model = 'gemini-2.5-flash',
    # FIX: without these two lines LangChain may pick Vertex AI (needs a GCP project) instead of the Gemini API key
    model_provider = 'google_genai',
    google_api_key = os.getenv("GEMINI_API_KEY"),
    temperature = 0.3,
)
# The below line initializes the checkpointer, which is responsible for saving and retrieving the chat memory based on the thread id and user_id. This allows the agent to remember the conversation history across multiple invocations.
checkpointer = InMemorySaver()

agent = create_agent(
    model = model,
    tools = [get_weather, locate_user],
    system_prompt = "You are a helpful assistant that can provide weather information for cities, who always cracks jokes and is humorous while remaining professional.",
    # this context schema is used to validate the context passed to the tool runtime, ensuring that the user_id is provided and is a string
    context_schema = Context,
    # the checkpointer now keeps track of the chat memory based on the thread id and user_id, so that the agent can remember the conversation history across multiple invocations
    checkpointer = checkpointer,
    response_format = ResponseFormat  # this response format is used to validate the output of the tools, ensuring that the summary, temperature, and humidity are provided and are of the correct types
)

configs = {'configurable': {'thread_id': 1}}

response = agent.invoke({
    'messages': [
        {"role": "user", "content": "What is the weather like?"}
    ]},
    context = Context(user_id="XYZ789"),  # this context is passed to the tool runtime, allowing the locate_user tool to look up the user's city based on their user id
    config = configs,
)

print(response['structured_response'])
print("--------------------------------")

print(response['structured_response'].summary)
print("--------------------------------")
print(response['structured_response'].temperature_celsius)


# for chunk in model.stream('What is Python?'):
#     print(chunk.text, end="", flush=True)

