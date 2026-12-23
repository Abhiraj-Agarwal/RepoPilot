import logging
import os
from pathlib import Path

from dotenv import load_dotenv

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_core.tools import create_retriever_tool
from langchain.agents import create_agent

load_dotenv(Path(__file__).resolve().parent.parent / "backend" / ".env")

logging.getLogger("google_genai.models").setLevel(logging.ERROR)

# FIX: the model name must be passed as a keyword (model=...), not positionally (TypeError)
# FIX: 'textembedding-gecko@001' is a Vertex AI model; with a Gemini API key use 'gemini-embedding-001'
# the below line creates an embedding model that can be used to generate embeddings for text data
embeddings = GoogleGenerativeAIEmbeddings(model='gemini-embedding-001', google_api_key=os.getenv("GEMINI_API_KEY"))

texts = [
    'I love apples,'
    'I enjoy oranges.'
    'I think pears taste very good.'
    'I hate bananas.'
    'I dislike raspberries.',
    'I despise mangos.',
    'I love Linux.'
    'I hate Windows.'
]

# FIX: the keyword is 'embedding' (singular), not 'embeddings'
vector_store = FAISS.from_texts(texts, embedding = embeddings)
print(vector_store.similarity_search('what fruits do you like?', k=3))
print(vector_store.similarity_search('what fruits do you dislike?', k=3))

# the retriever is used to retrieve relevant documents from the vector store based on a query
# and we can use this now along with an agent to answer questions based on the retrieved documents
# This wrapper allows us to make it compatible with the rest of the LangChain ecosystem, which expects a retriever to have a specific interface.
retriever = vector_store.as_retriever(search_kwargs={"k": 3}) 

retriever_tool = create_retriever_tool(retriever, name="kb_search", description="Search the small product / fruits knowledge base for relevant information.")

agent = create_agent(
    model = 'gemini-2.5-flash',
    model_provider = 'google_genai',
    google_api_key = os.getenv("GEMINI_API_KEY"),
    tools = [retriever_tool],
    system_prompt = "You are a helpful assistant that can provide information about fruits and operating systems based on the knowledge base."
)


result = agent.invoke({
    'messages': [{
        'role': 'user',
        'content': 'What fruits do you like? and what fruits do you dislike?'
    }]
})

# this just print the entire response from the agent, which includes the messages and other metadata
print(result)

# we do [-1] to get the last message in the response, which is the agent's answer to the user's query
print(result['messages'][-1].content)