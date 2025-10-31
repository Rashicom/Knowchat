from google import genai
from google.genai import types
from dotenv import dotenv_values

config = dotenv_values(".env")


client = genai.Client(api_key=config["GOOGLE_API_KEY"])


def get_response(chat_history: list):
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        config=(types.GenerateContentConfig(
            system_instruction="You are a helpful assistant, answering from the knowledge base provided",
            thinking_config=types.ThinkingConfig(thinking_budget=0)
        )),
        contents=chat_history,
    )
    return response.text


def create_embeddings(chunks: list):
    resp = client.models.embed_content(
        model="gemini-embedding-001",
        contents=chunks
    )
    return [embd.values for embd in resp.embeddings]
