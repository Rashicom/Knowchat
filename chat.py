from google import genai
from google.genai import types
from dotenv import dotenv_values

config = dotenv_values(".env")


client = genai.Client(api_key=config["GOOGLE_API_KEY"])


def get_response(chat_history: list, context: str="no context provided"):
    system_message = f"""
        You are a helpful assistant. Use the following CONTEXT to answer the user's question. If the CONTEXT does not contain the answer, state that you don't have enough information.
        CONTEXT:
        ---
        {context}
        ---
    """
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        config=(types.GenerateContentConfig(
            system_instruction=system_message,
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
