import tiktoken

encoding = tiktoken.encoding_for_model("gpt-4o")

system_message = """Perform Sentiment analysis of the review presented in the user message.
The result should be positive or negative. Do not justify your response."""

tokens = encoding.encode(system_message)

print("Encoding:", encoding.name)
print("Num tokens:", len(tokens))
print(tokens)
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os

load_dotenv()

model = ChatOpenAI(model="gpt-4o-mini")

response = model.invoke([
    {"role": "system", "content": "You are a helpful assistant"},
    {"role": "user", "content": "What is an AI agent?"}
])

print(response.content)