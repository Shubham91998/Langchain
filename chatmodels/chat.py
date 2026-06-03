from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

model = init_chat_model(
    "gemini-2.5-flash-lite",
    model_provider="google_genai"
)

response = model.invoke("What is cricket?")
print(response.content)