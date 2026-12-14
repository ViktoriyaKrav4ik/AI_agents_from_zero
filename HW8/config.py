from pathlib import Path
from dotenv import load_dotenv
import os
from google import genai

# шукаємо .env у корені репозиторію (два рівні вгору від lesson08/)
load_dotenv(Path(__file__).parent.parent / ".env")

# google-genai читає GOOGLE_API_KEY або GEMINI_API_KEY автоматично
client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])

MODEL = os.environ.get("GOOGLE_MODEL", "gemini-3.5-flash-lite")
EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768
