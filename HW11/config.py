from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types
import chromadb

load_dotenv(Path(__file__).parent.parent / ".env")
client = genai.Client()

MODEL = "gemini-3.5-flash-lite"
EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768

CHROMA_PATH = "../HW10/chroma_db"
COLLECTION_NAME = "kb_gemini001_768"

chroma = chromadb.PersistentClient(path=CHROMA_PATH)
collection = chroma.get_collection(COLLECTION_NAME)


def embed_query(text):
    r = client.models.embed_content(
        model=EMBED_MODEL,
        contents=text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=EMBED_DIM,
        ),
    )
    return r.embeddings[0].values
