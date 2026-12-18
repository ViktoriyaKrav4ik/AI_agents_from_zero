"""
ДЗ 10 — Крок 2–3. Індексація бази знань у ChromaDB.
Запуск: python index.py

Перший запуск — створює колекцію і додає 28 чанків.
Повторний запуск — upsert ідемпотентний, кількість записів не змінюється.
"""

import os
from pathlib import Path
from dotenv import load_dotenv
import chromadb
from google import genai
from google.genai import types

from chunks import chunks

load_dotenv(Path(__file__).parent.parent / ".env")

gclient = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
EMB_MODEL, DIM = "gemini-embedding-001", 768


def embed(texts, task_type):
    resp = gclient.models.embed_content(
        model=EMB_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=DIM,
        ),
    )
    return [e.values for e in resp.embeddings]


# ——— Підключення до ChromaDB ———
db = chromadb.PersistentClient(path="./chroma_db")
col = db.get_or_create_collection(
    name="kb_gemini001_768",
    configuration={"hnsw": {"space": "cosine"}},
)

# ——— Upsert (ідемпотентний) ———
print(f"Векторизую {len(chunks)} чанків...")
embeddings = embed([c["text"] for c in chunks], "RETRIEVAL_DOCUMENT")

col.upsert(
    ids=[c["id"] for c in chunks],
    documents=[c["text"] for c in chunks],
    embeddings=embeddings,
    metadatas=[
        {
            "source": c["source"],
            "chunk_index": c["chunk_index"],
            "emb_model": EMB_MODEL,
        }
        for c in chunks
    ],
)

print(f"Записів у колекції: {col.count()}")
print(f"chroma_db розташована: {Path('./chroma_db').resolve()}")

# ——— Крок 3: Експеримент з випадковими ID ———
import uuid

print("\n--- Експеримент: випадкові ID (окрема колекція) ---")
col_test = db.get_or_create_collection(
    name="kb_test_random_ids",
    configuration={"hnsw": {"space": "cosine"}},
)

for run in range(1, 3):
    random_ids = [str(uuid.uuid4()) for _ in chunks]
    col_test.add(
        ids=random_ids,
        documents=[c["text"] for c in chunks],
        embeddings=embeddings,
        metadatas=[{"source": c["source"], "chunk_index": c["chunk_index"]} for c in chunks],
    )
    print(f"  Запуск {run}: col_test.count() = {col_test.count()}")

db.delete_collection("kb_test_random_ids")
print("  Тестову колекцію видалено.")
