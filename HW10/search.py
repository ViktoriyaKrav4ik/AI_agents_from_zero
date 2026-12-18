"""
ДЗ 10 — Кроки 4–6. Пошук у ChromaDB (без повторної індексації).
Запуск: python search.py

Містить:
  - Крок 4: search() — пошук з відстанями і порогом
  - Крок 5: compare_bruteforce() — порівняння з перебором (як у ДЗ 9)
  - Крок 6: демонстрація фільтра за метаданими
"""

import os
import sys
import numpy as np
from pathlib import Path
from dotenv import load_dotenv
import chromadb
from google import genai
from google.genai import types

load_dotenv(Path(__file__).parent.parent / ".env")

gclient = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
EMB_MODEL, DIM = "gemini-embedding-001", 768
THRESHOLD = 0.6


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


# ——— Підключення до існуючої колекції (без індексації) ———
db = chromadb.PersistentClient(path="./chroma_db")
col = db.get_collection("kb_gemini001_768")


# ——— Крок 4. Пошук ———

def search(question, k=3, where=None):
    q = embed([question], "RETRIEVAL_QUERY")[0]
    kwargs = dict(
        query_embeddings=[q],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    if where:
        kwargs["where"] = where

    res = col.query(**kwargs)
    out = []
    for doc_id, doc, meta, dist in zip(
        res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        sim = round(1 - dist, 3)
        out.append(
            {
                "id": doc_id,
                "distance": round(dist, 3),
                "similarity": sim,
                "passed": sim >= THRESHOLD,
                "text": doc[:80],
            }
        )
    return out


# ——— Крок 5. Порівняння з перебором (як у ДЗ 9) ———

def compare_bruteforce(question):
    """Шукає питання перебором по збережених векторах (без повторного embed)."""
    q_vec = np.array(embed([question], "RETRIEVAL_QUERY")[0])
    q_vec = q_vec / np.linalg.norm(q_vec)

    # Завантажуємо вектори з ChromaDB (не embed повторно — бережемо квоту)
    data = col.get(include=["embeddings", "metadatas"])
    scored = []
    for doc_id, vec in zip(data["ids"], data["embeddings"]):
        v = np.array(vec)
        v = v / np.linalg.norm(v)
        sim = float(q_vec @ v)
        scored.append((round(sim, 3), doc_id))

    scored.sort(reverse=True)
    return scored[:3]


# ——— 6 тестових питань (ті самі, що в ДЗ 9) ———

TEST_QUESTIONS = [
    "Яка норма витрати тебуконазолу для захисту пшениці від хвороб?",
    "Яку кількість робочого розчину використовують при наземному обприскуванні пшениці у фазу колосіння?",
    "На листях пшениці з'явився білий порошкоподібний наліт. Що це за хвороба і скільки врожаю можна втратити?",
    "Як захистити ріпак від грибкового ураження стебел під час цвітіння?",
    "Який зараз курс долара до гривні?",
    "Скільки коштує трактор John Deere 8R 410?",
]

FILTER_QUESTION = "Яка норма витрати тебуконазолу?"


def main():
    # ——— Крок 4 ———
    print("=" * 70)
    print("КРОК 4. Пошук з відстанями (Chroma)")
    print("=" * 70)
    for q in TEST_QUESTIONS:
        print(f"\n? {q}")
        for r in search(q):
            flag = "✓" if r["passed"] else "✗"
            print(
                f"  {flag} id={r['id']}  dist={r['distance']}  "
                f"sim={r['similarity']}  поріг: {'так' if r['passed'] else 'ні'}"
            )
            print(f"    текст: {r['text']}...")

    # ——— Крок 5 ———
    print("\n" + "=" * 70)
    print("КРОК 5. Порівняння Chroma vs перебір")
    print("=" * 70)
    print("(Перебір читає вектори з ChromaDB — без повторного embed)")
    for q in TEST_QUESTIONS:
        chroma_ids = [r["id"] for r in search(q)]
        bruteforce_ids = [item[1] for item in compare_bruteforce(q)]
        match = "ЗБІГЛИСЯ ПОВНІСТЮ" if chroma_ids == bruteforce_ids else (
            "ЧАСТКОВО" if set(chroma_ids) & set(bruteforce_ids) else "НЕ ЗБІГЛИСЯ"
        )
        print(f"\n? {q}")
        print(f"  Chroma:    {chroma_ids}")
        print(f"  Перебір:   {bruteforce_ids}")
        print(f"  Результат: {match}")

    # ——— Крок 6 ———
    print("\n" + "=" * 70)
    print("КРОК 6. Фільтр за метаданими")
    print("=" * 70)
    print(f"\nПитання: «{FILTER_QUESTION}»\n")

    print("Без фільтра:")
    for r in search(FILTER_QUESTION):
        print(f"  dist={r['distance']}  sim={r['similarity']}  {r['id']}")

    print("\nФільтр: source = pesticide_catalogue_2024.pdf")
    for r in search(FILTER_QUESTION, where={"source": "pesticide_catalogue_2024.pdf"}):
        print(f"  dist={r['distance']}  sim={r['similarity']}  {r['id']}")

    print("\nФільтр: source = application_guide_2024.pdf (тебуконазол там відсутній)")
    for r in search(FILTER_QUESTION, where={"source": "application_guide_2024.pdf"}):
        print(f"  dist={r['distance']}  sim={r['similarity']}  поріг: {'так' if r['passed'] else 'ні'}  {r['id']}")


if __name__ == "__main__":
    main()
