import re
import json
from rank_bm25 import BM25Okapi
from google.genai import types
from config import client, MODEL, collection, embed_query

_all = collection.get(include=["documents", "metadatas"])
IDS = _all["ids"]
DOCS = _all["documents"]
TEXT_BY_ID = dict(zip(IDS, DOCS))


def tokenize(text):
    return re.findall(r"\w+", text.lower())


bm25 = BM25Okapi([tokenize(d) for d in DOCS])


def vector_search(question, k=10):
    res = collection.query(
        query_embeddings=[embed_query(question)],
        n_results=k,
        include=["distances"],
    )
    return list(zip(res["ids"][0], res["distances"][0]))


def keyword_search(question, k=10):
    scores = bm25.get_scores(tokenize(question))
    ranked = sorted(zip(IDS, scores), key=lambda x: x[1], reverse=True)
    return [(doc_id, s) for doc_id, s in ranked[:k] if s > 0]


def rrf(result_lists, k=60, top=10):
    total = {}
    for results in result_lists:
        for rank, (doc_id, _) in enumerate(results, start=1):
            total[doc_id] = total.get(doc_id, 0) + 1 / (k + rank)
    ranked = sorted(total.items(), key=lambda x: x[1], reverse=True)
    return ranked[:top]


def hybrid_search(question, k=10):
    return rrf([vector_search(question, k), keyword_search(question, k)], top=k)


def rerank(question, candidates, top=3):
    numbered = "\n\n".join(
        f"[{i}] {TEXT_BY_ID[doc_id]}" for i, (doc_id, _) in enumerate(candidates)
    )
    prompt = f"""Оціни, наскільки кожен фрагмент допомагає відповісти на питання.
Оцінка від 0 (зовсім не допомагає) до 10 (містить пряму відповідь).
Поверни ЛИШЕ JSON-список чисел у тому ж порядку, що й фрагменти.
Кількість чисел має дорівнювати кількості фрагментів ({len(candidates)}).

Питання: {question}

Фрагменти:
{numbered}"""

    r = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
        ),
    )
    try:
        scores = json.loads(r.text)
        if len(scores) != len(candidates):
            raise ValueError("кількість оцінок не збігається")
    except Exception as e:
        print(f"  ⚠ Реранкер повернув некоректну відповідь ({e}), залишаю порядок без змін")
        return candidates[:top]

    ranked = sorted(zip([c[0] for c in candidates], scores), key=lambda x: x[1], reverse=True)
    return ranked[:top]
