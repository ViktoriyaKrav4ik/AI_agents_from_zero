import json
import time
from google.genai import types
from config import client, MODEL
from eval_utils import TESTS
from retrievers import vector_search, hybrid_search, rerank, TEXT_BY_ID

THRESHOLD = 0.26   # max відстань для питань з відповіддю = 0.230, min без відповіді = 0.292
NO_ANSWER = "У базі знань немає відповіді на це питання."

SYSTEM = f"""Ти асистент-експерт, який відповідає ЛИШЕ на основі наданих фрагментів.
Правила:
1. Використовуй тільки інформацію з фрагментів. Не додавай знань ззовні.
2. Давай розгорнуту, зв'язну відповідь: поясни суть, наведи всі релевантні деталі з фрагментів, додай контекст якщо він є у фрагментах.
3. Поєднуй інформацію з кількох фрагментів в один зв'язний текст.
4. Після кожного твердження вказуй джерело у квадратних дужках, наприклад [doc_03].
5. Якщо у фрагментах немає відповіді, відповідай рівно: "{NO_ANSWER}"
6. Не вгадуй числа, дати та імена."""


def answer(question):
    best_distance = vector_search(question, k=1)[0][1]
    if best_distance > THRESHOLD:
        return NO_ANSWER, []

    for attempt in range(3):
        try:
            time.sleep(10)
            top = rerank(question, hybrid_search(question, k=10), top=3)
            break
        except Exception as e:
            if attempt == 2:
                raise
            print(f"  ⚠ Спроба {attempt+1} невдала ({e}), повторюю...")
            time.sleep(30)
    context = "\n\n".join(f"[{doc_id}] {TEXT_BY_ID[doc_id]}" for doc_id, _ in top)

    for attempt in range(3):
        try:
            time.sleep(5)
            r = client.models.generate_content(
                model=MODEL,
                contents=f"Фрагменти:\n{context}\n\nПитання: {question}",
                config=types.GenerateContentConfig(system_instruction=SYSTEM, temperature=0),
            )
            return r.text.strip(), [doc_id for doc_id, _ in top]
        except Exception as e:
            if attempt == 2:
                raise
            print(f"  ⚠ Генерація: спроба {attempt+1} невдала, повторюю...")
            time.sleep(30)


results = []
for t in TESTS:
    text, used = answer(t["question"])
    print(f"\n{t['id']}: {t['question']}\nВикористано: {used}\nВідповідь: {text}")
    results.append({"id": t["id"], "question": t["question"], "answer": text, "used_ids": used})

json.dump(results, open("answers.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("\nЗбережено в answers.json")
