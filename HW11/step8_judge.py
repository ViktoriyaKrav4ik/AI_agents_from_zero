import json
from google.genai import types
from config import client, MODEL
from retrievers import TEXT_BY_ID

NO_ANSWER = "У базі знань немає відповіді на це питання."

JUDGE = """Ти суворий перевіряльник. Тобі дано фрагменти (єдине джерело правди) і відповідь асистента.
Розбий відповідь на окремі твердження і для кожного перевір, чи воно ПРЯМО підтверджується фрагментами.
Поверни JSON:
{"total_claims": число, "supported_claims": число, "unsupported_claims": ["твердження", ...]}"""

answers = json.load(open("answers.json", encoding="utf-8"))
scores = []

for a in answers:
    if a["answer"] == NO_ANSWER or not a["used_ids"]:
        print(f"{a['id']}: відмова — суддя не потрібен")
        continue

    context = "\n\n".join(f"[{i}] {TEXT_BY_ID[i]}" for i in a["used_ids"])
    r = client.models.generate_content(
        model=MODEL,
        contents=f"Фрагменти:\n{context}\n\nВідповідь асистента:\n{a['answer']}",
        config=types.GenerateContentConfig(
            system_instruction=JUDGE,
            temperature=0,
            response_mime_type="application/json",
        ),
    )
    v = json.loads(r.text)
    faith = v["supported_claims"] / max(v["total_claims"], 1)
    scores.append(faith)
    print(f"{a['id']}: достовірність {faith:.2f}  непідтверджене: {v['unsupported_claims']}")

print(f"\nСередня достовірність: {sum(scores) / len(scores):.2f}")
