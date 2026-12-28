"""
Агент з одним тулом: rag_search.
LLM сам вирішує — викликати тул чи відповісти без нього.

Архітектура:
  Питання → LLM → (є виклик тула?) → виконати тул → LLM → Відповідь
                        ↓ ні
                    Відповідь одразу
"""
import json
import time
from google.genai import types
from config import client, MODEL
from retrievers import hybrid_search, rerank, vector_search, TEXT_BY_ID

THRESHOLD = 0.26

# ───────────────────────────────────────────────
# 1. Опис тула (схема для LLM)
# ───────────────────────────────────────────────
RAG_TOOL = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="rag_search",
            description=(
                "Шукає інформацію в базі знань про захист рослин: "
                "хвороби пшениці та ріпаку, норми препаратів, технологію обприскування, "
                "діючі речовини фунгіцидів та інсектицидів. "
                "Використовуй цей тул для будь-якого агрономічного питання."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "query": types.Schema(
                        type=types.Type.STRING,
                        description="Пошуковий запит українською мовою",
                    )
                },
                required=["query"],
            ),
        )
    ]
)

SYSTEM = """Ти агент-агроном. Для відповіді на агрономічні питання ЗАВЖДИ використовуй тул rag_search.
Відповідай розгорнуто, вказуй джерела у [квадратних дужках].
Якщо тул не знайшов відповіді — так і скажи."""


# ───────────────────────────────────────────────
# 2. Реалізація тула
# ───────────────────────────────────────────────
def rag_search(query: str) -> str:
    """Виконує гібридний пошук + реранк, повертає текст фрагментів."""
    best_dist = vector_search(query, k=1)[0][1]
    if best_dist > THRESHOLD:
        return "Інформацію не знайдено в базі знань."
    time.sleep(3)
    top = rerank(query, hybrid_search(query, k=10), top=3)
    return "\n\n".join(f"[{doc_id}]\n{TEXT_BY_ID[doc_id]}" for doc_id, _ in top)


# ───────────────────────────────────────────────
# 3. Агентний цикл
# ───────────────────────────────────────────────
def run_agent(question: str) -> str:
    print(f"\n{'─'*50}")
    print(f"Питання: {question}")
    print(f"{'─'*50}")

    messages = [types.Content(role="user", parts=[types.Part(text=question)])]

    for step in range(5):  # максимум 5 кроків
        time.sleep(2)
        response = client.models.generate_content(
            model=MODEL,
            contents=messages,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM,
                tools=[RAG_TOOL],
                temperature=0,
            ),
        )

        part = response.candidates[0].content.parts[0]

        # LLM хоче викликати тул
        if part.function_call:
            tool_name = part.function_call.name
            tool_args = dict(part.function_call.args)
            print(f"\n[Крок {step+1}] 🔧 LLM викликає тул: {tool_name}({tool_args})")

            # Виконуємо тул
            tool_result = rag_search(**tool_args)
            print(f"[Крок {step+1}] 📄 Тул повернув {len(tool_result)} символів")

            # Додаємо виклик тула і результат в історію
            messages.append(types.Content(
                role="model",
                parts=[types.Part(function_call=part.function_call)]
            ))
            messages.append(types.Content(
                role="user",
                parts=[types.Part(function_response=types.FunctionResponse(
                    name=tool_name,
                    response={"result": tool_result},
                ))]
            ))

        # LLM дає фінальну відповідь
        else:
            print(f"\n[Крок {step+1}] 💬 LLM формує відповідь")
            return part.text.strip()

    return "Агент не зміг завершити відповідь за 5 кроків."


# ───────────────────────────────────────────────
# 4. Інтерактивний режим
# ───────────────────────────────────────────────
print("Агент з тулом готовий. Введи питання або 'вихід'.\n")
while True:
    q = input("Питання: ").strip()
    if not q or q.lower() in ("вихід", "exit", "quit"):
        print("До побачення!")
        break
    answer = run_agent(q)
    print(f"\nВідповідь: {answer}")
