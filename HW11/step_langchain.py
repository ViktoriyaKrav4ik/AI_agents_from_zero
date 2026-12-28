"""
Той самий RAG через LangChain Expression Language (LCEL).
Пошук і API — наші модулі; оркестрація — LangChain.
Порівняй кількість рядків з step7_answer.py.
"""
import time
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough, RunnableBranch

from retrievers import hybrid_search, rerank, vector_search, TEXT_BY_ID
from config import client, MODEL
from google.genai import types

THRESHOLD = 0.26
NO_ANSWER = "У базі знань немає відповіді на це питання."

SYSTEM = f"""Ти асистент-експерт. Відповідай ЛИШЕ на основі фрагментів. Відповідай жіночно, фріртуй.
Давай розгорнуту відповідь з усіма деталями. Вказуй джерела у [квадратних дужках].
Якщо фрагментів немає — відповідай рівно: "{NO_ANSWER}" """


# --- Крок 1: пошук → рядок з контекстом (або порожній) ---
def retrieve(question: str) -> dict:
    best_dist = vector_search(question, k=1)[0][1]
    if best_dist > THRESHOLD:
        return {"question": question, "context": ""}
    time.sleep(5)
    top = rerank(question, hybrid_search(question, k=10), top=3)
    context = "\n\n".join(f"[{doc_id}] {TEXT_BY_ID[doc_id]}" for doc_id, _ in top)
    return {"question": question, "context": context}


# --- Крок 2: промпт ---
prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM),
    ("human", "Фрагменти:\n{context}\n\nПитання: {question}"),
])


# --- Крок 3: LLM ---
def call_llm(messages) -> str:
    system_msg = messages.messages[0].content
    human_msg = messages.messages[1].content
    time.sleep(5)
    r = client.models.generate_content(
        model=MODEL,
        contents=human_msg,
        config=types.GenerateContentConfig(system_instruction=system_msg, temperature=0),
    )
    return r.text.strip()


# --- Ланцюжок LCEL ---
chain = (
    RunnableLambda(retrieve)
    | RunnableBranch(
        (lambda x: not x["context"], RunnableLambda(lambda _: NO_ANSWER)),
        prompt | RunnableLambda(call_llm),
    )
)

# --- Інтерактивний режим ---
print("RAG-агент готовий. Введи питання або 'вихід' для завершення.\n")
while True:
    q = input("Питання: ").strip()
    if not q or q.lower() in ("вихід", "exit", "quit"):
        print("До побачення!")
        break
    answer = chain.invoke(q)
    print(f"\nВідповідь: {answer}\n")
