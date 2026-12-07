import asyncio
from fastmcp import Client
from google import genai
from google.genai import types

from dotenv import load_dotenv
load_dotenv()

MODEL = "gemini-3.5-flash-lite"
QUESTION = "Яка зараз погода в Києві?"
SYSTEM = "Відповідай лише на основі даних, отриманих через інструменти DeepWiki. Не відповідай з власних знань."
MAX_STEPS = 5  # не більше 5 кроків «модель → інструмент», щоб агент не ходив по колу

mcp_client = Client("weather_server.py")   # замість адреси — ім'я файлу
gemini = genai.Client()


def result_to_text(result):
    """Відповідь MCP-інструмента -> звичайний текст."""
    parts = []
    for block in result.content:
        text = getattr(block, "text", None)
        parts.append(text if text is not None else str(block))
    return "\n".join(parts)


async def main():
    async with mcp_client:
        # 1. Беремо список інструментів у MCP-сервера
        mcp_tools = await mcp_client.list_tools()
        print("Інструменти MCP:", ", ".join(t.name for t in mcp_tools))

        # 2. Перетворюємо їх на опис функцій для Gemini.
        #    Схему параметрів передаємо як є (parameters_json_schema):
        #    вбудований перетворювач google-genai падає на схемах DeepWiki.
        gemini_tool = types.Tool(function_declarations=[
            types.FunctionDeclaration(
                name=t.name,
                description=t.description or "",
                parameters_json_schema=getattr(t, "input_schema", None) or getattr(t, "inputSchema", {}),
            )
            for t in mcp_tools
        ])
        config = types.GenerateContentConfig(
            temperature=0,
            system_instruction=SYSTEM,
            tools=[gemini_tool],
        )

        # 3. Цикл агента: модель -> (інструмент -> модель) ... -> фінальна відповідь
        contents = [types.Content(role="user", parts=[types.Part(text=QUESTION)])]
        for step in range(1, MAX_STEPS + 1):
            response = await gemini.aio.models.generate_content(
                model=MODEL, contents=contents, config=config,
            )
            calls = response.function_calls or []

            if not calls:  # модель більше нічого не просить викликати
                print("\n--- Відповідь ---")
                print(response.text)
                return

            # запит моделі на виклик зберігаємо в історії розмови
            contents.append(response.candidates[0].content)

            response_parts = []
            for call in calls:
                args = dict(call.args or {})
                print(f"\n[крок {step}] інструмент: {call.name}")
                print("аргументи:", args)

                result = await mcp_client.call_tool(call.name, args, raise_on_error=False)
                text = result_to_text(result)
                print("відповідь інструмента (початок):", text[:300].replace("\n", " "))

                response_parts.append(
                    types.Part.from_function_response(name=call.name, response={"result": text})
                )

            # результати інструментів повертаємо моделі
            contents.append(types.Content(role="user", parts=response_parts))

        print(f"\nДосягнуто ліміту в {MAX_STEPS} кроків, фінальної відповіді немає.")


asyncio.run(main())
