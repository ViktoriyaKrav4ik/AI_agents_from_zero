"""Simple MCP client: runs server.py + OpenAI API in an agentic loop."""
import asyncio
import json
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

load_dotenv(Path(__file__).parent.parent / ".env")

SERVER = Path(__file__).parent / "server.py"
MODEL = "gpt-4o-mini"


def _mcp_tool_to_openai(tool) -> dict:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description or "",
            "parameters": tool.inputSchema,
        },
    }


async def run():
    client = OpenAI()

    params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER)],
    )

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools_response = await session.list_tools()
            tools = [_mcp_tool_to_openai(t) for t in tools_response.tools]

            print(f"Підключено до expense-tracker. Інструментів: {len(tools)}")
            print("Пиши природньою мовою. Ctrl+C для виходу.\n")

            messages = []

            while True:
                try:
                    user_input = input("Ти: ").strip()
                except (KeyboardInterrupt, EOFError):
                    print("\nВихід.")
                    break

                if not user_input:
                    continue

                messages.append({"role": "user", "content": user_input})

                # Agentic loop: модель може зробити кілька викликів поспіль
                while True:
                    response = client.chat.completions.create(
                        model=MODEL,
                        tools=tools,
                        messages=messages,
                    )

                    msg = response.choices[0].message
                    messages.append(msg)

                    if msg.tool_calls:
                        for call in msg.tool_calls:
                            args = json.loads(call.function.arguments)
                            print(f"  [виклик інструмента: {call.function.name}({args})]")
                            result = await session.call_tool(call.function.name, args)
                            text = result.content[0].text if result.content else ""
                            print(f"  [результат: {text}]")
                            messages.append({
                                "role": "tool",
                                "tool_call_id": call.id,
                                "content": text,
                            })
                    else:
                        print(f"GPT: {msg.content}\n")
                        break


if __name__ == "__main__":
    asyncio.run(run())
