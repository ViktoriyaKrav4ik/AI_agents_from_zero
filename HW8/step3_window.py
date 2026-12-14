from google.genai import types
from config import client, MODEL

messages = [
    "Привіт! Мене звати Олена.",
    "Я шукаю ноутбук для роботи.",
    "Бюджет до 40 тисяч гривень.",
    "Як мене звати?",
]

def run_window(window_size: int):
    print(f"\n{'='*50}")
    print(f"WINDOW = {window_size}")
    print('='*50)

    history = []

    def ask(text: str) -> str:
        history.append(types.Content(role="user", parts=[types.Part(text=text)]))
        window = history[-window_size:]
        response = client.models.generate_content(model=MODEL, contents=window)
        history.append(types.Content(role="model", parts=[types.Part(text=response.text)]))
        print(f"[у контексті {len(window)} з {len(history) - 1} повідомлень]")
        return response.text

    for m in messages:
        print("USER:", m)
        print("MODEL:", ask(m), "\n")

for w in [3, 5, 7]:
    run_window(w)
