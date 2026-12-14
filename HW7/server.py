import json
import logging
import sys
from pathlib import Path
from mcp.server.fastmcp import FastMCP

logging.basicConfig(stream=sys.stderr, level=logging.INFO)
log = logging.getLogger(__name__)

mcp = FastMCP("expense-tracker")

# Довготривала пам'ять — JSON-файл поруч із server.py
_DB_PATH = Path(__file__).parent / "expenses.json"


def _load() -> tuple[list[dict], int]:
    if _DB_PATH.exists():
        try:
            data = json.loads(_DB_PATH.read_text(encoding="utf-8"))
            expenses = data.get("expenses", [])
            next_id = data.get("next_id", len(expenses) + 1)
            log.info("Loaded %d expenses from %s", len(expenses), _DB_PATH)
            return expenses, next_id
        except (json.JSONDecodeError, KeyError) as e:
            log.warning("Could not read %s (%s), starting fresh", _DB_PATH, e)
    return [], 1


def _save() -> None:
    _DB_PATH.write_text(
        json.dumps({"expenses": EXPENSES, "next_id": _next_id}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


EXPENSES, _next_id = _load()


@mcp.tool()
def add_expense(amount: float, category: str, description: str = "") -> str:
    """Додає нову витрату до обліку.
    Використовуй, коли користувач каже, що витратив гроші, купив щось
    або просить записати витрату.
    Якщо сума від'ємна або нульова — повертає повідомлення про помилку,
    витрату не записує.
    """
    global _next_id
    if amount <= 0:
        return f"Помилка: сума має бути більше нуля, отримано {amount}."
    category = category.strip().lower()
    if not category:
        return "Помилка: категорія не може бути порожньою."
    expense = {
        "id": _next_id,
        "amount": round(amount, 2),
        "category": category,
        "description": description.strip(),
    }
    EXPENSES.append(expense)
    _next_id += 1
    _save()
    log.info("Added expense id=%d", expense["id"])
    return (
        f"Витрату записано (id {expense['id']}): "
        f"{expense['amount']} грн — {expense['category']}"
        + (f" ({expense['description']})" if expense["description"] else "")
        + f". Всього записів: {len(EXPENSES)}."
    )


@mcp.tool()
def get_category_summary(category: str) -> str:
    """Показує суму витрат за заданою категорією.
    Використовуй, коли користувач запитує, скільки витратив на конкретну
    категорію (їжа, транспорт, розваги тощо).
    Якщо категорія не знайдена — повертає список наявних категорій.
    """
    category = category.strip().lower()
    matching = [e for e in EXPENSES if e["category"] == category]
    if not matching:
        existing = sorted({e["category"] for e in EXPENSES})
        if existing:
            return (
                f"Категорія «{category}» не знайдена. "
                f"Наявні категорії: {', '.join(existing)}."
            )
        return "Витрат ще немає. Додайте першу витрату за допомогою add_expense."
    total = sum(e["amount"] for e in matching)
    lines = [f"  {e['id']}. {e['amount']} грн" + (f" — {e['description']}" if e["description"] else "") for e in matching]
    return (
        f"Категорія «{category}»: {len(matching)} запис(ів), разом {round(total, 2)} грн.\n"
        + "\n".join(lines)
    )


@mcp.tool()
def list_expenses() -> str:
    """Повертає повний список усіх записаних витрат із загальною сумою.
    Використовуй, коли користувач хоче побачити всі свої витрати або
    запитує загальну суму за весь час.
    Якщо витрат немає — повідомляє про це.
    """
    if not EXPENSES:
        return "Витрат ще немає. Додайте першу витрату за допомогою add_expense."
    total = sum(e["amount"] for e in EXPENSES)
    lines = [
        f"  {e['id']}. [{e['category']}] {e['amount']} грн"
        + (f" — {e['description']}" if e["description"] else "")
        for e in EXPENSES
    ]
    return f"Усі витрати ({len(EXPENSES)} шт., разом {round(total, 2)} грн):\n" + "\n".join(lines)


@mcp.tool()
def clear_expenses() -> str:
    """Очищає всі збережені витрати і скидає лічильник.
    Використовуй лише якщо користувач явно просить видалити всі дані.
    """
    global EXPENSES, _next_id
    count = len(EXPENSES)
    EXPENSES = []
    _next_id = 1
    _save()
    log.info("Cleared all expenses")
    return f"Усі витрати видалено ({count} записів). Пам'ять очищена."


@mcp.resource("expenses://all")
def all_expenses() -> str:
    """Повний список витрат у текстовому форматі для читання."""
    if not EXPENSES:
        return "Витрат немає."
    total = sum(e["amount"] for e in EXPENSES)
    lines = [
        f"{e['id']}|{e['category']}|{e['amount']}|{e['description']}"
        for e in EXPENSES
    ]
    return f"# Витрати (разом: {round(total, 2)} грн)\n" + "\n".join(lines)


if __name__ == "__main__":
    mcp.run(transport="stdio")
