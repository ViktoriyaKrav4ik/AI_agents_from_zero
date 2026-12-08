# Expense Tracker MCP Server

MCP-сервер для простого обліку витрат у межах однієї сесії.

## Інструменти

| Інструмент | Що робить |
|---|---|
| `add_expense` | Записує витрату: сума, категорія, опис (опціонально) |
| `get_category_summary` | Показує суму та перелік витрат за категорією |
| `list_expenses` | Виводить усі витрати із загальною сумою |

Ресурс `expenses://all` — весь список у текстовому форматі.

## Запуск

```bash
cd HW7
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
mcp dev server.py             # MCP Inspector
```

## Найважче

Найважче було написати docstring так, щоб модель самостійно зрозуміла *коли* викликати інструмент, а не лише *що* він робить.
