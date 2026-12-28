# Домашнє завдання. Заняття 11: Просунутий RAG — якість і оптимізація

**Назва для LMS:** ДЗ 11. Вимірюємо і покращуємо свій RAG: гібридний пошук, реранкінг, чесні відмови

## Мета

Перестати оцінювати RAG «на око». Ви складете золотий набір питань, виміряєте свій RAG з ДЗ 10 цифрами і крок за кроком додасте три покращення: пошук за словами, гібридний пошук і реранкер на Gemini. Наприкінці навчите RAG чесно казати «не знаю» і перевірите відповіді за допомогою LLM-судді.

## Що знадобиться

- Python 3.10+
- Ключ Gemini API з Google AI Studio (той самий, що на попередніх заняттях)
- **Ваша база Chroma з ДЗ 10** (папка з базою + назва колекції). Якщо бази немає, спершу запустіть свій скрипт індексації з ДЗ 10.
- Бібліотеки: `google-genai`, `chromadb`, `rank-bm25`, `python-dotenv`
- Орієнтовний час: **3 години**

Кожен крок — окремий файл, який запускається самостійно. Не об'єднуйте все в один скрипт.

## Крок 1. Підготовка середовища

Створіть папку `lesson11` поруч із папкою `lesson10`:

```bash
mkdir lesson11 && cd lesson11
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install google-genai chromadb rank-bm25 python-dotenv
```

Створіть файл `.env`:

```text
GEMINI_API_KEY=ваш_ключ
```

Створіть файл `config.py`. **Обов'язково** змініть `CHROMA_PATH` і `COLLECTION_NAME` на свої значення з ДЗ 10:

```python
from dotenv import load_dotenv
from google import genai
from google.genai import types
import chromadb

load_dotenv()
client = genai.Client()

MODEL = "gemini-2.5-flash"          # перевірте актуальну назву в AI Studio
EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768                     # має збігатися з ДЗ 10!

CHROMA_PATH = "../lesson10/chroma_db"   # шлях до бази з ДЗ 10
COLLECTION_NAME = "knowledge_base"      # назва колекції з ДЗ 10

chroma = chromadb.PersistentClient(path=CHROMA_PATH)
collection = chroma.get_collection(COLLECTION_NAME)


def embed_query(text):
    r = client.models.embed_content(
        model=EMBED_MODEL,
        contents=text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=EMBED_DIM,
        ),
    )
    return r.embeddings[0].values
```

Перевірте підключення файлом `step1_check.py`:

```python
from config import collection

print("Фрагментів у базі:", collection.count())
data = collection.get(limit=3, include=["documents", "metadatas"])
for doc_id, doc, meta in zip(data["ids"], data["documents"], data["metadatas"]):
    print(f"\n[{doc_id}] {meta}\n{doc[:150]}...")
```

Має вивестися 20+ фрагментів і три приклади з ID та метаданими. Додайте `.env` у `.gitignore`.

## Крок 2. Складіть золотий набір питань

Подивіться, що лежить у вашій базі (вивід кроку 1 або `collection.get()`), і створіть файл `test_set.json` з **10 питаннями**:

- **6 звичайних** питань, відповідь на які є в базі
- **2 питання з точним словом**: код, номер, прізвище, назва, абревіатура, дата (якщо у ваших документах таких немає — додайте в базу 2 фрагменти з кодами через свій скрипт з ДЗ 10)
- **2 питання без відповіді**: теми, яких у базі точно немає

Формат:

```json
[
  {
    "id": "q01",
    "type": "звичайне",
    "question": "Скільки днів є на повернення товару?",
    "expected_ids": ["doc_03"],
    "expected_answer": "14 днів"
  },
  {
    "id": "q07",
    "type": "з кодом",
    "question": "Яка гарантія на модель ТК-4417?",
    "expected_ids": ["doc_13"],
    "expected_answer": "36 місяців"
  },
  {
    "id": "q09",
    "type": "без відповіді",
    "question": "Чи є у вас доставка дронами?",
    "expected_ids": [],
    "expected_answer": "НЕМАЄ У БАЗІ"
  }
]
```

`expected_ids` — ID фрагментів, у яких **справді** є відповідь (може бути кілька). Для питань без відповіді — порожній список `[]`.

**Спочатку прогноз.** До запуску будь-якого коду запишіть у `report.md`:
1. Для кожного з 8 питань з відповіддю — хто, на вашу думку, знайде правильний фрагмент краще: пошук за змістом чи пошук за словами?
2. Яким, на вашу думку, буде Hit Rate@3 у звичайного векторного пошуку (число від 0 до 1)?

## Крок 3. Модуль пошуку і вимірювання векторного пошуку

Створіть файл `retrievers.py`. У ньому будуть усі види пошуку — ми додаватимемо їх поступово, але код можна скопіювати одразу цілком:

```python
import re
import json
from rank_bm25 import BM25Okapi
from google.genai import types
from config import client, MODEL, collection, embed_query

# --- Усі фрагменти бази (потрібні для пошуку за словами) ---
_all = collection.get(include=["documents", "metadatas"])
IDS = _all["ids"]
DOCS = _all["documents"]
TEXT_BY_ID = dict(zip(IDS, DOCS))


def tokenize(text):
    """Розбиваємо текст на слова в нижньому регістрі."""
    return re.findall(r"\w+", text.lower())


bm25 = BM25Okapi([tokenize(d) for d in DOCS])


# --- 1. Пошук за змістом (вектори, Chroma) ---
def vector_search(question, k=10):
    res = collection.query(
        query_embeddings=[embed_query(question)],
        n_results=k,
        include=["distances"],
    )
    return list(zip(res["ids"][0], res["distances"][0]))  # [(id, відстань)]


# --- 2. Пошук за словами (BM25) ---
def keyword_search(question, k=10):
    scores = bm25.get_scores(tokenize(question))
    ranked = sorted(zip(IDS, scores), key=lambda x: x[1], reverse=True)
    return [(doc_id, s) for doc_id, s in ranked[:k] if s > 0]


# --- 3. Злиття за місцями (RRF) ---
def rrf(result_lists, k=60, top=10):
    total = {}
    for results in result_lists:
        for rank, (doc_id, _) in enumerate(results, start=1):
            total[doc_id] = total.get(doc_id, 0) + 1 / (k + rank)
    ranked = sorted(total.items(), key=lambda x: x[1], reverse=True)
    return ranked[:top]


def hybrid_search(question, k=10):
    return rrf([vector_search(question, k), keyword_search(question, k)], top=k)


# --- 4. Реранкер на Gemini ---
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
```

Створіть файл `eval_utils.py` — він рахує метрики:

```python
import json

TESTS = json.load(open("test_set.json", encoding="utf-8"))


def hit_and_rr(found_ids, expected_ids):
    """Повертає (влучання 0/1, бали за позицію)."""
    for rank, doc_id in enumerate(found_ids, start=1):
        if doc_id in expected_ids:
            return 1, 1 / rank
    return 0, 0.0


def evaluate(name, search_fn, k=3):
    hits, rrs = [], []
    print(f"=== {name} ===")
    for t in TESTS:
        if not t["expected_ids"]:        # питання без відповіді тут не рахуємо
            continue
        found = [doc_id for doc_id, _ in search_fn(t["question"])][:k]
        h, rr = hit_and_rr(found, t["expected_ids"])
        hits.append(h)
        rrs.append(rr)
        mark = "✅" if h else "❌"
        print(f"{mark} {t['id']} ({t['type']}): знайдено {found}, очікувано {t['expected_ids']}")
    hit_rate = sum(hits) / len(hits)
    mrr = sum(rrs) / len(rrs)
    print(f"\n{name}: Hit Rate@{k} = {hit_rate:.2f}   MRR = {mrr:.2f}\n")
    return hit_rate, mrr
```

Файл `step3_vector.py`:

```python
from retrievers import vector_search
from eval_utils import evaluate

evaluate("Пошук за змістом (вектори)", vector_search)
```

Запустіть і запишіть у `report.md` Hit Rate@3 і MRR. Порівняйте з прогнозом з кроку 2.

## Крок 4. Пошук за словами (BM25)

Файл `step4_keyword.py`:

```python
from retrievers import keyword_search
from eval_utils import evaluate

evaluate("Пошук за словами (BM25)", keyword_search)
```

Запустіть. У `report.md` запишіть:
- Hit Rate@3 і MRR
- На яких питаннях BM25 виграв у векторів, а на яких програв
- Чи підтвердився ваш прогноз з кроку 2 (пункт 1)

Підказка: подивіться на питання, де BM25 програв. Чи немає там різних форм одного слова («договір» / «договору»)?

## Крок 5. Гібридний пошук

Файл `step5_hybrid.py`:

```python
from retrievers import hybrid_search
from eval_utils import evaluate

evaluate("Гібридний пошук (RRF)", hybrid_search)
```

Запустіть і запишіть метрики. Дайте відповідь у звіті: чи став гібрид кращим за **обидва** окремі пошуки? Якщо ні — чому, на вашу думку?

## Крок 6. Гібридний пошук + реранкер

Файл `step6_rerank.py`:

```python
from retrievers import hybrid_search, rerank
from eval_utils import evaluate


def hybrid_plus_rerank(question):
    candidates = hybrid_search(question, k=10)   # етап 1: широка сітка
    return rerank(question, candidates, top=3)   # етап 2: сито

evaluate("Гібрид + реранкер (Gemini)", hybrid_plus_rerank)
```

Цей крок робить 8 викликів Gemini — це нормально. Якщо отримали помилку ліміту (429), зачекайте хвилину і запустіть знову.

Запишіть метрики. Тепер у вас є чотири пари чисел — зведіть їх у звіті в текстовому блоці:

```text
Варіант                    Hit Rate@3   MRR
Вектори                    0.__         0.__
Слова (BM25)               0.__         0.__
Гібрид (RRF)               0.__         0.__
Гібрид + реранкер          0.__         0.__
```

## Крок 7. Відповідь з цитатами і чесні відмови

Тепер займемося генерацією. Спочатку дізнайтеся, які відстані має ваш векторний пошук. Файл `step7a_distances.py`:

```python
from eval_utils import TESTS
from retrievers import vector_search

for t in TESTS:
    best_id, best_dist = vector_search(t["question"], k=1)[0]
    print(f"{t['id']} ({t['type']}): найкраща відстань = {best_dist:.3f}")
```

Подивіться: у питань без відповіді відстань має бути **більшою**. Оберіть поріг між ними (або візьміть свій поріг з ДЗ 10) і впишіть у наступний файл.

Файл `step7_answer.py`:

```python
import json
from google.genai import types
from config import client, MODEL
from eval_utils import TESTS
from retrievers import vector_search, hybrid_search, rerank, TEXT_BY_ID

THRESHOLD = 0.35   # ⚠ максимальна косинусна ВІДСТАНЬ — підставте свій поріг!
NO_ANSWER = "У базі знань немає відповіді на це питання."

SYSTEM = f"""Ти асистент, який відповідає ЛИШЕ на основі наданих фрагментів.
Правила:
1. Використовуй тільки інформацію з фрагментів. Не додавай знань ззовні.
2. Після кожного твердження вказуй джерело у квадратних дужках, наприклад [doc_03].
3. Якщо у фрагментах немає відповіді, відповідай рівно: "{NO_ANSWER}"
4. Не вгадуй числа, дати та імена."""


def answer(question):
    # Запобіжник 1: поріг релевантності
    best_distance = vector_search(question, k=1)[0][1]
    if best_distance > THRESHOLD:
        return NO_ANSWER, []

    # Найкращий пошук з кроку 6
    top = rerank(question, hybrid_search(question, k=10), top=3)
    context = "\n\n".join(f"[{doc_id}] {TEXT_BY_ID[doc_id]}" for doc_id, _ in top)

    # Запобіжники 2 і 3: суворий промпт і цитати
    r = client.models.generate_content(
        model=MODEL,
        contents=f"Фрагменти:\n{context}\n\nПитання: {question}",
        config=types.GenerateContentConfig(system_instruction=SYSTEM, temperature=0),
    )
    return r.text.strip(), [doc_id for doc_id, _ in top]


results = []
for t in TESTS:
    text, used = answer(t["question"])
    print(f"\n{t['id']}: {t['question']}\nВикористано: {used}\nВідповідь: {text}")
    results.append({"id": t["id"], "question": t["question"], "answer": text, "used_ids": used})

json.dump(results, open("answers.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("\nЗбережено в answers.json")
```

У звіті запишіть:
- Який поріг обрали і чому
- Чи відмовився RAG на обох питаннях без відповіді
- Чи не відмовився він **помилково** на якомусь питанні, де відповідь є (якщо так — поріг занадто суворий)
- Чи в кожній відповіді є посилання на джерело `[doc_...]`

## Крок 8. LLM-суддя: перевіряємо достовірність

Файл `step8_judge.py`:

```python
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
```

Запустіть. У звіті:
- Середня достовірність
- Якщо є непідтверджені твердження — випишіть одне і поясніть, звідки воно, на вашу думку, взялося (вигадка? знання моделі з навчання? суддя помилився?)
- **Перевірте суддю вручну:** візьміть 2 будь-які вердикти і напишіть, чи погоджуєтеся ви з ним

## Крок 9. Звіт

Файл `report.md` має містити:

1. **Прогнози** з кроку 2 (записані до запуску)
2. **Зведений блок метрик** з кроку 6 (чотири варіанти пошуку)
3. **Висновок про пошук** (3–5 речень): який варіант найкращий на вашій базі, на яких типах питань кожен пошук виграє, чи варто в реальному проєкті вмикати реранкер з огляду на вартість і час
4. **Результати кроку 7:** поріг, відмови, наявність цитат
5. **Результати кроку 8:** середня достовірність і ручна перевірка судді
6. **Одне речення:** яке покращення з уроку дало найбільший ефект саме на вашій базі

## Що здати

```text
lesson11/
├── config.py            (без ключа!)
├── test_set.json
├── retrievers.py
├── eval_utils.py
├── step1_check.py … step8_judge.py
├── answers.json
└── report.md
```

Файл `.env` і папку бази Chroma **не здавати**.

## Чекліст перед здачею

- [ ] `test_set.json` містить 10 питань: 6 звичайних, 2 з точним словом, 2 без відповіді
- [ ] Прогнози записані у звіт **до** запуску коду
- [ ] Метрики пораховано для всіх чотирьох варіантів пошуку
- [ ] Обрано поріг, і обидва питання без відповіді отримали чесну відмову
- [ ] Відповіді містять посилання на джерела `[doc_...]`
- [ ] Суддю запущено, 2 вердикти перевірено вручну
- [ ] Ключ API не потрапив у жоден файл

## Критерії зарахування

**Зараховано, якщо:**
- Усі кроки 1–8 запускаються без помилок
- У звіті є прогнози, зведений блок метрик і висновки
- Золотий набір містить питання всіх трьох типів
- Хоча б одне питання без відповіді отримало чесну відмову
- Висновок спирається на ваші **цифри**, а не на загальні фрази

**Не зараховано, якщо:**
- Немає прогнозів або вони очевидно записані після запуску
- Немає питань без відповіді в тестовому наборі
- Метрики не пораховано або вигадано
- Ключ API є у зданих файлах

## Часті помилки

- **`EMBED_DIM` не збігається з ДЗ 10.** Chroma видасть помилку про розмірність. Використовуйте ту саму розмірність, що й під час індексації.
- **`expected_ids` не збігаються з реальними ID.** Скопіюйте ID з виводу `step1_check.py` або `collection.get()`, не вигадуйте їх.
- **Поріг перевернутий.** Chroma повертає **відстань**: менше = схожіше. Відмова — коли відстань **більша** за поріг.
- **Усі метрики рівні 1.00.** Питання надто прості або скопійовані з тексту фрагментів дослівно. Перефразуйте питання своїми словами, як спитав би реальний користувач.
- **BM25 знаходить 0 результатів.** Нормально для питань без спільних слів з базою: функція відкидає фрагменти з нульовою оцінкою.
- **Реранкер пише «некоректна відповідь».** Код захищений: використовується порядок без змін. Якщо це стається часто — перевірте, чи назва моделі правильна.
- **Помилка 429 (забагато запитів).** Безкоштовний ліміт. Зачекайте хвилину і запустіть крок знову.
- **Гібрид гірший за вектори.** Таке буває на маленьких базах без кодів — це теж результат. Поясніть його у звіті, не підганяйте цифри.

## Орієнтовний час

- Кроки 1–2 (підготовка і золотий набір): 50 хв
- Кроки 3–6 (чотири варіанти пошуку): 50 хв
- Кроки 7–8 (відповіді й суддя): 45 хв
- Крок 9 (звіт): 25 хв
- **Разом: близько 3 годин**
