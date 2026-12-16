# Розробка

[← README](../../README.uk.md) · [English](../development.md) | **Українська**

Локальний Python замість Docker: встановлення, чати в командному рядку, пайплайн, налаштування, тести.

## Встановлення для розробки (локальний Python: CLI-чат, тести, evals)

Python 3.11+.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows; Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt    # = pip install -e ".[dev]": пакет, команда `hr-compass`, pytest, ruff
cp .env.example .env               # OPENROUTER_API_KEY — єдиний секрет (потрібен чату й оцінці відповідей)
```

Модель ембедінгів (~220 МБ) і reranker (~80 МБ) завантажуються при першому використанні в `.models/`.

## Запуск однією командою

**Фінальний агент на вже підготовлених даних** (`data/data_clean` і кеш векторів):

```bash
make run                         # = python main.py: агентний HR-асистент, як UA-001
make run EMPLOYEE=CR-001         # = python main.py --employee CR-001; демо-працівники: UA-001, US-001, CR-001
python main.py "Скільки днів відпустки мені належить?"     # одне питання, потім вихід
```

`python main.py [питання] [опції]` — це `hr-compass agentic chat`.

Це агент з розділу [Agentic RAG з пам'яттю](agent.md#agentic-rag-з-памяттю): він сам вирішує, коли й як шукати, користується
інструментами (HR-запис, розрахунки, листи, інвойси й заявки після вашого `y`) і пам'ятає вас між сесіями. У чаті:
`/new` нова сесія, `/down <коментар>` відгук, `/memory`, `/forget`, `/quit`.

**Класичний RAG-чат** (один пошук за питанням, потім відповідь з цитатами):

```bash
make chat                                             # = python main.py chat: інтерактивний чат
python main.py chat "How many days a week can I work from home?"       # одна відповідь
python main.py chat "Скільки днів відпустки?" --country UA --groups all_employees,hr --debug
```

`python main.py chat` — це `hr-compass chat`. Обидва працюють без активації `.venv` (`main.py` перезапускає себе
Python-ом з `.venv`).
Він стартує за кілька секунд, бо нічого не перебудовує. Підготовлені чанки є в git, тож це працює зі свіжого клону.
На новій машині перший старт завантажує локальні моделі (~300 МБ) і векторизує чанки (~1 хв). Якщо даних немає, він
про це каже й підказує `make pipeline`.

**Повний RAG-пайплайн** (окрема команда):

```bash
make pipeline                                         # = python main.py run --check: документи ... -> чат
python main.py run                                    # те саме без перевірок
make prepare                                          # = python main.py run --no-chat --check: лише перебудова й перевірка
```

`python main.py run` — це `hr-compass run`. Він проходить увесь пайплайн по черзі й зупиняється на першому кроці, що
не вдався. Якщо в `[ingest].source_dir` немає документів, він одразу зупиняється й не чіпає підготовлені дані:

```
[1/3] ingest   документи -> чанки            незмінені файли використовуються повторно, повторний запуск ~1 с
[2/3] index    чанки -> вектори -> індекс     вектори з кешу; зупинка, якщо перевірка доступу не пройшла
      checks   (--check) lint тестового набору + gate якості пошуку проти evals/results/retrieval_baseline.json
[3/3] chat     одна відповідь або інтерактивний чат
```

Перший запуск на новій машині ще й завантажує моделі (~300 МБ) і рахує вектори всіх чанків (~1 хв); після цього весь
прогін від документів до відповіді займає близько 6 с. Кожен крок пише свій лог (`logs/ingest.log`, `logs/index.log`,
`logs/eval.log`, `logs/chat.log`). Опції: `--groups`, `--country`, `--model`, `--no-intake`, `--debug` (як у `chat`),
`--full` (обробити всі файли наново), `--check`, `--no-chat`.

## Запуск окремого кроку

```bash
hr-compass ingest                  # документи -> чанки (інкрементально); make ingest
hr-compass index                   # чанки -> вектори (з кешу) -> індекс, перевірка доступу; make index
hr-compass eval lint               # тестовий набір досі відповідає чанкам
hr-compass eval retrieval --gate   # якість пошуку проти baseline; make gate-search
hr-compass chat                    # лише RAG-чат (дані мають бути підготовлені); make chat, python main.py chat
hr-compass chat "How many days a week can I work from home?" --groups all_employees --debug
```

`python main.py <команда>` — те саме, що `hr-compass <команда>`.

## Налаштування

Усе, що можна налаштувати, — у `config/settings.toml`; невідомий ключ чи неправильне значення — помилка при старті.

| Секція | Що |
|---|---|
| `[openrouter]`, `[models]`, `[pricing]` | основна модель, псевдоніми для `--model` / `--models`, ціни |
| `[reasoning]` | зусилля reasoning для кожної моделі (`none` … `high`); модель, якої нема в списку, параметра не отримує |
| `[generation]` | temperature (0), top_p, max_tokens |
| `[timeout]` | Патерн 1: таймаути connect/read/write/pool + жорсткий дедлайн на спробу |
| `[retry]` | Патерн 2: повтор на 429/5xx/таймаутах з експоненційною паузою, jitter, `Retry-After` |
| `[structured_output]` | Патерн 3: `json_schema` у кожному запиті, валідація pydantic, запити на виправлення |
| `[fallback]` | Патерн 4: наступна модель, коли в однієї скінчилися спроби; не для 400-403; на скільки відкласти модель, що впала |
| `[ingest]`, `[ingest.countries]` | теки, стратегія нарізки (headings / fixed), розмір чанка, перекриття для fixed, токенізатор, маркер архіву, теки країн |
| `[embeddings]` | провайдер (local / openrouter), модель, розмірність, batch, теки моделей і кешу |
| `[search]` | режим, k, кандидати, RRF k, reranker (local / openrouter) |
| `[rag]` | промпти відповіді / intake / condense, кількість реплік історії, бюджет контексту |
| `[access]`, `[access.inherits]` | файл правил, типові групи, ієрархія груп |
| `[eval]` | тестовий набір, розмітка, тека результатів, допуск gate, промпти судді |
| `[logging]` | тека логів, ротація |

## Тести

```bash
python -m pytest -q        # make test: ~840 тестів, офлайн (моделі й API підмінені), ~20 с
python -m ruff check .     # make lint
```

Тести повторюють структуру пакета (`tests/<контекст>/`), використовують явні підробки (`tests/fakes.py`) замість
підміни глобальних змінних модулів і включають правило архітектури, INFO-логи без персональних даних і наскрізний
запуск CLI з підміненим API. Деякі тести пропускаються самі:
- тести, яким потрібні завантажені моделі, доки `hr-compass index` їх не завантажить;
- тести реального тестсету проти корпусу, доки не запущено `hr-compass ingest`;
- живі тести судді, якщо не задано `HR_COMPASS_LIVE=1`.

**CI** (`.github/workflows/tests.yml`, GitHub Actions) запускає три jobs на кожен push і pull request. Якщо падає
будь-який, падає весь прогін:

| Job | Що запускається | Падає, коли |
|---|---|---|
| `tests` | `ruff check` і `pytest` на Python 3.11 і 3.12 (~840 тестів; кілька пропускаються: завантажені моделі, живий суддя) | тест упав або лінтер знайшов помилку |
| `ui` | типи API для UI перегенеровуються зі схем API, потім unit-тести (Vitest) і production-збірка | закомічені типи застаріли, тест упав або збірка зламалась |
| `evals` | справжні evals на закомічених чанках, лише локальні моделі (безкоштовно, без ключа API): `eval lint`, `eval retrieval --gate`, `agents lint`, `agentic lint` | тестсет чи задача агента більше не збігається з чанками; recall@5 чи MRR будь-якої конфігурації пошуку впав більш ніж на 0.05 проти `evals/results/retrieval_baseline.json`; питання, яке знаходилося, більше не знаходиться; пошук повернув чанк, який користувач не має права бачити |

Job `evals` кешує моделі (~300 МБ) і вектори чанків між запусками та зберігає виміряні цифри як артефакт
`retrieval-eval`.

Evals відповідей (`hr-compass eval answers --gate`) викликають платну модель, тому в CI їх немає: це локальний крок
перед релізом.
