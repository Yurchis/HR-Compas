# Архітектура

[← README](../../README.uk.md) · [English](../architecture.md) | **Українська**

Domain-driven design, один пакет на bounded context, у кожному три шари:

| Контекст | Domain (чистий) | Application (use cases, порти) | Infrastructure (адаптери) |
|---|---|---|---|
| `ingestion` | нормалізація, нарізка, дедуплікація, метадані документа | `IngestDocuments` (інкрементальний) | екстрактори PDF / DOCX / HTML, файли датасету |
| `knowledge` | `ChunkRecord`, `AccessPolicy`, `Query` / `Hit`, порти пошуку, RRF | композиція hybrid + rerank, `SearchService` | fastembed, Qdrant, BM25, reranker-и |
| `assistant` | `Reply`, `RagAnswer`, `Intake`, контекст з мітками `[S1]` | `AskQuestion` (RAG) | стійкий LLM поверх OpenRouter |
| `evaluation` | тестовий набір + lint, оцінки, контракт судді, метрики пошуку, gate | оцінка пошуку, оцінка відповідей, суддя | файли тестового набору й результатів |

`shared/` — ядро, яким користуються всі контексти (шляхи, налаштування, логування, шлюз OpenRouter, токенізатор,
файли промптів); `cli/` — командний рядок і **composition root**: єдине місце, яке вирішує, який адаптер реалізує
який порт. Правило залежностей перевіряє `tests/test_architecture.py`: домен не імпортує бібліотек вводу-виводу й
інших шарів, application ніколи не імпортує infrastructure, ядро не імпортує контексти, і жоден модуль не тримає
стан у глобальних змінних (моделі, кеші й клієнти — об'єкти, створені раз на команду).

```mermaid
flowchart LR
    DOCS[("data/data_dirty<br/>Usa · UA · costa Rica")] -->|hr-compass ingest| ING["ingestion<br/>витяг · нормалізація · нарізка"]
    ING --> CHUNKS[("data/data_clean/chunks.jsonl<br/>ChunkRecord: доступ · країна")]
    CHUNKS -->|hr-compass index| KN["knowledge<br/>vector (Qdrant) + BM25 → RRF → rerank<br/>фільтр доступу й країни"]
    Q(["питання + групи користувача"]) -->|hr-compass chat| AS["assistant<br/>intake → condense → пошук → відповідь"]
    AS --> KN
    AS -->|"структурований JSON, повтори, fallback"| OR[("OpenRouter")]
    AS --> R(["відповідь + процитовані чанки"])
    TS[("evals/testset.json")] -->|hr-compass eval| EV["evaluation<br/>lint · recall/MRR · оцінки · суддя · gate"]
    EV --> KN
    EV --> AS
    EV --> RES[("evals/results/")]
```

## Шари: gateway, reasoning, retrieval, memory, failover

Працюючий сервіс (API і фінальний агент) за шарами. У кожному блоці вказано код, який це робить.

```mermaid
flowchart TB
    U(["працівник: UI / curl<br/>X-User-Id"])

    subgraph GW["Gateway: хто питає, скільки, що пропускаємо"]
        direction LR
        API["FastAPI /v1 (api/)<br/>схеми Pydantic: 422 · request_id · access log"]
        LIM["ліміт запитів + денний бюджет $ на працівника<br/>Redis INCR+EXPIRE (api/limits.py) → 429 + Retry-After"]
        CACHE["кеш відповідей (api/cache.py)<br/>ключ: питання · працівник · модель · версії промптів · індекс · пам'ять"]
        RIN["вхідний фільтр + маскування PII<br/>(agentic/guard.py, shared/pii.py)"]
        API --> LIM --> CACHE --> RIN
    end

    subgraph RS["Reasoning: що робити"]
        direction LR
        AG["Agent.aturn (agentic/agent.py)<br/>цикл з інструментами, промпт v9<br/>ліміти: 8 кроків · 60k токенів · $0.03 · 120 с"]
        TL["інструменти (agents/tools.py)<br/>calculate · days_between · business_days · convert_currency<br/>get_employee_profile (лише свій) · draft_hr_letter"]
        ACT["побічні дії: інвойс, заявка<br/>→ pending action → POST /actions/{id}/confirm (код, не текст)"]
        CR["critic (код): джерела, вигадані числа"]
        ROUT["вихідний фільтр: посилання, картинки, canary, витік промпту"]
        AG --> TL
        AG --> ACT
        AG --> CR --> ROUT
    end

    subgraph RT["Retrieval: що кажуть документи"]
        direction LR
        SD["search_docs (knowledge/)<br/>fastembed → Qdrant  +  BM25 → RRF → cross-encoder rerank"]
        ACL["фільтр доступу й країни в запиті<br/>(config/access.json)"]
        DR["фільтр документів: інструкцію в чанку вирізано<br/>(agents/documents.py)"]
        SD --- ACL
        SD --> DR
    end

    subgraph MEM["Memory: що відомо про людину"]
        direction LR
        LT["довготривала, на працівника (agentic/memory.py)<br/>факти · правила з фідбеку · епізоди; без TTL; DELETE /v1/memory"]
        ST["історія розмови (Redis, TTL)<br/>бюджет контексту: старі ходи відкидаються першими"]
        LK["блокування пам'яті: SET NX PX → 409 busy"]
    end

    subgraph FO["Failover: коли щось нижче падає"]
        direction LR
        CL["OpenRouterClient (shared/openrouter.py)<br/>таймаути · повтори з backoff, jitter, Retry-After"]
        CH["ланцюжок моделей [fallback]<br/>gpt-6-luna (reasoning high) → deepseek-v4.1-flash"]
        DG["чесна деградація<br/>усі моделі впали: 502 model_unavailable + Retry-After, не кешується<br/>інструмент упав: UNAVAILABLE, відповідь про це каже · Redis недоступний: 503 · довго: 504<br/>ліміт: часткова відповідь, не кешується"]
        CL --> CH --> DG
    end

    OR[("OpenRouter")]
    RD[("Redis: AOF на томі")]
    WK["arq worker: POST /v1/batch → 202 job_id<br/>той самий агент, лише читання"]

    U --> API
    RIN --> AG
    AG -->|search_docs| SD
    AG <-->|читання / remember| LT
    AG <--> ST
    AG -->|виклики моделі| CL
    CH --> OR
    LIM -.-> RD
    CACHE -.-> RD
    LT -.-> RD
    ST -.-> RD
    API -->|batch| RD --> WK --> AG
    ROUT -->|"відповідь + цитати + pending actions (JSON чи SSE)"| U
```

Failover перевірено без мережі: коли модель здається, ланцюжок відповідає наступною
(`tests/shared/test_openrouter_stream.py`, `tests/assistant/test_resilient_llm.py`). Коли впали всі моделі, API
відповідає 502 `model_unavailable` і нічого не кешує (`tests/api/test_ask.py`). Модель, що здалася після повторів,
відкладається на `[fallback].cooldown_s` (60 с): наступні кроки й запити одразу йдуть до запасної, а не чекають повторів
знову. Потім її пробують ще раз, або одразу, якщо впала й запасна. Збої інструментів дають прапорці
збою задач на стійкість (f01–f07: таймаут, 429, 503, зламана схема, побічна дія впала чи загубила відповідь). Алерт
`model_unavailable` будить чергового, коли провайдер відмовляє ключу чи кредитам. Кожна модель ланцюжка має бути в
`/api/v1/models`: знята модель відповідає 400, а 400 є в `skip_statuses`, тож вона обриває ланцюжок, а не передає
запит наступній моделі. Тому 2026-12-13 `google/gemini-2.5-flash` (знята) замінено, і тест перевіряє ланцюжок у
конфігу.

**Ланцюжок: `openai/gpt-6-luna` (reasoning `high`) → `deepseek/deepseek-v4.1-flash`.** Запасна модель — від іншого
провайдера, тож збій OpenAI її не зачіпає; тест перевіряє, що кожна модель ланцюжка має ціну і свого провайдера. Чому
саме ці дві: [REPORT, H12](../../REPORT.md#h12-the-main-model-on-prompt-v9-the-full-comparison).

## Структура репозиторію

```
main.py              точка входу: python main.py = make run = фінальний агент (agentic chat); python main.py chat =
                     RAG-чат (make chat); python main.py run = повний пайплайн (make pipeline)
hr_compass/          сервіс, один пакет на bounded context (див. вище)
config/              settings.toml (усі параметри), access.json (хто що може читати),
                     experiments/ (по конфігу на кожен варіант нарізки: headings / fixed × 120 / 250 токенів)
prompts/             версії промптів + CHANGELOG.md; agents/ — промпти агентів і описи інструментів
data/                data_clean/chunks.jsonl + manifest.json (знеособлені чанки, у git); mock/ — демо-HRIS
                     агентів (вигадані люди, фіксовані курси валют); problem_corpus/ — три документи з
                     проблемами (вбудована інструкція, дві версії одного правила);
                     data_dirty/ (вихідні документи) і experiments/ (чанки варіантів нарізки) — у .gitignore
evals/               testset.json (golden set), labels.json (ручна розмітка для судді), testset_review.md,
                     results/ (кожен прогін evals і baseline); README.md — карта scoring-функцій;
                     agents/ — задачі агентів і результати їхніх eval; mcp/ — ті самі задачі через MCP;
                     agentic/ — багатосесійні сценарії й задачі на стійкість фінального агента
tests/               тести, у тій самій структурі, що й пакет
ui/                  веб-інтерфейс: чат на Angular поверх HTTP API, роздається nginx (docs/uk/api.md)
.github/workflows/   CI: ruff + pytest, а також evals з порогом, на кожен push і pull request
docs/                детальна документація, один файл на тему; docs/uk/ — українською
REPORT.md            метрики пошуку й відповідей, розбір помилок, висновки
REFLECTION.md        як проєкт будувався з кодинг-агентом; CLAUDE.md — інструкції для агента
```
