# Профіль читання

Стек і теми, під які підбирається бібліотека в `books/`. Конкретні книги-кандидати лежать у [READING_LIST.md](READING_LIST.md).

## Робочий стек

| Шар | Технології |
|---|---|
| Мова | TypeScript |
| Backend | NestJS, WebSockets, CQRS, Zod |
| Дані | MongoDB, PostgreSQL, Drizzle ORM, Redis |
| Черги / фонові задачі | BullMQ (на Redis) |
| Frontend | Angular 21, AG Grid |
| Хмара та ідентичність | Azure MSAL (Entra ID), Azure Storage Account |
| DevOps | Azure API Management (APIM), Kubernetes |
| Тестування | Vitest |
| Спостережуваність | OpenTelemetry |

## Теми

### Дизайн і код
- Архітектура
- DDD
- Hexagonal architecture (ports & adapters)
- Патерни проєктування
- Event sourcing та event modeling (продовження CQRS)
- Socio-technical архітектура: Team Topologies, модернізація legacy
- Чистий код
- Рефакторинг
- Поведінковий аналіз коду: hotspots, change coupling, пріоритезація техборгу за історією git

### Дані та інтеграція
- Еволюція схеми БД і безпечні міграції: zero-downtime, expand/contract (Drizzle + Postgres)
- Надійність асинхронної обробки: ідемпотентність, outbox, retries/backoff, poison messages (BullMQ, CQRS)
- Real-time системи: масштабування WebSockets (sticky sessions, Redis pub/sub, backpressure), синхронізація стану
- Управління API та його життєвий цикл: версіонування, депрекація, rate limiting, API як продукт (APIM)

### Якість і експлуатація
- Тестування
- Продуктивність
- Спостережуваність і SRE: SLO, error budgets, розслідування через трейси (OpenTelemetry)

### Безпека
- Безпека застосунків
- Ідентичність і авторизація: OAuth 2.0 / OpenID Connect (основа MSAL, Entra ID, `validate-jwt` в APIM)
- Безпека контейнерів і supply chain: SBOM, підпис артефактів, залежності npm, provenance

### DevOps і доставка
- DevOps: APIM, Kubernetes
- Infrastructure as Code: Bicep / Terraform для APIM, Storage, AKS
- Безперервна доставка: CI/CD, trunk-based development, метрики DORA

### Інструменти та екосистема
- Monorepo
- Build-інструменти (builders)
- Пакети npm: авторство, версіонування, публікація

### Мови та платформи
- Rust
- WebAssembly

## Примітка щодо бібліотек без книг

Для BullMQ, Drizzle, Zod, Vitest, AG Grid, MSAL, Azure Storage та APIM актуальних книг немає. Найкраще джерело для них — офіційна документація: здебільшого це markdown у GitHub-репозиторіях або Microsoft Learn. Якщо їх потрібно мати в RAG, знадобиться окремий шлях ingest для документації. Поточний `rag ingest <file.md>` налаштований на OCR-вивід книги Еванса і для цього не підходить.
