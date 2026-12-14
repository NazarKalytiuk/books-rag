# Book-sourced additions to NestJS messaging research

Complementary insights from: DDIA (Kleppmann), Microservices Patterns (Richardson), Building Event-Driven Microservices (Bellemare), Software Architecture: The Hard Parts, Understanding Distributed Systems, Enterprise Integration Patterns (Hohpe & Woolf).

---

## 1. Saga isolation is harder than described — Richardson's countermeasures are essential

The research mentions sagas need "compensation/rollback" but underplays the **concurrency problem**. Richardson (Microservices Patterns, §4.3) identifies three specific anomalies from sagas lacking ACID isolation:

- **Lost updates**: One saga overwrites changes from another (e.g., Create Order Saga creates an order, Cancel Order Saga cancels it, then Create Order's final step overwrites the cancellation)
- **Dirty reads**: A saga reads data written by another saga that hasn't finished (and might roll back)
- **Fuzzy reads**: Two steps of the same saga read different values because another saga modified data between reads

He proposes **countermeasures** the team should design for:

- **Semantic locks**: Use `*_PENDING` states (e.g., `APPROVAL_PENDING`) as a flag that a saga is in progress. Other operations can choose to block or fail when encountering a pending state. This is essentially a domain-level optimistic lock.
- **Commutative updates**: Design operations that produce the same result regardless of order (e.g., `debit()` and `credit()` are commutative if you ignore overdraft). This eliminates lost-update anomalies entirely.
- **Re-read value (optimistic locking)**: Before committing, verify the record hasn't changed since it was read. If it has, abort and retry.

**Why this matters for the BullMQ approach**: Even with BullMQ Flow Producers, if you're running multiple concurrent flows that touch the same MongoDB documents, you need these countermeasures. The `*_PENDING` pattern is directly implementable in MongoDB models today.

---

## 2. The dual-write problem is more nuanced than "use an outbox"

Kleppmann (DDIA, Ch. 11 "Keeping Systems in Sync") gives a precise definition of why dual writes fail:

> Two clients concurrently want to update item X: client 1 sets the value to A, client 2 sets it to B. Due to unlucky timing, the database ends up with B and the search index with A. The two systems are now permanently inconsistent, and no error is raised.

The failure mode isn't just "the BullMQ enqueue might not happen" — it's that **even if both writes succeed, race conditions between concurrent writers can cause permanent divergence**. This is a fundamentally different problem from crash-recovery. The outbox+sweeper solves crash-recovery but **does not solve concurrent-write ordering**. For that, you need either:

- **Single-leader writes**: All changes to a given entity flow through one service (Bellemare's "single writer principle" — see below)
- **Log-based ordering**: A total-ordered log (like NATS JetStream or Kafka) enforces a canonical order that all consumers agree on

This strengthens the case for NATS JetStream as a complement to BullMQ in the research.

---

## 3. Bellemare's "Single Writer Principle" should govern event stream design

Building Event-Driven Microservices defines a rule the research doesn't mention:

> **Each event stream has one and only one producing microservice.** This microservice is the owner of each event produced to that stream. This allows the authoritative source of truth to always be known for any given event.

Bellemare also recommends **enforcing this with ACLs** on the event broker — only the owning service gets WRITE permission, everyone else gets READ. This maps directly to the modular monolith: even within a monorepo, each bounded context module should be the single producer for its event streams, enforced by convention or NestJS module encapsulation.

---

## 4. Kleppmann's "database inside-out" concept frames the entire architecture

DDIA (Ch. 12) introduces a design paradigm directly relevant to the recommended architecture:

> The approach of unbundling databases by composing specialized storage and processing systems with application code is also becoming known as the "database inside-out" approach.

> The truth is the log. The database is a cache of a subset of the log.

This means: MongoDB is not the source of truth — the **event stream** is. MongoDB, ElasticSearch, and Redis are all **materialized views** of the event log, each optimized for a different read pattern. This reframes BullMQ sync workers from "syncing data between databases" to "maintaining derived materialized views from the canonical event stream." The distinction matters because:

- If a materialized view (e.g., ES index) gets corrupted, you can **rebuild it from the event log**
- Adding a new derived view (e.g., a new analytics store) is just adding a new consumer
- Log compaction (retaining only the latest value per key) lets you keep the log manageable while still supporting full rebuilds

---

## 5. Schema evolution is a hidden landmine the research ignores

Both Bellemare and Kleppmann extensively cover **schema evolution** for events — a problem that gets worse fast once you formalize event-driven patterns:

Bellemare (Building Event-Driven Microservices):
> Updates to services become prohibitively expensive without schema evolution support. Producers and consumers are forced to coordinate closely, and old, previously compatible data may no longer be compatible with current systems.

The requirements:
- **Forward compatibility**: New producers, old consumers can still read events
- **Backward compatibility**: Old producers, new consumers can handle older events
- **Schema registry**: Test evolution rules in CI before allowing schema changes

Kleppmann (DDIA):
> With Avro, forward compatibility means new schema as writer, old schema as reader. You may only add or remove a field that has a default value.

**Why this matters for the team**: Once you formalize the outbox pattern and BullMQ event flows, event payloads become a contract. If someone adds a required field to a BullMQ job payload without a default, existing consumers crash. The team should adopt:
- A shared TypeScript schema/interface per event type (e.g., Zod schemas)
- CI validation that new schemas are backward-compatible
- Consider tooling like **EventCatalog** (already mentioned in the research) to document these contracts

---

## 6. The backlog problem is BullMQ's Achilles heel for 100K+ ops

Understanding Distributed Systems (§23.4 "Backlogs") describes a problem directly relevant to bulk operations:

> A messaging channel introduces a bimodal behavior in the system. In one mode, there is no backlog, and everything works as expected. In the other, a backlog builds up, and the system enters a degraded state. The issue with a backlog is that the longer it builds up, the more resources and/or time it will take to drain it.

This is specifically the Redis memory pressure risk for BullMQ with 100K+ operations. When you `addBulk()` 100K jobs, Redis must hold all those jobs in memory until they're processed. If workers slow down (MongoDB write storm, ES bulk indexing delay), the backlog grows and Redis memory usage spikes. Mitigations:

- **Rate limiting** (already mentioned — `limiter: { max: 1000, duration: 60000 }`)
- **Backpressure**: Don't `addBulk()` all 100K at once. Use BullMQ Flow Producers to chunk into waves: parent waits for the first batch of children before spawning the next batch
- **Monitoring the gap**: Track the delta between job insertion rate and completion rate. Alert when the gap widens. The books frame this as the **arrival rate vs deletion rate** invariant

---

## 7. Compensating transactions are messier than saga theory suggests

Software Architecture: The Hard Parts (Ch. 11) provides a practical warning about compensating transactions that the research should carry into the Temporal/Restate evaluation:

> Consider the complications: the orchestrator must issue a compensating update to reinsert the customer, and that **no side effects occur** when creating a new customer (such as initializing billing or support contracts). Another complication: **downstream side effects** from the original transaction may have already been acted upon by other services and might not be reversible.

Bellemare echoes this:
> Each microservice is fully responsible for ensuring its own retry policy, error handling, and intermittent failure management. **The orchestrator does not manage any of these.** If a service fails during rollback, it would need to be retried.

This means: even with Temporal/Restate, you don't get magical rollbacks. Each service must implement its own reversal logic, handle partial state, and deal with cascading side effects. The workflow engine handles the **orchestration** of compensation, not the **implementation** of it.

---

## 8. The "architectural quantum" concept should guide decomposition decisions

Software Architecture: The Hard Parts introduces **architectural quantum** — the smallest independently deployable unit with high functional cohesion and synchronous connascence:

> Any system that uses a shared database fails the architecture quantum criteria for independent deployment unless the database deployment is in lockstep with the application.

This is directly relevant to the modular monolith: as long as all modules share one MongoDB instance, you have a **single architectural quantum** regardless of how many NestJS modules you create. This is not necessarily bad — it means your deployment unit is the monolith, and you should design your event-driven patterns accordingly (in-process events via `@nestjs/event-emitter` are perfectly fine within a single quantum). The quantum concept helps you reason about **when** to actually split into separate services vs when to keep the modular monolith.

---

## 9. Fitness functions can validate the messaging architecture automatically

Software Architecture: The Hard Parts proposes **architectural fitness functions** — automated tests that validate architectural characteristics:

> Any mechanism that performs an objective integrity assessment of some architecture characteristic or combination of architecture characteristics.

For the event-driven architecture, you could implement:
- **Coupling fitness function**: Automated check that no module directly imports another bounded context's internals (only communicates via events)
- **Single-writer fitness function**: Validate that each BullMQ queue has exactly one producer module
- **Schema compatibility fitness function**: CI check that event schema changes are backward-compatible
- **Backlog fitness function**: Runtime monitor that alerts when any BullMQ queue depth exceeds a threshold

---

## 10. EIP's Competing Consumers pattern has a subtle transactional caveat

Enterprise Integration Patterns (Competing Consumers section):

> A less sophisticated messaging system will allow multiple consumers to attempt to consume the same message. When this happens, whichever consumer commits its transaction first wins; the other consumers will not be able to commit successfully and will have to **roll back their transactions**. A messaging system that allows multiple consumers to attempt consuming the same message can make a Transactional Client very inefficient.

BullMQ handles this well (Redis atomically assigns jobs to workers), but if you add NATS JetStream for fan-out, be aware that JetStream's consumer group semantics differ from BullMQ's — you need to configure **durable consumers** with **explicit ack** to avoid this inefficiency.

---

## 11. Sync vs async choice directly impacts availability — Richardson's proof

Microservices Patterns (§3.4) provides a mathematical argument the research should reference when recommending async messaging:

> Synchronous communication with other services as part of request handling **reduces application availability**. If service A synchronously calls B and C, the availability is: `P(A) x P(B) x P(C)`. For three services at 99.5% each, that's 98.5%.

With async messaging, A publishes and returns immediately — availability depends only on A and the broker. This is the core theoretical justification for the recommended architecture: BullMQ events over synchronous HTTP calls between modules.

---

## 12. Data Mesh concepts apply even within the monolith

Software Architecture: The Hard Parts covers Data Mesh as a **sociotechnical approach** — not just about microservices, but about **domain ownership of data products**:

> Data is owned and shared by the domains most intimately familiar with it. This architecture allows distributed sharing and accessing in a peer-to-peer fashion without an intermediary.

Even in a modular monolith with shared MongoDB, you can apply Data Mesh principles:
- Each module owns specific collections and exposes data to others only through events or explicit query APIs
- Self-serve platform capabilities: shared tooling for creating event schemas, discovering events
- Federated governance: consistent event naming, schema rules across all modules

---

## Summary of most actionable additions

The most actionable additions are **#1** (saga countermeasures), **#2** (dual-write ordering), **#5** (schema evolution), and **#6** (backlog management) — these are problems the team will hit soon after implementing the recommended architecture.
