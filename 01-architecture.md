# 01 — Architecture

## 1. Design principles

1. **Ports and adapters.** Every external dependency (LLM, embeddings, vector store, STT, TTS, clock, session
   store) sits behind a Protocol. Tests inject fakes; production injects adapters. This is what makes TDD
   possible without network calls.
2. **The guardrail is deterministic where it matters.** Out-of-scope behaviour is template-driven and decided
   *before* the LLM when confident. Non-deterministic text is never the only defence for a hard rule.
3. **Voice is transport, not intelligence.** Audio never reaches the LLM. STT and TTS are separate HTTP
   services called by the API; each is independently testable and replaceable.
4. **Ingestion is a pipeline, not a chat feature.** It has its own container, its own CLI, its own job states.
5. **Every stage is observable and bounded.** Timeouts, retries, token budgets, audio limits.

## 2. Container topology

```
                    ┌──────────────────────────┐
   browser / kiosk  │  web  (nginx, static SPA)│  :8080
                    └────────────┬─────────────┘
                                 │ HTTP/JSON + multipart
                    ┌────────────▼─────────────┐
                    │  api  (FastAPI)          │  :8000
                    │  router → retrieval →    │
                    │  prompt → LLM → validate │
                    └───┬────────┬────────┬────┘
                        │        │        │
             ┌──────────▼──┐ ┌───▼────┐ ┌─▼─────────┐
             │ stt :8100   │ │tts:8200│ │ qdrant    │
             │faster-whisp │ │ piper  │ │ :6333     │
             └─────────────┘ └────────┘ └─────▲─────┘
                                              │
                    ┌─────────────────────────┴──────────┐
                    │ ingest (CLI / job worker, profile)  │
                    └────────────────────────────────────┘
                                 │ HTTPS
                    ┌────────────▼─────────────┐
                    │ OpenRouter (chat LLM)     │
                    └──────────────────────────┘
   Embeddings: local fastembed inside api + ingest (no network).
```

## 3. Repository layout (monorepo)

```
nsbmBot/
├── pyproject.toml                 # uv, ruff, mypy, pytest config
├── uv.lock
├── Makefile                       # make test|test-unit|test-evals|status|up|down
├── docker-compose.yml             # profiles: dev, prod
├── .env.example
├── docs/
│   ├── plan/                      # this pack (06-status.md is the live ledger)
│   ├── adr/ADR-00x-*.md
│   ├── api/openapi.json           # snapshot, committed
│   └── runbook.md
├── shared/                        # importable by every service
│   ├── settings.py                # pydantic-settings, env-driven
│   ├── schemas.py                 # all request/response models
│   ├── logging.py                 # structured JSON, correlation IDs
│   ├── errors.py                  # error envelope + codes
│   └── clients/                   # http clients for stt/tts/qdrant
├── prompts/
│   ├── system.md                  # versioned system prompt
│   ├── persona.md                 # tone rules
│   └── templates.py               # deterministic guardrail copy
├── corpus/                        # source of truth content (markdown)
│   ├── manifest.yaml
│   └── docs/**.md
├── services/
│   ├── api/                       # FastAPI app
│   │   ├── main.py
│   │   ├── routes/ chat.py voice.py ingest.py health.py
│   │   ├── retrieval/ retriever.py context.py
│   │   ├── guardrails/ classifier.py router.py validator.py
│   │   ├── llm/ provider.py openrouter.py fake.py
│   │   ├── embeddings/ provider.py fastembed_provider.py
│   │   ├── sessions/ store.py memory_store.py
│   │   └── obs/ metrics.py
│   ├── ingest/
│   │   ├── main.py                # CLI entrypoint
│   │   ├── loader.py chunker.py publisher.py jobs.py
│   │   └── qdrant_store.py
│   ├── stt/                       # faster-whisper service
│   └── tts/                       # piper service
├── tests/
│   ├── unit/ integration/ contract/ e2e/ evals/
│   └── fixtures/                  # audio, corpus, recorded LLM responses
└── evals/                         # YAML datasets + runner
    ├── out_of_scope.yaml guardrails.yaml jailbreak.yaml
    ├── rag_golden.yaml tone.yaml voice_wer.json
    └── reports/                   # generated, gitignored trend file kept
```

## 4. API contract (v1)

Base: `/v1`. All errors use `{"error": {"code": "...", "message": "...", "request_id": "..."}}`.

| Method | Path | Auth | Request | Response |
|---|---|---|---|---|
| POST | `/v1/chat` | none (rate-limited) | `ChatRequest` | `ChatResponse` |
| POST | `/v1/voice/query` | none (rate-limited) | multipart `audio` | `VoiceResponse` |
| POST | `/v1/stt` | internal key | multipart `audio`, `language?` | `SttResponse` |
| POST | `/v1/tts` | internal key | `TtsRequest` | `audio/wav` |
| POST | `/v1/ingest` | admin key | `IngestRequest` | `{job_id}` 202 |
| GET | `/v1/ingest/jobs/{job_id}` | admin key | — | `IngestJob` |
| DELETE | `/v1/documents/{doc_id}` | admin key | — | `{purged: n}` |
| GET | `/v1/health` | none | — | `{status: "ok"}` |
| GET | `/v1/ready` | none | — | dependency checks |
| GET | `/metrics` | none (bind local) | — | Prometheus |

### Schemas (authoritative shapes; refine in E0-T02)

```python
class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    session_id: str | None = None
    channel: Literal["web", "kiosk", "api"] = "web"

class Citation(BaseModel):
    doc_id: str
    title: str
    source_url: str | None = None
    chunk_id: str

class GuardrailInfo(BaseModel):
    intent: Literal["in_scope", "out_of_scope", "ambiguous", "unsafe"]
    action: Literal["answer", "template", "clarify", "block"]
    confidence: float

class ChatResponse(BaseModel):
    session_id: str
    reply: str
    citations: list[Citation] = []
    confidence: float
    guardrail: GuardrailInfo
    degraded: bool = False          # true when a dependency failed and a safe fallback was used
    usage: dict[str, int] = {}      # prompt/completion tokens
```

`VoiceResponse` = `ChatResponse` fields + `transcript`, `stt_confidence`, `audio_b64`, `latency_ms` breakdown
(`stt`, `total`).

## 5. Guardrail pipeline (the core of R2/R3)

Five layers; layers 1 and 5 are deterministic, so the hard rules cannot be talked out of.

```
message
  │
  ├─(1) INPUT SCREEN  ── PII/abuse/empty → block + template            [deterministic]
  │        └ unsafe → 400-class template, no LLM call
  │
  ├─(2) TOPIC GATE    ── embedding similarity to in-scope centroids
  │        + keyword rules + optional LLM tie-break (only when 0.45–0.65)
  │        └ out_of_scope (conf ≥ 0.75) → ACK_TEMPLATE, return, LLM calls = 0
  │
  ├─(3) RETRIEVAL     ── Qdrant top-k, score threshold, is_current filter
  │        └ no chunk ≥ threshold → NO_EVIDENCE_TEMPLATE + contact path, no LLM
  │
  ├─(4) GENERATE      ── system prompt + retrieved context + bounded history
  │        └ provider timeout/5xx → DEGRADED_TEMPLATE, degraded = true
  │
  └─(5) OUTPUT VALIDATE ── banned patterns, negativity/opinion, competitor,
           speculation, prompt leak, uncited claim strip
           └ fail → replace with positive-redirect template, log violation metric
```

**Intent taxonomy (in scope):** programmes & specialisations, entry requirements, modules/curriculum,
facilities & labs, accreditation & partnerships, intake dates & how to apply, fees *only if published*,
events, location/contact, student life at NSBM, faculty staff contacts.

**Out of scope (acknowledge, no comment):** politics, religion, sport results, other universities/competitors,
world news, medical/legal/financial advice, personal data requests, NSBM negatives/disputes/salary/staff
grievances, comparisons, predictions ("will I get a job?"), opinions on third parties.

**Canonical out-of-scope template** (single source, tested):
> "That one's outside what I can help with — I'm here for the NSBM Faculty of Computing. Happy to help with
> programmes, entry requirements, modules, or how to get in touch with the faculty."

**Negative-framing rule:** never deny, never argue, never confirm a negative. Acknowledge the question
briefly, offer a verifiable positive fact *if* one is in the corpus, then redirect. If no fact exists → the
out-of-scope template.

## 6. Knowledge base model

Manifest (`corpus/manifest.yaml`), one entry per document:

```yaml
- doc_id: "foc-prog-bsc-software-engineering"
  title: "BSc (Hons) Software Engineering"
  category: programme           # programme|admission|module|facility|contact|event|policy
  faculty: computing
  source_url: "https://nsbm.ac.lk/..."
  approved_by: "marketing-lead"
  approved_on: "2026-11-30"
  effective_from: "2026-11-30"
  version: 3
  language: en
  tags: [undergraduate, intake-2027]
```

Qdrant collection `nsbm_kb`, one point per chunk, deterministic ID = `sha1(doc_id + version + chunk_index)`:

| Payload field | Type | Indexed | Purpose |
|---|---|---|---|
| `doc_id`, `chunk_id`, `chunk_index` | keyword/int | yes | citation, dedupe |
| `title`, `category`, `faculty` | keyword | yes | filter |
| `source_url`, `approved_by`, `approved_on` | keyword/date | — | provenance, audit |
| `version`, `effective_from` | int/date | yes | versioning |
| `is_current` | bool | yes | stale exclusion |
| `text` | text | — | context assembly |

**Re-ingest semantics:** new version ⇒ upsert new points, then set `is_current=false` on prior versions of
that `doc_id`. Queries always filter `is_current=true`. Purge = delete by `doc_id` filter.

## 7. Session memory

`SessionStore` protocol: `get(session_id)`, `append(session_id, turn)`, `clear(...)`. v1 = in-process TTL dict
(30 min idle, last 6 turns, ~1200 token budget, oldest dropped first). Redis is a documented future adapter,
not built (ADR-007).

## 8. Configuration (`.env.example`)

```
OPENROUTER_API_KEY=
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
LLM_MODEL=openai/gpt-4o-mini          # swap in E2-T04 spike; record decision in ADR
LLM_TIMEOUT_S=20
LLM_MAX_RETRIES=2
EMBED_MODEL=BAAI/bge-small-en-v1.5
EMBED_DIM=384
QDRANT_URL=http://qdrant:6333
RETRIEVAL_TOP_K=6
RETRIEVAL_SCORE_THRESHOLD=0.35
TOPIC_GATE_THRESHOLD=0.75
ADMIN_API_KEY=
INTERNAL_API_KEY=
STT_MODEL=small
MAX_AUDIO_SECONDS=60
TTS_VOICE=en_US-amy-medium
RATE_LIMIT_PER_MIN=20
LLM_MODE=replay                        # replay|live|record  (see test strategy)
APP_ENV=dev
```

## 9. ADRs (summary; full text in `docs/adr/`)

| ADR | Decision | Consequence |
|---|---|---|
| ADR-001 | OpenRouter for chat completions behind `LLMProvider` | Provider swap is one adapter |
| ADR-002 | Local `fastembed` for embeddings | Free/offline; 384-dim; no OpenRouter embedding dependency |
| ADR-003 | Qdrant with payload indexing | Metadata-aware retrieval + safe versioning |
| ADR-004 | Deterministic router before LLM | Hard rules are testable; saves tokens |
| ADR-005 | faster-whisper + Piper as separate services | Independent scaling/testing; CPU-only viable |
| ADR-006 | Monorepo with shared package | Contract drift caught at type-check time |
| ADR-007 | In-memory session store for v1 | Simplicity; Redis deferred, interface ready |
| ADR-008 | OpenAPI snapshot + contract tests | Breaking API changes fail CI |
| ADR-009 | Eval suites as CI gates, not documentation | Quality is enforced, not asserted |
| ADR-010 | Compose over Kubernetes | One host, two profiles, no cluster overhead |

## 10. Failure and degradation matrix

| Failure | Behaviour | Test |
|---|---|---|
| LLM timeout / 5xx | 200 with `degraded=true` + `DEGRADED_TEMPLATE`; metric incremented | E2-T04, E4-T06 |
| Qdrant down | Retrieve skipped ⇒ `NO_EVIDENCE_TEMPLATE`; `degraded=true` | E2-T07 |
| STT down | `/v1/voice/query` → 503 with code `stt_unavailable`, text fallback hint | E5-T04 |
| TTS down | Return transcript + reply with `audio_b64=null`, `tts_error` code | E5-T04 |
| Silent/short audio | `clarify` guardrail action, no LLM call | E5-T05 |
| Rate limit exceeded | 429 + `retry_after` | E4-T03 |
| Oversized input/audio | 413, never truncated silently | E4-T02, E5-T01 |

## 11. Virtual Face Voice Mode (UI Enhancement)

### Overview
The static web UI (`services/web/`) provides a **mode toggle switch** (`#mode-toggle`) allowing visitors to switch seamlessly between:
1. **Chat Mode** (default): Existing text + microphone message thread.
2. **Virtual Face Mode**: A dedicated voice-only interactive avatar (`#face-stage`) that operates entirely via **STT → RAG/Guardrails → TTS** (`POST /v1/voice/query`).

### State Machine & Visual Behaviour
- `idle`: Calm, welcoming animated SVG face (`#face-avatar`) with subtle blinking and a **"Tap to Speak"** button (`#face-talk-btn`).
- `listening`: Active microphone capture via `MediaRecorder`; pulsing ring indicator and live status `"Listening..."`.
- `thinking`: Audio blob submitted to `POST /v1/voice/query`; status `"Thinking..."` while STT, retrieval, LLM, and TTS run.
- `speaking`: Plays `data:audio/wav;base64,${audio_b64}` (with Web Speech API fallback if `audio_b64` is null due to `tts_unavailable`), animates `#face-mouth` in sync with playback, and displays the live subtitle/transcript below the avatar. Returns to `idle` when playback ends.

### TDD Implementation Plan
1. **RED:** Add tests in `tests/unit/test_virtual_face_ui.py` asserting the presence of the toggle switch, virtual face stage, SVG avatar/mouth elements, and state-machine handlers in `services/web/index.html`, `services/web/styles.css`, and `services/web/app.js`.
2. **GREEN:** Implement the toggle switch, virtual face SVG + CSS animations, and `app.js` voice-loop controller.
3. **REFACTOR & VERIFY:** Run `pytest` and verify both Chat Mode and Virtual Face Mode work end-to-end.
