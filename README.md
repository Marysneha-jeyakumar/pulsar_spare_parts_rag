# Pulsar N-125 Spare Parts RAG — Stage 3 (Database and Embeddings)

Loads the verified 16-part dataset (original PDF pages 49–50, assembly 28
"Front Wheel Assembly - Disc Brake") into PostgreSQL 16 + pgvector and stores
one 384-dimensional multilingual-E5-small embedding per assembly-part record.
Embeddings run locally on CPU; no paid APIs are used.

## Requirements

- Python 3.11+ (tested on 3.12)
- Docker Desktop
- Internet for the first run only (PyTorch and the model weights download once)

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -r requirements.txt
Copy-Item .env.example .env   # then edit .env and set a strong POSTGRES_PASSWORD
                              # and the same password inside DATABASE_URL
docker compose up -d
docker compose ps             # wait until "healthy"
python -m app.setup_db
python -m app.ingest
python -m app.verify
```

If PowerShell blocks activation: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.

`python -m app.check_data` is kept as a compatibility wrapper around `app.verify`.
Ingestion is idempotent: re-running it never creates duplicates.

## Database tables

| Table | Purpose |
|---|---|
| `vehicle_models` | Motorcycle name, model code, source document and page count |
| `assemblies` | Assembly number and name, linked to a model |
| `spare_parts` | Original part number, uppercase search key, exact description (shared across assemblies) |
| `assembly_parts` | Links assembly to part: serial, diagram callout, quantity, original PDF page |
| `part_embeddings` | One 384-d vector per `assembly_parts` row, plus embedding text and model name |

Exact part numbers and quantities must be read from the structured tables, not from
vectors. The embedding text deliberately excludes quantity and page. No HNSW/IVFFlat
index is created; exact distance search suffices for this size.

## Useful commands

```powershell
docker exec -it pulsar-parts-db psql -U pulsar_user -d pulsar_parts
```

## Stage 4: Hybrid RAG

Flow: question → `app/query_processor.py` → `app/retrieval.py` (PostgreSQL) →
`app/llm_client.py` (wording only) → `app/grounding.py` (validation) → `app/rag.py`.

**Evidence, in priority order** (deterministic; a lower step is used only if every higher step is empty):

1. Exact part number (case/format-insensitive: `dj151041`, `dj-151041`, `Dh201079`). Never overridden.
2. Exact description (other records sharing the term are appended, e.g. `SPACER` / `SPACER ASSEMBLY`).
3. Keyword: PostgreSQL full-text + token match, ranked by term rarity, plus guarded `pg_trgm` typo
   matching (a trigram hit must also be within the allowed edit distance, which blocks
   "sprocket" -> "SOCKET"). Typos are corrected only conservatively (`app/text_matching.py`).
4. Near part number: `DJ15104` / `LAC0197` are one edit from a real number -> suggestion only.
5. Semantic similarity (E5 `query:`, exact cosine in pgvector): diagnostics and tie-breaking only.
   It never creates a result (see "Semantic experiment" below).

Every result is read from SQL joins (model, code, assembly, number, part number, description,
quantity, diagram reference, original page). Similarity is attached to each result for debugging.

**Outcomes.** `confident` (one strong match), `ambiguous` (several valid records tie: the customer is
asked to choose), `suggestion` (a labelled "Did you mean?": typo-corrected, an unmatched qualifier such
as "lock" in "lock nut", or a near part number), `none` (not found). A **contradicting modifier**
(rear vs front, external vs internal, left vs right, upper vs lower, inner vs outer) removes the
candidate, so "rear axle" never returns the front axle, even when a part number is typed.

**Synonyms.** `data/synonyms.json` (owner-approved, revision 3, loaded by `app/synonyms.py`) keeps two
separate lists. *Equivalent* terms (tire, disk, brake rotor, internal circlip / internal snap ring,
flat washer, tubeless tyre valve) support normal retrieval and the answer says they were matched
via a synonym. *Related* terms (rotor, snap ring, retaining ring, rim, spindle, speed pickup, lock
nut, screw, air valve, generic tyre valve, grease seal, collar, speedo) can only ever produce a
labelled "Did you mean?", even when the catalogue words also match natively (a generic "tyre valve"
is not a confident match for the tubeless valve). The longest phrase wins ("brake rotor" is
equivalent, "rotor" alone is related). Excluded terms (odometer, ABS sensor, alloy wheel, ...) are
never mapped. The loader refuses a file in which an excluded term is mapped or a term appears in both
lists. Set `SYNONYMS_ENABLED=false` to switch the dictionary off.

**Missing qualifiers.** Asking for "left" when the catalogue says nothing about left/right (same for
upper/lower, inner/outer, internal/external) never gives a confident match: the answer says the
catalogue has no such information and shows the closest entry only as unconfirmed.

**Answers:** `LLM_PROVIDER=offline` (default, no API calls; `template` is accepted as an older name) or `anthropic`. With `anthropic`, Claude
(`LLM_MODEL`, default `claude-haiku-5-5`) only words the answer from the retrieved records. Every
generated answer is validated (no unknown part numbers or numbers, all records present, original
part-number spelling, no compatibility claims); a failing or failed LLM answer is replaced by the
template answer. The LLM is not called when nothing was found, for unavailable models, or for unclear questions.

To enable Claude, add `ANTHROPIC_API_KEY=...` to `.env` yourself and set `LLM_PROVIDER=anthropic`.
This makes paid API calls and sends the question plus retrieved catalogue records to Anthropic.

```powershell
python -m app.setup_db                 # also enables pg_trgm (idempotent)
python -m pytest -q                    # 516 tests, no paid API calls
python -m tests.scenario_report        # one outcome label per scenario (offline)
```

## Stage 5: Streamlit chatbot (Pulsar Spare Parts AI Assistant)

```powershell
.\.venv\Scripts\Activate.ps1
docker compose up -d                     # the database must be running
streamlit run streamlit_app.py           # then open http://localhost:8501
```

A local web chatbot built directly on the existing RAG (no separate backend). Every part shown
(part number, description, required quantity, original PDF page, diagram callout, assembly) comes
from PostgreSQL. Features: example questions, structured part cards, numbered choices when several
parts match, an explicit "Is this the part you meant?" for suggestions (nothing is treated as
confirmed until you say yes, and the original caution stays after confirming), follow-ups (quantity,
page, part number, diagram reference, description, assembly) about one focused part, topic changes
that never carry over an unrelated part, small talk, and a New conversation button.

- **How follow-ups stay accurate:** `app/conversation.py` remembers only a part number (one focused
  part, or one pending list). A follow-up is rewritten into a full question containing that part number
  and answered through the normal pipeline, so facts always come from the database again, never from
  earlier assistant text.
- **Answering mode:** Offline by default (no API calls). Claude is used only if you select it in the
  sidebar and tick the acknowledgement (or set `LLM_PROVIDER=anthropic`), and an API key is configured
  in `.env`. Attempts are capped per browser session (`MAX_LLM_CALLS_PER_SESSION`, default 20); at the
  cap, answers are offline. New conversation clears messages, the focused part and pending choices but
  keeps the Claude counter. The key is never displayed.
- **Privacy:** conversations live only in the browser session's memory; nothing is written to disk and
  Streamlit usage telemetry is off. Each browser session has its own state.
- **Debugging:** set `CHAT_DEBUG=true` in `.env` to show retrieval details under each answer.
- **Tests:** `tests/test_conversation.py` (pure logic), `tests/test_chat_service.py` (database, fakes for
  Claude), `tests/test_streamlit_app.py` (the real app via Streamlit's test runner).

## Stage 4.5: evaluation and accuracy

`data/eval/retrieval_eval.json` holds 103 queries (83 positive, 20 negative) with a fixed
dev / heldout split made before tuning. `app/evaluation.py` labels every query (correct retrieval,
incorrect retrieval, correct rejection, false positive, ambiguous result, suggested match, grounding
rejection, safe fallback) and reports Recall@1, Recall@3, Precision@1, the wrong-confident-answer
rate, the negative rejection rate and category-wise accuracy.

```powershell
python -m app.evaluation --label mytest --splits dev       # tune on dev only
python -m app.evaluation --compare before after            # before = original Stage 4 baseline
python -m app.semantic_eval --lexical dev_iter1            # semantic experiment (dev only)
```

Report files in `reports/` are git-ignored and never overwritten without `--overwrite`
(`eval_before.json` is the preserved Stage 4 baseline). Rejected LLM text is kept in these local
reports for debugging only and is never part of an answer.

**Semantic experiment (dev split only).** Plain cosine ranked the right part first for 40/42 dev
positives; the proposed cleaned-query + corpus-centering variant only 33/42, and its score gaps for
unanswerable questions were larger than for answerable ones, so no safe threshold exists. Centering
was therefore NOT adopted and semantic evidence alone always returns "not found".

Limitations: vague wording with no shared words returns "not found". The evaluation set is small
(16 parts), was written by the same author who tuned the system, and the synonym dictionary was
built around its synonym queries, so its synonym results are not independent evidence; add your own
customer queries as the `customer` split.
Compatibility, price and stock are not in the data.

## Full catalogue, retrieval and diagrams

```powershell
.\.venv\Scripts\python.exe -m app.catalogue_extract          # PDF -> data/catalogue/extracted.json
.\.venv\Scripts\python.exe -m app.catalogue_validate         # validation_report.json + quarantine.json
.\.venv\Scripts\python.exe -m app.catalogue_ingest           # dry run (plan only)
.\.venv\Scripts\python.exe -m app.catalogue_ingest --apply   # backup first, then idempotent import
.\.venv\Scripts\python.exe -m app.diagrams                   # crop + cache the original diagrams
.\.venv\Scripts\python.exe -m app.verify                     # 16 database integrity checks
```

* Retrieval order: exact part number, exact description, assembly (parent) listing, keyword evidence
  (PostgreSQL full-text + guarded trigram + typo correction), near part number suggestion. Semantic (E5)
  similarity only orders candidates; it never creates a result.
* **BM25** is a small Okapi BM25 implementation (`app/bm25.py`, k1 1.5, b 0.75) built in-process from the
  verified PostgreSQL text. PostgreSQL `ts_rank` is not BM25 and is not labelled as such. BM25, semantic
  rank and serial order are fused with Reciprocal Rank Fusion (k = 60) only to ORDER candidates that already
  have lexical evidence. Parent-child: assembly names are scored as the parent, parts as the children; a
  part shared by several assemblies is one part with several assembly rows.
* Customer wording: `app/presenter.py` builds a short lead and a few bullets deterministically from the
  validated results (offline and Claude modes alike); the part facts appear only in numbered cards
  (5 shown, "Show more" adds more). The grounded answer text is kept internally. Part numbers that the
  catalogue prints with conflicting descriptions (`data/catalogue/quarantine.json`) are reported as
  "can't confirm", never guessed. Other motorcycle brands are refused.
* Evaluation: `python -m app.evaluation --dataset catalogue --splits dev,heldout`; reports in `reports/`.
* Diagrams: "Show diagrams with results" (sidebar, default off), a View diagram button on cards, and typed
  requests such as "show its diagram" or "where is this part?".

## Notes and limitations

- The whole catalogue (PDF pages 6–88: 48 assemblies, 731 assembly-part rows, 689 distinct parts) is loaded;
  original page numbers are preserved. 7 rows were quarantined (same part number, different description) and
  are NOT in the database (`data/catalogue/quarantine.json`).
- `.env` is git-ignored; never commit it. Do not run `docker compose down -v`
  unless you intend to delete the database.
- Ingestion refuses to overwrite an existing part whose number or description differs.
- Diagrams are the ORIGINAL PDF pictures (cropped once into `data/diagrams/`, 83 pages). Callout positions
  inside a picture are not verified, so a part is never "highlighted"; only its callout (Sr. No.) from the
  parts table is shown. Nothing is AI-generated and the PDF is not opened while chatting.
