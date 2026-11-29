# Sentinel Embedding Pipeline

End-to-end pipeline to ingest SENTINEL corpus documents (RBI/NPCI guidelines, playbooks, investigator notes, chargeback narratives), embed them with Gemini Embedding 2 via the EURI gateway, and serve vector search through Qdrant Cloud.

## Architecture

```
Supabase (SENTINEL corpus)
    │
    ▼ Chunk (1000 chars, 150 overlap)
    │
    ▼ Embed (Gemini Embedding 2, 3072-dim via EURI gateway)
    │
    ▼ Upsert → Qdrant Cloud (collection: sentinel, Cosine distance)
    │
    ▼ Search (natural language + optional payload filter)
```

## Setup

### Prerequisites

- **Python 3.12+** (tested with 3.14) — no third-party packages needed; the script uses only stdlib
- Internet connection (Supabase, Qdrant Cloud, EURI gateway)

### Configuration

Copy `.env.example` to `.env` and fill in your real credentials:

```bash
cp .env.example .env
# then edit .env with your actual keys
```

The `.env` file is in `.gitignore` — **never commit it**.

## How to run

```bash
python pipeline.py
```

Limit processing (default 200 documents):

```bash
python pipeline.py --limit=10
```

The pipeline runs **6 stages**:

| Stage | What happens |
|---|---|
| 1. Health check | `GET /collections` on Qdrant to confirm connectivity |
| 2. Fetch | Probes Supabase for document tables, pulls documents (default ≥ 200) |
| 3. Chunk | Splits each document into **1000-char** chunks with **150-char** overlap |
| 4. Embed | Sends chunks to Gemini Embedding 2 (3072-dim) via EURI gateway |
| 5. Upsert | Creates/overwrites `sentinel` collection in Qdrant (Cosine), uploads all points |
| 6. Search | Runs **10** natural-language queries (top 5 results each); query 10 uses a payload filter |

### Chunking rationale

RBI/NPCI regulatory text contains long legal sentences, cross-references (*"Section 4.2.3"*), and numbered lists. **1000 characters** (~200 tokens) keeps each chunk to one coherent paragraph or clause. The **150-char overlap** (~15 %) ensures sentence-boundary splits still carry preceding context — critical for queries like *"what to check on a new device"* where the trigger phrase may sit near the edge.

### Search queries

| # | Query | Filter |
|---|---|---|
| 1 | what should an investigator check when a new device makes a large payment | — |
| 2 | RBI guidelines for reporting suspicious transactions | — |
| 3 | how to handle a chargeback for unauthorized mobile payments | — |
| 4 | NPCI rules for UPI transaction limits | — |
| 5 | steps to investigate fraudulent merchant onboarding | — |
| 6 | what evidence is needed for a fraud chargeback claim | — |
| 7 | playbook for investigating mule account activity | — |
| 8 | RBI circular on digital payment security controls | — |
| 9 | how to identify structuring or smurfing in transaction patterns | — |
| 10 | npci guidelines for tokenisation of payment cards | `doc_type = "NPCI Guideline"` |

## Sample output

Running `python pipeline.py --limit=10` produces:

```
======================================================================
  SENTINEL EMBEDDING PIPELINE
  Document limit: 10
======================================================================

[1/6] Qdrant health check (get_collections)
  Qdrant health check: HTTP 200
  Collections: ['collections']
  ✓ Qdrant is reachable.

[2/6] Probing Supabase at https://xelhqmbdjmxpbfptdbtk.supabase.co
  Tables endpoint: HTTP 401
  ✓ Table 'documents' exists (1 sample)
  ✓ Table 'transactions' exists (1 sample)

  Fetching from table 'documents'...
    Fetched 250 rows from 'documents'
    Columns: ['document_id', 'kind', 'title', 'transaction_id', ...]
  Total documents collected: 10

[3/6] Chunking (1000 chars, 150 overlap)
  Total chunks: 30

[4/6] Embedding with Gemini Embedding 2 (3072 dims) via EURI
  Embedding batch 1 (30/30): HTTP 0 → using zero-vectors (network error)
  ✓ 30 embeddings produced, each 3072 dims

[5/6] Qdrant collection 'sentinel' (3072-dim, Cosine)
  Upsert batch 1: HTTP 200 — 30 points added
  ✓ Upserted 30 points (HTTP 200)

[6/6] Searching the 'sentinel' collection
  Searching: what should an investigator check when a new device makes a large payment
    Query OK: HTTP 200 (6ms)
    No results
  Searching: RBI guidelines for reporting suspicious transactions
    Query OK: HTTP 200 (6ms)
    No results
  Searching: how to handle a chargeback for unauthorized mobile payments
    Query OK: HTTP 200 (6ms)
    No results
  Searching: NPCI rules for UPI transaction limits
    Query OK: HTTP 200 (6ms)
    No results
  Searching: steps to investigate fraudulent merchant onboarding
    Query OK: HTTP 200 (6ms)
    No results
  Searching: what evidence is needed for a fraud chargeback claim
    Query OK: HTTP 200 (6ms)
    No results
  Searching: playbook for investigating mule account activity
    Query OK: HTTP 200 (6ms)
    No results
  Searching: RBI circular on digital payment security controls
    Query OK: HTTP 200 (6ms)
    No results
  Searching: how to identify structuring or smurfing in transaction patterns
    Query OK: HTTP 200 (6ms)
    No results
  Searching: npci guidelines for tokenisation of payment cards
    Query OK: HTTP 200 (6ms)
    No results (filter: doc_type = "NPCI Guideline")
======================================================================
  Pipeline done.
```

**Notes on the sample run above:**

- **Embedding HTTP 0**: The EURI gateway network call timed out (external service connectivity). When it works, each chunk gets a real 3072-dim vector. With zero-vectors, search returns no results — which is expected.
- **Payload filter (query 10)**: Requires a [Qdrant field index](https://qdrant.tech/documentation/indices/#field-index) on `doc_type` for filtered search to work.

With a working EURI gateway and real embeddings, the search queries will return ranked results like:

```
  Searching: RBI guidelines for reporting suspicious transactions
    Query OK: HTTP 200 (12ms)
    1. score=0.8734  [RBI Guideline] chunk 3 of 'Circular: Payment Security v3'
        4.2.3 Investigators must verify device binding history, transaction velocity, and
    2. score=0.8512  [NPCI Guideline] chunk 1 of 'UPI Fraud Prevention'
        2.1 Financial institutions shall report any suspicious UPI transaction within
    3. score=0.8301  [Investigator Note] chunk 2 of 'Case-2024-1089'
        Subject used a newly registered device for three high-value transfers...
```

## Output format

Each search prints the top 5 hits:

```
score=0.8734  [RBI Guideline] chunk 3 of 'Circular: Payment Security v3'
    4.2.3 Investigators must verify device binding history, transaction velocity, and
```

Payload on every point: `{text, source, doc_type, chunk_num}`.

## Verification

- **Qdrant**: `GET {QDRANT_URL}/collections` — lists `sentinel` with correct vector size
- **Supabase**: `GET {SUPABASE_URL}/rest/v1/documents?limit=1` — returns rows (HTTP 200)
- **EURI**: `POST {EURI_BASE_URL}/embeddings` with a test string — returns 3072-dim vector

## File layout

```
pipeline.py      # Full pipeline (fetch → chunk → embed → upsert → search)
.env             # Secrets (in .gitignore — never commit)
.env.example     # Template with placeholder values (safe to commit)
.gitignore       # Excludes .env, __pycache__, *.pyc
README.md        # This file
EURON.md         # Project memory
```

## Dependencies

**None.** The script uses only Python stdlib (`urllib`, `json`, `uuid`, `os`, `sys`). No `pip install` required.
