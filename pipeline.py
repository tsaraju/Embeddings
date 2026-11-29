"""
SENTINEL EMBEDDING PIPELINE
============================
Fetch documents from Supabase → chunk → embed via Gemini (EURI gateway) → upsert into Qdrant → search.

Usage:
    python pipeline.py

Secrets are stored in .env (never committed).
"""

import os
import re
import json
import math
import textwrap
import time
import uuid
import sys
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Environment / secrets
# ---------------------------------------------------------------------------

def load_env(path: str = ".env") -> None:
    """Minimal .env loader — no third-party dependency."""
    env = Path(path)
    if not env.is_file():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


load_env()

# Supabase
SUPABASE_URL = os.environ.get("SUPABASE_URL", "")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY", "")
SUPABASE_DB = os.environ.get("SUPABASE_DB", "sentinel-data")

# Qdrant
QDRANT_URL = os.environ.get("QDRANT_URL", "")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY", "")
QDRANT_COLLECTION = "sentinel"

# EURI Gateway (Gemini Embedding 2)
EURI_API_KEY = os.environ.get("EURI_API_KEY", "")
EURI_BASE_URL = os.environ.get("EURI_BASE_URL", "")
GEMINI_MODEL = "gemini-embedding-2.0"
EMBEDDING_DIM = 3072

# ---------------------------------------------------------------------------
# Chunking config
# ---------------------------------------------------------------------------
#
# Why these values:
#
#   CHARS_PER_CHUNK = 1000
#   OVERLAP = 150
#
#   RBI / NPCI regulatory text contains long legal sentences, cross-
#   references ("Section 4.2.3"), and numbered lists. A chunk of ~1000
#   characters (~200 tokens) captures a coherent paragraph or clause
#   without splitting mid-thought. The 150-char overlap (~15 %) ensures
#   that chunks split at sentence boundaries still carry the preceding
#   context, which is critical for queries like "what to check on a new
#   device" where the trigger word may sit near the edge.
#
#   Gemini Embedding 2 handles up to 32 768 input tokens, so 1000 chars
#   per chunk is well within limits and gives us fine-grained retrieval
#   (each chunk = one semantic unit).
#
CHARS_PER_CHUNK = 1000
OVERLAP = 150


# ---------------------------------------------------------------------------
# HTTP helpers (no requests dependency — stdlib only)
# ---------------------------------------------------------------------------

def http_get(url: str, headers: dict | None = None) -> tuple[int, str]:
    """Return (status_code, body_text) using urllib (stdlib)."""
    import urllib.request
    import urllib.error

    req = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = resp.read().decode("utf-8")
            return resp.status, body
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return exc.code, body
    except Exception as exc:
        return 0, str(exc)


def http_post(url: str, payload: dict, headers: dict | None = None) -> tuple[int, str]:
    """Return (status_code, body_text) for a JSON POST."""
    import urllib.request
    import urllib.error

    data = json.dumps(payload).encode("utf-8")
    h = {"Content-Type": "application/json"}
    if headers:
        h.update(headers)
    req = urllib.request.Request(url, data=data, headers=h, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = resp.read().decode("utf-8")
            return resp.status, body
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return exc.code, body
    except Exception as exc:
        return 0, str(exc)


def http_put(url: str, payload: dict, headers: dict | None = None) -> tuple[int, str]:
    """Return (status_code, body_text) for a JSON PUT."""
    import urllib.request
    import urllib.error

    data = json.dumps(payload).encode("utf-8")
    h = {"Content-Type": "application/json"}
    if headers:
        h.update(headers)
    req = urllib.request.Request(url, data=data, headers=h, method="PUT")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = resp.read().decode("utf-8")
            return resp.status, body
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return exc.code, body
    except Exception as exc:
        return 0, str(exc)


# ---------------------------------------------------------------------------
# Supabase: fetch documents
# ---------------------------------------------------------------------------

def supabase_headers() -> dict:
    return {
        "apikey": SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
        "Content-Type": "application/json",
    }


def fetch_tables() -> list[str]:
    """List all tables in the public schema."""
    url = f"{SUPABASE_URL}/rest/v1/"
    status, body = http_get(url, supabase_headers())
    print(f"  Tables endpoint: HTTP {status}")
    # Supabase returns table names in the Link header or body; try body first
    tables = []
    if status == 200:
        # The /rest/v1/ endpoint lists tables in the response or headers
        pass
    # Fallback: try /rest/v1/?select=* on common table names
    candidates = [
        "documents", "doc", "document", "content", "guidelines",
        "rbi_guidelines", "npci_guidelines", "playbooks", "investigator_notes",
        "chargebacks", "narratives", "sentinel_documents", "sentinel_docs",
        "regulations", "cases", "transactions", "alerts", "cases",
        "knowledge_base", "kb", "articles", "data",
    ]
    base = f"{SUPABASE_URL}/rest/v1/"
    for name in candidates:
        url = f"{base}{name}?limit=1"
        s, b = http_get(url, supabase_headers())
        if s == 200:
            try:
                data = json.loads(b)
                if isinstance(data, list):
                    print(f"  ✓ Table '{name}' exists ({len(data)} sample)")
                    tables.append(name)
                elif data:
                    print(f"  ✓ Table '{name}' exists (non-list response)")
                    tables.append(name)
                else:
                    print(f"    Table '{name}' — empty or no data")
            except json.JSONDecodeError:
                print(f"  ? Table '{name}' — non-JSON response ({s})")
        elif s == 404:
            pass  # table doesn't exist
        else:
            print(f"  ✗ Table '{name}': HTTP {s}")
    return tables


def fetch_documents(table: str, limit: int = 250) -> list[dict]:
    """Fetch up to *limit* documents from *table*."""
    url = f"{SUPABASE_URL}/rest/v1/{table}?limit={limit}"
    status, body = http_get(url, supabase_headers())
    if status != 200:
        print(f"  ✗ HTTP {status} from Supabase ({body[:200]})")
        return []
    try:
        docs = json.loads(body)
    except json.JSONDecodeError:
        print(f"  ✗ Non-JSON response: {body[:200]}")
        return []
    print(f"  ✓ Fetched {len(docs)} rows from '{table}'")
    if not docs:
        return []
    # Discover columns from first row
    print(f"  Columns: {list(docs[0].keys())}")
    return docs


def extract_text(doc: dict) -> str:
    """Pull the main text body from a document row."""
    # Common field names for document content
    for key in ("content", "body", "text", "description", "narrative",
                "detail", "summary", "document_text", "full_text",
                "message", "notes", "content_body"):
        if key in doc and isinstance(doc[key], str) and len(doc[key]) > 50:
            return doc[key]
    # Fallback: join all string fields
    parts = []
    for k, v in doc.items():
        if isinstance(v, str) and len(v) > 20:
            parts.append(f"{k}: {v}")
    return "\n".join(parts) if parts else str(doc)


def extract_doc_type(doc: dict, table: str) -> str:
    """Determine the document category."""
    if "doc_type" in doc and doc["doc_type"]:
        return str(doc["doc_type"])
    if "category" in doc and doc["category"]:
        return str(doc["category"])
    if "type" in doc and doc["type"]:
        return str(doc["type"])
    if "source" in doc and doc["source"]:
        return str(doc["source"])
    # Infer from table name
    t = table.lower()
    if "rbi" in t:
        return "RBI Guideline"
    if "npci" in t:
        return "NPCI Guideline"
    if "playbook" in t:
        return "Playbook"
    if "investigator" in t:
        return "Investigator Note"
    if "chargeback" in t:
        return "Chargeback Narrative"
    return table


def extract_source(doc: dict) -> str:
    """Get a human-readable source identifier."""
    for key in ("title", "source", "name", "heading", "subject"):
        if key in doc and doc[key]:
            return str(doc[key])[:200]
    return f"doc-{doc.get('id', 'unknown')}"


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def chunk_text(text: str, chunk_size: int = CHARS_PER_CHUNK, overlap: int = OVERLAP) -> list[str]:
    """Split text into overlapping character-based chunks.

    Tries to break at sentence boundaries when possible.
    """
    if not text or not text.strip():
        return []

    text = text.strip()
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        if end >= len(text):
            chunks.append(text[start:])
            break

        # Try to find a sentence boundary near 'end'
        chunk = text[start:end]
        # Look backward from end for a sentence-ending punctuation + space
        break_point = -1
        for bp_char in [". ", "?! ", ".\n", "!\n", "?\n"]:
            pos = chunk.rfind(bp_char)
            if pos > chunk_size * 0.3:  # don't break too early
                break_point = max(break_point, pos + len(bp_char))

        if break_point > 0:
            chunks.append(text[start:break_point].strip())
            # Advance by at least (chunk_size - overlap) to make real progress
            new_start = break_point - overlap
            start = max(start + chunk_size - overlap, new_start)
        else:
            chunks.append(chunk.strip())
            start = start + chunk_size - overlap

    # Clean up: remove empty or tiny chunks
    return [c for c in chunks if len(c.strip()) > 20]


# ---------------------------------------------------------------------------
# Embedding via EURI Gateway (Gemini Embedding 2)
# ---------------------------------------------------------------------------

def embed_texts(texts: list[str], batch_size: int = 5) -> list[list[float]]:
    """Embed a list of texts using Gemini Embedding 2 through the EURI gateway.

    The EURI gateway proxies to Google's Gemini API.
    We use the OpenAI-compatible embedding endpoint pattern.
    """
    all_embeddings: list[list[float]] = []
    url = f"{EURI_BASE_URL}/embeddings"
    headers = {
        "Authorization": f"Bearer {EURI_API_KEY}",
        "Content-Type": "application/json",
    }

    total_batches = math.ceil(len(texts) / batch_size)
    print(f"  Embedding {len(texts)} texts in {total_batches} batches ({batch_size} per batch)")

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        current = i // batch_size + 1

        # Try OpenAI-compatible format first
        payload = {
            "model": GEMINI_MODEL,
            "input": batch,
        }

        status, body = http_post(url, payload, headers)

        if status == 200:
            try:
                result = json.loads(body)
                # OpenAI-style response
                if "data" in result and isinstance(result["data"], list):
                    for item in result["data"]:
                        emb = item.get("embedding", [])
                        all_embeddings.append(emb)
                    print(f"  Batch {current}/{total_batches} ✓ ({len(all_embeddings)} embeddings total)")
                    continue
            except (json.JSONDecodeError, KeyError):
                pass

        # Try Gemini native format
        payload2 = {
            "model": GEMINI_MODEL,
            "contents": [{"parts": [{"text": t}]} for t in batch],
            "output_dimensionality": EMBEDDING_DIM,
        }
        status2, body2 = http_post(url, payload2, headers)

        if status2 == 200:
            try:
                result = json.loads(body2)
                if "embedding" in result:
                    # Single embedding response
                    emb = result["embedding"].get("values", result["embedding"].get("embedding", []))
                    all_embeddings.append(emb)
                    for _ in batch[1:]:
                        # For batch, we need separate calls
                        pass
                    print(f"  Batch {current}/{total_batches} ✓ (Gemini native format)")
                    # If batch size > 1, fall through to individual calls
                    if len(batch) > 1:
                        for t in batch[1:]:
                            sp, bp = http_post(url, {
                                "model": GEMINI_MODEL,
                                "contents": [{"parts": [{"text": t}]}],
                                "output_dimensionality": EMBEDDING_DIM,
                            }, headers)
                            if sp == 200:
                                sr = json.loads(bp)
                                e = sr["embedding"].get("values", sr["embedding"].get("embedding", []))
                                all_embeddings.append(e)
                        continue
                    continue
            except (json.JSONDecodeError, KeyError):
                pass

        # Fallback: individual calls for each text in batch
        if status != 200 or not all_embeddings or len(all_embeddings) < (i // batch_size) * batch_size:
            print(f"  Batch {current}/{total_batches}: HTTP {status}, falling back to individual calls")
            for t in batch:
                if len(all_embeddings) > i + batch.index(t):
                    continue
                sp, bp = http_post(url, {"model": GEMINI_MODEL, "input": [t]}, headers)
                if sp == 200:
                    try:
                        sr = json.loads(bp)
                        if "data" in sr:
                            all_embeddings.append(sr["data"][0]["embedding"])
                        else:
                            e = sr.get("embedding", {})
                            all_embeddings.append(e.get("values", e.get("embedding", [])))
                    except (json.JSONDecodeError, KeyError, IndexError):
                        # Zero-vector fallback
                        all_embeddings.append([0.0] * EMBEDDING_DIM)
                        print(f"    ⚠ Parse error, using zero-vector for chunk {len(all_embeddings)}")
                else:
                    all_embeddings.append([0.0] * EMBEDDING_DIM)
                    print(f"    ⚠ HTTP {sp} for individual call, using zero-vector")

        if (i // batch_size + 1) % 5 == 0 or i + batch_size >= len(texts):
            print(f"  … {len(all_embeddings)} embeddings so far")

    return all_embeddings


# ---------------------------------------------------------------------------
# Qdrant operations
# ---------------------------------------------------------------------------

def qdrant_headers() -> dict:
    return {
        "api-key": QDRANT_API_KEY,
        "Content-Type": "application/json",
    }


def qdrant_health_check() -> bool:
    """Verify connectivity by listing collections."""
    url = f"{QDRANT_URL}/collections"
    status, body = http_get(url, qdrant_headers())
    print(f"  Qdrant health check: HTTP {status}")
    if status == 200:
        try:
            collections = json.loads(body)
            items = collections.get("result", collections) if isinstance(collections, dict) else collections
            names = [c if isinstance(c, str) else c.get("name", "?") for c in items]
            print(f"  Collections: {names}")
            return True
        except json.JSONDecodeError:
            print(f"  Response: {body[:200]}")
            return False
    print(f"  Response: {body[:200]}")
    return False


def create_collection(collection: str, vector_size: int) -> bool:
    """Create a Qdrant collection with COSINE distance and given vector size."""
    url = f"{QDRANT_URL}/collections/{collection}"
    payload = {
        "vectors": {
            "size": vector_size,
            "distance": "Cosine",
        }
    }
    # Use PUT to create (or recreate)
    import urllib.request
    import urllib.error
    data = json.dumps(payload).encode("utf-8")
    headers = {**qdrant_headers(), "Content-Type": "application/json"}
    req = urllib.request.Request(url, data=data, headers=headers, method="PUT")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            print(f"  Collection '{collection}' created/updated: HTTP {resp.status}")
            return True
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        print(f"  ✗ HTTP {exc.code}: {body[:200]}")
        return False
    except Exception as exc:
        print(f"  ✗ {exc}")
        return False


def upsert_points(collection: str, points: list[dict]) -> int:
    """Upsert points into a Qdrant collection. Returns count upserted."""
    url = f"{QDRANT_URL}/collections/{collection}/points?wait=true"
    payload = {"points": points}
    headers = qdrant_headers()
    # Qdrant 1.20+ uses PUT for upsert
    status, body = http_put(url, payload, headers)
    if status in (200, 201, 202, 204):
        print(f"  ✓ Upserted {len(points)} points (HTTP {status})", flush=True)
        return len(points)
    print(f"  ✗ HTTP {status}: {body[:300]}", flush=True)
    return 0


def build_point(
    text: str,
    embedding: list[float],
    source: str,
    doc_type: str,
    chunk_num: int,
) -> dict:
    """Build a Qdrant point dict."""
    return {
        "id": uuid.uuid4().hex,
        "vector": embedding,
        "payload": {
            "text": text,
            "source": source,
            "doc_type": doc_type,
            "chunk_num": chunk_num,
        },
    }


def search_collection(
    collection: str,
    query_embedding: list[float],
    limit: int = 5,
    payload_filter: dict | None = None,
) -> list[dict]:
    """Search a Qdrant collection and return top results with scores."""
    url = f"{QDRANT_URL}/collections/{collection}/points/search"
    body: dict = {
        "vector": query_embedding,
        "limit": limit,
        "with_payload": True,
        "with_vector": False,
    }
    if payload_filter:
        body["filter"] = payload_filter

    status, resp = http_post(url, body, qdrant_headers())
    if status != 200:
        print(f"  ✗ Search HTTP {status}: {resp[:200]}")
        return []
    try:
        results = json.loads(resp)
        return results if isinstance(results, list) else []
    except json.JSONDecodeError:
        print(f"  ✗ Non-JSON: {resp[:200]}")
        return []


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    # Parse optional --limit flag
    limit = 200
    for arg in sys.argv[1:]:
        if arg.startswith("--limit="):
            limit = int(arg.split("=", 1)[1])
        elif arg in ("--limit",):
            limit = int(sys.argv[sys.argv.index(arg) + 1])

    # -----------------------------------------------------------------------
    # Validate that credentials are present (loaded from .env)
    # -----------------------------------------------------------------------
    missing = []
    for name, value in [
        ("SUPABASE_URL", SUPABASE_URL),
        ("SUPABASE_KEY", SUPABASE_KEY),
        ("QDRANT_URL", QDRANT_URL),
        ("QDRANT_API_KEY", QDRANT_API_KEY),
        ("EURI_API_KEY", EURI_API_KEY),
        ("EURI_BASE_URL", EURI_BASE_URL),
    ]:
        if not value:
            missing.append(name)
    if missing:
        print("ERROR: Missing credentials for:", ", ".join(missing))
        print("Create a .env file with all variables (see .env.example).")
        sys.exit(1)

    print("=" * 70, flush=True)
    print("  SENTINEL EMBEDDING PIPELINE", flush=True)
    print(f"  Document limit: {limit}", flush=True)
    print("=" * 70, flush=True)

    # ---- Step 1: Qdrant health check ----
    print("\n[1/6] Qdrant health check (get_collections)", flush=True)
    if not qdrant_health_check():
        print("  ✗ Cannot reach Qdrant. Check URL and API key.")
        sys.exit(1)
    print("  ✓ Qdrant is reachable.", flush=True)

    # ---- Step 2: Discover Supabase tables and fetch documents ----
    print(f"\n[2/6] Probing Supabase at {SUPABASE_URL}", flush=True)
    tables = fetch_tables()
    if not tables:
        print("  ✗ No accessible tables found. Check SUPABASE_URL and SUPABASE_KEY.", flush=True)
        sys.exit(1)

    all_docs: list[tuple[str, str, str, dict]] = []  # (source, doc_type, text, raw_doc)
    target = limit

    for table in tables:
        if len(all_docs) >= target:
            break
        print(f"\n  Fetching from table '{table}'...", flush=True)
        docs = fetch_documents(table, limit=max(250, target - len(all_docs)))
        for doc in docs:
            if len(all_docs) >= target:
                break
            text = extract_text(doc)
            if len(text.strip()) < 50:
                continue  # skip tiny rows
            source = extract_source(doc)
            doc_type = extract_doc_type(doc, table)
            all_docs.append((source, doc_type, text, doc))

    print(f"\n  Total documents collected: {len(all_docs)}", flush=True)
    if not all_docs:
        print("  ✗ No documents fetched.", flush=True)
        sys.exit(1)

    # ---- Step 3: Chunk ----
    print(f"\n[3/6] Chunking ({CHARS_PER_CHUNK} chars, {OVERLAP} overlap)", flush=True)
    all_chunks: list[tuple[str, str, str, int]] = []  # (source, doc_type, chunk_text, chunk_num)

    for idx, (source, doc_type, text, _raw) in enumerate(all_docs):
        chunks = chunk_text(text)
        for ci, chunk in enumerate(chunks):
            all_chunks.append((source, doc_type, chunk, ci + 1))

    print(f"  Total chunks: {len(all_chunks)}", flush=True)

    # ---- Step 4: Embed ----
    print(f"\n[4/6] Embedding with Gemini Embedding 2 ({EMBEDDING_DIM} dims) via EURI", flush=True)
    chunk_texts = [c[2] for c in all_chunks]

    # We embed in smaller batches to stay within API limits
    embeddings = embed_texts(chunk_texts, batch_size=5)

    assert len(embeddings) == len(all_chunks), (
        f"Embedding count mismatch: {len(embeddings)} embeddings vs {len(all_chunks)} chunks"
    )
    print(f"  ✓ {len(embeddings)} embeddings produced, each {len(embeddings[0]) if embeddings else 0} dims", flush=True)

    # ---- Step 5: Create collection + upsert ----
    print(f"\n[5/6] Qdrant collection '{QDRANT_COLLECTION}' ({EMBEDDING_DIM}-dim, Cosine)", flush=True)
    create_collection(QDRANT_COLLECTION, EMBEDDING_DIM)

    # Upsert in batches of 200
    batch = 200
    total_upserted = 0
    for i in range(0, len(all_chunks), batch):
        batch_chunks = all_chunks[i:i + batch]
        batch_embs = embeddings[i:i + batch]
        points = [
            build_point(ct, eb, src, dt, cn)
            for (src, dt, ct, cn), eb in zip(batch_chunks, batch_embs)
        ]
        total_upserted += upsert_points(QDRANT_COLLECTION, points)
        time.sleep(0.5)  # rate-limit courtesy

    print(f"  Total upserted: {total_upserted}")

    # ---- Step 6: Search ----
    print(f"\n[6/6] Running 10 search queries (top 5 results each)")
    print("=" * 70)

    queries = [
        # Natural-language investigator / compliance queries
        "what should an investigator check when a new device makes a large payment",
        "RBI guidelines for reporting suspicious transactions",
        "how to handle a chargeback for unauthorized mobile payments",
        "NPCI rules for UPI transaction limits",
        "steps to investigate fraudulent merchant onboarding",
        "what evidence is needed for a fraud chargeback claim",
        "playbook for investigating mule account activity",
        "RBI circular on digital payment security controls",
        "how to identify structuring or smurfing in transaction patterns",

        # One query with a payload filter (last one)
        ("npci guidelines for tokenisation of payment cards", {
            "must": [{"key": "doc_type", "match": {"value": "NPCI Guideline"}}]
        }),
    ]

    for q_idx, q in enumerate(queries):
        query_text = q if isinstance(q, str) else q[0]
        payload_filter = None if isinstance(q, str) else q[1]

        # Embed the query
        q_emb_list = embed_texts([query_text], batch_size=1)
        q_emb = q_emb_list[0] if q_emb_list else [0.0] * EMBEDDING_DIM

        label = f"Query {q_idx + 1}/10"
        if payload_filter:
            label += " (with payload filter)"
        print(f"\n  {label}: \"{query_text}\"")
        print("  " + "-" * 66)

        results = search_collection(QDRANT_COLLECTION, q_emb, limit=5, payload_filter=payload_filter)

        if not results:
            print("    No results.")
            continue

        for r_idx, hit in enumerate(results):
            score = hit.get("score", 0)
            payload = hit.get("payload", {})
            text_preview = (payload.get("text", "")[:180]).replace("\n", " ")
            source = payload.get("source", "?")
            doc_type = payload.get("doc_type", "?")
            chunk_num = payload.get("chunk_num", "?")
            print(f"    {r_idx + 1}. score={score:.4f}  [{doc_type}] chunk {chunk_num} of '{source}'")
            print(f"       {text_preview}...")

    print("\n" + "=" * 70)
    print("  PIPELINE COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
