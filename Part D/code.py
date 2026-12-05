"""
Part D - Support Copilot: Prompts, Validation, Retrieval, Retention Briefs   (Python 3.12 / 3.11)

ONE script that completes all five Part D tasks:
    1. Reliable chat-API client          (call_llm, retries, 401/404/429/length, LLM_MODE=live switch)
    2. Few-shot ticket classification    (ChatPromptTemplate | function | StrOutputParser)
    3. Validated extraction + retry      (Pydantic TicketRecord, PydanticOutputParser, manual_review)
    4. Retrieval-augmented policy QA     (chunking, ChromaDB cosine, threshold, grounded vs ungrounded, chunk size)
    5. Retention Copilot                 (SQLite + saved Part B model + segments + retrieval -> validated briefs)

HOW TO RUN (from the repository root, with the venv active):
    python generate_data.py          # once, creates data/raw/* and data/policies/*
    ... Parts A, B, C scripts ...    # must already have produced the files listed below
    python part_d.py

REQUIRED INPUT FILES (relative to the folder that contains this script):
    mock_llm.py                              (supplied, unmodified)
    data/raw/tickets.csv, few_shot_examples.csv, policy_eval.csv
    data/policies/*.txt
    data/tataplay.db                         (Part A)
    outputs/churn_model.joblib               (Part B)
    outputs/segments.csv                     (Part C)
    outputs/retention_priority.csv           (Part C)

OUTPUT FILES (written to outputs/):
    ticket_classification.csv, ticket_extractions.jsonl, rag_eval.csv, retention_briefs.jsonl,
    part_d_report.md   (every number + explanation the README's Part D section needs, ready to paste)

OPTIONAL ENVIRONMENT VARIABLES:
    EMBEDDER=auto|st|onnx|offline-test   auto (default) = SentenceTransformer, then Chroma's ONNXMiniLM_L6_V2.
                                         offline-test = crude hashing embedder for a DRY RUN only (no download).
                                         Its numbers do NOT match the brief's references; never use it for submission.
    LLM_MODE=live  LLM_API_KEY=...  [LLM_URL=...] [LLM_MODEL=...]   -> call_llm uses requests.post on a real endpoint.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import sqlite3
import sys
import time
import warnings
from pathlib import Path
from typing import Literal, Optional

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

ROOT = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(ROOT))
import mock_llm  # noqa: E402  (supplied file, used unmodified)

RAW, POLICY_DIR, OUT = ROOT / "data" / "raw", ROOT / "data" / "policies", ROOT / "outputs"
DB_PATH = ROOT / "data" / "tataplay.db"
OUT.mkdir(parents=True, exist_ok=True)

log = logging.getLogger("copilot")
logging.basicConfig(level=logging.WARNING, format="[%(levelname)s] %(message)s")

# =============================================================================
# Report helper: everything is printed AND collected into outputs/part_d_report.md
# =============================================================================
_REPORT: list[str] = []


def say(text: str = "") -> None:
    """Print a line and keep it for outputs/part_d_report.md."""
    print(text)
    _REPORT.append(text)


def header(text: str) -> None:
    """Print a section heading (also used as a markdown heading in the report)."""
    print("\n" + "=" * 80 + f"\n{text}\n" + "=" * 80)
    _REPORT.append(f"\n## {text}\n")


def md_table(df: pd.DataFrame) -> str:
    """Render a DataFrame as a markdown table (no extra libraries needed)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(v).replace("\n", " ").replace("|", "/") for v in row) + " |")
    return "\n".join(lines)


def show_table(df: pd.DataFrame) -> None:
    """Say a markdown table."""
    say(md_table(df))
    say()


# =============================================================================
# TASK 1 - Reliable client
# =============================================================================
MODEL = "openai/gpt-4o-mini"
BASE_DELAY = 0.05          # seconds; retry number n waits BASE_DELAY * 2**n
MAX_RETRIES = 3            # retries on HTTP 429 only
STATS = {"rate_limited": 0, "recovered_429": 0, "length_truncations": 0}


class LLMError(RuntimeError):
    """Raised for non-recoverable API errors (400, 401, 404, ...) or when 429 retries run out."""

    def __init__(self, status_code: int, message: str):
        super().__init__(f"LLM API error {status_code}: {message}")
        self.status_code = status_code


def reset_stats() -> None:
    """Zero the client's own counters (rate limits seen / recovered, truncations)."""
    for k in STATS:
        STATS[k] = 0


def _live() -> bool:
    """True when LLM_MODE=live, i.e. the client must call a real hosted endpoint instead of mock_llm."""
    return os.environ.get("LLM_MODE", "").strip().lower() == "live"


def _build_headers() -> dict:
    """Build the Authorization / Content-Type headers. The live key is read from the environment, never from code."""
    if _live():
        key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise LLMError(401, "LLM_MODE=live but no LLM_API_KEY (or OPENROUTER_API_KEY) environment variable is set")
    else:
        key = "mock-key-not-a-secret"        # the offline mock accepts any non-empty bearer text
    return {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}


def _send(url: str, headers: dict, payload: dict):
    """One HTTP call: mock_llm.post by default, requests.post when LLM_MODE=live."""
    if _live():
        import requests                                  # only needed in live mode
        return requests.post(url, headers=headers, json=payload, timeout=60)
    return mock_llm.post(url, headers=headers, json=payload)


def call_llm(messages, temperature: float = 0.0, max_tokens: int = 300, *, url: str | None = None,
             headers: dict | None = None, return_meta: bool = False):
    """Send chat `messages` and return the reply text (or (text, finish_reason) if return_meta=True).

    * Retries ONLY on HTTP 429, at most MAX_RETRIES times, waiting BASE_DELAY * 2**n seconds before retry n (n=0,1,2).
    * Raises LLMError immediately (no retry) for 400, 401, 404 and any other non-200 status.
    * Logs a warning when finish_reason == "length" (the reply was cut at max_tokens).
    * `url` / `headers` can be overridden (used by the 401 / 404 demonstrations).
    """
    if url is None:
        url = os.environ.get("LLM_URL", mock_llm.URL) if _live() else mock_llm.URL
    headers = _build_headers() if headers is None else headers
    model = os.environ.get("LLM_MODEL", MODEL) if _live() else MODEL
    payload = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}

    hits = 0
    for n in range(MAX_RETRIES + 1):
        resp = _send(url, headers, payload)
        code = resp.status_code
        if code == 200:
            choice = resp.json()["choices"][0]
            finish = choice.get("finish_reason", "stop")
            if finish == "length":
                STATS["length_truncations"] += 1
                log.warning("finish_reason='length': the reply was truncated at max_tokens=%s", max_tokens)
            STATS["recovered_429"] += hits
            text = choice["message"]["content"]
            return (text, finish) if return_meta else text
        if code == 429:
            hits += 1
            STATS["rate_limited"] += 1
            if n < MAX_RETRIES:
                time.sleep(BASE_DELAY * 2 ** n)
                continue
            raise LLMError(429, f"still rate limited after {MAX_RETRIES} retries")
        try:
            detail = resp.json().get("error", {}).get("message", "")
        except Exception:                                # pragma: no cover - non-JSON error body
            detail = getattr(resp, "text", "")
        raise LLMError(code, detail)                     # 400 / 401 / 404 / others: do not retry
    raise LLMError(429, "unreachable")                   # pragma: no cover


def task1_client_demos() -> None:
    """Task 1 demonstrations (a)-(d), each preceded by mock_llm.reset()."""
    header("TASK 1 - Reliable chat-API client (llm_client behaviour)")
    simple = [{"role": "user", "content": "Say hello."}]
    rows = []

    mock_llm.reset(); reset_stats()
    try:
        call_llm(simple, headers={"Content-Type": "application/json"})
        c401 = "no error"
    except LLMError as e:
        c401 = e.status_code
    mock_llm.reset()
    try:
        call_llm(simple, url="https://example.com/wrong/endpoint")
        c404 = "no error"
    except LLMError as e:
        c404 = e.status_code
    rows.append(("(a) no Authorization header", c401, "reference 401"))
    rows.append(("(a) wrong URL", c404, "reference 404"))

    mock_llm.reset(); reset_stats()
    _, fin = call_llm(simple, max_tokens=3, return_meta=True)
    rows.append(("(b) max_tokens=3 -> finish_reason", fin, "reference 'length'"))

    mock_llm.reset()
    alone = call_llm([{"role": "user", "content": "What is my name?"}])
    mock_llm.reset()
    hist = call_llm([{"role": "user", "content": "My name is Asha."},
                     {"role": "assistant", "content": "Nice to meet you, Asha."},
                     {"role": "user", "content": "What is my name?"}])
    rows.append(("(c) 'What is my name?' alone", alone, "no memory between calls"))
    rows.append(("(c) same question with earlier turns sent", hist, "history must be re-sent every call"))

    mock_llm.reset(); reset_stats()
    for _ in range(30):
        call_llm(simple)
    rows.append(("(d) 30 simple calls: rate-limited responses recovered", STATS["recovered_429"], "reference 3"))
    rows.append(("(d) total calls made to post()", mock_llm._state["calls"], "reference 33"))
    show_table(pd.DataFrame(rows, columns=["demonstration", "result", "expected"]))
    say("Live mode: set `LLM_MODE=live`, `LLM_API_KEY=<your key>` (and optionally `LLM_URL`, `LLM_MODEL`); the same "
        "`call_llm` then uses `requests.post`. The key is read from the environment only (keep it in a git-ignored `.env`).")
    mock_llm.reset(); reset_stats()


# =============================================================================
# Shared LangChain glue
# =============================================================================
_ROLE = {"system": "system", "human": "user", "ai": "assistant"}


def to_api_messages(lc_messages) -> list[dict]:
    """Convert LangChain messages (.type system/human/ai, .content) into the dict messages call_llm expects."""
    return [{"role": _ROLE[m.type], "content": m.content} for m in lc_messages]


def llm_step(prompt_value) -> str:
    """Plain function used inside `prompt | llm_step | parser`: PromptValue -> API messages -> call_llm -> text."""
    return call_llm(to_api_messages(prompt_value.to_messages()))


# =============================================================================
# TASK 2 - Prompt design and few-shot classification
# =============================================================================
LABELS = ["billing", "signal", "plan_change", "cancellation"]
WEAK_PROMPT = "TICKET CLASSIFIER. Classify the ticket."
STRONG_PROMPT = ("TICKET CLASSIFIER. You are a support-desk assistant for a satellite TV and broadband company. "
                 "Your task is to classify one customer support ticket into exactly one of these four labels: "
                 "billing, signal, plan_change, cancellation. Respond with only the label. "
                 "Do not create new labels and do not add any other words.")


def few_shot_prompt(examples: pd.DataFrame) -> str:
    """Strong prompt + the labelled examples in the exact 'Ticket: <text>\\nLabel: <label>' form the mock reads."""
    blocks = [f"Ticket: {r.text}\nLabel: {r.label}" for r in examples.itertuples()]
    return STRONG_PROMPT + "\n\nExamples:\n" + "\n\n".join(blocks)


def run_classifier(system_prompt: str, tickets: pd.DataFrame) -> tuple[list[str], int]:
    """Classify every ticket with `prompt | llm_step | StrOutputParser()`; returns (outputs, recovered 429 count)."""
    prompt = ChatPromptTemplate.from_messages([("system", "{system_prompt}"), ("human", "{ticket}")])
    chain = prompt | llm_step | StrOutputParser()
    mock_llm.reset(); reset_stats()
    outs = [chain.invoke({"system_prompt": system_prompt, "ticket": t}).strip() for t in tickets["text"]]
    return outs, STATS["recovered_429"]


def task2_classification() -> None:
    """Weak vs zero-shot vs few-shot prompts on the 146 readable tickets; writes outputs/ticket_classification.csv."""
    header("TASK 2 - Prompt design and few-shot classification")
    tk = pd.read_csv(RAW / "tickets.csv")
    tk = tk[tk["text"].str.strip() != "..."].reset_index(drop=True)
    ex = pd.read_csv(RAW / "few_shot_examples.csv")
    say(f"Readable tickets: {len(tk)}; few-shot examples: {len(ex)}")

    res, rows = {}, []
    for name, sp in [("weak", WEAK_PROMPT), ("zero-shot", STRONG_PROMPT), ("few-shot", few_shot_prompt(ex))]:
        outs, rec = run_classifier(sp, tk)
        res[name] = outs
        valid = sum(o in LABELS for o in outs)
        correct = sum(o == t for o, t in zip(outs, tk["true_category"]))
        rows.append((name, f"{valid} of {len(tk)}", f"{correct} ({100 * correct / len(tk):.2f}%)", rec))
    show_table(pd.DataFrame(rows, columns=["prompt", "valid labels", "correct", "rate limits recovered"]))
    say("Reference: weak 0/146 valid; zero-shot 146 valid, 123 correct (84.25%); few-shot 146 valid, 142 correct (97.26%); "
        "18 recovered rate limits per run.")
    say("Weak-prompt example output: " + repr(res["weak"][0]))

    out = pd.DataFrame({"ticket_id": tk["ticket_id"], "true_category": tk["true_category"],
                        "zero_shot": res["zero-shot"], "few_shot": res["few-shot"]})
    out.to_csv(OUT / "ticket_classification.csv", index=False)
    wrong = tk.assign(few_shot=res["few-shot"]).query("few_shot != true_category")
    say(f"\nTickets the few-shot prompt still gets wrong ({len(wrong)}):\n")
    show_table(wrong[["ticket_id", "text", "true_category", "few_shot"]])
    say("What they have in common: each ticket mentions two intents (for example a cancel request plus a signal complaint), "
        "and the model picks the secondary topic that happens to score higher on keywords.")
    say("Fix: add few-shot examples of mixed tickets labelled by the primary intent and state a rule such as \"label by what "
        "the customer wants us to DO\"; or let the model return a primary and a secondary label and route on the primary.")
    say("Chain-of-thought is worth its extra token cost when the answer needs multi-step reasoning (arithmetic, policy "
        "rules combined with account facts, ambiguous multi-intent tickets). Here the task is a single-label lookup that the "
        "few-shot prompt already solves at 97%, so extra reasoning tokens would add cost and latency for almost no gain.")
    say(f"\nWrote {OUT / 'ticket_classification.csv'} ({len(out)} rows)")


# =============================================================================
# TASK 3 - Validated structured extraction with retry and graceful failure
# =============================================================================
class TicketRecord(BaseModel):
    """Structured record extracted from one support ticket."""
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def pydantic_demo() -> None:
    """Show type coercion and the two ValidationErrors with the field and error type each one reports."""
    rows = []
    r = TicketRecord(subscriber_id=None, category="billing", urgency="3", wants_refund=False)
    rows.append(('urgency="3" (string)', f"accepted, converted to {r.urgency!r} ({type(r.urgency).__name__})", "-", "-"))
    for label, kw in [("urgency=9", dict(category="billing", urgency=9, wants_refund=False)),
                      ('category="refund"', dict(category="refund", urgency=3, wants_refund=False))]:
        try:
            TicketRecord(**kw)
            rows.append((label, "accepted (unexpected)", "-", "-"))
        except ValidationError as e:
            err = e.errors()[0]
            rows.append((label, "ValidationError", ".".join(map(str, err["loc"])), err["type"]))
    show_table(pd.DataFrame(rows, columns=["input", "outcome", "field", "error type"]))


def retry_parse(base_messages: list[dict], parse_fn, first_reply: str, first_error: str, max_retries: int = 2):
    """Self-correcting loop shared by tasks 3 and 5.

    Each retry appends the bad reply as an assistant message plus a user message starting with 'VALIDATION ERROR:' and the
    error text, calls the model again, and tries `parse_fn(reply)`. Returns (object_or_None, attempts_used, last_error).
    """
    msgs, reply, err = list(base_messages), first_reply, first_error
    for k in range(1, max_retries + 1):
        msgs = msgs + [{"role": "assistant", "content": reply},
                       {"role": "user", "content": f"VALIDATION ERROR: {err}"}]
        reply = call_llm(msgs)
        try:
            return parse_fn(reply), 1 + k, ""
        except (OutputParserException, ValidationError, ValueError) as e:
            err = str(e)
    return None, 1 + max_retries, err


def classify_first_failure(reply: str, ticket: str) -> str:
    """Name the kind of first-attempt failure: unreadable ticket, chatty/non-JSON reply, urgency out of range, bad category."""
    if ticket.strip() in ("", "..."):
        return "not valid JSON - unreadable ticket"
    try:
        obj = json.loads(reply)
    except json.JSONDecodeError:
        return "not valid JSON - wrapped in chatty prose"
    if not isinstance(obj.get("urgency"), int) or not 1 <= obj["urgency"] <= 5:
        return "valid JSON, schema broken - urgency outside 1-5"
    return "valid JSON, schema broken - category outside the list"


def task3_extraction() -> None:
    """Process all 150 tickets with parser-validated extraction, retry and manual_review; writes ticket_extractions.jsonl."""
    header("TASK 3 - Validated structured extraction with retry and graceful failure")
    say("Pydantic behaviour on three hand-made inputs:\n")
    pydantic_demo()

    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "TICKET EXTRACTOR. You extract a structured record from one customer support ticket of a TV and "
                   "broadband company. Reply with one JSON object only and no other text. Use null for subscriber_id "
                   "when the ticket does not state one.\n{format_instructions}"),
        ("human", "{ticket}")]).partial(format_instructions=parser.get_format_instructions())
    holder = {"reply": ""}

    def extract_step(prompt_value) -> str:
        """Call the model and remember the raw reply so a failed parse can be sent back for correction."""
        holder["reply"] = call_llm(to_api_messages(prompt_value.to_messages()))
        return holder["reply"]

    chain = prompt | extract_step | parser
    tk = pd.read_csv(RAW / "tickets.csv")
    mock_llm.reset(); reset_stats()

    records, first_fail = [], []
    for row in tk.itertuples():
        text = str(row.text)
        rec, attempts, status = None, 1, "valid"
        try:
            rec = chain.invoke({"ticket": text})
        except (OutputParserException, ValidationError) as e:
            first_fail.append(classify_first_failure(holder["reply"], text))
            base = to_api_messages(prompt.invoke({"ticket": text}).to_messages())
            rec, attempts, _ = retry_parse(base, parser.parse, holder["reply"], str(e))
            status = "valid_after_retry" if rec is not None else "manual_review"
        records.append({"ticket_id": row.ticket_id, "status": status, "attempts": attempts,
                        "record": json.loads(rec.model_dump_json()) if rec is not None else None})

    with open(OUT / "ticket_extractions.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    st = pd.Series([r["status"] for r in records]).value_counts()
    valid = [r["record"] for r in records if r["record"] is not None]
    show_table(pd.DataFrame({"outcome": ["valid on first attempt", "valid after one retry", "manual_review"],
                             "tickets": [int(st.get("valid", 0)), int(st.get("valid_after_retry", 0)),
                                         int(st.get("manual_review", 0))]}))
    say(f"First-attempt failures: {len(first_fail)} in total\n")
    fk = pd.Series(first_fail).value_counts().rename_axis("kind of first-attempt failure").reset_index(name="count")
    show_table(fk)
    show_table(pd.DataFrame({"measure": ["rate-limited responses recovered", "valid records", "wants_refund true",
                                         "null subscriber_id"],
                             "value": [STATS["recovered_429"], len(valid), sum(v["wants_refund"] for v in valid),
                                       sum(v["subscriber_id"] is None for v in valid)]}))
    say("Reference: 118 valid first time, 28 after one retry, 4 manual_review; 32 first-attempt failures (16 not valid JSON: "
        "12 chatty + 4 unreadable; 16 schema breaks: 6 urgency 7, 10 category outside list); 23 rate limits recovered; "
        "31 wants_refund true; 75 null subscriber_id.")
    say("In production a manual_review ticket must never be dropped or guessed: it is put in a human review queue (with the "
        "raw text, the bad replies and the validation errors), the customer still gets an acknowledgement, the support "
        "desk handles it by hand, and the share of manual_review tickets is monitored as a quality signal for the prompt.")
    say(f"\nWrote {OUT / 'ticket_extractions.jsonl'} ({len(records)} lines)")


# =============================================================================
# TASK 4 - Retrieval-augmented policy assistant
# =============================================================================
FALLBACK = "I don't have enough information to answer that."
GROUNDED_SYSTEM = ("POLICY ASSISTANT. Answer the customer's question using only the context below. If the context does not "
                   "contain the answer, say that you do not have enough information.")
UNGROUNDED_SYSTEM = "POLICY ASSISTANT. Answer the question."


def chunk_text(text: str, size: int = 400, overlap: int = 60) -> list[str]:
    """Split text into overlapping character chunks.

    Chunks start at 0, size-overlap, 2*(size-overlap), ...; each is text[start:start+size]; a start position is used only
    while start + overlap < len(text), so no chunk consists only of text already covered by the previous chunk.
    """
    step, chunks, start = size - overlap, [], 0
    while start == 0 or start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += step
    return chunks


def _words(text: str) -> list[str]:
    """Lower-case alphabetic words (same tokenisation the keyword baseline must use)."""
    return re.findall(r"[a-z]+", text.lower())


def _make_embedding_function():
    """Pick the embedding function: SentenceTransformer, else Chroma's ONNXMiniLM_L6_V2 (same model, no PyTorch).

    Returns (embedding_function, human_readable_name). EMBEDDER=offline-test gives a crude hashing embedder for dry runs.
    """
    from chromadb.utils import embedding_functions as ef
    mode = os.environ.get("EMBEDDER", "auto").lower()
    if mode == "offline-test":
        from chromadb import Documents, EmbeddingFunction, Embeddings

        class HashEmbedding(EmbeddingFunction[Documents]):
            """DRY-RUN ONLY: hashed bag-of-stems vectors. Not the all-MiniLM-L6-v2 model."""

            def __init__(self) -> None:
                pass

            def __call__(self, input: Documents) -> Embeddings:
                import zlib
                out = []
                for d in input:
                    v = np.zeros(256)
                    for w in _words(d):
                        if w not in mock_llm.STOP:
                            v[zlib.crc32(w[:5].encode()) % 256] += 1.0
                    n = np.linalg.norm(v)
                    out.append((v / n if n else v).astype(np.float32))
                return out

            @staticmethod
            def name() -> str:
                return "offline-test-hash"

            def get_config(self) -> dict:
                return {}

            @staticmethod
            def build_from_config(config: dict):
                return HashEmbedding()

        print("\n!!! WARNING: EMBEDDER=offline-test -> numbers will NOT match the brief's references. Dry run only. !!!\n")
        return HashEmbedding(), "offline-test hashing embedder (NOT all-MiniLM-L6-v2)"
    if mode in ("auto", "st"):
        try:
            return ef.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2"), \
                "SentenceTransformerEmbeddingFunction(all-MiniLM-L6-v2)"
        except Exception as e:                           # missing torch / sentence-transformers / no internet
            if mode == "st":
                raise
            print(f"[info] SentenceTransformer unavailable ({type(e).__name__}); trying Chroma's ONNXMiniLM_L6_V2")
    try:
        return ef.ONNXMiniLM_L6_V2(), "Chroma ONNXMiniLM_L6_V2 (all-MiniLM-L6-v2 without PyTorch)"
    except Exception as e:
        raise RuntimeError("No embedding model available. Install sentence-transformers (PyTorch >= 2.6) or use an "
                           "internet connection once so Chroma can download ONNXMiniLM_L6_V2. "
                           f"Underlying error: {e}") from e


class PolicyStore:
    """In-memory Chroma collection (cosine distance) over the chunked policy files, with retrieve() and answer()."""

    _client = None

    def __init__(self, embedding_function, size: int = 400, overlap: int = 60, threshold: float | None = None):
        """Chunk the five policy files, embed them and store them with ids and {source, chunk} metadata."""
        import chromadb
        if PolicyStore._client is None:
            PolicyStore._client = chromadb.Client()
        self.size, self.overlap, self.threshold = size, overlap, threshold
        name = f"policies_{size}_{overlap}"
        try:
            PolicyStore._client.delete_collection(name)
        except Exception:
            pass
        try:                                              # cosine distance set explicitly (Chroma's default can differ)
            self.col = PolicyStore._client.create_collection(
                name, embedding_function=embedding_function, configuration={"hnsw": {"space": "cosine"}})
        except Exception:
            self.col = PolicyStore._client.create_collection(
                name, embedding_function=embedding_function, metadata={"hnsw:space": "cosine"})
        ids, docs, metas, self.per_file = [], [], [], {}
        for p in sorted(POLICY_DIR.glob("*.txt")):
            chunks = chunk_text(p.read_text(encoding="utf-8"), size, overlap)
            self.per_file[p.name] = len(chunks)
            for i, c in enumerate(chunks):
                ids.append(f"{p.name}::{i}"); docs.append(c); metas.append({"source": p.name, "chunk": i})
        self.col.add(ids=ids, documents=docs, metadatas=metas)
        self.n_chunks = len(ids)

    def retrieve(self, query: str, k: int = 3) -> list[dict]:
        """Return the k nearest chunks as dicts with source, similarity (= 1 - cosine distance) and text."""
        r = self.col.query(query_texts=[query], n_results=k)
        return [{"source": m["source"], "similarity": 1.0 - d, "text": t}
                for m, d, t in zip(r["metadatas"][0], r["distances"][0], r["documents"][0])]

    @staticmethod
    def context_block(hits: list[dict]) -> str:
        """Format chunks as '[file.txt]' on its own line, then the text, separated by blank lines."""
        return "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)

    def answer(self, question: str, grounded: bool = True, use_threshold: bool = True) -> dict:
        """Answer a policy question. Grounded: reject below the similarity threshold (no model call), else answer from
        the context only. Ungrounded: the weak prompt, no threshold."""
        hits = self.retrieve(question, 3)
        best = hits[0]["similarity"]
        if grounded and use_threshold and self.threshold is not None and best < self.threshold:
            return {"answer": FALLBACK, "sources": [h["source"] for h in hits], "similarity": best, "model_called": False}
        user = f"CONTEXT:\n{self.context_block(hits)}\nQUESTION:\n{question}"
        sys_msg = GROUNDED_SYSTEM if grounded else UNGROUNDED_SYSTEM
        text = call_llm([{"role": "system", "content": sys_msg}, {"role": "user", "content": user}])
        return {"answer": text, "sources": [h["source"] for h in hits], "similarity": best, "model_called": True}


def _norm(s: str) -> str:
    """Collapse all whitespace (stray line breaks from chunk boundaries) and lower-case, for fact matching."""
    return " ".join(str(s).split()).lower()


def keyword_baseline(question: str) -> str:
    """Pick the policy file sharing the most non-stop-words with the question (ties -> alphabetically first file)."""
    q = set(_words(question)) - mock_llm.STOP
    best, best_n = None, -1
    for p in sorted(POLICY_DIR.glob("*.txt")):
        n = len(q & (set(_words(p.read_text(encoding="utf-8"))) - mock_llm.STOP))
        if n > best_n:
            best, best_n = p.name, n
    return best


def task4_rag(ef_obj, ef_name: str) -> PolicyStore:
    """Chunk, embed, evaluate retrieval, calibrate the rejection threshold, compare grounded/ungrounded, chunk-size test."""
    header("TASK 4 - Retrieval-augmented policy assistant")
    say(f"Embedding function used: **{ef_name}**\n")
    ev = pd.read_csv(RAW / "policy_eval.csv", keep_default_na=False)
    answerable = ev["expected_file"] != ""

    # (a)+(b) chunk and store
    store = PolicyStore(ef_obj, 400, 60)
    say(f"(a) chunk_text(size=400, overlap=60): {store.n_chunks} chunks (reference 13)\n")
    show_table(pd.DataFrame({"policy file": list(store.per_file), "chunks": list(store.per_file.values())}))
    say("Reference: cancellation 2, plan change 3, recharge and refund 3, retention offers 3, technical support 2.")

    # (c) retrieval evaluation
    rows = []
    for r in ev.itertuples():
        hits = store.retrieve(r.question, 3)
        rows.append({"question": r.question, "expected_file": r.expected_file, "top1": hits[0]["source"],
                     "sim": hits[0]["similarity"], "hit3": r.expected_file in [h["source"] for h in hits],
                     "kw": keyword_baseline(r.question)})
    d = pd.DataFrame(rows)
    a, u = d[answerable.values], d[~answerable.values]
    top1_ok, top3_ok = int((a.top1 == a.expected_file).sum()), int(a.hit3.sum())
    kw_ok = int((a.kw == a.expected_file).sum())
    say("\n(c) Retrieval evaluation (answerable = 12 questions)\n")
    show_table(pd.DataFrame({
        "measure": ["correct file in top 3", "correct file at top 1", "answerable top-1 similarity (min / mean / max)",
                    "unanswerable top-1 similarities", "keyword baseline top-1 correct"],
        "result": [f"{top3_ok} of 12", f"{top1_ok} of 12",
                   f"{a.sim.min():.3f} / {a.sim.mean():.3f} / {a.sim.max():.3f}",
                   ", ".join(f"{x:.3f}" for x in u.sim), f"{kw_ok} of 12"],
        "reference": ["12 of 12", "12 of 12", "0.334 to 0.637 (mean ~0.51)", "0.069, -0.047, 0.295, 0.304", "9 of 12"]}))
    near = u.sort_values("sim", ascending=False).iloc[0]
    say("Why meaning-based search beats keyword matching: the questions are phrased differently from the policies "
        "('top-up money' vs 'recharge', 'cheaper pack' vs 'downgrade', 'long-term subscriber likely to leave' vs 'tenure ... "
        "High risk'), so shared words are few or generic, while embeddings place paraphrases close together.")
    say(f"The unanswerable question closest to being mistaken for an answerable one is \"{near.question}\" "
        f"(top-1 similarity {near.sim:.3f}, nearest file {near.top1}): it shares topical vocabulary (offers/discounts, app, "
        "service) with a real policy, so it lands near a genuine policy chunk even though no policy answers it.")

    # (d) calibrate + ground
    lo, hi = float(a.sim.min()), float(u.sim.max())
    thr = round((lo + hi) / 2, 3)
    store.threshold = thr
    say(f"\n(d) Rejection threshold = midpoint of lowest answerable ({lo:.3f}) and highest unanswerable ({hi:.3f}) = **{thr}**.")
    say(f"Margin: the gap between the two ranges is only {lo - hi:.3f} wide (about {(lo - hi) / 2:.3f} either side of the "
        "threshold), so a different embedding build could flip a borderline question; any flip is reported below, not hidden.")
    out_rows, g_ok, fb_ok, flips = [], 0, 0, []
    mock_llm.reset(); reset_stats()
    for r in ev.itertuples():
        g = store.answer(r.question, grounded=True)
        ug = store.answer(r.question, grounded=False)
        has_fact = bool(r.expected_fact) and _norm(r.expected_fact) in _norm(g["answer"])
        if r.expected_file:
            g_ok += has_fact
            if not has_fact:
                flips.append(r.question)
        else:
            fb_ok += g["answer"] == FALLBACK
            if g["answer"] != FALLBACK:
                flips.append(r.question)
        h = d[d.question == r.question].iloc[0]
        out_rows.append({"question": r.question, "expected_file": r.expected_file, "top1_source": h.top1,
                         "top1_similarity": round(h.sim, 4), "hit_at_3": bool(h.hit3) if r.expected_file else "",
                         "grounded_answer": " ".join(g["answer"].split()), "ungrounded_answer": " ".join(ug["answer"].split())})
    pd.DataFrame(out_rows).to_csv(OUT / "rag_eval.csv", index=False)
    uniq = len({o["ungrounded_answer"] for o in out_rows})
    show_table(pd.DataFrame({
        "measure": ["grounded answers containing the expected fact (12 answerable)",
                    "unanswerable questions given the exact fallback sentence (4)",
                    "distinct ungrounded answers across 16 questions"],
        "result": [f"{g_ok} of 12", f"{fb_ok} of 4", uniq],
        "reference": ["12 of 12", "4 of 4", "1 (same invented answer every time)"]}))
    if flips:
        say("**Questions that did not behave as the reference expects (reported, not hidden):**\n")
        for q in flips:
            say(f"- {q}")
    say("Ungrounded example (confident invention): " + repr(out_rows[0]["ungrounded_answer"]))
    say(f"\nWrote {OUT / 'rag_eval.csv'} ({len(out_rows)} rows)")

    # (e) chunk size
    small = PolicyStore(ef_obj, 200, 30, threshold=thr)
    facts_in_top3, ans_ok, ans_ok_nothr = 0, 0, 0
    mock_llm.reset()
    for r in ev[answerable].itertuples():
        top3 = " ".join(_norm(h["text"]) for h in small.retrieve(r.question, 3))
        facts_in_top3 += _norm(r.expected_fact) in top3
        ans_ok += _norm(r.expected_fact) in _norm(small.answer(r.question)["answer"])
        ans_ok_nothr += _norm(r.expected_fact) in _norm(small.answer(r.question, use_threshold=False)["answer"])
    say("\n(e) Chunk size matters (answerable questions only)\n")
    show_table(pd.DataFrame({
        "setting": ["size=400, overlap=60", "size=200, overlap=30"],
        "chunks": [store.n_chunks, small.n_chunks],
        "expected fact in top-3 chunks": ["12 of 12 (reference)", f"{facts_in_top3} of 12 (reference 11)"],
        "grounded answers with fact": [f"{g_ok} of 12", f"{ans_ok} of 12 with threshold / {ans_ok_nothr} of 12 without "
                                                       "(reference 8)"]}))
    say("Smaller chunks lost information because a policy sentence or the figure that answers a question is often cut across "
        "a chunk boundary (an overlap of only 30 characters cannot hold a whole sentence), so the retrieved chunks contain "
        "half-facts. The mock (like a real model) answers only from the retrieved text, so a missing half means a missing or "
        "wrong answer.")
    return store


# =============================================================================
# TASK 5 - The Retention Copilot
# =============================================================================
SNAPSHOT = "2026-03-31"
NUMERIC = ["tenure_months", "age", "add_on_count", "monthly_recharge_inr", "hours_watched_per_week", "hd_hours_per_week",
           "sports_hours_per_week", "channels_watched", "support_calls_90d", "n_success_6m", "n_failed_6m", "recency_days"]
CATEGORICAL = ["city", "plan_id", "payment_mode", "auto_renew"]
FEATURE_SQL = """
SELECT s.subscriber_id, s.city, s.plan_id, s.tenure_months, s.age, s.payment_mode, s.auto_renew, s.add_on_count,
       s.monthly_recharge_inr, s.hours_watched_per_week, s.hd_hours_per_week, s.sports_hours_per_week,
       s.channels_watched, s.support_calls_90d,
       COALESCE(SUM(CASE WHEN r.status = 'success' THEN 1 ELSE 0 END), 0) AS n_success_6m,
       COALESCE(SUM(CASE WHEN r.status = 'failed'  THEN 1 ELSE 0 END), 0) AS n_failed_6m,
       MAX(CASE WHEN r.status = 'success' THEN date(r.recharge_date) END)  AS last_success
FROM subscribers s
LEFT JOIN recharges r ON r.subscriber_id = s.subscriber_id AND date(r.recharge_date) <= date(?)
WHERE s.subscriber_id = ?
GROUP BY s.subscriber_id
"""


def build_feature_row(con: sqlite3.Connection, subscriber_id: str) -> pd.DataFrame:
    """Build one subscriber's full Part B feature row from SQLite as of 2026-03-31.

    n_success_6m / n_failed_6m / recency_days are computed from recharges (SQL NULL sums count as 0; recency is missing
    when there is no successful recharge). Python None values are converted to NaN so the pipeline's imputers treat them as
    missing, exactly as in Part B.
    """
    cur = con.execute(FEATURE_SQL, (SNAPSHOT, subscriber_id))
    rows, cols = cur.fetchall(), [c[0] for c in cur.description]
    if not rows:
        raise KeyError(f"{subscriber_id} not found in {DB_PATH.name}")
    df = pd.DataFrame(rows, columns=cols).replace({None: np.nan})
    last = pd.to_datetime(df.pop("last_success"), errors="coerce")
    df["recency_days"] = (pd.Timestamp(SNAPSHOT) - last).dt.days
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    for c in CATEGORICAL:
        df[c] = df[c].astype(object).where(df[c].notna(), np.nan)
    return df


class RetentionBrief(BaseModel):
    """Validated retention brief returned by the model."""
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def risk_band(p: float) -> str:
    """High if p >= 0.40, Medium if p >= 0.20, otherwise Low."""
    return "High" if p >= 0.40 else ("Medium" if p >= 0.20 else "Low")


def expected_action(band: str, n_failed: int, tenure: int) -> tuple[str, str]:
    """The rule verifiable from the policy text -> (rule label, required wording in the action)."""
    if band == "High" and n_failed >= 3:
        return "High, >=3 failed recharges", "auto-renew setup call"
    if band == "High" and tenure >= 12:
        return "High, tenure >= 12 months", "loyalty discount of 15 percent"
    if band == "High":
        return "High, tenure < 12 months", "free add-on pack for 2 months"
    return "Medium / Low", "No retention offer applies"


RETENTION_SYSTEM = ("RETENTION BRIEF. You are an assistant for the retention desk of a TV and broadband company. Reply with "
                    "one JSON object only, with the keys subscriber_id, risk_band, recommended_action and policy_source. "
                    "Use only the policy context provided and do not invent offers.")


def build_brief(subscriber_id: str, store: PolicyStore, con: sqlite3.Connection, model, probs: dict, segs: dict) -> dict:
    """Build one validated retention brief (steps i-vi of the task) and return a JSON-serialisable result dict."""
    feat = build_feature_row(con, subscriber_id)                                   # (i) SQL + features
    tenure, n_failed = int(feat.at[0, "tenure_months"]), int(feat.at[0, "n_failed_6m"])
    X = feat[list(getattr(model, "feature_names_in_", NUMERIC + CATEGORICAL))]
    rescored = float(model.predict_proba(X)[0, 1])                                  # (ii) re-score with saved model
    p_file = float(probs[subscriber_id])
    assert abs(p_file - rescored) <= 1e-4, f"{subscriber_id}: file prob {p_file:.6f} != re-scored {rescored:.6f}"
    band = risk_band(p_file)
    segment = segs[subscriber_id]                                                   # (iii) segment
    query = (f"retention offer for a {band} risk subscriber with {tenure} months tenure and "
             f"{n_failed} failed recharges")
    facts = (f"FACTS:\nsubscriber_id: {subscriber_id}\nrisk_band: {band}\ntenure_months: {tenure}\n"
             f"failed_recharges_6m: {n_failed}\nsegment: {segment}\n\n")
    policy_files = {p.name for p in POLICY_DIR.glob("*.txt")}
    parser = PydanticOutputParser(pydantic_object=RetentionBrief)
    _, required = expected_action(band, n_failed, tenure)

    def parse_and_check(reply: str) -> RetentionBrief:
        """Pydantic validation plus the task's own consistency checks."""
        b = parser.parse(reply)
        if b.subscriber_id != subscriber_id:
            raise ValueError(f"subscriber_id must be {subscriber_id}, got {b.subscriber_id}")
        if b.risk_band != band:
            raise ValueError(f"risk_band must be {band}, got {b.risk_band}")
        if b.policy_source not in policy_files:
            raise ValueError(f"policy_source must be one of {sorted(policy_files)}, got {b.policy_source}")
        return b

    result = None
    for k in (3, 6):                         # (iv) top-3 chunks; widen to 6 only if the needed policy sentence was missed
        hits = store.retrieve(query, k)
        user = facts + "POLICY CONTEXT:\n" + store.context_block(hits)              # (v) model call
        base = [{"role": "system", "content": RETENTION_SYSTEM}, {"role": "user", "content": user}]
        reply = call_llm(base)
        try:
            brief, attempts, err = parse_and_check(reply), 1, ""
        except (OutputParserException, ValidationError, ValueError) as e:           # (vi) parse-and-retry
            brief, attempts, err = retry_parse(base, parse_and_check, reply, str(e))
        ok = brief is not None and required.lower() in brief.recommended_action.lower() \
            and brief.policy_source == "retention_offers_policy.txt"
        result = (brief, attempts, err, [h["source"] for h in hits], k, ok)
        if ok:
            break
    brief, attempts, err, sources, k, ok = result
    rule, _ = expected_action(band, n_failed, tenure)
    return {"subscriber_id": subscriber_id,
            "facts": {"churn_probability": round(p_file, 6), "rescored_probability": round(rescored, 6),
                      "risk_band": band, "tenure_months": tenure, "failed_recharges_6m": n_failed, "segment": segment},
            "retrieval": {"query": query, "k": k, "sources": sources},
            "status": "valid" if ok else "invalid", "attempts": attempts, "rule": rule,
            "brief": json.loads(brief.model_dump_json()) if brief is not None else None, "error": err}


def task5_copilot(store: PolicyStore) -> None:
    """Run build_brief for the 15 priority subscribers and write outputs/retention_briefs.jsonl plus the README tables."""
    header("TASK 5 - The Retention Copilot")
    prio = pd.read_csv(OUT / "retention_priority.csv")
    probs = dict(zip(prio["subscriber_id"], prio["churn_probability"]))
    segs = pd.read_csv(OUT / "segments.csv").set_index("subscriber_id")["segment_name"].to_dict()
    model = joblib.load(OUT / "churn_model.joblib")
    con = sqlite3.connect(DB_PATH)
    mock_llm.reset(); reset_stats()
    results = [build_brief(sid, store, con, model, probs, segs) for sid in prio["subscriber_id"]]
    con.close()

    with open(OUT / "retention_briefs.jsonl", "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    n_valid = sum(r["status"] == "valid" for r in results)
    say(f"Briefs valid and consistent (Pydantic + checks + policy rule): **{n_valid} of {len(results)}**")
    say(f"Probability check: file probability equals re-score by the saved model (|diff| <= 1e-4) for all {len(results)}.")
    say(f"Rate-limited responses recovered: {STATS['recovered_429']}\n")
    say("Count per risk band:\n")
    show_table(pd.Series([r["facts"]["risk_band"] for r in results]).value_counts()
               .rename_axis("risk_band").reset_index(name="briefs"))
    say("Count per distinct recommended action:\n")
    show_table(pd.Series([(r["brief"] or {}).get("recommended_action", "-") for r in results]).value_counts()
               .rename_axis("recommended_action").reset_index(name="briefs"))
    say("Rule verifiable from the policy text vs what the Copilot returned:\n")
    rows = []
    for rule in ["High, >=3 failed recharges", "High, tenure >= 12 months", "High, tenure < 12 months", "Medium / Low"]:
        sub = [r for r in results if r["rule"] == rule]
        want = {"High, >=3 failed recharges": "auto-renew setup call and 7 day grace extension",
                "High, tenure >= 12 months": "loyalty discount of 15 percent",
                "High, tenure < 12 months": "free add-on pack for 2 months",
                "Medium / Low": "no retention offer"}[rule]
        rows.append((rule, want, len(sub), sum(r["status"] == "valid" for r in sub),
                     sum((r["brief"] or {}).get("policy_source") == "retention_offers_policy.txt" for r in sub)))
    show_table(pd.DataFrame(rows, columns=["rule", "policy offer", "subscribers", "followed the rule",
                                           "source = retention_offers_policy.txt"]))
    show_table(pd.DataFrame([{"subscriber_id": r["subscriber_id"], "p": f"{r['facts']['churn_probability']:.3f}",
                              "band": r["facts"]["risk_band"], "tenure": r["facts"]["tenure_months"],
                              "failed_6m": r["facts"]["failed_recharges_6m"], "segment": r["facts"]["segment"],
                              "action": (r["brief"] or {}).get("recommended_action", "-")} for r in results]))
    say("Reference with the reference random forest: 13 High + 2 Medium; 4 setup call, 4 discount, 5 free add-on, 2 no offer "
        "(TP01015 sits at ~0.40, so it can flip on another build). Your counts must agree with YOUR probabilities and the rule.")
    say("Note: this priority list is built from test-set subscribers whose outcome is already known, so it illustrates the "
        "method and is not a forward-looking evaluation.")
    say(f"\nWrote {OUT / 'retention_briefs.jsonl'} ({len(results)} lines)")
    if n_valid != len(results):
        say(f"**WARNING: {len(results) - n_valid} brief(s) are invalid - inspect retention_briefs.jsonl ('error' field).**")


def limitations() -> None:
    """Suggested text for the README's Limitations and Next Steps section."""
    header("Suggested README text: Limitations and Next Steps")
    for t in [
        "All data is synthetic and fictional; patterns (for example how strongly support calls drive churn) are produced by a "
        "generator script and will not match real subscribers.",
        "Everything uses a single observation window (Oct 2025 - Mar 2026) and a single churn month (April 2026); there is no "
        "check that the model, segments or thresholds are stable across time.",
        "The language model is a deterministic offline mock that follows prompt rules by keyword. Accuracy, validity and retry "
        "numbers measure our prompt and validation design, not the behaviour of a real hosted model.",
        "The retention priority list is built from test-set subscribers whose outcome is already known, so it illustrates the "
        "method and is not a forward-looking evaluation.",
        "The retrieval rejection threshold has a thin margin: the window between the lowest answerable and highest unanswerable "
        "top-1 similarity is only about 0.03, so another embedding build could flip a borderline question.",
        "Only five short policy documents and 16 evaluation questions are used; retrieval quality on a real policy corpus, "
        "with long documents and tables, is untested.",
        "Next steps: calibrate the churn probabilities, validate on a later month (time-based split), test a real hosted model "
        "through LLM_MODE=live, add a reranker and a larger evaluation set, and monitor the manual_review rate in production."]:
        say(f"- {t}")


# =============================================================================
# main
# =============================================================================
def check_inputs() -> None:
    """Fail early with a clear message if a file from an earlier Part is missing."""
    need = [RAW / "tickets.csv", RAW / "few_shot_examples.csv", RAW / "policy_eval.csv", DB_PATH,
            OUT / "churn_model.joblib", OUT / "segments.csv", OUT / "retention_priority.csv", ROOT / "mock_llm.py"]
    missing = [str(p.relative_to(ROOT)) for p in need if not p.exists()]
    if not list(POLICY_DIR.glob("*.txt")):
        missing.append("data/policies/*.txt")
    if missing:
        raise SystemExit("Missing input files (run generate_data.py and Parts A-C first):\n  " + "\n  ".join(missing))


def main() -> None:
    """Run Part D end to end and write outputs/part_d_report.md."""
    check_inputs()
    task1_client_demos()
    task2_classification()
    task3_extraction()
    ef_obj, ef_name = _make_embedding_function()
    store = task4_rag(ef_obj, ef_name)
    store = PolicyStore(ef_obj, 400, 60, threshold=store.threshold)   # fresh 400/60 store for the Copilot
    task5_copilot(store)
    limitations()
    (OUT / "part_d_report.md").write_text("# Part D results (paste into README)\n" + "\n".join(_REPORT) + "\n", encoding="utf-8")
    print(f"\nDone. Report: {OUT / 'part_d_report.md'}")


if __name__ == "__main__":
    main()