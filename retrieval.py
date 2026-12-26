from contextlib import closing
import hashlib
import io
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile, BadZipFile

import sqlite_vec
from docx import Document
from docx.table import Table
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from tokenizers import Tokenizer

from guardrails import checked_text, document_sections
from models import ENCODER, artifact
from storage import sqlite3


def pages(name, data):
    suffix = Path(name).suffix.lower()
    if suffix not in {".md", ".txt", ".pdf", ".docx"} or not 0 < len(data) <= 8 * 1024**2:
        raise ValueError("Choose a nonempty PDF, DOCX, TXT or Markdown file up to 8 MB.")
    if suffix == ".pdf":
        try:
            pdf = PdfReader(io.BytesIO(data))
            if pdf.is_encrypted or len(pdf.pages) > 150:
                raise ValueError("Use an unlocked PDF of at most 150 pages.")
            for page, obj in enumerate(pdf.pages, 1):
                yield page, len(pdf.pages), obj.extract_text() or ""
        except PdfReadError as exc:
            raise ValueError("Could not read this PDF. Export it as a new text-based PDF and retry.") from exc
    elif suffix == ".docx":
        try:
            with ZipFile(io.BytesIO(data)) as archive:
                if sum(i.file_size for i in archive.infolist()) > 48 * 1024**2:
                    raise ValueError("This Word file expands beyond 48 MB. Split it or remove large images.")
            blocks = []
            for block in Document(io.BytesIO(data)).iter_inner_content():
                if isinstance(block, Table):
                    blocks.extend(" | ".join(cell.text for cell in row.cells) for row in block.rows)
                else:
                    blocks.append(block.text)
            yield 1, 1, "\n".join(blocks)
        except (BadZipFile, KeyError, RuntimeError) as exc:
            raise ValueError("Save an unlocked copy in Word DOCX format and retry.") from exc
    else:
        encoding = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
        yield 1, 1, data.decode(encoding)


def chunks(text, tokenizer, size=220, overlap=36):
    offsets = tokenizer.encode(text, add_special_tokens=False).offsets
    start = 0
    while start < len(offsets):
        end = min(start + size, len(offsets))
        if end < len(offsets):
            for i in range(end, start + size * 2 // 3, -1):
                boundary = offsets[i-1][1]
                if text[boundary-1] in ".!?" or "\n" in text[boundary:offsets[i][0]]:
                    end = i
                    break
        yield text[offsets[start][0]:offsets[end-1][1]]
        if end == len(offsets):
            break
        start = end - overlap


def ingest(store, name, data, encoder, progress=lambda percent, label: None):
    progress(5, "Checking file")
    digest = hashlib.sha256(data).hexdigest()
    if any(d["digest"] == digest for d in store.documents()):
        raise ValueError("That file is already indexed.")
    # Filenames are displayed as plain text and never sent to the model.
    name = checked_text(name, 180)
    tok = Tokenizer.from_file(artifact(ENCODER, "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    parts = []
    length = embeds = skipped = 0
    progress(10, "Extracting document text")
    for page, total, text in pages(name, data):
        progress(10 + int(25 * page / total), f"Splitting text · section {page} of {total}")
        if not text.strip():
            continue
        length += len(text)
        if length > 500_000:
            raise ValueError("Split the file into smaller documents (500,000 characters each).")
        sections, removed, flagged = document_sections(text)
        embeds += removed
        skipped += flagged
        for section in sections:
            parts.extend((page, c) for c in chunks(section, tok))
        if len(parts) > 800:
            raise ValueError("Split this file into smaller sections (800 chunks each).")
    if not parts:
        if embeds or skipped:
            raise ValueError("No readable text remained after filtering embedded content and "
                             "possible instructions. Try a plain-text export with the source material.")
        raise ValueError("No text found. Run OCR on scanned pages before uploading.")
    def batch(done, total):
        progress(38 + int(54 * done / total), f"Embedding passages · {done} of {total}")

    progress(38, f"Embedding {len(parts)} passages")
    embeddings = encoder.infer([body for _, body in parts], on_batch=batch)
    progress(95, "Saving vectors and keyword index")
    store.index(name, digest, parts, embeddings)
    progress(100, "Ready to search")
    return len(parts), embeds, skipped


def fuse(lists, k=60):
    scores = {}
    for ranking in lists:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0) + 1 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


def sample_id(docs):
    digest = hashlib.sha256(Path("sample.md").read_bytes()).hexdigest()
    return next((d["id"] for d in docs if d["digest"] == digest and d["name"] == "Juniper handbook.md"), None)


def retrieve(store, query, encoder, ranker, mode="Hybrid", count=5, include_sample=False, document_id=None):
    def keyword():
        words = list(dict.fromkeys(re.findall(r"[^\W_]+", query.lower())))[:64]
        if not words:
            return []
        match = " OR ".join(f'"{w}"' for w in words)
        with closing(sqlite3.connect(store.path)) as db:
            return [r[0] for r in db.execute(
                f"SELECT rowid FROM terms WHERE terms MATCH ? {scope} ORDER BY bm25(terms) LIMIT 50",
                (match, *args))]

    def semantic():
        vector = encoder.infer([query])[0]
        with closing(sqlite3.connect(store.path)) as db:
            db.enable_load_extension(True)
            sqlite_vec.load(db)
            db.enable_load_extension(False)
            return [r[0] for r in db.execute(
                f"SELECT rowid FROM vectors WHERE embedding MATCH ? AND k=50 {scope} ORDER BY distance",
                (vector.tobytes(), *args))]

    with store.lock, ThreadPoolExecutor(max_workers=2) as pool:
        docs = store.documents()
        exclude = sample_id(docs) if len(docs) > 1 and not include_sample else None
        scope = "AND rowid IN (SELECT id FROM chunks WHERE doc<>?)" if exclude else ""
        args = (exclude,) if exclude else ()
        if document_id is not None:
            scope = "AND rowid IN (SELECT id FROM chunks WHERE doc=?)"
            args = (document_id,)
        jobs = []
        if mode != "Semantic":
            jobs.append(pool.submit(keyword))
        if mode != "Keyword":
            jobs.append(pool.submit(semantic))
        rankings = [j.result() for j in jobs]
        ids = fuse(rankings)[:50]
        if not ids:
            return []
        placeholders = ",".join("?" for _ in ids)
        records = store.rows(f"""SELECT c.id,c.doc,d.name,c.page,c.body FROM chunks c
                               JOIN documents d ON d.id=c.doc WHERE c.id IN ({placeholders})""", *ids)
    records.sort(key=lambda r: ids.index(r["id"]))
    if ranker:
        scores = ranker.infer([(query, r["body"]) for r in records]).flatten()
        for r, score in zip(records, scores, strict=True):
            r["score"] = round(float(score), 3)
        records.sort(key=lambda r: r["score"], reverse=True)
    if re.search(r"\b(summari[sz]e|summary|overview|main points|key takeaways)\b", query, re.I):
        # Keep the best candidate on each page ahead of overlapping neighbors.
        pages_seen = set()
        primary, remaining = [], []
        for record in records:
            page = record["doc"], record["page"]
            (remaining if page in pages_seen else primary).append(record)
            pages_seen.add(page)
        records = primary + remaining
    seen = set()
    results = []
    for r in records:
        if r["body"] not in seen:
            seen.add(r["body"])
            results.append(r)
        if len(results) == count:
            break
    return results
