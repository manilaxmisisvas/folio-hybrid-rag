import hmac
import html
import json
import logging
import os
import re
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

import streamlit as st
from dotenv import dotenv_values

from controls import chat_row, response_actions, sources
from guardrails import REFUSAL, check, local_note, reply
from models import ENCODER, RANKER, Model
from retrieval import ingest, retrieve, sample_id
from storage import open_workspace, sqlite3

for name, value in dotenv_values(".env").items():
    # Backup settings are read on demand so a newly added key works immediately.
    if value is not None and not name.startswith("GEMINI_BACKUP_"):
        os.environ.setdefault(name, value)
st.set_page_config(page_title="Folio · Document chat", page_icon=":material/layers:",
                   initial_sidebar_state="expanded")
state = st.session_state
st.html(Path("style.css"))
BRAND = """<div class="brand"><span class="mark"><i></i><i></i><i></i></span>Folio</div>"""


@st.cache_resource
def workspace():
    return open_workspace()


@st.cache_resource
def model(spec):
    return Model(spec)


@st.cache_resource
def limits():
    return threading.Lock(), defaultdict(deque)


def allow(action, cap, seconds=60):
    lock, calls = limits()
    with lock:
        now = time.monotonic()
        q = calls[action]
        while q and q[0] < now - seconds:
            q.popleft()
        if len(q) >= cap:
            return False
        q.append(now)
        return True


def authenticate():
    password = os.getenv("APP_PASSWORD", "")
    if state.get("signed_in") and time.monotonic() - state.get("last", 0) > 3600:
        state.clear()
    if not state.get("signed_in"):
        st.html(BRAND)
        st.title("Your document workspace")
        if len(password) < 12:
            st.info("Set APP_PASSWORD to at least 12 characters in .env or Streamlit Secrets and restart.")
            st.stop()
        with st.form("login", clear_on_submit=True):
            supplied = st.text_input("Workspace password", type="password")
            if st.form_submit_button("Sign in", type="primary", width="stretch"):
                if not allow("login", 10):
                    st.error("Too many attempts. Please wait one minute.")
                elif hmac.compare_digest(password.encode(), supplied.encode()):
                    state.signed_in = True
                    state.last = time.monotonic()
                    st.rerun()
                else:
                    st.error("Incorrect password.")
        st.stop()
    state.last = time.monotonic()


def switch(chat=None, document_id=None):
    state.focus = document_id
    state.chat = chat
    state.row_action = None
    state.view = "chat"
    state.pop("failed", None)
    state.pop("pending", None)
    st.rerun()


def add_file(name, data):
    bar = st.progress(0, text="Preparing local embedding model")
    stage = "Preparing local embedding model"

    def report(percent, label):
        nonlocal stage
        stage = label
        bar.progress(percent, text=label)

    try:
        if not allow("uploads", 8):
            raise ValueError("Upload limit reached. Try again in one minute.")
        total, embeds, skipped = ingest(db, name, data, model(ENCODER), report)
    except UnicodeError:
        state.upload_error = "Save the file as UTF-8 text and upload it again."
    except sqlite3.IntegrityError:
        state.upload_error = "That document is already in your library."
    except ValueError as exc:
        state.upload_error = str(exc)
    except Exception as exc:
        logging.error("Document ingestion failed during %s (%s)", stage, type(exc).__name__)
        state.upload_error = f"{stage} failed ({type(exc).__name__}). Check the file and server log."
    else:
        state.view = "chat"
        state.upload_status = (name, total, embeds, skipped)
        state.pop("upload_error", None)
    state.upload_id += 1
    st.rerun()


def upload_document():
    limit = 4 if os.getenv("VERCEL") else 8
    file = st.file_uploader("Upload document", type=["pdf", "docx", "txt", "md"],
                            key=f"upload{state.upload_id}", max_upload_size=limit)
    if file is not None:
        add_file(file.name, file.getvalue())
    if "upload_error" in state:
        st.warning(state.upload_error)
    upload_status()


def upload_status():
    if "upload_status" in state:
        name, total, embeds, skipped = state.pop("upload_status")
        label = "passage" if total == 1 else "passages"
        st.success(f"Ready to search · {total} {label} saved")
        st.text(name)
        if embeds or skipped:
            st.caption(f"Excluded {embeds} embedded items and {skipped} text segments "
                       "flagged as possible instructions.")


def upload_panel():
    with st.container(border=True):
        upload_document()
        if not docs:
            if st.button("Try a sample", icon=":material/auto_stories:", width="stretch"):
                add_file("Juniper handbook.md", Path("sample.md").read_bytes())


def library():
    if not docs:
        st.info("Your library is empty. Select Upload document to add a file.")
        return
    label = "document" if len(docs) == 1 else "documents"
    st.caption(f"{len(docs)} {label} · {sum(d['n'] for d in docs)} indexed passages")
    term = st.text_input("Search files", placeholder="Search by file name", icon=":material/search:",
                         label_visibility="collapsed").strip().casefold()
    matches = [d for d in docs if term in d["name"].casefold()]
    if not matches:
        st.info("No files match this search.")
    for doc in matches:
        did = doc["id"]
        with st.container(border=True):
            st.text(doc["name"])
            st.caption(f"{Path(doc['name']).suffix[1:].upper()} · {doc['n']} passages")
            with st.container(horizontal=True, vertical_alignment="center"):
                if st.button("Chat with file", icon=":material/chat:", key=f"focus{did}"):
                    switch(document_id=did)
                if st.button("Preview", key=f"preview{did}", type="tertiary", icon=":material/visibility:"):
                    state.preview = None if state.get("preview") == did else did
                with st.popover(":material/delete:", help="Remove document", key=f"remove{did}"):
                    st.caption("Saved chat excerpts will remain.")
                    if st.button("Confirm removal", key=f"yes{did}"):
                        db.remove(did)
                        if state.focus == did:
                            state.focus = None
                        st.rerun()
            if state.get("preview") == did:
                st.caption("First indexed passage")
                rows = db.rows("SELECT body FROM chunks WHERE doc=? ORDER BY id LIMIT 1", did)
                if rows:
                    st.text(rows[0]["body"])


def user_message(text):
    st.html('<div class="question">' + html.escape(text) + '</div>')


def assistant_bubble(text, streaming=False):
    active = " streaming" if streaming else ""
    return f'<div class="assistant-bubble{active}">{html.escape(text)}</div>'


def show_reply(question, history, results, acknowledgement=None):
    """Reveal validated text in small pieces, including when several arrive together."""
    with st.chat_message("assistant", avatar=":material/layers:"):
        slot = st.empty()
        slot.html(assistant_bubble("", streaming=True))
        shown = ""

        def reveal(text):
            nonlocal shown
            if not text.startswith(shown):
                shown = ""
            visible = len(shown)
            for piece in re.findall(r"\s*\S{1,20}", text[len(shown):]):
                shown += piece
                if len(shown) == len(text) or len(shown) - visible >= 12:
                    slot.html(assistant_bubble(shown, streaming=True))
                    visible = len(shown)
                    time.sleep(0.035)

        try:
            if acknowledgement:
                message, kind = acknowledgement, "note"
            else:
                message, kind = reply(question, history, results, on_text=reveal)
            reveal(message)
            slot.html(assistant_bubble(message))
            return message, kind
        except Exception:
            slot.empty()
            raise


authenticate()
try:
    db = workspace()
    docs = db.documents()
    chats = db.chats()
except Exception as exc:
    logging.error("Workspace failed (%s, errno=%s)", type(exc).__name__, getattr(exc, "errno", None))
    st.error("Workspace unavailable. Check storage credentials, bucket permissions and SQLite support.")
    st.stop()

if os.getenv("VERCEL") and not db.remote:
    st.caption("Temporary storage · Chats and files can disappear when the server restarts or changes.")

if db.dirty:
    st.error("Remote save failed. Changes are local and may be lost on restart. Check the bucket before continuing.")
    if st.button("Retry remote save"):
        try:
            db.sync()
            st.rerun()
        except Exception:
            st.error("Still unable to sync. Check for a conflicting writer.")
    st.stop()

state.setdefault("chat", None)
state.setdefault("upload_id", 0)
state.setdefault("view", "chat")
state.setdefault("focus", None)
current = next((c for c in chats if c["id"] == state.chat), None)
sample = sample_id(docs)
if not current:
    state.chat = None
focus = current["document_id"] if current else state.focus
focused = next((d for d in docs if d["id"] == focus), None)

with st.sidebar:
    st.html(BRAND)
    if st.button("New chat", icon=":material/add:", type="primary", width="stretch"):
        switch()
    if st.button("Upload document", icon=":material/upload_file:", width="stretch"):
        state.view = "upload"
        state.pop("upload_error", None)
    if st.button(f"Library  ·  {len(docs)}", icon=":material/folder_open:", width="stretch"):
        state.view = "library"
        state.pop("upload_error", None)
    with st.popover("Search settings", icon=":material/tune:", width="stretch"):
        mode = st.radio("Retrieval", ["Hybrid", "Keyword", "Semantic"], horizontal=True)
        rerank = st.toggle("Cross-encoder reranking", True)
        count = st.slider("Passages per answer", 3, 10, 5)
        include_sample = False
        if sample and len(docs) > 1 and focus is None:
            include_sample = st.toggle("Include sample handbook", False)
        st.caption("Hybrid combines BM25 and semantic results with reciprocal rank fusion.")
        st.caption("Choose Light or Dark in the ⋮ menu → Settings → Theme.")
        st.caption("Remote snapshots enabled" if db.remote else "Local SQLite · temporary on serverless hosts")
        if st.button("Sign out", icon=":material/logout:"):
            state.clear()
            st.rerun()
    st.divider()
    if chats:
        term = st.text_input("Search chats", placeholder="Search chats", label_visibility="collapsed",
                             icon=":material/search:").casefold()
        for pinned, label in [(1, "Pinned"), (0, "Recent")]:
            group = [c for c in chats if c["pinned"] == pinned and term in c["title"].casefold()]
            if group:
                st.caption(label.upper())
            for c in group:
                chat_row(db, c, c == current, switch)
    else:
        st.caption("Your chats will appear here.")

has_key = bool(os.getenv("GEMINI_API_KEY"))
history = db.history(state.chat)
if state.view != "chat":
    uploading = state.view == "upload"
    with st.container(horizontal=True, vertical_alignment="center"):
        st.subheader("Add to your library" if uploading else "Document library")
        if st.button(":material/close:", help="Back to chat", type="tertiary"):
            state.view = "chat"
            st.rerun()
    if uploading:
        st.caption("Choose a PDF, DOCX, TXT or Markdown file. Indexing starts automatically.")
        if focus is not None:
            st.caption("This chat stays focused on its original file. Use Library to chat with the new upload.")
        upload_panel()
    else:
        library()
    st.stop()
if focus is not None:
    upload_status()
if focused:
    st.caption("Searching only this document")
    st.text(focused["name"])
elif focus is not None:
    st.warning("This file was removed. Start a new chat to search other documents.")
if current:
    if focus is None:
        with st.bottom:
            with st.container(key="chatUpload", gap=None):
                upload_document()
    title, menu = st.columns([9, 1])
    title.text(current["title"])
    menu.download_button(":material/download:", json.dumps(history, ensure_ascii=False, indent=2),
                         file_name=f"folio-chat-{state.chat}.json", mime="application/json",
                         help="Export conversation", on_click="ignore", type="tertiary")
    st.divider()
    for turn in history:
        user_message(turn["question"])
        with st.chat_message("assistant", avatar=":material/layers:"):
            st.html(assistant_bubble(turn["answer"]))
            response_actions(db, turn)
            items = json.loads(turn["sources"])
            if turn["kind"] == "note":
                st.caption("Saved as context for this chat")
            if turn["answer"] == REFUSAL and items:
                with st.expander("Closest passages found"):
                    sources(items)
            elif items:
                sources(items, turn["answer"])
else:
    st.html("""<div class="hero"><span class="mark"><i></i><i></i><i></i></span>
            <h1>Ask your documents</h1>
            <p>Ask a question or share details to help shape this conversation.</p></div>""")
    if focus is None:
        upload_panel()
    if docs and (not focus or focused):
        prompts = ["Summarize the main points.", "Which details should I pay attention to?"]
        if sample and (focus == sample or len(docs) == 1):
            prompts = ["How do I fix Error 503?", "Can I get my money back?"]
        for col, prompt in zip(st.columns(2), prompts):
            if col.button(prompt, icon=":material/north_east:", width="stretch"):
                state.pending = prompt

if not has_key:
    st.info("Search preview · Set GEMINI_API_KEY to enable generated answers and saved chats.")
if "failed" in state:
    user_message(state.failed[0])
    st.warning(state.failed[1])
    if state.failed[2]:
        with st.expander("Retrieved passages", expanded=True):
            sources(state.failed[2])
    if st.button("Retry question"):
        state.pending = state.failed[0]
prompt = st.chat_input(f"Ask a question or share context  ·  {mode}" if docs else "Share context for this chat",
                       disabled=not has_key and not docs, max_chars=2000)
prompt = prompt or state.pop("pending", None)
if prompt:
    state.pop("failed", None)
    try:
        question = check(prompt)
    except ValueError as exc:
        st.warning(str(exc))
        st.stop()
    if not allow("queries", 15):
        st.warning("Please wait a minute before asking another question.")
        st.stop()
    user_message(question)
    results = []
    stage = "Retrieval"
    try:
        acknowledgement = local_note(question) if has_key else None
        if acknowledgement:
            show_reply(question, history, results, acknowledgement)
            stage = "Saving chat"
            switch(db.save(state.chat, question, acknowledgement, [], "note", focus))
        with st.spinner("Searching your library…"):
            query = question
            if history and len(question.split()) <= 12 and any(
                word.strip(".,?!") in {"it", "this", "they", "that", "those", "its", "them", "their", "more"}
                for word in question.lower().split()):
                query += "\n" + history[-1]["question"][:180]
            if docs and (focus is None or focused):
                results = retrieve(db, query, model(ENCODER) if mode != "Keyword" else None,
                                   model(RANKER) if rerank else None, mode, count, include_sample, focus)
        if has_key:
            stage = "Answer generation"
            message, kind = show_reply(question, history, results)
            stage = "Saving chat"
            if kind in ("note", "chat") and not any(r.get("quotes") for r in results):
                results = []
            cid = db.save(state.chat, question, message, results, kind, focus)
            switch(cid)
        elif results:
            sources(results)
        else:
            st.info("No matching passages.")
    except ValueError as exc:
        logging.warning("%s failed (%s passages retrieved)", stage, len(results))
        state.failed = (question, str(exc), results)
        st.rerun()
    except Exception as exc:
        logging.error("%s failed (%s, %s passages retrieved)", stage, type(exc).__name__, len(results))
        state.failed = (question, f"{stage} failed. Please retry.", results)
        st.rerun()
