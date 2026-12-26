"""Browser-scoped SQLite workspaces with atomic local transactions."""
import hashlib
import json
import os
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import sqlite_vec

try:
    import pysqlite3 as sqlite3  # Vercel wheel with FTS5 and extension loading
except ImportError:
    import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS chats(
 id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT, pinned INTEGER DEFAULT 0, updated INTEGER);
CREATE TABLE IF NOT EXISTS turns(
 id INTEGER PRIMARY KEY, chat INTEGER REFERENCES chats ON DELETE CASCADE,
 question TEXT, answer TEXT, sources TEXT);
CREATE TABLE IF NOT EXISTS documents(
 id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, digest TEXT UNIQUE);
CREATE TABLE IF NOT EXISTS chunks(
 id INTEGER PRIMARY KEY, doc INTEGER REFERENCES documents, page INTEGER, body TEXT);
CREATE VIRTUAL TABLE IF NOT EXISTS terms USING fts5(body);
CREATE VIRTUAL TABLE IF NOT EXISTS vectors USING vec0(embedding float[384] distance_metric=cosine);
"""


class Workspace:
    def __init__(self, path, remote=None):
        self.lock = threading.RLock()
        self.remote = remote
        self.dirty = False
        self.etag = None
        self.object_key = f"visitors/{Path(path).name}"
        if remote:
            # The bucket is authoritative. Never overwrite a local-only workspace.
            self.temp = tempfile.TemporaryDirectory()
            path = Path(self.temp.name) / "remote.sqlite"
            from botocore.exceptions import ClientError
            try:
                obj = remote.get_object(Bucket=os.environ["S3_BUCKET"], Key=self.object_key)
                self.etag = obj["ETag"]
                with obj["Body"] as body:
                    path.write_bytes(body.read())
            except ClientError as exc:
                if exc.response["Error"]["Code"] != "NoSuchKey":
                    raise
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Page views alone should not allocate a vector database on disk.
        self.initialized = False

    @staticmethod
    def initialize(db):
        db.executescript(SCHEMA)
        if "feedback" not in {r["name"] for r in db.execute("PRAGMA table_info(turns)")}:
            db.execute("ALTER TABLE turns ADD COLUMN feedback INTEGER DEFAULT 0 CHECK(feedback IN (-1,0,1))")
        if "kind" not in {r["name"] for r in db.execute("PRAGMA table_info(turns)")}:
            db.execute("ALTER TABLE turns ADD COLUMN kind TEXT NOT NULL DEFAULT 'answer'")
        if "document_id" not in {r["name"] for r in db.execute("PRAGMA table_info(chats)")}:
            db.execute("ALTER TABLE chats ADD COLUMN document_id INTEGER")
        db.execute("PRAGMA journal_mode=DELETE")

    @contextmanager
    def connect(self, write=False):
        with self.lock:
            if write and self.dirty:
                self.sync()
            db = sqlite3.connect(self.path, timeout=10)
            try:
                db.row_factory = sqlite3.Row
                db.enable_load_extension(True)
                sqlite_vec.load(db)
                db.enable_load_extension(False)
                db.execute("PRAGMA foreign_keys=ON")
                db.execute("PRAGMA secure_delete=ON")
                if not self.initialized:
                    self.initialize(db)
                    self.initialized = True
                with db:
                    yield db
            finally:
                db.close()
            if write and self.remote:
                self.dirty = True
                try:
                    self.sync()
                except Exception:
                    # The local commit succeeded. Block further mutations until synced.
                    pass

    def sync(self):
        with self.lock:
            condition = {"IfMatch": self.etag} if self.etag else {"IfNoneMatch": "*"}
            with self.path.open("rb") as stream:
                obj = self.remote.put_object(Bucket=os.environ["S3_BUCKET"], Key=self.object_key,
                                             Body=stream, **condition)
            self.etag = obj["ETag"]
            self.dirty = False

    def rows(self, sql, *args):
        if not self.path.exists():
            return []
        with self.connect() as db:
            return [dict(r) for r in db.execute(sql, args)]

    def chats(self):
        return self.rows("SELECT * FROM chats ORDER BY pinned DESC,updated DESC")

    def history(self, chat):
        return self.rows("SELECT * FROM turns WHERE chat=? ORDER BY id", chat)

    def rate(self, chat, turn, vote):
        if vote not in (-1, 1):
            raise ValueError("Choose like or dislike.")
        with self.connect(True) as db:
            db.execute("""UPDATE turns SET feedback=CASE WHEN feedback=? THEN 0 ELSE ? END
                          WHERE chat=? AND id=?""", (vote, vote, chat, turn))

    def update(self, chat, action, title=""):
        with self.connect(True) as db:
            if action == "rename":
                db.execute("UPDATE chats SET title=? WHERE id=?", (title, chat))
            elif action == "pin":
                db.execute("UPDATE chats SET pinned=1-pinned WHERE id=?", (chat,))
            elif action == "delete":
                db.execute("DELETE FROM chats WHERE id=?", (chat,))

    def save(self, chat, question, answer, sources, kind="answer", document_id=None):
        now = time.time_ns()
        with self.connect(True) as db:
            if chat is None:
                chat = db.execute("INSERT INTO chats(title,updated,document_id) VALUES(?,?,?)",
                                  (" ".join(question.split())[:60], now, document_id)).lastrowid
            db.execute("INSERT INTO turns(chat,question,answer,sources,kind) VALUES(?,?,?,?,?)",
                       (chat, question, answer, json.dumps(sources), kind))
            db.execute("UPDATE chats SET updated=? WHERE id=?", (now, chat))
        return chat

    def documents(self):
        return self.rows("""SELECT d.*,count(*) AS n FROM documents d
                          JOIN chunks c ON d.id=c.doc GROUP BY d.id ORDER BY d.id DESC""")

    def index(self, name, digest, parts, embeddings):
        with self.connect(True) as db:
            if db.execute("SELECT count(*) FROM chunks").fetchone()[0] + len(parts) > 5000:
                raise ValueError("Workspace limit reached. Remove some documents first.")
            doc = db.execute("INSERT INTO documents(name,digest) VALUES (?,?)", (name, digest)).lastrowid
            for (page, body), vector in zip(parts, embeddings, strict=True):
                row = db.execute("INSERT INTO chunks(doc,page,body) VALUES(?,?,?)",
                                 (doc, page, body)).lastrowid
                db.execute("INSERT INTO terms(rowid,body) VALUES(?,?)", (row, body))
                db.execute("INSERT INTO vectors(rowid,embedding) VALUES(?,?)", (row, vector.tobytes()))

    def remove(self, doc):
        with self.connect(True) as db:
            for table in ("terms", "vectors"):
                db.execute(f"DELETE FROM {table} WHERE rowid IN (SELECT id FROM chunks WHERE doc=?)", (doc,))
            db.execute("DELETE FROM chunks WHERE doc=?", (doc,))
            db.execute("DELETE FROM documents WHERE id=?", (doc,))


def open_workspace(token):
    if not isinstance(token, str) or len(token) != 64 or any(c not in "0123456789abcdef" for c in token):
        raise ValueError("Invalid browser token.")
    filename = hashlib.sha256(token.encode("ascii")).hexdigest() + ".sqlite"
    remote = None
    if os.getenv("S3_BUCKET"):
        import boto3
        remote = boto3.client("s3", endpoint_url=os.getenv("S3_ENDPOINT") or None,
                              region_name=os.getenv("S3_REGION", "auto"),
                              aws_access_key_id=os.environ["S3_ACCESS_KEY"],
                              aws_secret_access_key=os.environ["S3_SECRET_KEY"])
    root = Path(tempfile.gettempdir()) / "folio" if os.getenv("VERCEL") else Path("data")
    return Workspace(root / "visitors" / filename, remote=remote)
