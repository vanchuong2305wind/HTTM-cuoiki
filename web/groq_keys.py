"""Local server-side credentials for the demo."""

import re
import sqlite3
from contextlib import closing
from pathlib import Path


GROQ_KEYS_PATH = Path(__file__).resolve().parents[1] / "results" / "cache" / "groq_keys.sqlite"


def read_groq_keys(path):
    if not path.is_file():
        return []
    with closing(sqlite3.connect(path)) as db:
        return db.execute("SELECT id, api_key FROM groq_keys ORDER BY id").fetchall()


def add_groq_key(path, key):
    if not re.fullmatch(r"gsk_[A-Za-z0-9]{20,128}", key):
        raise ValueError("Nhập khóa Groq bắt đầu bằng gsk_ và chỉ gồm chữ, số sau tiền tố.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS groq_keys (id INTEGER PRIMARY KEY AUTOINCREMENT, api_key TEXT NOT NULL UNIQUE)")
        return bool(db.execute("INSERT OR IGNORE INTO groq_keys (api_key) VALUES (?)", (key,)).rowcount)


def remove_groq_key(path, key_id):
    if path.is_file():
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("DELETE FROM groq_keys WHERE id = ?", (key_id,))
