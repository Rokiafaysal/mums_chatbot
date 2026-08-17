"""
FastAPI server for the Mommy Chatbot.

Run locally:    uvicorn app.main:app --host 0.0.0.0 --port 8000
In Docker:      handled by the CMD in the Dockerfile.

The Colab version used pyngrok + nest_asyncio to expose the server;
that is unnecessary here — Docker publishes the port directly.
"""
import os
import uuid
import sqlite3
from datetime import datetime

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.core import BabyAssistantMemory, ask, generate_smart_suggestions

DB_PATH = os.environ.get("DB_PATH", "/data/mommy.db")


def db():
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    return c


with db() as c:
    c.executescript(
        """
        CREATE TABLE IF NOT EXISTS chats(
            chat_id TEXT PRIMARY KEY, session_id TEXT,
            title TEXT, created_at TEXT);
        CREATE TABLE IF NOT EXISTS messages(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            chat_id TEXT, role TEXT, content TEXT, created_at TEXT);
        """
    )


_mems: dict[str, BabyAssistantMemory] = {}


def get_mem(chat_id: str) -> BabyAssistantMemory:
    if chat_id not in _mems:
        _mems[chat_id] = BabyAssistantMemory(session_id=chat_id)
    return _mems[chat_id]


class Msg(BaseModel):
    message: str
    session_id: str = ""
    chat_id: str = ""


app = FastAPI(title="Mommy Chatbot API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat")
def chat(m: Msg):
    sid = m.session_id or str(uuid.uuid4())
    cid = m.chat_id or str(uuid.uuid4())
    now = datetime.now().isoformat()

    with db() as c:
        exists = c.execute("SELECT 1 FROM chats WHERE chat_id=?", (cid,)).fetchone()
        if not exists:
            c.execute("INSERT INTO chats VALUES(?,?,?,?)", (cid, sid, m.message[:40], now))

    mem = get_mem(cid)
    reply = ask(m.message, mem)

    try:
        suggestions = generate_smart_suggestions(m.message, reply, mem)
    except Exception:
        suggestions = []

    with db() as c:
        c.execute(
            "INSERT INTO messages(chat_id,role,content,created_at) VALUES(?,?,?,?)",
            (cid, "user", m.message, now),
        )
        c.execute(
            "INSERT INTO messages(chat_id,role,content,created_at) VALUES(?,?,?,?)",
            (cid, "assistant", reply, now),
        )

    return {
        "reply": reply,
        "suggestions": suggestions,
        "session_id": sid,
        "chat_id": cid,
    }


@app.get("/chats")
def chats(session_id: str):
    with db() as c:
        rows = c.execute(
            "SELECT chat_id,title,created_at FROM chats WHERE session_id=? ORDER BY created_at DESC",
            (session_id,),
        ).fetchall()
    return {"chats": [dict(r) for r in rows]}


@app.get("/history")
def history(chat_id: str):
    with db() as c:
        rows = c.execute(
            "SELECT role,content FROM messages WHERE chat_id=? ORDER BY id",
            (chat_id,),
        ).fetchall()
    return {"messages": [dict(r) for r in rows]}
