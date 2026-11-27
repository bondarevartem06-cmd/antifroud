"""
База знаний: разбиение документов docs/*.md на фрагменты, индексация в PostgreSQL (pgvector) и поиск top-k.
Индексация идемпотентна: фрагмент с тем же содержимым и той же моделью векторов не пересчитывается.
"""
import glob
import hashlib
import os
import re
from typing import Any, Dict, List

from sqlalchemy import text

import db
import embeddings

DOCS_DIR = os.getenv("DOCS_DIR", "docs")
MAX_CHARS = 900


def chunk_markdown(md: str) -> List[Dict[str, str]]:
    """Фрагменты по разделам и абзацам до MAX_CHARS знаков; заголовок документа и раздела входит в текст фрагмента."""
    title, section, chunks, buf = "", "", [], []

    def flush():
        body = "\n".join(buf).strip()
        if body:
            head = " / ".join(x for x in (title, section) if x)
            chunks.append({"section": section, "content": f"{head}\n{body}" if head else body})
        buf.clear()

    for para in re.split(r"\n\s*\n", md):
        p = para.strip()
        if not p:
            continue
        m = re.match(r"^(#{1,3})\s+(.*)$", p.split("\n")[0])
        if m:
            flush()
            if len(m.group(1)) == 1:
                title, section = m.group(2).strip(), ""
            else:
                section = m.group(2).strip()
            p = "\n".join(p.split("\n")[1:]).strip()
            if not p:
                continue
        if sum(len(x) for x in buf) + len(p) > MAX_CHARS and buf:
            flush()
        buf.append(p)
    flush()
    return chunks


def index_docs(docs_dir: str = DOCS_DIR, force: bool = False) -> Dict[str, int]:
    tag = embeddings.model_tag()
    stats = {"documents": 0, "chunks": 0, "embedded": 0, "skipped": 0, "deleted": 0}
    files = sorted(glob.glob(os.path.join(docs_dir, "**", "*.md"), recursive=True))
    rel = [os.path.relpath(f, docs_dir).replace("\\", "/") for f in files]
    eng = db.get_engine()
    for path, relpath in zip(files, rel):
        md = open(path, encoding="utf-8").read()
        title = (re.search(r"^#\s+(.*)$", md, re.M) or [None, relpath])[1].strip()
        chunks = chunk_markdown(md)
        with eng.connect() as c:
            have = {r[0]: r[1] for r in c.execute(
                text("SELECT chunk_index, content_hash FROM doc_chunks WHERE doc_path = :p AND embed_model = :m"),
                {"p": relpath, "m": tag})}
        hashes = [hashlib.sha256((tag + ch["content"]).encode()).hexdigest() for ch in chunks]
        todo = [i for i, h in enumerate(hashes) if force or have.get(i) != h]
        vecs = embeddings.embed([chunks[i]["content"] for i in todo], "document") if todo else []
        with eng.begin() as c:
            for i, v in zip(todo, vecs):
                c.execute(text(
                    "INSERT INTO doc_chunks (doc_path, title, section, chunk_index, content, content_hash, embed_model, embedding) "
                    "VALUES (:p, :t, :s, :i, :c, :h, :m, CAST(:e AS vector)) "
                    "ON CONFLICT (doc_path, chunk_index) DO UPDATE SET title = EXCLUDED.title, section = EXCLUDED.section, "
                    "content = EXCLUDED.content, content_hash = EXCLUDED.content_hash, embed_model = EXCLUDED.embed_model, "
                    "embedding = EXCLUDED.embedding, created_at = now()"),
                    {"p": relpath, "t": title, "s": chunks[i]["section"], "i": i, "c": chunks[i]["content"],
                     "h": hashes[i], "m": tag, "e": embeddings.to_pg(v)})
            res = c.execute(text("DELETE FROM doc_chunks WHERE doc_path = :p AND chunk_index >= :n"), {"p": relpath, "n": len(chunks)})
            stats["deleted"] += res.rowcount
        stats["documents"] += 1
        stats["chunks"] += len(chunks)
        stats["embedded"] += len(todo)
        stats["skipped"] += len(chunks) - len(todo)
    with eng.begin() as c:  # документы, которых больше нет на диске
        res = c.execute(text("DELETE FROM doc_chunks WHERE NOT (doc_path = ANY(CAST(:paths AS text[])))"), {"paths": rel or [""]})
        stats["deleted"] += res.rowcount
    return stats


def search(query: str, k: int = 5) -> List[Dict[str, Any]]:
    """Top-k ближайших фрагментов по косинусной близости (pgvector, оператор <=>)."""
    qv = embeddings.embed([query], "query")[0]
    with db.get_engine().connect() as c:
        rows = c.execute(text(
            "SELECT doc_path, title, section, chunk_index, content, "
            "1 - (embedding <=> CAST(:q AS vector)) AS similarity "
            "FROM doc_chunks WHERE embed_model = :m ORDER BY embedding <=> CAST(:q AS vector) LIMIT :k"),
            {"q": embeddings.to_pg(qv), "m": embeddings.model_tag(), "k": max(1, min(int(k), 20))}).mappings().all()
    return [{**dict(r), "similarity": round(float(r["similarity"]), 4)} for r in rows]
