"""
Векторизация текста для поиска по базе знаний.
 - EMBED_BACKEND=ollama (по умолчанию): модель nomic-embed-text в Ollama, 768 измерений.
 - EMBED_BACKEND=hash: детерминированный локальный вариант (хеширование слов, 768 измерений) без внешних сервисов;
   нужен для тестов и работы без Ollama. Индекс всегда строится и запрашивается ОДНИМ способом: в doc_chunks.embed_model
   хранится метка способа, а поиск фильтрует по ней.
"""
import hashlib
import json
import math
import os
import re
import urllib.request
from typing import List

DIM = 768
BACKEND = os.getenv("EMBED_BACKEND", "ollama")
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ollama:11434").rstrip("/")

_TOKEN = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)
_STOP = {"и", "в", "на", "с", "по", "для", "что", "как", "это", "не", "из", "к", "о", "а", "или", "при", "от", "до",
         "за", "у", "же", "ли", "бы", "его", "ее", "их", "то", "так", "но", "был", "была", "были", "есть"}


def model_tag() -> str:
    return f"ollama:{EMBED_MODEL}" if BACKEND == "ollama" else f"hash-{DIM}"


def _tokens(text: str) -> List[str]:
    return [w[:5] for w in _TOKEN.findall(text.lower().replace("ё", "е")) if len(w) > 2 and w not in _STOP]


def hash_embed(text: str) -> List[float]:
    vec = [0.0] * DIM
    toks = _tokens(text)
    for i, t in enumerate(toks):
        for token, weight in ((t, 1.0), ((t + "_" + toks[i + 1]) if i + 1 < len(toks) else None, 0.5)):
            if token is None:
                continue
            h = int(hashlib.md5(token.encode()).hexdigest(), 16)
            vec[h % DIM] += weight if (h >> 20) & 1 else -weight
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def _ollama_embed(texts: List[str], prefix: str) -> List[List[float]]:
    out: List[List[float]] = []
    for i in range(0, len(texts), 16):
        body = json.dumps({"model": EMBED_MODEL, "input": [prefix + t for t in texts[i:i + 16]]}).encode()
        req = urllib.request.Request(f"{OLLAMA_URL}/api/embed", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            embs = json.loads(r.read().decode())["embeddings"]
        for e in embs:
            if len(e) != DIM:
                raise ValueError(f"Размерность вектора {len(e)} не совпадает с {DIM}: модель {EMBED_MODEL} не подходит")
            norm = math.sqrt(sum(x * x for x in e)) or 1.0
            out.append([x / norm for x in e])
    return out


def embed(texts: List[str], kind: str = "document") -> List[List[float]]:
    """kind: document (фрагменты базы знаний) или query (вопрос пользователя)."""
    if BACKEND == "hash":
        return [hash_embed(t) for t in texts]
    return _ollama_embed(texts, "search_document: " if kind == "document" else "search_query: ")


def to_pg(vec: List[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"
