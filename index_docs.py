"""Индексация базы знаний docs/ в PostgreSQL (pgvector).  Запуск: python index_docs.py [--force] [--query "вопрос"]"""
import argparse

import rag

ap = argparse.ArgumentParser()
ap.add_argument("--docs", default=rag.DOCS_DIR)
ap.add_argument("--force", action="store_true", help="пересчитать все векторы")
ap.add_argument("--query", default=None, help="после индексации показать top-k для вопроса")
ap.add_argument("-k", type=int, default=5)
a = ap.parse_args()
print("Индексация:", rag.index_docs(a.docs, a.force))
if a.query:
    for i, r in enumerate(rag.search(a.query, a.k), 1):
        print(f"{i}. [{r['similarity']:.3f}] {r['doc_path']} / {r['section'] or r['title']}")
