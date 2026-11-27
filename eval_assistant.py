"""
Оценка ассистента на 20 тестовых вопросах (eval/assistant_questions.json).
Метрики: точность маршрута, точность query_id и параметров (маршрут data), попадание нужного документа в top-k и на 1-е место
(маршрут docs), доля ответов с проверенными числами, доля маршрутов от языковой модели, среднее время ответа.
Диалоги пишутся в assistant_dialogs с меткой eval_run.

    python eval_assistant.py --api http://api:8000 [--answer-mode template|llm]
"""
import argparse
import json
import os
import time
import uuid

import requests


def post(api, path, body, timeout=900):
    return requests.post(f"{api}{path}", json=body, timeout=timeout)


def setup(api):
    """Несколько операций, чтобы вопросам по данным и объяснению было на чём отвечать."""
    for i in range(6):
        big = i % 2 == 0
        r = post(api, "/predict", {"trans_date_trans_time": f"2020-06-21 0{i}:15:00", "cc_num": "4000000000007919",
                                   "category": "shopping_net" if big else "grocery_pos", "amt": 950 + 30 * i if big else 30 + i,
                                   "merchant": f"eval_M{i}"})
        if r.status_code == 200:
            post(api, "/label", {"transaction_id": r.json()["transaction_id"], "is_fraud": int(big)})


def params_ok(expected, got):
    return all(k in got and str(got[k]) == str(v) for k, v in expected.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default=os.getenv("API_URL", "http://localhost:8000"))
    ap.add_argument("--questions", default="eval/assistant_questions.json")
    ap.add_argument("--answer-mode", default="template", choices=["template", "llm"])
    ap.add_argument("--out", default="eval/last_run.json")
    ap.add_argument("--no-setup", action="store_true")
    a = ap.parse_args()
    qs = json.load(open(a.questions, encoding="utf-8"))
    run = "eval-" + time.strftime("%Y%m%d-%H%M%S")
    session = str(uuid.uuid4())
    if not a.no_setup:
        setup(a.api)

    rows = []
    for q in qs:
        t0 = time.time()
        r = post(a.api, "/assistant", {"question": q["question"], "session_id": session, "answer_mode": a.answer_mode, "eval_run": run}).json()
        docs = [s["doc"] for s in r.get("sources", [])]
        row = {"id": q["id"], "question": q["question"], "expected_route": q["expected_route"], "route": r["route"],
               "route_ok": r["route"] == q["expected_route"], "router_source": r["router_source"], "query_id": r.get("query_id"),
               "answer_source": r["answer_source"], "verified": r["verified"], "latency_ms": r["latency_ms"], "answer": r["answer"][:160]}
        if q["expected_route"] == "data":
            row["query_ok"] = r.get("query_id") == q["expected_query_id"]
            row["params_ok"] = row["query_ok"] and params_ok(q["expected_params"], r.get("params") or {})
        if q["expected_route"] == "docs":
            row["doc_hit"] = any(d.startswith(q["expected_doc"]) for d in docs)
            row["doc_top1"] = bool(docs) and docs[0].startswith(q["expected_doc"])
        rows.append(row)
        flag = "ok " if row["route_ok"] and row.get("query_ok", True) else "ERR"
        print(f"[{flag}] {q['id']} {q['question'][:62]:62} -> {r['route']:8} {str(r.get('query_id') or ''):24} {r['router_source']}")

    def rate(key, subset):
        sel = [x for x in subset if key in x]
        return (sum(1 for x in sel if x[key]) / len(sel) * 100, len(sel)) if sel else (None, 0)

    data = [x for x in rows if x["expected_route"] == "data"]
    docs = [x for x in rows if x["expected_route"] == "docs"]
    summary = {
        "run": run, "answer_mode": a.answer_mode, "questions": len(rows),
        "route_accuracy_pct": rate("route_ok", rows)[0], "query_id_accuracy_pct": rate("query_ok", data)[0],
        "params_accuracy_pct": rate("params_ok", data)[0], "docs_hit_at_k_pct": rate("doc_hit", docs)[0],
        "docs_top1_pct": rate("doc_top1", docs)[0], "verified_pct": rate("verified", rows)[0],
        "router_llm_pct": sum(1 for x in rows if x["router_source"] == "llm") / len(rows) * 100,
        "avg_latency_ms": sum(x["latency_ms"] for x in rows) / len(rows),
    }
    print("\n=== ИТОГ ===")
    for k, v in summary.items():
        print(f"{k:24} {v:.1f}" if isinstance(v, float) else f"{k:24} {v}")
    bad = [x for x in rows if not x["route_ok"] or x.get("query_ok") is False]
    if bad:
        print("\nОшибки маршрутизации:")
        for x in bad:
            print(f"  {x['id']}: ожидали {x['expected_route']}, получили {x['route']} / {x['query_id']}  | {x['question']}")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"summary": summary, "rows": rows}, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\nРезультаты: {a.out}; диалоги в базе с eval_run = {run}")


if __name__ == "__main__":
    main()
