"""
Ассистент оператора: маршрутизатор вопросов со структурированным выводом + три источника ответа.

  вопрос -> маршрутизатор (Ollama, JSON-схема; при сбое правила) -> маршрут:
     data     -> параметризованный запрос из каталога assistant_queries (SQL не генерируется)
     docs     -> поиск top-k по базе знаний (pgvector) и ответ по найденным фрагментам
     explain  -> объяснение решения по операции (explain.py)
     smalltalk-> подсказка, что умеет ассистент
Тексты ответов пишет языковая модель; каждое число проверяется по данным. Все диалоги пишутся в assistant_dialogs.
"""
import json
import math
import re
import time
import uuid
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ValidationError
from sqlalchemy import text

import assistant_queries as aq
import db
import explain as explain_mod
import finance
import rag
import report_llm

ROUTES = ("data", "docs", "explain", "smalltalk")
UUID_RE = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")


class RouterOutput(BaseModel):
    route: Literal["data", "docs", "explain", "smalltalk"]
    query_id: Optional[str] = None
    hours: Optional[int] = None
    days: Optional[int] = None
    limit: Optional[int] = None
    min_score: Optional[float] = None
    cc_num: Optional[str] = None
    transaction_ref: Optional[str] = None
    reason: str = ""


def _nullable(t: str) -> dict:
    return {"type": [t, "null"]}


ROUTER_SCHEMA = {
    "type": "object",
    "properties": {"route": {"type": "string", "enum": list(ROUTES)}, "query_id": _nullable("string"),
                   "hours": _nullable("integer"), "days": _nullable("integer"), "limit": _nullable("integer"),
                   "min_score": _nullable("number"), "cc_num": _nullable("string"), "transaction_ref": _nullable("string"),
                   "reason": {"type": "string"}},
    "required": ["route", "reason"],
}


def router_system_prompt() -> str:
    return (
        "Ты маршрутизатор вопросов ассистента антифрод-системы. Верни ТОЛЬКО JSON по заданной схеме.\n"
        "Маршруты:\n"
        "- data: вопрос о числах и статистике из базы данных (блокировки, качество модели, доступность сервиса, "
        "последние операции, бизнес-отчёт, отложенная выборка). Выбери query_id из каталога и заполни параметры.\n"
        "- docs: вопрос об устройстве системы, признаках, пороге, допущениях, процедурах и инструкциях "
        "(что такое, как работает, зачем, как сделать, где посмотреть).\n"
        "- explain: просьба объяснить решение по конкретной операции. transaction_ref: UUID из вопроса, либо "
        "\"last_blocked\" (последняя заблокированная операция), либо \"last\" (последняя оценённая).\n"
        "- smalltalk: приветствие, благодарность или вопрос не по теме системы.\n"
        f"Каталог запросов для маршрута data:\n{aq.catalog_prompt()}\n"
        "Правила: «за сутки» = hours 24; «за неделю» = days 7; «за месяц» = days 30; параметры, которых нет в вопросе, "
        "оставляй null; для маршрутов не data query_id = null; в reason одной фразой объясни выбор.\n"
        "Примеры:\n"
        "Вопрос: Сколько операций заблокировано за последние 12 часов? -> "
        "{\"route\":\"data\",\"query_id\":\"decisions_summary\",\"hours\":12,\"reason\":\"статистика блокировок\"}\n"
        "Вопрос: Что такое card_speed_kmh? -> {\"route\":\"docs\",\"query_id\":null,\"reason\":\"описание признака\"}\n"
        "Вопрос: Объясни, почему заблокирована последняя заблокированная операция -> "
        "{\"route\":\"explain\",\"transaction_ref\":\"last_blocked\",\"reason\":\"объяснение решения\"}\n"
        "Вопрос: Спасибо! -> {\"route\":\"smalltalk\",\"reason\":\"благодарность\"}"
    )


def route_llm(question: str, attempts: int = 2) -> Optional[RouterOutput]:
    """Маршрутизатор на языковой модели со структурированным выводом (Ollama format = JSON-схема)."""
    msgs = [{"role": "system", "content": router_system_prompt()}, {"role": "user", "content": f"Вопрос: {question}"}]
    for i in range(attempts):
        try:
            raw = report_llm.chat(msgs, num_predict=200, timeout=120, seed=3 + i, fmt=ROUTER_SCHEMA if i == 0 else None)
            m = re.search(r"\{.*\}", raw, re.S)
            out = RouterOutput.model_validate(json.loads(m.group(0) if m else raw))
            if out.route == "data" and out.query_id not in aq.CATALOG:
                raise ValueError(f"неизвестный query_id {out.query_id}")
            return out
        except (ValidationError, ValueError, KeyError) as exc:
            msgs.append({"role": "user", "content": f"Ответ не прошёл проверку ({str(exc)[:150]}). Верни корректный JSON."})
        except Exception:
            return None  # LLM недоступна
    return None


# ----------------------------------------------------------------------------
# Резервный маршрутизатор на правилах (работает без языковой модели)
# ----------------------------------------------------------------------------
def extract_params(q: str) -> Dict[str, Any]:
    low, p = q.lower().replace("ё", "е"), {}
    m = re.search(r"(\d+)\s*(?:час|ч\b)", low)
    if m:
        p["hours"] = int(m.group(1))
    elif re.search(r"сутк|24 час|за день|сегодня", low):
        p["hours"] = 24
    m = re.search(r"(\d+)\s*(?:дн|день|дня|дней)", low)
    if m:
        p["days"] = int(m.group(1))
    elif "недел" in low:
        p["days"] = 7
    elif "месяц" in low:
        p["days"] = 30
    m = re.search(r"(?:топ|top|последн\w*|первы\w*)\s*(\d+)(?!\s*(?:час|ч\b|дн|день|дня|дней|недел|месяц))", low)
    if m:
        p["limit"] = int(m.group(1))
    m = re.search(r"скор\w*\s*(?:выше|больше|не ниже|от)\s*(\d[.,]\d+|\d+)", low)
    if m:
        p["min_score"] = float(m.group(1).replace(",", "."))
    m = re.search(r"\b(\d{8,19})\b", low)
    if m:
        p["cc_num"] = m.group(1)
    return p


def route_heuristic(question: str) -> RouterOutput:
    low = question.lower().replace("ё", "е")
    params = extract_params(question)
    uid = UUID_RE.search(question)
    if re.search(r"привет|здравствуй|спасибо|благодар|пока\b|добрый (день|вечер)|кто ты", low):
        return RouterOutput(route="smalltalk", reason="приветствие")
    if re.search(r"объясни|объяснить|почему (была )?(заблокир|пропущ)|причин\w* (блокиров|решени)", low) and (uid or "последн" in low or "операци" in low):
        ref = uid.group(0) if uid else ("last_blocked" if "заблок" in low or "блокир" in low else "last")
        return RouterOutput(route="explain", transaction_ref=ref, reason="просьба объяснить решение")
    doc_markers = re.search(r"что такое|что означает|как работает|как устроен|зачем|как (сделать|откатить|запустить|посмотреть|задать|изменить)|"
                            r"где (посмотреть|найти)|чем отличается|как считается|как читать|что делать|инструкц|допущен|откат\b|в чем разница", low)

    def d(qid):
        return RouterOutput(route="data", query_id=qid, reason="правило", **params)

    if not doc_markers or re.search(r"сколько|покажи|выведи|назови|топ\b", low):
        if re.search(r"доступност|ошибок|успешн\w* запрос|время ответа|latency", low):
            return d("service_availability")
        if re.search(r"precision|recall|качеств|точност|полнот|accuracy|ложн\w+ блокир|пропущен\w+ мошенн", low) and "отчет" not in low:
            return d("model_quality")
        if "карт" in low and "cc_num" in params:
            return d("card_history")
        if re.search(r"отчет|чистый эффект|предотвращ|понесенн|стоимость ложн", low):
            return d("latest_business_report")
        if re.search(r"отложенн|holdout|выборк", low) and "категори" in low:
            return d("holdout_fraud_by_category")
        if re.search(r"прескоринг|prescoring|версия модели|версиям модели", low):
            return d("prescoring_by_model")
        if re.search(r"средн\w+ сумм", low):
            return d("avg_amount_by_decision")
        if "категори" in low and re.search(r"блокир|чаще|больше всего|топ", low):
            return d("top_blocked_categories")
        if re.search(r"сколько|доля|процент|статистик", low) and re.search(r"блокиров|заблокирован|решени|операци|оценен", low):
            return d("decisions_summary")
        if re.search(r"последн\w+", low) and re.search(r"блокиров|заблокирован", low):
            return d("recent_blocked")
    domain = re.search(r"операц|транзакц|модел|порог|признак|блок|карт|скор|антифрод|фрод|мошенн|отчет|отчёт|данн|airflow|mlflow|dag|ollama|"
                       r"shap|метрик|precision|recall|выборк|допущен|оператор|сервис|систем|качеств|прескоринг|реестр|откат|версия|"
                       r"эффект|потер|признак|клиент|категори|решени|объясн|pgvector|docker|api", low)
    if not domain:
        return RouterOutput(route="smalltalk", reason="вопрос не по теме системы")
    return RouterOutput(route="docs", reason="вопрос по системе")


def route_question(question: str) -> Dict[str, Any]:
    out = route_llm(question)
    source = "llm"
    if out is None:
        out, source = route_heuristic(question), "heuristic"
    return {"out": out, "source": source}


# ----------------------------------------------------------------------------
# Ответы
# ----------------------------------------------------------------------------
def fmt_cell(v: Any) -> str:
    if v is None:
        return "нет данных"
    if isinstance(v, bool):
        return "да" if v else "нет"
    if isinstance(v, int):
        return finance.fmt_int(v)
    if isinstance(v, float):
        return finance.fmt_num(v, 0 if abs(v - round(v)) < 1e-9 else (3 if abs(v) < 1 else 2))
    return str(v)


def data_facts(res: Dict[str, Any]) -> str:
    ps = ", ".join(f"{k} = {v}" for k, v in res["params"].items())
    lines = [f"Запрос: {res['title']}." + (f" Параметры: {ps}." if ps else "")]
    if not res["rows"]:
        lines.append("Данных нет.")
    for i, row in enumerate(res["rows"][:10], 1):
        lines.append(f"Строка {i}: " + "; ".join(f"{res['labels'][k]} = {fmt_cell(v)}" for k, v in row.items()))
    if len(res["rows"]) > 10:
        lines.append(f"Всего строк {len(res['rows'])}, показаны первые 10.")
    return "\n".join(lines)


def data_template(res: Dict[str, Any]) -> str:
    if not res["rows"]:
        return f"По запросу «{res['title']}» данных за выбранный период нет."
    parts = []
    for row in res["rows"][:5]:
        parts.append("; ".join(f"{res['labels'][k]}: {fmt_cell(v)}" for k, v in row.items()))
    head = f"{res['title']}"
    ps = ", ".join(f"{k} = {v}" for k, v in res["params"].items())
    return f"{head}" + (f" ({ps})" if ps else "") + ": " + " || ".join(parts) + "."


def verify_numbers(answer: str, allowed_text: str) -> Dict[str, Any]:
    nums = finance.parse_numbers(answer)
    allowed = [n.value for n in finance.parse_numbers(allowed_text)]
    unknown = [n.raw for n in nums if not any(finance._matches(n, a) for a in allowed)]
    letters = [ch for ch in answer if ch.isalpha()]
    cyr = sum("а" <= ch.lower() <= "я" or ch.lower() == "ё" for ch in letters)
    ok = not unknown and len(answer) >= 20 and bool(letters) and cyr / len(letters) >= 0.4
    return {"ok": ok, "unknown_numbers": unknown, "numbers_found": len(nums)}


ANSWER_SYSTEM = ("Ты ассистент оператора антифрод-системы. Отвечай кратко (1-4 предложения) по-русски, используя ТОЛЬКО "
                 "блок ДАННЫЕ. Числа копируй без изменений, ничего не вычисляй и не округляй; если данных нет, так и скажи.")
DOCS_SYSTEM = ("Ты ассистент оператора антифрод-системы. Отвечай по-русски (2-5 предложений) ТОЛЬКО на основе блока КОНТЕКСТ. "
               "Не придумывай фактов; числа бери только из контекста. Если ответа в контексте нет, скажи: "
               "«В базе знаний нет ответа на этот вопрос».")


def _llm_answer(system: str, block_name: str, block: str, question: str, allowed: str, attempts: int = 2) -> Optional[Dict[str, Any]]:
    feedback = ""
    for i in range(attempts):
        user = f"{block_name}:\n{block}\n\nВопрос: {question}" + (f"\n\nИсправь: {feedback}" if feedback else "")
        try:
            txt = report_llm.chat([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                  num_predict=350, timeout=300, seed=5 + i)
        except Exception:
            return None
        v = verify_numbers(txt, allowed + "\n" + question)
        if v["ok"]:
            return {"text": txt, "verification": v}
        feedback = "в ответе есть числа, которых нет в источнике: " + ", ".join(v["unknown_numbers"][:6])
    return None


def answer_data(question: str, out: RouterOutput, mode: str) -> Dict[str, Any]:
    q = aq.CATALOG[out.query_id]
    raw = {p.name: getattr(out, p.name, None) for p in q.params}
    if raw.get("hours") is None and any(p.name == "hours" for p in q.params) and out.days:
        raw["hours"] = out.days * 24
    if raw.get("days") is None and any(p.name == "days" for p in q.params) and out.hours:
        raw["days"] = max(1, math.ceil(out.hours / 24))
    try:
        res = aq.run_query(q.id, raw)
    except ValueError as exc:
        return {"answer": f"Уточните вопрос: {exc}.", "answer_source": "validation", "verified": True,
                "params": {}, "data": None, "sources": []}
    facts = data_facts(res)
    llm = _llm_answer(ANSWER_SYSTEM, "ДАННЫЕ", facts, question, facts) if mode == "llm" and res["rows"] else None
    if llm:
        return {"answer": llm["text"], "answer_source": "llm", "verified": True, "params": res["params"], "sources": [],
                "data": {"title": res["title"], "columns": res["columns"], "labels": res["labels"], "rows": res["rows"]}}
    return {"answer": data_template(res), "answer_source": "template", "verified": True, "params": res["params"], "sources": [],
            "data": {"title": res["title"], "columns": res["columns"], "labels": res["labels"], "rows": res["rows"]}}


def answer_docs(question: str, mode: str, k: int = 4) -> Dict[str, Any]:
    try:
        hits = rag.search(question, k)
    except Exception as exc:
        return {"answer": f"База знаний недоступна: {type(exc).__name__}. Проверьте индексацию (index_docs.py).",
                "answer_source": "error", "verified": False, "sources": [], "params": {}, "data": None}
    if not hits:
        return {"answer": "База знаний пуста: запустите индексацию документов (index_docs.py).", "answer_source": "empty",
                "verified": False, "sources": [], "params": {}, "data": None}
    ctx = "\n\n".join(f"[{i}] {h['content']}" for i, h in enumerate(hits, 1))
    sources = [{"doc": h["doc_path"], "section": h["section"], "similarity": h["similarity"]} for h in hits]
    llm = _llm_answer(DOCS_SYSTEM, "КОНТЕКСТ", ctx, question, ctx) if mode == "llm" else None
    if llm:
        return {"answer": llm["text"], "answer_source": "llm", "verified": True, "sources": sources, "params": {"k": k}, "data": None}
    best = hits[0]["content"].split("\n", 1)[-1].strip()
    return {"answer": f"По базе знаний (документ {hits[0]['doc_path']}): {best[:700]}", "answer_source": "extractive",
            "verified": True, "sources": sources, "params": {"k": k}, "data": None}


def answer_explain(question: str, out: RouterOutput) -> Dict[str, Any]:
    ref = (out.transaction_ref or "").strip()
    m = UUID_RE.search(ref) or UUID_RE.search(question)
    tx = m.group(0) if m else db.latest_decision_id(blocked_only=(ref != "last"))
    if not tx:
        return {"answer": "Не нашёл операцию для объяснения: сначала оцените операцию в интерфейсе оператора.",
                "answer_source": "validation", "verified": True, "sources": [], "params": {}, "data": None}
    try:
        res = explain_mod.explain(tx)
    except LookupError as exc:
        return {"answer": str(exc), "answer_source": "validation", "verified": True, "sources": [], "params": {}, "data": None}
    return {"answer": res["text"], "answer_source": res["source"], "verified": bool(res.get("verification") and res["verification"]["ok"]),
            "sources": [], "params": {"transaction_id": tx}, "data": None,
            "explanation": {"transaction_id": tx, "features": res.get("features", []), "decision": res["decision"], "score": res["score"]}}


SMALLTALK = ("Я ассистент оператора антифрод-системы. Могу ответить на вопросы по данным (сколько операций заблокировано, "
             "качество модели, доступность сервиса, последние блокировки, бизнес-отчёт), по устройству системы "
             "(признаки, порог, допущения, откат модели, Airflow) и объяснить решение по операции.")


def answer(question: str, session_id: Optional[str] = None, mode: str = "llm", eval_run: Optional[str] = None) -> Dict[str, Any]:
    started = time.perf_counter()
    session_id = session_id or str(uuid.uuid4())
    error = None
    routed = route_question(question)
    out: RouterOutput = routed["out"]
    try:
        if out.route == "data":
            res = answer_data(question, out, mode)
        elif out.route == "docs":
            res = answer_docs(question, mode)
        elif out.route == "explain":
            res = answer_explain(question, out)
        else:
            res = {"answer": SMALLTALK, "answer_source": "static", "verified": True, "sources": [], "params": {}, "data": None}
    except Exception as exc:  # ассистент не должен падать
        error = f"{type(exc).__name__}: {exc}"
        res = {"answer": "Не удалось подготовить ответ из-за внутренней ошибки. Попробуйте переформулировать вопрос.",
               "answer_source": "error", "verified": False, "sources": [], "params": {}, "data": None}
    latency = round((time.perf_counter() - started) * 1000, 1)
    resp = {"session_id": session_id, "question": question, "route": out.route, "router_source": routed["source"],
            "router_reason": out.reason, "query_id": out.query_id if out.route == "data" else None, **res, "latency_ms": latency}
    resp["dialog_id"] = log_dialog(resp, error, eval_run)
    return resp


# ----------------------------------------------------------------------------
# Журнал диалогов
# ----------------------------------------------------------------------------
def log_dialog(r: Dict[str, Any], error: Optional[str], eval_run: Optional[str]) -> Optional[int]:
    try:
        with db.get_engine().begin() as c:
            return c.execute(text(
                "INSERT INTO assistant_dialogs (session_id, question, route, router_source, query_id, params, answer, answer_source, "
                "verified, sources, data, latency_ms, error, eval_run) VALUES (:s, :q, :r, :rs, :qid, CAST(:p AS jsonb), :a, :as, :v, "
                "CAST(:src AS jsonb), CAST(:d AS jsonb), :l, :e, :ev) RETURNING id"),
                {"s": r["session_id"], "q": r["question"], "r": r["route"], "rs": r["router_source"], "qid": r["query_id"],
                 "p": json.dumps(r.get("params") or {}, default=str, ensure_ascii=False), "a": r["answer"], "as": r["answer_source"],
                 "v": r["verified"], "src": json.dumps(r.get("sources") or [], ensure_ascii=False),
                 "d": json.dumps(r.get("data"), default=str, ensure_ascii=False) if r.get("data") else None,
                 "l": r["latency_ms"], "e": error, "ev": eval_run}).scalar_one()
    except Exception:
        return None


def history(session_id: str, limit: int = 50) -> List[Dict[str, Any]]:
    with db.get_engine().connect() as c:
        rows = c.execute(text(
            "SELECT id, to_char(created_at, 'YYYY-MM-DD HH24:MI:SS') AS time, question, route, router_source, query_id, answer, "
            "answer_source, verified, latency_ms FROM assistant_dialogs WHERE session_id = :s ORDER BY id DESC LIMIT :n"),
            {"s": session_id, "n": max(1, min(limit, 200))}).mappings().all()
    return [dict(r) for r in rows][::-1]
