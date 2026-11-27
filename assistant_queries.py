"""
Каталог параметризованных запросов к данным для ассистента.
Ассистент НЕ пишет SQL: маршрутизатор выбирает query_id и значения параметров, а здесь они проверяются
(тип, границы, шаблон) и подставляются в готовый SQL как связанные параметры. Запросы выполняются в транзакции
только для чтения с ограничением времени.
"""
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from sqlalchemy import text

import db


@dataclass
class P:
    name: str
    kind: str                         # int | float | str
    default: Any = None               # None = обязательный параметр
    lo: Optional[float] = None
    hi: Optional[float] = None
    pattern: Optional[str] = None
    doc: str = ""


@dataclass
class Q:
    id: str
    title: str
    description: str                  # для маршрутизатора: на какие вопросы отвечает
    sql: str
    params: List[P] = field(default_factory=list)
    columns: Dict[str, str] = field(default_factory=dict)   # колонка -> русская подпись


HOURS = P("hours", "int", 24, 1, 720, doc="период в часах")
DAYS = P("days", "int", 7, 1, 90, doc="период в днях")
LIMIT = lambda d, hi=50: P("limit", "int", d, 1, hi, doc="сколько строк вернуть")

CATALOG: Dict[str, Q] = {q.id: q for q in [
    Q("decisions_summary", "Сводка решений модели",
      "сколько операций оценено и заблокировано за период, доля блокировок",
      """SELECT count(*) AS total_decisions,
                count(*) FILTER (WHERE d.is_fraud_pred) AS blocked,
                round(100.0 * count(*) FILTER (WHERE d.is_fraud_pred) / NULLIF(count(*), 0), 2) AS blocked_pct,
                count(l.transaction_id) AS labeled
         FROM decisions d LEFT JOIN labels l ON l.transaction_id = d.transaction_id
         WHERE d.created_at >= now() - CAST(:hours AS integer) * interval '1 hour'""",
      [HOURS], {"total_decisions": "оценено операций", "blocked": "заблокировано", "blocked_pct": "доля блокировок, %",
                "labeled": "с фактической меткой"}),
    Q("model_quality", "Качество модели по размеченным операциям",
      "precision, recall, accuracy, ложные блокировки и пропуски мошенничества по операциям с фактической меткой",
      """SELECT labeled, tp, fp, fn, tn,
                round(100.0 * tp / NULLIF(tp + fp, 0), 2) AS precision_pct,
                round(100.0 * tp / NULLIF(tp + fn, 0), 2) AS recall_pct,
                round(100.0 * (tp + tn) / NULLIF(labeled, 0), 2) AS accuracy_pct
         FROM (SELECT count(*) AS labeled,
                      count(*) FILTER (WHERE d.is_fraud_pred AND l.is_fraud) AS tp,
                      count(*) FILTER (WHERE d.is_fraud_pred AND NOT l.is_fraud) AS fp,
                      count(*) FILTER (WHERE NOT d.is_fraud_pred AND l.is_fraud) AS fn,
                      count(*) FILTER (WHERE NOT d.is_fraud_pred AND NOT l.is_fraud) AS tn
               FROM decisions d JOIN labels l ON l.transaction_id = d.transaction_id
               WHERE d.created_at >= now() - CAST(:hours AS integer) * interval '1 hour') t""",
      [HOURS], {"labeled": "размечено", "tp": "поймано мошенничества", "fp": "ложных блокировок", "fn": "пропущено мошенничества",
                "tn": "верных пропусков", "precision_pct": "precision, %", "recall_pct": "recall, %", "accuracy_pct": "accuracy, %"}),
    Q("top_blocked_categories", "Категории с наибольшим числом блокировок",
      "в каких категориях покупок чаще всего блокируются операции за период",
      """SELECT category, count(*) AS blocked, round(CAST(avg(amt) AS numeric), 2) AS avg_amt
         FROM decisions
         WHERE is_fraud_pred AND created_at >= now() - CAST(:days AS integer) * interval '1 day'
         GROUP BY category ORDER BY blocked DESC, category LIMIT CAST(:limit AS integer)""",
      [DAYS, LIMIT(5, 20)], {"category": "категория", "blocked": "блокировок", "avg_amt": "средняя сумма, USD"}),
    Q("recent_blocked", "Последние заблокированные операции",
      "список последних заблокированных операций со скором, суммой и категорией",
      """SELECT to_char(d.created_at, 'YYYY-MM-DD HH24:MI:SS') AS time, left(CAST(d.transaction_id AS text), 8) AS tx,
                d.amt, d.category, round(CAST(d.fraud_score AS numeric), 3) AS score, d.model_version
         FROM decisions d
         WHERE d.is_fraud_pred AND d.fraud_score >= CAST(:min_score AS double precision)
         ORDER BY d.created_at DESC LIMIT CAST(:limit AS integer)""",
      [LIMIT(10, 50), P("min_score", "float", 0.0, 0.0, 1.0, doc="минимальный скор")],
      {"time": "время", "tx": "операция", "amt": "сумма, USD", "category": "категория", "score": "скор", "model_version": "модель"}),
    Q("service_availability", "Доступность сервиса скоринга",
      "доля успешных запросов к /predict, число ошибок, время ответа за период",
      """SELECT count(*) AS requests, count(*) FILTER (WHERE NOT ok) AS errors,
                round(100.0 * count(*) FILTER (WHERE ok) / NULLIF(count(*), 0), 2) AS success_pct,
                round(CAST(avg(latency_ms) AS numeric), 1) AS avg_latency_ms
         FROM requests
         WHERE endpoint = '/predict' AND status_code IS NOT NULL
           AND created_at >= now() - CAST(:hours AS integer) * interval '1 hour'""",
      [HOURS], {"requests": "запросов", "errors": "ошибок", "success_pct": "успешных, %", "avg_latency_ms": "среднее время ответа, мс"}),
    Q("card_history", "История решений по карте",
      "решения модели по конкретному номеру карты за период",
      """SELECT to_char(created_at, 'YYYY-MM-DD HH24:MI:SS') AS time, amt, category,
                round(CAST(fraud_score AS numeric), 3) AS score, is_fraud_pred AS blocked
         FROM decisions
         WHERE cc_num = :cc_num AND created_at >= now() - CAST(:hours AS integer) * interval '1 hour'
         ORDER BY created_at DESC LIMIT CAST(:limit AS integer)""",
      [P("cc_num", "str", None, pattern=r"^\d{6,19}$", doc="номер карты, только цифры"), P("hours", "int", 720, 1, 2160, doc="период в часах"),
       LIMIT(10)], {"time": "время", "amt": "сумма, USD", "category": "категория", "score": "скор", "blocked": "заблокирована"}),
    Q("latest_business_report", "Последний проверенный бизнес-отчёт",
      "чистый эффект, предотвращённые и понесённые потери, стоимость ложных срабатываний по последнему отчёту",
      """SELECT to_char(verified_at, 'YYYY-MM-DD HH24:MI') AS verified, model_version,
                CAST(metrics->>'net_effect' AS numeric) AS net_effect, CAST(metrics->>'prevented_loss' AS numeric) AS prevented_loss,
                CAST(metrics->>'incurred_loss' AS numeric) AS incurred_loss, CAST(metrics->>'fp_cost' AS numeric) AS fp_cost,
                CAST(metrics->>'threshold' AS numeric) AS threshold, CAST(metrics->>'best_threshold' AS numeric) AS best_threshold
         FROM business_reports WHERE status = 'verified' ORDER BY verified_at DESC LIMIT 1""",
      [], {"verified": "проверен", "model_version": "версия модели", "net_effect": "чистый эффект, USD",
           "prevented_loss": "предотвращённые потери, USD", "incurred_loss": "понесённые потери, USD",
           "fp_cost": "стоимость ложных срабатываний, USD", "threshold": "порог", "best_threshold": "лучший порог"}),
    Q("holdout_fraud_by_category", "Доля мошенничества по категориям в отложенной выборке",
      "в каких категориях выше всего доля мошенничества в отложенной выборке (исторические данные)",
      """SELECT category, count(*) AS operations, count(*) FILTER (WHERE is_fraud) AS fraud,
                round(100.0 * count(*) FILTER (WHERE is_fraud) / NULLIF(count(*), 0), 2) AS fraud_pct
         FROM holdout_transactions GROUP BY category ORDER BY fraud_pct DESC, category LIMIT CAST(:limit AS integer)""",
      [LIMIT(8, 20)], {"category": "категория", "operations": "операций", "fraud": "мошенничества", "fraud_pct": "доля мошенничества, %"}),
    Q("prescoring_by_model", "Результаты прескоринга по версиям модели",
      "сколько операций отложенной выборки оценено и заблокировано каждой версией модели",
      """SELECT model_version, count(*) AS operations, count(*) FILTER (WHERE is_fraud_pred) AS blocked,
                round(100.0 * count(*) FILTER (WHERE is_fraud_pred) / NULLIF(count(*), 0), 3) AS blocked_pct,
                round(CAST(max(threshold) AS numeric), 3) AS threshold
         FROM prescoring_results GROUP BY model_version ORDER BY max(scored_at) DESC LIMIT 10""",
      [], {"model_version": "версия модели", "operations": "операций", "blocked": "заблокировано", "blocked_pct": "доля блокировок, %",
           "threshold": "порог"}),
    Q("avg_amount_by_decision", "Средняя сумма заблокированных и пропущенных операций",
      "средняя сумма операций, которые модель заблокировала, и тех, что пропустила, за период",
      """SELECT CASE WHEN is_fraud_pred THEN 'заблокированные' ELSE 'пропущенные' END AS decision,
                count(*) AS operations, round(CAST(avg(amt) AS numeric), 2) AS avg_amt
         FROM decisions WHERE created_at >= now() - CAST(:days AS integer) * interval '1 day'
         GROUP BY is_fraud_pred ORDER BY is_fraud_pred DESC""",
      [P("days", "int", 30, 1, 365, doc="период в днях")],
      {"decision": "решение", "operations": "операций", "avg_amt": "средняя сумма, USD"}),
]}


def catalog_prompt() -> str:
    lines = []
    for q in CATALOG.values():
        ps = "; ".join(f"{p.name} ({p.doc}" + (f", по умолчанию {p.default}" if p.default is not None else ", обязателен") + ")" for p in q.params)
        lines.append(f"- {q.id}: {q.description}. Параметры: {ps or 'нет'}")
    return "\n".join(lines)


def validate_params(q: Q, raw: Dict[str, Any]) -> Dict[str, Any]:
    """Приводит значения к типам, ограничивает диапазоны; обязательный параметр без значения даёт ValueError."""
    out: Dict[str, Any] = {}
    for p in q.params:
        v = raw.get(p.name)
        if v is None or v == "":
            if p.default is None:
                raise ValueError(f"не указан параметр «{p.doc or p.name}»")
            v = p.default
        if p.kind == "int":
            v = int(v)
        elif p.kind == "float":
            v = float(v)
        else:
            v = str(v).strip()
            if p.pattern and not re.match(p.pattern, v):
                raise ValueError(f"неверное значение параметра «{p.doc or p.name}»")
        if p.kind in ("int", "float"):
            if p.lo is not None:
                v = max(p.lo, v)
            if p.hi is not None:
                v = min(p.hi, v)
        out[p.name] = v
    return out


def _json_safe(v: Any) -> Any:
    from datetime import date, datetime
    from decimal import Decimal
    if isinstance(v, Decimal):
        return float(v)
    if isinstance(v, (datetime, date)):
        return v.isoformat()
    return v


def run_query(query_id: str, raw_params: Dict[str, Any], max_rows: int = 50) -> Dict[str, Any]:
    q = CATALOG[query_id]
    params = validate_params(q, raw_params)
    with db.get_engine().connect() as c:
        with c.begin():
            c.execute(text("SET TRANSACTION READ ONLY"))
            c.execute(text("SET LOCAL statement_timeout = 8000"))
            res = c.execute(text(q.sql), params)
            keys = list(res.keys())
            rows = [{k: _json_safe(v) for k, v in zip(keys, r)} for r in res.fetchmany(max_rows)]
    return {"query_id": q.id, "title": q.title, "params": params, "columns": keys,
            "labels": {k: q.columns.get(k, k) for k in keys}, "rows": rows}
