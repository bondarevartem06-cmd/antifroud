"""
Объяснение решения модели для оператора (маршрут /explain).
Источники: SHAP-вклады признаков (TreeSHAP LightGBM, сохраняются при скоринге), словарь признаков
(feature_dictionary.py), текст языковой модели. Каждое число в тексте проверяется по фактам; при трёх неудачах
используется шаблонный текст (source = template_fallback). Готовое объяснение кэшируется в decisions.explanation.
"""
import re
import time
from typing import Any, Dict, List, Optional
from uuid import UUID

import db
import feature_dictionary as fd
import finance
import report_llm

SYSTEM_PROMPT = (
    "Ты аналитик службы антифрода. Объясни оператору простым русским языком, почему модель приняла решение по операции. "
    "Строгие правила: 1) используй ТОЛЬКО числа из блока ФАКТЫ и копируй их без изменений; 2) ничего не вычисляй "
    "и не округляй; 3) называй признаки по-русски так, как они названы в фактах; 4) не придумывай причин и событий, "
    "которых нет в фактах; 5) формат: один абзац из 3-5 предложений: решение и вероятность, два-три главных фактора "
    "с их значениями, что снижало риск, оговорка, что оценка модели вероятностная и итоговое решение остаётся за оператором."
)
TOP_IN_TEXT = 6


def features_view(shap: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Вклады признаков + словарь признаков (название, описание, единицы, значение в читаемом виде)."""
    out = []
    for c in shap["contributions"]:
        d = fd.describe(c["feature"])
        out.append({"feature": c["feature"], "title": d["title"], "description": d["description"], "unit": d["unit"],
                    "value": c["value"], "value_text": fd.fmt_value(c["feature"], c["value"]),
                    "shap": round(c["shap"], 4),
                    "direction": "повышает риск" if c["shap"] > 0 else "снижает риск"})
    return out


def _signed(v: float) -> str:
    return ("+" if v >= 0 else "-") + finance.fmt_num(abs(v), 2)


def build_facts(dec: Dict[str, Any], view: List[Dict[str, Any]], shap: Dict[str, Any]) -> str:
    blocked = bool(dec["is_fraud_pred"])
    lines = [
        f"Операция: сумма {finance.fmt_num(float(dec['amt']))} USD, категория {dec['category']}, "
        f"время {dec['trans_time'].strftime('%Y-%m-%d %H:%M:%S') if dec.get('trans_time') else 'не указано'}.",
        f"Решение модели: {'БЛОКИРОВКА' if blocked else 'ПРОПУСК'}. Вероятность мошенничества "
        f"{finance.fmt_num(dec['fraud_score'] * 100, 1)}% при пороге блокировки {finance.fmt_num(dec['threshold'] * 100, 1)}%.",
        "Главные факторы по вкладу SHAP (в единицах log-odds; плюс повышает риск, минус снижает):",
    ]
    for v in sorted(view, key=lambda x: -abs(x["shap"]))[:TOP_IN_TEXT]:
        lines.append(f"- {v['title']}: значение {v['value_text']}, вклад {_signed(v['shap'])}, {v['direction']}.")
    lines.append(f"Все остальные признаки вместе: вклад {_signed(shap['other_shap'])}.")
    lines.append(f"Базовый уровень модели: {_signed(shap['base_value'])}; итоговая оценка: {_signed(shap['logit'])}.")
    return "\n".join(lines)


def template_text(dec: Dict[str, Any], view: List[Dict[str, Any]]) -> str:
    blocked = bool(dec["is_fraud_pred"])
    ranked = sorted(view, key=lambda x: -abs(x["shap"]))[:TOP_IN_TEXT]  # только те признаки, что есть в фактах
    up = [v for v in ranked if v["shap"] > 0][:3]
    down = [v for v in ranked if v["shap"] < 0][:2]
    p, th = finance.fmt_num(dec["fraud_score"] * 100, 1), finance.fmt_num(dec["threshold"] * 100, 1)
    parts = [f"Операция на {finance.fmt_num(float(dec['amt']))} USD в категории {dec['category']} "
             f"{'заблокирована' if blocked else 'пропущена'}: вероятность мошенничества {p}% при пороге блокировки {th}%."]
    if up:
        parts.append("Риск повысили: " + "; ".join(f"{v['title']} ({v['value_text']}, вклад {_signed(v['shap'])})" for v in up) + ".")
    if down:
        parts.append("Риск снизили: " + "; ".join(f"{v['title']} ({v['value_text']}, вклад {_signed(v['shap'])})" for v in down) + ".")
    parts.append("Оценка модели вероятностная, итоговое решение остаётся за оператором.")
    return " ".join(parts)


def _time_numbers(dec: Dict[str, Any]) -> List[float]:
    t = dec.get("trans_time")
    return [float(x) for x in (t.year, t.month, t.day, t.hour, t.minute, t.second)] if t else []


def verify(text: str, facts: str, dec: Dict[str, Any], view: List[Dict[str, Any]]) -> Dict[str, Any]:
    nums = finance.parse_numbers(text)
    allowed = [n.value for n in finance.parse_numbers(facts)] + _time_numbers(dec)
    unknown = [n.raw for n in nums if not any(finance._matches(n, a) for a in allowed)]
    key = {"вероятность": dec["fraud_score"] * 100, "порог": dec["threshold"] * 100}
    missing = [k for k, v in key.items() if not any(finance._matches(n, round(v, 1)) for n in nums)]
    low = text.lower()
    top = max(view, key=lambda x: abs(x["shap"]))
    top_ok = top["title"].lower().split()[0][:5] in low
    decision_ok = ("блок" in low) if dec["is_fraud_pred"] else any(w in low for w in ("пропущ", "не заблок", "разреш"))
    letters = [ch for ch in text if ch.isalpha()]
    cyr = sum("а" <= ch.lower() <= "я" or ch.lower() == "ё" for ch in letters)
    russian = bool(letters) and cyr / len(letters) >= 0.5
    length_ok = 120 <= len(text) <= 1800
    ok = not unknown and not missing and top_ok and decision_ok and russian and length_ok
    return {"ok": ok, "unknown_numbers": unknown, "missing_key_numbers": missing, "top_factor_mentioned": top_ok,
            "decision_consistent": decision_ok, "russian": russian, "length_ok": length_ok, "numbers_found": len(nums)}


def _feedback(c: Dict[str, Any]) -> str:
    parts = []
    if c["unknown_numbers"]:
        parts.append("в тексте есть числа, которых нет в фактах: " + ", ".join(c["unknown_numbers"][:8]) +
                     ". Используй только числа из фактов")
    if c["missing_key_numbers"]:
        parts.append("укажи " + " и ".join(c["missing_key_numbers"]) + " из фактов")
    if not c["top_factor_mentioned"]:
        parts.append("назови главный фактор")
    if not c["decision_consistent"]:
        parts.append("текст должен совпадать с решением модели (блокировка или пропуск)")
    return "; ".join(parts) or "соблюдай правила"


def generate(dec: Dict[str, Any], view: List[Dict[str, Any]], shap: Dict[str, Any], model: str = report_llm.OLLAMA_MODEL,
             attempts: int = 3) -> Dict[str, Any]:
    facts = build_facts(dec, view, shap)
    log: List[Dict[str, Any]] = []
    feedback = None
    for i in range(1, attempts + 1):
        user = f"ФАКТЫ:\n{facts}\n\nОбъясни решение оператору." + (f"\n\nИсправь ошибки предыдущего варианта: {feedback}" if feedback else "")
        try:
            text = report_llm.chat([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
                                   model=model, seed=10 + i, num_predict=400, timeout=300)
        except Exception as exc:
            log.append({"attempt": i, "error": f"{type(exc).__name__}: {exc}"})
            break  # LLM недоступна: повторять бессмысленно
        check = verify(text, facts, dec, view)
        log.append({"attempt": i, "ok": check["ok"], "check": check, "text": text})
        if check["ok"]:
            return {"text": text, "source": "llm", "llm_model": model, "verification": check, "attempts": log, "facts": facts}
        feedback = _feedback(check)
    text = template_text(dec, view)
    return {"text": text, "source": "template_fallback", "llm_model": model, "verification": verify(text, facts, dec, view),
            "attempts": log, "facts": facts}


def explain(transaction_id: str, refresh: bool = False) -> Dict[str, Any]:
    try:
        tx = UUID(str(transaction_id))
    except ValueError:
        raise LookupError("Некорректный идентификатор операции")
    dec = db.get_decision(tx)
    if dec is None:
        raise LookupError(f"Операция {transaction_id} не найдена")
    head = {"transaction_id": str(tx), "decision": "block" if dec["is_fraud_pred"] else "pass", "score": dec["fraud_score"],
            "threshold": dec["threshold"], "model_version": dec.get("model_version"), "amt": float(dec["amt"]),
            "category": dec["category"]}
    if dec.get("shap") is None:
        return {**head, "text": "Для этой операции SHAP-вклады не сохранены (решение принято до обновления сервиса). "
                                "Оцените операцию заново.", "source": "unavailable", "features": [], "shap": None,
                "verification": None, "cached": False}
    shap = dec["shap"]
    if dec.get("explanation") and not refresh:
        return {**head, **dec["explanation"], "cached": True}
    view = features_view(shap)
    gen = generate(dec, view, shap)
    result = {"shap": {k: shap[k] for k in ("base_value", "logit", "other_shap", "other_count")}, "features": view,
              "text": gen["text"], "source": gen["source"], "llm_model": gen["llm_model"],
              "verification": gen["verification"], "attempts": len(gen["attempts"]), "facts": gen["facts"],
              "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    db.save_explanation(tx, result)
    return {**head, **result, "cached": False}
