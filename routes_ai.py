"""Маршруты ИИ-функций сервиса: /explain, /assistant, /knowledge/*."""
from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

import assistant
import explain
import rag

router = APIRouter()


class ExplainRequest(BaseModel):
    transaction_id: str
    refresh: bool = Field(False, description="True: заново сформировать объяснение, не брать готовое из кэша")


class AssistantRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)
    session_id: Optional[str] = None
    answer_mode: str = Field("llm", pattern="^(llm|template)$", description="llm: текст пишет языковая модель; template: без неё")
    eval_run: Optional[str] = Field(None, description="метка прогона оценки (для тестовых вопросов)")


@router.post("/explain", summary="Объяснение решения: SHAP, словарь признаков, текст LLM, проверка чисел")
def explain_post(req: ExplainRequest):
    try:
        return explain.explain(req.transaction_id, req.refresh)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get("/explain/{transaction_id}", summary="То же, GET-вариант")
def explain_get(transaction_id: str, refresh: bool = False):
    return explain_post(ExplainRequest(transaction_id=transaction_id, refresh=refresh))


@router.post("/assistant", summary="Ассистент: маршрутизатор -> данные / база знаний / объяснение")
def assistant_post(req: AssistantRequest):
    return assistant.answer(req.question, req.session_id, req.answer_mode, req.eval_run)


@router.get("/assistant/history", summary="Журнал диалогов сессии")
def assistant_history(session_id: str, limit: int = 50):
    return assistant.history(session_id, limit)


@router.get("/knowledge/search", summary="Поиск top-k по базе знаний (pgvector)")
def knowledge_search(q: str = Query(..., min_length=2), k: int = 5):
    return rag.search(q, k)


@router.post("/knowledge/reindex", summary="Переиндексация документов docs/")
def knowledge_reindex(force: bool = False):
    return rag.index_docs(force=force)
