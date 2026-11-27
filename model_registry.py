"""
Работа с реестром моделей MLflow: поиск версии по псевдониму (champion), загрузка модели, горячая перезагрузка.
Сервис скоринга (main.py) и DAG прескоринга (pipeline.py) берут модель ТОЛЬКО отсюда, а не из файла.
Если реестр недоступен или пуст и ALLOW_FILE_FALLBACK=1, используется файл artifacts/model.joblib.
"""
import hashlib
import json
import logging
import os
import threading
import time
from typing import Any, Dict, Optional, Tuple

import joblib

log = logging.getLogger("model_registry")

MODEL_NAME = os.getenv("MODEL_NAME", "antifraud")
ALIAS = os.getenv("MODEL_ALIAS", "champion")
FILE_PATH = os.getenv("MODEL_PATH", "artifacts/model.joblib")
CACHE_DIR = os.getenv("MODEL_CACHE_DIR", "/tmp/model_cache")
ALLOW_FILE_FALLBACK = os.getenv("ALLOW_FILE_FALLBACK", "1") == "1"


def get_client():
    import mlflow
    from mlflow import MlflowClient

    uri = os.getenv("MLFLOW_TRACKING_URI")
    if not uri:
        raise RuntimeError("MLFLOW_TRACKING_URI не задан")
    mlflow.set_tracking_uri(uri)
    return MlflowClient(tracking_uri=uri, registry_uri=uri)


def alias_version(client=None, name: str = MODEL_NAME, alias: str = ALIAS):
    """Версия модели под псевдонимом (объект MLflow ModelVersion) или None."""
    client = client or get_client()
    try:
        return client.get_model_version_by_alias(name, alias)
    except Exception:
        return None


def _download(mv, name: str) -> str:
    import mlflow

    dst = os.path.join(CACHE_DIR, name, f"v{mv.version}")
    bundle = os.path.join(dst, "model.joblib")
    if not os.path.exists(bundle):
        os.makedirs(dst, exist_ok=True)
        local = mlflow.artifacts.download_artifacts(artifact_uri=mv.source, dst_path=dst)
        # download_artifacts кладёт содержимое папки source в dst (или в подпапку model)
        for cand in (os.path.join(local, "model.joblib"), bundle, os.path.join(dst, "model", "model.joblib")):
            if os.path.exists(cand):
                bundle = cand
                break
        else:
            raise FileNotFoundError(f"model.joblib не найден в артефактах версии {mv.version}: {local}")
    return bundle


def _file_label(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return "file-" + h.hexdigest()[:10]


def load_champion(name: str = MODEL_NAME, alias: str = ALIAS) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Возвращает (bundle, info). info: source, name, alias, version, run_id, label, loaded_at."""
    err = None
    try:
        client = get_client()
        mv = alias_version(client, name, alias)
        if mv is None:
            raise LookupError(f"в реестре нет модели «{name}» с псевдонимом «{alias}»")
        bundle = joblib.load(_download(mv, name))
        info = {"source": "registry", "name": name, "alias": alias, "version": str(mv.version), "run_id": mv.run_id,
                "label": f"v{mv.version}", "loaded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        log.info("модель загружена из реестра: %s@%s = v%s", name, alias, mv.version)
        return bundle, info
    except Exception as exc:  # реестр недоступен или пуст
        err = exc
        log.warning("реестр моделей недоступен: %s", exc)
    if ALLOW_FILE_FALLBACK and os.path.exists(FILE_PATH):
        log.warning("используется файл %s (запасной вариант)", FILE_PATH)
        return joblib.load(FILE_PATH), {"source": "file", "name": name, "alias": None, "version": None, "run_id": None,
                                        "label": _file_label(FILE_PATH), "loaded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    raise RuntimeError(f"Не удалось загрузить модель из реестра ({err}) и нет файла {FILE_PATH}")


class ModelHolder:
    """Держит загруженный Scorer; умеет перезагружаться при смене псевдонима (откат, повышение версии)."""

    def __init__(self):
        self.lock = threading.RLock()
        self.scorer = None
        self.info: Dict[str, Any] = {}
        self._stop = threading.Event()

    def load(self) -> bool:
        from serving import Scorer

        bundle, info = load_champion()
        scorer = Scorer.from_bundle(bundle)
        with self.lock:
            self.scorer, self.info = scorer, info
        return True

    def get(self):
        with self.lock:
            return self.scorer

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            return dict(self.info)

    def reload_if_changed(self) -> bool:
        """True, если загружена другая версия."""
        if self.snapshot().get("source") != "registry" and not os.getenv("MLFLOW_TRACKING_URI"):
            return False
        mv = alias_version()
        current = self.snapshot().get("version")
        if mv is None or str(mv.version) == current:
            return False
        self.load()
        return True

    def start_polling(self, seconds: int, on_change=None) -> None:
        if seconds <= 0:
            return

        def loop():
            while not self._stop.wait(seconds):
                try:
                    if self.reload_if_changed() and on_change:
                        on_change(self.snapshot())
                except Exception as exc:
                    log.warning("проверка псевдонима модели не удалась: %s", exc)

        threading.Thread(target=loop, daemon=True, name="model-poll").start()
